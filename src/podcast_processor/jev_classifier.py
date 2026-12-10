"""Ad detection with TypeSafe Jev, one yes/no judgment per transcript line.

Each transcript line gets its own Noul question ("is this line part of a paid
sponsor read?") with the surrounding lines as context. Windows overlap, and a
line's probability is the mean of every window that scored it. Lines at or
above ``threshold`` become ``ad`` identifications, so the rest of the pipeline
(stats UI, audio cutting) works unchanged.

Enabled with ``AD_DETECTOR=jev``, or by default when ``TYPESAFE_API_KEY`` is set.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import requests

from app.models import ModelCall, Post, TranscriptSegment
from app.writer.client import writer_client
from podcast_processor.ad_classifier import ClassificationIncompleteError
from shared import model_call_types

API_URL = "https://api.typesafe.ai/v1/systemone"
# Pinned: thresholds below were tuned against labeled episodes on this version.
DEFAULT_MODEL = "jev-1.14.0"
# USD per input token ($0.042 per million). Output tokens are free.
PRICE_PER_INPUT_TOKEN = 0.042 / 1_000_000

AD_QUESTION = (
    "Is line {line_id} part of a paid advertisement or sponsor read, where the "
    "hosts or an announcer promote a company's product for that company?"
)
AD_CRITERIA = {
    "true": "The line promotes a sponsor's product, service, offer or URL, or "
    "introduces or wraps up such a promotion",
    "false": "The line is the show's own editorial content, such as news, "
    "analysis, interviews or the hosts' own recommendations",
}


def ad_detector_name() -> str:
    """Which detector to use: ``jev`` or ``llm`` (Podly's built-in one)."""
    explicit = os.environ.get("AD_DETECTOR", "").strip().lower()
    if explicit in ("jev", "llm"):
        return explicit
    return "jev" if os.environ.get("TYPESAFE_API_KEY") else "llm"


@dataclass(frozen=True)
class JevSettings:
    api_key: str
    model: str = DEFAULT_MODEL
    threshold: float = 0.5
    window: int = 60
    step: int = 40
    workers: int = 4

    @classmethod
    def from_env(cls) -> JevSettings:
        key = os.environ.get("TYPESAFE_API_KEY", "")
        if not key:
            raise RuntimeError("AD_DETECTOR=jev needs TYPESAFE_API_KEY")
        return cls(
            api_key=key,
            model=os.environ.get("JEV_MODEL", DEFAULT_MODEL),
            threshold=float(os.environ.get("JEV_THRESHOLD", "0.5")),
        )


def line_id(i: int) -> str:
    return f"L{i:04d}"


def window_starts(n_lines: int, window: int, step: int) -> list[int]:
    """Start indexes of overlapping windows that together cover every line."""
    if n_lines <= 0:
        return []
    starts = list(range(0, max(1, n_lines - window + step), step))
    # Make sure the tail is covered even when the stride overshoots it.
    if starts[-1] + window < n_lines:
        starts.append(n_lines - window)
    return starts


def build_request(
    texts: Sequence[str], indexes: Sequence[int], title: str, model: str
) -> dict[str, Any]:
    state = {
        "episode_title": title,
        "transcript": "\n".join(f"{line_id(i)}| {texts[i]}" for i in indexes),
    }
    questions = {
        f"ad_{i}": {
            "type": "noul",
            "instructions": AD_QUESTION.format(line_id=line_id(i)),
            "criteria": AD_CRITERIA,
        }
        for i in indexes
    }
    return {"model": model, "state": state, "questions": questions}


def score_lines(
    texts: Sequence[str],
    title: str,
    settings: JevSettings,
    call: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[list[float], int]:
    """Probability that each line is a paid ad, and input tokens used."""
    n = len(texts)
    sums = [0.0] * n
    counts = [0] * n
    tokens = 0

    def run(start: int) -> tuple[list[int], dict[str, Any]]:
        idx = list(range(start, min(n, start + settings.window)))
        return idx, call(build_request(texts, idx, title, settings.model))

    starts = window_starts(n, settings.window, settings.step)
    with ThreadPoolExecutor(max(1, settings.workers)) as pool:
        for idx, out in pool.map(run, starts):
            tokens += int((out.get("usage") or {}).get("input_tokens") or 0)
            answers = out.get("answers") or {}
            for i in idx:
                ans = answers.get(f"ad_{i}")
                if ans is None or "noul" not in ans:
                    raise RuntimeError(f"Jev answer missing for line {i}")
                sums[i] += float(ans["noul"])
                counts[i] += 1
    return [sums[i] / counts[i] if counts[i] else 0.0 for i in range(n)], tokens


class JevClient:
    MAX_ATTEMPTS = 6

    def __init__(self, api_key: str, timeout: float = 120.0) -> None:
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout

    def __call__(self, body: dict[str, Any]) -> dict[str, Any]:
        last = ""
        for attempt in range(self.MAX_ATTEMPTS):
            resp = self.session.post(API_URL, json=body, timeout=self.timeout)
            if resp.status_code == 200:
                return dict(resp.json())
            last = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503, 529):
                retry_after = resp.headers.get("retry-after")
                time.sleep(float(retry_after) if retry_after else 2**attempt)
                continue
            break
        raise RuntimeError(f"Jev request failed: {last}")


class JevAdClassifier:
    def __init__(
        self,
        settings: JevSettings | None = None,
        logger: logging.Logger | None = None,
        db_session: Any | None = None,
        call: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings or JevSettings.from_env()
        self.logger = logger or logging.getLogger("global_logger")
        self._db_session = db_session
        self.call = call or JevClient(self.settings.api_key)

    @property
    def db_session(self) -> Any:
        if self._db_session is None:
            from app.extensions import db

            self._db_session = db.session
        return self._db_session

    def classify(
        self, *, transcript_segments: list[TranscriptSegment], post: Post
    ) -> None:
        if not transcript_segments:
            return
        segments = sorted(transcript_segments, key=lambda s: s.sequence_num)
        texts = [(s.text or "").strip() for s in segments]
        model_call = self._upsert_model_call(post, segments)
        if model_call.status == "success":
            self.logger.info("Jev result already stored for post %s", post.id)
            return

        try:
            probs, tokens = score_lines(
                texts, post.title or "", self.settings, self.call
            )
        except Exception as e:
            writer_client.update(
                "ModelCall",
                model_call.id,
                {"status": "failed_permanent", "error_message": str(e)[:2000]},
                wait=True,
            )
            raise ClassificationIncompleteError(
                f"Jev classification failed for post {post.id}: {e}"
            ) from e

        to_insert = [
            {
                "transcript_segment_id": seg.id,
                "model_call_id": model_call.id,
                "label": "ad",
                "confidence": round(p, 4),
            }
            for seg, p in zip(segments, probs, strict=True)
            if p >= self.settings.threshold
        ]
        if to_insert:
            res = writer_client.action(
                "insert_identifications", {"identifications": to_insert}, wait=True
            )
            if not res or not res.success:
                raise RuntimeError(
                    getattr(res, "error", "Failed to insert identifications")
                )

        response = json.dumps(
            {
                "threshold": self.settings.threshold,
                "probs": [round(p, 4) for p in probs],
            }
        )
        writer_client.update(
            "ModelCall",
            model_call.id,
            {
                "status": "success",
                "response": response,
                "error_message": None,
                "prompt_tokens": tokens,
                "completion_tokens": 0,
                "total_tokens": tokens,
                "estimated_cost_usd": tokens * PRICE_PER_INPUT_TOKEN,
            },
            wait=True,
        )
        self.logger.info(
            "Jev: post %s, %d/%d lines marked ad, %d input tokens ($%.4f)",
            post.id,
            len(to_insert),
            len(segments),
            tokens,
            tokens * PRICE_PER_INPUT_TOKEN,
        )

    def _upsert_model_call(
        self, post: Post, segments: list[TranscriptSegment]
    ) -> ModelCall:
        prompt = json.dumps(
            {
                "detector": "jev",
                "question": AD_QUESTION,
                "criteria": AD_CRITERIA,
                "window": self.settings.window,
                "step": self.settings.step,
            }
        )
        result = writer_client.action(
            "upsert_model_call",
            {
                "post_id": post.id,
                "model_name": self.settings.model,
                "first_segment_sequence_num": segments[0].sequence_num,
                "last_segment_sequence_num": segments[-1].sequence_num,
                "prompt": prompt,
                "call_type": model_call_types.CLASSIFICATION,
            },
            wait=True,
        )
        if not result or not result.success:
            raise RuntimeError(getattr(result, "error", "Failed to upsert ModelCall"))
        model_call_id = (result.data or {}).get("model_call_id")
        if model_call_id is None:
            raise RuntimeError("Writer did not return model_call_id")
        model_call = self.db_session.get(ModelCall, int(model_call_id))
        if model_call is None:
            raise RuntimeError(f"ModelCall {model_call_id} not found after upsert")
        return model_call
