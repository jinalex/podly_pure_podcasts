"""Move Jev cut edges to the exact word where an ad starts or ends.

Transcript lines are several seconds long, and one line often holds both the
end of the show's content and the start of a sponsor read ("...thank you very
much. Stripe Economics recently looked at..."). Cutting whole lines clips
words. For each cut edge this re-transcribes ~24 s of audio around it with
word timestamps (Cloudflare Whisper returns them), asks Jev for each word whether it is part
of the sponsor read, and cuts in the gap where the answers flip.

Any edge that cannot be refined keeps its original position.
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from podcast_processor.transcribe import is_cloudflare_workers_ai
from shared.config import RemoteWhisperConfig

EDGE_WINDOW_S = 12.0
# The ad side of the chosen split must score this much higher than the show
# side on average, or the edge stays put (Jev did not see a clear boundary).
MIN_CONTRAST = 0.3
# An edge may grow the cut by up to EDGE_WINDOW_S, but shrink it only this
# much: enough to give back a few words of show, never the body of an ad.
MAX_SHRINK_S = 6.0

WORD_QUESTION = (
    "Is word {word_id} spoken as part of a paid sponsor read (including its "
    "lead-in such as 'now is a great time to thank' or 'this episode is brought "
    "to you by', and its sign-off such as a URL or 'tell them Ben and David sent "
    "you'), rather than the show's own content?"
)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def words_from_cloudflare(body: dict[str, Any], offset: float) -> list[Word]:
    """Words with absolute times from a Workers AI Whisper response."""
    result = body.get("result") or {}
    words: list[Word] = []
    for seg in result.get("segments") or []:
        for w in seg.get("words") or []:
            text = str(w.get("word", "")).strip()
            if text:
                words.append(
                    Word(text, offset + float(w["start"]), offset + float(w["end"]))
                )
    return words


def word_id(i: int) -> str:
    return f"W{i:03d}"


def build_word_request(words: list[Word], model: str) -> dict[str, Any]:
    """One yes/no per word: is it part of the sponsor read?"""
    state = " ".join(f"[{word_id(i)}] {w.text}" for i, w in enumerate(words))
    return {
        "model": model,
        "state": {"excerpt": state},
        "questions": {
            f"w{i}": {
                "type": "noul",
                "instructions": WORD_QUESTION.format(word_id=word_id(i)),
            }
            for i in range(len(words))
        },
    }


def split_point(probs: list[float], kind: str) -> tuple[int, float]:
    """Best index k to split words into [:k] and [k:], and how clear it is.

    For a start edge the show comes first and the ad after; for an end edge
    the reverse. Returns the split that best agrees with the per-word
    probabilities, and the contrast (mean ad-side minus mean show-side
    probability) at that split.
    """
    n = len(probs)
    best_k, best_cost = 1, float("inf")
    for k in range(1, n):
        before, after = probs[:k], probs[k:]
        if kind == "start":
            cost = sum(before) + sum(1 - p for p in after)
        else:
            cost = sum(1 - p for p in before) + sum(after)
        if cost < best_cost:
            best_k, best_cost = k, cost
    before, after = probs[:best_k], probs[best_k:]
    mean_b, mean_a = sum(before) / len(before), sum(after) / len(after)
    contrast = mean_a - mean_b if kind == "start" else mean_b - mean_a
    return best_k, contrast


def cut_before(words: list[Word], i: int) -> float:
    """A time in the gap just before word ``i``."""
    if i == 0:
        return max(0.0, words[0].start - 0.05)
    return (words[i - 1].end + words[i].start) / 2


class EdgeRefiner:
    def __init__(
        self,
        whisper: RemoteWhisperConfig,
        jev_model: str,
        jev_call: Callable[[dict[str, Any]], dict[str, Any]],
        logger: logging.Logger | None = None,
    ) -> None:
        self.whisper = whisper
        self.jev_model = jev_model
        self.jev_call = jev_call
        self.logger = logger or logging.getLogger("global_logger")
        base = whisper.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self.run_url = f"{base}/run/{whisper.model}"

    @staticmethod
    def supported(whisper: Any) -> bool:
        return isinstance(whisper, RemoteWhisperConfig) and is_cloudflare_workers_ai(
            whisper.base_url
        )

    def refine(
        self, blocks_ms: list[tuple[int, int]], audio_path: str, duration_ms: int
    ) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for start, end in blocks_ms:
            new_start, new_end = start, end
            if start > 1000:
                t = self._refine_edge(audio_path, start / 1000.0, "start")
                if t is not None:
                    new_start = int(t * 1000)
            if end < duration_ms - 1000:
                t = self._refine_edge(audio_path, end / 1000.0, "end")
                if t is not None:
                    new_end = int(t * 1000)
            if new_end - new_start < 1000:
                new_start, new_end = start, end
            if out and new_start <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], new_end))
            else:
                out.append((new_start, new_end))
        return out

    def _refine_edge(self, audio_path: str, at: float, kind: str) -> float | None:
        clip_start = max(0.0, at - EDGE_WINDOW_S)
        try:
            words = self._words(audio_path, clip_start, 2 * EDGE_WINDOW_S)
            if len(words) < 3:
                return None
            out = self.jev_call(build_word_request(words, self.jev_model))
            answers = out.get("answers") or {}
            probs = [float(answers[f"w{i}"]["noul"]) for i in range(len(words))]
            k, contrast = split_point(probs, kind)
            t = cut_before(words, k) if contrast >= MIN_CONTRAST else None
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Edge refine failed at %.1fs (%s): %s", at, kind, e)
            return None
        if t is None or abs(t - at) > EDGE_WINDOW_S:
            return None
        shrink = t - at if kind == "start" else at - t
        if shrink > MAX_SHRINK_S:
            self.logger.info(
                "Edge %s at %.1fs: ignoring %.1fs shrink", kind, at, shrink
            )
            return None
        self.logger.info("Edge %s %.2fs -> %.2fs", kind, at, t)
        return t

    def _words(self, audio_path: str, start: float, duration: float) -> list[Word]:
        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, "edge.mp3")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    audio_path,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-b:a",
                    "48k",
                    clip,
                ],
                check=True,
                capture_output=True,
            )
            with open(clip, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("ascii")
        payload: dict[str, Any] = {"audio": audio_b64}
        if self.whisper.language:
            payload["language"] = self.whisper.language
        resp = requests.post(
            self.run_url,
            json=payload,
            headers={"Authorization": f"Bearer {self.whisper.api_key}"},
            timeout=self.whisper.timeout_sec,
        )
        resp.raise_for_status()
        return words_from_cloudflare(resp.json(), start)
