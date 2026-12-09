import logging
from unittest.mock import MagicMock

import pytest

from podcast_processor.transcribe import (
    CloudflareWhisperTranscriber,
    is_cloudflare_workers_ai,
)
from shared.config import RemoteWhisperConfig

BASE = "https://api.cloudflare.com/client/v4/accounts/acct123/ai"
MODEL = "@cf/openai/whisper-large-v3-turbo"


def _make(base_url: str = BASE) -> CloudflareWhisperTranscriber:
    cfg = RemoteWhisperConfig(api_key="tok", base_url=base_url, model=MODEL)
    return CloudflareWhisperTranscriber(logging.getLogger("test"), cfg)


def test_detects_cloudflare_base_url() -> None:
    assert is_cloudflare_workers_ai(BASE)
    assert not is_cloudflare_workers_ai("https://api.openai.com/v1")
    assert not is_cloudflare_workers_ai(None)


@pytest.mark.parametrize("base", [BASE, BASE + "/", BASE + "/v1"])
def test_run_url(base: str) -> None:
    assert _make(base).run_url == f"{BASE}/run/{MODEL}"


def test_parse_response_segments() -> None:
    body = {
        "success": True,
        "result": {
            "text": "hi there",
            "segments": [
                {"start": 0.0, "end": 1.5, "text": " hi"},
                {"start": 1.5, "end": 3.0, "text": " there", "avg_logprob": -0.2},
            ],
        },
    }
    segs = CloudflareWhisperTranscriber.parse_response(body)
    assert [(s.start, s.end, s.text) for s in segs] == [
        (0.0, 1.5, " hi"),
        (1.5, 3.0, " there"),
    ]


def test_parse_response_error() -> None:
    with pytest.raises(RuntimeError):
        CloudflareWhisperTranscriber.parse_response(
            {"success": False, "errors": [{"message": "bad"}]}
        )


def test_chunk_posts_base64_and_retries(tmp_path, monkeypatch) -> None:
    chunk = tmp_path / "c.mp3"
    chunk.write_bytes(b"abc")
    t = _make()
    monkeypatch.setattr("podcast_processor.transcribe.time.sleep", lambda _s: None)
    bad = MagicMock(status_code=503, text="busy")
    good = MagicMock(status_code=200)
    good.json.return_value = {
        "success": True,
        "result": {"segments": [{"start": 0, "end": 1, "text": "x"}]},
    }
    t.session.post = MagicMock(side_effect=[bad, good])
    segs = t.get_segments_for_chunk(str(chunk), language="en")
    assert len(segs) == 1
    url = t.session.post.call_args.args[0]
    payload = t.session.post.call_args.kwargs["json"]
    assert url == f"{BASE}/run/{MODEL}"
    assert payload["audio"] == "YWJj"
    assert payload["language"] == "en"
    assert t.session.headers["Authorization"] == "Bearer tok"
