from typing import Any

import pytest

from podcast_processor.ad_detector import ad_detector_name
from podcast_processor.audio import (
    parse_silencedetect,
    snap_segments_to_silences,
)
from podcast_processor.audio_processor import join_lines_into_blocks
from podcast_processor.jev_classifier import (
    JevSettings,
    build_request,
    score_lines,
    window_starts,
)


def test_detector_defaults_to_jev_only_with_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AD_DETECTOR", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert ad_detector_name() == "llm"
    monkeypatch.setenv("TYPESAFE_API_KEY", "x")
    assert ad_detector_name() == "jev"
    monkeypatch.setenv("AD_DETECTOR", "llm")
    assert ad_detector_name() == "llm"


@pytest.mark.parametrize("n", [1, 39, 60, 61, 100, 137, 500])
def test_windows_cover_every_line(n: int) -> None:
    covered = set()
    for s in window_starts(n, 60, 40):
        covered.update(range(s, min(n, s + 60)))
    assert covered == set(range(n))


def test_window_starts_empty() -> None:
    assert window_starts(0, 60, 40) == []


def test_build_request_asks_one_noul_per_line() -> None:
    body = build_request(["a", "b", "c"], [1, 2], "Ep", "jev-1.14.0")
    assert body["model"] == "jev-1.14.0"
    assert body["state"]["transcript"] == "L0001| b\nL0002| c"
    assert set(body["questions"]) == {"ad_1", "ad_2"}
    assert body["questions"]["ad_1"]["type"] == "noul"
    assert "L0001" in body["questions"]["ad_1"]["instructions"]


def test_score_lines_averages_overlapping_windows() -> None:
    texts = [f"line {i}" for i in range(6)]
    settings = JevSettings(api_key="k", window=4, step=2, workers=1)
    seen: list[list[str]] = []

    def fake_call(body: dict[str, Any]) -> dict[str, Any]:
        ids = sorted(body["questions"])
        seen.append(ids)
        first = len(seen) == 1
        return {
            "answers": {
                q: {"type": "noul", "noul": 1.0 if first else 0.0} for q in ids
            },
            "usage": {"input_tokens": 10},
        }

    probs, tokens = score_lines(texts, "Ep", settings, fake_call)
    assert tokens == 10 * len(seen)
    # Lines 0-1 only in the first window, lines 2-3 in both, 4-5 only in the second.
    assert probs == [1.0, 1.0, 0.5, 0.5, 0.0, 0.0]


def test_score_lines_raises_on_missing_answer() -> None:
    settings = JevSettings(api_key="k", window=4, step=2, workers=1)
    with pytest.raises(RuntimeError):
        score_lines(["a", "b"], "Ep", settings, lambda body: {"answers": {}})


def test_join_lines_into_blocks() -> None:
    lines = [(0.0, 5.0), (6.0, 12.0), (40.0, 41.0), (100.0, 108.0), (120.0, 125.0)]
    assert join_lines_into_blocks(lines, gap=15.0, min_length=10.0) == [
        (0.0, 12.0),
        (100.0, 125.0),
    ]


def test_parse_silencedetect() -> None:
    log = "\n".join(
        [
            "[silencedetect @ 0x1] silence_start: -0.01",
            "[silencedetect @ 0x1] silence_end: 0.5 | silence_duration: 0.5",
            "size=N/A",
            "[silencedetect @ 0x1] silence_start: 10.2",
            "[silencedetect @ 0x1] silence_end: 10.8 | silence_duration: 0.6",
            "[silencedetect @ 0x1] silence_start: 99",
        ]
    )
    assert parse_silencedetect(log) == [(0.0, 0.5), (10.2, 10.8)]


def test_snap_moves_edges_to_nearby_pauses() -> None:
    silences = [(9.0, 9.4), (31.0, 31.6), (50.0, 50.2)]
    # start 10s -> pause at 9.2s; end 30s -> pause at 31.3s
    assert snap_segments_to_silences([(10_000, 30_000)], silences) == [(9_200, 31_300)]


def test_snap_leaves_edges_without_a_pause_in_range() -> None:
    assert snap_segments_to_silences([(10_000, 30_000)], [(20.0, 20.5)]) == [
        (10_000, 30_000)
    ]


def test_snap_merges_blocks_that_meet() -> None:
    silences = [(20.0, 20.4)]
    out = snap_segments_to_silences([(0, 19_000), (21_000, 40_000)], silences)
    assert out == [(0, 40_000)]
