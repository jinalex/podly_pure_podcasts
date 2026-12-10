from typing import Any

import pytest

from podcast_processor.ad_detector import ad_detector_name
from podcast_processor.audio import (
    parse_silencedetect,
    snap_segments_to_silences,
)
from podcast_processor.audio_processor import join_lines_into_blocks
from podcast_processor.edge_refiner import (
    Word,
    build_word_request,
    cut_before,
    split_point,
    words_from_cloudflare,
)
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


def _words(*items: tuple[str, float, float]) -> list[Word]:
    return [Word(t, a, b) for t, a, b in items]


def test_words_from_cloudflare_adds_offset() -> None:
    body = {
        "result": {
            "segments": [
                {"words": [{"word": " thank", "start": 0.0, "end": 0.3}]},
                {"words": [{"word": " Stripe", "start": 1.0, "end": 1.4}]},
            ]
        }
    }
    assert words_from_cloudflare(body, 100.0) == _words(
        ("thank", 100.0, 100.3), ("Stripe", 101.0, 101.4)
    )


def test_build_word_request_asks_about_every_word() -> None:
    words = _words(("a", 0.0, 0.1), ("b", 0.2, 0.3))
    body = build_word_request(words, "jev-1.14.0")
    assert body["state"]["excerpt"] == "[W000] a [W001] b"
    assert set(body["questions"]) == {"w0", "w1"}
    assert body["questions"]["w1"]["type"] == "noul"
    assert "W001" in body["questions"]["w1"]["instructions"]


def test_split_point_finds_ad_start() -> None:
    # "...thank you very much | Stripe Economics recently..."
    probs = [0.1, 0.2, 0.1, 0.2, 0.9, 0.8, 0.9]
    k, contrast = split_point(probs, "start")
    assert k == 4
    assert contrast > 0.6


def test_split_point_finds_ad_end() -> None:
    probs = [0.9, 0.9, 0.8, 0.1, 0.2]
    k, contrast = split_point(probs, "end")
    assert k == 3
    assert contrast > 0.6


def test_split_point_reports_low_contrast_when_unclear() -> None:
    _, contrast = split_point([0.6, 0.6, 0.6, 0.6], "start")
    assert contrast < 0.3


def test_cut_before_lands_in_the_gap() -> None:
    words = _words(("much", 10.0, 10.4), ("Stripe", 11.0, 11.5))
    assert cut_before(words, 1) == pytest.approx(10.7)
    assert cut_before(words, 0) == pytest.approx(9.95)
