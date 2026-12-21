"""Tests for Phase 6 (Strong emotion) Fast-mode gating, watermarking, and take selection."""

from __future__ import annotations

import numpy as np

from fullcast.speech.kokoro import RATE
from fullcast.speech.strong_emotion import (
    allowed_in_mode,
    extra_seconds_estimate,
    select_best_take,
    select_line_indices,
    status_info,
)


def test_strong_emotion_never_allowed_in_low_memory_mode():
    assert allowed_in_mode("low") is False


def test_select_line_indices_and_time_estimate():
    strengths = [0.1, 0.55, 0.72, 0.9, 0.4]
    assert select_line_indices(strengths, "off") == []
    assert select_line_indices(strengths, "strong") == [2, 3]
    assert select_line_indices(strengths, "more") == [1, 2, 3]
    assert extra_seconds_estimate(strengths, "off") == 0.0
    assert extra_seconds_estimate(strengths, "more") > extra_seconds_estimate(strengths, "strong") > 0.0


class _DummyChecker:
    def __init__(self, texts: list[str]):
        self.texts = texts
        self.i = 0

    def transcribe(self, audio: np.ndarray, rate: int = RATE) -> str:
        t = self.texts[self.i]
        self.i += 1
        return t


def test_select_best_take_picks_passing_take_or_falls_back():
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    clip = np.full(1200, 0.1, dtype=np.float32)
    fallback = np.full(1200, 0.2, dtype=np.float32)

    # First take has bad words, second take has good words and good voice similarity.
    choice = select_best_take(
        takes=[clip, clip],
        fallback_audio=fallback,
        reference_text="How dare you!",
        reference_emb=ref,
        checker=_DummyChecker(["wrong gibberish", "how dare you"]),
        take_embs=[ref, np.array([0.95, 0.1, 0.0], dtype=np.float32)],
    )
    assert choice.used_expressive is True
    assert choice.wer == 0.0

    # All takes fail -> falls back cleanly to Phase 5 audio.
    fb = select_best_take(
        takes=[clip],
        fallback_audio=fallback,
        reference_text="How dare you!",
        reference_emb=ref,
        checker=_DummyChecker(["completely wrong"]),
        take_embs=[ref],
    )
    assert fb.used_expressive is False
    assert np.array_equal(fb.audio, fallback)


def test_status_info_reports_fast_mode_only_when_present():
    info = status_info()
    assert "strong_emotion_available" in info
    assert "strong_emotion_modes" in info
    if info["strong_emotion_available"]:
        assert info["strong_emotion_modes"] == ["fast"]
        assert info["watermark_enabled"] is True
