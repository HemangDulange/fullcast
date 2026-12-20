"""Pause tests: no false full stops inside sentences, short gaps before tags, and audio silence checks."""

from __future__ import annotations

import numpy as np
import pytest

from fullcast.speakers.attribute import model_folder
from fullcast.speech.kokoro import RATE, Kokoro
from fullcast.speech.phonemes import Phonemizer, real_stops
from fullcast.speech.script import AFTER_TAG_COMMA, IN_SENTENCE, SENTENCE, make_script
from fullcast.text.importers import build_book

TRICKY_SENTENCES = [
    ("Mr. Bennet went home.", 1),
    ("Mrs. Long called on her neighbours.", 1),
    ("Dr. Jekyll mixed the potion carefully.", 1),
    ("He met St. Paul near the gate.", 1),
    ("They walked down St. James Street together.", 1),
    ("Ask J. K. Rowling about that chapter.", 1),
    ("Bring pens, paper, etc. tomorrow.", 1),
    ("It costs 3.50 pounds, i.e. very little.", 1),
    ("We leave at 4.30 in the morning.", 1),
    ("Mr. Bennet smiled. Mrs. Bennet frowned.", 2),
]


def _internal_silences_ms(audio: np.ndarray, threshold: float = 0.01, min_ms: float = 120.0) -> list[float]:
    """Lengths (in ms) of quiet stretches strictly inside the speaking part of an audio clip."""
    if not len(audio):
        return []
    win = int(0.01 * RATE)  # 10 ms frames
    n = len(audio) // win
    if n == 0:
        return []
    rms = np.sqrt((audio[: n * win].reshape(n, win).astype(np.float64) ** 2).mean(1))
    loud = np.flatnonzero(rms >= threshold)
    if len(loud) < 2:
        return []
    inside = rms[int(loud[0]) : int(loud[-1]) + 1] < threshold
    runs: list[float] = []
    cur = 0
    for quiet in inside:
        if quiet:
            cur += 1
        elif cur:
            ms = cur * 10.0
            if ms >= min_ms:
                runs.append(ms)
            cur = 0
    return runs


def test_real_stops_ignores_abbreviations_and_decimals():
    for text, expected in TRICKY_SENTENCES:
        assert real_stops(text) == expected, text


def test_script_keeps_gap_before_speech_tag_short():
    book = build_book("“Yes,” said he. “Wait!” she cried. “No.” He turned away.", "T", "A")
    pieces = make_script(book, {0: 0, 1: 1, 2: 0})
    # "Yes," -> "said he." : comma tag -> AFTER_TAG_COMMA
    assert pieces[0].kind == "speech" and pieces[1].kind == "narration"
    assert pieces[0].pause == AFTER_TAG_COMMA
    # "Wait!" -> "she cried." : lowercase tag -> AFTER_TAG_COMMA
    assert pieces[2].kind == "speech" and pieces[3].kind == "narration"
    assert pieces[2].pause == AFTER_TAG_COMMA
    # "No." -> "He turned away." : new sentence -> SENTENCE
    assert pieces[4].kind == "speech" and pieces[5].kind == "narration"
    assert pieces[4].pause == SENTENCE
    assert AFTER_TAG_COMMA < IN_SENTENCE < SENTENCE


@pytest.mark.g2p_model
def test_phonemes_contain_no_false_full_stops():
    ph = Phonemizer(model_folder().parent / "g2p")
    for text, expected in TRICKY_SENTENCES:
        out = ph(text, british=True)
        stops = sum(c in ".!?…" for c in out)
        assert stops <= expected, f"{text!r} -> {out!r} (got {stops} stops, expected <= {expected})"
        assert "Mr." not in out and "Mrs." not in out


@pytest.mark.g2p_model
@pytest.mark.kokoro_model
@pytest.mark.slow
def test_rendered_audio_has_no_long_pause_at_title_abbreviation():
    ph = Phonemizer(model_folder().parent / "g2p")
    phonemes = ph("Mr. Bennet went to London.", british=True)
    assert sum(c in ".!?…" for c in phonemes) == 1
    tts = Kokoro(model_folder().parent / "kokoro", "int8", one_part=True)
    audio = tts.render(tts.plan(phonemes, (("bm_george", 1.0),)))
    # No sentence-length pause (> 350 ms) should appear inside a single sentence with "Mr."
    long_pauses = [ms for ms in _internal_silences_ms(audio, min_ms=120.0) if ms > 350.0]
    assert long_pauses == [], f"unexpected internal pause(s) in ms: {long_pauses} for {phonemes!r}"
