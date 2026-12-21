"""Tests for narration caching, stop/resume, voice-change regen, expression limits, and dictionary."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pytest
import soundfile as sf

from fullcast.casting.voices import Voice
from fullcast.speech.dictionary import PronunciationDictionary
from fullcast.speech.expression import FULL, MAX_PACE_CHANGE, delivery
from fullcast.speech.kokoro import RATE, Plan
from fullcast.speech.render import AudioCache, join, make_jobs, speak
from fullcast.speech.script import Piece


@dataclass
class _FakeKokoro:
    """Deterministic lightweight stand-in for Kokoro to test caching, stop/resume, and regen."""

    precision: str = "int8"
    calls: int = 0

    def plan(self, phonemes: str, parts: tuple[tuple[str, float], ...], speed: float = 1.0) -> Plan:
        seed = int(hashlib.sha256(f"{phonemes}|{parts}|{speed}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        freq = 160.0 + float(rng.integers(0, 180))
        return Plan(
            features=np.array([freq], dtype=np.float32),
            pitch=np.full((1, 20), freq, dtype=np.float32),
            loudness=np.ones((1, 20), dtype=np.float32),
            durations=np.full(5, 4, dtype=np.int64),
            style=np.zeros((1, 256), dtype=np.float32),
        )

    def render(self, plan: Plan) -> np.ndarray:
        self.calls += 1
        freq = float(plan.features[0])
        t = np.linspace(0, 0.25, int(0.25 * RATE), endpoint=False, dtype=np.float32)
        return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _voice(vid: str, gender: str = "M") -> Voice:
    return Voice(vid, ((vid, 1.0),), gender, "british", 120.0, 14.0)


def _pieces() -> list[Piece]:
    return [
        Piece(0, 0, 0, 10, "First line.", None, None, pause=0.2),
        Piece(1, 0, 11, 22, "Alice one.", 0, 0, pause=0.2),
        Piece(2, 0, 23, 33, "Bob speaks.", 1, 1, pause=0.2),
        Piece(3, 0, 34, 44, "Alice two.", 0, 2, pause=0.2),
        Piece(4, 0, 45, 56, "Last line.", None, None, pause=0.2),
    ]


def test_stop_and_resume_gives_identical_audio(tmp_path):
    pieces = _pieces()
    phonemes = ["fˈɜːst lˈIn.", "ˈalɪs wˈʌn.", "bˈɒb spˈiːks.", "ˈalɪs tˈuː.", "lˈɑːst lˈIn."]
    voices = {None: _voice("bm_george"), 0: _voice("bf_emma", "F"), 1: _voice("bm_lewis")}
    jobs = make_jobs(pieces, phonemes, lambda pid: voices[pid])

    # Run straight through.
    full_cache = AudioCache(tmp_path / "full_cache")
    full_tts = _FakeKokoro()
    made_full = speak(jobs, full_tts, full_cache)
    assert made_full == len(jobs)
    full_out = tmp_path / "full.flac"
    full_timings = join(jobs, "int8", full_cache, full_out)

    # Stop immediately after the first check, then resume.
    res_cache = AudioCache(tmp_path / "res_cache")
    res_tts = _FakeKokoro()
    checks = 0

    def stop_early() -> bool:
        nonlocal checks
        checks += 1
        return checks > 0

    made_first = speak(jobs, res_tts, res_cache, stop=stop_early)
    assert made_first == 0
    made_rest = speak(jobs, res_tts, res_cache)
    assert made_rest == len(jobs)

    res_out = tmp_path / "res.flac"
    res_timings = join(jobs, "int8", res_cache, res_out)
    a, ra = sf.read(str(full_out), dtype="float32")
    b, rb = sf.read(str(res_out), dtype="float32")
    assert ra == rb == RATE
    assert np.array_equal(a, b)
    assert [(t.start, t.end) for t in full_timings] == [(t.start, t.end) for t in res_timings]


def test_changing_one_character_voice_regenerates_only_their_lines(tmp_path):
    pieces = _pieces()
    phonemes = ["fˈɜːst lˈIn.", "ˈalɪs wˈʌn.", "bˈɒb spˈiːks.", "ˈalɪs tˈuː.", "lˈɑːst lˈIn."]
    cache = AudioCache(tmp_path / "cache")
    tts = _FakeKokoro()

    voices_v1 = {None: _voice("bm_george"), 0: _voice("bf_emma", "F"), 1: _voice("bm_lewis")}
    jobs_v1 = make_jobs(pieces, phonemes, lambda pid: voices_v1[pid])
    assert speak(jobs_v1, tts, cache) == 5

    # Swap only Alice (id 0) from bf_emma to bf_alice.
    voices_v2 = {None: _voice("bm_george"), 0: _voice("bf_alice", "F"), 1: _voice("bm_lewis")}
    jobs_v2 = make_jobs(pieces, phonemes, lambda pid: voices_v2[pid])
    tts2 = _FakeKokoro()
    assert speak(jobs_v2, tts2, cache) == 2
    assert tts2.calls == 2

    # Unchanged pieces keep the exact same cache keys.
    for idx in (0, 2, 4):
        assert jobs_v1[idx].key("int8") == jobs_v2[idx].key("int8")
    for idx in (1, 3):
        assert jobs_v1[idx].key("int8") != jobs_v2[idx].key("int8")

    # Running again regenerates nothing.
    assert speak(jobs_v2, tts2, cache) == 0


def test_delivery_pace_stays_within_limit():
    for emotion in FULL:
        for strength in (0.0, 0.3, 0.7, 1.0):
            for expr in (0.0, 1.0, 1.5):
                d = delivery(emotion, strength, expr)
                assert 1.0 - MAX_PACE_CHANGE <= d.pace <= 1.0 + MAX_PACE_CHANGE


def test_pronunciation_dictionary_round_trips_and_keeps_overrides(tmp_path):
    d = PronunciationDictionary("Pride and Prejudice")
    d.set("Lucas", "/lˈukəs/")
    d.merge_detected({"Lucas": "lˈukəz", "Bennet": "bˈɛnɪt"})
    assert d.overrides == {"Lucas": "/lˈukəs/"}
    assert d.detected == {"Bennet": "/bˈɛnɪt/"}
    assert d.for_phonemizer() == {"Lucas": "/lˈukəs/"}

    path = tmp_path / "pronunciations.json"
    d.save(path)
    loaded = PronunciationDictionary.load(path)
    assert loaded.book == "Pride and Prejudice"
    assert loaded.overrides == {"Lucas": "/lˈukəs/"}
    assert loaded.detected == {"Bennet": "/bˈɛnɪt/"}

    with pytest.raises(ValueError, match="newer version"):
        p = tmp_path / "future.json"
        p.write_text('{"version": 99, "book": "X"}', encoding="utf-8")
        PronunciationDictionary.load(p)
