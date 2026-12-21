"""Tests for Phase 7 QC (deliberately broken audio) and audiobook export."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np
import pytest
import soundfile as sf

from fullcast.casting.voices import Voice
from fullcast.export.audiobook import (
    ChapterAudio,
    export_chapter_mp3,
    export_m4b,
    find_ffmpeg,
    write_timings,
)
from fullcast.qc.consistency import check_embeddings_consistency
from fullcast.qc.repair import detect_clicks, loudness_db, normalise_loudness, remove_clicks
from fullcast.qc.words import check_and_retry, word_error_rate
from fullcast.speech.kokoro import RATE, Plan
from fullcast.speech.render import AudioCache, Timing, make_jobs
from fullcast.speech.script import Piece


def _sine(freq: float = 220.0, seconds: float = 0.5, amp: float = 0.15) -> np.ndarray:
    t = np.linspace(0, seconds, int(seconds * RATE), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_detect_and_remove_clicks_repairs_spikes():
    clean = _sine(amp=0.1)
    assert detect_clicks(clean) == []

    broken = clean.copy()
    broken[2000] = 0.95
    broken[6000] = -0.92
    found = detect_clicks(broken)
    assert 2000 in found and 6000 in found

    repaired, count = remove_clicks(broken)
    assert count >= 2
    assert abs(float(repaired[2000] - clean[2000])) < 0.05
    assert abs(float(repaired[6000] - clean[6000])) < 0.05
    assert detect_clicks(repaired) == []


def test_normalise_loudness_evens_quiet_and_loud_audio():
    quiet = _sine(amp=0.01)  # about -43 dB
    loud = _sine(amp=0.8)  # about -5 dB
    assert loudness_db(quiet) < -35.0
    assert loudness_db(loud) > -10.0

    q_norm = normalise_loudness(quiet, target_db=-20.0)
    l_norm = normalise_loudness(loud, target_db=-20.0)
    assert loudness_db(q_norm) == pytest.approx(-20.0, abs=1.0)
    assert loudness_db(l_norm) == pytest.approx(-20.0, abs=1.0)
    assert float(np.max(np.abs(q_norm))) <= 0.95
    assert float(np.max(np.abs(l_norm))) <= 0.95


def test_word_error_rate_catches_missing_and_wrong_words():
    assert word_error_rate("Mr. Bennet went home.", "mr bennet went home") == 0.0
    assert word_error_rate("one two three four", "one two four") == pytest.approx(0.25)
    assert word_error_rate("one two three four", "one five three six") == pytest.approx(0.5)


@dataclass
class _RetryTTS:
    precision: str = "int8"
    calls: int = 0

    def plan(self, phonemes: str, parts: tuple[tuple[str, float], ...], speed: float = 1.0) -> Plan:
        return Plan(
            features=np.array([speed], dtype=np.float32),
            pitch=np.full((1, 20), 200.0, dtype=np.float32),
            loudness=np.ones((1, 20), dtype=np.float32),
            durations=np.full(5, 4, dtype=np.int64),
            style=np.zeros((1, 256), dtype=np.float32),
        )

    def render(self, plan: Plan) -> np.ndarray:
        self.calls += 1
        # Second retry yields 440 Hz (the "clean" take our fake checker recognises).
        freq = 440.0 if self.calls >= 2 else 220.0
        return _sine(freq=freq, amp=0.15)


class _FakeChecker:
    def transcribe(self, audio: np.ndarray, rate: int = RATE) -> str:
        if not len(audio):
            return ""
        # Detect dominant frequency (>330 Hz means the clean take).
        spec = np.abs(np.fft.rfft(audio))
        peak_hz = float(np.argmax(spec)) * rate / len(audio)
        if peak_hz >= 330.0:
            return "My dear Mr Bennet"
        return "My wrong words"


def test_check_and_retry_flags_and_improves_bad_line(tmp_path):
    voice = Voice("bm_george", (("bm_george", 1.0),), "M", "british", 104.0, 14.0)
    pieces = [Piece(0, 0, 0, 19, "My dear Mr. Bennet.", None, None)]
    jobs = make_jobs(pieces, ["mˈI dˈɪə mˈɪstə bˈɛnɪt."], lambda _: voice)
    cache = AudioCache(tmp_path / "cache")
    # Write a deliberately "broken" quiet clip so the fake checker hears wrong words.
    cache.write(jobs[0].key("int8"), _sine(amp=0.10))

    tts = _RetryTTS()
    res = check_and_retry(jobs, cache, tts, _FakeChecker(), max_wer=0.25, retries=2)
    assert res.checked == 1
    assert res.flagged == 1
    assert res.retried == 1
    assert res.improved == 1
    assert res.mean_wer == 0.0


def test_voice_consistency_flags_wrong_voice_outlier():
    same_a = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
    same_b = np.array([0.98, -0.05, 0.02, 0.0], dtype=np.float32)
    same_c = np.array([0.99, 0.0, -0.04, 0.0], dtype=np.float32)
    impostor = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    res = check_embeddings_consistency({"Alice": [same_a, same_b, same_c, impostor]}, threshold=0.6)
    assert res["Alice"].outliers == [3]
    assert res["Alice"].min_similarity < 0.6


def test_export_mp3_m4b_and_timings(tmp_path):
    ch1_wav = tmp_path / "ch1.flac"
    ch2_wav = tmp_path / "ch2.flac"
    sf.write(str(ch1_wav), _sine(220.0, 1.0), RATE)
    sf.write(str(ch2_wav), _sine(330.0, 1.0), RATE)

    mp3 = export_chapter_mp3(ch1_wav, tmp_path / "ch1.mp3", title="Chapter 1", author="Jane Austen")
    assert mp3.exists() and mp3.stat().st_size > 1000

    m4b = export_m4b(
        [ChapterAudio("Chapter 1", ch1_wav, 1.0), ChapterAudio("Chapter 2", ch2_wav, 1.0)],
        tmp_path / "book.m4b",
        title="Sample Book",
        author="Jane Austen",
    )
    assert m4b.exists() and m4b.stat().st_size > 1000

    # Verify ffmpeg reads metadata & chapters from the exported .m4b.
    proc = subprocess.run(
        [find_ffmpeg(), "-hide_banner", "-i", str(m4b), "-f", "ffmetadata", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "title=Sample Book" in proc.stdout
    assert "artist=Jane Austen" in proc.stdout
    assert "title=Chapter 1" in proc.stdout and "title=Chapter 2" in proc.stdout

    tpath = write_timings([Timing(0, None, None, 0.5, 1.5)], tmp_path / "timings.json")
    loaded = json.loads(tpath.read_text(encoding="utf-8"))
    assert loaded == [{"piece": 0, "quote": None, "speaker": None, "start": 0.5, "end": 1.5}]
