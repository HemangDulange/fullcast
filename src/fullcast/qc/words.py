"""Transcribe rendered speech to catch missing or wrong words and retry bad lines."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from fullcast.judge.voiceprint import resample
from fullcast.speech.expression import shape_audio, shape_pitch
from fullcast.speech.kokoro import RATE, Kokoro
from fullcast.speech.render import LEVEL, AudioCache, Job, speech_level, trim

Audio = NDArray[np.float32]
_NON_WORD = re.compile(r"[^\w\s']", re.UNICODE)


def normalise_text(text: str) -> list[str]:
    """Lowercase and strip punctuation/underscores into plain word tokens for comparison."""
    cleaned = _NON_WORD.sub(" ", text.replace("_", " ").replace("’", "'").lower())
    return [t.strip("'") for t in cleaned.split() if t.strip("'")]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein word error rate between ``reference`` and ``hypothesis``."""
    ref = normalise_text(reference)
    hyp = normalise_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / len(ref)


class Transcriber(Protocol):
    def transcribe(self, audio: Audio, rate: int = RATE) -> str: ...


class WhisperChecker:
    """``faster-whisper`` wrapper that always passes a 16 kHz float32 array (never a file path)."""

    def __init__(self, model_size: str = "tiny.en"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio: Audio, rate: int = RATE) -> str:
        wave = resample(audio, rate, 16000).astype(np.float32)
        if not len(wave):
            return ""
        segments, _ = self.model.transcribe(wave, language="en", vad_filter=False, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()


@dataclass(slots=True)
class WordCheckResult:
    checked: int
    flagged: int
    retried: int
    improved: int
    mean_wer: float
    worst_lines: list[tuple[int, float, str, str]]  # (piece_index, wer, expected, heard)


def check_and_retry(
    jobs: Sequence[Job],
    cache: AudioCache,
    tts: Kokoro | None,
    checker: Transcriber,
    max_wer: float = 0.30,
    retries: int = 2,
) -> WordCheckResult:
    """Transcribe each cached piece; retry failing pieces when ``tts`` is provided, keeping the best take."""
    wers: list[float] = []
    worst: list[tuple[int, float, str, str]] = []
    flagged = 0
    retried = 0
    improved = 0
    precision = tts.precision if tts is not None else "int8"

    for j in jobs:
        key = j.key(precision)
        if not cache.has(key):
            continue
        best_audio = cache.read(key)
        heard = checker.transcribe(best_audio, RATE)
        best_wer = word_error_rate(j.piece.text, heard)
        if best_wer > max_wer:
            flagged += 1
            if tts is not None:
                retried += 1
                orig_wer = best_wer
                for attempt in range(1, retries + 1):
                    # Slight pace perturbation avoids identical synthesis on retry.
                    pace = float(np.clip(j.delivery.pace * (1.0 - 0.04 * attempt), 0.88, 1.12))
                    plan = shape_pitch(tts.plan(j.phonemes, j.voice.parts, pace), j.delivery)
                    cand = trim(tts.render(plan))
                    lvl = speech_level(cand)
                    if lvl > -60:
                        cand = cand * float(10 ** ((LEVEL - lvl) / 20))
                    cand = shape_audio(cand, j.delivery, seed=int(key[:8], 16) + attempt)
                    cand_heard = checker.transcribe(cand, RATE)
                    cand_wer = word_error_rate(j.piece.text, cand_heard)
                    if cand_wer < best_wer:
                        best_wer, best_audio, heard = cand_wer, cand, cand_heard
                if best_wer < orig_wer:
                    cache.write(key, best_audio)
                    improved += 1
        wers.append(best_wer)
        if best_wer > max_wer:
            worst.append((j.piece.index, round(best_wer, 3), j.piece.text, heard))

    worst.sort(key=lambda x: -x[1])
    mean_wer = float(np.mean(wers)) if wers else 0.0
    return WordCheckResult(len(wers), flagged, retried, improved, round(mean_wer, 4), worst[:10])
