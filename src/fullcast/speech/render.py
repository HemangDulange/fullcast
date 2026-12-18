"""Speak a script piece by piece, with a cache, so work can stop and resume at any point.

A piece is cached under a key made of its phonemes, voice, delivery and model. Changing one character's
voice therefore regenerates that character's pieces and nothing else. Audio is written to disk as it is
made; a whole chapter is never held in memory.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fullcast.casting.voices import Voice
from fullcast.speech.expression import Delivery, delivery, shape_audio, shape_pitch
from fullcast.speech.kokoro import FRAME, RATE, Audio, Kokoro
from fullcast.speech.script import Piece

CACHE_VERSION = 1
LEVEL = -21.0  # dB, the speaking level every voice is brought to before emotion changes it
BATCH = 24  # pieces planned before switching to the rendering part of the model


@dataclass(slots=True)
class Job:
    piece: Piece
    phonemes: str
    voice: Voice
    delivery: Delivery

    def key(self, precision: str) -> str:
        body = [CACHE_VERSION, precision, self.phonemes, self.voice.parts, asdict(self.delivery)]
        return hashlib.sha256(json.dumps(body, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]


class AudioCache:
    def __init__(self, folder: Path):
        self.folder = folder

    def path(self, key: str) -> Path:
        return self.folder / key[:2] / f"{key}.flac"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def read(self, key: str) -> Audio:
        import soundfile as sf

        audio, rate = sf.read(str(self.path(key)), dtype="float32")
        assert rate == RATE
        return np.asarray(audio, dtype=np.float32)

    def write(self, key: str, audio: Audio) -> None:
        import soundfile as sf

        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        sf.write(str(tmp), audio, RATE, format="FLAC", subtype="PCM_16")
        tmp.replace(path)  # a file under its final name is always complete


def speech_level(audio: Audio) -> float:
    """RMS level in dB of the parts where somebody is speaking."""
    if len(audio) < 480:
        return -90.0
    frames = audio[: len(audio) // 480 * 480].reshape(-1, 480)
    power = (frames.astype(np.float64) ** 2).mean(1)
    active = power[power > max(1e-8, float(np.max(power)) * 0.01)]
    return float(10 * np.log10(active.mean())) if len(active) else -90.0


def trim(audio: Audio, keep: float = 0.02) -> Audio:
    """Cut silence at both ends and fade the last few milliseconds, so pieces join without clicks."""
    if not len(audio):
        return audio
    loud = np.flatnonzero(np.abs(audio) > max(0.004, 0.02 * float(np.max(np.abs(audio)))))
    if not len(loud):
        return audio[:0]
    pad = int(keep * RATE)
    out = audio[max(0, int(loud[0]) - pad) : min(len(audio), int(loud[-1]) + 3 * pad)].copy()
    n = min(int(0.006 * RATE), len(out) // 2)
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


def make_jobs(
    pieces: Iterable[Piece],
    phonemes: Sequence[str],
    voice_of: Callable[[int | None], Voice],
    expressiveness: float = 1.0,
) -> list[Job]:
    """Pieces that come out without any sound, such as a stray dash, are left out."""
    jobs = []
    for p, ph in zip(pieces, phonemes, strict=True):
        if ph.strip(" .,!?;:—…'()"):
            jobs.append(Job(p, ph, voice_of(p.speaker), delivery(p.emotion, p.strength, expressiveness)))
    return jobs


def speak(
    jobs: Sequence[Job],
    tts: Kokoro,
    cache: AudioCache,
    progress: Callable[[int, int], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> int:
    """Make the audio that is not cached yet. Returns how many pieces were generated."""
    missing: dict[str, Job] = {}
    for j in jobs:
        key = j.key(tts.precision)
        if key not in missing and not cache.has(key):
            missing[key] = j
    todo = list(missing.items())
    made = 0
    for i in range(0, len(todo), BATCH):
        if stop and stop():
            break
        plans = []
        for key, j in todo[i : i + BATCH]:
            plan = tts.plan(j.phonemes, j.voice.parts, j.delivery.pace)
            plans.append((key, j, shape_pitch(plan, j.delivery)))
        for key, j, plan in plans:
            audio = trim(tts.render(plan))
            level = speech_level(audio)
            if level > -60:
                audio = audio * float(10 ** ((LEVEL - level) / 20))
            cache.write(key, shape_audio(audio, j.delivery, seed=int(key[:8], 16)))
            made += 1
            if progress:
                progress(made, len(todo))
    return made


@dataclass(slots=True)
class Timing:
    """Where a piece ended up in the finished chapter, in seconds."""

    piece: int
    quote: int | None
    speaker: int | None
    start: float
    end: float


def join(
    jobs: Sequence[Job], precision: str, cache: AudioCache, target: Path, first_pause: float = 0.5
) -> list[Timing]:
    """Write the pieces and their pauses to one audio file, reading one piece at a time."""
    import soundfile as sf

    timings: list[Timing] = []
    at = 0
    tmp = target.with_suffix(".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(tmp), "w", RATE, 1, format="FLAC", subtype="PCM_16") as out:

        def silence(seconds: float) -> None:
            nonlocal at
            n = round(seconds * RATE)
            out.write(np.zeros(n, dtype=np.float32))
            at += n

        silence(first_pause)
        for j in jobs:
            audio = cache.read(j.key(precision))
            out.write(audio)
            timings.append(
                Timing(
                    j.piece.index,
                    j.piece.quote,
                    j.piece.speaker,
                    round(at / RATE, 3),
                    round((at + len(audio)) / RATE, 3),
                )
            )
            at += len(audio)
            silence(j.piece.pause * (j.delivery.pause if j.piece.pause < 1 else 1.0))
    tmp.replace(target)
    return timings


def expected_seconds(durations: np.ndarray) -> float:
    return float(durations.sum()) * FRAME / RATE
