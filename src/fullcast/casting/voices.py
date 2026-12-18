"""The voices that can be cast: the voice model's own English voices and blends of two of them.

Pitch, pace and the distances between voices are measured from audio by bench/measure_voices.py and kept in
voice_bank.json. No voice is made from a recording of a real person.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Voice:
    id: str  # "bf_emma" or "bf_emma+bf_alice"
    parts: tuple[tuple[str, float], ...]  # (model voice, share); shares add up to 1
    gender: str
    accent: str  # "british" or "american"
    pitch: float  # median, in Hz
    pace: float  # phonemes per second


class VoiceBank:
    def __init__(self, voices: list[Voice], prints: NDArray[np.float32]):
        self.voices = voices
        self.index = {v.id: i for i, v in enumerate(voices)}
        unit = prints / np.linalg.norm(prints, axis=1, keepdims=True)
        self.similarity: NDArray[np.float64] = np.asarray(unit @ unit.T, dtype=np.float64)

    def __getitem__(self, voice_id: str) -> Voice:
        return self.voices[self.index[voice_id]]

    def distance(self, a: str, b: str) -> float:
        """0 for the same voice; about 1 for voices with nothing in common."""
        return float(1 - self.similarity[self.index[a], self.index[b]])


@lru_cache(maxsize=1)
def voice_bank() -> VoiceBank:
    raw = json.loads(
        resources.files("fullcast.casting").joinpath("voice_bank.json").read_text(encoding="utf-8")
    )
    voices = [
        Voice(
            v["id"],
            tuple((p, float(s)) for p, s in v["parts"]),
            v["gender"],
            v["accent"],
            v["pitch"],
            v["pace"],
        )
        for v in raw["voices"]
    ]
    return VoiceBank(voices, np.asarray([v["print"] for v in raw["voices"]], dtype=np.float32))
