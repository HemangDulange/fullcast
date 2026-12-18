"""Carry emotion through a scene.

A line is read by the model on its own words and surroundings. Here that reading is combined with what
came just before: how the same person last spoke in this scene, the mood of the last few lines, and how
this person usually speaks to the other one. The clearer a line is by itself, the less the past counts, so
a feeling lasts until the text gives a reason to change it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fullcast.emotion import EMOTIONS

Array = NDArray[np.float64]
NEUTRAL = EMOTIONS.index("neutral")


@dataclass(frozen=True, slots=True)
class SceneWeights:
    """Chosen on the tuning lines by bench/phase3_tune.py."""

    own: float = 0.3  # the speaker's last line in this scene
    mood: float = 0.1  # everyone's last few lines
    bond: float = 0.1  # how this speaker has spoken to this listener so far
    unsure: float = 0.35  # below this probability the line falls back to neutral
    gain: float = 1.0  # strength = gain * raw + offset
    offset: float = 0.0


@dataclass(slots=True)
class Feeling:
    emotion: str
    strength: float  # 0 to 1
    confidence: float  # probability of ``emotion``
    probabilities: list[float]  # over EMOTIONS


def settle(
    probs: Array, strength: Array, speakers: Sequence[int | None], scenes: Sequence[int], w: SceneWeights
) -> list[Feeling]:
    """One feeling per line. ``scenes`` gives lines of one scene the same number."""
    out: list[Feeling] = []
    flat = np.full(len(EMOTIONS), 1 / len(EMOTIONS))
    last: dict[int, tuple[int, Array]] = {}
    recent: list[Array] = []
    bonds: dict[tuple[int, int], Array] = {}
    scene: int | None = None
    previous: int | None = None
    for i, p in enumerate(probs):
        if scenes[i] != scene:
            scene, last, recent, previous = scenes[i], {}, [], None
        who = speakers[i]
        prior = np.zeros(len(EMOTIONS))
        if who is not None and who in last:
            when, before = last[who]
            prior += w.own * 0.8 ** (i - when - 1) * np.log(0.9 * before + 0.1 * flat)
        if recent:
            prior += w.mood * np.log(0.8 * np.mean(recent[-4:], axis=0) + 0.2 * flat)
        pair = (who, previous) if who is not None and previous is not None and previous != who else None
        if pair in bonds:
            prior += w.bond * np.log(0.7 * bonds[pair] + 0.3 * flat)  # type: ignore[index]
        # A line that is clear by itself barely listens to the past.
        doubt = 1.0 - float(np.max(p))
        z = np.log(np.maximum(p, 1e-6)) + doubt * prior * 2
        q = np.exp(z - np.max(z))
        q /= q.sum()
        out.append(_feeling(q, float(strength[i]), w))
        if who is not None:
            last[who] = (i, q)
            previous_pair = pair
            if previous_pair is not None:
                old = bonds.get(previous_pair)  # type: ignore[arg-type]
                bonds[previous_pair] = q if old is None else 0.8 * old + 0.2 * q  # type: ignore[index]
        recent.append(q)
        previous = who
    return out


def _feeling(q: Array, raw: float, w: SceneWeights) -> Feeling:
    best = int(np.argmax(q))
    sure = float(q[best])
    power = float(np.clip(w.gain * raw + w.offset, 0.0, 1.0))
    if sure < w.unsure:
        return Feeling("neutral", round(min(power, 0.2), 2), float(q[NEUTRAL]), [float(x) for x in q])
    if best == NEUTRAL:
        power = min(power, 0.3)
    return Feeling(EMOTIONS[best], round(power, 2), sure, [float(x) for x in q])
