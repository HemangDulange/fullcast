"""Everyday emotion with the main voice model: melody, loudness, breath, tone colour, pace and pauses.

The pitch curve is edited inside the voice model, before any audio exists, so there are no processing
artefacts. Pace changes stay within 12 percent: slowing down is not what makes speech sad.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from fullcast.speech.kokoro import FRAME, RATE, Audio, Plan

MAX_PACE_CHANGE = 0.12


@dataclass(frozen=True, slots=True)
class Delivery:
    shift: float = 0.0  # semitones added to the whole melody
    span: float = 1.0  # how wide the melody swings around its middle
    gain: float = 0.0  # dB
    pace: float = 1.0  # above 1 is faster
    breath: float = 0.0  # share of breath noise, 0 to 1
    bright: float = 0.0  # dB of tilt at high frequencies: tense voices are brighter, soft ones darker
    tremble: float = 0.0  # semitones of 5.5 Hz wavering
    rise: float = 0.0  # semitones the melody lifts over the last third
    pause: float = 1.0


FULL: dict[str, Delivery] = {
    "neutral": Delivery(),
    "angry": Delivery(1.2, 1.35, 3.5, 1.08, 0.0, 4.0, 0.0, 0.0, 0.8),
    "sad": Delivery(-1.6, 0.60, -3.0, 0.92, 0.30, -3.0, 0.15, -0.8, 1.35),
    "happy": Delivery(2.0, 1.45, 1.5, 1.06, 0.0, 2.0, 0.0, 0.5, 0.9),
    "afraid": Delivery(2.2, 1.10, -1.0, 1.08, 0.40, 0.0, 0.45, 0.5, 1.0),
    "surprised": Delivery(2.4, 1.55, 1.5, 1.03, 0.05, 1.5, 0.0, 2.0, 1.0),
    "tender": Delivery(-0.6, 0.80, -3.5, 0.93, 0.40, -3.5, 0.0, -0.3, 1.2),
    "sarcastic": Delivery(-0.4, 1.30, 0.0, 0.93, 0.0, 0.5, 0.0, -1.2, 1.1),
}


def delivery(emotion: str, strength: float, expressiveness: float = 1.0) -> Delivery:
    """Scale the full-strength setting. ``expressiveness``: 0 calm narrator, 1 normal, 1.5 dramatic."""
    k = float(np.clip(strength, 0, 1)) * float(np.clip(expressiveness, 0, 1.5))
    if emotion == "neutral" or k == 0:
        return Delivery()
    # Even a mild feeling should be audible, so the scale rises quickly at first.
    k = k**0.7
    f = FULL[emotion]
    low, high = 1 - MAX_PACE_CHANGE, 1 + MAX_PACE_CHANGE
    return Delivery(
        f.shift * k, 1 + (f.span - 1) * k, f.gain * k, float(np.clip(1 + (f.pace - 1) * k, low, high)), min(0.6, f.breath * k),
        f.bright * k, f.tremble * k, f.rise * k, 1 + (f.pause - 1) * k,
    )  # fmt: skip


def shape_pitch(plan: Plan, d: Delivery) -> Plan:
    """Edit the melody the model has planned. Values near zero are unvoiced and stay as they are."""
    if d.shift == 0 and d.span == 1 and d.tremble == 0 and d.rise == 0:
        return plan
    f0 = plan.pitch.astype(np.float64).copy()
    voiced = f0 > 50
    if voiced.sum() < 4:
        return plan
    log = np.log2(f0[voiced])
    middle = float(np.median(log))
    n = f0.shape[-1]
    t = np.broadcast_to(np.arange(n) * (FRAME / 2) / RATE, f0.shape)[voiced]
    place = np.broadcast_to(np.linspace(0, 1, n), f0.shape)[voiced]
    out = middle + (log - middle) * d.span + d.shift / 12
    out += d.tremble / 12 * np.sin(2 * np.pi * 5.5 * t)
    out += d.rise / 12 * np.clip((place - 0.67) / 0.33, 0, 1)
    f0[voiced] = np.clip(2**out, 55, 600)
    return replace(plan, pitch=f0.astype(np.float32))


def shape_audio(audio: Audio, d: Delivery, seed: int = 0) -> Audio:
    """Loudness, brightness and breath, applied gently to the finished audio."""
    if d.gain == 0 and d.breath == 0 and d.bright == 0:
        return audio
    from scipy.signal import butter, lfilter, sosfilt

    x = audio.astype(np.float64)
    if d.bright:
        low = lfilter([1 - 0.75], [1, -0.75], x)  # one-pole split near 1.1 kHz
        x = low + (x - low) * 10 ** (d.bright / 20)
    if d.breath:
        rng = np.random.default_rng(seed)
        sos = butter(2, [1500, 8000], "bandpass", fs=RATE, output="sos")
        noise = sosfilt(sos, rng.standard_normal(len(x)))
        width = int(0.02 * RATE)
        envelope = np.sqrt(np.convolve(x**2, np.ones(width) / width, "same") + 1e-12)
        x = x * (1 - 0.25 * d.breath) + noise * envelope * 0.28 * d.breath
    x *= 10 ** (d.gain / 20)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.98:
        x *= 0.98 / peak
    return x.astype(np.float32)
