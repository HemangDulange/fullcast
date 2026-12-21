"""Evening out loudness and detecting/repairing isolated clicks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float32]


def loudness_db(audio: Audio, frame_size: int = 480) -> float:
    """Active-speech RMS level in dB."""
    if len(audio) < frame_size:
        return -90.0
    frames = audio[: len(audio) // frame_size * frame_size].reshape(-1, frame_size)
    power = (frames.astype(np.float64) ** 2).mean(1)
    active = power[power > max(1e-8, float(np.max(power)) * 0.01)]
    return float(10.0 * np.log10(active.mean())) if len(active) else -90.0


def normalise_loudness(audio: Audio, target_db: float = -20.0, peak_limit: float = 0.95) -> Audio:
    """Scale active speech toward ``target_db`` while capping peak amplitude at ``peak_limit``."""
    level = loudness_db(audio)
    if level <= -60.0 or not len(audio):
        return audio.copy()
    gain = float(10.0 ** ((target_db - level) / 20.0))
    out = audio.astype(np.float64) * gain
    peak = float(np.max(np.abs(out)))
    if peak > peak_limit:
        out *= peak_limit / peak
    return out.astype(np.float32)


def detect_clicks(audio: Audio, ratio: float = 10.0, min_jump: float = 0.15) -> list[int]:
    """Return sample indices where a sharp isolated spike stands out from its local neighbours."""
    n = len(audio)
    if n < 7:
        return []
    x = audio.astype(np.float64)
    # Second-order difference strongly isolates single/few-sample clicks from smooth waveforms.
    d2 = np.abs(x[2:] - 2.0 * x[1:-1] + x[:-2])
    floor = float(np.median(d2))
    # Compare each point to the median of its nearby neighbourhood (window 11) via simple edge padding.
    pad = 5
    local_base = max(floor, 1e-4)
    clicks: list[int] = []
    for i in np.flatnonzero(d2 > max(min_jump, ratio * local_base)):
        ii = int(i)
        idx = ii + 1
        lo, hi = max(0, ii - pad), min(len(d2), ii + pad + 1)
        nb = np.delete(d2[lo:hi], ii - lo)
        nb_med = max(float(np.median(nb)), 1e-4) if len(nb) else local_base
        if d2[ii] > max(min_jump, ratio * nb_med):
            clicks.append(idx)
    return clicks


def remove_clicks(audio: Audio, ratio: float = 10.0, min_jump: float = 0.15) -> tuple[Audio, int]:
    """Linearly interpolate across detected click samples. Returns ``(repaired_audio, num_clicks)``."""
    clicks = detect_clicks(audio, ratio=ratio, min_jump=min_jump)
    if not clicks:
        return audio.copy(), 0
    out = audio.copy()
    bad = set(clicks)
    n = len(out)
    # Group contiguous click indices so multi-sample pops interpolate cleanly from good edges.
    sorted_clicks = sorted(bad)
    i = 0
    while i < len(sorted_clicks):
        start = sorted_clicks[i]
        end = start
        while i + 1 < len(sorted_clicks) and sorted_clicks[i + 1] == end + 1:
            i += 1
            end = sorted_clicks[i]
        left = start - 1
        right = end + 1
        if left >= 0 and right < n:
            out[start : end + 1] = np.linspace(out[left], out[right], end - start + 3, dtype=np.float32)[1:-1]
        elif left >= 0:
            out[start : end + 1] = out[left]
        elif right < n:
            out[start : end + 1] = out[right]
        i += 1
    return out, len(sorted_clicks)
