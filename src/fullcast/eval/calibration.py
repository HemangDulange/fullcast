"""How well do confidence scores match reality?"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def reliability(conf: Sequence[float], right: Sequence[bool], bins: int = 10) -> dict[str, object]:
    """Expected calibration error, Brier score, and one row per equal-width confidence bin."""
    c, r = np.asarray(conf, dtype=float), np.asarray(right, dtype=float)
    rows = []
    error = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (c >= lo) & ((c < hi) if b < bins - 1 else (c <= hi))
        if m.any():
            said, was = float(c[m].mean()), float(r[m].mean())
            error += abs(said - was) * float(m.mean())
            rows.append(
                {
                    "from": round(lo, 2),
                    "to": round(hi, 2),
                    "lines": int(m.sum()),
                    "confidence": round(said, 4),
                    "accuracy": round(was, 4),
                }
            )
    return {"ece": round(error, 4), "brier": round(float(((c - r) ** 2).mean()), 4), "bins": rows}


def review_curve(
    conf: Sequence[float], right: Sequence[bool], shares: Sequence[float] = (0.05, 0.1, 0.2, 0.3)
) -> dict[str, float]:
    """Accuracy of the lines left after a person checks the least sure share of them."""
    c, r = np.asarray(conf, dtype=float), np.asarray(right, dtype=float)
    order = np.argsort(c, kind="stable")
    return {f"{int(s * 100)}%": round(float(r[order[int(len(r) * s) :]].mean()), 4) for s in shares}
