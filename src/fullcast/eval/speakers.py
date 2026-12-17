"""Score speaker attribution on annotated quotes."""

from __future__ import annotations

import random
from collections.abc import Sequence

from fullcast.data.pdnc import GoldNovel

KINDS = ("named", "pronoun", "unattributed")


def tally(gold: GoldNovel, predicted: Sequence[int | None]) -> dict[str, list[int]]:
    """[right, total] overall and per kind. Quotes by a group or an unknowable speaker are left out."""
    out = {k: [0, 0] for k in ("all", *KINDS)}
    for q, p in zip(gold.quotes, predicted, strict=True):
        if q.speaker is None:
            continue
        for k in ("all", q.kind):
            if k in out:
                out[k][0] += p == q.speaker
                out[k][1] += 1
    return out


def ratio(pair: Sequence[int]) -> float:
    return round(pair[0] / pair[1], 4) if pair[1] else 0.0


def summarise(per_novel: dict[str, dict[str, list[int]]]) -> dict[str, object]:
    """Pooled over quotes (micro) and averaged over novels (macro), each also per kind."""
    total = {k: [sum(t[k][i] for t in per_novel.values()) for i in (0, 1)] for k in ("all", *KINDS)}
    return {
        "micro": {k: ratio(v) for k, v in total.items()},
        "macro": round(sum(ratio(t["all"]) for t in per_novel.values()) / len(per_novel), 4),
        "quotes": {k: v[1] for k, v in total.items()},
        "per_novel": {n: {k: ratio(v) for k, v in t.items()} for n, t in per_novel.items()},
    }


def bootstrap_interval(
    values: dict[str, Sequence[float]], rounds: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Interval for a pooled mean when novels, then quotes within them, are resampled.

    Quotes in one book are not independent, so resampling only quotes would give intervals that are
    too narrow. ``values`` maps a novel to its per-quote scores (0/1, or a difference of two systems).
    """
    import numpy as np

    rng = random.Random(seed)
    names = sorted(values)
    arrays = {n: np.asarray(values[n], dtype=np.float64) for n in names}
    gen = np.random.default_rng(seed)
    means = []
    for _ in range(rounds):
        total = 0.0
        count = 0
        for _ in names:
            a = arrays[names[rng.randrange(len(names))]]
            total += float(a[gen.integers(0, len(a), len(a))].sum())
            count += len(a)
        means.append(total / count)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return round(float(lo), 4), round(float(hi), 4)
