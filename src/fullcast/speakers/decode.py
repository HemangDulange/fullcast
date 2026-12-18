"""Conversation step: decide a whole chapter's speakers together instead of line by line.

The ranker gives each line a score per character and two "same speaker as one line back / two lines back"
scores. Lines form a second-order chain: who speaks depends on the last two speakers, which is how A-B-A-B
turn-taking shows up. Forward-backward gives the probability of every speaker for every line given the
whole conversation; the most probable one is the answer and its calibrated probability the confidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
# Evidence so direct that it is also weighed here: 99 percent of "said Tom" tags name the right speaker on
# the validation novels, more than the ranker alone manages on such lines.
CLUES = (
    "tag_verb_known", "tag_after", "tag_before", "lead_in", "tag_pronoun_clashes", "tag_is_i", "called_in_line",
    "called_in_previous", "lead_subject", "noun_fits", "noun_clashes", "relative", "spoken_to_fits", "spoken_to_clashes", "answered_by_relative",
)  # fmt: skip
KEEP = 8  # speakers kept per line; the rest have almost no probability


@dataclass(slots=True)
class LineScores:
    """The ranker's view of one line."""

    people: list[int]
    scores: list[float]  # log-probabilities over ``people``
    same1: float  # logit: same speaker as the previous line
    same2: float  # logit: same speaker as the line before that
    gap: int  # paragraphs since the previous line (0 = same paragraph), large at a chapter start
    fixed: int | None = None  # a speaker the reader has confirmed
    clues: list[list[float]] = field(default_factory=list)  # for each of ``people``, the CLUES below


@dataclass(slots=True)
class ChainWeights:
    """Fitted on the validation novels by bench/phase2_validate.py."""

    unary: float = 1.0
    pair1: float = 0.6
    pair2: float = 0.4
    same: list[float] = field(default_factory=lambda: [1.0, -1.0, 0.0])  # by gap: same, next, farther
    back: list[float] = field(default_factory=lambda: [0.0, 0.3, 0.0])
    clue: list[float] = field(default_factory=lambda: [0.0] * len(CLUES))
    knots_x: list[float] = field(default_factory=lambda: [0.0, 1.0])  # calibration curve
    knots_y: list[float] = field(default_factory=lambda: [0.0, 1.0])

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def calibrate(self, p: float) -> float:
        return float(np.interp(p, self.knots_x, self.knots_y))


@dataclass(slots=True)
class Decision:
    speaker: int | None
    confidence: float
    ranking: list[tuple[int, float]]  # best first, probabilities over the kept speakers


def _logsumexp(a: Array, axis: int) -> Array:
    top = a.max(axis=axis, keepdims=True)
    return np.asarray(np.log(np.exp(a - top).sum(axis=axis)) + top.squeeze(axis), dtype=np.float64)


def line_totals(ln: LineScores, w: ChainWeights) -> list[float]:
    """What one line says about each candidate on its own: the ranker's score plus the weighed clues."""
    out = [w.unary * x for x in ln.scores]
    if ln.clues:
        out = [
            x + sum(a * b for a, b in zip(w.clue, c, strict=True)) for x, c in zip(out, ln.clues, strict=True)
        ]
    return out


def marginals(lines: Sequence[LineScores], w: ChainWeights) -> tuple[list[list[int]], list[Array]]:
    """Posterior log-probabilities of the kept speakers of each line."""
    kept: list[list[int]] = []
    unary: list[Array] = []
    for ln in lines:
        totals = line_totals(ln, w)
        order = sorted(range(len(ln.people)), key=lambda i: -totals[i])[:KEEP]
        people = [ln.people[i] for i in order]
        u = np.array([totals[i] for i in order], dtype=np.float64)
        if ln.fixed is not None:
            people, u = [ln.fixed], np.zeros(1)
        if not people:
            people, u = [-1], np.zeros(1)
        kept.append(people)
        unary.append(u)
    n = len(lines)
    if n == 0:
        return [], []

    def step(j: int) -> Array:
        """Transition scores, shape (two back, one back, now)."""
        now = np.array(kept[j])
        one = np.array(kept[j - 1])
        two = np.array(kept[j - 2]) if j >= 2 else np.array([-2])
        g = min(lines[j].gap, 2)
        far = lines[j].gap > 12
        s1 = (one[:, None] == now[None]).astype(float)
        s2 = (two[:, None] == now[None]).astype(float) if j >= 2 else np.zeros((1, len(now)))
        a = 0.0 if far else w.pair1 * lines[j].same1 + w.same[g]
        b = 0.0 if far else w.pair2 * lines[j].same2 + w.back[g]
        return np.asarray(a * s1[None] + b * s2[:, None], dtype=np.float64)

    if n == 1:
        return kept, [unary[0] - _logsumexp(unary[0][None], 1)[0]]
    # alpha[j] over (speaker j-1, speaker j)
    trans = [np.zeros(0)] + [step(j) for j in range(1, n)]
    alpha: list[Array] = [np.zeros(0)] * n
    alpha[1] = unary[0][:, None] + unary[1][None] + trans[1][0]
    for j in range(2, n):
        alpha[j] = _logsumexp(alpha[j - 1][:, :, None] + trans[j], 0) + unary[j][None]
    beta: list[Array] = [np.zeros(0)] * n
    beta[n - 1] = np.zeros((len(kept[n - 2]), len(kept[n - 1])))
    for j in range(n - 2, 0, -1):
        beta[j] = _logsumexp(trans[j + 1] + unary[j + 1][None, None] + beta[j + 1][None], 2)
    out: list[Array] = []
    for j in range(n):
        joint = alpha[max(j, 1)] + beta[max(j, 1)]
        m = _logsumexp(joint, 1) if j == 0 else _logsumexp(joint, 0)
        out.append(m - _logsumexp(m[None], 1)[0])
    return kept, out


def decode(lines: Sequence[LineScores], w: ChainWeights) -> list[Decision]:
    kept, post = marginals(lines, w)
    out = []
    for ln, people, logp in zip(lines, kept, post, strict=True):
        p = np.exp(logp)
        order = [int(i) for i in np.argsort(-p, kind="stable")]
        if ln.fixed is not None:
            out.append(Decision(ln.fixed, 1.0, [(ln.fixed, 1.0)]))
            continue
        best = people[order[0]]
        if best < 0:
            out.append(Decision(None, 0.0, []))
            continue
        out.append(Decision(best, w.calibrate(float(p[order[0]])), [(people[i], float(p[i])) for i in order]))
    return out
