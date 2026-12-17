"""Score quote detection against PDNC."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from fullcast.data.pdnc import GoldQuote
from fullcast.text.model import Quote, Span


@dataclass(slots=True)
class Counts:
    found: int = 0  # predicted parts that match an annotated part
    predicted: int = 0
    matched: int = 0  # annotated parts that were found
    gold: int = 0

    def add(self, other: Counts) -> None:
        self.found += other.found
        self.predicted += other.predicted
        self.matched += other.matched
        self.gold += other.gold

    def scores(self) -> dict[str, float | int]:
        p = self.found / self.predicted if self.predicted else 0.0
        r = self.matched / self.gold if self.gold else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), **asdict(self)}


def _parts(quotes: list[Quote] | list[GoldQuote]) -> list[Span]:
    return sorted((p for q in quotes for p in q.parts), key=lambda s: s.start)


def exact(pred: list[Quote], gold: list[GoldQuote], slack: int = 2) -> Counts:
    """A part counts only if both ends are within ``slack`` characters of the annotation."""
    p, g = _parts(pred), _parts(gold)
    by_start: dict[int, list[int]] = {}
    for s in g:
        by_start.setdefault(s.start, []).append(s.end)

    used = 0
    for s in p:
        if any(
            abs(e - s.end) <= slack for d in range(-slack, slack + 1) for e in by_start.get(s.start + d, [])
        ):
            used += 1
    return Counts(used, len(p), min(used, len(g)), len(g))


def overlap(pred: list[Quote], gold: list[GoldQuote]) -> Counts:
    """A part counts if it shares more than half of the shorter span with a part on the other side."""
    p, g = _parts(pred), _parts(gold)

    def hits(xs: list[Span], ys: list[Span]) -> int:
        n = j = 0
        for x in xs:
            while j < len(ys) and ys[j].end <= x.start:
                j += 1
            k = j
            while k < len(ys) and ys[k].start < x.end:
                shared = min(x.end, ys[k].end) - max(x.start, ys[k].start)
                if shared * 2 > min(x.end - x.start, ys[k].end - ys[k].start):
                    n += 1
                    break
                k += 1
        return n

    return Counts(hits(p, g), len(p), hits(g, p), len(g))


def same_line(pred: list[Quote], gold: list[GoldQuote]) -> tuple[int, int]:
    """Of the annotated quotes made of several parts, how many come out as one predicted line?"""
    owner: list[tuple[Span, int]] = sorted(
        ((p, q.index) for q in pred for p in q.parts), key=lambda x: x[0].start
    )
    multi = [q for q in gold if len(q.parts) > 1]
    good = 0
    for q in multi:
        lines = {i for part in q.parts for s, i in owner if s.start < part.end and part.start < s.end}
        good += len(lines) == 1
    return good, len(multi)
