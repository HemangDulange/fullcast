"""Baseline 1: the speaker is whoever is named nearest to the quote in the narration."""

from __future__ import annotations

import bisect

from fullcast.speakers.names import Person, expand_aliases, find_mentions
from fullcast.text.model import Span


def nearest_name(text: str, people: list[Person], lines: list[list[Span]]) -> list[int | None]:
    """One speaker id per line. Names inside any quoted line are ignored; after beats before on a tie."""
    quoted = sorted((s.start, s.end) for parts in lines for s in parts)
    starts = [a for a, _ in quoted]

    def in_quote(pos: int) -> bool:
        i = bisect.bisect_right(starts, pos) - 1
        return i >= 0 and pos < quoted[i][1]

    names = [m for m in find_mentions(text, expand_aliases(people)) if not in_quote(m.start)]
    begins = [m.start for m in names]
    out: list[int | None] = []
    for parts in lines:
        best: tuple[int, int] | None = None
        for s in parts:
            i = bisect.bisect_left(begins, s.end)
            if i < len(names):
                cand = (names[i].start - s.end, names[i].person)
                best = cand if best is None or cand[0] < best[0] else best
            j = bisect.bisect_left(begins, s.start) - 1
            if j >= 0:
                cand = (s.start - names[j].end, names[j].person)
                best = cand if best is None or cand[0] < best[0] else best
        out.append(best[1] if best else None)
    return out
