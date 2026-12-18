"""Connect the lines Fullcast detects with the annotated quotes, so training matches real use."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from fullcast.data.pdnc import GoldNovel
from fullcast.text.model import Book, Span


@dataclass(slots=True)
class LabelledLines:
    book: Book
    parts: list[list[Span]]  # detected lines, quoted words and titles left out
    speakers: list[int | None]  # annotated speaker of each, None when unannotated
    owner: list[int | None]  # for each annotated quote, the detected line that contains it


def label_lines(gold: GoldNovel) -> LabelledLines:
    book = gold.book()
    parts = [q.parts for q in book.quotes if q.kind != "mention"]
    spans = sorted((s.start, s.end, i) for i, ps in enumerate(parts) for s in ps)
    votes: list[Counter[int]] = [Counter() for _ in parts]
    owner: list[int | None] = []
    j = 0
    for q in gold.quotes:
        found: Counter[int] = Counter()
        for p in q.parts:
            while j > 0 and spans[j - 1][1] > p.start:
                j -= 1
            while j < len(spans) and spans[j][1] <= p.start:
                j += 1
            k = j
            while k < len(spans) and spans[k][0] < p.end:
                found[spans[k][2]] += min(p.end, spans[k][1]) - max(p.start, spans[k][0])
                k += 1
        best = found.most_common(1)[0][0] if found else None
        owner.append(best)
        if q.speaker is not None:
            for line, size in found.items():
                votes[line][q.speaker] += size
    speakers = [v.most_common(1)[0][0] if v else None for v in votes]
    return LabelledLines(book, parts, speakers, owner)


def to_quotes(labelled: LabelledLines, per_line: list[int | None]) -> list[int | None]:
    """Turn one answer per detected line into one answer per annotated quote."""
    return [None if i is None else per_line[i] for i in labelled.owner]
