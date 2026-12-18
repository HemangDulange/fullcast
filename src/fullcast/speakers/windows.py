"""Cut a chapter into token windows for the speaker model.

The model reads a short cast list followed by a stretch of the book:

    [CLS] [C0] Elizabeth Bennet F [C1] Mr. Darcy M ... [P] [Q] Are you ... [/Q] said Elizabeth [C0] . ...

Every quoted part is wrapped in [Q] [/Q], every name is followed by the marker of the character it belongs
to, and one pass scores all lines in the window against all listed characters.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from fullcast.speakers.evidence import Evidence

SLOTS = 20
QUOTE_OPEN, QUOTE_CLOSE, PARA, OTHER = "[Q]", "[/Q]", "[P]", "[C?]"
MARKERS = [QUOTE_OPEN, QUOTE_CLOSE, PARA, OTHER, *[f"[C{i}]" for i in range(SLOTS)]]
LONG_LINE = 72  # tokens of one quoted part that are kept; the middle of longer ones is dropped
LONG_SPAN = 240  # a speech running over many paragraphs is represented by this many of its first tokens

Encode = Callable[[list[str]], list[list[int]]]


@dataclass(frozen=True, slots=True)
class Vocab:
    cls: int
    sep: int
    quote_open: int
    quote_close: int
    para: int
    other: int
    slots: tuple[int, ...]


@dataclass(slots=True)
class Stream:
    """One chapter as tokens. Names are followed by ``-(person + 1)``, filled in per window."""

    tokens: list[int]
    lines: list[int]  # line numbers in this chapter
    opens: list[int]  # position of the first [Q] of each line
    closes: list[int]  # position of the last [/Q] of each line
    names: list[tuple[int, int, int, int]]  # (first token, end token, start and end in the text) of each name


@dataclass(slots=True)
class Window:
    ids: list[int]
    candidates: list[int]  # person ids, in slot order
    slots: list[int]  # token position of each candidate's marker in the cast list
    lines: list[int]
    opens: list[int]
    closes: list[int]
    room: list[int]  # tokens of context on the poorer side of each line


def build_streams(ev: Evidence, encode: Encode, vocab: Vocab) -> list[Stream]:
    """Tokenise every chapter that has lines."""
    part_of: dict[int, int] = {}
    ends: dict[int, int] = {}
    for line in ev.lines:
        for s in line.parts:
            part_of[s.start] = line.index
            ends[s.start] = s.end
    starts = sorted(part_of)
    streams: list[Stream] = []
    by_chapter: dict[int, list[int]] = {}
    for line in ev.lines:
        by_chapter.setdefault(line.chapter, []).append(line.index)
    for chapter, members in by_chapter.items():
        pieces: list[tuple[str, int, int]] = []  # (kind, a, b)
        for p in ev.paragraphs:
            if p.chapter != chapter or p.kind == "break":
                continue
            pieces.append(("para", 0, 0))
            pos = p.start
            i = bisect.bisect_left(starts, p.start)
            while i < len(starts) and starts[i] < p.end:
                a = starts[i]
                if a > pos:
                    pieces.append(("text", pos, a))
                pieces.append(("quote", a, ends[a]))
                pos = max(pos, ends[a])
                i += 1
            if pos < p.end:
                pieces.append(("text", pos, p.end))
        chunks: list[str] = []
        spans: dict[int, tuple[int, int]] = {}
        plan: list[tuple[str, int]] = []
        for kind, a, b in pieces:
            if kind == "para":
                plan.append(("para", 0))
                continue
            if kind == "quote":
                plan.append(("open", a))
            cursor = a
            for m in ev.between(a, b):
                # The space before a name belongs to the name's first token, so cutting here changes nothing.
                cut = m.start - 1 if m.start > cursor and ev.text[m.start - 1].isspace() else m.start
                if cut > cursor:
                    chunks.append(_clean(ev.text[cursor:cut]))
                    plan.append(("chunk", len(chunks) - 1))
                chunks.append(_clean(ev.text[cut : m.end]))
                plan.append(("name text", len(chunks) - 1))
                spans[len(chunks) - 1] = (cut, m.end)
                plan.append(("name", m.person))
                cursor = m.end
            if cursor < b:
                chunks.append(_clean(ev.text[cursor:b]))
                plan.append(("chunk", len(chunks) - 1))
            if kind == "quote":
                plan.append(("close", a))
        encoded = encode(chunks)
        tokens: list[int] = []
        opens: dict[int, int] = {}
        closes: dict[int, int] = {}
        quote_at = 0
        names: list[tuple[int, int, int, int]] = []
        for what, value in plan:
            if what == "para":
                tokens.append(vocab.para)
            elif what == "chunk":
                tokens.extend(encoded[value])
            elif what == "name text":
                names.append((len(tokens), len(tokens) + len(encoded[value]), *spans[value]))
                tokens.extend(encoded[value])
            elif what == "name":
                tokens.append(-(value + 1))
            elif what == "open":
                line_no = part_of[value]
                opens.setdefault(line_no, len(tokens))
                quote_at = len(tokens)
                tokens.append(vocab.quote_open)
            else:
                line_no = part_of[value]
                body = len(tokens) - quote_at - 1
                if body > LONG_LINE:
                    lo, hi = quote_at + 1 + LONG_LINE * 2 // 3, len(tokens) - LONG_LINE // 3
                    del tokens[lo:hi]
                    gone = hi - lo
                    moved = [(a - gone, b - gone, c, d) for a, b, c, d in names if a >= hi]
                    names = [n for n in names if n[1] <= lo] + moved
                if line_no not in closes or len(tokens) - opens[line_no] <= LONG_SPAN:
                    closes[line_no] = len(tokens)
                tokens.append(vocab.quote_close)
        kept = [n for n in members if n in opens and n in closes]
        streams.append(Stream(tokens, kept, [opens[n] for n in kept], [closes[n] for n in kept], names))
    return streams


def _clean(text: str) -> str:
    return " ".join(text.split("\n")) if "\n" in text else text


def plan_windows(
    s: Stream, budget: int, left: int, right: int, overlap: bool
) -> Iterator[tuple[int, int, int, int]]:
    """(token start, token end, first line, last line) covering every line with context on both sides."""
    i = 0
    n = len(s.lines)
    while i < n:
        a = max(0, s.opens[i] - left)
        j = i
        while j + 1 < n and s.closes[j + 1] + right - a <= budget:
            j += 1
        b = min(len(s.tokens), max(a + budget, s.closes[j] + 1))
        if b - a > budget:
            a = max(0, b - budget)
        a = max(0, min(a, b - budget)) if b == len(s.tokens) else a
        yield a, b, i, j
        if j >= n - 1:
            return
        i = max(i + 1, (i + j + 1) // 2) if overlap else j + 1


def make_window(
    ev: Evidence, s: Stream, span: tuple[int, int, int, int], vocab: Vocab, names: Callable[[int], list[int]],
    order: Callable[[list[int]], list[int]] | None = None, limit: int = SLOTS,
) -> Window:  # fmt: skip
    a, b, _, _ = span
    inside = [k for k in range(len(s.lines)) if s.opens[k] >= a and s.closes[k] < b]
    people = ev.candidates(s.lines[inside[0]], s.lines[inside[-1]], limit)
    if order:
        people = order(people)
    slot = {p: i for i, p in enumerate(people)}
    ids = [vocab.cls]
    where: list[int] = []
    for i, p in enumerate(people):
        where.append(len(ids))
        ids.append(vocab.slots[i])
        ids.extend(names(p))
    ids.append(vocab.sep)
    shift = len(ids) - a
    for t in s.tokens[a:b]:
        if t < 0:
            i = slot.get(-t - 1, -1)
            ids.append(vocab.slots[i] if i >= 0 else vocab.other)
        else:
            ids.append(t)
    ids.append(vocab.sep)
    return Window(
        ids, people, where, [s.lines[k] for k in inside], [s.opens[k] + shift for k in inside],
        [s.closes[k] + shift for k in inside], [min(s.opens[k] - a, (b - s.closes[k]) * 2) for k in inside],
    )  # fmt: skip


def name_encoder(ev: Evidence, encode: Encode) -> Callable[[int], list[int]]:
    """Short description of a candidate for the cast list: name, gender, and whether they narrate."""
    people: Sequence[int] = list(ev.people)
    texts = []
    for p in people:
        person = ev.people[p]
        texts.append(f" {person.name[:40]} {person.gender}{' narrator I' if person.narrator else ''}")
    table = dict(zip(people, encode(texts), strict=True)) if people else {}
    return lambda p: table[p][:10]
