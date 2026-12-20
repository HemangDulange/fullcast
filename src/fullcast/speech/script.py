"""Turn a book into an ordered list of things to say: who says them, how, and the silence that follows."""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping
from dataclasses import dataclass

from fullcast.text.model import Book

LIMIT = 240  # characters in one piece; longer passages are cut at sentence or clause ends

# Seconds of silence after a piece, by what follows it.
AFTER_TAG_COMMA = 0.10  # "Yes," | said he
IN_SENTENCE = 0.16
SENTENCE = 0.34
PARAGRAPH = 0.60
NEW_SPEAKER = 0.45
SCENE = 1.4
TITLE = 1.1
CHAPTER = 2.0


@dataclass(slots=True)
class Piece:
    """One stretch of text in one voice."""

    index: int
    chapter: int
    start: int  # offsets into Book.text
    end: int
    text: str
    speaker: int | None  # character id; None for the narrator
    quote: int | None  # Book.quotes index
    emotion: str = "neutral"
    strength: float = 0.0
    pause: float = SENTENCE
    kind: str = "narration"  # narration, speech, title


_SENTENCE_END = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<!\bMs)(?<!\bEsq)(?<!\bRev)(?<!\bCapt)(?<!\bCol)(?<!\bMessrs)(?<!\b[A-Z])"
    r"[.!?…][”’\"')_]*(?=\s+[“‘\"'(_]*[A-Z])"
)


def split_text(text: str, limit: int = LIMIT) -> list[tuple[int, int]]:
    """Cut into sentences, join short neighbours up to ``limit``, and cut over-long sentences at clauses."""
    cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]
    sentences = [(a, b) for a, b in itertools.pairwise(cuts) if text[a:b].strip()]
    small: list[tuple[int, int]] = []
    for a, b in sentences:
        while b - a > limit * 1.5:
            window = text[a : a + limit]
            cut = max(window.rfind(x) for x in ("; ", ": ", "—", ", ", "--"))
            if cut < limit // 3:
                cut = window.rfind(" ")
            if cut <= 0:
                cut = limit
            small.append((a, a + cut + 1))
            a += cut + 1
        small.append((a, b))
    out: list[tuple[int, int]] = []
    for a, b in small:
        if out and b - out[-1][0] <= limit and text[out[-1][0] : out[-1][1]].strip():
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _speakable(text: str) -> bool:
    return bool(re.search(r"\w", text))


def _pause_inside(text: str) -> float:
    tail = text.rstrip(" \n_”’\"'")[-1:]
    if tail in ",;:—-":
        return IN_SENTENCE
    return SENTENCE if tail in ".!?…" else IN_SENTENCE


def make_script(
    book: Book,
    speakers: Mapping[int, int | None],
    feelings: Mapping[int, tuple[str, float]] | None = None,
    chapters: list[int] | None = None,
) -> list[Piece]:
    """``speakers`` and ``feelings`` are keyed by quote index. Lines without a speaker go to the narrator."""
    feelings = feelings or {}
    wanted = set(chapters) if chapters is not None else {c.index for c in book.chapters}
    by_start = sorted((p.start, p.end, q.index) for q in book.quotes if q.kind != "mention" for p in q.parts)
    pieces: list[Piece] = []

    def add(a: int, b: int, chapter: int, quote: int | None, kind: str) -> None:
        raw = book.text[a:b]
        if not _speakable(raw):
            return
        emotion, strength = feelings.get(quote, ("neutral", 0.0)) if quote is not None else ("neutral", 0.0)
        for x, y in split_text(raw):
            t = raw[x:y]
            if not _speakable(t):
                if pieces and pieces[-1].end == a + x:
                    pieces[-1].end = a + y
                continue
            lead = len(t) - len(t.lstrip())
            who = speakers.get(quote) if quote is not None else None
            pieces.append(
                Piece(
                    len(pieces),
                    chapter,
                    a + x + lead,
                    a + x + len(t.rstrip()),
                    " ".join(t.split()),
                    who,
                    quote,
                    emotion,
                    strength,
                    _pause_inside(t),
                    kind,
                )
            )

    k = 0
    for c in book.chapters:
        if c.index not in wanted:
            continue
        first = len(pieces)
        if c.title and c.title not in ("Opening", "Full text"):
            pieces.append(
                Piece(
                    len(pieces),
                    c.index,
                    c.start,
                    c.start,
                    c.title.rstrip(".") + ".",
                    None,
                    None,
                    pause=TITLE,
                    kind="title",
                )
            )
        for p in book.paragraphs:
            if p.chapter != c.index:
                continue
            if p.kind == "break":
                if pieces:
                    pieces[-1].pause = max(pieces[-1].pause, SCENE)
                continue
            before = len(pieces)
            while k < len(by_start) and by_start[k][1] <= p.start:
                k += 1
            at = p.start
            j = k
            while j < len(by_start) and by_start[j][0] < p.end:
                a, b, q = by_start[j]
                if a > at:
                    add(at, a, c.index, None, "narration")
                add(max(a, at), min(b, p.end), c.index, q, "speech")
                at = max(at, b)
                j += 1
            if at < p.end:
                add(at, p.end, c.index, None, "narration")
            if len(pieces) == before:
                continue
            for x, y in zip(pieces[before:], pieces[before + 1 :], strict=False):
                if x.kind == "speech" and y.kind == "narration":
                    # Between a line and its tag: hardly any gap, whatever mark the line ends with.
                    tagged = y.text.lstrip("_”’\"' ")[:1].islower() or x.text.rstrip("_”’\"'")[-1:] == ","
                    x.pause = AFTER_TAG_COMMA if tagged else SENTENCE
                elif x.kind == "narration" and y.kind == "speech" and x.text[-1:] in ",:—-":
                    x.pause = IN_SENTENCE
            last = pieces[-1]
            last.pause = PARAGRAPH if last.kind != "speech" else NEW_SPEAKER
        if len(pieces) > first:
            pieces[-1].pause = CHAPTER
    return pieces
