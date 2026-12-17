"""Find quoted lines: split quotes, quotes over several paragraphs, single or double marks, thoughts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from fullcast.text.model import Paragraph, Quote, QuoteKind, Span

# Words that start with an apostrophe, so that mark never opens a quote. Forms that are also ordinary
# words ("and", "till", "cause") are left out: in narration a quote starting with them is far likelier.
_ELISIONS = re.compile(
    r"['’](?:tis|twas|twere|twill|twould|tisn|twasn|em|un|bout|cos|tother|eard|ad|ave|ow|ouse|alf|neath|"
    r"gainst|mongst|fraid|spect|scuse|\d\ds?)\b",
    re.I,
)
_THOUGHT_VERB = (
    r"(?:thought|mused|reflected|wondered|considered|reasoned|resolved|said\s+to\s+(?:him|her|my|it)self|"
    r"told\s+(?:him|her|my)self|asked\s+(?:him|her|my)self|thought\s+to\s+(?:him|her|my|it)self)"
)
_NAMEISH = r"(?:[A-Z][\w’'.]*\s+){0,3}[A-Z][\w’']*|he|she|I|they|the\s+\w+(?:\s+\w+)?|poor\s+\w+"
_TAG_THOUGHT = re.compile(
    rf"^[\s,]*(?:(?:{_NAMEISH})\s+(?:\w+ly\s+)?{_THOUGHT_VERB}|{_THOUGHT_VERB}\s+(?:{_NAMEISH}))\b(?!\s+(?:it|of|that|so|best|fit|proper))"
)
_LEAD_THOUGHT = re.compile(
    rf"(?:{_NAMEISH})\s+(?:\w+ly\s+)?{_THOUGHT_VERB}(?:\s+\w+){{0,4}}[,:]\s*$|{_THOUGHT_VERB}\s+(?:{_NAMEISH})[,:]\s*$"
)
_ITALIC = re.compile(r"_([^_]{12,600}?)_", re.S)
_WORD = re.compile(r"[A-Za-z]")

_MENTION_LEAD = re.compile(
    r"\b(?:the|an?|of|to|as|be|is|was|called|named|entitled|labelled|marked|word|words|his|her|their|my|your|"
    r"sing|sang|sung|or|than|with|from|by)$"
)

OPEN, CLOSE, EITHER = 1, -1, 0


@dataclass(frozen=True)
class Style:
    """Which characters open and close the outer level of quotation in this book."""

    name: str
    open: str
    close: str

    @property
    def single(self) -> bool:
        return self.name == "single"


DOUBLE = Style("double", '“"„«', '”"»')
SINGLE = Style("single", "‘'", "’'")


def detect_style(text: str, paragraphs: list[Paragraph]) -> Style:
    """British editions quote with single marks and nest double ones. Decide by how paragraphs open."""
    double = single = 0
    for p in paragraphs:
        head = text[p.start : p.start + 2].lstrip("_")
        if not head:
            continue
        if head[0] in DOUBLE.open:
            double += 1
        elif head[0] in SINGLE.open and not _ELISIONS.match(text, p.start):
            single += 1
    if single == double:
        double += sum(text.count(c) for c in '“"') // 2
        single += text.count("‘")
    return SINGLE if single > double else DOUBLE


def _mark_role(text: str, i: int, lo: int, hi: int, style: Style) -> int | None:
    """Is the mark at ``i`` opening, closing, either, or not a quotation mark at all?"""
    c = text[i]
    before = text[i - 1] if i > lo else "\n"
    after = text[i + 1] if i + 1 < hi else "\n"
    if c in "“„«‘":
        return OPEN
    if c in "”»":
        return CLOSE
    if (style.single and c == "’") or c == "'":
        if not style.single:
            return None
        if before.isalnum() and after.isalnum():
            return None  # don't, o'clock
        if _ELISIONS.match(text, i) and not before.isalnum() and before not in ".,!?;:—-":
            return None
        if c == "’" and not before.isalnum() and before not in '.,!?;:—-…)”"_*':
            return None  # a stray apostrophe such as ’Enry
        if before.isspace() or before in '([—-_“"' or i == lo:
            if after.isspace():
                return None
            return OPEN if before not in "—-" or after.isalnum() else EITHER
        if before.isalnum():
            # "the boys' house" or a line that simply stops: only a paragraph end is a safe close.
            return CLOSE if i + 1 >= hi or after in ")—-" or (after == "\n" and i + 2 >= hi) else None
        return CLOSE
    # Straight double mark: look at its neighbours.
    opens = (before.isspace() or before in "([—-_'‘*") and not after.isspace()
    closes = (after.isspace() or after in ".,;:!?)]—-_'’*") and not before.isspace()
    if opens and not closes:
        return OPEN
    if closes and not opens:
        return CLOSE
    return EITHER


@dataclass(slots=True)
class _Piece:
    start: int
    end: int
    closed: bool
    opened: bool  # False when the piece continues an earlier paragraph without a fresh mark


def scan_paragraph(text: str, lo: int, hi: int, style: Style) -> list[_Piece]:
    """Quoted pieces (without their marks) in ``text[lo:hi]``."""
    marks = set(style.open) | set(style.close)
    pieces: list[_Piece] = []
    open_at: int | None = None
    i = lo
    while i < hi:
        if text[i] in marks:
            role = _mark_role(text, i, lo, hi, style)
            if role is None:
                i += 1
                continue
            if open_at is None:
                if role != CLOSE or (text[i] in "\"'" and role == EITHER):
                    open_at = i + 1
                elif not pieces and text[i] in '”"' and i - lo > 1 and role == CLOSE:
                    pass  # a closing mark with no opening one: a typo, or the tail of a lost quote
            elif role in (CLOSE, EITHER):
                pieces.append(_Piece(open_at, i, True, True))
                open_at = None
            elif text[i] in '“"' and role == OPEN and not style.single:
                # A new opening mark while one is open: the closing mark was forgotten. End the first
                # piece at the last sentence punctuation before this mark if there is some.
                cut = max(text.rfind(p, open_at, i) for p in (".", "!", "?", ",", "-", "—"))
                if cut > open_at and text[cut + 1 : i].strip() == "":
                    pieces.append(_Piece(open_at, cut + 1, True, True))
                    open_at = i + 1
        i += 1
    if open_at is not None:
        pieces.append(_Piece(open_at, hi, False, True))
    return [p for p in pieces if _WORD.search(text, p.start, p.end)]


def _trim(text: str, a: int, b: int) -> Span:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return Span(a, b)


def _is_mention(text: str, a: int, b: int, lo: int, hi: int) -> bool:
    """A quoted word or title inside a sentence (the word "love", the "Emma") rather than speech."""
    body = text[a:b].strip()
    lead = text[lo : a - 1].rstrip(" \n")
    if body[-1:] in ",." and len(body.split()) <= 4 and _MENTION_LEAD.search(lead[-24:]):
        return True  # American editions put the comma inside: the so-called "House," as they said
    if body[-1:] in ".!?,;:—-…" or body.endswith("--"):
        return False
    before = text[lo : a - 1].rstrip()
    after = text[b + 1 : hi].lstrip(" \n")
    if not before or before[-1] in ',:.!?—-;”"':
        return False
    words = body.split()
    # Running straight on in lower case, with no comma before it: part of the sentence's grammar.
    return len(words) <= 8 and (not after or after[0].islower() or after[0] in ".,;:!?)'’—-")


def find_quotes(text: str, paragraphs: list[Paragraph], style: Style | None = None) -> list[Quote]:
    """All quoted lines in reading order.

    Pieces in one paragraph are parts of the same line when the narration between them is short or is a
    speech tag that does not end a paragraph; in novels a new speaker starts a new paragraph. A piece
    left open at the end of a paragraph continues in the next one if that begins with an opening mark.
    """
    style = style or detect_style(text, paragraphs)
    quotes: list[Quote] = []
    carry: Quote | None = None  # a line left open at the end of the previous paragraph
    for p in paragraphs:
        if p.kind == "break":
            continue
        pieces = scan_paragraph(text, p.start, p.end, style)
        if not pieces:
            # One paragraph of verse or an inset may interrupt an open line, but plain prose closes it.
            if p.kind == "prose":
                carry = None
            quotes.extend(_italic_thoughts(text, p, len(quotes)))
            continue
        current: Quote | None = None
        for n, piece in enumerate(pieces):
            span = _trim(text, piece.start, piece.end)
            at_start = not _WORD.search(text, p.start, piece.start)
            if n == 0 and carry is not None and carry.chapter == p.chapter and at_start:
                carry.parts.append(span)
                if p.index not in carry.paragraphs:
                    carry.paragraphs.append(p.index)
                current = carry
                continue
            if _is_mention(text, piece.start, piece.end, p.start, p.end):
                quotes.append(Quote(len(quotes), p.chapter, [p.index], [span], "mention"))
                continue
            if current is not None and current.kind != "mention":
                current.parts.append(span)
                if p.index not in current.paragraphs:
                    current.paragraphs.append(p.index)
                continue
            current = Quote(len(quotes), p.chapter, [p.index], [span], _kind(text, piece, pieces, n, p))
            quotes.append(current)
        carry = current if current is not None and not pieces[-1].closed else None
    quotes.sort(key=lambda q: q.start)
    for i, q in enumerate(quotes):
        q.index = i
    return quotes


def _kind(text: str, piece: _Piece, pieces: list[_Piece], n: int, p: Paragraph) -> QuoteKind:
    if p.kind == "letter":
        return "letter"
    after_end = pieces[n + 1].start - 1 if n + 1 < len(pieces) else p.end
    after = text[piece.end + 1 : after_end]
    before = text[p.start : max(p.start, piece.start - 1)]
    if _TAG_THOUGHT.match(after[:80]) or _LEAD_THOUGHT.search(before[-80:]):
        return "thought"
    return "speech"


def _italic_thoughts(text: str, p: Paragraph, index: int) -> list[Quote]:
    """``_What have I done?_ she thought`` - italics count as a thought only next to a thinking verb."""
    out: list[Quote] = []
    if p.kind != "prose":
        return out
    for m in _ITALIC.finditer(text, p.start, p.end):
        after = text[m.end() : min(p.end, m.end() + 80)]
        before = text[p.start : m.start()][-80:]
        if _TAG_THOUGHT.match(after) or _LEAD_THOUGHT.search(before):
            out.append(Quote(index + len(out), p.chapter, [p.index], [Span(m.start(1), m.end(1))], "thought"))
    return out
