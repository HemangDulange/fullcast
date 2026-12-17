"""Find chapters and paragraphs in plain text."""

from __future__ import annotations

import re
from collections import Counter

from fullcast.text.model import Chapter, Paragraph, ParagraphKind

_ROMAN = r"(?=[IVXLCivxlc])(?:[Xx]{0,3}(?:[Ii][XxVv]|[Vv]?[Ii]{0,3})|[XxLlCc]+(?:[Ii][XxVv]|[Vv]?[Ii]{0,3}))"
_ONES = "one|two|three|four|five|six|seven|eight|nine"
_WORD_NUMBER = (
    rf"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:{_ONES}|first|second|third|"
    r"fourth|fifth|sixth|seventh|eighth|ninth))?|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    rf"seventeen|eighteen|nineteen|{_ONES}|(?:the )?(?:first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth|eleventh|twelfth|last))"
)
_NUMBER = rf"(?:\d{{1,3}}|{_ROMAN}|{_WORD_NUMBER})"
_KEYWORD = re.compile(
    rf"^(?:chapter|chap\.|stave|letter|canto)\s+(?:the\s+)?{_NUMBER}\b[.:\]]?(?P<rest>.*)$", re.I
)
_NAMED = re.compile(r"^(?:prologue|epilogue|preface|introduction|conclusion|foreword|afterword)\.?$", re.I)
_PART = re.compile(rf"^(?:volume|vol\.|book|part)\s+(?:the\s+)?{_NUMBER}\b.{{0,60}}$", re.I)
_BARE_ROMAN = re.compile(r"^(?:[IVXLC]+)\.?$")
_BARE_DIGIT = re.compile(r"^\d{1,3}\.?$")
_ROMAN_TITLE = re.compile(r"^(?:[IVXLC]+|\d{1,3})\.\s+(?P<rest>[A-Z][^.]{2,70})$")
_SPLIT = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
_BREAK = re.compile(r"^[\s*·•.#~_—-]+$")

_SALUTATION = re.compile(
    r"^[_“\"‘']*(?:my\s+)?(?:own\s+|very\s+)?(?:dear(?:est)?|beloved|honou?red|sir|madam|gentlemen|reverend)\b[^.!?]{0,60}[,:;—-]+[_”\"]*",
    re.I,
)
_SIGNATURE = re.compile(
    r"(?:\byours?\b[^.!?]{0,60}(?:,|&c|etc)|\b(?:affectionate|obedient|humble|sincere|faithful)(?:ly)?\b[^.!?]{0,50},)",
    re.I,
)

Block = tuple[int, int]


def blocks(text: str) -> list[Block]:
    """Spans of text separated by blank lines, with outer whitespace trimmed."""
    out: list[Block] = []
    pos = 0
    for a, b in [(m.start(), m.end()) for m in _SPLIT.finditer(text)] + [(len(text), len(text))]:
        s, e = pos, a
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            out.append((s, e))
        pos = b
    return out


def _heading_kind(chunk: str) -> str | None:
    """Which family of heading the first line of a block belongs to, if any."""
    lines = [ln.strip(" \t_*=[]") for ln in chunk.split("\n")]
    if len(lines) > 1 and re.fullmatch(r"chapter|part|book|volume", lines[0], re.I):
        lines = [f"{lines[0]} {lines[1]}", *lines[2:]]  # the number sits on the next line
    first = lines[0]
    if len(chunk) > 240 or len(lines) > 6:
        return None
    m = _KEYWORD.match(first)
    if m:
        rest = m.group("rest").strip()
        # "Chapter 3 of his life was over." is prose, not a heading.
        return None if rest[:1].islower() else "chapter"
    if _NAMED.match(first) and len(lines) == 1:
        return "named"
    if _PART.match(first):
        return "part"
    if _BARE_ROMAN.match(first):
        return "roman" if len(lines) <= 4 else None
    if _BARE_DIGIT.match(first) and len(lines) <= 3:
        return "digit"
    if len(lines) <= 2 and _ROMAN_TITLE.match(first) and not chunk.rstrip().endswith((",", ";")):
        return "roman-title"
    return None


def _numeral(line: str) -> int | None:
    m = re.match(
        r"^(?:(?:chapter|chap\.|stave|letter|canto)\s+)?([IVXLC]+|\d{1,3})\b", line.strip(" _*[]"), re.I
    )
    if not m:
        return None
    raw = m.group(1).upper()
    if raw.isdigit():
        return int(raw)
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for a, b in zip(raw, raw[1:] + " ", strict=True):
        total += -values[a] if b != " " and values[b] > values[a] else values[a]
    return total


def find_structure(text: str, marked: frozenset[str] = frozenset()) -> tuple[list[Chapter], list[Paragraph]]:
    """Split ``text`` into chapters and paragraphs.

    One family of heading ("Chapter 3", "III.", "3") is chosen for the whole book: the one that occurs
    most, with "Chapter N" preferred. Headings that follow each other without prose in between are a
    table of contents and are dropped. ``marked`` holds headings an EPUB declares itself; they are used
    when the text has no numbered chapters.
    """
    blks = blocks(text)
    kinds = [_heading_kind(text[a:b]) for a, b in blks]
    if marked and sum(k in ("chapter", "roman", "digit", "roman-title") for k in kinds) < 2:
        kinds = [
            "marked" if b - a < 200 and " ".join(text[a:b].split()) in marked else k
            for (a, b), k in zip(blks, kinds, strict=True)
        ]
    counts = Counter(k for k in kinds if k)
    family = "chapter" if counts["chapter"] >= 2 else None
    if family is None:
        candidates = [k for k in ("marked", "roman", "digit", "roman-title") if counts[k] >= 2]
        if not candidates and counts["part"] >= 2:
            candidates = ["part"]
        family = max(candidates, key=lambda k: counts[k]) if candidates else "chapter"

    def is_prose(i: int) -> bool:
        a, b = blks[i]
        return kinds[i] is None and b - a > 90

    chapters: list[Chapter] = []
    paragraphs: list[Paragraph] = []
    heads: list[int] = [i for i, k in enumerate(kinds) if k in (family, "named")]
    real: list[int] = []
    for n, i in enumerate(heads):
        stop = heads[n + 1] if n + 1 < len(heads) else len(blks)
        if (
            any(is_prose(j) for j in range(i + 1, stop))
            or sum(blks[j][1] - blks[j][0] for j in range(i + 1, stop)) > 400
        ):
            real.append(i)
    # A bare "I." family may also hit stray lines: keep numbered headings only where they count up.
    if family in ("roman", "digit"):
        kept: list[int] = []
        last = 0
        for i in real:
            num = _numeral(text[blks[i][0] : blks[i][1]].split("\n")[0])
            if kinds[i] == "named" or num is None or num == last + 1 or num == 1 or num > last:
                kept.append(i)
                last = num if num is not None else last
        real = kept

    first_head = real[0] if real else len(blks)
    front = [i for i in range(first_head) if is_prose(i)]
    # Prose before the first heading counts as an opening chapter only if there is a fair amount of it.
    if not real or sum(blks[i][1] - blks[i][0] for i in front) > 1500:
        start_at = front[0] if front and real else 0
        real = [-1 - start_at, *real]

    skip_part = {i for i, k in enumerate(kinds) if k == "part" and i not in real}
    for n, head in enumerate(real):
        nxt = next((h for h in real[n + 1 :] if h >= 0), len(blks))
        if head < 0:
            first, title = -1 - head, ""
            end_char = blks[nxt][0] if nxt < len(blks) else len(text)
            start_char = blks[first][0] if blks else 0
        else:
            a, b = blks[head]
            first = head + 1
            title = " ".join(text[a:b].split()).strip(" _*=[]")
            start_char = a
            # A short line without sentence punctuation right after the heading is its title.
            while first < nxt and first <= head + 2:
                c, d = blks[first]
                line = text[c:d].strip()
                if (
                    len(line) <= 120
                    and line[-1] not in ".!?”\",;:'’"
                    and not line.startswith(("“", '"', "‘"))
                    and not _BREAK.match(line)
                    and (first + 1 < nxt)
                    and not _SALUTATION.match(line)
                ):
                    title = f"{title}: {' '.join(line.split())}" if title else " ".join(line.split())
                    first += 1
                    break
                break
            end_char = blks[nxt][0] if nxt < len(blks) else len(text)
        ch = Chapter(
            len(chapters), title or ("Opening" if len(real) > 1 else "Full text"), start_char, end_char
        )
        chapters.append(ch)
        for j in range(first, nxt):
            if j in skip_part:
                continue
            a, b = blks[j]
            kind: ParagraphKind = "break" if _BREAK.match(text[a:b]) else "prose"
            paragraphs.append(Paragraph(len(paragraphs), ch.index, a, b, kind))
    _mark_verse(text, paragraphs)
    _mark_letters(text, paragraphs)
    return chapters, paragraphs


def _mark_verse(text: str, paragraphs: list[Paragraph]) -> None:
    for p in paragraphs:
        lines = [ln for ln in text[p.start : p.end].split("\n") if ln.strip()]
        if p.kind != "prose" or len(lines) < 3:
            continue
        lengths = sorted(len(ln.strip()) for ln in lines)
        capitals = sum(ln.strip(" _“\"‘'(")[:1].isupper() for ln in lines)
        if lengths[-1] <= 52 and capitals >= 0.8 * len(lines):
            p.kind = "verse"


def _mark_letters(text: str, paragraphs: list[Paragraph], reach: int = 40) -> None:
    """A letter runs from a salutation ("My dear Jane,") to the first sign-off within ``reach`` paragraphs.

    Without a sign-off only the salutation paragraph is marked, so a lost signature cannot turn a
    whole chapter into a letter.
    """
    i = 0
    while i < len(paragraphs):
        p = paragraphs[i]
        chunk = text[p.start : p.end]
        m = _SALUTATION.match(chunk) if p.kind == "prose" else None
        salutation_only = m is not None and m.end() >= len(chunk) - 2
        # "My dear Jane, come in" in quotation marks is speech; a letter's salutation stands on its
        # own line or is followed by a line break or a dash.
        opens = m is not None and (
            salutation_only
            or chunk[m.end() : m.end() + 1] == "\n"
            or (m.group(0).rstrip('_”"').endswith(("—", "--")) and chunk[:1] not in "“\"‘'")
        )
        if not opens:
            i += 1
            continue
        stop = None
        for j in range(i, min(i + reach, len(paragraphs))):
            if paragraphs[j].chapter != p.chapter:
                break
            tail = text[paragraphs[j].start : paragraphs[j].end][-220:]
            if (
                j > i
                and _SIGNATURE.search(tail)
                and (paragraphs[j].end - paragraphs[j].start < 260 or "\n" in tail[-80:])
            ):
                stop = j
                break
        if stop is None:
            if salutation_only and chunk[:1] not in "“\"‘'":
                p.kind = "letter"
            i += 1
            continue
        # The signature itself may sit in the next, very short paragraph.
        if stop + 1 < len(paragraphs):
            q = paragraphs[stop + 1]
            tail = text[q.start : q.end]
            if (
                q.chapter == p.chapter
                and len(tail) < 60
                and tail.strip(" _”\"'’").rstrip(".").replace(" ", "").replace(".", "").isalpha()
            ):
                stop += 1
        for j in range(i, stop + 1):
            if paragraphs[j].kind == "prose":
                paragraphs[j].kind = "letter"
        i = stop + 1
