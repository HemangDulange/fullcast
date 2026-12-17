"""Decode a text file and remove what is not the book (BOM, Windows newlines, Gutenberg licence)."""

from __future__ import annotations

import re

_START = re.compile(r"^\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG.*$", re.M | re.I)
_END = re.compile(
    r"^(?:\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG.*|End of (?:the )?Project Gutenberg.*)$", re.M | re.I
)
_HEADER = r"^{}:[ \t]*(.+(?:\n[ \t]{{2,}}\S.*)*)$"


def decode(data: bytes) -> str:
    """UTF-8 and UTF-16 by evidence, otherwise Windows-1252 (which can decode any byte here)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def normalize_newlines(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")


def header_field(text: str, name: str) -> str | None:
    """A "Title:" or "Author:" line from a Project Gutenberg header."""
    m = re.search(_HEADER.format(name), text[:6000], re.M)
    return " ".join(m.group(1).split()) if m else None


def strip_gutenberg(text: str) -> str:
    """Only the part between the START and END markers, or everything if there are none."""
    start = _START.search(text)
    begin = start.end() if start else 0
    end = _END.search(text, begin)
    return text[begin : end.start() if end else len(text)]


def strip_illustrations(text: str) -> str:
    """Remove bracket-balanced ``[Illustration: ...]`` captions, which may span paragraphs."""
    out: list[str] = []
    pos = 0
    while (i := text.find("[Illustration", pos)) != -1:
        depth, j = 0, i
        limit = min(len(text), i + 5000)
        while j < limit:
            depth += (text[j] == "[") - (text[j] == "]")
            j += 1
            if depth == 0:
                break
        if depth:  # never closed: leave it alone rather than eat the book
            out.append(text[pos : i + 1])
            pos = i + 1
            continue
        out.append(text[pos:i])
        pos = j
    out.append(text[pos:])
    return "".join(out)
