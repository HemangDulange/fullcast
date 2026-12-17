"""The in-memory shape of a book. Every offset indexes ``Book.text``; ``end`` is exclusive."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ParagraphKind = Literal["prose", "letter", "verse", "break"]
QuoteKind = Literal["speech", "thought", "letter", "mention"]


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int

    def of(self, text: str) -> str:
        return text[self.start : self.end]


@dataclass(slots=True)
class Paragraph:
    index: int  # position in the whole book
    chapter: int  # index into Book.chapters
    start: int
    end: int
    kind: ParagraphKind = "prose"


@dataclass(slots=True)
class Chapter:
    index: int
    title: str
    start: int
    end: int


@dataclass(slots=True)
class Quote:
    """One line of speech, thought or quoted writing.

    ``parts`` are the words between the quotation marks. There is more than one part when narration
    splits the line ("Yes," he said, "I will.") or when it runs on over several paragraphs.
    """

    index: int
    chapter: int
    paragraphs: list[int]
    parts: list[Span]
    kind: QuoteKind = "speech"

    @property
    def start(self) -> int:
        return self.parts[0].start

    @property
    def end(self) -> int:
        return self.parts[-1].end

    def words(self, text: str) -> str:
        return " ".join(" ".join(p.of(text).split()) for p in self.parts)


@dataclass(slots=True)
class Book:
    title: str
    author: str
    text: str
    chapters: list[Chapter]
    paragraphs: list[Paragraph]
    quotes: list[Quote] = field(default_factory=list)
    quote_style: str = "double"
    language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Book:
        return cls(
            title=d["title"],
            author=d["author"],
            text=d["text"],
            chapters=[Chapter(**c) for c in d["chapters"]],
            paragraphs=[Paragraph(**p) for p in d["paragraphs"]],
            quotes=[Quote(**{**q, "parts": [Span(**s) for s in q["parts"]]}) for q in d["quotes"]],
            quote_style=d["quote_style"],
            language=d["language"],
        )
