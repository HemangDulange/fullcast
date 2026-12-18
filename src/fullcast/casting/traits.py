"""What the text says about a character that matters for a voice: gender, age and manner, with the words."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from fullcast.speakers.names import Person, alias_pattern, parse
from fullcast.text.model import Book

_AGE = {
    "child": r"(?:little|small)\s+(?:boy|girl|child|fellow|creature)|child|baby|infant|schoolboy|schoolgirl|urchin|lad|lass",
    "young": r"young\s+(?:man|lady|woman|gentleman|fellow|people)|young|youth|boyish|girlish|maiden",
    "old": r"old\s+(?:man|lady|woman|gentleman|fellow)|old|elderly|aged|grey-haired|gray-haired|white-haired|wrinkled|grandfather|grandmother",
}  # fmt: skip
_MANNER = {
    "deep": r"deep|gruff|hoarse|bass|growl\w*|rough|harsh|thunder\w*|boom\w*|stern\w*|solemn\w*|grave\w*",
    "high": r"shrill\w*|high-pitched|squeak\w*|piping|treble|screech\w*|thin\s+voice",
    "soft": r"soft\w*|gentle|gently|low\s+voice|quiet\w*|timid\w*|shy\w*|murmur\w*|whisper\w*|meek\w*",
    "lively": r"merry|lively|gay\w*|cheerful\w*|eager\w*|laugh\w*|bright\w*|playful\w*",
}  # fmt: skip
_AGE_RX = {k: re.compile(rf"(?<![\w-])(?:{v})(?![\w-])", re.I) for k, v in _AGE.items()}
_MANNER_RX = {k: re.compile(rf"(?<![\w-])(?:{v})(?![\w-])", re.I) for k, v in _MANNER.items()}
_OLD_TITLES = {"grandfather", "grandmother", "grandpa", "grandma"}
_NAME_AHEAD = r"(?:the\s+)?(?:(?:poor|dear|good|little|young|old)\s+)*$"


@dataclass(slots=True)
class Traits:
    gender: str = "U"
    age: str = "adult"  # child, young, adult, old
    manner: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)  # short quotations that support the above


def read_traits(
    book: Book, person: Person, gender_evidence: list[str] | None = None, limit: int = 250
) -> Traits:
    """Look at the narration right around each mention. A trait needs to be attached to the name itself
    ("old Mr. Gray") or come up repeatedly; a single stray "young" nearby proves nothing."""
    out = Traits(person.gender, evidence=list(gender_evidence or []))
    text = book.text
    spans = sorted((p.start, p.end) for q in book.quotes for p in q.parts)
    ages: Counter[str] = Counter()
    manners: Counter[str] = Counter()
    proof: dict[str, str] = {}
    k = 0
    for n, m in enumerate(alias_pattern([person.name, *person.aliases]).finditer(text)):
        if n >= limit:
            break
        while k < len(spans) and spans[k][1] <= m.start():
            k += 1
        if k < len(spans) and spans[k][0] <= m.start():
            continue
        before, after = text[max(0, m.start() - 28) : m.start()], text[m.end() : m.end() + 70]
        after = re.split(r"[.;!?“”\"]", after)[0]
        for age, rx in _AGE_RX.items():
            tight = [x for x in rx.finditer(before) if not before[x.end() :].strip()]
            is_a = re.match(
                rf"\s*(?:,|was|is)\s+(?:a|an|the)?\s*(?:\w+\s+){{0,2}}(?:{_AGE[age]})(?![\w-])", after, re.I
            )
            if tight or is_a:
                ages[age] += 1
                proof.setdefault(age, _quote(text, m.start() - 12, m.end() + (40 if is_a else 0)))
        for manner, rx in _MANNER_RX.items():
            if rx.search(after):
                manners[manner] += 1
                proof.setdefault(manner, _quote(text, m.start(), m.end() + 45))
    titles = set(parse(person.name).titles)
    if titles & _OLD_TITLES:
        out.age = "old"
        out.evidence.append(f"called “{person.name}”")
    elif "master" in titles:
        out.age = "child"
        out.evidence.append(f"called “{person.name}”")
    elif ages:
        # "young" beats "child" unless the book insists, since "little" is also an endearment.
        age, count = max(ages.items(), key=lambda kv: (kv[1], kv[0] != "child"))
        if count >= 2 or sum(ages.values()) == count:
            out.age = age
            out.evidence.append(f"{age}: {proof[age]} ({count} times)")
    elif "miss" in titles:
        out.age = "young"
        out.evidence.append(f"called “{person.name}”")
    for manner, count in manners.most_common(2):
        if count >= 2:
            out.manner.append(manner)
            out.evidence.append(f"{manner}: {proof[manner]} ({count} times)")
    return out


def _quote(text: str, a: int, b: int) -> str:
    a, b = max(0, a), min(len(text), b)
    while a > 0 and not text[a - 1].isspace():
        a -= 1
    while b < len(text) and not text[b].isspace():
        b += 1
    return f"“{' '.join(text[a:b].split())}”"
