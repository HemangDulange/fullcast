"""Names: titles, gender cues, and the short forms by which a character may be called."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

MALE_TITLES = {
    "mr", "sir", "lord", "master", "monsieur", "m", "signor", "herr", "don", "king", "prince", "duke", "count",
    "baron", "earl", "marquis", "viscount", "uncle", "father", "brother", "squire", "senor", "comte", "abbe",
    "grandfather", "grandpa", "papa", "messrs",
}  # fmt: skip
FEMALE_TITLES = {
    "mrs", "miss", "ms", "lady", "madame", "mme", "mademoiselle", "mlle", "signora", "signorina", "frau",
    "fraulein", "queen", "princess", "duchess", "countess", "baroness", "marchioness", "aunt", "mother", "sister",
    "dame", "grandmother", "grandma", "mamma", "nurse", "marquise", "comtesse", "senora",
}  # fmt: skip
NEUTRAL_TITLES = {
    "dr", "doctor", "prof", "professor", "captain", "capt", "colonel", "col", "major", "general", "gen",
    "lieutenant", "lt", "sergeant", "sgt", "corporal", "private", "admiral", "commodore", "inspector",
    "constable", "detective", "rev", "reverend", "judge", "justice", "bishop", "dean", "canon", "cousin", "old",
    "young", "little", "poor", "dear", "the", "saint", "st", "hon",
}  # fmt: skip
TITLES = MALE_TITLES | FEMALE_TITLES | NEUTRAL_TITLES

_TOKEN = re.compile(r"[^\W\d_][\w’'.-]*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Name:
    titles: tuple[str, ...]
    given: tuple[str, ...]
    surname: str

    @property
    def first(self) -> str:
        return self.given[0] if self.given else ""


def clean(token: str) -> str:
    return token.rstrip(".").lower()


def parse(name: str) -> Name:
    """ "Mrs. Elizabeth Bennet" -> titles (mrs,), given (Elizabeth,), surname Bennet."""
    tokens = _TOKEN.findall(name)
    titles: list[str] = []
    while tokens and clean(tokens[0]) in TITLES:
        titles.append(clean(tokens.pop(0)))
    if not tokens:
        return Name(tuple(titles), (), "")
    if len(tokens) == 1:
        return Name(tuple(titles), (), tokens[0])
    return Name(tuple(titles), tuple(tokens[:-1]), tokens[-1])


def title_gender(name: str) -> str | None:
    for t in parse(name).titles:
        if t in MALE_TITLES:
            return "M"
        if t in FEMALE_TITLES:
            return "F"
    return None


@dataclass(slots=True)
class Person:
    """A character as the attribution code sees one."""

    id: int
    name: str
    aliases: list[str]
    gender: str = "U"  # M, F or U
    narrator: bool = False


def expand_aliases(people: Iterable[Person]) -> dict[str, int]:
    """Every form a character may be called by -> character id.

    Listed aliases always win. Derived forms ("Bill" and "Gorton" from "Bill Gorton", "Mr. Gorton" for a
    man) are added only when exactly one character could own them, so a family surname stays unassigned.
    """
    people = list(people)
    listed: dict[str, int] = {}
    for p in people:
        for a in [p.name, *p.aliases]:
            a = " ".join(a.split())
            if a:
                listed.setdefault(a, p.id)
    derived: dict[str, set[int]] = defaultdict(set)
    for p in people:
        for a in {p.name, *p.aliases}:
            n = parse(a)
            if n.given:
                derived[n.first].add(p.id)
                derived[n.surname].add(p.id)
                derived[f"{n.first} {n.surname}"].add(p.id)
            elif n.surname and n.titles:
                derived[n.surname].add(p.id)
            if n.surname and (n.given or n.titles):
                wanted = {"M": ("Mr.",), "F": ("Miss", "Mrs.") if not n.titles else ()}.get(p.gender, ())
                for t in wanted:
                    derived[f"{t} {n.surname}"].add(p.id)
    out = dict(listed)
    for form, owners in derived.items():
        if (
            form not in out
            and len(owners) == 1
            and len(form) > 1
            and form[0].isupper()
            and clean(form) not in TITLES
        ):
            out[form] = next(iter(owners))
    # "Mr Elliot" and "Mr. Elliot" are the same form.
    for form in list(out):
        bare = re.sub(r"\b(Mr|Mrs|Ms|Dr|St|Capt|Col|Mlle|Mme|Rev|Prof)\.", r"\1", form)
        dotted = re.sub(r"\b(Mr|Mrs|Ms|Dr|St|Capt|Col|Rev|Prof)\b(?!\.)", r"\1.", form)
        out.setdefault(bare, out[form])
        out.setdefault(dotted, out[form])
    return out


def alias_pattern(forms: Iterable[str]) -> re.Pattern[str]:
    """Longest form first; spaces match line breaks; never inside another word."""
    ordered = sorted(forms, key=lambda f: (-len(f), f))
    body = "|".join(r"\s+".join(re.escape(w) for w in f.split()) for f in ordered)
    return re.compile(rf"(?<![\w’'-])(?:{body})(?![\w-])" if body else r"(?!x)x")


@dataclass(frozen=True, slots=True)
class Mention:
    start: int
    end: int
    person: int


def find_mentions(text: str, forms: dict[str, int], start: int = 0, end: int | None = None) -> list[Mention]:
    pattern = alias_pattern(forms)
    stop = len(text) if end is None else end
    return [
        Mention(m.start(), m.end(), forms[" ".join(m.group(0).split())])
        for m in pattern.finditer(text, start, stop)
    ]
