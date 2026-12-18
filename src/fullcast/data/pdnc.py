"""Load the Project Dialogism Novel Corpus (Vishnubhotla, Hammond and Hirst, LREC 2022).

The corpus is cloned on demand into ``external/pdnc`` and never committed or redistributed.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from fullcast.data.split import AUTHORS, check_allowed, part_of
from fullcast.speakers.names import Person
from fullcast.text.model import Book, Span
from fullcast.text.normalize import normalize_newlines

URL = "https://github.com/Priya22/project-dialogism-novel-corpus"
COMMIT = "e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4"  # the version every reported number used
QUOTE_TYPES = {"Explicit": "named", "Anaphoric": "pronoun", "Implicit": "unattributed"}
NOT_A_PERSON = {"_group", "_unknowable", "_narr", ""}


def external_dir() -> Path:
    return Path(os.environ.get("FULLCAST_EXTERNAL", Path(__file__).resolve().parents[3] / "external"))


def pdnc_dir() -> Path:
    return external_dir() / "pdnc"


def available() -> bool:
    return (pdnc_dir() / "data" / "Emma" / "quotation_info.csv").exists()


def fetch() -> Path:
    target = pdnc_dir()
    if not available():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", URL, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", COMMIT], check=True)
    return target


@dataclass(slots=True)
class GoldCharacter:
    id: int
    name: str
    aliases: list[str]
    gender: str  # M, F, U (unknown) or X (not annotated)
    category: str


@dataclass(slots=True)
class GoldQuote:
    id: str
    parts: list[Span]
    speaker: int | None  # GoldCharacter.id; None when it is a group or cannot be known
    kind: str  # named | pronoun | unattributed | unknown
    addressees: list[int] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.parts[0].start


@dataclass(slots=True)
class GoldNovel:
    name: str
    author: str
    part: str
    first_person: bool
    text: str
    characters: list[GoldCharacter]
    quotes: list[GoldQuote]
    narrator: int | None = None

    def people(self) -> list[Person]:
        """The annotated cast in the form the attribution code uses."""
        genders = {"M": "M", "F": "F"}
        return [
            Person(c.id, c.name, c.aliases, genders.get(c.gender, "U"), c.id == self.narrator)
            for c in self.characters
        ]

    def character(self, cid: int) -> GoldCharacter:
        return next(c for c in self.characters if c.id == cid)

    def book(self) -> Book:
        from fullcast.text.importers import build_book

        return build_book(self.text, self.name, self.author)


def _literal(raw: str) -> list:  # type: ignore[type-arg]
    if not raw or raw == "nan":
        return []
    value = ast.literal_eval(raw)
    return sorted(value) if isinstance(value, set) else list(value)


def _rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(10**9)
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _tidy(text: str, a: int, b: int) -> Span:
    """PDNC spans sometimes include the mark itself or stray spaces: reduce them to the words."""
    while a < b and (text[a].isspace() or text[a] == '"'):
        a += 1
    while b > a and (text[b - 1].isspace() or text[b - 1] == '"'):
        b -= 1
    return Span(a, b)


def load_novel(name: str, purpose: str) -> GoldNovel:
    """Load one novel. ``purpose`` says what for; test novels need ``"final-test"`` and are logged."""
    check_allowed([name], purpose)
    if part_of(name) == "test":
        _log_test_access(name)
    d = pdnc_dir() / "data" / name
    text = (d / "novel_text.txt").read_bytes().decode("utf-8")
    if normalize_newlines(text) != text.replace("\u00a0", " ") or text.startswith("\ufeff"):
        raise ValueError(f"{name}: offsets would shift under normalisation")
    characters: list[GoldCharacter] = []
    narrator = None
    for row in _rows(d / "character_info.csv"):
        aliases = {" ".join(str(a).split()) for a in _literal(row["Aliases"])} | {row["Main Name"].strip()}
        pseudo = {a for a in aliases if a.startswith("_") or a == "Narr"}
        if pseudo & {"_narr", "Narr"} and row["Main Name"].strip() not in NOT_A_PERSON:
            narrator = int(row["Character ID"])
        aliases -= pseudo
        characters.append(
            GoldCharacter(
                int(row["Character ID"]),
                row["Main Name"].strip(),
                sorted(aliases - {""}),
                row["Gender"],
                row["Category"],
            )
        )
    lookup: dict[str, int] = {}
    for c in characters:
        lookup.setdefault(c.name, c.id)
    for c in characters:
        for alias in c.aliases:
            lookup.setdefault(alias, c.id)
    skip = {c.id for c in characters if c.name in NOT_A_PERSON}

    def person(raw: str) -> int | None:
        cid = lookup.get(" ".join(raw.split()))
        return None if cid is None or cid in skip else cid

    quotes: list[GoldQuote] = []
    for row in _rows(d / "quotation_info.csv"):
        parts = [_tidy(text, a, b) for a, b in _literal(row["quoteByteSpans"])]
        parts = [p for p in parts if p.end > p.start]
        if not parts:
            continue
        people = [person(str(x)) for x in _literal(row["addressees"])]
        quotes.append(
            GoldQuote(
                row["quoteID"],
                sorted(parts, key=lambda s: s.start),
                person(row["speaker"]),
                QUOTE_TYPES.get(row["quoteType"], "unknown"),
                [x for x in people if x is not None],
            )
        )
    quotes.sort(key=lambda q: q.start)
    meta = next(r for r in _rows(pdnc_dir() / "PDNC-Novel-Index.csv") if r["Folder Name"] == name)
    return GoldNovel(
        name, AUTHORS[name], part_of(name), meta["Narrative Person"].startswith("1"), text,
        [c for c in characters if c.id not in skip], quotes, narrator,
    )  # fmt: skip


def _log_test_access(name: str) -> None:
    """Leave a trace whenever a test novel is opened, so "looked at once" can be checked."""
    log = os.environ.get("FULLCAST_TEST_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"novel": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
