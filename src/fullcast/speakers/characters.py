"""Find the characters of an unseen book, join their names, and work out gender and narrator.

1. Collect every capitalised phrase with counts of how it is used (after "Mr.", as the subject of "said",
   after "in", when spoken to...).
2. A small logistic model, fitted on the training novels, says which phrases are people.
3. Forms of one person are joined: "Elizabeth", "Lizzy", "Miss Eliza Bennet". Forms that could belong to
   two people stay apart.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from fullcast.speakers.evidence import SPEECH_VERBS
from fullcast.speakers.first_names import canonical, name_gender
from fullcast.speakers.names import TITLES, Person, clean, parse, title_gender
from fullcast.text.model import Book

_TITLE = r"(?:Mr|Mrs|Ms|Dr|St|Capt|Col|Mme|Mlle|Rev|Prof|Sgt|Lt|Gen|Hon)\.?"
_CAP = r"[A-Z][a-zà-ÿ’']*(?:[A-Z][a-zà-ÿ]+)?(?:-[A-Z][a-zà-ÿ]+)*"
_PHRASE = re.compile(
    rf"(?<![\w’'.-])(?:{_TITLE}\s+)?{_CAP}(?:\s+(?:(?:de|von|van|du|la|le|of)\s+)?{_CAP}){{0,3}}"
)
_INITIALS = re.compile(r"(?<![\w’'.-])(?:[A-Z]\.\s*){1,3}[A-Z][a-z]+")
_STOP = frozenset(
    [
        "i",
        "i'm",
        "i've",
        "i'll",
        "i'd",
        "the",
        "a",
        "an",
        "and",
        "but",
        "or",
        "if",
        "so",
        "as",
        "at",
        "in",
        "on",
        "of",
        "to",
        "for",
        "from",
        "by",
        "with",
        "no",
        "not",
        "yes",
        "oh",
        "ah",
        "o",
        "well",
        "then",
        "now",
        "there",
        "here",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "he",
        "she",
        "they",
        "we",
        "you",
        "my",
        "your",
        "his",
        "her",
        "their",
        "our",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "which",
        "is",
        "was",
        "are",
        "were",
        "be",
        "been",
        "do",
        "did",
        "does",
        "have",
        "has",
        "had",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "let",
        "come",
        "go",
        "see",
        "look",
        "one",
        "two",
        "three",
        "all",
        "some",
        "any",
        "every",
        "each",
        "such",
        "never",
        "nothing",
        "perhaps",
        "still",
        "even",
        "just",
        "only",
        "very",
        "too",
        "god",
        "heaven",
        "lord",
        "christ",
        "jesus",
        "christmas",
        "easter",
        "sunday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "english",
        "french",
        "german",
        "american",
        "italian",
        "russian",
        "spanish",
        "england",
        "france",
        "germany",
        "america",
        "italy",
        "russia",
        "london",
        "paris",
        "europe",
        "chapter",
        "volume",
        "book",
        "part",
        "sir",
        "madam",
        "ma'am",
        "ladies",
        "gentlemen",
        "good",
        "great",
        "thank",
        "thanks",
        "please",
        "pray",
        "hush",
        "hullo",
        "hallo",
        "hello",
        "alas",
        "indeed",
        "certainly",
        "however",
        "after",
        "before",
        "while",
        "because",
        "though",
        "although",
        "until",
        "since",
        "once",
        "again",
        "upon",
        "into",
        "over",
        "under",
        "out",
        "up",
        "down",
        "off",
        "about",
        "between",
        "another",
        "other",
        "poor",
        "old",
        "young",
        "little",
        "dear",
        "don't",
        "won't",
        "can't",
        "didn't",
        "couldn't",
        "wouldn't",
        "it's",
        "that's",
        "there's",
        "what's",
        "he's",
        "she's",
        "let's",
        "we'll",
        "you'll",
        "they'll",
        "you're",
        "we're",
        "they're",
        "isn't",
        "wasn't",
        "hadn't",
        "haven't",
        "miss",
        "mr",
        "mrs",
    ]
)
_PLACE_BEFORE = re.compile(
    r"\b(?:in|at|near|from|to|through|towards?|into|of|leave|left|reach(?:ed)?|via)\s+$", re.I
)
_PERSON_VERB = re.compile(
    r"^\s+(?:\w+ly\s+)?(?:looked|turned|smiled|nodded|laughed|sat|stood|rose|came|went|took|had|was|thought|felt|"
    r"knew|saw|seemed|shook|paused|stared|gave|put|made|heard|told|could|would|walked|ran|began|did)\b"
)
_NOMINAL_TAG = re.compile(
    r"^[\s,]*(?:{})\s+(the|a|an)\s+((?:(?:old|young|little|tall|fat|stout|first|second|other|elder|younger)\s+)?"
    r"[a-z]+(?:-[a-z]+)?)(?=[\s,.;:])".format("|".join(sorted(SPEECH_VERBS)))
)
_I = re.compile(r"(?<![\w’'])(?:I|me|my|myself)(?![\w’'])")

SURFACE_FEATURES = (
    "log_count", "titled", "known_first", "tag", "verb_after", "place_before", "called", "mid_sentence",
    "possessive", "in_quote", "multiword", "the_before", "lower_seen",
)  # fmt: skip


@dataclass(slots=True)
class Surface:
    text: str
    count: int = 0
    tag: int = 0
    verb: int = 0
    place: int = 0
    called: int = 0
    mid: int = 0
    possessive: int = 0
    quoted: int = 0
    the: int = 0
    spots: list[int] = field(default_factory=list)


_ROLE = re.compile(
    r"(?<![\w’'.-])[Tt]he\s+((?:Old\s+|Young\s+|Little\s+|Red\s+|White\s+|Mock\s+|March\s+)?(?:King|Queen|Duke|Duchess|"
    r"Prince|Princess|Count|Countess|Baron|Baroness|Marquis|General|Colonel|Captain|Major|Admiral|Doctor|"
    r"Professor|President|Secretary|Inspector|Judge|Bishop|Vicar|Rector|Abbot|Father|Superior|Grandmother|"
    r"Hatter|Gryphon|Caterpillar|Mouse|Cat|Rabbit|Hare|Dormouse|Turtle|Knave|Cook|Dodo|Pigeon|Footman|"
    r"Detective|Editor|Clerk|Mariner|Policeman|Landlord|Nurse|Warden|Governor|Minister|Chairman))(?![\w’'-]|\s+(?:of|[A-Z]))"
)


def _tidy(raw: str) -> str:
    words = raw.split()
    while words and (clean(words[0]).strip("’'") in _STOP) and clean(words[0]) not in TITLES:
        words.pop(0)
    if words and clean(words[0]) in {"the", "old", "young", "little", "poor", "dear"}:
        words.pop(0)
    while words and words[-1].lower() in {"of", "de", "von", "van", "du", "la", "le"}:
        words.pop()
    if words:
        words[-1] = re.sub(r"[’']s?$", "", words[-1])
    return " ".join(w for w in words if w)


class Reader:
    """The capitalised phrases of one book and how they are used."""

    def __init__(self, book: Book):
        self.book = book
        text = book.text
        self.spans = sorted((p.start, p.end) for q in book.quotes if q.kind != "mention" for p in q.parts)
        self.lower = Counter(re.findall(r"(?<![\w’'])[a-z]{3,}", text))
        self.surfaces: dict[str, Surface] = {}
        self.roles: set[str] = set()
        tails = self._tails()
        j = 0
        for p in book.paragraphs:
            if p.kind == "break":
                continue
            roles = {
                m.start(1): f"The {' '.join(m.group(1).split())}"
                for m in _ROLE.finditer(text, p.start, p.end)
            }
            found = [*_PHRASE.finditer(text, p.start, p.end), *_INITIALS.finditer(text, p.start, p.end)]
            for m in sorted(found, key=lambda m: m.start()):
                name = roles.get(m.start()) or _tidy(m.group(0))
                if name.startswith("The ") and m.start() in roles:
                    self.roles.add(name)
                elif (
                    len(name) < 2
                    or clean(name).strip("’'") in _STOP
                    or clean(name) in TITLES
                    or (name.isupper() and len(name) > 4)
                ):
                    continue
                a = m.start() if name in self.roles else m.start() + m.group(0).rfind(name.split()[0])
                while j < len(self.spans) and self.spans[j][1] <= a:
                    j += 1
                quoted = j < len(self.spans) and self.spans[j][0] <= a
                s = self.surfaces.setdefault(name, Surface(name))
                s.count += 1
                s.quoted += quoted
                if len(s.spots) < 400:
                    s.spots.append(a)
                before = text[max(p.start, a - 14) : a]
                stop = a + len(name) - (4 if name in self.roles else 0)
                after = text[stop : stop + 24]
                starts = not before.strip() or before.rstrip()[-1] in '.!?“"‘:—_' or a == p.start
                s.mid += not starts
                s.place += bool(_PLACE_BEFORE.search(before))
                s.the += before.endswith("the ")
                s.possessive += after[:2] in ("’s", "'s")
                s.verb += not quoted and bool(_PERSON_VERB.match(after))
                if quoted:
                    s.called += after[:1] in ",!?.;" and (
                        before.rstrip()[-1:] in ',“"‘!—' or before.endswith(("dear ", "Dear ", "my "))
                    )
                else:
                    s.tag += self._is_tag(before, after, a, tails)

    def _tails(self) -> list[int]:
        return [b for _, b in self.spans]

    def _is_tag(self, before: str, after: str, a: int, tails: list[int]) -> bool:
        w = re.findall(r"[a-z’']+", before.lower())
        if w and w[-1] in SPEECH_VERBS:
            return True
        m = re.match(r"\s+(?:\w+ly\s+)?([a-z]+)", after)
        return bool(m and m.group(1) in SPEECH_VERBS)

    def features(self, s: Surface) -> list[float]:
        n = parse(s.text)
        c = s.count
        rate = [x / c for x in (s.tag, s.verb, s.place, s.called, s.mid, s.possessive, s.quoted)]
        low = self.lower.get(s.text.lower(), 0) if " " not in s.text else 0
        if s.text in self.roles:
            low = self.lower.get(s.text.split()[-1].lower(), 0)
        return [
            math.log1p(c) / 5,
            float(bool(n.titles)),
            float(bool((n.first or n.surname) and name_gender(n.first or n.surname))),
            min(1.0, rate[0] * 4) + 0.5 * float(s.tag >= 2),
            min(1.0, rate[1] * 4),
            rate[2],
            min(1.0, rate[3] * 4),
            rate[4],
            rate[5],
            rate[6],
            float(bool(n.given)),
            0.0 if s.text in self.roles else s.the / c,
            min(1.0, low / c),
        ]


@lru_cache(maxsize=1)
def _weights() -> dict[str, object]:
    raw = resources.files("fullcast.speakers").joinpath("people_model.json").read_text(encoding="utf-8")
    out: dict[str, object] = json.loads(raw)
    return out


def is_person_score(features: list[float]) -> float:
    w = _weights()
    z = float(w["bias"]) + sum(a * b for a, b in zip(w["weights"], features, strict=True))  # type: ignore[arg-type, call-overload]
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass(slots=True)
class Found:
    person: Person
    mentions: int
    evidence: list[str]


def _pronoun_gender(text: str, spots: Iterable[int]) -> tuple[int, int]:
    """Pronouns in the rest of the sentence after a name: (he/him/his, she/her)."""
    he = she = 0
    for a in spots:
        tail = re.split(r"[.!?;“\"]", text[a : a + 160])[0]
        words = re.findall(r"\b(he|him|his|himself|she|her|hers|herself)\b", tail)
        if words:
            he += words[0] in ("he", "him", "his", "himself")
            she += words[0] in ("she", "her", "hers", "herself")
    return he, she


def find_characters(book: Book, threshold: float = 0.5) -> list[Person]:
    return [f.person for f in discover(book, threshold)]


def discover(book: Book, threshold: float = 0.5) -> list[Found]:
    reader = Reader(book)
    people = {
        s.text: s for s in reader.surfaces.values()
        if (s.count >= 2 or s.tag) and is_person_score(reader.features(s)) >= threshold
    }  # fmt: skip
    for s in reader.surfaces.values():  # a full name seen once can still connect "Emma" and "Miss Woodhouse"
        n = parse(s.text)
        linked = any(parse(f).surname == n.surname for f in people if f != s.text and parse(f).titles)
        if s.text not in people and n.given and n.first in people and linked:
            people[s.text] = s
    groups = _join(book, people)
    out: list[Found] = []
    for forms in groups:
        total = sum(people[f].count for f in forms)
        spots = [a for f in forms for a in people[f].spots]
        gender, why = _gender(book.text, forms, spots)
        full = [f for f in forms if parse(f).given]
        titled = [f for f in forms if parse(f).titles]
        pool = [f for f in full if people[f].count >= 3] or titled or full or forms
        best = max(pool, key=lambda f: (people[f].count, len(f)))
        out.append(Found(Person(0, best, sorted(forms), gender), total, why))
    out.extend(_nominals(book, out))
    out.sort(key=lambda f: (-f.mentions, f.person.name))
    _add_narrator(book, out, people)
    for i, f in enumerate(out):
        f.person.id = i
    return out


def _gender(text: str, forms: list[str], spots: list[int]) -> tuple[str, list[str]]:
    for f in forms:
        g = title_gender(f)
        if g:
            return g, [f"called “{f}”"]
    he, she = _pronoun_gender(text, spots)
    firsts = Counter(g for f in forms if (g := name_gender(parse(f).first or parse(f).surname)))
    why = [f"“he/his” follows the name {he} times, “she/her” {she} times"] if he + she else []
    if he + she >= 4 and max(he, she) >= 2.5 * min(he, she):
        return ("M" if he > she else "F"), why
    if firsts:
        g = firsts.most_common(1)[0][0]
        return g, [*why, "usual gender of the first name"]
    if he != she:
        return ("M" if he > she else "F"), why
    return "U", why


def _join(book: Book, people: dict[str, Surface]) -> list[list[str]]:
    """Group the forms of each person."""
    names = {f: parse(f) for f in people}
    parent = {f: f for f in people}

    def find(f: str) -> str:
        while parent[f] != f:
            f = parent[f]
        return f

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    together = _named_together(book, people)

    def apart(root: str, f: str, strict: bool = False) -> bool:
        """Are two groups named side by side ("Mr. Emerson and George")? Then they are two people."""
        a = [x for x in people if find(x) == find(root)]
        b = [x for x in people if find(x) == find(f)]
        both = sum(together[frozenset((x, y))] for x in a for y in b)
        least = min(sum(people[x].count for x in a), sum(people[x].count for x in b))
        return (both >= 2 and both >= 0.04 * least) or (strict and both >= 1)

    def gender_of(f: str) -> str | None:
        g = title_gender(f) or (name_gender(names[f].first) if names[f].given else None)
        return g

    ordered = sorted(people, key=lambda f: (-people[f].count, f))
    full = [f for f in ordered if names[f].given]
    # 1. Full names with the same surname and the same (nick)name: "Eliza Bennet" = "Elizabeth Bennet".
    for i, a in enumerate(full):
        for b in full[:i]:
            na, nb = names[a], names[b]
            if (
                na.surname == nb.surname
                and canonical(na.first) & canonical(nb.first)
                and gender_of(a) == gender_of(b)
            ):
                union(b, a)

    def join_first_names() -> None:
        """A bare first name joins the only full name it can belong to; otherwise the most frequent by far."""
        for f in ordered:  # "Miss Lucy" and "Aunt Celia" are Lucy and Celia
            n = names[f]
            if (
                n.titles
                and not n.given
                and n.surname in people
                and name_gender(n.surname)
                and "mrs" not in n.titles
            ):
                union(n.surname, f)
        for f in ordered:
            n = names[f]
            if n.given or n.titles or any(find(g) == find(f) for g in full):
                continue
            owners_count: Counter[str] = Counter()
            for g in full:
                husband = (
                    "mrs" in names[g].titles and name_gender(names[g].first) == "M"
                )  # "Mrs. Charles Musgrove"
                if canonical(names[g].first) & canonical(f) and not husband:
                    owners_count[find(g)] += people[g].count
            ranked = [(g, c) for g, c in owners_count.most_common(3) if not apart(g, f)]
            if ranked and (len(ranked) == 1 or ranked[0][1] >= 4 * ranked[1][1]):
                union(ranked[0][0], f)

    join_first_names()
    # 2. The same name with and without a title: "Professor Godbole" = "Godbole"; "Mr." and "Mrs." stay apart.
    by_surname: dict[str, list[str]] = defaultdict(list)
    for f in ordered:
        if not names[f].given:
            by_surname[names[f].surname].append(f)
    for surname, forms in by_surname.items():
        titled: dict[str, list[str]] = defaultdict(list)
        for f in forms:
            if names[f].titles:
                g = title_gender(f) or "N"
                key = "Mrs" if "mrs" in names[f].titles else ("Miss" if "miss" in names[f].titles else g)
                titled[key].append(f)
        if titled.get("N") and len(titled) == 2 and "M" in titled:
            titled["M"].extend(titled.pop("N"))
        for group in titled.values():
            for f in group[1:]:
                union(group[0], f)
        owners = [find(g[0]) for g in titled.values()]
        with_first = {find(f) for f in full if names[f].surname == surname}
        men = [k for k in titled if k in ("M", "N")]
        # A titled surname joins the only full name with that surname and a fitting gender.
        for key, group in titled.items():
            want = {"M": "M", "Mrs": "F", "Miss": "F", "F": "F"}.get(key)
            fits = {r for r in with_first if gender_of(r) in (None, want) or want is None}
            if len(fits) != 1 or apart(next(iter(fits)), group[0], strict=key == "Mrs"):
                continue
            if key != "Mrs" or ("Miss" not in titled and len(with_first) == 1):
                union(next(iter(fits)), group[0])
        if surname in people:
            everyone = {
                r for r in {find(x) for x in owners} | {find(x) for x in with_first} if not apart(r, surname)
            }
            if len(everyone) == 1:
                union(next(iter(everyone)), surname)
            elif men and name_gender(surname) is None:
                union(titled[men[0]][0], surname)  # a bare "Darcy" is the man, not his sister
    join_first_names()
    # 4. Nicknames without a surname: "Lizzy" = "Elizabeth".
    for f in ordered:
        n = names[f]
        if n.given or n.titles:
            continue
        for g in ordered:
            m = names[g]
            if (
                g != f
                and not m.given
                and not m.titles
                and f.lower() != g.lower()
                and find(f) != find(g)
                and g.lower() in canonical(f)
                and people[g].count >= people[f].count
                and not apart(g, f)
                and not any(_RANKED & set(names[x].titles) for x in ordered if find(x) == find(g))
            ):
                union(g, f)
                break
    groups: dict[str, list[str]] = defaultdict(list)
    for f in ordered:
        groups[find(f)].append(f)
    return list(groups.values())


_RANKED = {"mrs", "lady", "lord", "sir", "king", "queen", "prince", "princess", "duke", "duchess"}
_SAID_BY = re.compile(r"^[\s,]*(?:{})\s+$".format("|".join(sorted(SPEECH_VERBS))))


def _named_together(book: Book, people: dict[str, Surface]) -> Counter[frozenset[str]]:
    """How often two names occur in the same sentence of narration."""
    out: Counter[frozenset[str]] = Counter()
    spots = sorted((a, f) for f, s in people.items() for a in s.spots)
    quoted = sorted((p.start, p.end) for q in book.quotes for p in q.parts)
    j = 0
    prev: list[tuple[int, str]] = []
    for a, f in spots:
        while j < len(quoted) and quoted[j][1] <= a:
            j += 1
        if j < len(quoted) and quoted[j][0] <= a:
            continue
        prev = [(b, g) for b, g in prev if a - b < 160]
        for b, g in prev:
            if g != f and not re.search(r"[!?;“”\"]|(?<!Mr)(?<!Mrs)(?<!Dr)\.\s|\n\s*\n", book.text[b:a]):
                out[frozenset((f, g))] += 1
        prev.append((a, f))
    for q in book.quotes:  # someone who says "Lizzy, where is he?" is not Lizzy
        if q.kind != "speech":
            continue
        tail = book.text[q.parts[0].end + 1 : q.parts[0].end + 60]
        speakers = [f for f in people if f in tail and _SAID_BY.search(tail[: tail.index(f)])]
        if not speakers:
            continue
        speaker = max(speakers, key=len)
        for f in people:
            # Only the first part: a later one may be a reply inside the same paragraph.
            if f != speaker and re.search(rf"(?:^|[,!]\s){re.escape(f)}(?=[,!?.])", q.parts[0].of(book.text)):
                out[frozenset((f, speaker))] += 2
    return out


_MEN = {"man", "gentleman", "boy", "waiter", "porter", "driver", "coachman", "landlord", "butler", "footman", "clerk",
        "policeman", "officer", "king", "lad", "fellow", "priest", "vicar", "guard", "soldier", "sailor", "barber"}  # fmt: skip
_WOMEN = {"woman", "lady", "girl", "landlady", "maid", "housekeeper", "queen", "waitress", "matron", "lass", "nurse",
          "cook", "governess", "widow", "duchess", "housemaid", "concierge"}  # fmt: skip


def _nominals(book: Book, known: list[Found]) -> list[Found]:
    """People with no name who speak more than once: "said the landlord"."""
    hits: Counter[str] = Counter()
    for q in book.quotes:
        if q.kind == "mention":
            continue
        for p in q.parts:
            m = _NOMINAL_TAG.match(book.text[p.end + 1 : p.end + 80])
            if m:
                noun = m.group(2)
                if noun.split()[-1] not in {
                    "other",
                    "voice",
                    "first",
                    "second",
                    "latter",
                    "former",
                    "whole",
                    "same",
                    "last",
                }:
                    hits[noun] += 1
    out = []
    for noun, n in hits.items():
        head = noun.split()[-1]
        if n < 2 and head not in _MEN | _WOMEN:
            continue
        gender = "M" if head in _MEN else "F" if head in _WOMEN else "U"
        name = f"The {noun}"
        out.append(
            Found(Person(0, name, [f"the {noun}", f"The {noun}"], gender), n, [f"speaks as “the {noun}”"])
        )
    return out


def first_person(book: Book) -> bool:
    """Does the narration itself say "I"?"""
    said = words = 0
    quoted = [p for q in book.quotes for p in q.parts]
    for p in book.paragraphs:  # headings are not paragraphs, so "CHAPTER I" does not count
        if p.kind == "prose":
            said += len(_I.findall(book.text[p.start : p.end]))
            words += (p.end - p.start) // 6
    for s in quoted:
        said -= len(_I.findall(s.of(book.text)))
        words -= (s.end - s.start) // 6
    return said / max(1, words) > 0.006


def _add_narrator(book: Book, found: list[Found], people: dict[str, Surface]) -> None:
    """In a first-person book, mark who "I" is: someone others speak to by name but the narration never names."""
    if not first_person(book):
        return
    best: tuple[float, Found] | None = None
    for f in found:
        own = [people[a] for a in f.person.aliases if a in people]
        count = sum(s.count for s in own)
        called = sum(s.called for s in own)
        narrated = count - sum(s.quoted for s in own)
        if called >= 4 and narrated <= 0.2 * count:
            score = called * (1 - narrated / count)
            if best is None or score > best[0]:
                best = (score, f)
    if best:
        best[1].person.narrator = True
        best[1].evidence.append("spoken to by name, but the narration says “I” instead")
    else:
        found.append(Found(Person(0, "Narrator", [], "U", True), 1, ["the narration says “I”"]))
