"""What the text around a line says about who speaks it, as numbers for each (line, character) pair.

This module only reads the book; nothing here decides anything. The same evidence feeds training and use.
"""

from __future__ import annotations

import bisect
import itertools
import math
import re
from dataclasses import dataclass, field

from fullcast.speakers.names import Mention, Person, expand_aliases, find_mentions, parse
from fullcast.text.model import Paragraph, Span

SPEECH_VERBS = frozenset(
    [
        "said",
        "says",
        "say",
        "cried",
        "cries",
        "replied",
        "replies",
        "returned",
        "answered",
        "asked",
        "asks",
        "exclaimed",
        "added",
        "continued",
        "observed",
        "rejoined",
        "whispered",
        "repeated",
        "began",
        "interrupted",
        "resumed",
        "remarked",
        "called",
        "shouted",
        "muttered",
        "murmured",
        "declared",
        "enquired",
        "inquired",
        "protested",
        "pursued",
        "retorted",
        "responded",
        "explained",
        "persisted",
        "urged",
        "demanded",
        "sighed",
        "laughed",
        "groaned",
        "sobbed",
        "screamed",
        "stammered",
        "faltered",
        "insisted",
        "suggested",
        "admitted",
        "agreed",
        "corrected",
        "grumbled",
        "advised",
        "sang",
        "scolded",
        "commanded",
        "ordered",
        "warned",
        "begged",
        "pleaded",
        "giggled",
        "chuckled",
        "snapped",
        "growled",
        "gasped",
        "panted",
        "moaned",
        "wailed",
        "whimpered",
        "lamented",
        "mused",
        "reasoned",
        "announced",
        "proposed",
        "objected",
        "confessed",
        "ventured",
        "hinted",
        "teased",
        "sneered",
        "ejaculated",
        "quoth",
        "concluded",
        "assented",
        "echoed",
        "wrote",
        "thought",
        "told",
        "spoke",
        "went",
        "hissed",
        "bawled",
        "roared",
        "yelled",
        "bellowed",
        "shrieked",
        "squeaked",
        "drawled",
        "lisped",
        "croaked",
        "breathed",
        "blurted",
        "acknowledged",
        "affirmed",
        "argued",
        "assured",
        "boasted",
        "complained",
        "conceded",
        "countered",
        "denied",
        "implored",
        "inquires",
        "joked",
        "maintained",
        "mumbled",
        "nodded",
        "noted",
        "offered",
        "ordered",
        "pronounced",
        "queried",
        "quipped",
        "recited",
        "reported",
        "smiled",
        "snarled",
        "stated",
        "stuttered",
        "swore",
        "thundered",
        "twittered",
        "uttered",
        "vowed",
        "whined",
        "yawned",
        "chimed",
        "faltered",
        "interposed",
        "reiterated",
        "stipulated",
        "apologised",
        "apologized",
        "entreated",
        "besought",
        "cheered",
        "reminded",
        "reproved",
        "rebuked",
        "soliloquised",
        "simpered",
        "snorted",
        "spluttered",
    ]
)
MALE, FEMALE = {"he", "him", "his", "himself"}, {"she", "her", "hers", "herself"}
_WORDS = re.compile(r"[A-Za-z][\w’']*")
_PRONOUN = re.compile(r"(?<![\w’'])(he|she|I|they)(?![\w’'])")
_VOCATIVE_BEFORE = re.compile(
    r"(?:^|[,;—!?.-]\s*|\b(?:dear|my|oh|ah|o|yes|no|well|but|and|now|come|poor|old)[,]?\s+)$", re.I
)

_MEN = "father husband brother son uncle nephew grandfather papa man gentleman boy fellow lad king priest vicar doctor"
_WOMEN = "mother wife sister daughter aunt niece grandmother mamma woman lady girl lass queen nurse housekeeper maid"
_NOUN_GENDER = {**dict.fromkeys(_MEN.split(), "M"), **dict.fromkeys(_WOMEN.split(), "F")}
_NOUN = (
    r"(?P<d{0}>his|her|the|their|my|a)\s+(?:[a-z]+\s+){{0,2}}?(?P<n{0}>"
    + "|".join(_NOUN_GENDER)
    + r")(?![\w-])"
)
_NOUN_TAG = re.compile(
    rf"^[\s\"”’',.!?—-]*(?:(?P<v1>[a-z]+)\s+{_NOUN.format(1)}|{_NOUN.format(2)}\s+(?:\w+ly\s+)?(?P<v2>[a-z]+))",
    re.I,
)
_LEAD_PRONOUN = re.compile(
    r"\b(he|she)\s+(?:\w+ly\s+)?([a-z]+)(?:\s+(?:to|at)\s+[\w\s’'.]{1,30})?(?:,[^,]{1,40})?\s*[,:—-]+$", re.I
)
_SIR = re.compile(
    r"(?:^|[,;.!?—-])\s*(?:(?:my\s+)?(?:dear|good)\s+)?(?:sir|mister|father|papa)(?=\s*(?:[,;.!?—-]|$))", re.I
)
_MADAM = re.compile(
    r"(?:^|[,;.!?—-])\s*(?:(?:my\s+)?(?:dear|good)\s+)?(?:madam|ma’am|ma'am|miss|mother|mamma)(?=\s*(?:[,;.!?—-]|$))",
    re.I,
)

FEATURES = (
    "tag_after", "tag_before", "tag_verb_known", "tag_pronoun_fits", "tag_pronoun_clashes", "tag_is_i",
    "narration_before", "narration_after", "only_one_in_narration", "first_in_narration", "in_line",
    "called_in_line", "called_in_previous", "called_in_next", "previous_line_tag", "lead_in", "recency",
    "recency_rank", "mentions_near", "frequency", "male", "female", "narrator", "line_position",
)  # fmt: skip


@dataclass(slots=True)
class Line:
    """One line of speech with the narration of its own paragraph(s) split out."""

    index: int
    parts: list[Span]
    first_paragraph: int
    last_paragraph: int
    chapter: int
    before: Span | None = None  # narration from the paragraph start (or an earlier line) to this line
    inside: list[Span] = field(default_factory=list)
    after: Span | None = None  # narration from this line to the paragraph end (or the next line)


class Evidence:
    """Everything needed to describe the lines of one book to the model."""

    def __init__(self, text: str, paragraphs: list[Paragraph], lines: list[list[Span]], people: list[Person]):
        self.text = text
        self.paragraphs = paragraphs
        self.people = {p.id: p for p in people}
        self.forms = expand_aliases(people)
        self.narrator = next((p.id for p in people if p.narrator), None)
        self._par_starts = [p.start for p in paragraphs]
        self._spans = sorted((s.start, s.end) for parts in lines for s in parts)
        self._span_starts = [a for a, _ in self._spans]
        self.mentions = find_mentions(text, self.forms)
        self._m_starts = [m.start for m in self.mentions]
        self.in_quote = [self.quoted(m.start) for m in self.mentions]
        self.narrated = [m for m, q in zip(self.mentions, self.in_quote, strict=True) if not q]
        self._n_starts = [m.start for m in self.narrated]
        self.counts: dict[int, int] = {}
        for m in self.mentions:
            self.counts[m.person] = self.counts.get(m.person, 0) + 1
        self._surnames = {p.id: parse(p.name).surname for p in people}
        self._titles = {p.id: {t for a in (p.name, *p.aliases) for t in parse(a).titles} for p in people}
        self.lines = self._make_lines(lines)
        self.tags = [self._tag(line) for line in self.lines]
        self.called = [self._called(line) for line in self.lines]

    # ------------------------------------------------------------------ lookups
    def paragraph_at(self, pos: int) -> int:
        return max(0, bisect.bisect_right(self._par_starts, pos) - 1)

    def quoted(self, pos: int) -> bool:
        i = bisect.bisect_right(self._span_starts, pos) - 1
        return i >= 0 and pos < self._spans[i][1]

    def between(self, a: int, b: int, narrated: bool = False) -> list[Mention]:
        items, starts = (self.narrated, self._n_starts) if narrated else (self.mentions, self._m_starts)
        return items[bisect.bisect_left(starts, a) : bisect.bisect_left(starts, b)]

    def _make_lines(self, lines: list[list[Span]]) -> list[Line]:
        out: list[Line] = []
        spans = self._spans
        for n, parts in enumerate(lines):
            first, last = self.paragraph_at(parts[0].start), self.paragraph_at(parts[-1].start)
            p0, p1 = self.paragraphs[first], self.paragraphs[last]
            i = bisect.bisect_left(self._span_starts, parts[0].start)
            lo = max(p0.start, spans[i - 1][1]) if i else p0.start
            j = bisect.bisect_right(self._span_starts, parts[-1].start)
            hi = min(p1.end, spans[j][0]) if j < len(spans) else p1.end
            line = Line(n, parts, first, last, p0.chapter)
            line.before = Span(lo, parts[0].start) if parts[0].start - lo > 2 else None
            line.after = Span(parts[-1].end, hi) if hi - parts[-1].end > 2 else None
            line.inside = [Span(a.end, b.start) for a, b in itertools.pairwise(parts) if b.start > a.end]
            out.append(line)
        return out

    # ------------------------------------------------------------------ speech tags
    def _tag(self, line: Line) -> tuple[int | None, str, bool, bool]:
        """(named character, pronoun, verb is a known speech verb, tag comes after the words)."""
        segments = [(s, True) for s in line.inside] + ([(line.after, True)] if line.after else [])
        for seg, _ in segments:
            found = self._tag_in(seg.start, min(seg.end, seg.start + 90))
            if found:
                return (*found, True)
        if line.before:
            found = self._tag_in(
                max(line.before.start, line.before.end - 110), line.before.end, backwards=True
            )
            if found:
                return (*found, False)
        return None, "", False, False

    def _tag_in(self, a: int, b: int, backwards: bool = False) -> tuple[int | None, str, bool] | None:
        text = self.text[a:b]
        if not backwards:
            stop = re.search(r"[.!?;]\s+[A-Z]|\n\s*\n", text)
            # Full stops in "Mr." do not end the tag.
            if stop and not re.search(r"\b(?:Mr|Mrs|Dr|St|Ms)$", text[: stop.start()]):
                b = a + stop.start() + 1
                text = self.text[a:b]
        else:
            cut = [m.end() for m in re.finditer(r"(?<!Mr)(?<!Mrs)(?<!Dr)[.!?]\s+(?=[A-Z])", text)]
            if cut:
                a += cut[-1]
                text = self.text[a:b]
        words = [(m.group(0), a + m.start(), a + m.end()) for m in _WORDS.finditer(text)]
        verbs = [w for w in words if w[0].lower() in SPEECH_VERBS]
        named = self.between(a, b, narrated=True)
        if verbs:
            verb = verbs[-1] if backwards else verbs[0]
            near = [m for m in named if m.end <= verb[1] and self._gap(m.end, verb[1]) <= 2]
            near = (
                near[-1:] or [m for m in named if m.start >= verb[2] and self._gap(verb[2], m.start) <= 2][:1]
            )
            pron = [
                w for w in words if w[0] in ("he", "she", "I", "they", "He", "She", "They")
                and ((verb[1] - w[2] >= 0 and self._gap(w[2], verb[1]) <= 2) or 0 <= w[1] - verb[2] <= 2)
            ]  # fmt: skip
            if near and not (pron and abs(pron[0][1] - verb[1]) < abs(near[0].start - verb[1])):
                return near[0].person, "", True
            if pron:
                return None, pron[0][0].lower() if pron[0][0] != "I" else "I", True
            return None, "", True
        if named and not backwards and named[0].start - a <= 12:
            return named[0].person, "", False
        p = _PRONOUN.search(text)
        if p and p.start() <= 12 and not backwards:
            return None, p.group(1), False
        return None

    def noun_tag(self, n: int) -> tuple[str, str, str]:
        """A tag with a noun in place of a name: ("her", "father", "M") for "cried her father"."""
        line = self.lines[n]
        if self.tags[n][0] is not None:
            return "", "", ""
        for seg in [*line.inside, *([line.after] if line.after else [])]:
            m = _NOUN_TAG.match(self.text[seg.start : seg.start + 90])
            if m and (m.group("v1") or m.group("v2")).lower() in SPEECH_VERBS:
                noun = (m.group("n1") or m.group("n2")).lower()
                return (m.group("d1") or m.group("d2")).lower(), noun, _NOUN_GENDER.get(noun, "")
        return "", "", ""

    def relative(self, n: int, owner: bool = False) -> int | None:
        """Who "her father" or "his wife" is, when the surname settles it: Elizabeth Bennet -> Mr. Bennet."""
        owner_word, noun, gender = self.noun_tag(n)
        if owner_word not in ("his", "her") or noun not in (
            "father",
            "mother",
            "husband",
            "wife",
            "papa",
            "mamma",
        ):
            return None
        owner_gender = "M" if owner_word == "his" else "F"
        i = bisect.bisect_left(self._m_starts, self.lines[n].parts[-1].end) - 1
        for m in reversed(self.mentions[max(0, i - 25) : i + 1]):
            if self.people[m.person].gender != owner_gender:
                continue
            surname = self._surnames.get(m.person, "")
            fits = [
                p.id for p in self.people.values()
                if p.id != m.person and p.gender == gender and surname and self._surnames.get(p.id) == surname
                and (("mrs" in self._titles[p.id]) if gender == "F" else bool(self._titles[p.id] & {"mr", "sir", "lord"}))
            ]  # fmt: skip
            return (m.person if owner else fits[0]) if len(fits) == 1 else None
        return None

    def addressed(self, n: int) -> str:
        """Gender of the person a line is spoken to, if it says "sir" or "madam" (M, F or nothing)."""
        said = " ".join(s.of(self.text) for s in self.lines[n].parts)
        sir, madam = bool(_SIR.search(said)), bool(_MADAM.search(said))
        return "M" if sir and not madam else "F" if madam and not sir else ""

    def spoken_to_gender(self, n: int) -> str:
        """Gender the neighbouring lines give this line's speaker: the one before or after says "Sir"."""
        line = self.lines[n]
        votes = set()
        for k, gap in ((n - 1, line.first_paragraph), (n + 1, line.last_paragraph)):
            if 0 <= k < len(self.lines) and self.lines[k].chapter == line.chapter:
                other = self.lines[k]
                if 0 < abs(gap - (other.last_paragraph if k < n else other.first_paragraph)) <= 2:
                    votes.add(self.addressed(k))
        votes.discard("")
        return votes.pop() if len(votes) == 1 else ""

    def lead_gender(self, n: int) -> str:
        """Gender of a pronoun that leads into a line: "on seeing whom, she said to the girls, ..."."""
        sentence = self._lead(n)
        found = _LEAD_PRONOUN.search(self.text[sentence.start : sentence.end]) if sentence else None
        if not found or (found.group(2) or "said").lower() not in SPEECH_VERBS:
            return ""
        return "M" if found.group(1).lower() == "he" else "F"

    def answered_by_relative(self, n: int) -> int | None:
        """ "What do you mean?" - "My dear," replied her husband: the first line is the wife's."""
        if n + 1 >= len(self.lines) or self.lines[n + 1].chapter != self.lines[n].chapter:
            return None
        if self.lines[n + 1].first_paragraph - self.lines[n].last_paragraph not in (1, 2):
            return None
        return self.relative(n + 1, owner=True)

    def lead_subject(self, n: int) -> int | None:
        """The subject of a sentence that leads into a line: "Irma lifted a serious face, and said: ..."

        The sentence may stand in the same paragraph or be the end of the one before. It must contain a
        speech verb, and a sentence whose subject is a pronoun tells nothing here.
        """
        sentence = self._lead(n)
        if sentence is None:
            return None
        text = self.text[sentence.start : sentence.end]
        words = [w.lower() for w in _WORDS.findall(text)]
        if not any(w in SPEECH_VERBS for w in words[-9:]):
            return None
        named = self.between(sentence.start, sentence.end, narrated=True)
        # "met by Lydia, who, flying to her, cried": the person before the last "who" is the subject.
        who = [m.start() + sentence.start for m in re.finditer(r",\s+who\b", text)]
        if who:
            near = [m for m in named if 0 <= who[-1] - m.end <= 2]
            if near:
                return near[-1].person
        if words[0] in ("he", "she", "they", "i", "it"):
            return None
        return named[0].person if named else None

    def _lead(self, n: int) -> Span | None:
        """The last sentence before a line, in its own paragraph or the one before, if it leads into it."""
        line = self.lines[n]
        if line.before:
            a, b = line.before.start, line.before.end
        elif line.first_paragraph > 0:
            p = self.paragraphs[line.first_paragraph - 1]
            a, b = p.start, p.end
            i = bisect.bisect_left(self._span_starts, b) - 1
            if i >= 0 and self._spans[i][0] >= a:
                a = min(b, self._spans[i][1] + 1)
        else:
            return None
        text = self.text[a:b].rstrip(" \n\"\u201c\u2018'")
        if not text.endswith((",", ":", "-", "\u2014")):
            return None
        cut = [m.end() for m in re.finditer(r"(?<!Mr)(?<!Mrs)(?<!Dr)(?<!St)[.!?]\s+(?=[A-Z])", text)]
        start = cut[-1] if cut else 0
        return Span(a + start, a + len(text)) if len(text) - start > 3 else None

    def _gap(self, a: int, b: int) -> int:
        return len(_WORDS.findall(self.text[a:b]))

    def _called(self, line: Line) -> set[int]:
        """Characters addressed by name inside the line ("Come here, Lizzy.")."""
        out: set[int] = set()
        for s in line.parts:
            for m in self.between(s.start, s.end):
                before = self.text[max(s.start, m.start - 12) : m.start].replace("\n", " ")
                after = self.text[m.end : min(s.end, m.end + 1)]
                if (after == "" or after in ",!?.;—-") and _VOCATIVE_BEFORE.search(before):
                    out.add(m.person)
        return out

    # ------------------------------------------------------------------ candidates
    def candidates(self, first: int, last: int, limit: int = 16) -> list[int]:
        """People who could speak lines ``first``..``last``: named nearby first, then most recent."""
        a, b = self.lines[first], self.lines[last]
        lo = self.paragraphs[max(0, a.first_paragraph - 1)].start
        hi = self.paragraphs[min(len(self.paragraphs) - 1, b.last_paragraph + 1)].end
        order: list[int] = []
        seen: set[int] = set()

        def add(person: int | None) -> None:
            if person is not None and person not in seen:
                seen.add(person)
                order.append(person)

        near: dict[int, float] = {}
        for m in self.between(lo, hi):
            near[m.person] = near.get(m.person, 0) + (0.4 if self.quoted(m.start) else 1)
        add(self.narrator)
        for person in sorted(near, key=lambda k: (-near[k], k)):
            add(person)
        i = bisect.bisect_left(self._m_starts, lo) - 1
        chapter_start = next((p.start for p in self.paragraphs if p.chapter == a.chapter), 0)
        while i >= 0 and len(order) < limit and self.mentions[i].start > min(chapter_start, lo) - 20000:
            add(self.mentions[i].person)
            i -= 1
        j = bisect.bisect_left(self._m_starts, hi)
        stop = hi + 1500
        while j < len(self.mentions) and len(order) < limit and self.mentions[j].start < stop:
            add(self.mentions[j].person)
            j += 1
        return order[:limit]

    # ------------------------------------------------------------------ features
    def features(self, n: int, people: list[int]) -> list[list[float]]:
        line = self.lines[n]
        tag_person, tag_pron, tag_known, tag_after = self.tags[n]
        before = self.between(line.before.start, line.before.end, True) if line.before else []
        after = self.between(line.after.start, line.after.end, True) if line.after else []
        for s in line.inside:
            after = self.between(s.start, s.end, True) + after
        around = {m.person for m in before + after}
        said = {m.person for s in line.parts for m in self.between(s.start, s.end)}
        called = self.called[n]
        prev_near = n > 0 and line.first_paragraph - self.lines[n - 1].last_paragraph <= 2
        next_near = n + 1 < len(self.lines) and self.lines[n + 1].first_paragraph - line.last_paragraph <= 2
        called_prev = self.called[n - 1] if prev_near else set()
        called_next = self.called[n + 1] if next_near else set()
        prev_tag = self.tags[n - 1][0] if prev_near else None
        lead: set[int] = set()
        if line.before is None and line.first_paragraph > 0:
            q = self.paragraphs[line.first_paragraph - 1]
            tail = self.text[q.start : q.end].rstrip()
            if tail[-1:] in ":," and not self.quoted(q.end - 2):
                cut = max(tail.rfind(". "), tail.rfind("! "), tail.rfind("? "), 0)
                first = self.between(q.start + cut, q.end, True)[:1]
                lead = {m.person for m in first}
        last_seen: dict[int, int] = {}
        i = bisect.bisect_left(self._n_starts, line.parts[0].start) - 1
        floor = line.parts[0].start - 12000
        need = set(people)
        while i >= 0 and self.narrated[i].start > floor and len(last_seen) < len(need):
            m = self.narrated[i]
            if m.person in need:
                last_seen.setdefault(m.person, line.parts[0].start - m.start)
            i -= 1
        rank = {p: r for r, p in enumerate(sorted(last_seen, key=lambda k: last_seen[k]))}
        near: dict[int, int] = {}
        for m in self.between(line.parts[0].start - 3000, line.parts[-1].end + 800):
            near[m.person] = near.get(m.person, 0) + 1
        gender_wanted = {"he": "M", "she": "F"}.get(tag_pron.lower())
        rows = []
        for c in people:
            person = self.people[c]
            g = person.gender
            rows.append(
                [
                    float(tag_person == c and tag_after),
                    float(tag_person == c and not tag_after),
                    float(tag_person == c and tag_known),
                    float(gender_wanted is not None and g == gender_wanted and not person.narrator),
                    float(
                        (gender_wanted is not None and g not in (gender_wanted, "U"))
                        or (tag_pron == "I" and not person.narrator)
                    ),
                    float(tag_pron == "I" and person.narrator),
                    float(sum(m.person == c for m in before) > 0),
                    float(sum(m.person == c for m in after) > 0),
                    float(around == {c}),
                    float(bool(before or after) and (before or after)[0].person == c),
                    float(c in said),
                    float(c in called),
                    float(c in called_prev),
                    float(c in called_next),
                    float(prev_tag == c),
                    float(c in lead),
                    math.exp(-last_seen.get(c, 12000) / 1500),
                    1 / (1 + rank.get(c, 12)),
                    min(near.get(c, 0), 12) / 12,
                    math.log1p(self.counts.get(c, 0)) / 7,
                    float(g == "M"),
                    float(g == "F"),
                    float(person.narrator),
                    float(bool(line.before or line.after or line.inside)),
                ]
            )
        return rows
