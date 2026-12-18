"""The surroundings of a line: its speech verb, the narration around it, and the lines before it."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from fullcast.text.model import Book, Quote

_SUBJECT = (
    r"(?:he|she|I|they|it|we|(?:(?:the|a|an|my|his|her|our|their|poor|old|young|little|dear|good)\s+){0,3}[a-z]+(?:-[a-z]+)?"
    r"|(?:(?:the|my|poor|old|young|little|dear|good)\s+)*(?:[A-Z][\w’'-]*\.?\s+){0,3}[A-Z][\w’'-]*)"
)
_NOT_VERB = frozenset(
    [
        "he",
        "she",
        "i",
        "they",
        "it",
        "we",
        "the",
        "a",
        "an",
        "my",
        "his",
        "her",
        "our",
        "their",
        "and",
        "but",
        "or",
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
        "was",
        "were",
        "is",
        "are",
        "be",
        "been",
        "had",
        "has",
        "have",
        "did",
        "do",
        "does",
        "would",
        "could",
        "should",
        "might",
        "must",
        "may",
        "can",
        "shall",
        "will",
        "who",
        "which",
        "that",
        "this",
        "these",
        "those",
        "there",
        "here",
        "then",
        "when",
        "while",
        "where",
        "if",
        "than",
        "very",
        "too",
        "also",
        "just",
        "still",
        "even",
        "only",
        "looking",
        "seeming",
        "being",
        "having",
        "taking",
        "holding",
        "turning",
        "without",
        "after",
        "before",
        "until",
        "under",
        "over",
        "into",
        "upon",
    ]
)
_AFTER_INVERTED = re.compile(rf"^[\s,_—-]*([a-z]+(?:\s+(?:out|in|on|up))?)\s+({_SUBJECT})(?=[\s,.;:!?—-]|$)")
_AFTER_PLAIN = re.compile(
    rf"^[\s,_—-]*({_SUBJECT})\s+(?:(?:\w+ly|then|only|again|at last|almost|half|just)\s+)?([a-z]+)\b"
)
_BEFORE_PLAIN = re.compile(
    rf"({_SUBJECT})\s+(?:(?:\w+ly|then|only|again|at last|almost|half|just)\s+)?([a-z]+)((?:\s+[\w’'-]+){{0,9}})[,:]?\s*[—-]*\s*$"
)

VERB_STEMS = frozenset(
    [
        "say",
        "cry",
        "reply",
        "return",
        "answer",
        "ask",
        "exclaim",
        "add",
        "continue",
        "observe",
        "rejoin",
        "whisper",
        "repeat",
        "begin",
        "interrupt",
        "resume",
        "remark",
        "call",
        "shout",
        "mutter",
        "murmur",
        "declare",
        "enquire",
        "inquire",
        "protest",
        "pursue",
        "retort",
        "respond",
        "explain",
        "persist",
        "urge",
        "demand",
        "sigh",
        "laugh",
        "groan",
        "sob",
        "scream",
        "stammer",
        "falter",
        "insist",
        "suggest",
        "admit",
        "agree",
        "correct",
        "grumble",
        "advise",
        "sing",
        "scold",
        "command",
        "order",
        "warn",
        "beg",
        "plead",
        "giggle",
        "chuckle",
        "snap",
        "growl",
        "gasp",
        "pant",
        "moan",
        "wail",
        "whimper",
        "lament",
        "muse",
        "reason",
        "announce",
        "propose",
        "object",
        "confess",
        "venture",
        "hint",
        "tease",
        "sneer",
        "ejaculate",
        "conclude",
        "assent",
        "echo",
        "write",
        "think",
        "tell",
        "speak",
        "go",
        "hiss",
        "bawl",
        "roar",
        "yell",
        "bellow",
        "shriek",
        "squeak",
        "drawl",
        "lisp",
        "croak",
        "breathe",
        "blurt",
        "acknowledge",
        "affirm",
        "argue",
        "assure",
        "boast",
        "complain",
        "concede",
        "counter",
        "deny",
        "implore",
        "joke",
        "maintain",
        "mumble",
        "nod",
        "note",
        "offer",
        "pronounce",
        "query",
        "quip",
        "recite",
        "report",
        "smile",
        "snarl",
        "state",
        "stutter",
        "swear",
        "thunder",
        "twitter",
        "utter",
        "vow",
        "whine",
        "yawn",
        "chime",
        "interpose",
        "reiterate",
        "stipulate",
        "apologise",
        "apologize",
        "entreat",
        "beseech",
        "cheer",
        "remind",
        "reprove",
        "rebuke",
        "soliloquise",
        "soliloquize",
        "simper",
        "snort",
        "splutter",
        "rasp",
        "bark",
        "hail",
        "invite",
        "inform",
        "request",
        "proceed",
        "burst",
        "break",
        "put",
        "threaten",
        "accuse",
        "reflect",
        "wonder",
        "comment",
        "mock",
        "jeer",
        "taunt",
        "gibe",
        "storm",
        "rage",
        "fume",
        "weep",
        "blubber",
        "snivel",
        "coo",
        "purr",
        "soothe",
        "console",
        "comfort",
        "pray",
        "crow",
        "sniff",
        "grunt",
        "bleat",
        "howl",
        "screech",
        "pipe",
        "quaver",
        "hesitate",
        "quote",
        "expostulate",
        "remonstrate",
        "exult",
        "rejoice",
        "triumph",
        "intone",
        "chant",
        "hum",
    ]
)
_IRREGULAR = {
    "said": "say", "says": "say", "cried": "cry", "cries": "cry", "replied": "reply", "replies": "reply",
    "began": "begin", "begun": "begin", "sang": "sing", "sung": "sing", "wrote": "write", "thought": "think",
    "told": "tell", "spoke": "speak", "went": "go", "swore": "swear", "denied": "deny", "besought": "beseech",
    "burst": "burst", "broke": "break", "put": "put", "wept": "weep", "quoth": "say", "pled": "plead",
}  # fmt: skip


def stem(word: str) -> str | None:
    """The speech verb behind an inflected form, or None when the word is not one."""
    w = word.lower().split()[0]
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    for cut, add in (
        ("", ""),
        ("ed", ""),
        ("d", ""),
        ("ied", "y"),
        ("s", ""),
        ("es", ""),
        ("ing", ""),
        ("ing", "e"),
    ):
        if cut and not w.endswith(cut):
            continue
        base = w[: len(w) - len(cut)] + add
        if base in VERB_STEMS:
            return base
        if (
            cut in ("ed", "ing")
            and not add
            and len(base) > 3
            and base[-1] == base[-2]
            and base[:-1] in VERB_STEMS
        ):
            return base[:-1]
    return None


@dataclass(slots=True)
class LineContext:
    """What surrounds one line. ``verb`` is a verb stem or "" when the line has no speech tag."""

    text: str
    verb: str
    verb_word: str
    before: str  # narration of the same paragraph before the line, or the paragraph that leads into it
    after: str  # narration after the first part, up to the end of the paragraph
    previous: list[str]  # up to three earlier lines, oldest first


def _flat(s: str) -> str:
    return " ".join(s.split())


def find_tag(before: str, after: str) -> tuple[str, str]:
    """(verb stem, word as written) of the speech tag next to a line."""
    m = _AFTER_INVERTED.match(after)
    if m and m.group(1).split()[0] not in _NOT_VERB:
        v = stem(m.group(1))
        if v:
            return v, m.group(1)
    m = _AFTER_PLAIN.match(after)
    if m and m.group(2) not in _NOT_VERB:
        v = stem(m.group(2))
        if v:
            return v, m.group(2)
    tail = re.split(r"(?<!Mr)(?<!Mrs)(?<!Dr)[.!?]\s+", before)[-1]
    if tail.rstrip().endswith((",", ":", "—", "-")) or before.rstrip().endswith(":"):
        for m in reversed(list(re.finditer(r"[a-z]+", tail))):
            v = stem(m.group(0))
            if v and v not in {"go", "put", "break", "note", "state", "order", "report", "reason", "offer"}:
                return v, m.group(0)
    return "", ""


def line_context(book: Book, n: int, back: int = 3) -> LineContext:
    """Context of ``book.quotes[n]``."""
    q = book.quotes[n]
    t = book.text
    starts = _paragraph_starts(book)
    first = book.paragraphs[max(0, bisect.bisect_right(starts, q.start) - 1)]
    last = book.paragraphs[max(0, bisect.bisect_right(starts, q.end - 1) - 1)]
    prev = book.quotes[n - 1] if n else None
    nxt = book.quotes[n + 1] if n + 1 < len(book.quotes) else None
    lo = max(first.start, prev.end + 1 if prev else 0)
    before = _flat(t[lo : max(lo, q.start - 1)])
    if not before and first.index > 0:
        lead = book.paragraphs[first.index - 1]
        tail = t[lead.start : lead.end]
        if lead.chapter == first.chapter and (not prev or prev.end < lead.start):
            before = _flat(tail[-260:])
    hi = min(last.end, nxt.start - 1 if nxt else len(t))
    if len(q.parts) > 1:
        bits = [t[a.end + 1 : b.start - 1] for a, b in zip(q.parts, q.parts[1:], strict=False)]
        after = _flat(" ".join(bits) + " " + t[q.end + 1 : hi])
    else:
        after = _flat(t[q.end + 1 : hi])
    verb, word = find_tag(before, after)
    earlier: list[Quote] = []
    for p in reversed(book.quotes[max(0, n - back) : n]):
        if p.chapter != q.chapter or q.paragraphs[0] - p.paragraphs[-1] > 6:
            break
        earlier.append(p)
    return LineContext(q.words(t), verb, word, before, after, [p.words(t) for p in reversed(earlier)])


_cache: dict[int, list[int]] = {}


def _paragraph_starts(book: Book) -> list[int]:
    key = id(book)
    if key not in _cache or len(_cache[key]) != len(book.paragraphs):
        _cache.clear()
        _cache[key] = [p.start for p in book.paragraphs]
    return _cache[key]
