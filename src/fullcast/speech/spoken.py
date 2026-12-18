"""Rewrite printed text as it would be read aloud.

The voice model pauses at every full stop, so "Mr. Bennet" used to come out as "Mister. Bennet". After this
step a full stop remains only where a sentence really ends. Numbers, times, money, initials and the old
spellings of nineteenth-century books are written out as words.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

TITLES = {
    "Mr": "Mister", "Mrs": "Missus", "Ms": "Miz", "Messrs": "Messers", "Dr": "Doctor", "Prof": "Professor", "Rev": "Reverend",
    "Revd": "Reverend", "Hon": "Honourable", "Capt": "Captain", "Col": "Colonel", "Gen": "General", "Maj": "Major",
    "Lieut": "Lieutenant", "Lt": "Lieutenant", "Sergt": "Sergeant", "Sgt": "Sergeant", "Corp": "Corporal", "Adm": "Admiral",
    "Gov": "Governor", "Pres": "President", "Supt": "Superintendent", "Mme": "Madame", "Mlle": "Mademoiselle", "Mons": "Monsieur",
    "Fr": "Father",
}  # fmt: skip
AFTER_NAME = {"Esq": "Esquire", "Jr": "Junior", "Jun": "Junior", "Sr": "Senior", "Sen": "Senior"}
PHRASES = {
    "i.e.": "that is", "e.g.": "for example", "viz.": "namely", "etc.": "et cetera", "&c.": "et cetera", "&c": "et cetera",
    "vs.": "versus", "v.": "versus", "cf.": "compare", "ibid.": "ibidem", "P.S.": "postscript", "N.B.": "nota bene",
    "a.m.": "A M", "p.m.": "P M", "A.M.": "A M", "P.M.": "P M", "A.D.": "A D", "B.C.": "B C", "R.S.V.P.": "R S V P", "Q.E.D.": "Q E D",
}  # fmt: skip
PLAIN = {
    "Nos": "numbers", "Vol": "volume", "vol": "volume", "Chap": "chapter", "chap": "chapter", "pp": "pages", "Bros": "Brothers",
    "Co": "Company", "Ltd": "Limited", "Inc": "Incorporated", "Dept": "Department", "Ave": "Avenue", "Rd": "Road", "Sq": "Square",
    "Mt": "Mount", "Ft": "Fort", "ft": "feet", "lb": "pound", "lbs": "pounds", "oz": "ounces", "cwt": "hundredweight", "yds": "yards",
    "Jan": "January", "Feb": "February", "Aug": "August", "Sept": "September", "Oct": "October", "Nov": "November", "Dec": "December",
}  # fmt: skip
OLD_SPELLINGS = {
    "to-day": "today", "to-morrow": "tomorrow", "to-night": "tonight", "shew": "show", "shewed": "showed", "shewn": "shown",
    "shewing": "showing", "chuse": "choose", "chusing": "choosing", "surprize": "surprise", "surprized": "surprised", "connexion": "connection",
    "gaol": "jail", "gaoler": "jailer", "phantasy": "fantasy", "despatch": "dispatch", "staid": "stayed", "ancle": "ankle", "stile": "style",
    "segar": "cigar", "develope": "develop", "recal": "recall", "grey": "gray", "waggon": "wagon", "ideot": "idiot", "ecstacy": "ecstasy",
    "an't": "aren't", "to-do": "to do", "any one": "anyone", "every one": "everyone", "&": "and", "o'": "o",
}  # fmt: skip
_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORDINAL = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def number(n: int) -> str:
    if n < 0:
        return "minus " + number(-n)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _UNITS[n % 10] if n % 10 else "")
    if n < 1000:
        return f"{_UNITS[n // 100]} hundred" + (f" and {number(n % 100)}" if n % 100 else "")
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return f"{number(n // size)} {name}" + (
                f"{' and' if rest < 100 else ''} {number(rest)}" if rest else ""
            )
    raise AssertionError


def ordinal(n: int) -> str:
    words = number(n)
    head, sep, last = re.match(r"(.*?)([- ]?)(\w+)$", words).groups()  # type: ignore[union-attr]
    last = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return head + sep + last


def year(n: int) -> str:
    if n % 1000 < 10 and n >= 1000:
        return number(n)
    if 1100 <= n < 2000 or 2010 <= n < 2100:
        tail = n % 100
        return f"{number(n // 100)} " + (
            "hundred" if tail == 0 else f"oh {number(tail)}" if tail < 10 else number(tail)
        )
    return number(n)


def roman(s: str) -> int | None:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    if not re.fullmatch(r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})", s) or not s:
        return None
    total = 0
    for a, b in zip(s, s[1:] + " ", strict=True):
        total += -values[a] if b != " " and values[b] > values[a] else values[a]
    return total


def _sub(pattern: str, flags: int = 0) -> Callable[[str, Callable[[re.Match[str]], str]], str]:
    rx = re.compile(pattern, flags)
    return lambda s, f: rx.sub(f, s)


_TITLE = _sub(rf"\b({'|'.join(sorted(TITLES, key=len, reverse=True))})\.(?=\s|—|-|$)")
_TITLE_BARE = _sub(r"\b(Mr|Mrs|Dr|Messrs)\b(?!\.)(?=\s+[A-Z])")
_AFTER = _sub(rf"\b({'|'.join(AFTER_NAME)})\.")
_PHRASE = _sub(
    r"(?<![\w.])(" + "|".join(re.escape(p) for p in sorted(PHRASES, key=len, reverse=True)) + r")(?![\w])"
)
_PLAIN = _sub(rf"\b({'|'.join(PLAIN)})\.(?=[\s,;:)]|$)")
_INITIALS = _sub(r"\b((?:[A-Z]\.\s?)+)(?=\s*[A-Z][a-z]|[\s,;:!?”\"’')—-]|$)")
_STREET = _sub(r"\bSt\.(?=(\s+|$)([A-Z]?)(\w*))")


def _ends_sentence(text: str, end: int) -> bool:
    """Does a sentence end after an abbreviation that stands at ``end``? Yes at the end of the text or
    before a capital letter that does not look like a continuing name."""
    rest = text[end:].lstrip()
    closing = rest.lstrip("”\"’')")
    return not closing or bool(
        re.match(
            r"(?:The|A|An|He|She|It|They|We|You|I|There|This|That|But|And|So|Then|When|What|His|Her|In|At|On|If|No|Yes)\b",
            closing,
        )
    )


def expand(text: str, replacements: Mapping[str, str] | None = None) -> str:
    """The words to speak. ``replacements`` is the reader's own dictionary: printed form -> respelling."""
    s = text.replace("\u00a0", " ")
    for a, b in (replacements or {}).items():
        s = re.sub(rf"(?<![\w’'-]){re.escape(a)}(?![\w-])", lambda _m, b=b: b, s)  # type: ignore[misc]
    s = re.sub(r"[_*]+", "", s)
    s = re.sub(r"\[[^\]]{0,80}\]", "", s)  # footnote marks and editor's notes
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\.(?:\s?\.){2,}", "…", s)
    s = re.sub(r"-{2,}|\s[–—]\s|–(?=\D)", "—", s)
    s = re.sub(r"\b([A-Z])(?:——+|—(?=[\s,.;]))", r"\1 blank", s)  # "Lord B——" hides a name

    def street(m: re.Match[str]) -> str:
        gap, capital, rest = m.group(1), m.group(2), m.group(3)
        before = s[: m.start()].rstrip()
        named_before = re.search(r"(?:[A-Z][\w’']+|\d+(?:st|nd|rd|th))$", before)
        # "Bond St." follows a name; "St. James" precedes one. "in St. James's St. James waited" is rare.
        is_saint = bool(capital) and not (named_before and (_ends_sentence(s, m.end()) or not rest))
        if (
            is_saint
            and named_before
            and not re.search(
                r"(?:^|[\s(“\"‘—])(?:of|at|in|to|from|near|by|the|and|Mount|Port|Old|Great|Little)\s+\w*$",
                before,
            )
        ):
            is_saint = not re.search(r"(?:[a-z]\s|^)[A-Z][\w’']+$", before) or not gap
        if is_saint:
            return "Saint"
        return "Street" + ("." if _ends_sentence(s, m.end()) else "")

    s = _STREET(s, street)
    s = re.sub(r"\bSt(?=\s+[A-Z][a-z])", "Saint", s)
    s = _TITLE(s, lambda m: TITLES[m.group(1)])
    s = _TITLE_BARE(s, lambda m: TITLES[m.group(1)])
    s = _AFTER(s, lambda m: AFTER_NAME[m.group(1)] + ("." if _ends_sentence(m.string, m.end()) else ""))
    s = _PHRASE(
        s,
        lambda m: (
            PHRASES[m.group(1)]
            + ("." if m.group(1).endswith(".") and _ends_sentence(m.string, m.end()) else "")
        ),
    )
    s = re.sub(r"\bNo\.\s*(?=\d)", "number ", s)
    s = _PLAIN(s, lambda m: PLAIN[m.group(1)] + ("." if _ends_sentence(m.string, m.end()) else ""))
    s = _numbers(s)
    s = _INITIALS(s, _initials)
    s = _roman_numerals(s)
    for old, new in OLD_SPELLINGS.items():
        if old in ("&", "o'"):
            continue
        s = re.sub(
            rf"(?<![\w-]){re.escape(old)}(?![\w-])",
            lambda m, new=new: new.capitalize() if m.group(0)[0].isupper() else new,  # type: ignore[misc]
            s,
            flags=re.I,
        )  # type: ignore[misc]
    s = s.replace("&", " and ")
    s = re.sub(
        r"\b([A-Z]{3,})\b",
        lambda m: m.group(1).capitalize() if re.search(r"[AEIOUY]", m.group(1)) else " ".join(m.group(1)),
        s,
    )
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _initials(m: re.Match[str]) -> str:
    letters = " ".join(re.findall(r"[A-Z]", m.group(1)))
    after = m.string[m.end() :].lstrip()
    if len(letters) == 1 and not re.match(r"[A-Z][a-z]", after) and m.group(1).strip() == "I.":
        return m.group(1)  # "So did I." is a sentence, not an initial
    return (
        letters + ("." if not after or after[0] in '”"' else "") + (" " if m.group(1).endswith(" ") else "")
    )


_CLOCK = {0: "o'clock", 15: "fifteen", 30: "thirty", 45: "forty-five"}


def _numbers(s: str) -> str:
    def clock(m: re.Match[str]) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        return number(h) + (
            " o'clock" if mins == 0 else f" oh {number(mins)}" if mins < 10 else f" {number(mins)}"
        )

    s = re.sub(
        r"\b([01]?\d|2[0-3])[:.]([0-5]\d)(?=\s*(?:A M|P M|o’clock|o'clock|train|in the (?:morning|evening|afternoon))|\b(?=[,;.!?]?\s))(?<=:\d\d)",
        clock,
        s,
    )
    s = re.sub(r"\b([01]?\d|2[0-3])\.([0-5]\d)(?=\s*(?:A M|P M|train|express))", clock, s)
    s = re.sub(r"£\s?(\d[\d,]*)(?:\s?(\d+)s\.?)?(?:\s?(\d+)d\.?)?", _pounds, s)
    s = re.sub(
        r"\$\s?(\d[\d,]*)(?:\.(\d\d))?",
        lambda m: (
            f"{number(_int(m.group(1)))} dollar{'s' if _int(m.group(1)) != 1 else ''}"
            + (f" and {number(int(m.group(2)))} cents" if m.group(2) and int(m.group(2)) else "")
        ),
        s,
    )
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th|d)\b", lambda m: ordinal(int(m.group(1))), s)
    s = re.sub(
        rf"\b({_MONTHS})\s+(\d{{1,2}})(?=\b(?!\d))", lambda m: f"{m.group(1)} {ordinal(int(m.group(2)))}", s
    )
    s = re.sub(rf"\b(\d{{1,2}})\s+(?=(?:{_MONTHS})\b)", lambda m: f"{ordinal(int(m.group(1)))} ", s)
    s = re.sub(
        r"\b(1[0-9]{3}|20[0-9]{2})(?:[-–]|—)(\d{2})\b",
        lambda m: f"{year(int(m.group(1)))} to {number(int(m.group(2)))}",
        s,
    )
    s = re.sub(r"(?<![\d,.])(1[1-9]\d\d|20\d\d)(?![\d,]|\.\d)", lambda m: year(int(m.group(1))), s)
    s = re.sub(
        r"\b(\d[\d,]*)\.(\d+)\b",
        lambda m: f"{number(_int(m.group(1)))} point {' '.join(_UNITS[int(c)] for c in m.group(2))}",
        s,
    )
    s = re.sub(r"\b(\d+)\s?%", lambda m: f"{number(int(m.group(1)))} percent", s)
    s = (
        re.sub(r"(\d)\s*[½]", r"\1 and a half", s)
        .replace("½", "a half")
        .replace("¼", "a quarter")
        .replace("¾", "three quarters")
    )
    return re.sub(
        r"\d[\d,]*", lambda m: number(_int(m.group(0))) + ("," if m.group(0).endswith(",") else ""), s
    )


def _int(raw: str) -> int:
    return int(raw.replace(",", ""))


def _pounds(m: re.Match[str]) -> str:
    n = _int(m.group(1))
    out = f"{number(n)} pound{'s' if n != 1 else ''}" + ("," if m.group(1).endswith(",") else "")
    if m.group(2):
        out += f" {number(int(m.group(2)))} shilling{'s' if m.group(2) != '1' else ''}"
    if m.group(3):
        out += f" {number(int(m.group(3)))} pence"
    return out


_REGNAL = re.compile(
    r"\b(George|Henry|Edward|William|Charles|James|Louis|Richard|Philip|Napoleon|Pius|Elizabeth|Mary|Frederick|Alexander)\s+([IVX]+)\b(\.?)(?=(\s+[a-z])?)"
)
_COUNTED = re.compile(
    r"\b(chapter|volume|book|part|act|scene|canto|number|letter|stave)\s+([IVXLC]+)\b(\.?)", re.I
)


def _roman_numerals(s: str) -> str:
    def regnal(m: re.Match[str]) -> str:
        n = roman(m.group(2))
        if n is None:
            return m.group(0)
        return f"{m.group(1)} the {ordinal(n)}" + ("" if m.group(4) else m.group(3))

    def counted(m: re.Match[str]) -> str:
        n = roman(m.group(2).upper())
        return m.group(0) if n is None else f"{m.group(1)} {number(n)}{m.group(3)}"

    return _COUNTED.sub(counted, _REGNAL.sub(regnal, s))
