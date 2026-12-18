"""Give the characters of a training window new names, so the model cannot lean on who they are."""

import random
import re

from fullcast.speakers.first_names import FEMALE_NAMES, MALE_NAMES, name_gender
from fullcast.speakers.names import TITLES, clean
from fullcast.speakers.windows import Stream

SURNAMES = [
    "Abbott",
    "Alder",
    "Ashby",
    "Atwood",
    "Baines",
    "Barlow",
    "Beecham",
    "Birch",
    "Blythe",
    "Bolton",
    "Bradshaw",
    "Brandt",
    "Briggs",
    "Burnham",
    "Calder",
    "Carver",
    "Chalmers",
    "Clegg",
    "Corbett",
    "Crane",
    "Croft",
    "Dalby",
    "Danvers",
    "Denham",
    "Dray",
    "Dunmore",
    "Eaves",
    "Elwood",
    "Farrow",
    "Fenwick",
    "Finch",
    "Foley",
    "Garland",
    "Gibbs",
    "Goddard",
    "Granger",
    "Gresham",
    "Hale",
    "Harding",
    "Harlow",
    "Hatcher",
    "Holt",
    "Hooper",
    "Ingram",
    "Jarvis",
    "Keane",
    "Kendall",
    "Kirby",
    "Lacey",
    "Lambton",
    "Langley",
    "Lockwood",
    "Lowell",
    "Marsh",
    "Mercer",
    "Milner",
    "Morley",
    "Nash",
    "Norwood",
    "Oakes",
    "Orton",
    "Paget",
    "Parrish",
    "Pelham",
    "Pryce",
    "Quill",
    "Radcliffe",
    "Ransome",
    "Redfern",
    "Rowan",
    "Rusk",
    "Sayer",
    "Selwyn",
    "Shaw",
    "Sloane",
    "Stanton",
    "Stokes",
    "Sutton",
    "Tate",
    "Thorne",
    "Tilden",
    "Trent",
    "Upton",
    "Vance",
    "Wainwright",
    "Walden",
    "Warwick",
    "Weston",
    "Whitlock",
    "Winslow",
    "Wyatt",
    "Yardley",
    "Yates",
]
WORD = re.compile(r"[^\W\d_][\w’'-]*")


class Renamer:
    """One consistent set of new names for one window."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.new: dict[str, str] = {}

    def word(self, w: str) -> str:
        if clean(w) in TITLES or not w[0].isupper() or w in ("The", "A", "An", "Of"):
            return w
        if w not in self.new:
            g = name_gender(w)
            pool = sorted(MALE_NAMES if g == "M" else FEMALE_NAMES) if g else SURNAMES
            self.new[w] = self.rng.choice(pool).capitalize()
        return self.new[w]

    def text(self, s: str) -> str:
        return WORD.sub(lambda m: self.word(m.group(0)), s)


def rename_stream(s: Stream, a: int, b: int, text: str, encode, renamer: Renamer) -> Stream:
    """The part ``a:b`` of a chapter's tokens with every name replaced. Positions are recomputed."""
    inside = [n for n in s.names if n[0] >= a and n[1] <= b]
    fresh = encode([renamer.text(" ".join(text[c:d].split("\n"))) for _, _, c, d in inside])
    tokens: list[int] = []
    shift: list[tuple[int, int]] = []  # (old position, change from there on)
    at = a
    for (x, y, _, _), ids in zip(inside, fresh, strict=True):
        tokens += s.tokens[at:x] + ids
        at = y
        shift.append((y, len(tokens) + a - y))
    tokens += s.tokens[at:b]

    def move(p: int) -> int:
        change = 0
        for old, delta in shift:
            if old > p:
                break
            change = delta
        return p - a + change

    keep = [i for i in range(len(s.lines)) if s.opens[i] >= a and s.closes[i] < b]
    return Stream(
        tokens,
        [s.lines[i] for i in keep],
        [move(s.opens[i]) for i in keep],
        [move(s.closes[i]) for i in keep],
        [],
    )
