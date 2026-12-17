"""The frozen train / validation / test split of PDNC, by novel, and the guard around the test novels.

``splits.json`` was written and committed before any model or rule was tuned. ``make_split`` is kept so
anyone can check that the file is what the seeded draw produces and was not hand-picked.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

Part = Literal["train", "validation", "test"]
SEED = 20261217
TEST_NOVELS = 8

# PDNC folder name -> author code, copied from PDNC-Novel-Index.csv.
AUTHORS = {
    "AHandfulOfDust": "WAUG",
    "APassageToIndia": "FORS",
    "ARoomWithAView": "FORS",
    "AlicesAdventuresInWonderland": "CARR",
    "AnneOfGreenGables": "MONT",
    "DaisyMiller": "JAME",
    "Emma": "AUST",
    "HardTimes": "DICK",
    "HowardsEnd": "FORS",
    "MansfieldPark": "AUST",
    "NightAndDay": "WOOL",
    "NorthangerAbbey": "AUST",
    "OliverTwist": "DICK",
    "Persuasion": "AUST",
    "PrideAndPrejudice": "AUST",
    "SenseAndSensibility": "AUST",
    "TheAgeOfInnocence": "WHAR",
    "TheAwakening": "CHOP",
    "TheGambler": "DOST",
    "TheInvisibleMan": "WELL",
    "TheManWhoWasThursday": "CHES",
    "TheMysteriousAffairAtStyles": "CHRI",
    "ThePictureOfDorianGray": "WILD",
    "TheSignOfTheFour": "DOYL",
    "TheSportOfTheGods": "DUNB",
    "TheSunAlsoRises": "HEMI",
    "WhereAngelsFearToTread": "FORS",
    "WinnieThePooh": "MILN",
}


class TestSetViolation(RuntimeError):
    """Code that trains or tunes tried to read a test novel."""

    __test__ = False  # not a pytest class


def make_split(seed: int = SEED) -> dict[Part, list[str]]:
    """Draw the split.

    * Test: 8 novels by 8 authors who have only one novel in PDNC, so no test author is ever seen in
      training. That makes the test set new authors as well as new books.
    * Validation: Pride and Prejudice is placed here by hand, because the spec asks for one of its scenes
      as a regression test and a regression test is looked at constantly. Three more are drawn.
    * Training: the rest.
    """
    rng = random.Random(seed)
    per_author: dict[str, list[str]] = {}
    for novel, author in AUTHORS.items():
        per_author.setdefault(author, []).append(novel)
    single = sorted(v[0] for v in per_author.values() if len(v) == 1)
    test = sorted(rng.sample(single, TEST_NOVELS))
    rest = sorted(set(AUTHORS) - set(test) - {"PrideAndPrejudice"})
    validation = sorted(["PrideAndPrejudice", *rng.sample(rest, 3)])
    train = sorted(set(rest) - set(validation))
    return {"train": train, "validation": validation, "test": test}


@lru_cache(maxsize=1)
def load_split() -> dict[str, Any]:
    raw = resources.files("fullcast.data").joinpath("splits.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


def novels(part: Part) -> list[str]:
    return list(load_split()[part])


def part_of(novel: str) -> Part:
    for part in ("train", "validation", "test"):
        if novel in load_split()[part]:
            return part  # type: ignore[return-value]
    raise KeyError(f"{novel} is not in the PDNC split")


def check_allowed(names: list[str], purpose: str) -> None:
    """Raise if any test novel is used for anything other than the final, one-off scoring."""
    if purpose == "final-test":
        return
    blocked = [n for n in names if part_of(n) == "test"]
    if blocked:
        raise TestSetViolation(f"{', '.join(blocked)}: test novels may not be used for {purpose}")
