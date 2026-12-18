"""Who says every line of a book: characters, then the ranker, then the conversation step."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Protocol

from fullcast.speakers.characters import find_characters
from fullcast.speakers.decode import ChainWeights, Decision, LineScores, decode
from fullcast.speakers.evidence import Evidence
from fullcast.speakers.names import Person
from fullcast.text.model import Book, Span


class Ranker(Protocol):
    def score(self, ev: Evidence, progress: Callable[[float], None] | None = None) -> list[LineScores]: ...


@dataclass(slots=True)
class Attribution:
    people: list[Person]
    quotes: list[int]  # Book.quotes index of each decided line
    decisions: list[Decision]
    scores: list[LineScores]  # kept so corrections can be applied without running the model again


@lru_cache(maxsize=2)
def chain_weights(cast: str = "found") -> ChainWeights:
    """Weights fitted on the validation novels. The confidence curve depends on where the cast came from:
    "found" for characters Fullcast finds itself, "given" for a checked cast list."""
    raw = json.loads(resources.files("fullcast.speakers").joinpath("chain.json").read_text(encoding="utf-8"))
    curve = raw["calibration"][cast]
    return ChainWeights(**raw["weights"], knots_x=curve["x"], knots_y=curve["y"])


def spoken(book: Book) -> tuple[list[int], list[list[Span]]]:
    """The lines that need a speaker; quoted words and titles do not."""
    keep = [q for q in book.quotes if q.kind != "mention"]
    return [q.index for q in keep], [q.parts for q in keep]


def attribute(
    book: Book,
    ranker: Ranker,
    people: list[Person] | None = None,
    corrections: Mapping[int, int] | None = None,
    progress: Callable[[float], None] | None = None,
) -> Attribution:
    """``people`` is a checked cast list; without it the characters are found in the text.

    ``corrections`` maps a quote index to the speaker a reader has confirmed.
    """
    index, parts = spoken(book)
    cast = people if people is not None else find_characters(book)
    ev = Evidence(book.text, book.paragraphs, parts, cast)
    scores = ranker.score(ev, progress)
    weights = chain_weights("given" if people is not None else "found")
    return Attribution(cast, index, decide(index, scores, corrections or {}, weights), scores)


def decide(
    index: Sequence[int], scores: Sequence[LineScores], corrections: Mapping[int, int], weights: ChainWeights
) -> list[Decision]:
    """Run the conversation step; a confirmed speaker also informs the lines around it."""
    fixed = [replace(s, fixed=corrections.get(i)) for i, s in zip(index, scores, strict=True)]
    return decode(fixed, weights)


def model_folder() -> Path:
    import os

    return Path(os.environ.get("FULLCAST_MODELS", Path(__file__).resolve().parents[3] / "models")) / "speaker"
