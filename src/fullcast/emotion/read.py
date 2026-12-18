"""How every line of a book is spoken."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from importlib import resources
from pathlib import Path

from fullcast.emotion.context import line_context
from fullcast.emotion.model import EmotionModel
from fullcast.emotion.scene import Feeling, SceneWeights, settle
from fullcast.text.model import Book

SCENE_GAP = 8  # this many paragraphs without speech end a scene


@lru_cache(maxsize=1)
def scene_weights() -> SceneWeights:
    raw = json.loads(resources.files("fullcast.emotion").joinpath("scene.json").read_text(encoding="utf-8"))
    return SceneWeights(**raw["weights"])


def scenes(book: Book, quotes: Sequence[int]) -> list[int]:
    """Scene number of each line: a new one starts at a chapter, a break, or a long stretch of narration."""
    breaks = [p.index for p in book.paragraphs if p.kind == "break"]
    out: list[int] = []
    number = 0
    for k, i in enumerate(quotes):
        if k:
            a, b = book.quotes[quotes[k - 1]], book.quotes[i]
            far = b.paragraphs[0] - a.paragraphs[-1] > SCENE_GAP
            cut = any(a.paragraphs[-1] < x < b.paragraphs[0] for x in breaks)
            number += a.chapter != b.chapter or far or cut
        out.append(number)
    return out


def read_emotions(
    book: Book,
    quotes: Sequence[int],
    speakers: Sequence[int | None],
    model: EmotionModel,
    progress: Callable[[float], None] | None = None,
) -> list[Feeling]:
    probs, strength = model.read([line_context(book, i) for i in quotes], progress)
    return settle(probs, strength, speakers, scenes(book, quotes), scene_weights())


def emotion_folder() -> Path:
    from fullcast.speakers.attribute import model_folder

    return model_folder().parent / "emotion"
