"""Shared by tuning and the final score: the labelled lines with the real run-up to each one.

Every labelled line is read with the six lines before it and the speakers Fullcast finds for them, as in
the app. Contexts and model outputs are cached under work/.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fullcast.data.gutenberg import load
from fullcast.emotion.context import LineContext, line_context
from fullcast.emotion.model import EmotionModel
from fullcast.speakers.attribute import chain_weights, decide, model_folder, spoken
from fullcast.speakers.characters import find_characters
from fullcast.speakers.evidence import Evidence
from fullcast.speakers.model import SpeakerRanker
from fullcast.text.model import Book

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "bench/data/emotion_lines.jsonl"
RUN_UP = 6


@dataclass
class Example:
    row: dict  # type: ignore[type-arg]
    contexts: list[LineContext]  # the run-up, then the line itself
    speakers: list[int | None]


def rows(part: str | None = None) -> list[dict]:  # type: ignore[type-arg]
    data = [json.loads(x) for x in LINES.read_text(encoding="utf-8").splitlines()]
    return [r for r in data if part is None or r["part"] == part]


def find(book: Book, row: dict) -> int:  # type: ignore[type-arg]
    """The quote a labelled line came from, by its words and the narration after it."""
    same = [q.index for q in book.quotes if q.words(book.text) == row["text"]]
    if len(same) > 1:
        same = [i for i in same if line_context(book, i).after[:300] == row["after"]] or same
    return same[0]


def examples(part: str) -> list[Example]:
    """Labelled lines of one part with their run-up. The book is read, never its labels, to get speakers."""
    cache = ROOT / "work" / f"emotion_examples_{part}.json"
    if not cache.exists():
        ranker = SpeakerRanker(model_folder(), 2)
        out = []
        by_book = defaultdict(list)
        for r in rows(part):
            by_book[r["gutenberg"]].append(r)
        for number, items in by_book.items():
            book = load(number)
            index, parts = spoken(book)
            at = {q: i for i, q in enumerate(index)}
            here = [at[find(book, r)] for r in items]
            wanted = {j for i in here for j in range(max(0, i - RUN_UP), i + 1)}
            ev = Evidence(book.text, book.paragraphs, parts, find_characters(book))
            decisions = decide(index, ranker.score(ev, only=wanted), {}, chain_weights("found"))
            for r, i in zip(items, here, strict=True):
                run = [i]
                for j in range(i - 1, max(-1, i - 1 - RUN_UP), -1):
                    a, b = ev.lines[j], ev.lines[run[0]]
                    if a.chapter != b.chapter or b.first_paragraph - a.last_paragraph > 8:
                        break
                    run.insert(0, j)
                out.append(
                    {
                        "row": r,
                        "contexts": [asdict(line_context(book, index[j])) for j in run],
                        "speakers": [decisions[j].speaker for j in run],
                    }
                )
            print(book.title, len(items), flush=True)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(out), encoding="utf-8")
    return [
        Example(d["row"], [LineContext(**c) for c in d["contexts"]], d["speakers"])
        for d in json.loads(cache.read_text(encoding="utf-8"))
    ]


def outputs(data: list[Example], name: str, folder: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Model probabilities and raw strengths for every run-up and line."""
    cache = ROOT / "work" / f"emotion_outputs_{name}.npz"
    sizes = [len(e.contexts) for e in data]
    if cache.exists():
        z = np.load(cache)
        p, s = z["p"], z["s"]
    else:
        p, s = EmotionModel(folder, 2).read([c for e in data for c in e.contexts])
        np.savez(cache, p=p, s=s)
    ends = np.cumsum(sizes)
    return [(p[b - n : b], s[b - n : b]) for n, b in zip(sizes, ends, strict=True)]
