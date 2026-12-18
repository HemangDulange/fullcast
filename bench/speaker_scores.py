"""Shared by the validation and final benchmarks: run the trained ranker on a novel and cache its scores."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from fullcast.data.pdnc import GoldNovel
from fullcast.eval.cast import match_cast
from fullcast.eval.lines import LabelledLines, label_lines
from fullcast.speakers.attribute import model_folder
from fullcast.speakers.characters import find_characters
from fullcast.speakers.decode import LineScores
from fullcast.speakers.evidence import Evidence
from fullcast.speakers.model import SpeakerRanker

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Scored:
    gold: GoldNovel
    lines: LabelledLines
    scores: list[LineScores]
    to_gold: dict[int, int | None]  # character id used by the ranker -> annotated id


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def score_novel(gold: GoldNovel, cast: str, ranker: SpeakerRanker, key: str) -> Scored:
    lines = label_lines(gold)
    people = gold.people() if cast == "given" else find_characters(lines.book)
    mapping: dict[int, int | None] = (
        {p.id: p.id for p in people} if cast == "given" else match_cast(people, gold.people())
    )
    cache = ROOT / "work" / "speaker_scores" / f"{key[:12]}-{gold.name}-{cast}.json"
    if cache.exists():
        scores = [LineScores(**d) for d in json.loads(cache.read_text())]
    else:
        ev = Evidence(gold.text, lines.book.paragraphs, lines.parts, people)
        scores = ranker.score(ev)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([asdict(s) for s in scores]))
    return Scored(gold, lines, scores, mapping)


def load_ranker() -> tuple[SpeakerRanker, str]:
    folder = model_folder()
    return SpeakerRanker(folder, 2), digest(folder / "speaker.onnx")
