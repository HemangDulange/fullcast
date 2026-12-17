"""Baseline 2: the speaker rules of NovelGraph, my earlier project, run from its own repository."""

from __future__ import annotations

import bisect
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from fullcast.data.pdnc import GoldNovel, external_dir
from fullcast.speakers.names import expand_aliases

URL = "https://github.com/HemangDulange/novelgraph"
COMMIT = "e6283aee2cb42ccfebaf9741507295a4b4fa58b6"
RUNNER = Path(__file__).resolve().parents[3] / "bench" / "novelgraph_runner.py"


def make_job(gold: GoldNovel, work_root: Path) -> dict[str, Any]:
    book = gold.book()
    people = gold.people()
    narrator = next((p.name for p in people if p.narrator), None)
    return {
        "slug": gold.name.lower(),
        "work_root": str(work_root),
        "text": gold.text,
        "narrator": narrator,
        "forms": expand_aliases(people),
        "people": [{"id": p.id, "name": p.name, "gender": p.gender} for p in people],
        "chapters": [
            {
                "start": c.start,
                "end": c.end,
                "paragraphs": [
                    (p.start, p.end) for p in book.paragraphs if p.chapter == c.index and p.kind != "break"
                ],
            }
            for c in book.chapters
        ],
    }


def run(gold: GoldNovel, work: Path) -> dict[str, Any]:
    """Run (or reuse) NovelGraph's output for one novel. Coreference is the slow part and is cached."""
    out = work / f"{gold.name}.out.json"
    if not out.exists():
        work.mkdir(parents=True, exist_ok=True)
        job = work / f"{gold.name}.job.json"
        job.write_text(json.dumps(make_job(gold, work / "root")), encoding="utf-8")
        python = os.environ.get("NOVELGRAPH_PYTHON", "python")
        subprocess.run(
            [python, str(RUNNER), str(external_dir() / "novelgraph"), str(job), str(out)], check=True
        )
    result: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return result


def predictions(gold: GoldNovel, result: dict[str, Any], cast: str) -> list[int | None]:
    """The speaker NovelGraph gives each annotated quote, translated to annotated characters.

    With its own cast, one of its characters counts as an annotated one when most of its aliases belong
    to that character. Names it merges or never finds therefore cost it accuracy, as they would in use.
    """
    data = result[cast]
    if cast == "given":
        mapping: dict[str, int | None] = {c["id"]: int(c["id"]) for c in data["characters"]}
    else:
        forms = expand_aliases(gold.people())
        mapping = {}
        for c in data["characters"]:
            votes: dict[int, int] = {}
            for a in [c["name"], *c["aliases"]]:
                if a in forms:
                    votes[forms[a]] = votes.get(forms[a], 0) + 1
            mapping[c["id"]] = max(votes, key=lambda k: votes[k]) if votes else None
    spans = sorted(data["utterances"])
    starts = [u[0] for u in spans]
    out: list[int | None] = []
    for q in gold.quotes:
        speaker = None
        for part in q.parts:
            i = bisect.bisect_right(starts, part.start) - 1
            if i >= 0 and part.start < spans[i][1] and spans[i][2] is not None:
                speaker = mapping.get(spans[i][2])
                break
        out.append(speaker)
    return out
