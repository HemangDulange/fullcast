"""Phase 1 benchmark: quote detection and the two speaker baselines on PDNC.

usage: python bench/phase1.py [--test]

Without --test only training and validation novels are read. With --test the test novels are scored too;
that is done once, at the end of the phase, because neither the rules nor the baselines are tuned on them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fullcast.baselines.nearest import nearest_name
from fullcast.baselines.novelgraph import predictions, run
from fullcast.data.pdnc import COMMIT, GoldNovel, load_novel
from fullcast.data.split import novels
from fullcast.eval.quotes import Counts, exact, overlap, same_line
from fullcast.eval.speakers import summarise, tally
from fullcast.text.importers import build_book

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "results" / "phase1.json"
WORK = ROOT / "work" / "novelgraph"


def to_single_quotes(text: str) -> str:
    """Re-typeset a double-quoted novel the British way: 'She said "no" to me,' he replied.

    PDNC is all straight double quotes, so this is the only annotated single-quote material available.
    """
    out = []
    for i, c in enumerate(text):
        if c == '"':
            out.append("'")
        elif c == "'":
            prev, nxt = text[i - 1 : i], text[i + 1 : i + 2]
            inner = not (prev.isalnum() and nxt.isalnum()) and (prev.isspace() or prev in tuple(".,!?-"))
            out.append('"' if inner else c)
        else:
            out.append(c)
    return "".join(out)


def score_quotes(golds: list[GoldNovel]) -> dict[str, object]:
    e, o, so = Counts(), Counts(), Counts()
    lines = [0, 0]
    per_novel = {}
    for g in golds:
        pred = [q for q in g.book().quotes if q.kind != "mention"]
        ce, co = exact(pred, g.quotes), overlap(pred, g.quotes)
        e.add(ce)
        o.add(co)
        good, multi = same_line(pred, g.quotes)
        lines = [lines[0] + good, lines[1] + multi]
        single = build_book(to_single_quotes(g.text), g.name, "")
        so.add(overlap([q for q in single.quotes if q.kind != "mention"], g.quotes))
        per_novel[g.name] = {"exact": ce.scores(), "overlap": co.scores()}
    return {
        "novels": len(golds),
        "exact": e.scores(),
        "overlap": o.scores(),
        "split_quotes_joined": {"right": lines[0], "total": lines[1], "share": round(lines[0] / lines[1], 4)},
        "single_quote_typesetting_overlap": so.scores(),
        "per_novel": per_novel,
    }


def main() -> None:
    parts = ["train", "validation"] + (["test"] if "--test" in sys.argv else [])
    result: dict[str, object] = {
        "pdnc_commit": COMMIT,
        "date": time.strftime("%Y-%m-%d"),
        "quotes": {},
        "speakers": {},
    }
    for part in parts:
        purpose = "final-test" if part == "test" else "tuning"
        golds = [load_novel(n, purpose) for n in novels(part)]  # type: ignore[arg-type]
        result["quotes"][part] = score_quotes(golds)  # type: ignore[index]
        tallies: dict[str, dict[str, dict[str, list[int]]]] = {
            "nearest_name": {},
            "novelgraph_given_cast": {},
            "novelgraph_own_cast": {},
        }
        for g in golds:
            tallies["nearest_name"][g.name] = tally(
                g, nearest_name(g.text, g.people(), [q.parts for q in g.quotes])
            )
            ng = run(g, WORK)
            tallies["novelgraph_given_cast"][g.name] = tally(g, predictions(g, ng, "given"))
            tallies["novelgraph_own_cast"][g.name] = tally(g, predictions(g, ng, "own"))
            print(g.name, {k: v[g.name]["all"] for k, v in tallies.items()}, flush=True)
        result["speakers"][part] = {k: summarise(v) for k, v in tallies.items()}  # type: ignore[index]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
