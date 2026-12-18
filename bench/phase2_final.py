"""The one look at the test novels: trained speaker model against both baselines.

usage: python bench/phase2_final.py [--rehearse]

--rehearse runs the same code on the validation novels and only prints, to find bugs before the one look.

Everything (model, conversation weights, confidence curve) must be final and committed before this runs.
It refuses to run a second time for the same or another model unless the result file is removed by hand.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fullcast.baselines.nearest import nearest_name
from fullcast.baselines.novelgraph import predictions, run
from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.eval.calibration import reliability, review_curve
from fullcast.eval.lines import to_quotes
from fullcast.eval.speakers import KINDS, bootstrap_interval, summarise, tally
from fullcast.speakers.attribute import chain_weights, model_folder
from phase2_validate import answers
from speaker_scores import Scored, digest, load_ranker, score_novel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "results" / "phase2_test.json"


def one_voice(s: Scored, per_line: list[int | None]) -> list[int | None]:
    """Stricter view of a cast found in the text: when one character was found as two people, only the
    half with more lines counts as that character, because the other half would get another voice."""
    raw = {
        i: max(range(len(x.scores)), key=lambda k, x=x: x.scores[k])
        for i, x in enumerate(s.scores)
        if x.scores
    }  # type: ignore[misc]
    found = {i: s.scores[i].people[k] for i, k in raw.items()}
    size: dict[int, int] = {}
    for p in found.values():
        size[p] = size.get(p, 0) + 1
    main: dict[int, int] = {}
    for p, g in s.to_gold.items():
        if g is not None and size.get(p, 0) > size.get(main.get(g, -1), -1):
            main[g] = p
    from fullcast.speakers.decode import decode

    d = decode(s.scores, chain_weights("found"))
    return [
        g if g is not None and x.speaker == main.get(g) else None for g, x in zip(per_line, d, strict=True)
    ]


def main() -> int:
    rehearse = "--rehearse" in sys.argv
    if OUT.exists() and not rehearse:
        print("The test novels have been scored already; see", OUT)
        return 1
    if rehearse:
        golds = [load_novel(n, "tuning") for n in novels("validation")]
    else:
        golds = [load_novel(n, "final-test") for n in novels("test")]
    ranker, key = load_ranker()
    given = [score_novel(g, "given", ranker, key) for g in golds]
    found = [score_novel(g, "found", ranker, key) for g in golds]
    wg, wf = chain_weights("given"), chain_weights("found")
    answered: dict[str, dict[str, list[int | None]]] = {
        "fullcast_given_cast": {s.gold.name: to_quotes(s.lines, answers(s, wg)[0]) for s in given},
        "fullcast_given_cast_ranker_only": {
            s.gold.name: to_quotes(s.lines, answers(s, None)[0]) for s in given
        },
        "fullcast_own_cast": {s.gold.name: to_quotes(s.lines, answers(s, wf)[0]) for s in found},
        "fullcast_own_cast_one_voice": {
            s.gold.name: to_quotes(s.lines, one_voice(s, answers(s, wf)[0])) for s in found
        },
        "nearest_name": {
            g.name: nearest_name(g.text, g.people(), [q.parts for q in g.quotes]) for g in golds
        },
    }
    work = ROOT / "work" / "novelgraph"
    for cast in ("given", "own"):
        answered[f"novelgraph_{cast}_cast"] = {g.name: predictions(g, run(g, work), cast) for g in golds}

    def hits(method: str, kind: str = "all") -> dict[str, list[float]]:
        out = {}
        for g in golds:
            rows = [
                (q, p)
                for q, p in zip(g.quotes, answered[method][g.name], strict=True)
                if q.speaker is not None and kind in ("all", q.kind)
            ]
            out[g.name] = [float(p == q.speaker) for q, p in rows]
        return out

    result: dict[str, object] = {
        "date": time.strftime("%Y-%m-%d"), "model_sha256": key, "chain_sha256": digest(ROOT / "src/fullcast/speakers/chain.json"),
        "model_megabytes": round((model_folder() / "speaker.onnx").stat().st_size / 1e6), "methods": {}, "gains": {},
        "quotes_per_novel": {g.name: sum(q.speaker is not None for q in g.quotes) for g in golds},
    }  # fmt: skip
    for method, preds in answered.items():
        s = summarise({g.name: tally(g, preds[g.name]) for g in golds})
        s["interval95"] = {k: bootstrap_interval(hits(method, k)) for k in ("all", *KINDS)}
        result["methods"][method] = s  # type: ignore[index]
    for ours, theirs in (
        ("fullcast_given_cast", "nearest_name"), ("fullcast_given_cast", "novelgraph_given_cast"),
        ("fullcast_own_cast", "nearest_name"), ("fullcast_own_cast", "novelgraph_own_cast"), ("fullcast_own_cast_one_voice", "novelgraph_own_cast"),
    ):  # fmt: skip
        a, b = hits(ours), hits(theirs)
        diff = {n: [x - y for x, y in zip(a[n], b[n], strict=True)] for n in a}
        flat = [d for v in diff.values() for d in v]
        result["gains"][f"{ours} - {theirs}"] = {
            "gain": round(sum(flat) / len(flat), 4),
            "interval95": bootstrap_interval(diff),
        }  # type: ignore[index]
    result["confidence"] = {}
    for name, ss, w in (("given_cast", given, wg), ("own_cast", found, wf)):
        conf, right = [], []
        for s in ss:
            who, c = answers(s, w)
            for q, i in zip(s.gold.quotes, s.lines.owner, strict=True):
                if q.speaker is not None and i is not None:
                    conf.append(c[i])
                    right.append(who[i] == q.speaker)
        result["confidence"][name] = {
            **reliability(conf, right),
            "accuracy_after_checking_least_sure": review_curve(conf, right),
        }  # type: ignore[index]
    if rehearse:
        print(json.dumps(result["confidence"])[:1500])
    else:
        OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for m, s in result["methods"].items():  # type: ignore[attr-defined]
        print(m, s["micro"], s["interval95"]["all"])
    print(result["gains"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
