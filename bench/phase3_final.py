"""Score the emotion model once on the held-out novels and held-out verbs.

usage: python bench/phase3_final.py [--rehearse]     --rehearse uses the tuning lines and only prints.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from emotion_lines import Example, examples, outputs
from fullcast.emotion import EMOTIONS
from fullcast.emotion.context import find_tag
from fullcast.emotion.model import EmotionModel
from fullcast.emotion.scene import SceneWeights
from fullcast.eval.calibration import reliability
from fullcast.eval.speakers import bootstrap_interval
from fullcast.speakers.attribute import model_folder
from phase3_tune import answer, scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/phase3_test.json"
FOLDER = model_folder().parent / "emotion"
VERBS = {
    "whisper",
    "laugh",
    "murmur",
    "shout",
    "exclaim",
    "sob",
    "growl",
    "gasp",
    "sigh",
    "sneer",
    "falter",
    "scream",
}


def say_said(e: Example) -> Example | None:
    """The same line with its speech verb replaced by "said", or None when that cannot be done."""
    x = e.contexts[-1]
    if not x.verb_word or x.verb == "say":
        return None
    for side in ("after", "before"):
        text = getattr(x, side)
        i = text.find(x.verb_word) if side == "after" else text.rfind(x.verb_word)
        if i >= 0 and find_tag(x.before, x.after)[1] == x.verb_word:
            new = replace(
                x,
                **{
                    side: text[:i] + "said" + text[i + len(x.verb_word) :],
                    "verb": "say",
                    "verb_word": "said",
                },
            )
            return Example(e.row, [*e.contexts[:-1], new], e.speakers)
    return None


def main() -> int:
    rehearse = "--rehearse" in sys.argv
    if OUT.exists() and not rehearse:
        print("The held-out lines have been scored already; see", OUT)
        return 1
    parts = ["tuning"] if rehearse else ["held-out-novel", "held-out-verb"]
    data = [e for p in parts for e in examples(p)]
    outs = [o for p in parts for o in outputs(examples(p), p, FOLDER)]
    w = SceneWeights(**json.loads((ROOT / "src/fullcast/emotion/scene.json").read_text())["weights"])
    t = json.loads((FOLDER / "emotion.json").read_text())["temperature"]
    ours = answer(data, outs, w, t)
    base = json.loads((ROOT / "bench/results/emotion_baselines.json").read_text())
    at = {i: k for k, i in enumerate(base["ids"])}
    gold = [e.row["emotion"] for e in data]
    preds = {
        "fullcast": [f.emotion for f in ours],
        "fullcast_line_alone": [f.emotion for f in answer(data, outs, replace(w, own=0, mood=0, bond=0), t)],
    }
    for name, p in base["predictions"].items():
        preds[name] = [p[at[e.row["id"]]] for e in data]
    groups = {
        "held_out_novels": [i for i, e in enumerate(data) if e.row["part"] != "held-out-verb"],
        "held_out_verbs": [i for i, e in enumerate(data) if e.row["verb"] in VERBS],
        "no_verb": [i for i, e in enumerate(data) if not e.row["verb"]],
    }
    result: dict[str, object] = {
        "date": time.strftime("%Y-%m-%d"),
        "labels": "made by an AI (Claude) before tuning",
        "groups": {},
    }
    for g, idx in groups.items():
        if not idx:  # only in a rehearsal
            continue
        sub = [data[i] for i in idx]
        entry: dict[str, object] = {
            "lines": len(idx),
            "novels": len({e.row["novel"] for e in sub}),
            "methods": {},
        }
        for m, p in preds.items():
            chosen = [p[i] for i in idx]
            s = scores([type("F", (), {"emotion": x}) for x in chosen], sub)
            hits: dict[str, list[float]] = {}
            for i in idx:
                hits.setdefault(data[i].row["novel"], []).append(float(p[i] == gold[i]))
            per = {}
            for k in EMOTIONS:
                tp = sum(p[i] == gold[i] == k for i in idx)
                said, real = sum(p[i] == k for i in idx), sum(gold[i] == k for i in idx)
                per[k] = {
                    "lines": real,
                    "precision": round(tp / said, 3) if said else 0.0,
                    "recall": round(tp / real, 3) if real else 0.0,
                    "f1": round(2 * tp / (said + real), 3) if said + real else 0.0,
                }
            entry["methods"][m] = {
                "accuracy": round(s["accuracy"], 4),
                "macro_f1": round(s["macro_f1"], 4),
                "interval95": bootstrap_interval(hits),
                "per_emotion": per,
            }  # type: ignore[index]
        for m in base["predictions"]:
            diff: dict[str, list[float]] = {}
            for i in idx:
                diff.setdefault(data[i].row["novel"], []).append(
                    float(preds["fullcast"][i] == gold[i]) - float(preds[m][i] == gold[i])
                )
            entry.setdefault("gains", {})[m] = bootstrap_interval(diff)  # type: ignore[attr-defined]
        result["groups"][g] = entry  # type: ignore[index]
    swapped = [(i, s) for i, e in enumerate(data) if (s := say_said(e)) is not None]
    p, st = EmotionModel(FOLDER, 2).read([s.contexts[-1] for _, s in swapped])
    again = []
    for k, (i, _) in enumerate(swapped):
        q, r = outs[i][0].copy(), outs[i][1].copy()
        q[-1], r[-1] = p[k], st[k]
        again.append((q, r))
    after = answer([s for _, s in swapped], again, w, t)
    kept = [
        (ours[i].confidence, ours[i].emotion == a.emotion) for (i, _), a in zip(swapped, after, strict=True)
    ]
    clear = [k for c, k in kept if c >= 0.6]
    result["verb_swap"] = {
        "lines": len(kept),
        "same_answer": round(float(np.mean([k for _, k in kept])), 4),
        "clear_lines": len(clear),
        "same_answer_when_clear": round(float(np.mean(clear)), 4),
        "clear_means": "confidence of at least 0.6 before the swap",
    }
    main_group = groups["held_out_novels"]
    result["confidence"] = reliability(
        [ours[i].confidence for i in main_group], [ours[i].emotion == gold[i] for i in main_group]
    )
    result["strength_error_mean"] = round(
        float(np.mean([abs(ours[i].strength - data[i].row["strength"]) for i in main_group])), 4
    )
    table = {a: {b: 0 for b in EMOTIONS} for a in EMOTIONS}
    for i in main_group:
        table[gold[i]][ours[i].emotion] += 1
    result["confusion_label_to_answer"] = table
    if not rehearse:
        OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for g, entry in result["groups"].items():  # type: ignore[attr-defined]
        print(
            g,
            entry["lines"],
            {m: (v["accuracy"], v["macro_f1"], v["interval95"]) for m, v in entry["methods"].items()},
            entry.get("gains"),
        )
    print(result["verb_swap"], result["confidence"]["ece"])  # type: ignore[index]
    return 0


if __name__ == "__main__":
    sys.exit(main())
