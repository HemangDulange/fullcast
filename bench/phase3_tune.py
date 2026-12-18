"""Choose the scene weights and the confidence temperature on the 253 tuning lines.

usage: python bench/phase3_tune.py       Held-out novels and verbs are not read.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from emotion_lines import examples, outputs
from fullcast.emotion import EMOTIONS
from fullcast.emotion.scene import SceneWeights, settle
from fullcast.eval.calibration import reliability
from fullcast.speakers.attribute import model_folder

ROOT = Path(__file__).resolve().parents[1]
FOLDER = model_folder().parent / "emotion"


def answer(data, outs, w: SceneWeights, temperature: float = 1.0):  # type: ignore[no-untyped-def]
    found = []
    for e, (p, s) in zip(data, outs, strict=True):
        q = p ** (1 / temperature)
        found.append(settle(q / q.sum(1, keepdims=True), s, e.speakers, [0] * len(p), w)[-1])
    return found


def scores(feelings, data) -> dict[str, float]:  # type: ignore[no-untyped-def]
    gold = [e.row["emotion"] for e in data]
    pred = [f.emotion for f in feelings]
    f1 = []
    for k in EMOTIONS:
        tp = sum(p == g == k for p, g in zip(pred, gold, strict=True))
        total = pred.count(k) + gold.count(k)
        f1.append(2 * tp / total if total else 0.0)
    return {
        "accuracy": sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold),
        "macro_f1": sum(f1) / len(f1),
    }


def main() -> None:
    data = examples("tuning")
    outs = outputs(data, "tuning", FOLDER)
    alone = scores(answer(data, outs, SceneWeights(0, 0, 0, 0)), data)
    tried = []
    for own, mood, bond, unsure in itertools.product(
        (0, 0.15, 0.3, 0.5), (0, 0.1, 0.2), (0, 0.1, 0.2), (0, 0.3, 0.35, 0.4, 0.45)
    ):
        s = scores(answer(data, outs, SceneWeights(own, mood, bond, unsure)), data)
        tried.append((s["accuracy"] + s["macro_f1"], own, mood, bond, unsure, s))
    top = max(t[0] for t in tried)
    # Many settings tie on so few lines. Among those within half a point, take the one that uses the
    # past most: a feeling should last in a scene unless that costs accuracy.
    near = [t for t in tried if t[0] >= top - 0.01]
    _, own, mood, bond, unsure, _chosen = max(
        near, key=lambda t: (t[1] > 0) + (t[2] > 0) + (t[3] > 0) + t[1] + t[2] + t[3]
    )
    gold = np.array([e.row["strength"] for e in data])
    raw = np.array([s[-1] for _, s in outs])
    gain, offset = np.polyfit(raw, gold, 1)
    w = SceneWeights(own, mood, bond, unsure, round(float(gain), 3), round(float(offset), 3))
    best = (9.0, 1.0)
    for t in np.arange(0.6, 2.6, 0.1):
        f = answer(data, outs, w, float(t))
        best = min(
            best,
            (
                float(
                    reliability(
                        [x.confidence for x in f],
                        [x.emotion == e.row["emotion"] for x, e in zip(f, data, strict=True)],
                    )["brier"]
                ),
                round(float(t), 1),
            ),
        )  # type: ignore[arg-type]
    meta = json.loads((FOLDER / "emotion.json").read_text())
    meta["temperature"] = best[1]
    (FOLDER / "emotion.json").write_text(json.dumps(meta, indent=1) + "\n")
    settings = {"own": own, "mood": mood, "bond": bond, "unsure": unsure, "gain": w.gain, "offset": w.offset}
    (ROOT / "src/fullcast/emotion/scene.json").write_text(
        json.dumps({"weights": settings, "temperature": best[1]}, indent=1) + "\n"
    )
    final = scores(answer(data, outs, w, best[1]), data)
    result = {"lines": len(data), "line_alone": alone, "with_scene": final, "settings": settings, "temperature": best[1],
              "strength_error_mean": round(float(np.abs(np.clip(gain * raw + offset, 0, 1) - gold).mean()), 4)}  # fmt: skip
    (ROOT / "bench/results/phase3_tuning.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
