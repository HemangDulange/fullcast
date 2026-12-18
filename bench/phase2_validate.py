"""Fit the conversation step and the confidence curve on the 4 validation novels, and report on them.

usage: python bench/phase2_validate.py
Writes src/fullcast/speakers/chain.json and bench/results/phase2_validation.json. Test novels are not read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.eval.calibration import reliability
from fullcast.eval.lines import to_quotes
from fullcast.eval.speakers import summarise, tally
from fullcast.speakers.decode import ChainWeights, chain_loss, decode
from speaker_scores import Scored, load_ranker, score_novel

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "src" / "fullcast" / "speakers" / "chain.json"
START = np.array([1.0, 0.6, 0.4, 1.0, -1.0, 0.0, 0.0, 0.3, 0.0])


def weights(x: np.ndarray) -> ChainWeights:
    return ChainWeights(
        float(x[0]), float(x[1]), float(x[2]), [float(v) for v in x[3:6]], [float(v) for v in x[6:9]]
    )


def gold_lines(s: Scored) -> dict[int, int]:
    return {i: g for i, g in enumerate(s.lines.speakers) if g is not None}


def fit(novels_: list[Scored]) -> np.ndarray:
    def loss(x: np.ndarray) -> float:
        total = count = 0.0
        for s in novels_:
            a, b = chain_loss(s.scores, gold_lines(s), weights(x))
            total, count = total + a, count + b
        return total / count + 0.002 * float(((x - START) ** 2).sum())

    return np.asarray(
        minimize(loss, START, method="Powell", options={"maxiter": 4, "xtol": 0.02, "ftol": 1e-4}).x
    )


def answers(s: Scored, w: ChainWeights | None) -> tuple[list[int | None], list[float]]:
    """Speaker and confidence per detected line; without weights, the ranker alone."""
    if w is None:
        best = [max(range(len(x.scores)), key=lambda i: x.scores[i]) if x.scores else None for x in s.scores]
        return [
            None if b is None else s.to_gold[x.people[b]] for b, x in zip(best, s.scores, strict=True)
        ], []
    d = decode(s.scores, w)
    return [None if x.speaker is None else s.to_gold.get(x.speaker) for x in d], [x.confidence for x in d]


def raw_pairs(ss: list[Scored], w: ChainWeights) -> tuple[list[float], list[bool]]:
    conf, right = [], []
    for s in ss:
        who, c = answers(s, w)
        for i, g in gold_lines(s).items():
            conf.append(c[i])
            right.append(who[i] == g)
    return conf, right


def curve(conf: list[float], right: list[bool]) -> dict[str, list[float]]:
    """A rising step curve from raw probability to observed accuracy, reduced to 15 points."""
    iso = IsotonicRegression(y_min=0.02, y_max=0.995, out_of_bounds="clip").fit(
        conf, np.asarray(right, float)
    )
    x = np.unique(np.quantile(conf, np.linspace(0, 1, 15)))
    y = np.maximum.accumulate([float(iso.predict(np.clip([v - 0.01, v, v + 0.01], 0, 1)).mean()) for v in x])
    return {"x": [round(float(v), 4) for v in x], "y": [round(float(v), 4) for v in y]}


def main() -> None:
    ranker, key = load_ranker()
    given = [score_novel(load_novel(n, "tuning"), "given", ranker, key) for n in novels("validation")]
    found = [score_novel(load_novel(n, "tuning"), "found", ranker, key) for n in novels("validation")]
    x = fit(given)
    w = weights(x)
    result: dict[str, object] = {"model_sha256": key, "novels": novels("validation")}
    for name, ss in (("given_cast", given), ("found_cast", found)):
        for step, ww in (("ranker_only", None), ("with_conversation", w)):
            t = {s.gold.name: tally(s.gold, to_quotes(s.lines, answers(s, ww)[0])) for s in ss}
            result[f"{name}_{step}"] = summarise(t)
    # Leave one novel out: is the fitted step better on a novel it was not fitted on?
    held = {}
    for i, s in enumerate(given):
        rest = [g for j, g in enumerate(given) if j != i]
        wi = weights(fit(rest))
        c = curve(*raw_pairs(rest, wi))
        wi.knots_x, wi.knots_y = c["x"], c["y"]
        held[s.gold.name] = {
            "accuracy": summarise({s.gold.name: tally(s.gold, to_quotes(s.lines, answers(s, wi)[0]))})[
                "micro"
            ]["all"],  # type: ignore[index]
            "ece": reliability(*raw_pairs([s], wi))["ece"],
        }
    result["leave_one_novel_out"] = held
    calibration = {"given": curve(*raw_pairs(given, w)), "found": curve(*raw_pairs(found, w))}
    params = {
        k: ([round(q, 4) for q in v] if isinstance(v, list) else round(v, 4))
        for k, v in w.to_dict().items()
        if not k.startswith("knots")
    }  # type: ignore[call-overload]
    CHAIN.write_text(
        json.dumps(
            {"fitted_on": novels("validation"), "weights": params, "calibration": calibration}, indent=1
        )
        + "\n"
    )
    (ROOT / "bench/results/phase2_validation.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(params))
    for k, v in result.items():
        if isinstance(v, dict) and "micro" in v:
            print(k, v["micro"], v["macro"])
    print(held)


if __name__ == "__main__":
    main()
