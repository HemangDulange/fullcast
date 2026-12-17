"""Fit the small "is this capitalised phrase a person?" model on the PDNC training novels."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.speakers.characters import SURFACE_FEATURES, Reader
from fullcast.speakers.names import expand_aliases

OUT = Path(__file__).resolve().parents[1] / "src/fullcast/speakers/people_model.json"


def collect(names, purpose):
    x, y, w = [], [], []
    for n in names:
        g = load_novel(n, purpose)
        reader = Reader(g.book())
        forms = expand_aliases(g.people())
        for s in reader.surfaces.values():
            if s.count >= 2 or s.tag:
                x.append(reader.features(s))
                y.append(s.text in forms)
                w.append(min(s.count, 50) ** 0.5)
    return np.array(x), np.array(y), np.array(w)


x, y, w = collect(novels("train"), "training")
model = LogisticRegression(C=3.0, max_iter=2000).fit(x, y, sample_weight=w)
xv, yv, wv = collect(novels("validation"), "tuning")
p = model.predict_proba(xv)[:, 1] >= 0.5
print(
    "train",
    len(y),
    "validation precision",
    (wv * (p & yv)).sum() / (wv * p).sum(),
    "recall",
    (wv * (p & yv)).sum() / (wv * yv).sum(),
)
print(dict(zip(SURFACE_FEATURES, model.coef_[0].round(2), strict=True)))
OUT.write_text(
    json.dumps(
        {
            "features": SURFACE_FEATURES,
            "bias": round(float(model.intercept_[0]), 5),
            "weights": [round(float(v), 5) for v in model.coef_[0]],
        },
        indent=1,
    )
    + "\n"
)
