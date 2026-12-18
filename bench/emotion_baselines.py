"""Score the two off-the-shelf models on the emotion lines. Each gets the line inside its narration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fullcast.emotion import EMOTIONS
from fullcast.emotion.prompt import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "results" / "emotion_baselines.json"
ZERO, HART = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0", "j-hartmann/emotion-english-distilroberta-base"
WORDING = {
    "neutral": "calm and neutral", "angry": "angry", "sad": "sad", "happy": "happy or joyful", "afraid": "afraid or anxious",
    "surprised": "surprised", "tender": "tender and loving", "sarcastic": "sarcastic or mocking",
}  # fmt: skip
HART_MAP = {
    "anger": "angry",
    "disgust": "angry",
    "fear": "afraid",
    "joy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "surprise": "surprised",
}


def load(name):
    return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float32
    ).eval()


def run(texts: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        tok, model = load(HART)
        labels = [HART_MAP[model.config.id2label[i]] for i in range(7)]
        out[HART] = []
        for i in range(0, len(texts), 16):
            e = tok(texts[i : i + 16], truncation=True, max_length=300, padding=True, return_tensors="pt")
            p = model(**e).logits.float().softmax(-1)
            for row in p:
                score = dict.fromkeys(labels, 0.0)
                for lab, v in zip(labels, row.tolist(), strict=True):
                    score[lab] += v
                out[HART].append(max(score, key=lambda k: score[k]))
        tok, model = load(ZERO)
        yes = next(i for i, n in model.config.id2label.items() if n.lower() == "entailment")
        out[ZERO] = []
        for t in texts:
            hyp = [f"The speaker sounds {WORDING[e]}." for e in EMOTIONS]
            e = tok([t] * 8, hyp, truncation="only_first", max_length=320, padding=True, return_tensors="pt")
            out[ZERO].append(EMOTIONS[int(model(**e).logits[:, yes].argmax())])
    return out


if __name__ == "__main__":
    rows = [
        json.loads(x)
        for x in (ROOT / "bench/data/emotion_lines.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    preds = run([render(r["text"], r["before"], r["after"], [])[0] for r in rows])
    OUT.write_text(
        json.dumps({"ids": [r["id"] for r in rows], "predictions": preds}, indent=0) + "\n", encoding="utf-8"
    )
    for m, p in preds.items():
        for part in ("tuning", "held-out-novel", "held-out-verb"):
            k = [i for i, r in enumerate(rows) if r["part"] == part]
            print(m, part, sum(p[i] == rows[i]["emotion"] for i in k) / len(k), file=sys.stderr)
