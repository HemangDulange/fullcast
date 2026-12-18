"""GoEmotions (Demszky et al. 2020, Apache-2.0) mapped to Fullcast's eight emotions."""

import random

import pandas as pd

from fullcast.data.pdnc import external_dir

NAMES = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]
TO_OURS = {
    "anger": ("angry", 0.6), "annoyance": ("angry", 0.4), "disgust": ("angry", 0.5), "sadness": ("sad", 0.5), "grief": ("sad", 0.7),
    "disappointment": ("sad", 0.4), "remorse": ("sad", 0.5), "joy": ("happy", 0.6), "excitement": ("happy", 0.7), "amusement": ("happy", 0.5),
    "pride": ("happy", 0.5), "relief": ("happy", 0.4), "love": ("tender", 0.6), "caring": ("tender", 0.5), "fear": ("afraid", 0.6),
    "nervousness": ("afraid", 0.5), "surprise": ("surprised", 0.6), "neutral": ("neutral", 0.2),
}  # fmt: skip
CAPS = {
    "angry": 900,
    "sad": 1100,
    "happy": 1000,
    "tender": 900,
    "afraid": 700,
    "surprised": 900,
    "neutral": 900,
}


def rows(seed: int = 5) -> list[dict]:
    df = pd.read_parquet(external_dir() / "goemotions" / "train.parquet")
    out: dict[str, list[dict]] = {}
    for text, labels in zip(df["text"], df["labels"], strict=True):
        ours = {TO_OURS[NAMES[i]] for i in labels if NAMES[i] in TO_OURS}
        if len(ours) != 1 or len(labels) != 1 or "[" in text or len(text.split()) < 4:
            continue
        e, s = next(iter(ours))
        out.setdefault(e, []).append(
            {
                "verb": "",
                "word": "",
                "text": text,
                "before": "",
                "after": "",
                "previous": [],
                "book": 0,
                "emotion": e,
                "cue": "",
                "strength": s,
            }
        )
    rng = random.Random(seed)
    picked = []
    for e, items in sorted(out.items()):
        rng.shuffle(items)
        picked += items[: CAPS[e]]
    return picked


if __name__ == "__main__":
    from collections import Counter

    print(Counter(r["emotion"] for r in rows()))
