"""Pick the lines of the emotion test set. Run once; its output was then labelled by reading.

The draw is seeded and looks only at verbs, novels and cue words, never at any model's output.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from fullcast.data.gutenberg import load
from fullcast.emotion.context import line_context

TUNING = {1400: "Great Expectations", 514: "Little Women", 345: "Dracula", 74: "Tom Sawyer", 113: "The Secret Garden",
          145: "Middlemarch", 599: "Vanity Fair", 1874: "The Railway Children"}  # fmt: skip
HELD_OUT = {768: "Wuthering Heights", 1260: "Jane Eyre", 120: "Treasure Island", 98: "A Tale of Two Cities",
            146: "A Little Princess", 16: "Peter Pan", 110: "Tess of the d'Urbervilles", 2852: "The Hound of the Baskervilles",
            84: "Frankenstein", 583: "The Woman in White", 46: "A Christmas Carol", 289: "The Wind in the Willows"}  # fmt: skip
HELD_OUT_VERBS = (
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
)
CAPS = {"say": 34, "cry": 34, "whisper": 26, "ask": 20, "laugh": 16, "exclaim": 18, "answer": 18, "reply": 18, "return": 14,
        "murmur": 16, "mutter": 14, "gasp": 12, "sigh": 12, "sob": 12, "shout": 12, "growl": 10, "call": 12}  # fmt: skip
CUES = re.compile(
    r"tender|gentl|softly|kindly|caress|embrac|fond|sneer|ironic|sarcas|dry|mock|scorn|bitter|jeer|derisi|tears?\b|sad|"
    r"mourn|terror|horror|trembl|shudder|fright|pale|astonish|amaz|surpris|start(?:ed|ing)|delight|joy|merr|glad|"
    r"eager|ang(?:er|ry)|fur(?:y|ious)|rage|fierce|contempt|passion|kiss|smil|laugh|sob|whisper",
    re.I,
)
OUT = Path(__file__).resolve().parents[1] / "work" / "emotion_candidates.json"


def main() -> None:
    rng = random.Random(7)
    pool = defaultdict(list)
    for number, title in {**TUNING, **HELD_OUT}.items():
        book = load(number)
        for i, q in enumerate(book.quotes):
            if q.kind not in ("speech", "thought"):
                continue
            x = line_context(book, i)
            n = len(x.text.split())
            if not 2 <= n <= 45:
                continue
            around = x.before + " " + x.after
            pool[x.verb].append((number, title, i, q.start, x, bool(CUES.search(around))))
    chosen = []
    for verb, items in sorted(pool.items()):
        rng.shuffle(items)
        want = 220 if verb == "" else CAPS.get(verb, 7)
        items.sort(key=lambda r: not r[5])  # stable: cue lines first, in shuffled order
        cue, plain = [r for r in items if r[5]], [r for r in items if not r[5]]
        k = round(want * 0.6)
        take = cue[:k]
        take += plain[: want - len(take)]
        per_book = Counter()
        for r in take:
            per_book[r[0]] += 1
            chosen.append(r)
    rows = []
    for number, title, i, start, x, _ in chosen:
        rows.append(
            {
                "book": number, "title": title, "quote": i, "start": start, "verb": x.verb, "word": x.verb_word, "text": x.text,
                "before": x.before[-300:], "after": x.after[:300], "previous": [p[-200:] for p in x.previous[-2:]],
                "novel_part": "tuning" if number in TUNING else "held-out",
            }
        )  # fmt: skip
    rng.shuffle(rows)
    for k, r in enumerate(rows):
        r["id"] = k
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(
        len(rows),
        Counter(r["novel_part"] for r in rows),
        len({r["verb"] for r in rows}),
        sum(r["verb"] == "" for r in rows),
    )


if __name__ == "__main__":
    main()
