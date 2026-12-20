"""Does the speaker model score the same on this computer as in the committed results?

usage: python bench/laptop_check.py [models folder] [novel ...]
Scores validation novels with the annotated cast and the committed settings. It changes no committed file.
Finished novels are cached under work/, so it can be stopped and started again. Test novels are not read.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.eval.lines import to_quotes
from fullcast.eval.speakers import tally
from fullcast.speakers.attribute import chain_weights
from fullcast.speakers.decode import decode

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) > 1:
        os.environ["FULLCAST_MODELS"] = str(Path(sys.argv[1]).resolve())
    from speaker_scores import load_ranker, score_novel

    saved = json.loads((ROOT / "bench/results/phase2_validation.json").read_text(encoding="utf-8"))
    ranker, key = load_ranker()
    print("model", key[:8], "- the committed results used", saved["model_sha256"][:8], flush=True)
    for name in sys.argv[2:] or novels("validation"):
        s = score_novel(load_novel(name, "tuning"), "given", ranker, key)
        who = [
            None if d.speaker is None else s.to_gold.get(d.speaker) for d in decode(s.scores, chain_weights())
        ]
        t = tally(s.gold, to_quotes(s.lines, who))
        here = summarise_one(name, t)
        before = saved["given_cast_with_conversation"]["per_novel"][name]["all"]
        print(f"{name}: {100 * here:.1f}% here, {100 * before:.1f}% committed", flush=True)


def summarise_one(name: str, t) -> float:  # type: ignore[no-untyped-def]
    from fullcast.eval.speakers import summarise

    return float(summarise({name: t})["micro"]["all"])  # type: ignore[index]


if __name__ == "__main__":
    main()
