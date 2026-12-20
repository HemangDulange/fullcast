"""Read emotions for whole books, each in a fresh process, and record peak memory and time.

usage: python bench/emotion_memory.py            all books below, writes bench/results/emotion_memory.json
       python bench/emotion_memory.py <book.txt>  one book, prints JSON
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def one(path: Path) -> dict[str, object]:
    from fullcast.emotion.model import EmotionModel
    from fullcast.emotion.read import emotion_folder, read_emotions
    from fullcast.memory import peak_mb
    from fullcast.speakers.attribute import spoken
    from fullcast.text.importers import import_file

    t0 = time.time()
    book = import_file(path)
    quotes, _ = spoken(book)
    feelings = read_emotions(book, quotes, [None] * len(quotes), EmotionModel(emotion_folder()))
    return {
        "lines": len(feelings),
        "words": len(book.text.split()),
        "seconds": round(time.time() - t0, 1),
        "peak_mb": round(peak_mb()),
    }


def main() -> None:
    if len(sys.argv) > 1:
        print(json.dumps(one(Path(sys.argv[1]))))
        return
    from fullcast.data.pdnc import load_novel

    out: dict[str, object] = {
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "books": {},
    }
    for name in ("WhereAngelsFearToTread", "PrideAndPrejudice"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"{name}.txt"
            path.write_text(load_novel(name, "tuning").text, encoding="utf-8")
            done = subprocess.run(
                [sys.executable, __file__, str(path)], check=True, capture_output=True, text=True
            )
        out["books"][name] = json.loads(done.stdout)  # type: ignore[index]
        print(name, out["books"][name], flush=True)  # type: ignore[index]
    (ROOT / "bench/results/emotion_memory.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
