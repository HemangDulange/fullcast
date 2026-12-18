"""Attribute whole books, each in a fresh process, and record peak memory and time.

usage: python bench/attribution_memory.py            all books below, writes bench/results/attribution_memory.json
       python bench/attribution_memory.py <book.txt>  one book, prints JSON
"""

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
    from fullcast.memory import peak_mb
    from fullcast.speakers.attribute import attribute, model_folder
    from fullcast.speakers.model import SpeakerRanker
    from fullcast.text.importers import import_file

    t0 = time.time()
    book = import_file(path)
    result = attribute(book, SpeakerRanker(model_folder()))
    return {
        "lines": len(result.decisions), "words": len(book.text.split()), "seconds": round(time.time() - t0, 1),
        "peak_mb": round(peak_mb()),
    }  # fmt: skip


def main() -> None:
    if len(sys.argv) > 1:
        print(json.dumps(one(Path(sys.argv[1]))))
        return
    from fullcast.data.pdnc import load_novel

    out: dict[str, object] = {
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()}",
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
        print(name, out["books"][name])  # type: ignore[index]
    (ROOT / "bench/results/attribution_memory.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
