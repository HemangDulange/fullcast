"""Attribute one whole book in a fresh process and print peak memory and time as JSON.

usage: python bench/attribution_memory.py <book.txt> [threads]
"""

import json
import sys
import time
from pathlib import Path

from fullcast.memory import peak_mb
from fullcast.speakers.attribute import attribute, model_folder
from fullcast.speakers.model import SpeakerRanker
from fullcast.text.importers import import_file

t0 = time.time()
book = import_file(Path(sys.argv[1]))
ranker = SpeakerRanker(model_folder(), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
a = attribute(book, ranker)
print(
    json.dumps(
        {
            "book": book.title,
            "lines": len(a.decisions),
            "words": len(book.text.split()),
            "seconds": round(time.time() - t0, 1),
            "peak_mb": round(peak_mb()),
        }
    )
)
