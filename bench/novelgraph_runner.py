"""Run NovelGraph's own code on one prepared novel. Executed by NovelGraph's Python, not Fullcast's.

usage: python novelgraph_runner.py <novelgraph repo> <job.json> <out.json>

The job holds the text, the paragraph and chapter spans found by Fullcast, the cast with the same alias
table the other methods get, and the narrator. NovelGraph's coreference, quote finding and speaker rules
run unchanged. Two casts are scored: "given" (the annotated cast) and "own" (NovelGraph finds it, with
its hand-written per-book overrides switched off, as for any new book).
"""

import hashlib
import json
import os
import sys
from pathlib import Path

repo, job_path, out_path = sys.argv[1:4]
job = json.loads(Path(job_path).read_text(encoding="utf-8"))
root = Path(job["work_root"])
os.environ["NOVELGRAPH_ROOT"] = str(root)
sys.path.insert(0, str(Path(repo) / "pipeline"))

from novelgraph import ingest as ing  # noqa: E402
from novelgraph.aliases import Character  # noqa: E402
from novelgraph.cast import Cast, CharacterMention, build_cast  # noqa: E402
from novelgraph.characters import find_mentions  # noqa: E402
from novelgraph.coref import resolve_mentions  # noqa: E402
from novelgraph.dialogue import attribute  # noqa: E402
from novelgraph.models import Book, Chapter, Paragraph, Sentence  # noqa: E402

slug, text = job["slug"], job["text"]
(root / "data/raw").mkdir(parents=True, exist_ok=True)
(root / "data/raw" / f"{slug}.txt").write_text(text, encoding="utf-8", newline="\n")
cfg = ing.BookConfig(slug, slug, "", 0, heading="", narrator=job["narrator"])
for module in list(sys.modules.values()):
    if getattr(module, "__name__", "").startswith("novelgraph") and hasattr(module, "get_config"):
        module.get_config = lambda _slug: cfg

flat = [text[a:b] for c in job["chapters"] for a, b in c["paragraphs"]]
sentences = iter(ing.split_sentences(flat))
chapters, sid = [], 0
for ci, c in enumerate(job["chapters"], 1):
    paragraphs = []
    for pi, (a, b) in enumerate(c["paragraphs"]):
        sents = []
        for x, y in next(sentences):
            sents.append(Sentence(index=sid, start=a + x, end=a + y, text=text[a + x : a + y]))
            sid += 1
        paragraphs.append(Paragraph(index=pi, start=a, end=b, sentences=sents))
    chapters.append(Chapter(index=ci, heading=str(ci), start=c["start"], end=c["end"], paragraphs=paragraphs))
book = Book(
    slug=slug, title=slug, author="", gutenberg_id=0,
    source_sha1=hashlib.sha1(text.encode("utf-8")).hexdigest(), chapters=chapters,
)  # fmt: skip
cache = ing.book_cache_path(slug)
cache.parent.mkdir(parents=True, exist_ok=True)
cache.write_text(book.model_dump_json(), encoding="utf-8")

gender = {"M": "male", "F": "female"}
owner = job["forms"]
found = find_mentions(book, set(owner))
given = Cast(
    slug=slug,
    characters=[
        Character(id=str(p["id"]), name=p["name"], gender=gender.get(p["gender"], "unknown"),
                  aliases=[f for f, i in owner.items() if i == p["id"]] or [p["name"]], mentions=1)
        for p in job["people"]
    ],
    mentions=[CharacterMention(**m.model_dump(), character=str(owner[m.surface])) for m in found if m.surface in owner],
    unresolved=[], dropped_places=[],
)  # fmt: skip

out = {}
for label in ("given", "own"):
    cast = given if label == "given" else build_cast(slug, {"characters.use_overrides": False})
    mentions, backend = resolve_mentions(slug, cast)
    utterances = attribute(book, text, mentions, cast.characters)
    out[label] = {
        "backend": backend,
        "characters": [{"id": c.id, "name": c.name, "aliases": c.aliases} for c in cast.characters],
        "utterances": [[u.start, u.end, u.speaker] for u in utterances],
    }
Path(out_path).write_text(json.dumps(out), encoding="utf-8")
