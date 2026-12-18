"""Command line: ``fullcast import BOOK``, ``fullcast speakers BOOK`` and ``fullcast fetch pdnc``."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from fullcast import __version__
from fullcast.text.importers import ImportProblem, import_file
from fullcast.text.model import Book

RIGHTS = "Use Fullcast only for books you have the right to use. It never removes or bypasses DRM."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fullcast", description=f"Turn a novel into a full-cast audiobook. {RIGHTS}"
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    read = sub.add_parser("import", help="read a TXT or EPUB book and show what was found")
    read.add_argument("book", type=Path)
    who = sub.add_parser("speakers", help="work out who says every line and write a CSV file")
    who.add_argument("book", type=Path)
    who.add_argument("--out", type=Path, help="CSV file (default: next to the book)")
    fetch = sub.add_parser("fetch", help="download a dataset")
    fetch.add_argument("what", choices=["pdnc"])
    a = ap.parse_args(argv)
    if a.command == "fetch":
        from fullcast.data.pdnc import fetch as fetch_pdnc

        print(fetch_pdnc())
        return 0
    try:
        book = import_file(a.book)
    except FileNotFoundError:
        print(f"There is no file at {a.book}", file=sys.stderr)
        return 1
    except ImportProblem as exc:
        print(exc, file=sys.stderr)
        return 1
    if a.command == "speakers":
        return _speakers(book, a.out or a.book.with_suffix(".speakers.csv"))
    kinds = Counter(q.kind for q in book.quotes)
    print(f"{book.title} - {book.author}")
    print(
        f"{len(book.chapters)} chapters, {len(book.paragraphs)} paragraphs, {book.quote_style} quotation marks"
    )
    print(", ".join(f"{n} {k}" for k, n in kinds.most_common()) or "no quoted lines")
    return 0


def _speakers(book: Book, out: Path) -> int:
    from fullcast.speakers.attribute import attribute, model_folder
    from fullcast.speakers.model import SpeakerRanker

    if not (model_folder() / "speaker.onnx").exists():
        print(f"The speaker model is missing from {model_folder()}", file=sys.stderr)
        return 1
    result = attribute(book, SpeakerRanker(model_folder()))
    names = {p.id: p.name for p in result.people}
    with out.open("w", encoding="utf-8-sig", newline="") as fh:  # the mark makes Excel read it as UTF-8
        rows = csv.writer(fh)
        rows.writerow(["chapter", "line", "speaker", "confidence", "text"])
        for i, d in zip(result.quotes, result.decisions, strict=True):
            q = book.quotes[i]
            speaker = "" if d.speaker is None else names[d.speaker]
            rows.writerow([q.chapter + 1, i + 1, speaker, f"{d.confidence:.2f}", q.words(book.text)])
    counts = Counter(names[d.speaker] for d in result.decisions if d.speaker is not None)
    print(f"{len(result.decisions)} lines, {len(counts)} speakers, written to {out}")
    for name, n in counts.most_common(12):
        print(f"{n:6} {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
