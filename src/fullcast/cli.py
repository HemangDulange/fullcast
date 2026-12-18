"""Command line: ``fullcast import BOOK`` and ``fullcast fetch pdnc``."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from fullcast import __version__
from fullcast.text.importers import ImportProblem, import_file

RIGHTS = "Use Fullcast only for books you have the right to use. It never removes or bypasses DRM."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="fullcast", description=f"Turn a novel into a full-cast audiobook. {RIGHTS}"
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    read = sub.add_parser("import", help="read a TXT or EPUB book and show what was found")
    read.add_argument("book", type=Path)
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
    kinds = Counter(q.kind for q in book.quotes)
    print(f"{book.title} - {book.author}")
    print(
        f"{len(book.chapters)} chapters, {len(book.paragraphs)} paragraphs, {book.quote_style} quotation marks"
    )
    print(", ".join(f"{n} {k}" for k, n in kinds.most_common()) or "no quoted lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
