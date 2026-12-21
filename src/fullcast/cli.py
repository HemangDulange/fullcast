"""Command line: ``fullcast import BOOK``, ``fullcast speakers BOOK``, ``fullcast emotions BOOK``, ``fullcast cast BOOK``, ``fullcast app`` and ``fullcast fetch pdnc``."""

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
    feel = sub.add_parser("emotions", help="work out how every line is spoken and write a CSV file")
    feel.add_argument("book", type=Path)
    feel.add_argument("--out", type=Path, help="CSV file (default: next to the book)")
    cast = sub.add_parser("cast", help="assign a voice to every character and save cast.json")
    cast.add_argument("book", type=Path)
    cast.add_argument("--out", type=Path, help="cast.json file (default: next to the book)")
    cast.add_argument("--earlier", type=Path, help="saved cast.json from a prequel to keep voices")
    cast.add_argument("--accent", choices=["british", "american"], default="british")
    cast.add_argument("--narrator", default="bm_george", help="default narrator voice id")
    fetch = sub.add_parser("fetch", help="download a dataset or model archives")
    fetch.add_argument("what", choices=["pdnc", "models"])
    app = sub.add_parser("app", help="start the local web app on http://127.0.0.1:8765")
    app.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    if a.command == "app":
        from fullcast.app.server import serve

        serve(port=a.port)
        return 0
    if a.command == "fetch":
        if a.what == "pdnc":
            from fullcast.data.pdnc import fetch as fetch_pdnc

            print(fetch_pdnc())
            return 0
        from fullcast.data.models import fetch_models

        try:
            names = fetch_models()
            print(f"Downloaded and verified models: {', '.join(names)}")
            return 0
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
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
    if a.command == "emotions":
        return _emotions(book, a.out or a.book.with_suffix(".emotions.csv"))
    if a.command == "cast":
        return _cast(book, a.out or a.book.with_suffix(".cast.json"), a.earlier, a.accent, a.narrator)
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


def _emotions(book: Book, out: Path) -> int:
    from fullcast.emotion.model import EmotionModel
    from fullcast.emotion.read import emotion_folder, read_emotions
    from fullcast.speakers.attribute import attribute, model_folder, spoken
    from fullcast.speakers.model import SpeakerRanker

    if not (emotion_folder() / "emotion.onnx").exists():
        print(f"The emotion model is missing from {emotion_folder()}", file=sys.stderr)
        return 1
    if (model_folder() / "speaker.onnx").exists():
        result = attribute(book, SpeakerRanker(model_folder()))
        quotes = list(result.quotes)
        speakers: list[int | None] = [d.speaker for d in result.decisions]
        names = {p.id: p.name for p in result.people}
    else:
        quotes, _ = spoken(book)
        speakers = [None] * len(quotes)
        names = {}
    feelings = read_emotions(book, quotes, speakers, EmotionModel(emotion_folder()))
    with out.open("w", encoding="utf-8-sig", newline="") as fh:  # the mark makes Excel read it as UTF-8
        rows = csv.writer(fh)
        rows.writerow(["chapter", "line", "speaker", "emotion", "strength", "confidence", "text"])
        for i, sp, f in zip(quotes, speakers, feelings, strict=True):
            q = book.quotes[i]
            speaker = "" if sp is None else names.get(sp, "")
            rows.writerow(
                [
                    q.chapter + 1,
                    i + 1,
                    speaker,
                    f.emotion,
                    f"{f.strength:.2f}",
                    f"{f.confidence:.2f}",
                    q.words(book.text),
                ]
            )
    counts = Counter(f.emotion for f in feelings)
    print(f"{len(feelings)} lines, written to {out}")
    for name, n in counts.most_common():
        print(f"{n:6} {name}")
    return 0


def _cast(book: Book, out: Path, earlier_path: Path | None, accent: str, narrator_voice: str) -> int:
    from fullcast.casting.cast import Cast, make_cast
    from fullcast.casting.traits import read_traits
    from fullcast.casting.voices import voice_bank
    from fullcast.speakers.attribute import attribute, model_folder
    from fullcast.speakers.model import SpeakerRanker

    if out.exists() and earlier_path is None:
        saved = Cast.load(out)
        print(f"Reusing existing cast ({len(saved.roles)} roles) from {out}")
        for r in saved.roles[:15]:
            print(f"{r.lines:6} {r.name:28} {r.voice}")
        return 0
    if not (model_folder() / "speaker.onnx").exists():
        print(f"The speaker model is missing from {model_folder()}", file=sys.stderr)
        return 1
    bank = voice_bank()
    if narrator_voice not in bank.index:
        print(f"Unknown narrator voice: {narrator_voice}", file=sys.stderr)
        return 1
    earlier = Cast.load(earlier_path) if earlier_path is not None else None
    result = attribute(book, SpeakerRanker(model_folder()))
    traits = {p.id: read_traits(book, p) for p in result.people}
    speakers = [d.speaker for d in result.decisions]
    chapters = [book.quotes[i].chapter for i in result.quotes]
    cast = make_cast(
        book.title,
        result.people,
        traits,
        speakers,
        chapters,
        bank,
        narrator_voice=narrator_voice,
        accent=accent,
        earlier=earlier,
    )
    cast.save(out)
    active = sum(1 for r in cast.roles if r.active)
    print(f"{active} active roles ({len(cast.roles)} total), written to {out}")
    for r in cast.roles[:15]:
        flag = "" if r.active else " (inactive)"
        print(f"{r.lines:6} {r.name:28} {r.voice}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
