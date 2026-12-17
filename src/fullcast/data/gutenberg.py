"""Public-domain novels from Project Gutenberg, downloaded when needed and never committed."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

from fullcast.data.pdnc import external_dir
from fullcast.text.importers import import_text
from fullcast.text.model import Book

URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def path(number: int) -> Path:
    return external_dir() / "gutenberg" / f"{number}.txt"


def fetch(number: int) -> Path:
    target = path(number)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL.format(id=number), headers={"User-Agent": "fullcast (research)"})
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        time.sleep(1)  # be polite to the server
    return target


def load(number: int) -> Book:
    from fullcast.text.normalize import decode

    return import_text(decode(fetch(number).read_bytes()))
