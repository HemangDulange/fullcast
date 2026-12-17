"""Open a TXT or EPUB file as a :class:`~fullcast.text.model.Book`. Protected files are refused."""

from __future__ import annotations

import posixpath
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from fullcast.text.model import Book
from fullcast.text.normalize import (
    decode,
    header_field,
    normalize_newlines,
    strip_gutenberg,
    strip_illustrations,
)
from fullcast.text.quotes import detect_style, find_quotes
from fullcast.text.structure import find_structure

MAX_BYTES = 60_000_000  # unpacked text of one book; far above any novel, stops zip bombs


class ImportProblem(Exception):
    """The file cannot be used; the message is written for the person who picked it."""


class ProtectedBook(ImportProblem):
    """The file is locked with DRM. Fullcast never removes or works around that."""


def build_book(text: str, title: str, author: str, marked: frozenset[str] = frozenset()) -> Book:
    chapters, paragraphs = find_structure(text, marked)
    style = detect_style(text, paragraphs)
    quotes = find_quotes(text, paragraphs, style)
    return Book(title, author, text, chapters, paragraphs, quotes, style.name)


def import_text(raw: str, title: str | None = None, author: str | None = None) -> Book:
    text = normalize_newlines(raw)
    title = title or header_field(text, "Title")
    author = author or header_field(text, "Author")
    text = strip_illustrations(strip_gutenberg(text))
    if not re.search(r"[A-Za-z]{2}", text):
        raise ImportProblem("This file has no readable text in it.")
    return build_book(text, title or _first_line(text), author or "Unknown author")


def import_file(path: str | Path) -> Book:
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ImportProblem("This file is too large to be a novel (over 60 MB).")
    data = path.read_bytes()
    if data[:4] == b"PK\x03\x04":
        return import_epub(path)
    if path.suffix.lower() == ".epub":
        raise ImportProblem("This does not look like a valid EPUB file.")
    if path.suffix.lower() in {".pdf", ".mobi", ".azw", ".azw3", ".kfx"} or data[:4] == b"%PDF":
        raise ImportProblem("Fullcast reads TXT and EPUB files. Please pick one of those.")
    return import_text(decode(data))


def _first_line(text: str) -> str:
    for line in text.split("\n"):
        line = " ".join(line.split()).strip("_* ")
        if line:
            return line[:80]
    return "Untitled"


# ------------------------------------------------------------------------------------------ EPUB
_NS = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "enc": "http://www.w3.org/2001/04/xmlenc#",
}
_FONT_ALGORITHMS = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
_BLOCK = {
    "p", "div", "section", "article", "blockquote", "li", "ul", "ol", "dl", "dt", "dd", "table", "tr", "h1",
    "h2", "h3", "h4", "h5", "h6", "header", "footer", "aside", "figure", "figcaption", "body", "hr", "pre",
}  # fmt: skip
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP = {"head", "script", "style", "svg", "math", "nav", "audio", "video"}
_VOID = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr", "source", "track", "param"}


class _Text(HTMLParser):
    """XHTML to plain text: blank lines between blocks, ``_italics_``, and headings on their own."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[bool, str]] = []  # (is heading, text)
        self.buf: list[str] = []
        self.skip = 0
        self.stack: list[tuple[str, bool]] = []
        self.heading = 0

    def flush(self) -> None:
        raw = "".join(self.buf)
        self.buf = []
        lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in raw.split("\n")]
        body = "\n".join(ln for ln in lines if ln)
        body = re.sub(r"_\s*_", "", body)
        if body:
            self.blocks.append((self.heading > 0, body))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "br":
            self.buf.append("\n")
            return
        if tag in _VOID:
            if tag == "hr":
                self.flush()
                self.blocks.append((False, "* * *"))
            return
        kind = a.get("epub:type", "") + " " + a.get("role", "") + " " + a.get("class", "")
        hidden = tag in _SKIP or "pagebreak" in kind or bool(re.search(r"\b(?:noteref|doc-noteref)\b", kind))
        self.stack.append((tag, hidden))
        if hidden:
            self.skip += 1
            return
        if tag in _BLOCK:
            self.flush()
        if tag in _HEADINGS:
            self.heading += 1
        if tag in ("i", "em") and not self.skip:
            self.buf.append("_")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID or not any(t == tag for t, _ in self.stack):
            return
        while self.stack:
            t, hidden = self.stack.pop()
            if hidden:
                self.skip -= 1
            else:
                if t in ("i", "em") and not self.skip:
                    self.buf.append("_")
                if t in _BLOCK:
                    self.flush()
                if t in _HEADINGS:
                    self.heading -= 1
            if t == tag:
                return

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.buf.append(data.replace("\n", " "))


def _read(z: zipfile.ZipFile, name: str, budget: list[int]) -> bytes:
    try:
        info = z.getinfo(name)
    except KeyError as exc:
        raise ImportProblem("This EPUB is damaged: a listed file is missing.") from exc
    budget[0] -= info.file_size
    if budget[0] < 0:
        raise ImportProblem("This EPUB unpacks to far more than a novel and was not opened.")
    return z.read(info)


def _xml(data: bytes) -> ET.Element:
    if b"<!ENTITY" in data:
        raise ImportProblem("This EPUB uses XML entities, which Fullcast does not open.")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ImportProblem("This EPUB is damaged: its index cannot be read.") from exc


def _check_drm(z: zipfile.ZipFile, names: set[str], budget: list[int]) -> None:
    locked = ProtectedBook(
        "This book is protected by DRM. Fullcast does not remove protection; use a DRM-free copy that you "
        "have the right to use."
    )
    if (
        any(i.flag_bits & 1 for i in z.infolist())
        or "META-INF/rights.xml" in names
        or "META-INF/sinf.xml" in names
    ):
        raise locked
    if "META-INF/encryption.xml" in names:
        root = _xml(_read(z, "META-INF/encryption.xml", budget))
        for e in root.iter(f"{{{_NS['enc']}}}EncryptedData"):
            method = e.find("enc:EncryptionMethod", _NS)
            if method is None or method.get("Algorithm") not in _FONT_ALGORITHMS:
                raise locked  # anything but ordinary font obfuscation is content encryption


def import_epub(path: str | Path) -> Book:
    budget = [MAX_BYTES]
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ImportProblem("This does not look like a valid EPUB file.") from exc
    with z:
        names = set(z.namelist())
        if "META-INF/container.xml" not in names:
            raise ImportProblem("This does not look like a valid EPUB file.")
        _check_drm(z, names, budget)
        rootfile = _xml(_read(z, "META-INF/container.xml", budget)).find(".//c:rootfile", _NS)
        if rootfile is None:
            raise ImportProblem("This EPUB is damaged: it has no contents list.")
        opf_path = rootfile.get("full-path", "")
        opf = _xml(_read(z, opf_path, budget))
        base = posixpath.dirname(opf_path)
        title = opf.findtext(".//dc:title", None, _NS)
        author = opf.findtext(".//dc:creator", None, _NS)
        items = {i.get("id"): i for i in opf.iterfind(".//opf:manifest/opf:item", _NS)}
        parts: list[str] = []
        marked: set[str] = set()
        for ref in opf.iterfind(".//opf:spine/opf:itemref", _NS):
            item = items.get(ref.get("idref"))
            if item is None or ref.get("linear") == "no" or "nav" in (item.get("properties") or "").split():
                continue
            if "html" not in (item.get("media-type") or "html"):
                continue
            name = posixpath.normpath(posixpath.join(base, unquote(item.get("href", "").split("#")[0])))
            parser = _Text()
            parser.feed(decode(_read(z, name, budget)))
            parser.close()
            parser.flush()
            joined = _epub_blocks(parser.blocks)
            parts.extend(body for _, body in joined)
            marked.update(" ".join(body.split()) for is_heading, body in joined if is_heading)
    text = normalize_newlines("\n\n".join(parts))
    text = strip_illustrations(strip_gutenberg(text)).strip() + "\n"
    if not re.search(r"[A-Za-z]{2}", text):
        raise ImportProblem("This EPUB has no readable text in it (it may be a book of images).")
    title = " ".join((title or _first_line(text)).split())
    author = " ".join((author or "Unknown author").split())
    return build_book(text, title, author, frozenset(marked - {title}))


def _epub_blocks(blks: list[tuple[bool, str]]) -> list[tuple[bool, str]]:
    """Join consecutive heading blocks so "Chapter 1" and its title stay one heading."""
    out: list[tuple[bool, str]] = []
    for is_heading, body in blks:
        if (
            is_heading
            and out
            and out[-1][0]
            and re.match(r"(?i)^(?:chapter|[ivxlc]+\.?$|\d+\.?$)", out[-1][1])
        ):
            out[-1] = (True, out[-1][1] + "\n" + body)
        else:
            out.append((is_heading, body))
    return out
