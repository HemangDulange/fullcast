import zipfile

import pytest

from fullcast.text.importers import ImportProblem, ProtectedBook, import_file, import_text
from fullcast.text.normalize import decode, normalize_newlines, strip_gutenberg, strip_illustrations

PROSE = "It was a long road and the rain had been falling since early morning, so nobody spoke for a mile or more. "


def chapters(text):
    return [c.title for c in import_text(text).chapters]


def test_chapter_styles():
    for heads in (
        ["CHAPTER I", "CHAPTER II", "CHAPTER III"],
        ["Chapter 1. The Road", "Chapter 2. The Inn", "Chapter 3. The Fire"],
        ["I.", "II.", "III."],
        ["1", "2", "3"],
        ["CHAPTER THE FIRST", "CHAPTER THE SECOND", "CHAPTER THE THIRD"],
        ["Chapter Twenty-One", "Chapter Twenty-Two", "Chapter Twenty-Three"],
        ["PART I", "PART II", "PART III"],
        ["I. A SCANDAL", "II. THE LEAGUE", "III. A CASE"],
    ):
        text = "\n\n".join(f"{h}\n\n{PROSE * 3}\n\n{PROSE}" for h in heads)
        assert len(chapters(text)) == 3, heads


def test_number_on_the_line_below_the_word_chapter():
    text = "\n\n".join(f"      CHAPTER\n        {n}\n\n{PROSE * 3}" for n in (1, 2, 3))
    assert len(chapters(text)) == 3


def test_contents_list_is_not_chapters():
    toc = "\n\n".join(["CONTENTS", "CHAPTER I", "CHAPTER II", "CHAPTER III"])
    text = toc + "\n\n" + "\n\n".join(f"CHAPTER {r}\n\n{PROSE * 3}" for r in ("I", "II", "III"))
    assert len(chapters(text)) == 3


def test_chapter_title_on_its_own_line():
    text = "\n\n".join(f"CHAPTER {r}\n\nThe Long Road {r}\n\n{PROSE * 3}" for r in ("I", "II"))
    assert chapters(text) == ["CHAPTER I: The Long Road I", "CHAPTER II: The Long Road II"]


def test_prose_that_mentions_a_chapter_is_not_a_heading():
    text = (
        f"CHAPTER I\n\n{PROSE * 3}\n\nChapter 3 of his life was over.\n\n{PROSE}\n\nCHAPTER II\n\n{PROSE * 3}"
    )
    assert len(chapters(text)) == 2


def test_book_without_chapters_is_one_chapter():
    book = import_text(f"{PROSE}\n\n{PROSE}")
    assert len(book.chapters) == 1
    assert len(book.paragraphs) == 2


def test_gutenberg_wrapper_and_header():
    raw = (
        "The Project Gutenberg eBook of X\n\nTitle: A Long Title\n  With a Second Line\n\nAuthor: Jane Roe\n\n"
        f"*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n{PROSE}\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\n\nLicence text."
    )
    book = import_text(raw)
    assert (book.title, book.author) == ("A Long Title With a Second Line", "Jane Roe")
    assert "Licence" not in book.text and "Project Gutenberg" not in book.text
    assert strip_gutenberg("no markers") == "no markers"


def test_decoding():
    assert decode("\ufeffcafé".encode("utf-8")) == "café"
    assert decode("café".encode("utf-16")) == "café"
    assert decode("caf\u00e9 \u201chi\u201d".encode("cp1252")) == "café “hi”"
    assert normalize_newlines("a\r\nb\rc") == "a\nb\nc"


def test_illustrations_are_removed_but_an_open_bracket_is_not_fatal():
    assert strip_illustrations("a [Illustration: x [_y_]\n\nz] b") == "a  b"
    assert "the rest" in strip_illustrations("a [Illustration: never closed, the rest")


def test_letters_are_marked():
    text = (
        f"{PROSE}\n\nMy dear Jane,\n\n{PROSE}\n\n{PROSE}\n\nYours ever,\n\nC. BINGLEY.\n\n{PROSE}\n\n"
        '"My dear Jane, come in," said he.'
    )
    kinds = [p.kind for p in import_text(text).paragraphs]
    assert kinds == ["prose", "letter", "letter", "letter", "letter", "letter", "prose", "prose"]


def test_unsigned_letter_does_not_swallow_the_chapter():
    text = "\n\n".join(["Dear Sir,", *[PROSE] * 60])
    assert sum(p.kind == "letter" for p in import_text(text).paragraphs) == 1


# ------------------------------------------------------------------------------------------ EPUB
CONTAINER = (
    '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
    '<rootfiles><rootfile full-path="OEBPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'
)


def make_epub(path, pages, extra=None):
    manifest = "".join(
        f'<item id="p{i}" href="p%20{i}.xhtml" media-type="application/xhtml+xml"/>'
        for i in range(len(pages))
    )
    spine = "".join(f'<itemref idref="p{i}"/>' for i in range(len(pages)))
    opf = (
        '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<metadata><dc:title>The Road</dc:title><dc:creator>A. Writer</dc:creator></metadata>"
        f"<manifest>{manifest}</manifest><spine>{spine}</spine></package>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OEBPS/book.opf", opf)
        for i, body in enumerate(pages):
            z.writestr(
                f"OEBPS/p {i}.xhtml", f"<html><head><title>no</title></head><body>{body}</body></html>"
            )
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return path


def test_epub(tmp_path):
    pages = [
        f"<h1>Chapter {i}</h1><h2>The Inn</h2><p>{PROSE}</p><p>“I <i>know</i> you,” he\n said.<br/>“Do &amp; go.”</p>"
        f'<p>Note<a epub:type="noteref" href="#n">7</a> here. <span class="pagebreak">12</span></p>'
        for i in (1, 2)
    ]
    book = import_file(make_epub(tmp_path / "a.epub", pages))
    assert (book.title, book.author) == ("The Road", "A. Writer")
    assert [c.title for c in book.chapters] == ["Chapter 1 The Inn", "Chapter 2 The Inn"]
    assert "“I _know_ you,” he said.\n“Do & go.”" in book.text
    assert "7" not in book.text and "12" not in book.text and book.text[:2] != "no"


def test_epub_with_unnumbered_headings(tmp_path):
    pages = [f"<h2>{t}</h2><p>{PROSE * 2}</p>" for t in ("The Road", "An Inn", "Fire")]
    book = import_file(make_epub(tmp_path / "a.epub", pages))
    assert [c.title for c in book.chapters][-2:] == ["An Inn", "Fire"]


def encryption(algorithm):
    return (
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><EncryptedData '
        f'xmlns="http://www.w3.org/2001/04/xmlenc#"><EncryptionMethod Algorithm="{algorithm}"/></EncryptedData></encryption>'
    )


def test_drm_is_refused_not_bypassed(tmp_path):
    page = [f"<p>{PROSE}</p>"]
    aes = encryption("http://www.w3.org/2001/04/xmlenc#aes128-cbc")
    for extra in ({"META-INF/encryption.xml": aes}, {"META-INF/rights.xml": "<rights/>"}):
        with pytest.raises(ProtectedBook, match="DRM"):
            import_file(make_epub(tmp_path / "a.epub", page, extra))
    fonts = {"META-INF/encryption.xml": encryption("http://www.idpf.org/2008/embedding")}
    assert import_file(make_epub(tmp_path / "a.epub", page, fonts)).text


def test_bad_files_give_a_readable_message(tmp_path):
    (tmp_path / "a.epub").write_bytes(b"not a zip")
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "a.txt").write_bytes(b"12 34")
    for name in ("a.epub", "a.pdf", "a.txt"):
        with pytest.raises(ImportProblem):
            import_file(tmp_path / name)
    with pytest.raises(ImportProblem):
        import_file(make_epub(tmp_path / "img.epub", ["<p><img src='x'/></p>"]))


def test_round_trip():
    book = import_text(f"CHAPTER I\n\n“Yes,” he said, “I will.”\n\nCHAPTER II\n\n{PROSE * 3}")
    assert type(book).from_dict(book.to_dict()) == book
