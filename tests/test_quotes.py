from hypothesis import given
from hypothesis import strategies as st

from fullcast.text.importers import build_book
from fullcast.text.quotes import scan_paragraph


def lines(text):
    book = build_book(text, "t", "a")
    return [(q.kind, [p.of(text) for p in q.parts]) for q in book.quotes]


def said(text):
    return [parts for _, parts in lines(text)]


def test_quote_split_by_narration_is_one_line():
    assert said('"Pardon me, Madam," cried Mr. Collins; "but if she is foolish, I know not."') == [
        ["Pardon me, Madam,", "but if she is foolish, I know not."]
    ]


def test_quote_that_continues_over_paragraphs():
    text = "“First I went home.\n\n“Then I came back,” said he.\n\n“Did you?”"
    assert said(text) == [["First I went home.", "Then I came back,"], ["Did you?"]]


def test_forgotten_closing_mark_stops_at_the_paragraph():
    text = "“I never closed this.\n\nHe walked away and said nothing more.\n\n“Who are you?”"
    assert said(text) == [["I never closed this."], ["Who are you?"]]


def test_single_quotes_with_apostrophes_and_nested_double_quotes():
    text = (
        "‘I don’t know,’ said Tom. ‘The boys’ house isn’t far, and he said “No, ’tisn’t”.’\n\n"
        "‘’Tis late,’ said she.\n\nThe dogs’ bowls were empty, and ’twas cold."
    )
    assert said(text) == [
        ["I don’t know,", "The boys’ house isn’t far, and he said “No, ’tisn’t”."],
        ["’Tis late,"],
    ]


def test_straight_single_quotes():
    text = "'It's Tom's,' said he, 'and it isn't the boys' fault.'\n\n'And why?' asked Ann.\n\nIt was Ann's turn."
    assert said(text) == [["It's Tom's,", "and it isn't the boys' fault."], ["And why?"]]


def test_nested_quotes_stay_inside_the_line():
    assert said("“He said ‘never’ to me,” she cried.") == [["He said ‘never’ to me,"]]


def test_quoted_words_and_titles_are_not_speech():
    got = lines("He drank at the “Jolly Cricketers” every day and they called it the “House,” with pride.")
    assert [k for k, _ in got] == ["mention", "mention"]
    assert lines("“Yes” was all he said.")[0][0] == "speech"


def test_thoughts():
    assert lines("“How odd!” thought Alice.")[0][0] == "thought"
    assert lines("“How odd!” she said to herself.")[0][0] == "thought"
    assert lines("_What on earth have I done now?_ she thought.") == [
        ("thought", ["What on earth have I done now?"])
    ]
    assert lines("It was _exceedingly strange_ to him.") == []
    assert lines("“How odd!” she said to him.")[0][0] == "speech"


def test_quoted_letter():
    text = "“MY DEAR SIR,\n\n“I write in haste.\n\n“Your obedient servant,\n\n“J. S.”"
    assert {k for k, _ in lines(text)} == {"letter"}


def test_dash_before_a_closing_mark():
    assert said('"I was--" "Nonsense!" he said.') == [["I was--", "Nonsense!"]]


@given(st.text(alphabet="ab .,!?'\"“”‘’—_-\n", max_size=200))
def test_any_text_gives_ordered_spans_inside_the_text(text):
    book = build_book(text, "t", "a")
    last = 0
    for q in book.quotes:
        for p in q.parts:
            assert last <= p.start <= p.end <= len(text)
            last = p.end


@given(st.text(max_size=120))
def test_scanner_never_crashes(text):
    from fullcast.text.quotes import DOUBLE, SINGLE

    for style in (DOUBLE, SINGLE):
        for piece in scan_paragraph(text, 0, len(text), style):
            assert 0 <= piece.start <= piece.end <= len(text)
