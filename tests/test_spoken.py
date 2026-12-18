import pytest
from hypothesis import given
from hypothesis import strategies as st

from fullcast.speech.spoken import expand, number, ordinal, roman, year

CASES = {
    "Mr. Bennet replied that he had not.": "Mister Bennet replied that he had not.",
    "Mrs. and Dr. Long came.": "Missus and Doctor Long came.",
    "Mr Darcy bowed.": "Mister Darcy bowed.",
    "He lives in Bond St. near St. Paul's.": "He lives in Bond Street near Saint Paul's.",
    "He walked down Bond St. The rain fell.": "He walked down Bond Street. The rain fell.",
    "She went to St. James's.": "She went to Saint James's.",
    "St. Ives is far.": "Saint Ives is far.",
    "John Smith, Esq., of Bath.": "John Smith, Esquire, of Bath.",
    "J. K. Jerome wrote it.": "J K Jerome wrote it.",
    "It was J.K. Jerome.": "It was J K Jerome.",
    "apples, pears, etc., were sold": "apples, pears, et cetera, were sold",
    "He sold pears, etc.": "He sold pears, et cetera.",
    "the men, i.e. the crew, slept": "the men, that is the crew, slept",
    "The 4.15 train left at 5:30 p.m. sharp.": "The four fifteen train left at five thirty P M sharp.",
    "It is 3.14 long.": "It is three point one four long.",
    "It happened in 1813.": "It happened in eighteen thirteen.",
    "He paid £4,000 a year, or £2 3s. 6d. a day.": "He paid four thousand pounds a year, or two pounds three shillings six pence a day.",
    "on June 26th and 4 July": "on June twenty-sixth and fourth July",
    "Henry VIII. was king.": "Henry the eighth was king.",
    "Chapter IV.": "Chapter four.",
    "No. 5 is empty.": "number five is empty.",
    "“So did I.”": "“So did I.”",
    "I shewed him to-day.": "I showed him today.",
    "It was _very_ good.": "It was very good.",
    "Lord B—— came": "Lord B blank came",
    "Wait. . . . What?": "Wait… What?",
    "I was--well--ill.": "I was—well—ill.",
}  # fmt: skip


@pytest.mark.parametrize("printed", CASES)
def test_reading_aloud(printed):
    assert expand(printed) == CASES[printed]


def test_numbers():
    assert (
        number(1_234_567) == "one million two hundred and thirty-four thousand five hundred and sixty-seven"
    )
    assert [ordinal(n) for n in (1, 12, 20, 33, 100)] == [
        "first",
        "twelfth",
        "twentieth",
        "thirty-third",
        "one hundredth",
    ]
    assert [year(n) for n in (1800, 1905, 1984, 2000, 2012)] == [
        "eighteen hundred",
        "nineteen oh five",
        "nineteen eighty-four",
        "two thousand",
        "twenty twelve",
    ]
    assert [roman(x) for x in ("IV", "XLII", "IIII", "")] == [4, 42, None, None]


def test_reader_dictionary_wins():
    assert (
        expand("Cholmondeley met Mr. Beauchamp.", {"Cholmondeley": "Chumley", "Beauchamp": "Beecham"})
        == "Chumley met Mister Beecham."
    )


@given(st.text(alphabet="abcdeMrsDSt. 0123456789,;:£$—-'\"ABI", max_size=80))
def test_never_crashes_and_leaves_no_digits(text):
    out = expand(text)
    assert not any(c.isdigit() for c in out)
