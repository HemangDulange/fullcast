"""Pride and Prejudice, chapter 20: the scene NovelGraph got wrong.

It gave some of Mrs. Bennet's lines to Mr. Collins and left others without a speaker. The right answers
below were written by reading the chapter. The novel is in the validation part, so the model never
trained on it.
"""

from pathlib import Path

import pytest

from fullcast.speakers.attribute import attribute, model_folder
from fullcast.speakers.names import Person
from fullcast.text.importers import build_book

TEXT = (Path(__file__).parent / "data" / "pride_and_prejudice_ch20.txt").read_text(encoding="utf-8")
MR, MRS, ELIZABETH, COLLINS, LYDIA, JANE, CHARLOTTE = range(7)
CAST = [
    Person(MR, "Mr. Bennet", [], "M"), Person(MRS, "Mrs. Bennet", [], "F"),
    Person(ELIZABETH, "Elizabeth Bennet", ["Elizabeth", "Lizzy", "Miss Elizabeth"], "F"), Person(COLLINS, "Mr. Collins", [], "M"),
    Person(LYDIA, "Lydia Bennet", ["Lydia"], "F"), Person(JANE, "Jane Bennet", ["Jane"], "F"),
    Person(CHARLOTTE, "Charlotte Lucas", ["Charlotte", "Miss Lucas"], "F"),
]  # fmt: skip
SPEAKERS = [
    MRS, COLLINS, MRS, MRS, MR, MRS, MR, MRS, MR, MR, ELIZABETH, MR, MRS, MR, MRS, MR, LYDIA, MRS, MRS, MRS, MRS, COLLINS,
]  # fmt: skip


def test_the_lines_of_the_scene_are_found():
    quotes = build_book(TEXT, "Pride and Prejudice", "Jane Austen").quotes
    assert len(quotes) == len(SPEAKERS)
    assert quotes[0].words(TEXT).startswith("But depend upon it, Mr. Collins,")
    assert quotes[-1].words(TEXT).startswith("My dear Madam")


@pytest.mark.models
def test_every_line_has_the_right_speaker():
    from fullcast.speakers.model import SpeakerRanker

    result = attribute(
        build_book(TEXT, "Pride and Prejudice", "Jane Austen"), SpeakerRanker(model_folder()), CAST
    )
    got = [d.speaker for d in result.decisions]
    names = {p.id: p.name for p in CAST}
    wrong = [
        (i, names.get(g), names[w]) for i, (g, w) in enumerate(zip(got, SPEAKERS, strict=True)) if g != w
    ]
    assert not wrong
