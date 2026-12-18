import itertools
import math
from collections import defaultdict

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fullcast.speakers.attribute import decide
from fullcast.speakers.characters import Reader, _join, discover, find_characters, first_person
from fullcast.speakers.decode import CLUES, ChainWeights, LineScores, decode, marginals
from fullcast.speakers.evidence import FEATURES, Evidence
from fullcast.speakers.names import Person
from fullcast.speakers.windows import LONG_LINE, Vocab, build_streams, make_window, name_encoder, plan_windows
from fullcast.text.importers import build_book

PEOPLE = [
    Person(0, "Tom Reed", ["Tom"], "M"),
    Person(1, "Ann Reed", ["Ann"], "F"),
    Person(2, "Mr. Gray", [], "M"),
]


def evidence(text, people=PEOPLE):
    b = build_book(text, "t", "a")
    return Evidence(b.text, b.paragraphs, [q.parts for q in b.quotes if q.kind != "mention"], people)


def feature(ev, line, person, name):
    return ev.features(line, [p.id for p in PEOPLE])[person][FEATURES.index(name)]


# ------------------------------------------------------------------------------------ evidence
def test_speech_tags():
    ev = evidence(
        "“One,” said Tom.\n\n“Two,” Ann replied, and Mr. Gray laughed.\n\n“Three,” she said.\n\n"
        "Mr. Gray turned and said: “Four.”\n\n“Five.”"
    )
    assert [t[0] for t in ev.tags] == [0, 1, None, 2, None]
    assert ev.tags[2][1] == "she"
    assert feature(ev, 2, 1, "tag_pronoun_fits") == 1 and feature(ev, 2, 0, "tag_pronoun_clashes") == 1


def test_full_stop_in_a_title_does_not_end_the_tag():
    assert evidence("“No,” said old Mr. Gray.").tags[0][0] == 2


def test_being_spoken_to_is_not_speaking():
    ev = evidence("“Come here, Tom,” said Ann.\n\n“Why?”")
    assert ev.called[0] == {0}
    assert feature(ev, 0, 0, "called_in_line") == 1 and feature(ev, 1, 0, "called_in_previous") == 1


def test_subject_of_the_sentence_that_leads_into_a_line():
    ev = evidence(
        "Ann lifted her face to Tom, and said quietly, “One.”\n\nTom stopped, and then cried:\n\n“Two!”\n\n"
        "She looked at Tom and said, “Three.”\n\nAnn walked away.\n\n“Four.”"
    )
    assert [ev.lead_subject(n) for n in range(4)] == [1, 0, None, None]


def test_family_words_and_forms_of_address():
    family = [
        Person(0, "Mr. Reed", [], "M"),
        Person(1, "Mrs. Reed", [], "F"),
        Person(2, "Ann Reed", ["Ann"], "F"),
        Person(3, "Tom Gray", ["Tom"], "M"),
    ]
    ev = evidence(
        "Ann stood still.\n\n“Come here,” cried her father.\n\n“Yes, Sir.”\n\n“Well,” the old gentleman added, “go.”\n\n"
        "Mrs. Reed sighed.\n\n“My dear,” replied her husband, “no.”\n\n“Why?” said Tom.",
        family,
    )
    assert [ev.relative(n) for n in range(5)] == [0, None, None, 0, None]
    assert [ev.noun_tag(n)[2] for n in range(5)] == ["M", "", "M", "M", ""]
    assert (
        ev.addressed(1) == "M"
        and ev.spoken_to_gender(0) == ev.spoken_to_gender(2) == "M"
        and ev.spoken_to_gender(1) == ""
    )


def test_sentences_that_lead_into_a_line():
    ev = evidence(
        "Mr. Gray was met by Ann, who, running to him, cried,\n\n“One!”\n\nTom came in. Seeing Ann, he said to her,\n\n“Two.”"
    )
    assert ev.lead_subject(0) == 1
    assert (ev.lead_gender(0), ev.lead_gender(1)) == ("", "M")


def test_candidates_put_people_named_nearby_first():
    filler = "The rain went on and on over the fields that day. " * 30
    ev = evidence(f"Mr. Gray had long gone.\n\n{filler}\n\nAnn looked at Tom.\n\n“Well?”")
    assert set(ev.candidates(0, 0)[:2]) == {0, 1} and ev.candidates(0, 0)[2] == 2


# ------------------------------------------------------------------------------------ windows
VOCAB = Vocab(1, 2, 3, 4, 5, 6, tuple(range(10, 30)))


def encode(texts):
    return [[100 + sum(map(ord, w)) % 1000 for w in t.split()] for t in texts]


def long_scene(n=60):
    return "\n\n".join(
        f"“This is line number {i} of the talk,” said {'Tom' if i % 2 else 'Ann'}, looking away."
        for i in range(n)
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_windows_cover_every_line_inside_the_budget(overlap):
    ev = evidence(long_scene())
    names = name_encoder(ev, encode)
    seen = set()
    for s in build_streams(ev, encode, VOCAB):
        for span in plan_windows(s, 120, 30, 15, overlap):
            assert span[1] - span[0] <= 120
            w = make_window(ev, s, span, VOCAB, names)
            seen |= set(w.lines)
            assert all(w.ids[i] == VOCAB.quote_open for i in w.opens)
            assert all(w.ids[i] == VOCAB.quote_close for i in w.closes)
            assert all(w.ids[i] == VOCAB.slots[k] for k, i in enumerate(w.slots))
            assert min(w.ids) >= 0
    assert seen == set(range(60))


def test_very_long_lines_are_shortened_and_still_covered():
    speech = " ".join(["word"] * 900)
    ev = evidence(f"“{speech}\n\n“{speech}\n\n“{speech},” said Tom.\n\n“Oh,” said Ann.")
    for s in build_streams(ev, encode, VOCAB):
        assert len(s.tokens) < 4 * LONG_LINE + 60
        spans = list(plan_windows(s, 400, 100, 40, True))
        found = {n for sp in spans for n in make_window(ev, s, sp, VOCAB, name_encoder(ev, encode)).lines}
        assert found == {0, 1}


# ------------------------------------------------------------------------------------ conversation step
scores = st.builds(
    LineScores,
    people=st.just([0, 1, 2]),
    scores=st.lists(st.floats(-4, 0), min_size=3, max_size=3),
    same1=st.floats(-3, 3),
    same2=st.floats(-3, 3),
    gap=st.sampled_from([0, 1, 2, 5, 99]),
)


@settings(max_examples=40, deadline=None)
@given(st.lists(scores, min_size=1, max_size=5))
def test_conversation_probabilities_match_brute_force(lines):
    w = ChainWeights(1.1, 0.7, 0.5, [0.8, -1.2, 0.1], [0.2, 0.6, -0.1])
    kept, post = marginals(lines, w)
    mass = [defaultdict(float) for _ in lines]
    for who in itertools.product(range(3), repeat=len(lines)):
        total = 0.0
        for j, (ln, p) in enumerate(zip(lines, who, strict=True)):
            total += w.unary * ln.scores[p]
            if j and ln.gap <= 12:
                g = min(ln.gap, 2)
                total += (w.pair1 * ln.same1 + w.same[g]) * (who[j - 1] == p)
                if j > 1:
                    total += (w.pair2 * ln.same2 + w.back[g]) * (who[j - 2] == p)
        for j, p in enumerate(who):
            mass[j][p] += math.exp(total)
    for j in range(len(lines)):
        z = sum(mass[j].values())
        want = [mass[j][p] / z for p in kept[j]]
        assert np.allclose(np.exp(post[j]), want, atol=1e-9)


def test_turn_taking_fills_in_untagged_lines():
    """A, B, ?, ?, ? with no evidence of its own comes out as A, B, A, B, A."""
    sure = [LineScores([0, 1], [-0.01, -5.0], 0, 0, 99), LineScores([0, 1], [-5.0, -0.01], -2, 0, 1)]
    blank = [LineScores([0, 1], [-0.69, -0.69], -2, 2, 1) for _ in range(3)]
    d = decode([*sure, *blank], ChainWeights(same=[1, -1, 0], back=[0, 1, 0]))
    assert [x.speaker for x in d] == [0, 1, 0, 1, 0]


def test_a_correction_is_kept_and_changes_its_neighbours():
    blank = [LineScores([0, 1], [-0.6, -0.8], -3, 2, 99 if i == 0 else 1) for i in range(4)]
    w = ChainWeights(same=[1, -1, 0], back=[0, 1, 0])
    before = [d.speaker for d in decide(range(4), blank, {}, w)]
    after = decide(range(4), blank, {0: 1 - before[0]}, w)
    assert after[0].speaker == 1 - before[0] and after[0].confidence == 1
    assert after[1].speaker == before[0]


def test_line_without_candidates_has_no_speaker():
    assert decode([LineScores([], [], 0, 0, 99)], ChainWeights())[0].speaker is None


# ------------------------------------------------------------------------------------ characters
STORY = """CHAPTER I

Mrs. Dalby met Elizabeth Dalby in the hall. “Lizzy, where is he?” said Mrs. Dalby.

“Who, Mamma?” said Elizabeth. She put down her book. Elizabeth smiled, and she sat.

“Mr. Harding,” said Mrs. Dalby. Mr. Harding came in from London, and he bowed. “Good day,” said Mr. Harding.

“Good day, sir,” replied Elizabeth. Mr. Harding sat by Lizzy. “You are well, Lizzy?” said Mr. Harding.

“Quite,” said Lizzy. “Tea?” said the landlord. “Yes,” said Mrs. Dalby. “At once,” said the landlord.
"""


def test_characters_aliases_and_gender():
    found = {p.name: p for p in find_characters(build_book(STORY, "t", "a"))}
    lizzy = next(p for p in found.values() if "Lizzy" in p.aliases)
    assert "Elizabeth" in lizzy.aliases and lizzy.gender == "F"
    assert "Lizzy" not in found["Mrs. Dalby"].aliases and found["Mrs. Dalby"].gender == "F"
    assert found["Mr. Harding"].gender == "M" and found["The landlord"].gender == "M"
    assert not any("London" in p.aliases for p in found.values())


def test_every_character_comes_with_evidence_for_the_gender():
    for f in discover(build_book(STORY, "t", "a")):
        assert f.evidence or f.person.gender == "U"


def test_first_person_narrator():
    told = "CHAPTER I\n\n" + "I went down to the river and I saw my friend Holmes there. " * 12
    book = build_book(
        told + "\n\n" + "\n\n".join(["“Come, Watson!” said Holmes.", "“Yes,” I said."] * 6), "t", "a"
    )
    assert first_person(book)
    assert [p.name for p in find_characters(book) if p.narrator] == ["Watson"]
    assert not first_person(build_book(STORY, "t", "a"))


def groups(names, *sentences):
    """How the given names are joined, whatever the person model thinks of them in so short a text."""
    book = build_book("CHAPTER I\n\n" + "\n\n".join(s for s in sentences for _ in range(3)), "t", "a")
    found = Reader(book).surfaces
    return [set(g) for g in _join(book, {n: found[n] for n in names})]


def test_noble_first_names_and_husbands_names_are_kept_apart():
    got = groups(
        ["Lady Catherine", "Catherine", "Kitty", "Mrs. Charles Grove", "Charles Grove", "Charles"],
        "Lady Catherine frowned.", "Old Catherine sat.", "Then Kitty laughed.", "Mrs. Charles Grove nodded.",
        "Charles Grove sat down.", "Then Charles left.",
    )  # fmt: skip
    assert not any({"Lady Catherine", "Kitty"} <= g for g in got)
    assert {"Charles", "Charles Grove"} in got and {"Mrs. Charles Grove"} in got


def test_miss_with_a_first_name_is_the_same_person():
    names = ["Anne Elder", "Anne", "Miss Anne"]
    assert groups(names, "Anne Elder rose.", "Then Anne spoke.", "Miss Anne replied.") == [set(names)]


def test_father_and_son_named_side_by_side_stay_apart():
    got = groups(["Mr. Emer", "George Emer", "George"], "Mr. Emer and George came in.", "George Emer sat.")
    assert {"Mr. Emer"} in got and {"George", "George Emer"} in got


def test_direct_clues_are_weighed_with_the_ranker():
    line = LineScores(
        [0, 1], [-0.5, -0.9], 0, 0, 99, clues=[[0.0] * len(CLUES), [1.0] + [0.0] * (len(CLUES) - 1)]
    )
    assert decode([line], ChainWeights())[0].speaker == 0
    assert decode([line], ChainWeights(clue=[3.0] + [0.0] * (len(CLUES) - 1)))[0].speaker == 1
