"""Tests for character traits, voice bank math, and casting optimisation."""

from __future__ import annotations

import random

import numpy as np
import pytest

from fullcast.casting.cast import (
    NARRATOR,
    SMALL_ROLE,
    Cast,
    assign,
    conversation_weights,
    fit_cost,
    make_cast,
)
from fullcast.casting.traits import Traits, read_traits
from fullcast.casting.voices import Voice, VoiceBank
from fullcast.speakers.names import Person
from fullcast.text.importers import build_book


def _synthetic_bank() -> VoiceBank:
    """Six voices across two genders with well-separated unit embeddings."""
    specs = [
        ("bm_george", "M", "british", 110.0),
        ("bm_lewis", "M", "british", 135.0),
        ("bm_fable", "M", "british", 100.0),
        ("bf_emma", "F", "british", 200.0),
        ("bf_alice", "F", "british", 225.0),
        ("bf_isabella", "F", "british", 175.0),
    ]
    voices = [Voice(vid, ((vid, 1.0),), g, acc, pitch, 14.0) for vid, g, acc, pitch in specs]
    # Orthogonal / well-separated 6-D prints so distance(i, j) is distinct and clear.
    prints = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.8, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return VoiceBank(voices, prints)


def test_voice_bank_distance_properties():
    bank = _synthetic_bank()
    assert bank.distance("bm_george", "bm_george") == pytest.approx(0.0, abs=1e-6)
    assert bank.distance("bm_george", "bf_emma") == pytest.approx(1.0, abs=1e-6)
    assert bank.distance("bm_george", "bm_lewis") == pytest.approx(0.2, abs=1e-6)
    assert bank.distance("bm_george", "bm_fable") > bank.distance("bm_george", "bm_lewis")
    assert bank.distance("bm_george", "bm_lewis") == pytest.approx(bank.distance("bm_lewis", "bm_george"))


def test_read_traits_finds_age_and_manner_and_ignores_dialogue():
    text = (
        "Old Mr. Gray walked in slowly. Old Mr. Gray spoke in a deep voice. "
        "Mr. Gray answered with a gruff voice. "
        "“Old Mr. Gray is shrill and young,” said Mary."
    )
    book = build_book(text, "Traits", "Author")
    person = Person(0, "Mr. Gray", {"Gray"}, "M")
    tr = read_traits(book, person, gender_evidence=["uses he"])
    assert tr.gender == "M"
    assert tr.age == "old"
    assert "deep" in tr.manner
    assert "high" not in tr.manner
    assert any("uses he" in e for e in tr.evidence)


def test_read_traits_from_titles():
    book = build_book("Grandfather Hall sat down. Master Pip ran. Miss Anne smiled.", "T", "A")
    assert read_traits(book, Person(0, "Grandfather Hall", set(), "M")).age == "old"
    assert read_traits(book, Person(1, "Master Pip", set(), "M")).age == "child"
    assert read_traits(book, Person(2, "Miss Anne", set(), "F")).age == "young"


def test_conversation_weights_respects_chapter_boundaries():
    w = conversation_weights([1, 2, 1, 3, 2], [0, 0, 0, 1, 1], reach=2)
    assert w[(1, 2)] == pytest.approx(2.0)  # (1,2) and (2,1) adjacent in ch 0
    assert w[(2, 3)] == pytest.approx(1.0)  # adjacent in ch 1
    assert (1, 3) not in w  # separated by chapter boundary


def test_fit_cost_penalises_wrong_gender_and_accent():
    bank = _synthetic_bank()
    m_cost = fit_cost(Traits("M", "adult"), bank, "british")
    assert m_cost[bank.index["bf_emma"]] > m_cost[bank.index["bm_george"]] + 5.0
    child_cost = fit_cost(Traits("M", "child"), bank, "british")
    assert child_cost[bank.index["bf_emma"]] < child_cost[bank.index["bm_george"]] + 5.0


def test_make_cast_is_repeatable_and_save_load_round_trips(tmp_path):
    bank = _synthetic_bank()
    people = [
        Person(0, "Alice", set(), "F"),
        Person(1, "Bob", set(), "M"),
        Person(2, "Clara", set(), "F"),
    ]
    traits = {0: Traits("F", "young"), 1: Traits("M", "adult"), 2: Traits("F", "old")}
    speakers = [0, 1, 0, 1, 2, 0, 2, 1, 0, 1, 2, 0]
    chapters = [0] * 12

    c1 = make_cast("Book One", people, traits, speakers, chapters, bank)
    c2 = make_cast("Book One", people, traits, speakers, chapters, bank)
    assert [(r.name, r.voice) for r in c1.roles] == [(r.name, r.voice) for r in c2.roles]

    path = tmp_path / "cast.json"
    c1.save(path)
    loaded = Cast.load(path)
    assert [(r.name, r.voice, r.reason) for r in loaded.roles] == [
        (r.name, r.voice, r.reason) for r in c1.roles
    ]


def test_saved_cast_never_changes_and_sequel_keeps_voices(tmp_path):
    bank = _synthetic_bank()
    people1 = [Person(0, "Alice", set(), "F"), Person(1, "Bob", set(), "M")]
    traits1 = {0: Traits("F", "adult"), 1: Traits("M", "adult")}
    c1 = make_cast("Book One", people1, traits1, [0, 1] * 4, [0] * 8, bank)
    alice_role = c1.role("Alice")
    assert alice_role is not None
    alice_role.voice = "bf_isabella"
    alice_role.chosen_by = "reader"

    same = make_cast("Book One", people1, traits1, [0, 1] * 4, [0] * 8, bank, earlier=c1)
    assert same.role("Alice") is not None and same.role("Alice").voice == "bf_isabella"
    assert same.role("Alice").chosen_by == "reader"
    assert same.role("Bob") is not None and same.role("Bob").voice == c1.role("Bob").voice

    # Sequel introduces Clara, drops Bob.
    people2 = [Person(0, "Alice", set(), "F"), Person(2, "Clara", set(), "F")]
    traits2 = {0: Traits("F", "adult"), 2: Traits("F", "young")}
    c2 = make_cast("Book Two", people2, traits2, [0, 2] * 4, [0] * 8, bank, earlier=c1)
    assert c2.role("Alice") is not None and c2.role("Alice").voice == "bf_isabella"
    assert c2.role("Alice").chosen_by == "earlier book"
    bob2 = c2.role("Bob")
    assert bob2 is not None and not bob2.active and bob2.lines == 0
    assert bob2.voice == c1.role("Bob").voice
    assert c2.role("Clara") is not None and c2.role("Clara").voice != c2.role("Alice").voice


def test_cast_load_rejects_future_version(tmp_path):
    p = tmp_path / "future.json"
    p.write_text('{"book": "X", "version": 99, "roles": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="newer version"):
        Cast.load(p)


def test_big_roles_never_share_a_voice_and_narrator_is_first():
    bank = _synthetic_bank()
    people = [Person(i, f"Person{i}", set(), "M") for i in range(4)]
    traits = {i: Traits("M", "adult") for i in range(4)}
    speakers = [0, 1, 2, 3] * SMALL_ROLE
    c = make_cast("Men", people, traits, speakers, [0] * len(speakers), bank, narrator_voice="bm_george")
    assert c.roles[0].name == NARRATOR
    voices = [r.voice for r in c.roles]
    assert len(set(voices)) == len(voices)


def test_assign_beats_random_on_scene_distance():
    bank = _synthetic_bank()
    n = 4
    fit = np.zeros((n, len(bank.voices)))
    # Two strong pairs that talk constantly.
    talk = np.array(
        [
            [0.0, 5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 5.0, 0.0],
        ]
    )
    may_share = np.zeros(n, dtype=bool)
    at = assign(fit, talk, bank.similarity, {}, may_share, range(n))
    opt_dist = sum(
        talk[i, j] * (1.0 - bank.similarity[at[i], at[j]]) for i in range(n) for j in range(i + 1, n)
    )

    rng = random.Random(42)
    rand_dists = []
    for _ in range(100):
        perm = rng.sample(range(len(bank.voices)), n)
        d = sum(
            talk[i, j] * (1.0 - bank.similarity[perm[i], perm[j]]) for i in range(n) for j in range(i + 1, n)
        )
        rand_dists.append(d)
    assert opt_dist > float(np.mean(rand_dists))
