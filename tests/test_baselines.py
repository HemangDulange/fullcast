import json
from pathlib import Path

import pytest

from fullcast.baselines.nearest import nearest_name
from fullcast.data import pdnc
from fullcast.data.split import novels
from fullcast.eval.quotes import exact, overlap
from fullcast.eval.speakers import bootstrap_interval, tally
from fullcast.speakers.names import Person, expand_aliases, find_mentions, parse, title_gender
from fullcast.text.importers import build_book

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"


def test_names():
    n = parse("Mrs. Elizabeth Anne Bennet")
    assert (n.titles, n.given, n.surname) == (("mrs",), ("Elizabeth", "Anne"), "Bennet")
    assert title_gender("Lady Brett Ashley") == "F" and title_gender("Dr. Seward") is None


def test_alias_expansion_never_guesses_between_two_people():
    forms = expand_aliases(
        [
            Person(1, "Bill Gorton", [], "M"),
            Person(2, "Mr. Bennet", [], "M"),
            Person(3, "Mrs. Bennet", [], "F"),
        ]
    )
    assert forms["Bill"] == forms["Gorton"] == forms["Mr. Gorton"] == 1
    assert "Bennet" not in forms and forms["Mr Bennet"] == 2 and forms["Mrs Bennet"] == 3


def test_longest_name_wins_and_names_may_break_over_lines():
    forms = expand_aliases([Person(1, "Miss Bennet", []), Person(2, "Miss Bennet Smith", [])])
    text = "Miss\nBennet Smith met Miss Bennet."
    assert [m.person for m in find_mentions(text, forms)] == [2, 1]


def test_nearest_name_ignores_names_inside_quotes():
    text = '"Where is Tom?" asked Ann.\n\nBen came in. "Tom is out."'
    people = [Person(1, "Tom", []), Person(2, "Ann", []), Person(3, "Ben", [])]
    parts = [q.parts for q in build_book(text, "t", "a").quotes]
    assert nearest_name(text, people, parts) == [2, 3]


def test_bootstrap_interval_contains_the_mean_and_is_repeatable():
    values = {"a": [1, 0, 1, 1] * 20, "b": [0, 1] * 40, "c": [1] * 80}
    lo, hi = bootstrap_interval(values, rounds=300)
    assert lo < sum(map(sum, values.values())) / 240 < hi
    assert (lo, hi) == bootstrap_interval(values, rounds=300)


@pytest.mark.pdnc
def test_quote_detection_does_not_regress_on_validation_novels():
    """Floors sit just under the measured values in bench/results/phase1.json."""
    for name in novels("validation"):
        g = pdnc.load_novel(name, "tuning")
        pred = [q for q in g.book().quotes if q.kind != "mention"]
        assert overlap(pred, g.quotes).scores()["recall"] >= 0.99, name
        assert exact(pred, g.quotes).scores()["recall"] >= 0.96, name


@pytest.mark.pdnc
def test_baseline_numbers_can_be_reproduced():
    saved = json.loads((RESULTS / "phase1.json").read_text(encoding="utf-8"))
    g = pdnc.load_novel("PrideAndPrejudice", "tuning")
    t = tally(g, nearest_name(g.text, g.people(), [q.parts for q in g.quotes]))
    want = saved["speakers"]["validation"]["nearest_name"]["per_novel"]["PrideAndPrejudice"]["all"]
    assert round(t["all"][0] / t["all"][1], 4) == want


def test_phase1_results_cover_every_part():
    saved = json.loads((RESULTS / "phase1.json").read_text(encoding="utf-8"))
    for part in ("train", "validation", "test"):
        assert saved["quotes"][part]["novels"] == len(novels(part))
        for method in ("nearest_name", "novelgraph_given_cast", "novelgraph_own_cast"):
            assert len(saved["speakers"][part][method]["per_novel"]) == len(novels(part))
