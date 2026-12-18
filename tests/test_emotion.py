import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from fullcast.emotion import EMOTIONS
from fullcast.emotion.context import LineContext, find_tag, line_context, stem
from fullcast.emotion.read import scenes
from fullcast.emotion.scene import SceneWeights, settle
from fullcast.text.importers import build_book

ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    json.loads(x) for x in (ROOT / "bench/data/emotion_lines.jsonl").read_text(encoding="utf-8").splitlines()
]


# ------------------------------------------------------------------------------------ the labelled set
def test_the_labelled_set_is_as_varied_as_required():
    verbs = Counter(r["verb"] for r in ROWS)
    none = verbs.pop("")
    assert len(ROWS) >= 600 and len({r["novel"] for r in ROWS}) >= 10
    assert len(verbs) >= 40 and max(verbs.values()) <= 0.05 * len(ROWS)
    assert none >= 150
    pairs = 0
    for v in verbs:
        seen = Counter(r["emotion"] for r in ROWS if r["verb"] == v)
        pairs += sum(a * b for a, b in combinations(seen.values(), 2))
    assert pairs >= 60
    assert {r["emotion"] for r in ROWS} == set(EMOTIONS)


def test_held_out_novels_and_verbs_are_separate_from_tuning():
    tuning = [r for r in ROWS if r["part"] == "tuning"]
    assert not {r["novel"] for r in tuning} & {r["novel"] for r in ROWS if r["part"] == "held-out-novel"}
    assert not {r["verb"] for r in tuning} & {r["verb"] for r in ROWS if r["part"] == "held-out-verb"}


# ------------------------------------------------------------------------------------ context
def test_speech_verbs_in_any_form():
    assert [stem(w) for w in ("cried", "sobbing", "begged", "whispers", "table", "said")] == [
        "cry",
        "sob",
        "beg",
        "whisper",
        None,
        "say",
    ]
    assert find_tag("", ", cried Biddy, with an exultant face.")[0] == "cry"
    assert find_tag("", " she softly added.")[0] == "add"
    assert find_tag("Then he turned and shouted: ", "")[0] == "shout"
    assert find_tag("He left.", " The rain fell.") == ("", "")


def test_context_has_both_sides_and_earlier_lines():
    book = build_book(
        "“One,” said Tom.\n\n“Two?”\n\nAnn wept. “Three,” she said, “four,” and sat down.", "t", "a"
    )
    x = line_context(book, 2)
    assert (x.text, x.before, x.verb, x.previous) == ("Three, four,", "Ann wept.", "say", ["One,", "Two?"])
    assert "sat down" in x.after


# ------------------------------------------------------------------------------------ scenes
def one(emotion, p=0.9):
    q = np.full(8, (1 - p) / 7)
    q[EMOTIONS.index(emotion)] = p
    return q


W = SceneWeights(own=0.5, mood=0.2, bond=0.1, unsure=0.35)


def test_a_feeling_lasts_until_the_text_changes_it():
    vague = np.full(8, 0.1)
    vague[[EMOTIONS.index("angry"), EMOTIONS.index("neutral")]] = [0.2, 0.2]
    lines = np.array([one("angry"), one("neutral"), vague, one("neutral"), one("happy")])
    got = settle(lines, np.full(5, 0.5), [1, 2, 1, 2, 1], [0] * 5, W)
    assert [f.emotion for f in got] == ["angry", "neutral", "angry", "neutral", "happy"]
    fresh = settle(lines, np.full(5, 0.5), [1, 2, 1, 2, 1], [0, 0, 1, 1, 1], W)
    assert fresh[2].confidence < got[2].confidence


def test_an_unclear_line_becomes_neutral_and_quiet():
    f = settle(np.full((1, 8), 0.125), np.array([0.9]), [1], [0], W)[0]
    assert f.emotion == "neutral" and f.strength <= 0.2


def test_strength_and_confidence_stay_in_range():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(8), 50)
    for f in settle(p, rng.normal(0.5, 1, 50), [*range(5)] * 10, [0] * 50, W):
        assert 0 <= f.strength <= 1 and 0 <= f.confidence <= 1 and abs(sum(f.probabilities) - 1) < 1e-9


def test_scene_numbers():
    gap = "\n\n".join(["He walked on."] * 12)
    book = build_book(f"“A,” said Tom.\n\n“B.”\n\n* * *\n\n“C.”\n\n{gap}\n\n“D.”", "t", "a")
    assert scenes(book, range(4)) == [0, 0, 1, 2]


# ------------------------------------------------------------------------------------ the trained model
KNOWN = [
    ("You came back! I knew you would!", "", "he cried, throwing his arms around her.", "happy"),
    ("Why, of course!", "", "cried Biddy, with an exultant face.", "happy"),
    ("The train leaves at four,", "", "he said, checking his watch.", "neutral"),
]  # fmt: skip


@pytest.mark.emotion_model
@pytest.mark.parametrize("text,before,after,want", KNOWN)
def test_known_failures_are_fixed(text, before, after, want):
    from fullcast.emotion.model import EmotionModel
    from fullcast.emotion.read import emotion_folder, scene_weights

    p, s = EmotionModel(emotion_folder()).read([LineContext(text, "", "", before, after, [])])
    assert settle(p, s, [None], [0], scene_weights())[0].emotion == want
