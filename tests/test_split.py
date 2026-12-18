"""The split is by novel, frozen, and test novels cannot leak into training or tuning."""

import re
from pathlib import Path

import pytest

from fullcast.data import pdnc
from fullcast.data.split import AUTHORS, SEED, TestSetViolation, load_split, make_split, novels

ROOT = Path(__file__).resolve().parents[1]


def test_split_file_is_the_seeded_draw():
    saved = load_split()
    assert saved["seed"] == SEED
    assert {p: saved[p] for p in ("train", "validation", "test")} == make_split()


def test_parts_do_not_overlap_and_cover_all_novels():
    parts = [set(novels(p)) for p in ("train", "validation", "test")]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(AUTHORS) == 28
    assert len(parts[2]) >= 6


def test_no_test_author_is_seen_in_training_or_validation():
    seen = {AUTHORS[n] for n in novels("train") + novels("validation")}
    assert not seen & {AUTHORS[n] for n in novels("test")}


@pytest.mark.parametrize("purpose", ["training", "tuning", "", "test"])
def test_loading_a_test_novel_is_blocked(purpose):
    for name in novels("test"):
        with pytest.raises(TestSetViolation):
            pdnc.load_novel(name, purpose)


def test_only_listed_final_benchmarks_may_open_the_test_set():
    """Any other file that asks for the test set fails here, so a leak cannot slip in unnoticed."""
    allowed = {
        "bench/phase1.py",
        "bench/phase2_final.py",
        "src/fullcast/data/split.py",
        "src/fullcast/data/pdnc.py",
    }
    found = set()
    for folder in ("src", "bench", "training"):
        for f in (ROOT / folder).rglob("*.py"):
            if re.search(r"final-test", f.read_text(encoding="utf-8")):
                found.add(f.relative_to(ROOT).as_posix())
    assert found <= allowed


def test_nothing_reads_the_dataset_except_the_guarded_loader():
    for folder in ("src", "bench", "training"):
        for f in (ROOT / folder).rglob("*.py"):
            if f.name != "pdnc.py":
                body = f.read_text(encoding="utf-8")
                assert "quotation_info" not in body and "novel_text" not in body, f
