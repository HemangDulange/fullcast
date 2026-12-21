"""Finding the speakers must stay inside the Low Memory limit (the whole app may use 700 MB)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fullcast.memory import FAST_LIMIT_MB, LOW_LIMIT_MB

ROOT = Path(__file__).resolve().parents[1]
SCENE = (
    (ROOT / "tests" / "data" / "pride_and_prejudice_ch20.txt").read_text(encoding="utf-8").split("\n", 1)[1]
)


@pytest.mark.models
def test_speaker_detection_stays_under_the_low_memory_limit(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("\n\n".join(f"CHAPTER {i}\n\n{SCENE}" for i in range(1, 13)), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "attribution_memory.py"), str(book)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(run.stdout)
    assert got["lines"] == 12 * 22
    assert got["peak_mb"] < LOW_LIMIT_MB


def test_whole_book_measurements_are_under_the_limit():
    saved = json.loads((ROOT / "bench" / "results" / "attribution_memory.json").read_text(encoding="utf-8"))
    assert saved["books"]
    for name, b in saved["books"].items():
        assert b["peak_mb"] < LOW_LIMIT_MB, name


@pytest.mark.emotion_model
def test_emotion_detection_stays_under_the_low_memory_limit(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("\n\n".join(f"CHAPTER {i}\n\n{SCENE}" for i in range(1, 13)), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "emotion_memory.py"), str(book)],
        check=True,
        capture_output=True,
        text=True,
    )
    got = json.loads(run.stdout)
    assert got["lines"] == 12 * 22
    assert got["peak_mb"] < LOW_LIMIT_MB


def test_whole_book_emotion_measurements_are_under_the_limit():
    saved = json.loads((ROOT / "bench" / "results" / "emotion_memory.json").read_text(encoding="utf-8"))
    assert saved["books"]
    for name, b in saved["books"].items():
        assert b["peak_mb"] < LOW_LIMIT_MB, name


def test_narration_memory_measurements_are_under_both_limits():
    saved = json.loads((ROOT / "bench" / "results" / "narration_memory.json").read_text(encoding="utf-8"))
    assert saved["modes"]["int8"]["peak_mb"] < LOW_LIMIT_MB
    assert saved["modes"]["fp32"]["peak_mb"] < FAST_LIMIT_MB


def test_app_server_memory_measurement_is_under_the_limit():
    saved = json.loads((ROOT / "bench" / "results" / "app_memory.json").read_text(encoding="utf-8"))
    assert saved["peak_mb"] < LOW_LIMIT_MB
