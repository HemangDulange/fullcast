import json
import runpy
from collections import Counter
from pathlib import Path

from fullcast.data.split import novels

ROOT = Path(__file__).resolve().parents[1]


def test_published_tables_match_the_result_files():
    report = runpy.run_path(str(ROOT / "bench" / "report.py"))
    assert (ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8") == report["render"]()


def test_each_test_novel_was_opened_once_for_the_baselines_and_once_for_the_model():
    lines = (ROOT / "bench" / "results" / "test_access.jsonl").read_text(encoding="utf-8").splitlines()
    opened = Counter(json.loads(x)["novel"] for x in lines)
    assert opened == dict.fromkeys(novels("test"), 2)


def test_the_speaker_model_clearly_beats_both_baselines():
    r = json.loads((ROOT / "bench" / "results" / "phase2_test.json").read_text(encoding="utf-8"))
    for name in ("nearest_name", "novelgraph_given_cast"):
        assert r["gains"][f"fullcast_given_cast - {name}"]["interval95"][0] > 0
    for name in ("nearest_name", "novelgraph_own_cast"):
        assert r["gains"][f"fullcast_own_cast - {name}"]["interval95"][0] > 0
