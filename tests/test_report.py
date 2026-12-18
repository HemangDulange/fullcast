import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_published_tables_match_the_result_files():
    report = runpy.run_path(str(ROOT / "bench" / "report.py"))
    assert (ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8") == report["render"]()


def test_test_novels_were_each_opened_once_in_phase_1():
    lines = (ROOT / "bench" / "results" / "test_access.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
