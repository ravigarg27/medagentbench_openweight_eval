"""Offline regression checks for the frozen local evaluation artifacts."""

import hashlib
import json
from pathlib import Path

import pytest

from healthcare_ai_eval.schemas import load_grades_jsonl, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/baseline-f3ba71d"


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="Private baseline snapshot unavailable")
def test_historical_results():
    manifest = json.loads((ROOT / "audits/baseline-f3ba71d.json").read_text())
    assert manifest == json.loads((SNAPSHOT / "manifest.json").read_text())
    for name, entry in manifest["files"].items():
        path = SNAPSHOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name
        if "passed" in entry:
            grades = load_grades_jsonl(path)
            assert len(grades) == entry["records"]
            assert sum(g.passed for g in grades.values()) == entry["passed"]
            assert sum(g.score for g in grades.values()) == pytest.approx(entry["score_sum"])
        elif "errors" in entry:
            records = load_jsonl(path)
            assert len(records) == entry["records"]
            assert sum(bool(t.error) for t in records) == entry["errors"]
