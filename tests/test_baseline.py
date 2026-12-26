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


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="Private baseline snapshot unavailable")
def test_historical_batch_replay(tmp_path):
    """Map legacy keys only after matching every original judge request offline."""
    from healthcare_ai_eval.graders.healthbench import HealthBenchGrader

    folder = SNAPSHOT / "runs/healthbench_professional"
    grader = HealthBenchGrader(
        dataset_path=SNAPSHOT / "data/healthbench_professional/healthbench_professional_eval.jsonl",
        judge_backend="google",
        judge_model="gemini-4-hydrogen",
    )
    batches = list(folder.glob("phase2*.batch.jsonl"))
    assert len(batches) == 7
    for original in batches:
        stem = original.name.split(".gemini-")[0].removesuffix(".batch.jsonl")
        trajectories = load_jsonl(folder / f"{stem}.jsonl")
        grades = load_grades_jsonl(next(folder.glob(f"{stem}*.grades.jsonl")))
        current = tmp_path / "requests.jsonl"
        _, manifest = grader.prepare_batch(trajectories, current)
        keys = {}
        with original.open() as before, current.open() as after:
            for old_line, new_line in zip(before, after, strict=True):
                old, new = json.loads(old_line), json.loads(new_line)
                assert old["request"] == new["request"]
                keys[old["key"]] = new["key"]
        replay = tmp_path / "replay.jsonl"
        with (folder / f"{stem}.batch_output.jsonl").open() as src, replay.open("w") as dst:
            for line in src:
                row = json.loads(line)
                row["key"] = keys[row["key"]]
                dst.write(json.dumps(row) + "\n")
        results, errors = grader.parse_batch_output(trajectories, replay, manifest)
        assert not errors
        assert len(results) == len(grades) == 525
        for result in results:
            saved = grades[result.trace_id]
            assert result.score == saved.score
            assert result.length_adjusted_score == saved.length_adjusted_score
