import json
from pathlib import Path

import numpy as np
import pytest

from reporting import healthbench as hb
from reporting import healthbench_plan as plan


def test_signed_scoring_and_aggregate_clipping():
    assert hb.score([5, -10], [True, True], 2500) == (-1, -1.0147)
    x = np.array([[-1.0, -1.0], [1.0, 1.0]])
    assert np.all(hb.interval(x)[:, 0] == 0)
    assert np.all(hb.interval(x, x) == 0)
    assert hb.price([1000000, 2000000, 1500000], [0.75, 3.75]) == 8.25


def test_duplicate_and_gate_checks():
    with pytest.raises(ValueError, match="duplicate"):
        hb.unique([{"id": "x"}, {"id": "x"}], "id")
    x = np.array([False, True])
    assert plan.kappa(x, x) == 1
    assert plan.kappa(x, ~x) == -1
    assert np.isnan(plan.kappa(x[:1], x[:1]))


@pytest.mark.skipif(
    not (hb.ROOT / f"phase2-hb-medium__{hb.DS}.jsonl").exists(),
    reason="Requires private HealthBench evidence",
)
def test_saved_evidence_and_mock_calibration(tmp_path, monkeypatch, capsys):
    tasks, models = hb.inputs()
    runs = hb.history(tasks, models)
    full = [r for (m, _), d in runs.items() if m != hb.ERGO for r in d.values()]
    assert len(full) == 3675
    assert sum(len(r["met"]) for r in full) == 7909
    assert sum(r["status"] != "ok" for r in full) == 18
    assert sum(r["refusal"] for r in full) == 18
    assert sum(r["status"] == "budget" for r in runs[hb.ERGO, "medium"].values()) == 5
    hb.report(runs, models)
    tables = capsys.readouterr().out.strip()
    assert tables in Path("reports/healthbench_professional.md").read_text()
    plan.plan(models)
    keys = plan.sample(tasks, runs)
    assert len(set(keys)) == 50
    records = plan.selected(keys)
    grader = plan.HealthBenchGrader(dataset_path=hb.DATA, judge_model=plan.REFERENCE)
    monkeypatch.setattr(plan, "PILOT", tmp_path)
    count, path = grader.prepare_batch(records, tmp_path / "reference.jsonl")
    assert count == 321
    output = tmp_path / "mock.jsonl"
    with output.open("w") as f:
        for cid, meta in json.loads(path.read_text()).items():
            model = meta["model_id"]
            met = runs[model, plan.PRIMARY[model]][meta["task_id"]]["met"][meta["rubric_index"]]
            body = dict(
                model=plan.REFERENCE,
                status="completed",
                usage=dict(input_tokens=2, output_tokens=1),
                output_text=json.dumps(dict(explanation="mock", criteria_met=met)),
            )
            f.write(
                json.dumps(dict(custom_id=cid, response=dict(status_code=200, body=body))) + "\n"
            )
    plan.compare(grader, records, keys, runs, output)
    assert "Calibration gate PASS" in capsys.readouterr().out
    output.write_text("")
    with pytest.raises(ValueError, match="coverage"):
        plan.compare(grader, records, keys, runs, output)
