"""Independent statistical, accounting and publication checks for the frozen study."""

import json

import pytest
from scipy.stats import binomtest

from healthcare_ai_eval.metrics import mcnemar_counts, wilson_ci
from healthcare_ai_eval.pricing import estimate_cost_usd
from reporting.check_publication import violation
from reporting.generate import ROOT, Study, paired_p

STUDY = Study.model_validate_json((ROOT / "reporting/results.json").read_bytes())
FROZEN = ROOT / "data/baseline-f3ba71d/runs/medagentbench"


def test_wilson_against_scipy():
    for n in range(301):
        ci = binomtest(n, 300).proportion_ci(method="wilson")
        assert wilson_ci(n, 300) == pytest.approx(tuple(ci), abs=1e-12)


def test_exact_paired_comparisons():
    for a, b, discordant in [
        ("neon", "kimi", STUDY.discordant_kimi),
        ("neon", "inkling", STUDY.discordant_inkling),
        ("gemmaThink", "gemmaOff", STUDY.discordant_gemma),
    ]:
        left, right = STUDY.models[a], STUDY.models[b]
        wins = (discordant + sum(left.strict) - sum(right.strict)) // 2
        expected = binomtest(wins, discordant).pvalue
        assert paired_p(left, right, discordant) == f"{expected:.3f}"
        assert mcnemar_counts(wins, discordant - wins)["exact_p_value"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        paired_p(STUDY.models["neon"], STUDY.models["kimi"], 3)


@pytest.mark.parametrize("key", STUDY.models)
def test_historical_api_estimates(key):
    run = STUDY.models[key]
    if key == "medgemma2":
        assert run.cost0 == run.cost80 == 0.99
        return
    cfg = {
        "pricing": {
            "input_per_1m": run.rateIn,
            "cached_input_per_1m": run.rateCached,
            "output_per_1m": run.rateOut,
        }
    }
    for share, total in [(0, run.cost0), (0.8, run.cost80)]:
        usage = {"cached_input_tokens": round(share * run.inTok)}
        assert round(estimate_cost_usd(usage, cfg, run.inTok, run.outTok), 2) == total
    with pytest.raises(ValueError, match="cost"):
        run.model_copy(update={"cost80": run.cost80 + 0.01}).chart(key)


@pytest.mark.skipif(not FROZEN.exists(), reason="Private trajectory snapshot unavailable")
def test_turn_accounting_and_matched_strict_grades():
    passed = {}
    tasks = None
    for key, model in STUDY.models.items():
        prefix = {
            "gemmaOff": "gemma",
            "gemmaThink": "gemma",
            "medgemma2": "medgemma",
            "neon": "gemini",
        }.get(key, key)
        run = {"gemmaThink": "phase2-mab-think", "medgemma2": "phase2-mab-modal-bf16"}.get(
            key, "phase2-mab"
        )
        (path,) = FROZEN.glob(f"{run}__{prefix}-*.grades.jsonl")
        with path.open() as f:
            grades = {g["task_id"]: g for g in map(json.loads, f)}
        if tasks is None:
            tasks = set(grades)
        assert tasks == grades.keys() and len(tasks) == 300
        passed[key] = {task for task, g in grades.items() if g["passed"]}
        assert len(passed[key]) == sum(model.strict)
        seen = set()
        totals = dict.fromkeys(
            ["input_tokens", "output_tokens", "reasoning_tokens", "latency_ms"], 0
        )
        with path.with_name(path.name.replace(".grades.jsonl", ".jsonl")).open() as f:
            for row in map(json.loads, f):
                task = row["task_id"]
                assert task not in seen and row["trace_id"] == grades[task]["trace_id"]
                seen.add(task)
                for field in totals:
                    value = sum(t[field] or 0 for t in row["turns"])
                    assert value == pytest.approx(row["total_" + field])
                    totals[field] += value
        assert seen == tasks
        assert totals["input_tokens"] == model.inTok
        assert totals["output_tokens"] == model.outTok
        assert round(totals["reasoning_tokens"] / 300) == model.reasTok
        assert round(totals["latency_ms"] / 300000, 1) == model.lat
    assert len(passed["neon"] ^ passed["kimi"]) == STUDY.discordant_kimi
    assert len(passed["neon"] ^ passed["inkling"]) == STUDY.discordant_inkling
    assert len(passed["gemmaOff"] ^ passed["gemmaThink"]) == STUDY.discordant_gemma


@pytest.mark.parametrize(
    "name",
    [
        "runs/raw.md",
        "docs/private-notes.md",
        "data/file.csv",
        ".env.local",
        "traces/a.html",
        "export.jsonl",
        "configs/litellm_config.yaml",
    ],
)
def test_private_paths(name):
    assert violation(name, b"")


def test_publication_content():
    for value in [
        b'{"resourceType":"Patient"}',
        b'{"final_output":"example"}',
        b"API_KEY=" + b"x" * 32,
        b"S" + b"0" * 7,
    ]:
        assert violation("article.html", value)
    assert violation("examples.csv", b"date,patient_id,final_output")
    assert violation(".env.example", b"API_KEY=\nOTHER_VARIABLE_WITH_LONG_NAME=") is None
