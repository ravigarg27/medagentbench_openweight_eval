import json
from collections import Counter

import pytest

from healthcare_ai_eval.medcalc import DATA, QUOTAS, answer_case, correct, load, pilot
from healthcare_ai_eval.medcalc_report import interval, validated
from healthcare_ai_eval.medcalc_study import ROOT, ablation, jobs


def reference(cid, gold, low="", high=""):
    return {
        "Calculator ID": str(cid),
        "Ground Truth Answer": gold,
        "Lower Limit": low,
        "Upper Limit": high,
        "Patient Note": "example",
        "Question": "question",
        "Row Number": "1",
    }


def test_scoring():
    r = reference(24, "-10", "-10.5", "-9.5")
    assert correct(r, "-9.5 mg") and correct(r, "-10.5")
    assert not correct(r, "-9.49999")
    assert correct(reference(2, "12", "11.9", "12.1"), "12 mL/min/1.73 m²")
    assert correct(reference(8, "0.25", "0.24", "0.26"), "25%")
    assert correct(reference(4, "2"), "2.5")
    assert not correct(reference(4, "3"), "2.5")
    assert correct(reference(4, "2"), "2 out of 4")
    assert correct(reference(4, "2"), "1, 3")
    assert correct(reference(13, "03/01/2020"), "3/1/2020")
    assert not correct(reference(68, "03/01/2020"), "2/30/2020")
    assert correct(reference(69, "('4 weeks', '1 day')"), "(4,1)")
    assert not correct(reference(4, "2"), "str(1+1)")


def test_isolation():
    row = reference(4, "PRIVATE")
    row["Relevant Entities"] = row["Ground Truth Explanation"] = row["Lower Limit"] = "SECRET"

    def stub(chat):
        assert "PRIVATE" not in json.dumps(chat) and "SECRET" not in json.dumps(chat)
        if len(chat) == 2:
            return '{"operation":"multiply","x":3,"y":4}'
        assert json.loads(chat[-1]["content"]) == {"result": 12}
        return '{"answer":"12"}'

    assert answer_case(row, False, stub) == ""
    assert answer_case(row, True, stub) == "12"
    assert answer_case(row, True, lambda _: '{"operation":"divide","x":3,"y":0}') == ""
    assert answer_case(row, True, lambda _: '{"operation":"add","x":1,"y":1}') == ""


def test_validation(tmp_path):
    p = tmp_path / "bad"
    p.write_text("wrong")
    with pytest.raises(ValueError):
        load(p)
    r = reference(4, "2")
    p.write_text('{"key":"1-direct","answer":"2","correct":true}\n' * 2)
    with pytest.raises(ValueError):
        validated(p, [(r, False)])
    assert interval([(r, 1), (r, 0)]) == "50.0% (50.0 to 50.0)"


@pytest.mark.skipif(not DATA.exists(), reason="ignored local test split")
def test_pinned_data():
    rows = load()
    assert len(rows) == len({r["Row Number"] for r in rows}) == 1100
    assert all(correct(r, r["Ground Truth Answer"]) for r in rows)
    chosen = pilot(rows)
    assert chosen == pilot(rows[::-1])
    assert Counter(r["Category"] for r in chosen) == QUOTAS
    assert len({r["Calculator ID"] for r in chosen}) == 25
    assert len({r["Patient Note"] for r in chosen + ablation(rows)}) == 125
    assert [len(jobs(rows, p)) for p in ("pilot", "direct", "ablation")] == [50, 1100, 100]


def test_against_upstream():
    """Only pass locally constructed trusted numbers to upstream's expression evaluator."""
    import ast
    import re
    import subprocess
    from pathlib import Path

    from healthcare_ai_eval.medcalc import DECIMAL, INTEGER

    repo = Path("external/MedCalc-Bench")
    if not repo.exists() or not DATA.exists():
        pytest.skip("optional pinned upstream checkout and CSV")
    rev = "20b10f9d66a8c3b0356ae3138533f5ec91666b6a"
    scope = {"re": re, "datetime": __import__("datetime").datetime}
    for file, func in [("run", "extract_answer"), ("evaluate", "check_correctness")]:
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{rev}:evaluation/{file}.py"]
        )
        module = ast.parse(source)
        module.body = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == func]
        exec(compile(module, file, "exec"), scope)
    checked = 0
    for r in load():
        cid = int(r["Calculator ID"])
        gold, low, high = (r[k] for k in ("Ground Truth Answer", "Lower Limit", "Upper Limit"))
        answers = [gold]
        if cid in DECIMAL:
            answers.extend(
                [
                    low,
                    high,
                    str(float(low) - 0.01),
                    str(float(high) + 0.01),
                    gold + " mL/min/1.73 m²",
                    "30%",
                ]
            )
        elif cid in INTEGER:
            answers.extend([str(float(gold) + 0.5), str(float(gold) - 0.5), gold + " out of 100"])
        for answer in answers:
            extracted, _ = scope["extract_answer"](json.dumps({"answer": answer}), cid)
            assert correct(r, answer) == scope["check_correctness"](extracted, gold, cid, high, low)
            checked += 1
    assert checked == 6260


def test_rate_limit_and_resume(tmp_path, monkeypatch):
    import httpx

    from healthcare_ai_eval import medcalc_study as study

    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setenv("STUDY_URL", "https://ai-gateway.vercel.sh/v1")
    monkeypatch.setenv("STUDY_KEY", "mock")
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "0.001"}),
            httpx.Response(
                200,
                json={
                    "usage": {"prompt_tokens": 5, "completion_tokens": 8},
                    "choices": [
                        {"message": {"content": '{"answer":"2"}'}, "finish_reason": "stop"}
                    ],
                },
            ),
        ]
    )
    monkeypatch.setattr(httpx.Client, "post", lambda *_args, **_kwargs: next(replies))
    model = {
        "provider": "vercel_ai_gateway",
        "id": "test",
        "base_url_env": "STUDY_URL",
        "api_key_env": "STUDY_KEY",
        "provider_route": "vercel/test",
        "decoding": {},
        "pricing": {"input_per_1m": 1, "output_per_1m": 2},
    }
    for _ in range(2):
        study.run(model, "direct", [(reference(4, "2"), False)], 1, False)
    records = study.read(tmp_path / "test-direct.jsonl")
    assert len(records) == 1 and records[0]["correct"]
    assert records[0]["usd"] == pytest.approx(0.000021)


@pytest.mark.parametrize("phase", ["pilot16k", "google16k"])
def test_medgemma_diagnostic(tmp_path, monkeypatch, phase):
    import httpx

    from healthcare_ai_eval import medcalc_study as study

    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setenv("STUDY_URL", "https://example.invalid/v1")
    monkeypatch.setenv("STUDY_KEY", "mock")

    def respond(client, url, json):
        assert json["max_completion_tokens"] == 16384
        if phase == "google16k":
            assert (json["temperature"], json["top_p"], json["top_k"], json["seed"]) == (
                1,
                0.95,
                64,
                553,
            )
        else:
            assert "top_k" not in json
        return httpx.Response(
            200,
            json={
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3000,
                    "completion_tokens_details": {"reasoning_tokens": 2990},
                },
                "choices": [
                    {
                        "message": {"content": '{"answer":"2"}', "reasoning": "private"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.Client, "post", respond)
    model = {
        "id": "medgemma-2-26b-moe",
        "provider": "self_hosted_vllm",
        "base_url_env": "STUDY_URL",
        "api_key_env": "STUDY_KEY",
        "provider_route": "local/medgemma-2-26b-moe",
        "decoding": {},
    }
    study.run(model, phase, [(reference(4, "2"), False)], 1, False)
    [record] = study.read(tmp_path / f"medgemma-2-26b-moe-{phase}.jsonl")
    assert record["correct"] and record["reasoning_tokens"] == 2990
    assert "private" not in json.dumps(record)
    assert not (tmp_path / "medgemma-2-26b-moe-pilot.jsonl").exists()


def test_full_sampled_checkpoint():
    from healthcare_ai_eval.medgemma_full import audit

    r = reference(4, "2")
    record = dict(
        visible='```json\n{"answer":"2"}\n```',
        fenced=True,
        correct=True,
        answer="2",
        limit=16384,
        calls=1,
        output=99,
        reasoning_tokens=78,
        sampling=dict(temperature=1, top_p=0.95, top_k=64, seed=553),
    )
    [(_, result)] = audit([(r, False)], {"1-direct": record})
    assert result["correct"] and not result["strict_valid"]
    record["answer"] = "3"
    with pytest.raises(ValueError):
        audit([(r, False)], {"1-direct": record})


def test_medcalc_cohort_uses_sampled_and_replays_turns(monkeypatch, tmp_path):
    from healthcare_ai_eval import medcalc_report as report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    row = reference(4, "2")
    raw = '```json\n{"answer":"2"}\n```'
    d = dict(
        key="1-direct",
        calls=1,
        visible=raw,
        answer="2",
        correct=True,
        limit=16384,
        sampling=dict(seed=553, temperature=1, top_p=0.95, top_k=64),
    )
    a = dict(d, key="1-assisted", calls=2, turns=['{"operation":"add","x":1,"y":1}', raw])
    for phase, record in (("google-full", d), ("ablation", a), ("direct", {"bad": True})):
        (tmp_path / f"{report.MED}-{phase}.jsonl").write_text(json.dumps(record) + "\n")
    plans = {"direct": [(row, False)], "ablation": [(row, True)]}
    result = report.cohort(report.MED, plans)
    assert result["direct"]["1-direct"]["correct"]
    assert not result["direct"]["1-direct"]["strict"]
    assert not result["ablation"]["1-assisted"]["strict"]
    assert report.transitions([(d, a)])["used_correct"] == 1
    a.update(answer="", correct=False)
    assert report.transitions([(d, a)])["invalid_after"] == 1
    (tmp_path / f"{report.MED}-ablation.jsonl").write_text(json.dumps(a) + "\n")
    with pytest.raises(ValueError, match="Replay mismatch"):
        report.cohort(report.MED, plans)


def test_paired_review_statistics():
    from reporting.medcalc_review import exact_p, holm

    assert exact_p(0, 0) == exact_p(2, 2) == 1
    assert exact_p(0, 3) == exact_p(3, 0) == 0.25
    assert exact_p(4, 2) == 0.6875
    assert holm({"a": 0.04, "b": 0.03, "c": 0.8}) == pytest.approx({"a": 0.09, "b": 0.09, "c": 0.8})
    assert holm({"a": 0.6, "b": 0.6}) == {"a": 1, "b": 1}


def test_public_medcalc_post():
    from reporting.medcalc_post import POST, SNAPSHOT, render

    data = json.loads(SNAPSHOT.read_text())
    assert "MedCalc" in render(data)
    assert POST.name == "index.html"
    assert all(set(x["errors"]) == set(data[0]["errors"]) for x in data)
    assert all(0 <= n <= 20 for x in data for n in x["errors"].values())
    assert sum(x["n"] + x["a"] for x in data) == 8400
    with pytest.raises(ValueError):
        render(data[:-1])
    data[0]["score"] -= 1
    with pytest.raises(ValueError):
        render(data)


@pytest.mark.skipif(
    not (ROOT / "ledger.jsonl").exists(), reason="private MedCalc checkpoints unavailable"
)
def test_public_snapshot_matches_local_runs():
    from reporting.medcalc import aggregate
    from reporting.medcalc_post import SNAPSHOT

    completed = [x for x in aggregate(load()) if x["n"] == 1100 and x["a"] == 100]
    assert json.loads(SNAPSHOT.read_text()) == completed


def test_alternative_calculations():
    from reporting.medcalc_errors import date, matches, reference_and_alternative

    assert reference_and_alternative(
        48, {"age": [50], "Heart Rate or Pulse": [99], "O₂ saturation percentage": [95]}
    ) == (1, 7)
    electrolytes = {"Sodium": [138], "Chloride": [104], "Bicarbonate": [8]}
    assert reference_and_alternative(63, electrolytes) == (14, -2)
    assert reference_and_alternative(66, dict(electrolytes, Albumin=[30, "g/L"])) == (16.5, 0.5)
    assert reference_and_alternative(
        13, {"Last menstrual date": "5/31/2023", "cycle length": 28}
    ) == (date("3/6/2024"), date("3/7/2024"))
    assert not matches(48, {}, "7 criteria", 7)
    assert not matches(63, {}, "14.01", 14)
    assert matches(46, reference(46, "5", "4.75", "5.25"), "5%", None)


def test_error_report_totals():
    from reporting.medcalc_post import HERE, SNAPSHOT

    audit = json.loads((HERE / "medcalc_errors.json").read_text())
    runs = json.loads(SNAPSHOT.read_text())
    counts = audit["models_correct"]
    assert sum(counts.values()) == 1100
    assert sum(int(k) * v for k, v in counts.items()) == sum(r["score"] for r in runs)
    assert audit["direct"]["wrong"] + audit["direct"]["invalid"] == sum(
        r["n"] - r["score"] for r in runs
    )
    assert sum(x["count"] for x in audit["qt"]) == 6
    assert (
        sum(
            x["count"]
            for x in audit["qt"]
            if not x["correct"] and x["followed"] and x["operation"] == "multiply"
        )
        == 4
    )


@pytest.mark.skipif(
    not (ROOT / "medgemma-2-26b-moe-ablation.jsonl").exists(),
    reason="private MedCalc checkpoints unavailable",
)
def test_local_error_audit():
    from reporting.medcalc_errors import analyze
    from reporting.medcalc_post import HERE

    assert analyze() == json.loads((HERE / "medcalc_errors.json").read_text())


def test_verified_comparison():
    from reporting.medcalc_verified import VERIFIED, compare

    if not VERIFIED.exists() or not (ROOT / "medgemma-2-26b-moe-google-full.jsonl").exists():
        pytest.skip("Verified split and private study checkpoints required")
    matched, changed, counts = compare()
    assert (matched, changed) == (977, 32)
    assert counts == {
        (False, True): 71,
        (True, False): 31,
        (True, True): 5244,
        (False, False): 1493,
    }
