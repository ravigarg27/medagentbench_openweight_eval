"""Offline regressions for experiment recovery, grading and provider failures."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from filelock import Timeout

from healthcare_ai_eval.cli import main
from healthcare_ai_eval.graders.healthbench import HealthBenchGrader, summarize_healthbench_grades
from healthcare_ai_eval.graders.medagentbench import MedAgentBenchGrader
from healthcare_ai_eval.llm_client import (
    AsyncOpenAICompatChatClient,
    BudgetLimitExceededError,
    VercelBudgetGuard,
)
from healthcare_ai_eval.runners.healthbench import HealthBenchRunner
from healthcare_ai_eval.runners.medagentbench import MedAgentBenchRunner
from healthcare_ai_eval.schemas import (
    ToolCallRecord,
    TrajectoryRecord,
    TurnRecord,
    checkpoint_lock,
    load_jsonl,
    recover_checkpoint_tail,
    write_jsonl,
)


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text(
        json.dumps(
            {
                "prompt_id": "case",
                "prompt": [{"role": "user", "content": "question"}],
                "rubrics": [{"criterion": "relevant", "points": 2}],
                "example_tags": [],
            }
        )
        + "\n"
    )
    return path


@pytest.fixture
def answer():
    return TrajectoryRecord("run", "healthbench_professional", "case", "m", final_output="yes")


@pytest.mark.parametrize("workers", [1, 2])
def test_resume_identity_and_torn_append(dataset, tmp_path, workers):
    chat = Mock(return_value={"content": "yes"})
    runner = HealthBenchRunner(
        runs_dir=tmp_path, dataset_path=dataset, chat_fn=chat, model_config={"id": "m"}
    )
    args = dict(run_id="run", task_ids=runner.load_tasks(), model_id="m", workers=workers)
    runner.run_matrix(**args)
    path = runner.checkpoint_path("run", "m")
    good = path.read_bytes()
    path.write_bytes(good + b'{"task_id": "\xc3')
    with pytest.warns(UserWarning, match="interrupted checkpoint"):
        runner.run_matrix(**args)
    assert path.read_bytes() == good
    assert chat.call_count == 1
    runner.model_config = {"id": "m", "decoding": {"temperature": 0.8}}
    with pytest.raises(ValueError, match="experiment settings"):
        runner.run_matrix(**args)
    runner.model_config = {"id": "m"}
    dataset.write_text(dataset.read_text().replace("question", "revision"))
    runner.load_tasks()
    with pytest.raises(ValueError, match="experiment settings"):
        runner.run_matrix(**args)
    assert path.read_bytes() == good


def test_recovery_preserves_complete_records_and_rejects_middle_corruption(answer, tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(answer.to_json())
    recover_checkpoint_tail(path)
    assert path.read_text().endswith("\n")
    path.write_text("broken\n" + path.read_text())
    recover_checkpoint_tail(path)
    with pytest.raises(json.JSONDecodeError):
        load_jsonl(path)
    with checkpoint_lock(path), pytest.raises(Timeout):
        with checkpoint_lock(path):
            pytest.fail("second writer acquired the lock")


@pytest.mark.parametrize("use_async", [False, True])
def test_regrade_changed_inputs(dataset, tmp_path, answer, use_async):
    path = tmp_path / "grades.jsonl"
    judge = Mock(return_value='{"criteria_met": true}')
    grader = HealthBenchGrader(dataset_path=dataset, judge_fn=judge)

    def grade(record):
        if use_async:
            return asyncio.run(grader.grade_many_async([record], output_path=path))[0]
        return grader.grade_many([record], output_path=path)[0]

    grade(replace(answer, error="timeout", final_output=""))
    assert grade(answer).passed
    assert grade(answer).passed
    assert judge.call_count == 1
    changed = replace(answer, final_output="new")
    grade(changed)
    grader.length_penalty_per_500_chars = 0
    assert grade(changed).length_adjusted_score == 1
    grader.dataset_by_id["case"]["rubrics"][0]["criterion"] = "new criterion"
    grade(changed)
    assert judge.call_count == 4
    with pytest.raises(ValueError, match="exactly one"):
        summarize_healthbench_grades([answer], [])


def test_missing_duplicate_and_stale_batch_leave_grades_intact(dataset, tmp_path, answer):
    source = tmp_path / "run.jsonl"
    write_jsonl(source, [answer])
    output = tmp_path / "output.jsonl"
    grades = tmp_path / "grades.jsonl"
    grades.write_text("preserved")
    args = [
        "grade",
        "--benchmark",
        answer.benchmark,
        "--dataset",
        str(dataset),
        "--input",
        str(source),
        "--output",
        str(grades),
    ]
    assert main([*args, "--batch-prepare"]) == 0
    request = json.loads(source.with_suffix(".batch.jsonl").read_text())
    line = (
        json.dumps(
            {
                "custom_id": request["custom_id"],
                "response": {"body": {"output_text": '{"criteria_met": true}'}},
            }
        )
        + "\n"
    )
    for data in ("", line * 2):
        output.write_text(data)
        assert main([*args, "--batch-output", str(output)]) == 1
        assert grades.read_text() == "preserved"
    output.write_text(line)
    write_jsonl(source, [replace(answer, final_output="changed")])
    assert main([*args, "--batch-output", str(output)]) == 1
    assert grades.read_text() == "preserved"
    assert main([*args, "--output", str(source)]) == 1
    assert load_jsonl(source)[0].final_output == "changed"


@pytest.mark.parametrize("workers", [1, 2])
def test_external_fhir_destinations_blocked_before_transport(tmp_path, workers):
    data = tmp_path / "tasks.json"
    data.write_text('[{"id":"task1_1","instruction":"q","context":"c"}]')
    funcs = tmp_path / "functions.json"
    funcs.write_text('[{"name":"GET"}]')
    getter = Mock(side_effect=AssertionError("unexpected request"))
    runner = MedAgentBenchRunner(
        runs_dir=tmp_path,
        data_path=data,
        func_path=funcs,
        model_config={"id": "m"},
        fhir_api_base="http://localhost:8080/fhir/",
        fhir_get_fn=getter,
        max_rounds=1,
        chat_fn=lambda *_: {"content": "GET http://localhost:8088/fhir/Patient?name=A"},
    )
    result = runner.run_matrix(
        run_id="run",
        task_ids=runner.load_tasks(),
        model_id="m",
        workers=workers,
    )[0]
    getter.assert_not_called()
    assert "outside" in result.turns[1].tool_calls[0].error


def test_reference_error_does_not_replace_existing_grades(tmp_path):
    path = tmp_path / "grades.jsonl"
    path.write_text("preserved")
    grader = MedAgentBenchGrader(
        tasks_by_id={"task1_1": {}}, grader_fn=Mock(side_effect=ConnectionError("offline"))
    )
    finish = ToolCallRecord("FINISH", {}, response_status="completed")
    record = TrajectoryRecord(
        "run",
        "medagentbench",
        "task1_1",
        "m",
        turns=[TurnRecord(0, "assistant", tool_calls=[finish])],
        final_output="[]",
    )
    with pytest.raises(RuntimeError, match="offline"):
        grader.grade_many([record], output_path=path)
    assert path.read_text() == "preserved"


def test_early_stream_eof_rejected():
    async def chunks():
        choice = SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content="partial"))
        yield SimpleNamespace(choices=[choice], usage=None)

    client = AsyncOpenAICompatChatClient({"id": "m"}, stream=True, max_retries=0)
    create = AsyncMock(return_value=chunks())
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    with pytest.raises(ValueError, match="finish reason"):
        asyncio.run(client.call([], {"wire_model": "m"}))


@pytest.mark.parametrize("used", [None, "invalid", "NaN", -1, 1])
def test_budget_guard_fails_closed(used):
    guard = VercelBudgetGuard(
        max_window_spend_usd=1, credits_fn=lambda: {"token_pass": {"window": {"used": used}}}
    )
    with pytest.raises(BudgetLimitExceededError):
        guard.check(force=True)


def test_terminal_batch_failure_returns_error(dataset, answer, tmp_path, monkeypatch):
    source = tmp_path / "run.jsonl"
    write_jsonl(source, [answer])
    monkeypatch.setattr(
        "healthcare_ai_eval.grading.collect_openai_batch",
        Mock(
            return_value={
                "batch_id": "job",
                "status": "failed",
                "total": 1,
                "completed": 0,
                "failed": 1,
                "downloaded": False,
            }
        ),
    )
    assert (
        main(
            [
                "grade",
                "--benchmark",
                answer.benchmark,
                "--dataset",
                str(dataset),
                "--input",
                str(source),
                "--batch-id",
                "job",
            ]
        )
        == 1
    )
    assert not source.with_suffix(".grades.jsonl").exists()


def test_transient_error_breaks_fatal_streak(dataset, tmp_path):
    dataset.write_text("".join(dataset.read_text().replace("case", key) for key in "abc"))
    chat = Mock(
        side_effect=[
            RuntimeError("Error code: 402"),
            RuntimeError("503 temporary"),
            RuntimeError("Error code: 402"),
        ]
    )
    runner = HealthBenchRunner(
        runs_dir=tmp_path, dataset_path=dataset, chat_fn=chat, model_config={"id": "m"}
    )
    results = runner.run_matrix(
        run_id="run", task_ids=runner.load_tasks(), model_id="m", max_consecutive_fatal_errors=2
    )
    assert len(results) == 3
    assert all(record.error for record in results)


@pytest.mark.parametrize("version,finish", [
    ("other", "STOP"), (None, "STOP"), ("gemini-4-hydrogen", "MAX_TOKENS"),
    ("gemini-4-hydrogen", None),
])
def test_google_batch_requires_judge_and_normal_stop(dataset, answer, tmp_path, version, finish):
    grader = HealthBenchGrader(dataset_path=dataset, judge_backend="google")
    batch = tmp_path / "batch.jsonl"
    _, manifest = grader.prepare_batch([answer], batch)
    output = tmp_path / "result.jsonl"
    grades = tmp_path / "grades.jsonl"
    grades.write_text("original")
    candidate = {"finishReason": finish,
                 "content": {"parts": [{"text": '{"criteria_met":true}'}]}}
    output.write_text(json.dumps({
        "key": json.loads(batch.read_text())["key"],
        "response": {"modelVersion": version, "candidates": [candidate]},
    }))
    results, errors = grader.parse_batch_output([answer], output, manifest, output_path=grades)
    assert errors and not results
    assert grades.read_text() == "original"


def test_google_batch_ambiguous_submission_is_not_repeated(tmp_path, monkeypatch):
    import httpx

    from healthcare_ai_eval.graders.healthbench import submit_google_batch

    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    batch = tmp_path / "batch.jsonl"
    batch.write_text("{}")
    request = httpx.Request("POST", "https://example.org")
    client = Mock()
    client.post.side_effect = [
        httpx.Response(200, headers={"x-goog-upload-url": "https://example.org"}, request=request),
        httpx.Response(200, json={"file": {"name": "files/example"}}, request=request),
        httpx.ReadTimeout("lost receipt"),
    ]
    from contextlib import nullcontext
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: nullcontext(client))
    with pytest.raises(httpx.ReadTimeout):
        submit_google_batch(batch, initial_backoff_seconds=0)
    assert client.post.call_count == 3
    client.delete.assert_not_called()
