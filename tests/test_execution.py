import asyncio
from contextvars import ContextVar
from unittest.mock import AsyncMock, patch

import pytest

from healthcare_ai_eval.cli import main
from healthcare_ai_eval.execution import run_sync
from healthcare_ai_eval.llm_client import EmptyLengthLimitError, request_with_retry


def test_sync_entry_inside_event_loop_closes_on_failure():
    events = []
    context = ContextVar("context")

    async def operation():
        assert context.get() == "outer"
        events.append(asyncio.get_running_loop())
        raise ValueError("operation failed")

    async def close():
        events.append(asyncio.get_running_loop())

    async def outer():
        context.set("outer")
        with pytest.raises(ValueError, match="operation failed"):
            run_sync(operation(), close=close)
        assert events[0] is not asyncio.get_running_loop()
        assert events[0] is events[1] and events[1].is_closed()

    asyncio.run(outer())


def test_shared_retry_budget_and_length_guard():
    async def check():
        call = AsyncMock(side_effect=[ValueError("transient"), "ok"])
        options = dict(limiter=None, max_retries=1, initial_backoff_seconds=0)
        assert await request_with_retry(call, **options) == "ok"
        assert call.await_count == 2
        call = AsyncMock(side_effect=EmptyLengthLimitError("length"))
        with pytest.raises(EmptyLengthLimitError):
            await request_with_retry(call, **options)
        call.assert_awaited_once()

    asyncio.run(check())


def test_protocol_model_and_cli_precedence(tmp_path):
    config = tmp_path / "configs"
    config.mkdir()
    (config / "models.yaml").write_text(
        "models: [{id: fake, decoding: {temperature: null, max_output_tokens: 70}}]"
    )
    protocol = config / "protocol.yaml"
    protocol.write_text(
        "smoke_test: {task_counts: {healthbench_professional: 7}}\n"
        "retry_policy: {max_retries: 0}\n"
        "decoding_defaults: {temperature: 0.5, max_output_tokens: 60,"
        " reasoning_effort_default: low}"
    )
    args = [
        "--root",
        str(tmp_path),
        "smoke-test",
        "--benchmark",
        "healthbench_professional",
        "--model",
        "fake",
        "--dry-run",
    ]
    with patch("healthcare_ai_eval.generation.HealthBenchRunner") as runner:
        assert main(args) == 0
        runner.return_value.load_tasks.assert_called_once_with(limit=7)
        assert runner.call_args.kwargs["max_retries"] == 0
        assert runner.call_args.kwargs["model_config"]["decoding"] == {
            "temperature": None,
            "max_output_tokens": 70,
            "reasoning_effort": "low",
        }
        assert main([*args, "--limit", "2", "--max-output-tokens", "80"]) == 0
        runner.return_value.load_tasks.assert_called_with(limit=2)
        assert runner.call_args.kwargs["model_config"]["decoding"]["max_output_tokens"] == 80
        protocol.write_text("retry_policy: {max_retries: -1}")
        assert main(args) == 1
        runner.return_value.run_matrix.assert_not_called()
