"""Live-ready HealthBench Professional runner (stateless API, 525 tasks, sync & async).

Supports:
- Routing through Vercel AI Gateway (auto-attaching
  `providerOptions.gateway.zeroDataRetention = True`), Ollama Cloud, or local
  self-hosted vLLM/oMLX using OpenAI-compatible chat completions.
- Native `asyncio` + `AsyncOpenAI` + AIMD adaptive concurrency + optional streaming
  idle-chunk timeouts (`stream=True`, `idle_timeout=45.0`).
- Exact `OPENAI_SYSTEM_MESSAGE_API` default matching `simple-evals`.
- Clean separation of reasoning tokens/text from visible `final_output`, plus
  recording input conversation turns so the offline HTML viewer shows prompts.
- Injectable `chat_fn` / `async_chat_fn` for 100% offline unit testing.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_ai_eval.healthbench_adapter import (
    OPENAI_SYSTEM_MESSAGE_API,
    load_healthbench_professional,
)
from healthcare_ai_eval.llm_client import (
    RETRYABLE_STATUS_CODES,
    AdaptiveRateLimiter,
    AsyncChatFn,
    AsyncOpenAICompatChatClient,
    ChatFn,
    ChatResult,
    OpenAICompatChatClient,
    build_extra_body,
    build_request_meta,
    estimate_cost_usd,
    load_model_config,
    strip_route_prefix,
    validate_model_config_preflight,
)
from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.schemas import TrajectoryRecord, TurnRecord
from healthcare_ai_eval.tracing import TraceSink

__all__ = [
    "AsyncChatFn",
    "ChatFn",
    "ChatResult",
    "HealthBenchRunner",
    "RETRYABLE_STATUS_CODES",
    "build_extra_body",
    "load_model_config",
    "strip_route_prefix",
]


class HealthBenchRunner(BaseBenchmarkRunner):
    """Adapter for `openai/healthbench-professional` (no Docker required)."""

    benchmark_name = "healthbench_professional"
    dua_restricted = False
    allow_concurrent_tasks = True
    use_async_concurrency = True

    def __init__(
        self,
        runs_dir: Path,
        *,
        dataset_path: Path | None = None,
        model_config: Mapping[str, Any] | None = None,
        chat_fn: ChatFn | None = None,
        async_chat_fn: AsyncChatFn | None = None,
        trace_sink: TraceSink | None = None,
        budget_guard: Any | None = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 300.0,
        stream: bool = False,
        idle_timeout: float = 45.0,
    ) -> None:
        super().__init__(
            runs_dir=runs_dir, trace_sink=trace_sink, budget_guard=budget_guard
        )
        self.dataset_path = dataset_path
        self.chat_fn = chat_fn
        self.async_chat_fn = async_chat_fn
        self.stream = stream
        self.idle_timeout = idle_timeout
        self._tasks: dict[str, dict[str, Any]] = {}
        cfg_copy = dict(model_config) if model_config else {}
        self._compat_client = OpenAICompatChatClient(
            cfg_copy,
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
            backoff_multiplier=backoff_multiplier,
            request_timeout=request_timeout,
        )
        self._async_client = AsyncOpenAICompatChatClient(
            cfg_copy,
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
            backoff_multiplier=backoff_multiplier,
            request_timeout=request_timeout,
            stream=stream,
            idle_timeout=idle_timeout,
        )

    def close(self) -> None:
        self._compat_client.close()

    async def aclose(self) -> None:
        await self._async_client.aclose()

    @property
    def model_config(self) -> dict[str, Any]:
        return self._compat_client.model_config

    @model_config.setter
    def model_config(self, value: Mapping[str, Any]) -> None:
        cfg = dict(value)
        self._compat_client.model_config = cfg
        self._async_client.model_config = dict(cfg)

    @property
    def max_retries(self) -> int:
        return self._compat_client.max_retries

    @max_retries.setter
    def max_retries(self, value: int) -> None:
        self._compat_client.max_retries = value
        self._async_client.max_retries = value

    @property
    def request_timeout(self) -> float:
        return self._compat_client.request_timeout

    @request_timeout.setter
    def request_timeout(self, value: float) -> None:
        self._compat_client.request_timeout = value
        self._async_client.request_timeout = value

    @property
    def _client(self) -> Any | None:
        return self._compat_client._client

    @_client.setter
    def _client(self, value: Any | None) -> None:
        self._compat_client._client = value

    def load_tasks(self, *, limit: int | None = None) -> list[str]:
        """Load dataset tasks into memory and return ordered task IDs."""
        if self.dataset_path is None:
            raise ValueError("dataset_path must be set before calling load_tasks().")
        self.dataset_digest = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        self.prompt_template = OPENAI_SYSTEM_MESSAGE_API
        rows = load_healthbench_professional(self.dataset_path, limit=limit)
        self._tasks = {row["prompt_id"]: row for row in rows}
        return [row["prompt_id"] for row in rows]

    @property
    def tasks_by_id(self) -> dict[str, dict[str, Any]]:
        return self._tasks

    def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
        if not self._tasks and self.dataset_path is not None:
            self.load_tasks()
        if not self._tasks:
            raise ValueError("No HealthBench Professional tasks loaded.")
        validate_model_config_preflight(
            self.model_config,
            model_id=model_id,
            require_env=(self.chat_fn is None and self.async_chat_fn is None),
        )

    def reset_environment(self, task_id: str) -> None:
        # Stateless API benchmark: nothing to reset between tasks.
        return None

    def _get_client(self) -> Any:
        return self._compat_client.get_client()

    def _call_openai_compat(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
    ) -> ChatResult:
        return self._compat_client.call(messages, request_meta)

    def _prepare_task_inputs(
        self,
        *,
        task_id: str,
        model_id: str,
    ) -> tuple[dict[str, Any], list[dict[str, str]], Sequence[dict[str, str]], str, dict[str, Any]]:
        row = self._tasks[task_id]
        raw_messages: Sequence[dict[str, str]] = row["prompt"]
        messages: list[dict[str, str]] = []
        if not raw_messages or raw_messages[0].get("role") != "system":
            messages.append({"role": "system", "content": OPENAI_SYSTEM_MESSAGE_API})
        messages.extend(dict(m) for m in raw_messages)

        system_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        system_prompt_hash = hashlib.sha256(system_text.encode("utf-8")).hexdigest()
        request_meta = build_request_meta(self.model_config, model_id)
        return row, messages, raw_messages, system_prompt_hash, request_meta

    def _build_trajectory_record(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int,
        row: Mapping[str, Any],
        raw_messages: Sequence[dict[str, str]],
        system_prompt_hash: str,
        request_meta: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> TrajectoryRecord:
        raw_content = result.get("content")
        if raw_content is None:
            raise ValueError("Model returned None content.")
        content = str(raw_content)
        reasoning_content = result.get("reasoning_content")
        in_tok = int(result.get("input_tokens", 0))
        out_tok = int(result.get("output_tokens", 0))
        reas_tok = int(result.get("reasoning_tokens", 0))
        latency_ms = float(result.get("latency_ms", 0.0))
        estimated_cost_usd = estimate_cost_usd(result, self.model_config, in_tok, out_tok)

        specialty = next(
            (
                t.split(":", 1)[1]
                for t in row.get("example_tags", [])
                if t.startswith("specialty:")
            ),
            None,
        )

        # Preserve input clinician conversation so offline HTML traces show both prompt & reply.
        turns: list[TurnRecord] = [
            TurnRecord(
                turn_index=idx,
                role=str(m.get("role", "user")),
                content=str(m.get("content", "")),
            )
            for idx, m in enumerate(raw_messages)
        ]
        turns.append(
            TurnRecord(
                turn_index=len(turns),
                role="assistant",
                content=content,
                reasoning_content=reasoning_content,
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=reas_tok,
                latency_ms=latency_ms,
            )
        )
        return TrajectoryRecord(
            run_id=run_id,
            benchmark=self.benchmark_name,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
            specialty=specialty,
            system_prompt_hash=system_prompt_hash,
            provider_route=request_meta["provider_route"],
            checkpoint_id=str(self.model_config.get("checkpoint_id") or model_id),
            serving_precision=str(self.model_config.get("precision") or "api"),
            decoding=request_meta["decoding"],
            turns=turns,
            final_output=content,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_reasoning_tokens=reas_tok,
            total_latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            dua_restricted=False,
        )

    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
        row, messages, raw_messages, system_prompt_hash, request_meta = (
            self._prepare_task_inputs(task_id=task_id, model_id=model_id)
        )
        caller = self.chat_fn or self._call_openai_compat
        result = caller(messages, request_meta)
        return self._build_trajectory_record(
            run_id=run_id,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
            row=row,
            raw_messages=raw_messages,
            system_prompt_hash=system_prompt_hash,
            request_meta=request_meta,
            result=result,
        )

    async def run_task_async(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> TrajectoryRecord:
        row, messages, raw_messages, system_prompt_hash, request_meta = (
            self._prepare_task_inputs(task_id=task_id, model_id=model_id)
        )
        if self.async_chat_fn is not None:
            if rate_limiter is not None:
                async with rate_limiter.acquire():
                    result = await self.async_chat_fn(messages, request_meta)
                await rate_limiter.on_success()
            else:
                result = await self.async_chat_fn(messages, request_meta)
        elif self.chat_fn is not None:
            if rate_limiter is not None:
                async with rate_limiter.acquire():
                    result = await asyncio.to_thread(self.chat_fn, messages, request_meta)
                await rate_limiter.on_success()
            else:
                result = await asyncio.to_thread(self.chat_fn, messages, request_meta)
        else:
            result = await self._async_client.call(
                messages, request_meta, rate_limiter=rate_limiter
            )
        return self._build_trajectory_record(
            run_id=run_id,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
            row=row,
            raw_messages=raw_messages,
            system_prompt_hash=system_prompt_hash,
            request_meta=request_meta,
            result=result,
        )
