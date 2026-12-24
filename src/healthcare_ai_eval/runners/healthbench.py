"""Live-ready HealthBench Professional runner (stateless API, 525 tasks).

Supports:
- Routing through Vercel AI Gateway (auto-attaching
  `providerOptions.gateway.zeroDataRetention = True`), Ollama Cloud, or local
  self-hosted vLLM using OpenAI-compatible chat completions.
- Exact `OPENAI_SYSTEM_MESSAGE_API` default matching `simple-evals`.
- Exponential-backoff retries on transient API errors and reusable HTTP client.
- Clean separation of reasoning tokens/text from visible `final_output`, plus
  recording input conversation turns so the offline HTML viewer shows prompts.
- Injectable `chat_fn` for 100% offline unit testing.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_ai_eval.healthbench_adapter import (
    OPENAI_SYSTEM_MESSAGE_API,
    load_healthbench_professional,
)
from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.schemas import TrajectoryRecord, TurnRecord
from healthcare_ai_eval.tracing import TraceSink

ChatResult = dict[str, Any]
ChatFn = Callable[[list[dict[str, str]], dict[str, Any]], ChatResult]
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def load_model_config(models_yaml: Path, model_id: str) -> dict[str, Any]:
    """Load a single model entry by `id` from `configs/models.yaml`."""
    import yaml

    data = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    for entry in data.get("models", []):
        if entry.get("id") == model_id:
            return dict(entry)
    available = ", ".join(m.get("id", "?") for m in data.get("models", []))
    raise KeyError(f"Model {model_id!r} not found in {models_yaml}. Available: {available}")


def strip_route_prefix(provider_route: str) -> str:
    """Convert `vercel/owner/model` or `ollama_cloud/model` to the upstream wire model ID."""
    for prefix in ("vercel/", "ollama_cloud/", "local/"):
        if provider_route.startswith(prefix):
            return provider_route[len(prefix) :]
    return provider_route


def build_extra_body(model_config: Mapping[str, Any]) -> dict[str, Any]:
    """Construct provider-specific `extra_body` options (e.g. Vercel per-request ZDR)."""
    extra: dict[str, Any] = {}
    if model_config.get("provider") == "vercel_ai_gateway":
        extra["providerOptions"] = {"gateway": {"zeroDataRetention": True}}
    return extra


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either an object attribute or a Mapping."""
    if obj is None:
        return default
    val = obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)
    return default if val is None else val


def _estimate_cost_usd(
    result: Mapping[str, Any],
    model_config: Mapping[str, Any],
    in_tokens: int,
    out_tokens: int,
) -> float:
    """Use gateway-reported cost if present, else compute from optional model_config pricing."""
    explicit = result.get("estimated_cost_usd")
    if explicit is not None:
        return float(explicit)
    pricing = model_config.get("pricing")
    if isinstance(pricing, Mapping):
        in_rate = float(pricing.get("input_per_1m", 0.0) or 0.0)
        out_rate = float(pricing.get("output_per_1m", 0.0) or 0.0)
        if in_rate or out_rate:
            return (in_tokens / 1_000_000.0) * in_rate + (out_tokens / 1_000_000.0) * out_rate
    return 0.0


def _extract_reasoning_text(message: Any) -> str | None:
    """Extract hidden reasoning text across OpenAI/OpenRouter/Ollama/vLLM response shapes."""
    extras = getattr(message, "model_extra", None) or {}
    reasoning = extras.get("reasoning") or extras.get("reasoning_content")
    if not reasoning and hasattr(message, "reasoning_content"):
        reasoning = message.reasoning_content
    reasoning_details = extras.get("reasoning_details")
    if not reasoning and isinstance(reasoning_details, list):
        parts: list[str] = []
        for detail in reasoning_details:
            if isinstance(detail, dict):
                text = detail.get("text") or detail.get("summary") or detail.get("content")
                if text:
                    parts.append(str(text))
            elif isinstance(detail, str):
                parts.append(detail)
        reasoning = "\n".join(parts) if parts else None
    return str(reasoning) if reasoning else None


class HealthBenchRunner(BaseBenchmarkRunner):
    """Adapter for `openai/healthbench-professional` (no Docker required)."""

    benchmark_name = "healthbench_professional"
    dua_restricted = False

    def __init__(
        self,
        runs_dir: Path,
        *,
        dataset_path: Path | None = None,
        model_config: Mapping[str, Any] | None = None,
        chat_fn: ChatFn | None = None,
        trace_sink: TraceSink | None = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 180.0,
    ) -> None:
        super().__init__(runs_dir=runs_dir, trace_sink=trace_sink)
        self.dataset_path = dataset_path
        self.model_config = dict(model_config) if model_config else {}
        self.chat_fn = chat_fn
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.backoff_multiplier = backoff_multiplier
        self.request_timeout = request_timeout
        self._tasks: dict[str, dict[str, Any]] = {}
        self._client: Any | None = None

    def load_tasks(self, *, limit: int | None = None) -> list[str]:
        """Load dataset tasks into memory and return ordered task IDs."""
        if self.dataset_path is None:
            raise ValueError("dataset_path must be set before calling load_tasks().")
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
        cfg_id = self.model_config.get("id")
        if cfg_id is not None and cfg_id != model_id:
            raise ValueError(
                f"model_id {model_id!r} does not match model_config['id'] {cfg_id!r}."
            )
        if self.model_config.get("enabled") is False:
            raise ValueError(f"Model {model_id!r} is disabled (enabled: false) in model_config.")
        if self.chat_fn is not None:
            return
        if not self.model_config:
            raise ValueError(
                f"model_config must be provided for live API calls (model {model_id!r})."
            )
        api_key_env = self.model_config.get("api_key_env")
        if api_key_env and not os.environ.get(str(api_key_env)):
            raise OSError(
                f"Missing required API key env var {api_key_env!r} for model {model_id!r}."
            )
        base_url_env = self.model_config.get("base_url_env")
        if not base_url_env or not os.environ.get(str(base_url_env)):
            raise OSError(
                f"Missing required base URL env var {base_url_env!r} for model {model_id!r}."
            )

    def reset_environment(self, task_id: str) -> None:
        # Stateless API benchmark: nothing to reset between tasks.
        return None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import openai

        api_key_env = self.model_config.get("api_key_env")
        api_key = os.environ.get(str(api_key_env)) if api_key_env else "local-unused"
        base_url_env = self.model_config.get("base_url_env")
        base_url = os.environ.get(str(base_url_env)) if base_url_env else None
        if not base_url:
            raise OSError(f"Missing base URL for {self.model_config.get('id')!r}.")

        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=self.request_timeout,
        )
        return self._client

    def _call_openai_compat(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
    ) -> ChatResult:
        import openai

        client = self._get_client()
        decoding = self.model_config.get("decoding") or {}
        kwargs: dict[str, Any] = {
            "model": request_meta["wire_model"],
            "messages": messages,
            "max_completion_tokens": decoding.get("max_output_tokens", 16384),
        }
        temperature = decoding.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = temperature
        reasoning_effort = request_meta.get("reasoning_effort")
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        extra_body = request_meta.get("extra_body")
        if extra_body:
            kwargs["extra_body"] = extra_body

        response = None
        choice = None
        msg = None
        latency_ms = 0.0
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - start) * 1000.0
                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise ValueError("API returned empty choices list.")
                choice = choices[0]
                msg = choice.message
                finish_reason = getattr(choice, "finish_reason", None)
                if msg.content is None or not msg.content.strip():
                    raise ValueError(
                        f"API returned empty content (finish_reason={finish_reason!r})."
                    )
                break
            except openai.APIStatusError as exc:
                if exc.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    wait = self.initial_backoff_seconds * (self.backoff_multiplier**attempt)
                    time.sleep(wait)
                    continue
                raise
            except (openai.APIConnectionError, openai.APITimeoutError, ValueError):
                if attempt < self.max_retries:
                    wait = self.initial_backoff_seconds * (self.backoff_multiplier**attempt)
                    time.sleep(wait)
                    continue
                raise

        assert response is not None and choice is not None and msg is not None
        usage = getattr(response, "usage", None)
        in_tok = int(_get_field(usage, "prompt_tokens", 0))
        out_tok = int(_get_field(usage, "completion_tokens", 0))
        details = _get_field(usage, "completion_tokens_details", None)
        reas_tok = int(_get_field(details, "reasoning_tokens", 0))
        usage_cost = _get_field(usage, "cost", None)
        if usage_cost is None:
            usage_extra = getattr(usage, "model_extra", None) or {}
            usage_cost = usage_extra.get("cost") or usage_extra.get("total_cost")

        out: ChatResult = {
            "content": msg.content,
            "reasoning_content": _extract_reasoning_text(msg),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "latency_ms": latency_ms,
        }
        if usage_cost is not None:
            out["estimated_cost_usd"] = float(usage_cost)
        return out

    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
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

        provider_route = str(self.model_config.get("provider_route") or model_id)
        decoding = dict(self.model_config.get("decoding") or {})
        request_meta = {
            "model_id": model_id,
            "provider": self.model_config.get("provider"),
            "wire_model": strip_route_prefix(provider_route),
            "reasoning_effort": decoding.get("reasoning_effort"),
            "extra_body": build_extra_body(self.model_config),
        }

        caller = self.chat_fn or self._call_openai_compat
        result = caller(messages, request_meta)

        raw_content = result.get("content")
        if raw_content is None:
            raise ValueError("Model returned None content.")
        content = str(raw_content)
        reasoning_content = result.get("reasoning_content")
        in_tok = int(result.get("input_tokens", 0))
        out_tok = int(result.get("output_tokens", 0))
        reas_tok = int(result.get("reasoning_tokens", 0))
        latency_ms = float(result.get("latency_ms", 0.0))
        estimated_cost_usd = _estimate_cost_usd(result, self.model_config, in_tok, out_tok)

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
            provider_route=provider_route,
            checkpoint_id=str(self.model_config.get("checkpoint_id") or model_id),
            serving_precision=str(self.model_config.get("precision") or "api"),
            decoding=decoding,
            turns=turns,
            final_output=content,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_reasoning_tokens=reas_tok,
            total_latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            dua_restricted=False,
        )
