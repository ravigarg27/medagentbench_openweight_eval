"""Official-verbatim MedAgentBench runner (read-only HAPI FHIR, 300 tasks, 0 LLM judge).

Matches `external/MedAgentBench/src/server/tasks/medagentbench/__init__.py`:
- Verbatim `MEDAGENTBENCH_PROMPT` with 9 FHIR endpoints (`funcs_v1.json`).
- Multi-turn text-parsed `GET` / `POST` / `FINISH([...])` loop (`max_round = 8`).
- Strips ```tool_code and ``` fences verbatim.
- `POST` requests are JSON-validated and mocked in Python (HAPI FHIR stays read-only).
- Supports injectable `chat_fn` and `fhir_get_fn` for 100% offline unit testing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from healthcare_ai_eval.llm_client import (
    AdaptiveRateLimiter,
    AsyncChatFn,
    AsyncOpenAICompatChatClient,
    ChatFn,
    ChatResult,
    OpenAICompatChatClient,
    build_request_meta,
    estimate_cost_usd,
    validate_model_config_preflight,
)
from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.schemas import ToolCallRecord, TrajectoryRecord, TurnRecord
from healthcare_ai_eval.tracing import TraceSink

FhirGetResult = dict[str, Any]
FhirGetFn = Callable[[str], FhirGetResult]
AsyncFhirGetFn = Callable[[str], Awaitable[FhirGetResult]]

# Verbatim prompt from external/MedAgentBench/src/server/tasks/medagentbench/__init__.py
MEDAGENTBENCH_PROMPT = """You are an expert in using FHIR functions to assist medical professionals. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.

1. If you decide to invoke a GET function, you MUST put it in the format of
GET url?param_name1=param_value1&param_name2=param_value2...

2. If you decide to invoke a POST function, you MUST put it in the format of
POST url
[your payload data in JSON format]

3. If you have got answers for all the questions and finished all the requested tasks, you MUST call to finish the conversation in the format of (make sure the list is JSON loadable.)
FINISH([answer1, answer2, ...])

Your response must be in the format of one of the three cases, and you can call only one function each time. You SHOULD NOT include any other text in the response.

Here is a list of functions in JSON format that you can invoke. Note that you should use {api_base} as the api_base.
{functions}

Context: {context}
Question: {question}"""

DEFAULT_MEDAGENTBENCH_DATA = Path("external/MedAgentBench/data/medagentbench/test_data_v2.json")
DEFAULT_MEDAGENTBENCH_FUNCS = Path("external/MedAgentBench/data/medagentbench/funcs_v1.json")
DEFAULT_FHIR_API_BASE = "http://localhost:8080/fhir/"
_MEDAGENTBENCH_PROMPT_HASH = hashlib.sha256(
    MEDAGENTBENCH_PROMPT.encode("utf-8")
).hexdigest()

_FHIR_HTTP_CLIENT: Any | None = None
_FHIR_HTTP_LOCK = threading.Lock()


def _get_fhir_http_client() -> Any:
    """Return a thread-safe persistent pooled `httpx.Client` for HAPI FHIR GET calls."""
    global _FHIR_HTTP_CLIENT
    if _FHIR_HTTP_CLIENT is not None and not getattr(_FHIR_HTTP_CLIENT, "is_closed", False):
        return _FHIR_HTTP_CLIENT
    with _FHIR_HTTP_LOCK:
        if _FHIR_HTTP_CLIENT is not None and not getattr(
            _FHIR_HTTP_CLIENT, "is_closed", False
        ):
            return _FHIR_HTTP_CLIENT
        import httpx

        _FHIR_HTTP_CLIENT = httpx.Client(
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        return _FHIR_HTTP_CLIENT


def close_fhir_http_client() -> None:
    """Close the shared HAPI FHIR HTTP connection pool if open."""
    global _FHIR_HTTP_CLIENT
    with _FHIR_HTTP_LOCK:
        client = _FHIR_HTTP_CLIENT
        _FHIR_HTTP_CLIENT = None
    if client is not None and hasattr(client, "close"):
        try:
            client.close()
        except Exception:
            pass


def normalize_fhir_api_base(url: str) -> str:
    """Ensure MedAgentBench `fhir_api_base` ends with a trailing slash."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("fhir_api_base must be non-empty.")
    return cleaned.rstrip("/") + "/"


class FhirServerUnreachableError(ConnectionError):
    """Raised when the local HAPI FHIR server stops responding mid-run."""

    abort_run = True


def send_fhir_get_request(
    url: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 30.0,
) -> FhirGetResult:
    """Send an HTTP GET request matching `external/MedAgentBench/.../utils.py`.

    Returns `{"error": ..., "connection_error": True}` on transport/connection failures
    so callers can distinguish a downed FHIR container from model-induced HTTP 4xx errors.
    """
    try:
        import httpx

        client = _get_fhir_http_client()
        try:
            resp = client.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
        except httpx.TransportError as exc:
            return {"error": str(exc), "connection_error": True}
        content_type = resp.headers.get("Content-Type", "")
        # Preserve upstream `utils.py` exact check: HAPI FHIR returns
        # `application/fhir+json;charset=utf-8` so `data` stays raw JSON text
        # (which upstream `refsol.py` passes directly to `json.loads(...)`).
        return {
            "status_code": resp.status_code,
            "data": resp.json() if content_type == "application/json" else resp.text,
        }
    except ImportError:
        try:
            full_url = url
            if params:
                sep = "&" if "?" in full_url else "?"
                full_url = f"{full_url}{sep}{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(
                full_url,
                headers=dict(headers) if headers else {},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                body = resp.read().decode("utf-8")
                content_type = resp.headers.get("Content-Type", "")
                return {
                    "status_code": status,
                    "data": json.loads(body) if content_type == "application/json" else body,
                }
        except urllib.error.HTTPError as exc:
            return {"error": str(exc)}
        except (urllib.error.URLError, ConnectionError) as exc:
            return {"error": str(exc), "connection_error": True}
        except Exception as exc:
            return {"error": str(exc)}
    except Exception as exc:
        return {"error": str(exc)}


def verify_fhir_server(
    fhir_api_base: str,
    *,
    fhir_get_fn: FhirGetFn | None = None,
    timeout: float = 10.0,
) -> bool:
    """Return True if `{fhir_api_base}metadata` responds with HTTP 200."""
    base = normalize_fhir_api_base(fhir_api_base)
    getter = fhir_get_fn or (lambda u: send_fhir_get_request(u, timeout=timeout))
    res = getter(f"{base}metadata")
    return res.get("status_code") == 200


async def async_send_fhir_get_request(
    url: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    *,
    timeout: float = 30.0,
    client: Any | None = None,
) -> FhirGetResult:
    """Async counterpart to `send_fhir_get_request` using a pooled `httpx.AsyncClient`."""
    try:
        import httpx

        if client is not None:
            try:
                resp = await client.get(
                    url, params=params, headers=headers, timeout=timeout
                )
                resp.raise_for_status()
            except httpx.TransportError as exc:
                return {"error": str(exc), "connection_error": True}
        else:
            async with httpx.AsyncClient() as tmp_client:
                try:
                    resp = await tmp_client.get(
                        url, params=params, headers=headers, timeout=timeout
                    )
                    resp.raise_for_status()
                except httpx.TransportError as exc:
                    return {"error": str(exc), "connection_error": True}
        content_type = resp.headers.get("Content-Type", "")
        return {
            "status_code": resp.status_code,
            "data": resp.json() if content_type == "application/json" else resp.text,
        }
    except ImportError:
        return await asyncio.to_thread(
            send_fhir_get_request, url, params, headers, timeout=timeout
        )
    except Exception as exc:
        return {"error": str(exc)}


def _parse_non_get_action(
    cleaned: str,
) -> tuple[list[ToolCallRecord], str | None, str, bool]:
    """Handle POST, FINISH(...), and INVALID_ACTION turns identically in sync & async paths."""
    if cleaned.startswith("POST"):
        lines = cleaned.split("\n")
        post_url = lines[0][4:].strip()
        raw_body = "\n".join(lines[1:])
        try:
            payload = json.loads(raw_body)
        except Exception as exc:
            return (
                [
                    ToolCallRecord(
                        name="POST",
                        arguments={"url": post_url, "raw_body": raw_body},
                        response_status="invalid_json",
                        error=str(exc),
                    )
                ],
                "Invalid POST request",
                "",
                False,
            )
        return (
            [
                ToolCallRecord(
                    name="POST",
                    arguments={"url": post_url, "payload": payload},
                    response_status="200_mocked",
                )
            ],
            (
                "POST request accepted and executed successfully. "
                "Please call FINISH if you have got answers for all the questions "
                "and finished all the requested tasks"
            ),
            "",
            False,
        )

    if cleaned.startswith("FINISH("):
        end_idx = cleaned.rfind(")")
        final_output = (
            cleaned[len("FINISH(") : end_idx]
            if end_idx >= len("FINISH(")
            else cleaned[len("FINISH(") :]
        )
        return (
            [
                ToolCallRecord(
                    name="FINISH",
                    arguments={"raw_result": final_output},
                    response_status="completed",
                )
            ],
            None,
            final_output,
            True,
        )

    return (
        [
            ToolCallRecord(
                name="INVALID_ACTION",
                arguments={"raw_content": cleaned[:500]},
                response_status="agent_invalid_action",
            )
        ],
        None,
        "",
        True,
    )


def load_medagentbench_tasks(
    data_path: Path,
    *,
    limit: int | None = None,
    stratified: bool = False,
) -> list[dict[str, Any]]:
    """Load `test_data_v2.json`, optionally taking a deterministic stratified slice."""
    if not data_path.is_file():
        raise FileNotFoundError(f"MedAgentBench dataset not found: {data_path}")
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if limit == 0:
            return []

    raw_tasks: list[dict[str, Any]] = json.loads(data_path.read_text(encoding="utf-8"))
    if limit is None or limit >= len(raw_tasks):
        return raw_tasks
    if not stratified:
        return raw_tasks[:limit]

    # Round-robin across task categories (task1..task10) for balanced smoke tests
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_order: list[str] = []
    for task in raw_tasks:
        cat = str(task["id"]).split("_", 1)[0]
        if cat not in by_category:
            category_order.append(cat)
        by_category[cat].append(task)

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for cat in category_order:
            bucket = by_category[cat]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def load_medagentbench_functions(func_path: Path) -> list[dict[str, Any]]:
    """Load the 9 FHIR endpoint definitions from `funcs_v1.json`."""
    if not func_path.is_file():
        raise FileNotFoundError(f"MedAgentBench function schema not found: {func_path}")
    return list(json.loads(func_path.read_text(encoding="utf-8")))


class MedAgentBenchRunner(BaseBenchmarkRunner):
    """Adapter for `stanfordmlgroup/MedAgentBench` (verbatim AgentBench text-command loop)."""

    benchmark_name = "medagentbench"
    dua_restricted = False
    # Verified in external/MedAgentBench: POST calls are mocked in Python so HAPI FHIR is
    # 100% read-only, making concurrent task execution safe and 6x-10x faster.
    allow_concurrent_tasks = True
    use_async_concurrency = True

    def __init__(
        self,
        runs_dir: Path,
        *,
        data_path: Path | None = None,
        func_path: Path | None = None,
        fhir_api_base: str | None = None,
        model_config: Mapping[str, Any] | None = None,
        chat_fn: ChatFn | None = None,
        async_chat_fn: AsyncChatFn | None = None,
        fhir_get_fn: FhirGetFn | None = None,
        async_fhir_get_fn: AsyncFhirGetFn | None = None,
        trace_sink: TraceSink | None = None,
        budget_guard: Any | None = None,
        max_rounds: int = 8,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 180.0,
        fhir_timeout: float = 30.0,
        stream: bool = False,
        idle_timeout: float = 45.0,
    ) -> None:
        if max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
        super().__init__(
            runs_dir=runs_dir, trace_sink=trace_sink, budget_guard=budget_guard
        )
        self.data_path = data_path
        self.func_path = func_path
        resolved_fhir = (
            fhir_api_base
            or os.environ.get("MEDAGENTBENCH_FHIR_URL")
            or DEFAULT_FHIR_API_BASE
        )
        self.fhir_api_base = normalize_fhir_api_base(resolved_fhir)
        self.chat_fn = chat_fn
        self.async_chat_fn = async_chat_fn
        self.fhir_get_fn = fhir_get_fn
        self.async_fhir_get_fn = async_fhir_get_fn
        self.max_rounds = max_rounds
        self.fhir_timeout = fhir_timeout
        self.stream = stream
        self.idle_timeout = idle_timeout
        self._tasks: dict[str, dict[str, Any]] = {}
        self._funcs: list[dict[str, Any]] = []
        self._funcs_json: str = "[]"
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
        self._async_fhir_client: Any | None = None
        self._async_fhir_loop: asyncio.AbstractEventLoop | None = None

    def close(self) -> None:
        self._compat_client.close()

    def _get_async_fhir_client(self) -> Any | None:
        try:
            import httpx
        except ImportError:
            return None
        loop = asyncio.get_running_loop()
        if (
            self._async_fhir_client is not None
            and not getattr(self._async_fhir_client, "is_closed", False)
            and self._async_fhir_loop is loop
        ):
            return self._async_fhir_client
        self._async_fhir_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        self._async_fhir_loop = loop
        return self._async_fhir_client

    async def aclose(self) -> None:
        await self._async_client.aclose()
        fhir_client = self._async_fhir_client
        self._async_fhir_client = None
        self._async_fhir_loop = None
        if fhir_client is not None and hasattr(fhir_client, "aclose"):
            try:
                await fhir_client.aclose()
            except Exception:
                pass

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
    def tasks_by_id(self) -> dict[str, dict[str, Any]]:
        return self._tasks

    def load_tasks(
        self,
        *,
        limit: int | None = None,
        stratified: bool = False,
    ) -> list[str]:
        """Load MedAgentBench tasks & function schemas into memory and return ordered task IDs."""
        if self.data_path is None:
            raise ValueError("data_path must be set before calling load_tasks().")
        if self.func_path is None:
            raise ValueError("func_path must be set before calling load_tasks().")
        tasks = load_medagentbench_tasks(self.data_path, limit=limit, stratified=stratified)
        self._funcs = load_medagentbench_functions(self.func_path)
        self._funcs_json = json.dumps(self._funcs)
        self._tasks = {str(task["id"]): task for task in tasks}
        return [str(task["id"]) for task in tasks]

    def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
        if not self._tasks and self.data_path is not None and self.func_path is not None:
            self.load_tasks()
        if not self._tasks:
            raise ValueError("No MedAgentBench tasks loaded.")
        if not self._funcs:
            raise ValueError("No MedAgentBench function schemas loaded.")
        validate_model_config_preflight(
            self.model_config,
            model_id=model_id,
            require_env=(self.chat_fn is None and self.async_chat_fn is None),
        )
        if (
            self.fhir_get_fn is None
            and self.async_fhir_get_fn is None
            and not verify_fhir_server(
                self.fhir_api_base, timeout=min(self.fhir_timeout, 10.0)
            )
        ):
            raise ConnectionError(
                f"MedAgentBench HAPI FHIR server unreachable at {self.fhir_api_base}metadata. "
                "Start the container (`docker compose -f infra/docker-compose.fhir.yml up -d "
                "medagentbench-fhir`) and verify port 8080."
            )

    def reset_environment(self, task_id: str) -> None:
        # Verified in external/MedAgentBench: POST requests are JSON-validated and mocked
        # in Python, so the HAPI FHIR server is 100% read-only during evaluation.
        return None

    def _call_openai_compat(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
    ) -> ChatResult:
        return self._compat_client.call(messages, request_meta)

    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
        case = self._tasks[task_id]
        funcs_json = (
            self._funcs_json
            if (self._funcs_json != "[]" or not self._funcs)
            else json.dumps(self._funcs)
        )
        prompt_text = MEDAGENTBENCH_PROMPT.format(
            api_base=self.fhir_api_base,
            functions=funcs_json,
            context=case["context"],
            question=case["instruction"],
        )
        prompt_hash = _MEDAGENTBENCH_PROMPT_HASH

        request_meta = build_request_meta(self.model_config, model_id)
        provider_route = request_meta["provider_route"]
        decoding = request_meta["decoding"]

        caller = self.chat_fn or self._call_openai_compat
        fhir_getter = self.fhir_get_fn or (
            lambda url: send_fhir_get_request(url, timeout=self.fhir_timeout)
        )

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt_text}]
        turns: list[TurnRecord] = [
            TurnRecord(turn_index=0, role="user", content=prompt_text)
        ]

        total_in = 0
        total_out = 0
        total_reas = 0
        total_latency = 0.0
        total_cost = 0.0
        final_output = ""
        task_error: str | None = None

        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds}")

        for _round_idx in range(self.max_rounds):
            try:
                result = caller(list(messages), request_meta)
                raw_content = result.get("content")
                if raw_content is None:
                    raise ValueError("Model returned None content.")
            except Exception as exc:
                task_error = f"{type(exc).__name__}: {exc}"
                final_output = ""
                break
            content = str(raw_content)
            reasoning_content = result.get("reasoning_content")
            in_tok = int(result.get("input_tokens", 0))
            out_tok = int(result.get("output_tokens", 0))
            reas_tok = int(result.get("reasoning_tokens", 0))
            latency_ms = float(result.get("latency_ms", 0.0))
            step_cost = estimate_cost_usd(result, self.model_config, in_tok, out_tok)

            total_in += in_tok
            total_out += out_tok
            total_reas += reas_tok
            total_latency += latency_ms
            total_cost += step_cost

            messages.append({"role": "assistant", "content": content})

            # Verbatim fence-stripping from external/MedAgentBench
            cleaned = (
                content.strip().replace("```tool_code", "").replace("```", "").strip()
            )
            tool_calls: list[ToolCallRecord] = []
            env_reply: str | None = None
            should_stop = False

            if cleaned.startswith("GET"):
                url = cleaned[3:].strip() + "&_format=json"
                t0 = time.perf_counter()
                get_res = fhir_getter(url)
                tool_ms = (time.perf_counter() - t0) * 1000.0
                if "data" in get_res:
                    payload_str = str(get_res["data"])
                    tool_calls.append(
                        ToolCallRecord(
                            name="GET",
                            arguments={"url": url},
                            response_status=str(get_res.get("status_code", 200)),
                            response_payload=payload_str,
                            latency_ms=tool_ms,
                        )
                    )
                    env_reply = (
                        f"Here is the response from the GET request:\n{get_res['data']}. "
                        "Please call FINISH if you have got answers for all the questions "
                        "and finished all the requested tasks"
                    )
                else:
                    err_str = str(get_res.get("error", "Unknown GET error"))
                    if get_res.get("connection_error") and not verify_fhir_server(
                        self.fhir_api_base,
                        fhir_get_fn=self.fhir_get_fn,
                        timeout=min(self.fhir_timeout, 10.0),
                    ):
                        raise FhirServerUnreachableError(
                            f"MedAgentBench HAPI FHIR server became unreachable mid-run "
                            f"at {self.fhir_api_base} during {task_id}: {err_str}. "
                            "Restart OrbStack/Docker (`docker compose -f "
                            "infra/docker-compose.fhir.yml up -d medagentbench-fhir`) "
                            "and re-run with --resume."
                        )
                    tool_calls.append(
                        ToolCallRecord(
                            name="GET",
                            arguments={"url": url},
                            response_status="error",
                            latency_ms=tool_ms,
                            error=err_str,
                        )
                    )
                    env_reply = f"Error in sending the GET request: {err_str}"

            else:
                tool_calls, env_reply, final_output, should_stop = (
                    _parse_non_get_action(cleaned)
                )

            turns.append(
                TurnRecord(
                    turn_index=len(turns),
                    role="assistant",
                    content=content,
                    reasoning_content=reasoning_content,
                    tool_calls=tool_calls,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    reasoning_tokens=reas_tok,
                    latency_ms=latency_ms,
                )
            )

            if should_stop:
                break

            if env_reply is not None:
                messages.append({"role": "user", "content": env_reply})
                turns.append(
                    TurnRecord(turn_index=len(turns), role="user", content=env_reply)
                )

        task_category = task_id.split("_", 1)[0]
        return TrajectoryRecord(
            run_id=run_id,
            benchmark=self.benchmark_name,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
            specialty=task_category,
            system_prompt_hash=prompt_hash,
            provider_route=provider_route,
            checkpoint_id=str(self.model_config.get("checkpoint_id") or model_id),
            serving_precision=str(self.model_config.get("precision") or "api"),
            decoding=decoding,
            turns=turns,
            final_output=final_output,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_reasoning_tokens=total_reas,
            total_latency_ms=total_latency,
            estimated_cost_usd=total_cost,
            error=task_error,
            dua_restricted=False,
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
        """Native async multi-turn FHIR + LLM execution loop with pooled async HTTP."""
        case = self._tasks[task_id]
        funcs_json = (
            self._funcs_json
            if (self._funcs_json != "[]" or not self._funcs)
            else json.dumps(self._funcs)
        )
        prompt_text = MEDAGENTBENCH_PROMPT.format(
            api_base=self.fhir_api_base,
            functions=funcs_json,
            context=case["context"],
            question=case["instruction"],
        )
        prompt_hash = _MEDAGENTBENCH_PROMPT_HASH
        request_meta = build_request_meta(self.model_config, model_id)
        provider_route = request_meta["provider_route"]
        decoding = request_meta["decoding"]

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt_text}]
        turns: list[TurnRecord] = [
            TurnRecord(turn_index=0, role="user", content=prompt_text)
        ]

        total_in = 0
        total_out = 0
        total_reas = 0
        total_latency = 0.0
        total_cost = 0.0
        final_output = ""
        task_error: str | None = None

        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds}")

        async def _call_model() -> ChatResult:
            if self.async_chat_fn is not None:
                if rate_limiter is not None:
                    async with rate_limiter.acquire():
                        res = await self.async_chat_fn(list(messages), request_meta)
                    await rate_limiter.on_success()
                    return res
                return await self.async_chat_fn(list(messages), request_meta)
            if self.chat_fn is not None:
                if rate_limiter is not None:
                    async with rate_limiter.acquire():
                        res = await asyncio.to_thread(
                            self.chat_fn, list(messages), request_meta
                        )
                    await rate_limiter.on_success()
                    return res
                return await asyncio.to_thread(
                    self.chat_fn, list(messages), request_meta
                )
            return await self._async_client.call(
                list(messages), request_meta, rate_limiter=rate_limiter
            )

        async def _call_fhir_get(url: str) -> FhirGetResult:
            if self.async_fhir_get_fn is not None:
                return await self.async_fhir_get_fn(url)
            if self.fhir_get_fn is not None:
                return await asyncio.to_thread(self.fhir_get_fn, url)
            return await async_send_fhir_get_request(
                url,
                timeout=self.fhir_timeout,
                client=self._get_async_fhir_client(),
            )

        for _round_idx in range(self.max_rounds):
            try:
                result = await _call_model()
                raw_content = result.get("content")
                if raw_content is None:
                    raise ValueError("Model returned None content.")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                task_error = f"{type(exc).__name__}: {exc}"
                final_output = ""
                break
            content = str(raw_content)
            reasoning_content = result.get("reasoning_content")
            in_tok = int(result.get("input_tokens", 0))
            out_tok = int(result.get("output_tokens", 0))
            reas_tok = int(result.get("reasoning_tokens", 0))
            latency_ms = float(result.get("latency_ms", 0.0))
            step_cost = estimate_cost_usd(result, self.model_config, in_tok, out_tok)

            total_in += in_tok
            total_out += out_tok
            total_reas += reas_tok
            total_latency += latency_ms
            total_cost += step_cost

            messages.append({"role": "assistant", "content": content})

            cleaned = (
                content.strip().replace("```tool_code", "").replace("```", "").strip()
            )
            tool_calls: list[ToolCallRecord] = []
            env_reply: str | None = None
            should_stop = False

            if cleaned.startswith("GET"):
                url = cleaned[3:].strip() + "&_format=json"
                t0 = time.perf_counter()
                get_res = await _call_fhir_get(url)
                tool_ms = (time.perf_counter() - t0) * 1000.0
                if "data" in get_res:
                    payload_str = str(get_res["data"])
                    tool_calls.append(
                        ToolCallRecord(
                            name="GET",
                            arguments={"url": url},
                            response_status=str(get_res.get("status_code", 200)),
                            response_payload=payload_str,
                            latency_ms=tool_ms,
                        )
                    )
                    env_reply = (
                        f"Here is the response from the GET request:\n{get_res['data']}. "
                        "Please call FINISH if you have got answers for all the questions "
                        "and finished all the requested tasks"
                    )
                else:
                    err_str = str(get_res.get("error", "Unknown GET error"))
                    if get_res.get("connection_error"):
                        meta_res = await _call_fhir_get(f"{self.fhir_api_base}metadata")
                        if meta_res.get("status_code") != 200:
                            raise FhirServerUnreachableError(
                                f"MedAgentBench HAPI FHIR server became unreachable mid-run "
                                f"at {self.fhir_api_base} during {task_id}: {err_str}. "
                                "Restart OrbStack/Docker (`docker compose -f "
                                "infra/docker-compose.fhir.yml up -d medagentbench-fhir`) "
                                "and re-run with --resume."
                            )
                    tool_calls.append(
                        ToolCallRecord(
                            name="GET",
                            arguments={"url": url},
                            response_status="error",
                            latency_ms=tool_ms,
                            error=err_str,
                        )
                    )
                    env_reply = f"Error in sending the GET request: {err_str}"
            else:
                tool_calls, env_reply, final_output, should_stop = (
                    _parse_non_get_action(cleaned)
                )

            turns.append(
                TurnRecord(
                    turn_index=len(turns),
                    role="assistant",
                    content=content,
                    reasoning_content=reasoning_content,
                    tool_calls=tool_calls,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    reasoning_tokens=reas_tok,
                    latency_ms=latency_ms,
                )
            )

            if should_stop:
                break

            if env_reply is not None:
                messages.append({"role": "user", "content": env_reply})
                turns.append(
                    TurnRecord(turn_index=len(turns), role="user", content=env_reply)
                )

        task_category = task_id.split("_", 1)[0]
        return TrajectoryRecord(
            run_id=run_id,
            benchmark=self.benchmark_name,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
            specialty=task_category,
            system_prompt_hash=prompt_hash,
            provider_route=provider_route,
            checkpoint_id=str(self.model_config.get("checkpoint_id") or model_id),
            serving_precision=str(self.model_config.get("precision") or "api"),
            decoding=decoding,
            turns=turns,
            final_output=final_output,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_reasoning_tokens=total_reas,
            total_latency_ms=total_latency,
            estimated_cost_usd=total_cost,
            error=task_error,
            dua_restricted=False,
        )
