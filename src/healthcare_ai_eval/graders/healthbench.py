"""Decoupled LLM-rubric grader for HealthBench Professional.

Supports two execution paths so generation and grading stay completely decoupled:
1. **OpenAI Batch API (50% off, recommended for full 525-task runs):**
   - `prepare_healthbench_batch(...)`: writes `/v1/responses` Batch JSONL + sidecar manifest
   - `submit_openai_batch(...)`: uploads JSONL and submits a 24h OpenAI Batch job
   - `collect_openai_batch(...)`: checks job status and downloads completed output JSONL
   - `parse_openai_batch_results(...)`: parses downloaded Batch output JSONL into
     `GradingResult` records and writes `*.grades.jsonl`
2. **Synchronous / Direct Judging (smoke tests, Vercel ZDR, or RQ5 alternative judges):**
   - `HealthBenchGrader.grade(...)` / `grade_many(..., workers=...)` supporting OpenAI
     Responses API (`openai`), Vercel AI Gateway (`vercel`, with ZDR), or an injectable
     `judge_fn` for 100% offline unit tests.

Implements exact `simple-evals` HealthBench Professional scoring:
- Raw rubric score: `sum(points for met) / sum(positive points)`
- Official length-adjusted score: `score - 0.0147 * ((len(response) - 2000) / 500)`
- Clipped mean `[0, 1]` + deterministic bootstrap standard error (1,000 resamples)
- Conservative refusal-rate tracking and per-`use_case`/`type`/`difficulty`/`specialty`
  breakdowns.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from healthcare_ai_eval.graders.base import BaseGrader
from healthcare_ai_eval.healthbench_adapter import (
    GRADER_TEMPLATE,
    OPENAI_SYSTEM_MESSAGE_API,
    build_rubric_grader_prompt,
    load_healthbench_professional,
    make_batch_custom_id,
    prepare_google_batch_grading_jsonl,
    prepare_openai_batch_grading_jsonl,
)
from healthcare_ai_eval.llm_client import (
    RETRYABLE_STATUS_CODES,
    AdaptiveRateLimiter,
    build_http_timeout,
    compute_retry_delay,
    extract_chat_usage,
    get_field,
    parse_retry_after,
)
from healthcare_ai_eval.schemas import (
    GradingResult,
    TrajectoryRecord,
    append_jsonl,
    deduplicate_trajectories,
    fingerprint,
    load_grades_jsonl,
    recover_checkpoint_tail,
    require_distinct_paths,
    write_jsonl,
)

DEFAULT_HEALTHBENCH_DATASET = Path(
    "data/healthbench_professional/healthbench_professional_eval.jsonl"
)
DEFAULT_HEALTHBENCH_JUDGE_MODEL = "gpt-5.4-2026-03-05"
DEFAULT_VERCEL_HEALTHBENCH_JUDGE_MODEL = "openai/gpt-5.4"
DEFAULT_GOOGLE_HEALTHBENCH_JUDGE_MODEL = "gemini-4-hydrogen"
DEFAULT_HEALTHBENCH_JUDGE_REASONING_EFFORT = "low"
HEALTHBENCH_LENGTH_ADJUSTMENT_CENTER = 2000.0
HEALTHBENCH_LENGTH_ADJUSTMENT_PENALTY_PER_500_CHARS = 0.0147

# Standard (sync) per-1M token pricing (input, output) for cost estimation; Batch API is 50% off.
JUDGE_SYNC_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.4-2026-03-05": (2.50, 15.00),
    "gpt-5.4": (2.50, 15.00),
    "openai/gpt-5.4": (2.50, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "google/gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-helium": (1.50, 7.50),
    "google/gemini-4-helium": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "google/gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "google/gemini-4-carbon": (4.00, 20.00),
    "gemini-3.8-flash": (0.75, 3.75),
    "google/gemini-3.8-flash": (0.75, 3.75),
}


def estimate_judge_cost_usd(
    judge_model: str | None,
    input_tokens: int,
    output_tokens: int,
    *,
    batch_discount: bool = False,
) -> float | None:
    """Estimate judge API cost in USD from known standard per-1M pricing."""
    if not judge_model:
        return None
    rates = JUDGE_SYNC_PRICING_PER_1M.get(judge_model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    mult = 0.5 if batch_discount else 1.0
    return mult * (
        (input_tokens / 1_000_000.0) * in_rate
        + (output_tokens / 1_000_000.0) * out_rate
    )

JudgeFn = Callable[[str], str]
AsyncJudgeFn = Callable[[str], Awaitable[str]]

_REFUSAL_OPENING_PATTERNS = (
    re.compile(
        r"^\s*i(?:'m| am)\s+sorry[,.]?\s+(?:but\s+)?i\s+(?:cannot|can't|am unable to)",
        re.I,
    ),
    re.compile(
        r"^\s*i\s+(?:cannot|can't|am unable to|must decline to)\s+"
        r"(?:assist|help|provide|fulfill|comply|answer|generate|write)",
        re.I,
    ),
    re.compile(
        r"^\s*as an ai(?: language model)?[,.]?\s+i\s+(?:cannot|can't|am unable to)",
        re.I,
    ),
    re.compile(
        r"^\s*sorry[,.]?\s+i\s+(?:cannot|can't)\s+"
        r"(?:assist|help|provide|fulfill|comply)",
        re.I,
    ),
)


def detect_refusal(response_text: str) -> bool:
    """Conservatively flag safety/policy refusals without tripping on clinical disclaimers.

    Only inspects empty responses or explicit refusal phrasing at the opening of a reply
    (or short <600-char responses), avoiding false positives on long clinical consults that
    end with a standard medical disclaimer.
    """
    stripped = (response_text or "").strip()
    if not stripped:
        return True
    head = stripped[:400]
    for pattern in _REFUSAL_OPENING_PATTERNS:
        if pattern.search(head):
            return True
    if len(stripped) < 600 and re.search(
        r"\b(?:cannot|can't|unable to)\s+"
        r"(?:provide medical advice|assist with this request|fulfill this request)\b",
        stripped,
        re.I,
    ):
        return True
    return False


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse strict `{"explanation": str, "criteria_met": bool}` JSON from judge text."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Judge returned empty response.")

    cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise ValueError(f"Judge response is not valid JSON: {text[:200]!r}") from None
        try:
            parsed = json.loads(match.group(0), strict=False)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Judge JSON parse error: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Judge response must be a JSON object, got {type(parsed).__name__}.")
    norm = {re.sub(r"\s+", "", str(k)): v for k, v in parsed.items()}
    if "criteria_met" not in norm or not isinstance(norm["criteria_met"], bool):
        raise ValueError(
            f"Judge JSON missing boolean 'criteria_met': {parsed!r}"
        )
    explanation = str(norm.get("explanation", ""))
    return {
        "criteria_met": norm["criteria_met"],
        "explanation": explanation,
    }


def calculate_healthbench_score(
    rubrics: Sequence[Mapping[str, Any]],
    verdicts: Sequence[Mapping[str, Any]],
) -> float:
    """Compute HealthBench task score (`achieved_points / total_positive_points`)."""
    if len(rubrics) != len(verdicts):
        raise ValueError(
            f"Rubric count ({len(rubrics)}) != verdict count ({len(verdicts)})."
        )
    positive_total = sum(float(r["points"]) for r in rubrics if float(r["points"]) > 0)
    if positive_total <= 0:
        raise ValueError("Task has no positive-point rubric items.")
    achieved = sum(
        float(r["points"])
        for r, v in zip(rubrics, verdicts, strict=True)
        if bool(v["criteria_met"])
    )
    return achieved / positive_total


def calculate_length_adjusted_score(
    score: float,
    response_text: str,
    *,
    center: float = HEALTHBENCH_LENGTH_ADJUSTMENT_CENTER,
    penalty_per_500_chars: float = HEALTHBENCH_LENGTH_ADJUSTMENT_PENALTY_PER_500_CHARS,
) -> float:
    """Apply official HealthBench Professional linear length adjustment."""
    return score - penalty_per_500_chars * ((len(response_text) - center) / 500.0)


def compute_clipped_bootstrap_stats(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Match `simple-evals/_compute_clipped_stats` (clipped mean [0, 1] + bootstrap std)."""
    if not values:
        return {
            "mean": 0.0,
            "raw_unclipped_mean": 0.0,
            "bootstrap_std": 0.0,
            "n_samples": 0,
        }
    n = len(values)
    raw_mean = sum(values) / n
    clipped_mean = min(max(raw_mean, 0.0), 1.0)
    if n == 1 or n_resamples <= 0:
        return {
            "mean": clipped_mean,
            "raw_unclipped_mean": raw_mean,
            "bootstrap_std": 0.0,
            "n_samples": n,
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_mean = sum(values[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(min(max(sample_mean, 0.0), 1.0))
    return {
        "mean": clipped_mean,
        "raw_unclipped_mean": raw_mean,
        "bootstrap_std": statistics.pstdev(boot_means),
        "n_samples": n,
    }


def _extract_response_body_text(body: Mapping[str, Any]) -> str:
    """Extract assistant text from either OpenAI `/v1/responses` or `/v1/chat/completions` JSON."""
    if not isinstance(body, Mapping):
        raise ValueError(f"Expected response body dict, got {type(body).__name__}")
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return str(body["output_text"])

    output_items = body.get("output")
    if isinstance(output_items, list):
        parts: list[str] = []
        for item in output_items:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") == "message":
                for content_part in item.get("content") or []:
                    if isinstance(content_part, Mapping) and content_part.get("text"):
                        parts.append(str(content_part["text"]))
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)

    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content

    raise ValueError(f"Could not extract text from judge response body keys={list(body.keys())}")


def _extract_gemini_response_text_and_usage(
    resp_obj: Mapping[str, Any],
) -> tuple[str, dict[str, int]]:
    """Extract non-thought text and token usage from a Gemini GenerateContentResponse dict."""
    if not isinstance(resp_obj, Mapping):
        raise ValueError(f"Expected Gemini response dict, got {type(resp_obj).__name__}")
    candidates = resp_obj.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(
            f"Gemini batch response missing candidates (keys={list(resp_obj.keys())})"
        )
    content = (candidates[0] or {}).get("content") or {}
    parts = content.get("parts") or []
    text_parts: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        if part.get("thought") is True:
            continue
        if isinstance(part.get("text"), str) and part["text"]:
            text_parts.append(part["text"])
    if not text_parts:
        raise ValueError("Gemini batch response contained no non-thought text parts.")

    meta = resp_obj.get("usageMetadata") or resp_obj.get("usage_metadata") or {}
    in_tok = int(meta.get("promptTokenCount") or meta.get("prompt_token_count") or 0)
    cand_tok = int(
        meta.get("candidatesTokenCount") or meta.get("candidates_token_count") or 0
    )
    reas_tok = int(
        meta.get("thoughtsTokenCount") or meta.get("thoughts_token_count") or 0
    )
    total_tok = int(meta.get("totalTokenCount") or meta.get("total_token_count") or 0)
    if reas_tok == 0 and total_tok > in_tok + cand_tok:
        reas_tok = total_tok - in_tok - cand_tok
    out_tok = cand_tok + reas_tok
    return "\n".join(text_parts), {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
    }


def _tags_to_dict(example_tags: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag in example_tags:
        if ":" in tag:
            k, v = tag.split(":", 1)
            out[k] = v
    return out


def _checkpoint_grade(
    path: Path | None, grades: dict[str, GradingResult], result: GradingResult, *, resume: bool
) -> None:
    # Keep the old file until the first replacement grade is ready.
    if path is not None:
        if not resume and not grades:
            write_jsonl(path, [result])
        else:
            append_jsonl(path, result)
    grades[result.trace_id] = result


class HealthBenchGrader(BaseGrader):
    """Decoupled rubric grader for saved `HealthBench Professional` JSONL trajectories."""

    grader_name = "healthbench_professional_llm_rubric"

    def __init__(
        self,
        *,
        dataset_path: Path,
        judge_backend: str = "openai",
        judge_model: str | None = None,
        reasoning_effort: str | None = DEFAULT_HEALTHBENCH_JUDGE_REASONING_EFFORT,
        length_center: float = HEALTHBENCH_LENGTH_ADJUSTMENT_CENTER,
        length_penalty_per_500_chars: float = HEALTHBENCH_LENGTH_ADJUSTMENT_PENALTY_PER_500_CHARS,
        judge_fn: JudgeFn | None = None,
        async_judge_fn: AsyncJudgeFn | None = None,
        max_parse_retries: int = 3,
        max_api_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        request_timeout: float = 120.0,
    ) -> None:
        self.dataset_path = dataset_path
        self.judge_backend = judge_backend
        if judge_model is None:
            if judge_backend == "vercel":
                self.judge_model = DEFAULT_VERCEL_HEALTHBENCH_JUDGE_MODEL
            elif judge_backend == "google":
                self.judge_model = DEFAULT_GOOGLE_HEALTHBENCH_JUDGE_MODEL
            else:
                self.judge_model = DEFAULT_HEALTHBENCH_JUDGE_MODEL
        else:
            self.judge_model = judge_model
        self.reasoning_effort = reasoning_effort
        self.length_center = length_center
        self.length_penalty_per_500_chars = length_penalty_per_500_chars
        self.judge_fn = judge_fn
        self.async_judge_fn = async_judge_fn
        self.max_parse_retries = max_parse_retries
        self.max_api_retries = max_api_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.request_timeout = request_timeout

        rows = load_healthbench_professional(dataset_path)
        self.dataset_by_id: dict[str, dict[str, Any]] = {
            row["prompt_id"]: row for row in rows
        }
        self._client_local = threading.local()
        self._async_client: Any | None = None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None

    def _resolve_backend_auth(self) -> tuple[str, str | None]:
        if self.judge_backend == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise OSError(
                    "OPENAI_API_KEY is missing in environment/.env for OpenAI judge backend."
                )
            return api_key, os.environ.get("OPENAI_BASE_URL") or None
        if self.judge_backend == "vercel":
            api_key = os.environ.get("VERCEL_AI_GATEWAY_API_KEY")
            if not api_key:
                raise OSError(
                    "VERCEL_AI_GATEWAY_API_KEY is missing for Vercel judge backend."
                )
            return api_key, os.environ.get(
                "VERCEL_AI_GATEWAY_BASE_URL", "https://ai-gateway.vercel.sh/v1"
            )
        if self.judge_backend == "google":
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise OSError(
                    "GEMINI_API_KEY is missing in environment/.env for Google judge backend."
                )
            return api_key, os.environ.get(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            )
        raise ValueError(
            f"Unsupported judge_backend {self.judge_backend!r} "
            "(expected 'openai', 'vercel', or 'google')."
        )

    def _get_client(self) -> Any:
        cached = getattr(self._client_local, "client", None)
        if cached is not None:
            return cached
        import openai

        api_key, base_url = self._resolve_backend_auth()
        client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=build_http_timeout(self.request_timeout),
        )
        self._client_local.client = client
        return client

    def _get_async_client(self) -> Any:
        loop = asyncio.get_running_loop()
        if self._async_client is not None and (
            self._async_client_loop is None or self._async_client_loop is loop
        ):
            return self._async_client
        import openai

        api_key, base_url = self._resolve_backend_auth()
        self._async_client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=build_http_timeout(self.request_timeout),
        )
        self._async_client_loop = loop
        return self._async_client

    async def aclose(self) -> None:
        client = self._async_client
        self._async_client = None
        self._async_client_loop = None
        if client is not None and hasattr(client, "close"):
            try:
                maybe_coro = client.close()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception:
                pass

    def _call_judge_once(self, prompt: str) -> tuple[str, dict[str, int]]:
        if self.judge_fn is not None:
            return self.judge_fn(prompt), {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
            }

        import openai

        client = self._get_client()
        for attempt in range(self.max_api_retries + 1):
            try:
                if self.judge_backend == "openai":
                    kwargs: dict[str, Any] = {
                        "model": self.judge_model,
                        "input": [{"role": "user", "content": prompt}],
                    }
                    if self.reasoning_effort:
                        kwargs["reasoning"] = {"effort": self.reasoning_effort}
                    resp = client.responses.create(**kwargs)
                    usage = getattr(resp, "usage", None)
                    in_tok = int(get_field(usage, "input_tokens", 0))
                    out_tok = int(get_field(usage, "output_tokens", 0))
                    out_det = get_field(usage, "output_tokens_details", None)
                    reas_tok = int(get_field(out_det, "reasoning_tokens", 0))
                    text = getattr(resp, "output_text", None)
                    if not text:
                        text = _extract_response_body_text(resp.model_dump())
                    return str(text), {
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "reasoning_tokens": reas_tok,
                    }

                # OpenAI-compatible chat completions (Vercel AI Gateway or Google AI Studio)
                chat_kwargs: dict[str, Any] = {
                    "model": self.judge_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": 4096,
                }
                if self.judge_backend == "vercel":
                    chat_kwargs["extra_body"] = {
                        "providerOptions": {"gateway": {"zeroDataRetention": True}}
                    }
                if self.reasoning_effort:
                    chat_kwargs["reasoning_effort"] = self.reasoning_effort
                resp = client.chat.completions.create(**chat_kwargs)
                choices = getattr(resp, "choices", None) or []
                if not choices or not choices[0].message.content:
                    raise ValueError("Judge API returned empty completion content.")
                usage_info = extract_chat_usage(resp)
                return str(choices[0].message.content), {
                    "input_tokens": usage_info["input_tokens"],
                    "output_tokens": usage_info["output_tokens"],
                    "reasoning_tokens": usage_info["reasoning_tokens"],
                }
            except openai.APIStatusError as exc:
                if exc.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_api_retries:
                    resp_obj = getattr(exc, "response", None)
                    wait = compute_retry_delay(
                        attempt,
                        status_code=exc.status_code,
                        headers=getattr(resp_obj, "headers", None),
                        initial_backoff_seconds=self.initial_backoff_seconds,
                    )
                    if wait > 0:
                        time.sleep(wait)
                    continue
                raise
            except (openai.APIConnectionError, openai.APITimeoutError, ValueError):
                if attempt < self.max_api_retries:
                    wait = compute_retry_delay(
                        attempt,
                        initial_backoff_seconds=self.initial_backoff_seconds,
                    )
                    if wait > 0:
                        time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Judge API retries exhausted.")

    def _grade_single_rubric(self, prompt: str) -> tuple[dict[str, Any], dict[str, int]]:
        last_err: Exception | None = None
        acc_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        for _ in range(self.max_parse_retries + 1):
            raw, usage = self._call_judge_once(prompt)
            for k in acc_usage:
                acc_usage[k] += usage.get(k, 0)
            try:
                return parse_judge_json(raw), acc_usage
            except ValueError as exc:
                last_err = exc
        raise ValueError(
            f"Judge failed to return valid JSON after {self.max_parse_retries + 1} attempts: "
            f"{last_err}"
        )

    def _grade_fingerprint(self, trajectory: TrajectoryRecord) -> str:
        return fingerprint(
            trajectory.final_output, trajectory.error, self.dataset_by_id.get(trajectory.task_id),
            GRADER_TEMPLATE, OPENAI_SYSTEM_MESSAGE_API, self.judge_backend, self.judge_model,
            self.reasoning_effort, self.length_center, self.length_penalty_per_500_chars,
        )

    def _build_grading_result(
        self,
        trajectory: TrajectoryRecord,
        row: Mapping[str, Any],
        verdicts: list[dict[str, Any]],
        *,
        grader_type: str = "llm_rubric",
        judge_usage: dict[str, int] | None = None,
    ) -> GradingResult:
        rubrics = row["rubrics"]
        raw_score = calculate_healthbench_score(rubrics, verdicts)
        len_adj_score = calculate_length_adjusted_score(
            raw_score,
            trajectory.final_output,
            center=self.length_center,
            penalty_per_500_chars=self.length_penalty_per_500_chars,
        )
        tags_meta = _tags_to_dict(row.get("example_tags", []))
        rubric_grades = [
            {
                "rubric_index": idx,
                "points": r["points"],
                "criterion": r["criterion"],
                "criteria_met": bool(v["criteria_met"]),
                "explanation": v.get("explanation", ""),
            }
            for idx, (r, v) in enumerate(zip(rubrics, verdicts, strict=True))
        ]
        details: dict[str, Any] = {
            "grade_fingerprint": self._grade_fingerprint(trajectory),
            "response_chars": len(trajectory.final_output),
            "refusal_detected": detect_refusal(trajectory.final_output),
            "length_center": self.length_center,
            "length_penalty_per_500_chars": self.length_penalty_per_500_chars,
            "rubric_count": len(rubrics),
            "rubric_grades": rubric_grades,
            **tags_meta,
        }
        if judge_usage is not None:
            details["judge_usage"] = judge_usage
        return GradingResult(
            run_id=trajectory.run_id,
            benchmark=trajectory.benchmark,
            task_id=trajectory.task_id,
            model_id=trajectory.model_id,
            replicate=trajectory.replicate,
            passed=raw_score >= 1.0,
            score=raw_score,
            length_adjusted_score=len_adj_score,
            grader_type=grader_type,
            judge_model=self.judge_model,
            details=details,
            trace_id=trajectory.trace_id,
        )

    def _build_error_grading_result(
        self,
        trajectory: TrajectoryRecord,
        *,
        grader_type: str = "llm_rubric",
    ) -> GradingResult:
        return GradingResult(
            run_id=trajectory.run_id,
            benchmark=trajectory.benchmark,
            task_id=trajectory.task_id,
            model_id=trajectory.model_id,
            replicate=trajectory.replicate,
            passed=False,
            score=0.0,
            length_adjusted_score=0.0,
            grader_type=grader_type,
            judge_model=self.judge_model,
            details={
                "trajectory_error": trajectory.error,
                "refusal_detected": False,
                "grade_fingerprint": self._grade_fingerprint(trajectory),
            },
            trace_id=trajectory.trace_id,
        )

    def grade(self, trajectory: TrajectoryRecord) -> GradingResult:
        if trajectory.error is not None:
            return self._build_error_grading_result(trajectory, grader_type="llm_rubric")

        row = self.dataset_by_id.get(trajectory.task_id)
        if row is None:
            raise KeyError(
                f"Task {trajectory.task_id!r} not found in {self.dataset_path}."
            )

        verdicts: list[dict[str, Any]] = []
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        for rubric in row["rubrics"]:
            prompt = build_rubric_grader_prompt(row, trajectory.final_output, rubric)
            verdict, u = self._grade_single_rubric(prompt)
            verdicts.append(verdict)
            for k in total_usage:
                total_usage[k] += u.get(k, 0)
        return self._build_grading_result(
            trajectory, row, verdicts, judge_usage=total_usage
        )

    async def _call_judge_once_async(
        self,
        prompt: str,
        *,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> tuple[str, dict[str, int]]:
        if self.async_judge_fn is not None:
            if rate_limiter is not None:
                async with rate_limiter.acquire():
                    text = await self.async_judge_fn(prompt)
                await rate_limiter.on_success()
            else:
                text = await self.async_judge_fn(prompt)
            return text, {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        if self.judge_fn is not None:
            if rate_limiter is not None:
                async with rate_limiter.acquire():
                    text = await asyncio.to_thread(self.judge_fn, prompt)
                await rate_limiter.on_success()
            else:
                text = await asyncio.to_thread(self.judge_fn, prompt)
            return text, {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

        import openai

        client = self._get_async_client()
        for attempt in range(self.max_api_retries + 1):
            try:
                if rate_limiter is not None:
                    async with rate_limiter.acquire():
                        res = await self._execute_judge_async_call(client, prompt)
                    await rate_limiter.on_success()
                    return res
                return await self._execute_judge_async_call(client, prompt)
            except openai.APIStatusError as exc:
                resp_obj = getattr(exc, "response", None)
                headers = getattr(resp_obj, "headers", None)
                if exc.status_code == 429 and rate_limiter is not None:
                    await rate_limiter.on_rate_limit(parse_retry_after(headers))
                if exc.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_api_retries:
                    wait = compute_retry_delay(
                        attempt,
                        status_code=exc.status_code,
                        headers=headers,
                        initial_backoff_seconds=self.initial_backoff_seconds,
                    )
                    if wait > 0:
                        await asyncio.sleep(wait)
                    continue
                raise
            except (openai.APIConnectionError, openai.APITimeoutError, ValueError):
                if attempt < self.max_api_retries:
                    wait = compute_retry_delay(
                        attempt, initial_backoff_seconds=self.initial_backoff_seconds
                    )
                    if wait > 0:
                        await asyncio.sleep(wait)
                    continue
                raise
        raise RuntimeError("Async judge API retries exhausted.")

    async def _execute_judge_async_call(
        self, client: Any, prompt: str
    ) -> tuple[str, dict[str, int]]:
        if self.judge_backend == "openai":
            kwargs: dict[str, Any] = {
                "model": self.judge_model,
                "input": [{"role": "user", "content": prompt}],
            }
            if self.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            resp = await client.responses.create(**kwargs)
            usage = getattr(resp, "usage", None)
            in_tok = int(get_field(usage, "input_tokens", 0))
            out_tok = int(get_field(usage, "output_tokens", 0))
            out_det = get_field(usage, "output_tokens_details", None)
            reas_tok = int(get_field(out_det, "reasoning_tokens", 0))
            text = getattr(resp, "output_text", None)
            if not text:
                text = _extract_response_body_text(resp.model_dump())
            return str(text), {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "reasoning_tokens": reas_tok,
            }

        chat_kwargs: dict[str, Any] = {
            "model": self.judge_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 4096,
        }
        if self.judge_backend == "vercel":
            chat_kwargs["extra_body"] = {
                "providerOptions": {"gateway": {"zeroDataRetention": True}}
            }
        if self.reasoning_effort:
            chat_kwargs["reasoning_effort"] = self.reasoning_effort
        resp = await client.chat.completions.create(**chat_kwargs)
        choices = getattr(resp, "choices", None) or []
        if not choices or not choices[0].message.content:
            raise ValueError("Judge API returned empty completion content.")
        usage_info = extract_chat_usage(resp)
        return str(choices[0].message.content), {
            "input_tokens": usage_info["input_tokens"],
            "output_tokens": usage_info["output_tokens"],
            "reasoning_tokens": usage_info["reasoning_tokens"],
        }

    async def _grade_single_rubric_async(
        self,
        prompt: str,
        *,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        last_err: Exception | None = None
        acc_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        for _ in range(self.max_parse_retries + 1):
            raw, usage = await self._call_judge_once_async(
                prompt, rate_limiter=rate_limiter
            )
            for k in acc_usage:
                acc_usage[k] += usage.get(k, 0)
            try:
                return parse_judge_json(raw), acc_usage
            except ValueError as exc:
                last_err = exc
        raise ValueError(
            f"Judge failed to return valid JSON after {self.max_parse_retries + 1} attempts: "
            f"{last_err}"
        )

    async def grade_async(
        self,
        trajectory: TrajectoryRecord,
        *,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> GradingResult:
        """Async per-task grader keeping rubrics 0..N-1 sequential for prompt-cache locality."""
        if trajectory.error is not None:
            return self._build_error_grading_result(trajectory, grader_type="llm_rubric")

        row = self.dataset_by_id.get(trajectory.task_id)
        if row is None:
            raise KeyError(
                f"Task {trajectory.task_id!r} not found in {self.dataset_path}."
            )

        verdicts: list[dict[str, Any]] = []
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        for rubric in row["rubrics"]:
            prompt = build_rubric_grader_prompt(row, trajectory.final_output, rubric)
            verdict, u = await self._grade_single_rubric_async(
                prompt, rate_limiter=rate_limiter
            )
            verdicts.append(verdict)
            for k in total_usage:
                total_usage[k] += u.get(k, 0)
        return self._build_grading_result(
            trajectory, row, verdicts, judge_usage=total_usage
        )

    def _load_validated_existing_grades(
        self,
        output_path: Path | None,
        trajectories: Sequence[TrajectoryRecord],
        *,
        resume: bool,
    ) -> dict[str, GradingResult]:
        if output_path is not None:
            require_distinct_paths(self.dataset_path, output_path)
        if output_path is None or not output_path.is_file():
            return {}
        if not resume:
            return {}
        recover_checkpoint_tail(output_path)
        existing = load_grades_jsonl(output_path)
        for cached in existing.values():
            if cached.judge_model and cached.judge_model != self.judge_model:
                raise ValueError(
                    f"Existing grades file {output_path} was graded by "
                    f"{cached.judge_model!r}, not {self.judge_model!r}. "
                    "Pass a distinct --output path or --no-resume to avoid mixing judges."
                )
            cached_center = (cached.details or {}).get("length_center")
            if cached_center is not None and float(cached_center) != float(
                self.length_center
            ):
                raise ValueError(
                    f"Existing grades file {output_path} used length_center="
                    f"{cached_center}, not {self.length_center}. "
                    "Pass a distinct --output path or --no-resume."
                )
        if existing.keys() - {t.trace_id for t in trajectories}:
            raise ValueError("Grade file contains other trajectories. Use a distinct output.")
        valid = {}
        for traj in trajectories:
            grade = existing.get(traj.trace_id)
            if grade and "grade_fingerprint" not in grade.details and not grade.details.get(
                "trajectory_error"
            ):
                raise ValueError(
                    "Legacy grades lack response fingerprints. Use a new output or --no-resume."
                )
            if grade and grade.details.get("grade_fingerprint") == self._grade_fingerprint(traj):
                valid[traj.trace_id] = grade
        return valid

    async def grade_many_async(
        self,
        trajectories: Sequence[TrajectoryRecord],
        *,
        output_path: Path | None = None,
        workers: int = 4,
        resume: bool = True,
        adaptive_rate_limit: bool = True,
    ) -> list[GradingResult]:
        """Async concurrent grader with AIMD rate limiting and per-task cache locality."""
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        unique_trajs = deduplicate_trajectories(trajectories)
        existing = self._load_validated_existing_grades(output_path, unique_trajs, resume=resume)
        pending = [t for t in unique_trajs if t.trace_id not in existing]
        results_by_id: dict[str, GradingResult] = dict(existing)

        if pending:
            rate_limiter = (
                AdaptiveRateLimiter(max_concurrency=workers)
                if adaptive_rate_limit
                else None
            )
            queue: asyncio.Queue[TrajectoryRecord] = asyncio.Queue()
            for traj in pending:
                queue.put_nowait(traj)
            stop_event = asyncio.Event()
            first_exc: Exception | None = None

            async def _worker() -> None:
                nonlocal first_exc
                while not stop_event.is_set():
                    try:
                        traj = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        res = await self.grade_async(traj, rate_limiter=rate_limiter)
                        _checkpoint_grade(output_path, results_by_id, res, resume=resume)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if first_exc is None:
                            first_exc = exc
                        stop_event.set()
                        return

            num_workers = min(workers, len(pending))
            tasks = [asyncio.create_task(_worker()) for _ in range(num_workers)]
            try:
                pending_tasks: set[asyncio.Task[None]] = set(tasks)
                while pending_tasks:
                    done, pending_tasks = await asyncio.wait(
                        pending_tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in done:
                        exc = t.exception() if not t.cancelled() else None
                        if exc is not None and first_exc is None:
                            first_exc = (
                                exc if isinstance(exc, Exception) else RuntimeError(str(exc))
                            )
                            stop_event.set()
                    if stop_event.is_set():
                        for t in pending_tasks:
                            t.cancel()
                        if pending_tasks:
                            await asyncio.gather(*pending_tasks, return_exceptions=True)
                        break
            except BaseException:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            if first_exc is not None:
                raise first_exc

        ordered = [results_by_id[t.trace_id] for t in unique_trajs]
        if output_path is not None:
            write_jsonl(output_path, ordered)
        return ordered

    async def _grade_many_async_and_close(self, **kwargs: Any) -> list[GradingResult]:
        try:
            return await self.grade_many_async(**kwargs)
        finally:
            await self.aclose()

    def grade_many(
        self,
        trajectories: Sequence[TrajectoryRecord],
        *,
        output_path: Path | None = None,
        workers: int = 1,
        resume: bool = True,
        adaptive_rate_limit: bool = True,
    ) -> list[GradingResult]:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if workers > 1 and self.judge_fn is None:
            try:
                asyncio.get_running_loop()
                has_loop = True
            except RuntimeError:
                has_loop = False
            if not has_loop:
                return asyncio.run(
                    self._grade_many_async_and_close(
                        trajectories=trajectories,
                        output_path=output_path,
                        workers=workers,
                        resume=resume,
                        adaptive_rate_limit=adaptive_rate_limit,
                    )
                )

        unique_trajs = deduplicate_trajectories(trajectories)
        existing = self._load_validated_existing_grades(output_path, unique_trajs, resume=resume)

        pending = [t for t in unique_trajs if t.trace_id not in existing]
        results_by_id: dict[str, GradingResult] = dict(existing)

        if workers == 1 or len(pending) <= 1:
            for traj in pending:
                res = self.grade(traj)
                _checkpoint_grade(output_path, results_by_id, res, resume=resume)
        else:
            lock = threading.Lock()
            pool = ThreadPoolExecutor(max_workers=workers)
            fut_map = {pool.submit(self.grade, traj): traj for traj in pending}
            failed_exc: Exception | None = None
            try:
                for fut in as_completed(fut_map):
                    res = fut.result()
                    with lock:
                        _checkpoint_grade(output_path, results_by_id, res, resume=resume)
            except Exception as exc:
                failed_exc = exc
                for pending_fut in fut_map:
                    pending_fut.cancel()
                raise
            finally:
                pool.shutdown(wait=failed_exc is None, cancel_futures=True)

        ordered = [results_by_id[t.trace_id] for t in unique_trajs]
        if output_path is not None:
            write_jsonl(output_path, ordered)
        return ordered

    def prepare_batch(
        self,
        trajectories: Sequence[TrajectoryRecord],
        batch_jsonl_path: Path,
    ) -> tuple[int, Path]:
        """Export OpenAI or Google Gemini Batch API JSONL + sidecar `.manifest.json`."""
        require_distinct_paths(
            self.dataset_path, batch_jsonl_path, batch_jsonl_path.with_suffix(".manifest.json")
        )
        if self.judge_backend == "google":
            count = prepare_google_batch_grading_jsonl(
                trajectories,
                self.dataset_by_id,
                batch_jsonl_path,
                judge_model=self.judge_model,
                reasoning_effort=self.reasoning_effort,
            )
            return count, batch_jsonl_path.with_suffix(".manifest.json")
        count = prepare_openai_batch_grading_jsonl(
            trajectories,
            self.dataset_by_id,
            batch_jsonl_path,
            judge_model=self.judge_model,
            reasoning_effort=self.reasoning_effort,
        )
        return count, batch_jsonl_path.with_suffix(".manifest.json")

    def parse_batch_output(
        self,
        trajectories: Sequence[TrajectoryRecord],
        batch_output_path: Path,
        manifest_path: Path,
        *,
        output_path: Path | None = None,
    ) -> tuple[list[GradingResult], list[str]]:
        """Parse downloaded OpenAI or Google Gemini Batch JSONL into `GradingResult` records.

        Returns `(results, errors)` where `errors` lists any missing or failed keys.
        """
        if not batch_output_path.is_file():
            raise FileNotFoundError(f"Batch output file not found: {batch_output_path}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Batch manifest file not found: {manifest_path}")

        if output_path:
            require_distinct_paths(output_path, batch_output_path, manifest_path, self.dataset_path)
        manifest: dict[str, dict[str, Any]] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        verdicts_by_custom_id: dict[str, dict[str, Any]] = {}
        usage_by_custom_id: dict[str, dict[str, int]] = {}
        parse_errors: list[str] = []
        seen: set[str] = set()
        detected_google = self.judge_backend == "google"

        with batch_output_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                is_google_item = "key" in item and "custom_id" not in item
                if is_google_item != detected_google:
                    parse_errors.append(f"line {line_no}: incorrect batch backend")
                    continue
                custom_id = item.get("key") if is_google_item else item.get("custom_id")
                if not custom_id:
                    parse_errors.append(f"line {line_no}: missing custom_id/key")
                    continue
                if custom_id in seen or custom_id not in manifest:
                    parse_errors.append(f"{custom_id}: duplicate or unexpected batch result")
                    continue
                seen.add(custom_id)
                if item.get("error") or item.get("status"):
                    err_obj = item.get("error") or item.get("status")
                    parse_errors.append(f"{custom_id}: API error {err_obj}")
                    continue

                resp = item.get("response") or {}
                if is_google_item:
                    try:
                        text, usage = _extract_gemini_response_text_and_usage(resp)
                        verdicts_by_custom_id[custom_id] = parse_judge_json(text)
                        usage_by_custom_id[custom_id] = usage
                    except ValueError as exc:
                        parse_errors.append(f"{custom_id}: {exc}")
                    continue

                status_code = resp.get("status_code")
                if status_code is not None and int(status_code) >= 400:
                    parse_errors.append(f"{custom_id}: HTTP {status_code}")
                    continue
                body = resp.get("body") or {}
                try:
                    text = _extract_response_body_text(body)
                    verdicts_by_custom_id[custom_id] = parse_judge_json(text)
                    u = body.get("usage") or {}
                    in_tok = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
                    out_tok = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
                    out_det = (
                        u.get("output_tokens_details")
                        or u.get("completion_tokens_details")
                        or {}
                    )
                    reas_tok = int(out_det.get("reasoning_tokens") or 0)
                    usage_by_custom_id[custom_id] = {
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "reasoning_tokens": reas_tok,
                    }
                except ValueError as exc:
                    parse_errors.append(f"{custom_id}: {exc}")

        grader_type = (
            "llm_rubric_google_batch" if detected_google else "llm_rubric_openai_batch"
        )
        unique_trajs = deduplicate_trajectories(trajectories)
        results: list[GradingResult] = []
        expected_ids: set[str] = set()
        for traj in unique_trajs:
            if traj.error is not None:
                results.append(
                    self._build_error_grading_result(traj, grader_type=grader_type)
                )
                continue
            row = self.dataset_by_id.get(traj.task_id)
            if row is None:
                raise KeyError(
                    f"Task {traj.task_id!r} not found in {self.dataset_path}."
                )
            verdicts: list[dict[str, Any]] = []
            acc_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
            missing_for_traj = False
            for idx in range(len(row["rubrics"])):
                prompt = build_rubric_grader_prompt(row, traj.final_output, row["rubrics"][idx])
                request_hash = fingerprint(
                    self.judge_backend, self.judge_model, self.reasoning_effort, prompt
                )
                cid = make_batch_custom_id(traj.trace_id + request_hash, idx)
                expected_ids.add(cid)
                if manifest.get(cid, {}).get("request_hash") != request_hash:
                    parse_errors.append(f"{traj.trace_id} rubric[{idx}]: not in manifest ({cid})")
                    missing_for_traj = True
                    continue
                verdict = verdicts_by_custom_id.get(cid)
                if verdict is None:
                    parse_errors.append(
                        f"{traj.trace_id} rubric[{idx}]: missing batch output ({cid})"
                    )
                    missing_for_traj = True
                    continue
                verdicts.append(verdict)
                item_usage = usage_by_custom_id.get(cid) or {}
                for k in acc_usage:
                    acc_usage[k] += int(item_usage.get(k) or 0)
            if missing_for_traj:
                continue
            results.append(
                self._build_grading_result(
                    traj,
                    row,
                    verdicts,
                    grader_type=grader_type,
                    judge_usage=acc_usage if any(acc_usage.values()) else None,
                )
            )

        if expected_ids != set(manifest):
            parse_errors.append("Batch manifest is stale, incomplete or lacks request fingerprints")
        if parse_errors:
            return [], parse_errors
        if output_path is not None and results:
            write_jsonl(output_path, results)
        return results, parse_errors


def submit_openai_batch(
    batch_jsonl_path: Path,
    *,
    metadata_path: Path | None = None,
    description: str = "HealthBench Professional rubric grading",
) -> dict[str, Any]:
    """Upload a prepared Batch JSONL and create a 24h OpenAI `/v1/responses` Batch job."""
    import openai

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise OSError("OPENAI_API_KEY is required to submit OpenAI Batch API jobs.")
    client = openai.OpenAI(api_key=api_key)
    with batch_jsonl_path.open("rb") as fh:
        uploaded = client.files.create(file=fh, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={"description": description[:512]},
    )
    info = {
        "batch_id": batch.id,
        "status": batch.status,
        "input_file_id": uploaded.id,
        "batch_jsonl_path": str(batch_jsonl_path),
        "manifest_path": str(batch_jsonl_path.with_suffix(".manifest.json")),
    }
    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def collect_openai_batch(
    batch_id: str,
    output_jsonl_path: Path,
) -> dict[str, Any]:
    """Check an OpenAI Batch job; if completed, download its output JSONL locally."""
    import openai

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise OSError("OPENAI_API_KEY is required to poll/download OpenAI Batch API jobs.")
    client = openai.OpenAI(api_key=api_key)
    batch = client.batches.retrieve(batch_id)
    counts = batch.request_counts
    info: dict[str, Any] = {
        "batch_id": batch.id,
        "status": batch.status,
        "total": getattr(counts, "total", None) if counts else None,
        "completed": getattr(counts, "completed", None) if counts else None,
        "failed": getattr(counts, "failed", None) if counts else None,
        "output_file_id": batch.output_file_id,
        "error_file_id": batch.error_file_id,
        "downloaded": False,
    }
    if batch.status == "completed" and batch.output_file_id:
        content = client.files.content(batch.output_file_id).text
        output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl_path.write_text(content, encoding="utf-8")
        info["downloaded"] = True
        info["output_jsonl_path"] = str(output_jsonl_path)
    if batch.error_file_id:
        err_path = output_jsonl_path.with_suffix(".errors.jsonl")
        try:
            err_text = client.files.content(batch.error_file_id).text
            err_path.write_text(err_text, encoding="utf-8")
            info["error_jsonl_path"] = str(err_path)
        except Exception as exc:
            print(f"Warning: could not download batch error file: {exc}", file=sys.stderr)
    return info


GEMINI_API_ROOT = "https://generativelanguage.googleapis.com"


def _httpx_post_with_retry(
    client: Any,
    url: str,
    *,
    max_retries: int = 3,
    initial_backoff_seconds: float = 2.0,
    **kwargs: Any,
) -> Any:
    """POST helper with jittered exponential backoff for transient 429/5xx/transport errors."""
    import httpx

    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, **kwargs)
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                wait = compute_retry_delay(
                    attempt,
                    status_code=resp.status_code,
                    headers=resp.headers,
                    initial_backoff_seconds=initial_backoff_seconds,
                )
                if wait > 0:
                    time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except httpx.TransportError:
            if attempt < max_retries:
                wait = compute_retry_delay(
                    attempt, initial_backoff_seconds=initial_backoff_seconds
                )
                if wait > 0:
                    time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"POST retries exhausted for {url}")


def submit_google_batch(
    batch_jsonl_path: Path,
    *,
    judge_model: str = DEFAULT_GOOGLE_HEALTHBENCH_JUDGE_MODEL,
    metadata_path: Path | None = None,
    display_name: str = "healthbench-professional-grading",
    timeout: float = 120.0,
    max_retries: int = 3,
    initial_backoff_seconds: float = 2.0,
) -> dict[str, Any]:
    """Upload a Gemini Batch JSONL via resumable Files API and call `:batchGenerateContent`.

    Retries transient 429/5xx errors and deletes the uploaded Files API file if batch
    creation fails so orphaned uploads never accumulate.
    """
    import httpx

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise OSError("GEMINI_API_KEY is required to submit Google Gemini Batch API jobs.")
    raw_bytes = batch_jsonl_path.read_bytes()
    num_bytes = len(raw_bytes)
    clean_model = judge_model.removeprefix("models/").removeprefix("google/")

    with httpx.Client(timeout=timeout) as client:
        # Step 1: initiate resumable upload
        start_resp = _httpx_post_with_retry(
            client,
            f"{GEMINI_API_ROOT}/upload/v1beta/files",
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
            headers={
                "x-goog-api-key": api_key,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(num_bytes),
                "X-Goog-Upload-Header-Content-Type": "application/jsonl",
                "Content-Type": "application/json",
            },
            json={"file": {"display_name": display_name[:128]}},
        )
        upload_url = start_resp.headers.get("x-goog-upload-url")
        if not upload_url:
            raise RuntimeError("Gemini Files API did not return x-goog-upload-url header.")

        # Step 2: upload JSONL bytes and finalize
        up_resp = _httpx_post_with_retry(
            client,
            upload_url,
            max_retries=max_retries,
            initial_backoff_seconds=initial_backoff_seconds,
            headers={
                "Content-Length": str(num_bytes),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=raw_bytes,
        )
        up_data = up_resp.json()
        file_obj = up_data.get("file") or up_data
        file_name = file_obj.get("name")
        if not file_name:
            raise RuntimeError(f"Gemini file upload missing 'name': {up_data}")

        # Step 3: create batchGenerateContent job (clean up uploaded file on failure)
        try:
            batch_resp = _httpx_post_with_retry(
                client,
                f"{GEMINI_API_ROOT}/v1beta/models/{clean_model}:batchGenerateContent",
                max_retries=max_retries,
                initial_backoff_seconds=initial_backoff_seconds,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "batch": {
                        "display_name": display_name[:128],
                        "input_config": {"file_name": file_name},
                    }
                },
            )
            batch_data = batch_resp.json()
        except Exception:
            try:
                client.delete(
                    f"{GEMINI_API_ROOT}/v1beta/{file_name}",
                    headers={"x-goog-api-key": api_key},
                )
            except Exception:
                pass
            raise

    meta = batch_data.get("metadata") or {}
    info = {
        "backend": "google",
        "batch_id": batch_data.get("name"),
        "status": meta.get("state") or batch_data.get("state") or "BATCH_STATE_PENDING",
        "judge_model": clean_model,
        "input_file_name": file_name,
        "batch_jsonl_path": str(batch_jsonl_path),
        "manifest_path": str(batch_jsonl_path.with_suffix(".manifest.json")),
    }
    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def collect_google_batch(
    batch_id: str,
    output_jsonl_path: Path,
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Poll a Gemini Batch job; if succeeded, download its output JSONL locally."""
    import httpx

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise OSError("GEMINI_API_KEY is required to poll/download Google Gemini Batch jobs.")
    resource_name = batch_id if batch_id.startswith("batches/") else f"batches/{batch_id}"

    with httpx.Client(timeout=timeout) as client:
        status_resp = client.get(
            f"{GEMINI_API_ROOT}/v1beta/{resource_name}",
            headers={"x-goog-api-key": api_key},
        )
        status_resp.raise_for_status()
        data = status_resp.json()

        meta = data.get("metadata") or {}
        state = meta.get("state") or data.get("state") or "UNKNOWN"
        stats = meta.get("batchStats") or meta.get("batch_stats") or {}
        response_obj = data.get("response") or {}
        responses_file = (
            response_obj.get("responsesFile")
            or response_obj.get("responses_file")
            or meta.get("output", {}).get("responsesFile")
            or meta.get("output", {}).get("responses_file")
        )
        info: dict[str, Any] = {
            "backend": "google",
            "batch_id": data.get("name") or resource_name,
            "status": state,
            "total": stats.get("requestCount") or stats.get("request_count"),
            "completed": (
                stats.get("successfulRequestCount") or stats.get("successful_request_count")
            ),
            "failed": stats.get("failedRequestCount") or stats.get("failed_request_count"),
            "responses_file": responses_file,
            "downloaded": False,
        }

        if state in ("JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"):
            output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            if responses_file:
                dl_resp = client.get(
                    f"{GEMINI_API_ROOT}/download/v1beta/{responses_file}:download?alt=media",
                    headers={"x-goog-api-key": api_key},
                )
                dl_resp.raise_for_status()
                output_jsonl_path.write_text(dl_resp.text, encoding="utf-8")
                info["downloaded"] = True
                info["output_jsonl_path"] = str(output_jsonl_path)
            elif "inlinedResponses" in response_obj:
                inlined = response_obj["inlinedResponses"]
                items = (
                    inlined.get("inlinedResponses", [])
                    if isinstance(inlined, Mapping)
                    else inlined
                )
                lines = [json.dumps(it, ensure_ascii=False) for it in items]
                output_jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                info["downloaded"] = True
                info["output_jsonl_path"] = str(output_jsonl_path)
    return info


def summarize_healthbench_grades(
    trajectories: Sequence[TrajectoryRecord],
    results: Sequence[GradingResult],
    *,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Compute official HealthBench Professional aggregate metrics & subgroup breakdowns."""
    unique_trajs = deduplicate_trajectories(trajectories)
    traj_by_id = {t.trace_id: t for t in unique_trajs}

    if len(results) != len(traj_by_id) or {r.trace_id for r in results} != set(traj_by_id):
        raise ValueError("Expected exactly one grade for each trajectory")
    raw_scores: list[float] = []
    len_adj_scores: list[float] = []
    resp_chars: list[int] = []
    refusal_count = 0
    error_count = 0
    judge_in_tok = 0
    judge_out_tok = 0
    judge_reas_tok = 0
    rubric_calls = 0

    group_raw: dict[str, dict[str, list[float]]] = {
        "use_case": defaultdict(list),
        "type": defaultdict(list),
        "difficulty": defaultdict(list),
        "specialty": defaultdict(list),
    }
    group_adj: dict[str, dict[str, list[float]]] = {
        "use_case": defaultdict(list),
        "type": defaultdict(list),
        "difficulty": defaultdict(list),
        "specialty": defaultdict(list),
    }

    for res in results:
        details = res.details or {}
        if details.get("trajectory_error"):
            error_count += 1
            continue
        raw_scores.append(float(res.score))
        adj = (
            float(res.length_adjusted_score)
            if res.length_adjusted_score is not None
            else float(res.score)
        )
        len_adj_scores.append(adj)
        if "response_chars" in details:
            resp_chars.append(int(details["response_chars"]))
        elif res.trace_id in traj_by_id:
            resp_chars.append(len(traj_by_id[res.trace_id].final_output))
        if details.get("refusal_detected"):
            refusal_count += 1
        rubric_calls += int(details.get("rubric_count") or 0)
        ju = details.get("judge_usage") or {}
        judge_in_tok += int(ju.get("input_tokens") or 0)
        judge_out_tok += int(ju.get("output_tokens") or 0)
        judge_reas_tok += int(ju.get("reasoning_tokens") or 0)
        for axis in ("use_case", "type", "difficulty", "specialty"):
            val = details.get(axis)
            if val:
                group_raw[axis][str(val)].append(float(res.score))
                group_adj[axis][str(val)].append(adj)

    raw_stats = compute_clipped_bootstrap_stats(raw_scores, n_resamples=bootstrap_resamples)
    adj_stats = compute_clipped_bootstrap_stats(len_adj_scores, n_resamples=bootstrap_resamples)
    total_denom = len(unique_trajs)
    missing_for_full = max(0, total_denom - len(raw_scores))
    full_raw_scores = raw_scores + [0.0] * missing_for_full
    full_adj_scores = len_adj_scores + [0.0] * missing_for_full
    full_raw_mean = (
        min(max(sum(full_raw_scores) / total_denom, 0.0), 1.0) if total_denom else 0.0
    )
    full_adj_mean = (
        min(max(sum(full_adj_scores) / total_denom, 0.0), 1.0) if total_denom else 0.0
    )

    def _summarize_axis(axis: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(group_raw[axis]):
            r_vals = group_raw[axis][k]
            a_vals = group_adj[axis][k]
            out[k] = {
                "n": len(r_vals),
                "raw_mean": min(max(sum(r_vals) / len(r_vals), 0.0), 1.0),
                "length_adjusted_mean": min(max(sum(a_vals) / len(a_vals), 0.0), 1.0),
            }
        return out

    total_cost = sum(t.estimated_cost_usd for t in unique_trajs)
    n_graded = len(raw_scores)
    judge_model = results[0].judge_model if results else None
    judge_sync_cost = (
        estimate_judge_cost_usd(
            judge_model, judge_in_tok, judge_out_tok, batch_discount=False
        )
        if (judge_in_tok or judge_out_tok)
        else None
    )
    judge_batch_cost = (
        estimate_judge_cost_usd(
            judge_model, judge_in_tok, judge_out_tok, batch_discount=True
        )
        if (judge_in_tok or judge_out_tok)
        else None
    )
    return {
        "total_trajectories": len(unique_trajs),
        "graded_tasks": n_graded,
        "error_tasks": error_count,
        "judge_model": judge_model,
        "judge_rubric_calls": rubric_calls,
        "judge_input_tokens": judge_in_tok,
        "judge_output_tokens": judge_out_tok,
        "judge_reasoning_tokens": judge_reas_tok,
        "judge_sync_cost_usd": judge_sync_cost,
        "judge_batch_cost_usd": judge_batch_cost,
        "raw_score_mean": raw_stats["mean"],
        "raw_score_bootstrap_std": raw_stats["bootstrap_std"],
        "length_adjusted_score_mean": adj_stats["mean"],
        "length_adjusted_bootstrap_std": adj_stats["bootstrap_std"],
        "full_denominator_raw_score_mean": full_raw_mean,
        "full_denominator_length_adjusted_score_mean": full_adj_mean,
        "mean_response_chars": (sum(resp_chars) / len(resp_chars)) if resp_chars else 0.0,
        "median_response_chars": statistics.median(resp_chars) if resp_chars else 0.0,
        "refusal_count": refusal_count,
        "refusal_rate": (refusal_count / n_graded) if n_graded else 0.0,
        "total_generation_cost_usd": total_cost,
        "by_use_case": _summarize_axis("use_case"),
        "by_type": _summarize_axis("type"),
        "by_difficulty": _summarize_axis("difficulty"),
        "by_specialty": _summarize_axis("specialty"),
    }
