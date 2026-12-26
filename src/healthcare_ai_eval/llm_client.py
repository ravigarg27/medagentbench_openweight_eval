"""Shared OpenAI-compatible model routing, ZDR payload, retry, budget guard, and cost helpers."""

from __future__ import annotations

import asyncio
import copy
import email.utils
import math
import os
import random
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ChatResult = dict[str, Any]
ChatFn = Callable[[list[dict[str, str]], dict[str, Any]], ChatResult]
AsyncChatFn = Callable[[list[dict[str, str]], dict[str, Any]], Awaitable[ChatResult]]
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class EmptyLengthLimitError(ValueError):
    """Non-retryable error raised when a model hits max_output_tokens with empty visible content."""


class StreamIdleTimeoutError(TimeoutError):
    """Raised when a streaming response stops emitting chunks for longer than `idle_timeout`."""


class BudgetLimitExceededError(RuntimeError):
    """Raised when a configured provider spend/window guard is reached (aborts run cleanly)."""

    abort_run = True


def load_model_config(models_yaml: Path, model_id: str) -> dict[str, Any]:
    """Load a single model entry by `id` from `configs/models.yaml`."""
    import yaml

    data = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
    for entry in data.get("models", []):
        if entry.get("id") == model_id:
            return dict(entry)
    available = ", ".join(m.get("id", "?") for m in data.get("models", []))
    raise KeyError(f"Model {model_id!r} not found in {models_yaml}. Available: {available}")


def strip_route_prefix(provider_route: str) -> str:
    """Strip routing prefixes (`vercel/`, `ollama_cloud/`, `google_ai_studio/`, `local/`)."""
    for prefix in ("vercel/", "ollama_cloud/", "google_ai_studio/", "local/"):
        if provider_route.startswith(prefix):
            return provider_route[len(prefix) :]
    return provider_route


def _deep_merge_dicts(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a new dict recursively merging `override` into `base` without mutating inputs."""
    merged: dict[str, Any] = {}
    for key, val in base.items():
        merged[key] = (
            _deep_merge_dicts(val, {}) if isinstance(val, Mapping) else copy.deepcopy(val)
        )
    for key, val in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(val, Mapping):
            merged[key] = _deep_merge_dicts(existing, val)
        elif isinstance(val, Mapping):
            merged[key] = _deep_merge_dicts(val, {})
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def build_extra_body(model_config: Mapping[str, Any]) -> dict[str, Any]:
    """Construct provider-specific `extra_body` options (e.g. Vercel ZDR + providerOptions)."""
    extra: dict[str, Any] = {}
    configured_extra = model_config.get("extra_body")
    if isinstance(configured_extra, Mapping):
        extra = _deep_merge_dicts(extra, configured_extra)
    if model_config.get("provider") == "vercel_ai_gateway":
        # Always enforce per-request ZDR for Vercel AI Gateway regardless of model overrides.
        extra = _deep_merge_dicts(
            extra, {"providerOptions": {"gateway": {"zeroDataRetention": True}}}
        )
    return extra


def get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either an object attribute or a Mapping."""
    if obj is None:
        return default
    val = obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)
    return default if val is None else val


def parse_retry_after(headers: Any, *, max_wait: float = 120.0) -> float | None:
    """Parse HTTP `Retry-After` header (numeric seconds or RFC 7231 HTTP-date)."""
    if headers is None:
        return None
    raw_ra = headers.get("retry-after") or headers.get("Retry-After")
    if raw_ra is None:
        return None
    text = str(raw_ra).strip()
    if not text:
        return None
    try:
        return min(max(float(text), 0.0) + 1.0, max_wait)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return min(max(delta, 0.0) + 1.0, max_wait)
    except (TypeError, ValueError):
        return None


def compute_retry_delay(
    attempt: int,
    *,
    status_code: int | None = None,
    headers: Any = None,
    initial_backoff_seconds: float = 2.0,
    backoff_multiplier: float = 2.0,
    jitter: bool = True,
) -> float:
    """Compute exponential backoff delay with optional jitter and 429 `Retry-After` support."""
    if initial_backoff_seconds <= 0:
        return 0.0
    wait = initial_backoff_seconds * (backoff_multiplier**attempt)
    if status_code == 429:
        retry_after = parse_retry_after(headers)
        if retry_after is not None:
            # Never sleep less than server-requested Retry-After; add small positive jitter.
            if jitter:
                retry_after += random.uniform(0.0, 2.0)
            return min(retry_after, 150.0)
        wait = max(wait, 15.0 * (backoff_multiplier**attempt))
    if jitter and wait > 0:
        # Spread concurrent workers across [0.75x, 1.25x] to prevent lockstep 429 stampedes.
        wait *= random.uniform(0.75, 1.25)
    return min(wait, 150.0)


def extract_chat_usage(response: Any) -> dict[str, Any]:
    """Extract normalized token counts (incl. Gemini thinking tokens) & gateway cost."""
    usage = getattr(response, "usage", None)
    in_tok = int(get_field(usage, "prompt_tokens", 0))
    out_tok = int(get_field(usage, "completion_tokens", 0))
    total_tok = int(get_field(usage, "total_tokens", 0))
    prompt_details = get_field(usage, "prompt_tokens_details", None)
    cached_in_tok = int(get_field(prompt_details, "cached_tokens", 0))
    details = get_field(usage, "completion_tokens_details", None)
    reas_tok = int(get_field(details, "reasoning_tokens", 0))
    if reas_tok == 0 and total_tok > in_tok + out_tok:
        # Google Gemini's OpenAI-compatible endpoint omits completion_tokens_details and
        # reports hidden thinking tokens only inside total_tokens.
        reas_tok = total_tok - in_tok - out_tok
        out_tok += reas_tok

    usage_cost = get_field(usage, "cost", None)
    if usage_cost is None:
        usage_cost = get_field(usage, "total_cost", None)
    if usage_cost is None:
        usage_extra = getattr(usage, "model_extra", None) or {}
        usage_cost = usage_extra.get("cost")
        if usage_cost is None:
            usage_cost = usage_extra.get("total_cost")

    out: dict[str, Any] = {
        "input_tokens": in_tok,
        "cached_input_tokens": cached_in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
    }
    if usage_cost is not None:
        out["estimated_cost_usd"] = float(usage_cost)
    return out


def estimate_cost_usd(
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
        cached_rate = pricing.get("cached_input_per_1m")
        out_rate = float(pricing.get("output_per_1m", 0.0) or 0.0)
        if in_rate or out_rate:
            cached_tok = int(result.get("cached_input_tokens", 0) or 0)
            if cached_rate is not None and cached_tok > 0:
                billable_cached = min(cached_tok, in_tokens)
                uncached_in = max(0, in_tokens - billable_cached)
                return (
                    (uncached_in / 1_000_000.0) * in_rate
                    + (billable_cached / 1_000_000.0) * float(cached_rate)
                    + (out_tokens / 1_000_000.0) * out_rate
                )
            return (in_tokens / 1_000_000.0) * in_rate + (out_tokens / 1_000_000.0) * out_rate
    return 0.0


def extract_reasoning_text(message: Any) -> str | None:
    """Extract hidden reasoning text across OpenAI/OpenRouter/Ollama/vLLM response shapes."""
    extras = getattr(message, "model_extra", None) or {}
    reasoning = (
        extras.get("reasoning")
        or extras.get("reasoning_content")
        or get_field(message, "reasoning", None)
        or get_field(message, "reasoning_content", None)
    )
    if isinstance(reasoning, Mapping):
        reasoning = (
            reasoning.get("text")
            or reasoning.get("summary")
            or reasoning.get("content")
        )
    reasoning_details = extras.get("reasoning_details") or get_field(
        message, "reasoning_details", None
    )
    if not reasoning and isinstance(reasoning_details, list):
        parts: list[str] = []
        for detail in reasoning_details:
            if isinstance(detail, Mapping):
                text = detail.get("text") or detail.get("summary") or detail.get("content")
                if text:
                    parts.append(str(text))
            elif isinstance(detail, str):
                parts.append(detail)
        reasoning = "\n".join(parts) if parts else None
    return str(reasoning) if reasoning else None


def validate_model_config_preflight(
    model_config: Mapping[str, Any],
    *,
    model_id: str,
    require_env: bool,
) -> None:
    """Validate model_config consistency, enabled flag, and required API env vars."""
    cfg_id = model_config.get("id")
    if cfg_id is not None and cfg_id != model_id:
        raise ValueError(
            f"model_id {model_id!r} does not match model_config['id'] {cfg_id!r}."
        )
    if model_config.get("enabled") is False:
        raise ValueError(f"Model {model_id!r} is disabled (enabled: false) in model_config.")
    if not require_env:
        return
    if not model_config:
        raise ValueError(
            f"model_config must be provided for live API calls (model {model_id!r})."
        )
    api_key_env = model_config.get("api_key_env")
    if api_key_env and not os.environ.get(str(api_key_env)):
        raise OSError(
            f"Missing required API key env var {api_key_env!r} for model {model_id!r}."
        )
    base_url_env = model_config.get("base_url_env")
    if not base_url_env or not os.environ.get(str(base_url_env)):
        raise OSError(
            f"Missing required base URL env var {base_url_env!r} for model {model_id!r}."
        )


def build_request_meta(model_config: Mapping[str, Any], model_id: str) -> dict[str, Any]:
    """Build standard per-request routing metadata dictionary."""
    provider_route = str(model_config.get("provider_route") or model_id)
    decoding = dict(model_config.get("decoding") or {})
    return {
        "model_id": model_id,
        "provider": model_config.get("provider"),
        "provider_route": provider_route,
        "wire_model": strip_route_prefix(provider_route),
        "reasoning_effort": decoding.get("reasoning_effort"),
        "extra_body": build_extra_body(model_config),
        "decoding": decoding,
    }


def build_http_timeout(request_timeout: float) -> Any:
    """Construct split connect/read/write/pool `httpx.Timeout` when httpx is installed."""
    try:
        import httpx

        return httpx.Timeout(
            timeout=request_timeout,
            connect=min(15.0, request_timeout),
            write=min(30.0, request_timeout),
            pool=min(30.0, request_timeout),
        )
    except ImportError:
        return request_timeout


def fetch_vercel_credits(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query Vercel AI Gateway `/v1/credits` for PAYG balance and Token Pass window usage."""
    import httpx

    key = api_key or os.environ.get("VERCEL_AI_GATEWAY_API_KEY")
    if not key:
        raise OSError("VERCEL_AI_GATEWAY_API_KEY is required to check Vercel credits.")
    root = (
        base_url
        or os.environ.get("VERCEL_AI_GATEWAY_BASE_URL")
        or "https://ai-gateway.vercel.sh/v1"
    ).rstrip("/")
    resp = httpx.get(
        f"{root}/credits",
        headers={"Authorization": f"Bearer {key}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return dict(resp.json())


class VercelBudgetGuard:
    """Proactive guard that pauses Vercel Token Pass runs before spilling onto PAYG."""

    def __init__(
        self,
        *,
        max_window_spend_usd: float | None = None,
        min_payg_balance_usd: float | None = None,
        check_every_tasks: int = 5,
        credits_fn: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        if max_window_spend_usd is not None and (
            not math.isfinite(max_window_spend_usd) or max_window_spend_usd <= 0
        ):
            raise ValueError(
                f"max_window_spend_usd must be > 0, got {max_window_spend_usd}"
            )
        if check_every_tasks < 1:
            raise ValueError(f"check_every_tasks must be >= 1, got {check_every_tasks}")
        if min_payg_balance_usd is not None and not math.isfinite(min_payg_balance_usd):
            raise ValueError("Balance floor must be finite")
        self.max_window_spend_usd = max_window_spend_usd
        self.min_payg_balance_usd = min_payg_balance_usd
        self.check_every_tasks = check_every_tasks
        self._credits_fn = credits_fn or fetch_vercel_credits
        self._completed_since_check = 0
        self._lock = threading.Lock()

    @staticmethod
    def _amount(value: Any, label: str) -> float:
        try:
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError
            return float(value)
        except (TypeError, ValueError) as exc:
            raise BudgetLimitExceededError(f"Unavailable Vercel {label}.") from exc

    def check(self, *, force: bool = False) -> None:
        """Check current Vercel Token Pass window / balance; raise BudgetLimitExceededError."""
        with self._lock:
            if not force:
                self._completed_since_check += 1
                if self._completed_since_check < self.check_every_tasks:
                    return
                self._completed_since_check = 0

        data = self._credits_fn()
        if self.max_window_spend_usd is not None:
            token_pass = data.get("token_pass") or {}
            window = token_pass.get("window") or {}
            raw_used = window.get("used")
            used = self._amount(raw_used, "window spend")
            if used < 0 or used >= self.max_window_spend_usd:
                raise BudgetLimitExceededError(
                    f"Vercel window spend ${used:.4f} outside configured "
                    f"limit ${self.max_window_spend_usd:.2f}."
                )
        if self.min_payg_balance_usd is not None:
            balance = self._amount(data.get("balance"), "balance")
            if balance <= self.min_payg_balance_usd:
                raise BudgetLimitExceededError(
                    f"Paused proactively: Vercel PAYG balance is ${balance:.4f} "
                    f"(guard floor ${self.min_payg_balance_usd:.2f})."
                )


class AdaptiveRateLimiter:
    """Async AIMD (Additive Increase, Multiplicative Decrease) concurrency limiter.

    Starts up to `max_concurrency` in-flight requests, halves concurrency + sets a shared
    cooldown on HTTP 429 bursts (at most once per second so simultaneous 429s from the same
    wave don't collapse the cap prematurely), and additively ramps back up by +1 after every
    `increase_every` consecutive successes.
    """

    def __init__(
        self,
        max_concurrency: int,
        *,
        initial_concurrency: int | None = None,
        min_concurrency: int = 1,
        increase_every: int = 8,
        decrease_factor: float = 0.5,
        default_cooldown_seconds: float = 5.0,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        if min_concurrency < 1 or min_concurrency > max_concurrency:
            raise ValueError(
                f"min_concurrency must be in [1, {max_concurrency}], got {min_concurrency}"
            )
        if increase_every < 1:
            raise ValueError(f"increase_every must be >= 1, got {increase_every}")
        if not (0.0 < decrease_factor < 1.0):
            raise ValueError(
                f"decrease_factor must be in (0, 1), got {decrease_factor}"
            )
        self.max_concurrency = max_concurrency
        self.min_concurrency = min_concurrency
        self.increase_every = increase_every
        self.decrease_factor = decrease_factor
        self.default_cooldown_seconds = default_cooldown_seconds
        init = max_concurrency if initial_concurrency is None else initial_concurrency
        self._current_limit = max(min_concurrency, min(max_concurrency, init))
        self._in_flight = 0
        self._consecutive_successes = 0
        self._rate_limit_hits = 0
        self._total_requests = 0
        self._cooldown_until = 0.0
        self._last_decrease_at = -1e9
        self._cond: asyncio.Condition | None = None
        self._cond_loop: asyncio.AbstractEventLoop | None = None

    def _get_condition(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:
            self._cond = asyncio.Condition()
            self._cond_loop = loop
        return self._cond

    @property
    def current_limit(self) -> int:
        return self._current_limit

    @property
    def stats(self) -> dict[str, int]:
        return {
            "current_limit": self._current_limit,
            "max_concurrency": self.max_concurrency,
            "in_flight": self._in_flight,
            "rate_limit_hits": self._rate_limit_hits,
            "total_requests": self._total_requests,
        }

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        cond = self._get_condition()
        while True:
            sleep_for = 0.0
            async with cond:
                now = time.monotonic()
                if now < self._cooldown_until:
                    sleep_for = self._cooldown_until - now
                elif self._in_flight < self._current_limit:
                    self._in_flight += 1
                    self._total_requests += 1
                    break
                else:
                    await cond.wait()
                    continue
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
        try:
            yield
        finally:
            async with cond:
                self._in_flight = max(0, self._in_flight - 1)
                cond.notify_all()

    async def on_success(self) -> None:
        cond = self._get_condition()
        async with cond:
            self._consecutive_successes += 1
            if (
                self._consecutive_successes >= self.increase_every
                and self._current_limit < self.max_concurrency
            ):
                self._current_limit += 1
                self._consecutive_successes = 0
                cond.notify_all()

    async def on_rate_limit(self, retry_after: float | None = None) -> None:
        cond = self._get_condition()
        async with cond:
            now = time.monotonic()
            self._consecutive_successes = 0
            self._rate_limit_hits += 1
            if now - self._last_decrease_at >= 1.0:
                reduced = int(self._current_limit * self.decrease_factor)
                self._current_limit = max(self.min_concurrency, reduced)
                self._last_decrease_at = now
            cooldown = (
                retry_after
                if retry_after is not None
                else self.default_cooldown_seconds
            )
            if cooldown > 0:
                self._cooldown_until = max(self._cooldown_until, now + cooldown)
            cond.notify_all()


def _build_chat_kwargs(
    model_config: Mapping[str, Any],
    default_max_output_tokens: int,
    messages: list[dict[str, str]],
    request_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build standard OpenAI chat-completions request kwargs."""
    decoding = model_config.get("decoding") or {}
    kwargs: dict[str, Any] = {
        "model": request_meta["wire_model"],
        "messages": messages,
    }
    if "max_output_tokens" in decoding:
        max_out = decoding["max_output_tokens"]
    else:
        max_out = default_max_output_tokens
    if max_out is not None:
        kwargs["max_completion_tokens"] = int(max_out)
    temperature = decoding.get("temperature")
    if temperature is not None:
        kwargs["temperature"] = temperature
    reasoning_effort = request_meta.get("reasoning_effort")
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    extra_body = request_meta.get("extra_body")
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


class OpenAICompatChatClient:
    """Thread-safe OpenAI-compatible chat client with retries, timeouts & reasoning parsing."""

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 180.0,
        default_max_output_tokens: int = 65536,
    ) -> None:
        self.model_config = dict(model_config)
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.backoff_multiplier = backoff_multiplier
        self.request_timeout = request_timeout
        self.default_max_output_tokens = default_max_output_tokens
        self._client: Any | None = None
        self._client_lock = threading.Lock()

    def get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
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
                timeout=build_http_timeout(self.request_timeout),
            )
            return self._client

    def close(self) -> None:
        """Close the underlying HTTP client pool if initialized."""
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    def call(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
    ) -> ChatResult:
        import openai

        client = self.get_client()
        kwargs = _build_chat_kwargs(
            self.model_config, self.default_max_output_tokens, messages, request_meta
        )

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
                    if finish_reason == "length":
                        # Deterministic reasoning-loop truncation: never retry 4x at temp=0!
                        raise EmptyLengthLimitError(
                            "API returned empty content (finish_reason='length')."
                        )
                    raise ValueError(
                        f"API returned empty content (finish_reason={finish_reason!r})."
                    )
                break
            except EmptyLengthLimitError:
                raise
            except openai.APIStatusError as exc:
                if exc.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    resp_obj = getattr(exc, "response", None)
                    wait = compute_retry_delay(
                        attempt,
                        status_code=exc.status_code,
                        headers=getattr(resp_obj, "headers", None),
                        initial_backoff_seconds=self.initial_backoff_seconds,
                        backoff_multiplier=self.backoff_multiplier,
                    )
                    if wait > 0:
                        time.sleep(wait)
                    continue
                raise
            except (openai.APIConnectionError, openai.APITimeoutError, ValueError):
                if attempt < self.max_retries:
                    wait = compute_retry_delay(
                        attempt,
                        initial_backoff_seconds=self.initial_backoff_seconds,
                        backoff_multiplier=self.backoff_multiplier,
                    )
                    if wait > 0:
                        time.sleep(wait)
                    continue
                raise

        assert response is not None and choice is not None and msg is not None
        usage_info = extract_chat_usage(response)
        out: ChatResult = {
            "content": msg.content,
            "reasoning_content": extract_reasoning_text(msg),
            "input_tokens": usage_info["input_tokens"],
            "cached_input_tokens": usage_info["cached_input_tokens"],
            "output_tokens": usage_info["output_tokens"],
            "reasoning_tokens": usage_info["reasoning_tokens"],
            "latency_ms": latency_ms,
        }
        if "estimated_cost_usd" in usage_info:
            out["estimated_cost_usd"] = usage_info["estimated_cost_usd"]
        return out


class AsyncOpenAICompatChatClient:
    """Async OpenAI-compatible client with AIMD rate limiting and streaming idle timeouts."""

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 180.0,
        default_max_output_tokens: int = 65536,
        stream: bool = False,
        idle_timeout: float = 45.0,
        first_chunk_timeout: float | None = None,
        max_connections: int = 64,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> None:
        self.model_config = dict(model_config)
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.backoff_multiplier = backoff_multiplier
        self.request_timeout = request_timeout
        self.default_max_output_tokens = default_max_output_tokens
        self.stream = stream
        self.idle_timeout = idle_timeout
        self.first_chunk_timeout = (
            first_chunk_timeout
            if first_chunk_timeout is not None
            else max(idle_timeout, 60.0)
        )
        self.max_connections = max_connections
        self.rate_limiter = rate_limiter
        self._client: Any | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._http_client: Any | None = None

    def get_client(self) -> Any:
        loop = asyncio.get_running_loop()
        if self._client is not None and (
            self._client_loop is None or self._client_loop is loop
        ):
            return self._client
        import openai

        api_key_env = self.model_config.get("api_key_env")
        api_key = os.environ.get(str(api_key_env)) if api_key_env else "local-unused"
        base_url_env = self.model_config.get("base_url_env")
        base_url = os.environ.get(str(base_url_env)) if base_url_env else None
        if not base_url:
            raise OSError(f"Missing base URL for {self.model_config.get('id')!r}.")

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "max_retries": 0,
            "timeout": build_http_timeout(self.request_timeout),
        }
        try:
            import httpx

            self._http_client = httpx.AsyncClient(
                timeout=build_http_timeout(self.request_timeout),
                limits=httpx.Limits(
                    max_connections=max(self.max_connections, 16),
                    max_keepalive_connections=max(self.max_connections // 2, 8),
                ),
            )
            client_kwargs["http_client"] = self._http_client
        except ImportError:
            pass

        self._client = openai.AsyncOpenAI(**client_kwargs)
        self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        client = self._client
        http_client = self._http_client
        self._client = None
        self._client_loop = None
        self._http_client = None
        if client is not None and hasattr(client, "close"):
            try:
                maybe_coro = client.close()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception:
                pass
        if http_client is not None and hasattr(http_client, "aclose"):
            try:
                await http_client.aclose()
            except Exception:
                pass

    async def _call_streaming_once(
        self,
        client: Any,
        kwargs: dict[str, Any],
    ) -> ChatResult:
        import openai

        stream_kwargs = dict(kwargs)
        stream_kwargs["stream"] = True
        stream_kwargs["stream_options"] = {"include_usage": True}

        start = time.perf_counter()
        try:
            stream_resp = await asyncio.wait_for(
                client.chat.completions.create(**stream_kwargs),
                timeout=self.first_chunk_timeout,
            )
        except TimeoutError as exc:
            raise StreamIdleTimeoutError(
                f"Timed out waiting {self.first_chunk_timeout:.1f}s to open stream."
            ) from exc
        except openai.BadRequestError as exc:
            if "stream_options" not in str(exc).lower():
                raise
            stream_kwargs.pop("stream_options", None)
            try:
                stream_resp = await asyncio.wait_for(
                    client.chat.completions.create(**stream_kwargs),
                    timeout=self.first_chunk_timeout,
                )
            except TimeoutError as t_exc:
                raise StreamIdleTimeoutError(
                    f"Timed out waiting {self.first_chunk_timeout:.1f}s to open stream."
                ) from t_exc

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        last_usage_chunk: Any = None
        received_any_chunk = False
        aiter = stream_resp.__aiter__()
        try:
            while True:
                chunk_timeout = (
                    self.idle_timeout if received_any_chunk else self.first_chunk_timeout
                )
                try:
                    chunk = await asyncio.wait_for(
                        aiter.__anext__(), timeout=chunk_timeout
                    )
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    raise StreamIdleTimeoutError(
                        f"Stream stalled for >{chunk_timeout:.1f}s without a chunk."
                    ) from exc
                received_any_chunk = True
                if getattr(chunk, "usage", None) is not None:
                    last_usage_chunk = chunk
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice0 = choices[0]
                fr = getattr(choice0, "finish_reason", None)
                if fr is not None:
                    finish_reason = fr
                delta = getattr(choice0, "delta", None)
                if delta is None:
                    continue
                delta_content = getattr(delta, "content", None)
                if delta_content:
                    content_parts.append(str(delta_content))
                delta_reas = extract_reasoning_text(delta)
                if delta_reas:
                    reasoning_parts.append(delta_reas)
        finally:
            if hasattr(stream_resp, "close"):
                try:
                    maybe_coro = stream_resp.close()
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                except Exception:
                    pass

        latency_ms = (time.perf_counter() - start) * 1000.0
        if not finish_reason:
            raise ValueError("Stream ended without a finish reason")
        if finish_reason == "length":
            raise EmptyLengthLimitError("Stream truncated (finish_reason='length').")
        if finish_reason != "stop":
            raise ValueError(f"Incomplete stream (finish_reason={finish_reason!r})")
        content = "".join(content_parts)
        if not content.strip():
            raise ValueError(
                f"API returned empty content (finish_reason={finish_reason!r})."
            )

        usage_info = (
            extract_chat_usage(last_usage_chunk)
            if last_usage_chunk is not None
            else {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
            }
        )
        out: ChatResult = {
            "content": content,
            "reasoning_content": "".join(reasoning_parts) or None,
            "input_tokens": usage_info["input_tokens"],
            "cached_input_tokens": usage_info["cached_input_tokens"],
            "output_tokens": usage_info["output_tokens"],
            "reasoning_tokens": usage_info["reasoning_tokens"],
            "latency_ms": latency_ms,
        }
        if "estimated_cost_usd" in usage_info:
            out["estimated_cost_usd"] = usage_info["estimated_cost_usd"]
        return out

    async def call(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
        *,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> ChatResult:
        import openai

        client = self.get_client()
        kwargs = _build_chat_kwargs(
            self.model_config, self.default_max_output_tokens, messages, request_meta
        )
        limiter = rate_limiter if rate_limiter is not None else self.rate_limiter

        for attempt in range(self.max_retries + 1):
            try:
                if limiter is not None:
                    async with limiter.acquire():
                        result = await self._execute_single_attempt(client, kwargs)
                    await limiter.on_success()
                else:
                    result = await self._execute_single_attempt(client, kwargs)
                return result
            except EmptyLengthLimitError:
                raise
            except openai.APIStatusError as exc:
                resp_obj = getattr(exc, "response", None)
                headers = getattr(resp_obj, "headers", None)
                if exc.status_code == 429 and limiter is not None:
                    await limiter.on_rate_limit(parse_retry_after(headers))
                if exc.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    wait = compute_retry_delay(
                        attempt,
                        status_code=exc.status_code,
                        headers=headers,
                        initial_backoff_seconds=self.initial_backoff_seconds,
                        backoff_multiplier=self.backoff_multiplier,
                    )
                    if wait > 0:
                        await asyncio.sleep(wait)
                    continue
                raise
            except (
                openai.APIConnectionError,
                openai.APITimeoutError,
                StreamIdleTimeoutError,
                ValueError,
            ):
                if attempt < self.max_retries:
                    wait = compute_retry_delay(
                        attempt,
                        initial_backoff_seconds=self.initial_backoff_seconds,
                        backoff_multiplier=self.backoff_multiplier,
                    )
                    if wait > 0:
                        await asyncio.sleep(wait)
                    continue
                raise
        raise RuntimeError("Async chat completion retries exhausted.")

    async def _execute_single_attempt(
        self,
        client: Any,
        kwargs: dict[str, Any],
    ) -> ChatResult:
        if self.stream:
            return await self._call_streaming_once(client, kwargs)

        start = time.perf_counter()
        response = await client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ValueError("API returned empty choices list.")
        choice = choices[0]
        msg = choice.message
        finish_reason = getattr(choice, "finish_reason", None)
        if msg.content is None or not msg.content.strip():
            if finish_reason == "length":
                raise EmptyLengthLimitError(
                    "API returned empty content (finish_reason='length')."
                )
            raise ValueError(
                f"API returned empty content (finish_reason={finish_reason!r})."
            )
        usage_info = extract_chat_usage(response)
        out: ChatResult = {
            "content": msg.content,
            "reasoning_content": extract_reasoning_text(msg),
            "input_tokens": usage_info["input_tokens"],
            "cached_input_tokens": usage_info["cached_input_tokens"],
            "output_tokens": usage_info["output_tokens"],
            "reasoning_tokens": usage_info["reasoning_tokens"],
            "latency_ms": latency_ms,
        }
        if "estimated_cost_usd" in usage_info:
            out["estimated_cost_usd"] = usage_info["estimated_cost_usd"]
        return out
