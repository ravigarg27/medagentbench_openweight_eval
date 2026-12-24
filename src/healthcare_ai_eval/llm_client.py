"""Shared OpenAI-compatible model routing, ZDR payload, retry, and cost helpers."""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

ChatResult = dict[str, Any]
ChatFn = Callable[[list[dict[str, str]], dict[str, Any]], ChatResult]
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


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


class OpenAICompatChatClient:
    """Reusable OpenAI-compatible chat client with explicit retries, timeout & reasoning parsing."""

    def __init__(
        self,
        model_config: Mapping[str, Any],
        *,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        backoff_multiplier: float = 2.0,
        request_timeout: float = 180.0,
        default_max_output_tokens: int = 16384,
    ) -> None:
        self.model_config = dict(model_config)
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.backoff_multiplier = backoff_multiplier
        self.request_timeout = request_timeout
        self.default_max_output_tokens = default_max_output_tokens
        self._client: Any | None = None

    def get_client(self) -> Any:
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

    def call(
        self,
        messages: list[dict[str, str]],
        request_meta: dict[str, Any],
    ) -> ChatResult:
        import openai

        client = self.get_client()
        decoding = self.model_config.get("decoding") or {}
        kwargs: dict[str, Any] = {
            "model": request_meta["wire_model"],
            "messages": messages,
            "max_completion_tokens": decoding.get(
                "max_output_tokens", self.default_max_output_tokens
            ),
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
                    if exc.status_code == 429 and self.initial_backoff_seconds > 0:
                        retry_after = None
                        resp_obj = getattr(exc, "response", None)
                        headers = getattr(resp_obj, "headers", None)
                        if headers is not None:
                            raw_ra = headers.get("retry-after")
                            if raw_ra is not None:
                                try:
                                    retry_after = min(float(raw_ra) + 1.0, 120.0)
                                except (TypeError, ValueError):
                                    retry_after = None
                        wait = (
                            retry_after
                            if retry_after is not None
                            else max(wait, 15.0 * (self.backoff_multiplier**attempt))
                        )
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

        out: ChatResult = {
            "content": msg.content,
            "reasoning_content": extract_reasoning_text(msg),
            "input_tokens": in_tok,
            "cached_input_tokens": cached_in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "latency_ms": latency_ms,
        }
        if usage_cost is not None:
            out["estimated_cost_usd"] = float(usage_cost)
        return out
