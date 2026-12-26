"""Token pricing for model runs, direct judging and discounted batches."""

from collections.abc import Mapping
from typing import Any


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
    return mult * estimate_cost_usd(
        {},
        {"pricing": {"input_per_1m": in_rate, "output_per_1m": out_rate}},
        input_tokens,
        output_tokens,
    )
