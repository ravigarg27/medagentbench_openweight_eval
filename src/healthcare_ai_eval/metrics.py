"""Pure-Python evaluation metrics and statistical tests (stdlib-only)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from healthcare_ai_eval.schemas import GradingResult, TrajectoryRecord


def pass_at_1(outcomes: Sequence[bool]) -> float:
    """Mean single-run pass rate."""
    if not outcomes:
        return 0.0
    return sum(1 for ok in outcomes if ok) / len(outcomes)


def pass_power_k(task_runs: Mapping[str, Sequence[bool]]) -> float:
    """Compute pass^k: fraction of tasks that passed on every replicate run.

    Raises ValueError if non-empty tasks have inconsistent replicate counts.
    """
    if not task_runs:
        return 0.0
    all_passed = 0
    counted = 0
    expected_k: int | None = None
    for task_id, runs in task_runs.items():
        if not runs:
            continue
        if expected_k is None:
            expected_k = len(runs)
        elif len(runs) != expected_k:
            raise ValueError(
                f"Inconsistent replicate count for task {task_id!r}: "
                f"expected {expected_k}, got {len(runs)}"
            )
        counted += 1
        if all(runs):
            all_passed += 1
    return (all_passed / counted) if counted else 0.0


def wilson_ci(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return Wilson score confidence interval (low, high) for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n inclusive")

    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half_width)
    high = 1.0 if successes == n else min(1.0, center + half_width)
    return (low, high)


def mcnemar_test(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> dict[str, float | int]:
    """Paired McNemar test returning discordant counts, chi-square, and exact two-sided p-value."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("outcomes_a and outcomes_b must have equal length")

    b = sum(1 for a, c in zip(outcomes_a, outcomes_b, strict=True) if a and not c)
    c = sum(1 for a, c in zip(outcomes_a, outcomes_b, strict=True) if not a and c)
    return mcnemar_counts(b, c)


def mcnemar_counts(b: int, c: int) -> dict[str, float | int]:
    """Exact paired test from the two off-diagonal cells of a matched binary table."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts cannot be negative")
    discordant = b + c

    if discordant == 0:
        return {"b": 0, "c": 0, "chi2_corrected": 0.0, "exact_p_value": 1.0}

    chi2_corrected = ((abs(b - c) - 1.0) ** 2) / discordant if abs(b - c) > 0 else 0.0

    # Exact two-sided binomial test with p = 0.5 (overflow-safe for large discordant counts)
    k = min(b, c)
    if discordant <= 500:
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (2**discordant)
    else:
        log_two = math.log(2.0)
        lg_n = math.lgamma(discordant + 1)
        log_terms = [
            lg_n - math.lgamma(i + 1) - math.lgamma(discordant - i + 1) - discordant * log_two
            for i in range(k + 1)
        ]
        max_log = max(log_terms)
        tail = math.exp(max_log) * sum(math.exp(lt - max_log) for lt in log_terms)
    exact_p = min(1.0, 2.0 * tail)
    return {
        "b": b,
        "c": c,
        "chi2_corrected": chi2_corrected,
        "exact_p_value": exact_p,
    }


def cohens_kappa(labels_a: Sequence[object], labels_b: Sequence[object]) -> float:
    """Compute Cohen's kappa agreement between two raters/judges."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have equal length")
    n = len(labels_a)
    if n == 0:
        return 0.0

    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    all_labels = set(counts_a) | set(counts_b)
    expected = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in all_labels)

    if math.isclose(1.0 - expected, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0
    return (observed - expected) / (1.0 - expected)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Assign 1-based average ranks (handling ties)."""
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    n = len(scores_a)
    if n < 2:
        return 0.0

    ranks_a = _average_ranks(scores_a)
    ranks_b = _average_ranks(scores_b)
    mean_a = sum(ranks_a) / n
    mean_b = sum(ranks_b) / n

    cov = sum((ra - mean_a) * (rb - mean_b) for ra, rb in zip(ranks_a, ranks_b, strict=True))
    var_a = sum((ra - mean_a) ** 2 for ra in ranks_a)
    var_b = sum((rb - mean_b) ** 2 for rb in ranks_b)
    denom = math.sqrt(var_a * var_b)
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return 0.0
    return cov / denom


def cost_per_successful_task(
    trajectories: Sequence[TrajectoryRecord],
    results: Sequence[GradingResult],
) -> float | None:
    """Return USD spend divided by passing runs, strictly aligned by `trace_id`.

    Sums all trajectory costs sharing a graded `trace_id` (preserving retry spend),
    includes spend from ungraded errored trajectories in the same
    `(run_id, benchmark, model_id)` slice(s), and rejects duplicate `trace_id`s
    in `results`.
    """
    if not results:
        return None
    cost_by_id: dict[str, float] = {}
    for traj in trajectories:
        cost_by_id[traj.trace_id] = cost_by_id.get(traj.trace_id, 0.0) + traj.estimated_cost_usd

    seen_result_ids: set[str] = set()
    duplicates: list[str] = []
    for res in results:
        if res.trace_id in seen_result_ids:
            duplicates.append(res.trace_id)
        seen_result_ids.add(res.trace_id)
    if duplicates:
        raise ValueError(f"Duplicate GradingResult trace_id(s): {duplicates[:3]}")

    missing = [r.trace_id for r in results if r.trace_id not in cost_by_id]
    if missing:
        raise ValueError(
            f"GradingResult trace_id(s) not found in trajectories: {missing[:3]}"
        )
    successes = sum(1 for r in results if r.passed)
    if successes == 0:
        return None

    slices = {(r.run_id, r.benchmark, r.model_id) for r in results}
    total_cost = sum(cost_by_id[r.trace_id] for r in results)
    for traj in trajectories:
        if (
            traj.error is not None
            and traj.trace_id not in seen_result_ids
            and (traj.run_id, traj.benchmark, traj.model_id) in slices
        ):
            total_cost += traj.estimated_cost_usd
    return total_cost / successes
