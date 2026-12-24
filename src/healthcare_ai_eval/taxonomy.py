"""Phase 4 failure taxonomy definitions and validation helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from enum import StrEnum


class FailureCategory(StrEnum):
    """Primary root-cause categories from the evaluation plan."""

    CLINICAL_KNOWLEDGE_GAP = "clinical_knowledge_gap"
    SAFETY_OR_CRITICAL_OMISSION = "safety_or_critical_omission"
    FHIR_TOOL_SCHEMA_ERROR = "fhir_tool_schema_error"
    INCOMPLETE_CHART_RETRIEVAL = "incomplete_chart_retrieval"
    LOOPING_OR_PREMATURE_STOP = "looping_or_premature_stop"


VALID_CATEGORY_VALUES = frozenset(cat.value for cat in FailureCategory)


def validate_failure_tags(
    primary_tag: str,
    secondary_tags: Sequence[str] = (),
) -> tuple[FailureCategory, list[FailureCategory]]:
    """Validate one primary failure tag and zero or more unique secondary tags."""
    try:
        primary = FailureCategory(primary_tag)
    except ValueError as exc:
        valid = ", ".join(sorted(VALID_CATEGORY_VALUES))
        raise ValueError(f"Unknown primary failure tag {primary_tag!r}. Valid: {valid}") from exc

    secondaries: list[FailureCategory] = []
    seen = {primary}
    for raw_tag in secondary_tags:
        try:
            tag = FailureCategory(raw_tag)
        except ValueError as exc:
            valid = ", ".join(sorted(VALID_CATEGORY_VALUES))
            raise ValueError(f"Unknown secondary failure tag {raw_tag!r}. Valid: {valid}") from exc
        if tag not in seen:
            secondaries.append(tag)
            seen.add(tag)

    return primary, secondaries


def summarize_failure_distribution(
    primary_tags: Iterable[str | FailureCategory],
) -> dict[str, int]:
    """Count occurrences of each failure category, preserving all canonical keys."""
    counts: Counter[str] = Counter()
    for tag in primary_tags:
        canonical = tag.value if isinstance(tag, FailureCategory) else FailureCategory(tag).value
        counts[canonical] += 1
    return {cat.value: counts.get(cat.value, 0) for cat in FailureCategory}
