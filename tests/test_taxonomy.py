from __future__ import annotations

import unittest

from healthcare_ai_eval.taxonomy import (
    FailureCategory,
    summarize_failure_distribution,
    validate_failure_tags,
)


class TestTaxonomy(unittest.TestCase):
    def test_validate_failure_tags(self) -> None:
        primary, secondaries = validate_failure_tags(
            "incomplete_chart_retrieval",
            ["safety_or_critical_omission", "incomplete_chart_retrieval"],
        )
        self.assertEqual(primary, FailureCategory.INCOMPLETE_CHART_RETRIEVAL)
        self.assertEqual(secondaries, [FailureCategory.SAFETY_OR_CRITICAL_OMISSION])

        with self.assertRaises(ValueError):
            validate_failure_tags("not_a_real_category")

    def test_summarize_distribution(self) -> None:
        dist = summarize_failure_distribution(
            [
                FailureCategory.CLINICAL_KNOWLEDGE_GAP,
                "fhir_tool_schema_error",
                "fhir_tool_schema_error",
            ]
        )
        self.assertEqual(dist["clinical_knowledge_gap"], 1)
        self.assertEqual(dist["fhir_tool_schema_error"], 2)
        self.assertEqual(dist["looping_or_premature_stop"], 0)
        self.assertEqual(len(dist), len(FailureCategory))
