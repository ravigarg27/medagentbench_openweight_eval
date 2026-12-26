from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from healthcare_ai_eval.schemas import (
    FailureAuditRecord,
    GradingResult,
    ToolCallRecord,
    TrajectoryRecord,
    TurnRecord,
    append_jsonl,
    load_jsonl,
    make_trace_id,
)


class TestSchemas(unittest.TestCase):
    def test_trajectory_jsonl_roundtrip(self) -> None:
        record = TrajectoryRecord(
            run_id="smoke-001",
            benchmark="medagentbench",
            task_id="task-42",
            model_id="medgemma-2-26b-moe",
            replicate=0,
            specialty="cardiology",
            decoding={"temperature": 0.0, "max_output_tokens": 4096},
            turns=[
                TurnRecord(
                    turn_index=0,
                    role="assistant",
                    content="Querying labs.",
                    tool_calls=[
                        ToolCallRecord(
                            name="fhir_get",
                            arguments={"resource": "Observation", "patient": "P1"},
                            response_status="200",
                            response_payload="{}",
                            latency_ms=120.5,
                        )
                    ],
                    input_tokens=500,
                    output_tokens=60,
                    latency_ms=340.0,
                )
            ],
            final_output="Ordered follow-up.\u2028Second line.\u2029Third line.",
            total_input_tokens=500,
            total_output_tokens=60,
            total_latency_ms=340.0,
            estimated_cost_usd=0.004,
            dua_restricted=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runs" / "smoke.jsonl"
            append_jsonl(path, record)
            # U+2028 / U+2029 must be escaped so even .splitlines() reads a single JSON line
            raw_lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 1)
            loaded = load_jsonl(path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].task_id, "task-42")
        self.assertEqual(
            loaded[0].final_output,
            "Ordered follow-up.\u2028Second line.\u2029Third line.",
        )
        self.assertEqual(loaded[0].turns[0].tool_calls[0].name, "fhir_get")
        self.assertAlmostEqual(loaded[0].estimated_cost_usd, 0.004)
        self.assertEqual(
            loaded[0].trace_id,
            make_trace_id("smoke-001", "medagentbench", "task-42", "medgemma-2-26b-moe", 0),
        )

    def test_matching_trace_id_across_records(self) -> None:
        traj = TrajectoryRecord(
            run_id="r1",
            benchmark="physicianbench",
            task_id="pb-07",
            model_id="kimi-k3.1-pro",
            replicate=2,
            dua_restricted=True,
        )
        grade = GradingResult(
            run_id="r1",
            benchmark="physicianbench",
            task_id="pb-07",
            model_id="kimi-k3.1-pro",
            replicate=2,
            passed=False,
            score=0.25,
        )
        audit = FailureAuditRecord(
            run_id="r1",
            benchmark="physicianbench",
            task_id="pb-07",
            model_id="kimi-k3.1-pro",
            replicate=2,
            passed=False,
            primary_failure_tag="incomplete_chart_retrieval",
        )
        expected = "r1:physicianbench:pb-07:kimi-k3.1-pro:r2"
        self.assertEqual(traj.trace_id, expected)
        self.assertEqual(grade.trace_id, expected)
        self.assertEqual(audit.trace_id, expected)
