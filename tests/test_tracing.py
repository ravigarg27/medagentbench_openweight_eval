from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.runners.healthbench import (
    HealthBenchRunner,
)
from healthcare_ai_eval.schemas import (
    GradingResult,
    ToolCallRecord,
    TrajectoryRecord,
    TurnRecord,
    append_jsonl,
)
from healthcare_ai_eval.tracing import (
    LangfuseTraceSink,
    LocalJsonlTraceSink,
    export_traces_html,
    validate_local_host,
)


class TestTracing(unittest.TestCase):
    def test_dua_blocks_non_local_hosts(self) -> None:
        validate_local_host("http://localhost:3000", dua_restricted=True)
        validate_local_host("http://127.0.0.1:3000", dua_restricted=True)
        validate_local_host("http://[::1]:3000", dua_restricted=True)
        validate_local_host("https://cloud.langfuse.com", dua_restricted=False)

        with self.assertRaises(PermissionError):
            validate_local_host("https://cloud.langfuse.com", dua_restricted=True)

        sink = LangfuseTraceSink(host="https://cloud.langfuse.com")
        traj = TrajectoryRecord(
            run_id="r1",
            benchmark="physicianbench",
            task_id="pb-01",
            model_id="medgemma-2-26b-moe",
            dua_restricted=True,
        )
        with self.assertRaises(PermissionError):
            sink.record_trajectory(traj)

        grade = GradingResult(
            run_id="r1",
            benchmark="physicianbench",
            task_id="pb-01",
            model_id="medgemma-2-26b-moe",
            passed=True,
            score=1.0,
        )
        with self.assertRaises(PermissionError):
            sink.record_grade(grade, dua_restricted=True)

    def test_local_jsonl_sink_and_html_export(self) -> None:
        traj = TrajectoryRecord(
            run_id="smoke-01",
            benchmark="physicianbench",
            task_id="pb-02",
            model_id="medgemma-2-26b-moe",
            dua_restricted=True,
            turns=[
                TurnRecord(
                    turn_index=0,
                    role="assistant",
                    content="Checked <script>alert(1)</script> note.",
                    reasoning_content="Need renal labs before dosing.",
                    tool_calls=[
                        ToolCallRecord(
                            name="fhir_get",
                            arguments={"resource": "Observation"},
                            response_status="200",
                            response_payload='{"value": 1.2}',
                        )
                    ],
                    input_tokens=100,
                    output_tokens=20,
                    reasoning_tokens=15,
                    latency_ms=250.0,
                )
            ],
            final_output="Recommend follow-up labs.",
            total_input_tokens=100,
            total_output_tokens=20,
            total_reasoning_tokens=15,
            total_latency_ms=250.0,
            estimated_cost_usd=0.002,
        )
        grade = GradingResult(
            run_id="smoke-01",
            benchmark="physicianbench",
            task_id="pb-02",
            model_id="medgemma-2-26b-moe",
            passed=False,
            score=0.4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sink = LocalJsonlTraceSink(tmp / "traces")
            sink.record_trajectory(traj)
            sink.record_grade(grade, dua_restricted=True)

            jsonl_path = tmp / "traces" / "physicianbench" / "smoke-01.jsonl"
            grades_path = tmp / "traces" / "physicianbench" / "smoke-01.grades.jsonl"
            html_path = tmp / "viewer.html"
            export_traces_html([traj], html_path, grades={traj.trace_id: grade})
            html_text = html_path.read_text(encoding="utf-8")

            self.assertIn(traj.trace_id, html_text)
            self.assertIn("DUA-RESTRICTED RECORD", html_text)
            self.assertIn("fhir_get", html_text)
            self.assertIn("FAIL (0.40)", html_text)
            self.assertIn("15 reasoning", html_text)
            self.assertNotIn("<script>alert(1)</script>", html_text)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_text)

            # Reasoning tokens still show even when reasoning_content is hidden (None)
            hidden_reas_traj = TrajectoryRecord(
                run_id="smoke-01",
                benchmark="healthbench_professional",
                task_id="hb-01",
                model_id="muse-spark-open",
                turns=[
                    TurnRecord(
                        turn_index=0,
                        role="assistant",
                        content="Answer.",
                        reasoning_content=None,
                        input_tokens=50,
                        output_tokens=10,
                        reasoning_tokens=320,
                    )
                ],
                final_output="Answer.",
                total_input_tokens=50,
                total_output_tokens=10,
                total_reasoning_tokens=320,
            )
            hidden_html = tmp / "hidden_reas.html"
            export_traces_html([hidden_reas_traj], hidden_html)
            self.assertIn("320 reasoning", hidden_html.read_text(encoding="utf-8"))

            cli_html = tmp / "cli_viewer.html"
            exit_code = cli_main(
                [
                    "export-traces",
                    "--input",
                    str(jsonl_path),
                    "--grades",
                    str(grades_path),
                    "--output",
                    str(cli_html),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(cli_html.is_file())
            cli_html_text = cli_html.read_text(encoding="utf-8")
            self.assertIn(traj.trace_id, cli_html_text)
            self.assertIn("FAIL (0.40)", cli_html_text)

    def test_langfuse_sink_emits_spans_scores_and_push_traces_cli(self) -> None:
        mock_lf = mock.MagicMock()
        mock_lf.create_trace_id.side_effect = (
            lambda seed: hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]
        )
        tool_span = mock.MagicMock()
        mock_lf.start_observation.return_value = tool_span

        sink = LangfuseTraceSink(host="http://localhost:3000", client=mock_lf)
        traj = TrajectoryRecord(
            run_id="smoke-lf",
            benchmark="medagentbench",
            task_id="task1_1",
            model_id="gemma-4-26b-a4b",
            turns=[
                TurnRecord(turn_index=0, role="user", content="Find MRN."),
                TurnRecord(
                    turn_index=1,
                    role="assistant",
                    content="GET http://localhost:8080/fhir/Patient?family=Stafford",
                    reasoning_content="Query Patient resource.",
                    tool_calls=[
                        ToolCallRecord(
                            name="GET",
                            arguments={"url": "http://localhost:8080/fhir/Patient?family=Stafford"},
                            response_status="200",
                            response_payload='{"entry": []}',
                            latency_ms=12.0,
                        )
                    ],
                    input_tokens=200,
                    output_tokens=30,
                    reasoning_tokens=15,
                    latency_ms=80.0,
                ),
            ],
            final_output='["S6534835"]',
            total_input_tokens=200,
            total_output_tokens=30,
            total_reasoning_tokens=15,
            total_latency_ms=80.0,
            estimated_cost_usd=0.001,
        )
        grade = GradingResult(
            run_id="smoke-lf",
            benchmark="medagentbench",
            task_id="task1_1",
            model_id="gemma-4-26b-a4b",
            passed=True,
            score=1.0,
            length_adjusted_score=0.95,
            details={"status": "completed"},
        )

        sink.record_trajectory(traj)
        sink.record_grade(grade, dua_restricted=False)

        expected_lf_id = hashlib.sha256(traj.trace_id.encode("utf-8")).hexdigest()[:32]
        # Root agent observation + 1 assistant generation observation
        self.assertEqual(mock_lf.start_as_current_observation.call_count, 2)
        root_kwargs = mock_lf.start_as_current_observation.call_args_list[0].kwargs
        self.assertEqual(root_kwargs["trace_context"], {"trace_id": expected_lf_id})
        self.assertEqual(root_kwargs["as_type"], "agent")
        gen_kwargs = mock_lf.start_as_current_observation.call_args_list[1].kwargs
        self.assertEqual(gen_kwargs["as_type"], "generation")
        # Non-overlapping visible output (30 - 15 = 15) + reasoning (15) -> total = 230
        self.assertEqual(
            gen_kwargs["usage_details"],
            {"input": 200, "output": 15, "reasoning": 15, "total": 230},
        )
        # Tool observation created and ended
        mock_lf.start_observation.assert_called_once()
        tool_span.end.assert_called_once()
        # 3 scores with deterministic score_id (idempotent on re-grade / re-push)
        self.assertEqual(mock_lf.create_score.call_count, 3)
        score_ids = set()
        for call in mock_lf.create_score.call_args_list:
            self.assertEqual(call.kwargs["trace_id"], expected_lf_id)
            self.assertTrue(call.kwargs["score_id"].startswith(f"{expected_lf_id}:"))
            score_ids.add(call.kwargs["score_id"])
        self.assertEqual(len(score_ids), 3)
        self.assertEqual(mock_lf.flush.call_count, 2)

        # Multi-turn HealthBench historical assistant turns must NOT emit fake GENERATION spans
        mock_lf.reset_mock()
        hb_multi = TrajectoryRecord(
            run_id="hb-multi",
            benchmark="healthbench_professional",
            task_id="hb-1",
            model_id="deepseek-v4.1-flash-1214",
            turns=[
                TurnRecord(turn_index=0, role="user", content="Initial question."),
                TurnRecord(turn_index=1, role="assistant", content="Prior prompt reply."),
                TurnRecord(turn_index=2, role="user", content="Follow-up question."),
                TurnRecord(
                    turn_index=3,
                    role="assistant",
                    content="Evaluated model answer.",
                    input_tokens=300,
                    output_tokens=40,
                    latency_ms=100.0,
                ),
            ],
            final_output="Evaluated model answer.",
            total_input_tokens=300,
            total_output_tokens=40,
            total_latency_ms=100.0,
        )
        sink.record_trajectory(hb_multi)
        # Exactly 1 root AGENT + 1 GENERATION (for turn 3 only, NOT historical turn 1)
        self.assertEqual(mock_lf.start_as_current_observation.call_count, 2)
        hb_gen_kwargs = mock_lf.start_as_current_observation.call_args_list[1].kwargs
        self.assertEqual(hb_gen_kwargs["output"], "Evaluated model answer.")
        self.assertEqual(len(hb_gen_kwargs["input"]), 3)

        # Transient trace_sink error must NOT abort run_matrix, while PermissionError MUST abort
        class BrokenSink(LangfuseTraceSink):
            def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
                raise ConnectionError("langfuse-lite restarted")

        class BlockedSink(LangfuseTraceSink):
            def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
                raise PermissionError("DUA host blocked")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hb_path = self._hb_path()
            if hb_path.is_file():
                cfg = {"id": "m", "enabled": True}
                r_ok = HealthBenchRunner(
                    runs_dir=tmp / "runs",
                    dataset_path=hb_path,
                    model_config=cfg,
                    chat_fn=lambda m, meta: {"content": "ok"},
                    trace_sink=BrokenSink(),
                )
                tids = r_ok.load_tasks(limit=2)
                out = r_ok.run_matrix(run_id="sink-warn", task_ids=tids, model_id="m")
                self.assertEqual(len(out), 2)
                with self.assertRaises(ValueError):
                    r_ok.checkpoint_path("../escape", "m")

                r_blocked = HealthBenchRunner(
                    runs_dir=tmp / "runs2",
                    dataset_path=hb_path,
                    model_config=cfg,
                    chat_fn=lambda m, meta: {"content": "ok"},
                    trace_sink=BlockedSink(),
                )
                r_blocked.load_tasks(limit=1)
                with self.assertRaises(PermissionError):
                    r_blocked.run_matrix(run_id="sink-perm", task_ids=tids[:1], model_id="m")

            # CLI `push-traces` blocks non-local hosts for DUA records
            dua_traj = TrajectoryRecord(
                run_id="pb-1",
                benchmark="physicianbench",
                task_id="pb-01",
                model_id="gemma-4-26b-a4b",
                dua_restricted=True,
            )
            jsonl_path = tmp / "pb.jsonl"
            append_jsonl(jsonl_path, dua_traj)
            with self.assertRaises(PermissionError):
                cli_main(
                    [
                        "push-traces",
                        "--input",
                        str(jsonl_path),
                        "--host",
                        "https://cloud.langfuse.com",
                        "--skip-health-check",
                    ]
                )

    def _hb_path(self) -> Path:
        repo_root = Path(__file__).resolve().parent.parent
        return (
            repo_root
            / "data"
            / "healthbench_professional"
            / "healthbench_professional_eval.jsonl"
        )
