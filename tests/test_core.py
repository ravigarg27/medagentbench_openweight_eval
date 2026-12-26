"""Unit tests for healthcare-ai-eval core modules and HealthBench runner."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from healthcare_ai_eval.cli import _load_env_file
from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.graders.medagentbench import (
    MedAgentBenchGrader,
    extract_medagentbench_outcome,
    summarize_medagentbench_grades,
)
from healthcare_ai_eval.healthbench_adapter import (
    OPENAI_SYSTEM_MESSAGE_API,
    convert_healthbench_professional_file,
    load_healthbench_professional,
    prepare_openai_batch_grading_jsonl,
)
from healthcare_ai_eval.llm_client import extract_reasoning_text
from healthcare_ai_eval.metrics import (
    cohens_kappa,
    cost_per_successful_task,
    mcnemar_test,
    pass_at_1,
    pass_power_k,
    spearman_rank_correlation,
    wilson_ci,
)
from healthcare_ai_eval.runners.healthbench import (
    HealthBenchRunner,
    build_extra_body,
    load_model_config,
)
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_MEDAGENTBENCH_DATA,
    DEFAULT_MEDAGENTBENCH_FUNCS,
    MedAgentBenchRunner,
    load_medagentbench_tasks,
    normalize_fhir_api_base,
)
from healthcare_ai_eval.runners.physicianbench import PhysicianBenchRunner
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
from healthcare_ai_eval.taxonomy import (
    FailureCategory,
    summarize_failure_distribution,
    validate_failure_tags,
)
from healthcare_ai_eval.tracing import (
    LangfuseTraceSink,
    LocalJsonlTraceSink,
    export_traces_html,
    validate_local_host,
)

_HAS_YAML = importlib.util.find_spec("yaml") is not None
_HAS_HTTPX = importlib.util.find_spec("httpx") is not None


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


class TestMetrics(unittest.TestCase):
    def test_pass_rates(self) -> None:
        self.assertAlmostEqual(pass_at_1([True, False, True, True]), 0.75)
        self.assertAlmostEqual(pass_at_1([]), 0.0)
        self.assertAlmostEqual(
            pass_power_k(
                {
                    "t1": [True, True, True],
                    "t2": [True, False, True],
                    "t3": [False, False, False],
                }
            ),
            1.0 / 3.0,
        )
        with self.assertRaises(ValueError):
            pass_power_k({"t1": [True, True, True], "t2": [True]})

    def test_wilson_ci(self) -> None:
        low, high = wilson_ci(46, 100)
        self.assertGreater(low, 0.36)
        self.assertLess(low, 0.37)
        self.assertGreater(high, 0.55)
        self.assertLess(high, 0.57)

        self.assertEqual(wilson_ci(0, 100)[0], 0.0)
        self.assertEqual(wilson_ci(100, 100)[1], 1.0)

    def test_mcnemar_test(self) -> None:
        # Zero discordant pairs
        same = mcnemar_test([True, False, True], [True, False, True])
        self.assertEqual(same["b"], 0)
        self.assertEqual(same["c"], 0)
        self.assertAlmostEqual(same["exact_p_value"], 1.0)

        # Strongly asymmetric: b=10, c=0 -> exact p = 2 / 2^10 = 2 / 1024
        res = mcnemar_test([True] * 10 + [False] * 5, [False] * 15)
        self.assertEqual(res["b"], 10)
        self.assertEqual(res["c"], 0)
        self.assertAlmostEqual(res["exact_p_value"], 2.0 / 1024.0)

        # Large discordant count (>= 1024) must not overflow float conversion
        large_sym = mcnemar_test(
            [True] * 600 + [False] * 600,
            [False] * 600 + [True] * 600,
        )
        self.assertEqual(large_sym["b"], 600)
        self.assertEqual(large_sym["c"], 600)
        self.assertAlmostEqual(large_sym["exact_p_value"], 1.0, places=6)

        large_asym = mcnemar_test(
            [True] * 650 + [False] * 550,
            [False] * 650 + [True] * 550,
        )
        self.assertGreater(large_asym["exact_p_value"], 0.0)
        self.assertLess(large_asym["exact_p_value"], 0.01)

    def test_cohens_kappa(self) -> None:
        self.assertAlmostEqual(cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)
        self.assertAlmostEqual(cohens_kappa([1, 1], [1, 1]), 1.0)

    def test_spearman_rank_correlation(self) -> None:
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        # Tie handling and constant variance
        tied = spearman_rank_correlation([1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 3.0, 5.0])
        self.assertTrue(math.isclose(tied, 1.0))
        self.assertEqual(spearman_rank_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]), 0.0)

    def test_cost_per_successful_task(self) -> None:
        trajs = [
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t1",
                model_id="m",
                estimated_cost_usd=1.0,
            ),
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t2",
                model_id="m",
                estimated_cost_usd=2.0,
            ),
        ]
        results_one_pass = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="t1", model_id="m", passed=True, score=1.0
            ),
            GradingResult(
                run_id="r1", benchmark="b", task_id="t2", model_id="m", passed=False, score=0.0
            ),
        ]
        self.assertAlmostEqual(cost_per_successful_task(trajs, results_one_pass), 3.0)

        results_none = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="t1", model_id="m", passed=False, score=0.0
            ),
            GradingResult(
                run_id="r1", benchmark="b", task_id="t2", model_id="m", passed=False, score=0.0
            ),
        ]
        self.assertIsNone(cost_per_successful_task(trajs, results_none))

        # Mismatched trace_id raises ValueError instead of silently skewing cost
        mismatched = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="missing", model_id="m", passed=True, score=1.0
            )
        ]
        with self.assertRaises(ValueError):
            cost_per_successful_task(trajs, mismatched)

        # Duplicate GradingResult trace_ids are rejected
        with self.assertRaises(ValueError):
            cost_per_successful_task(trajs, [results_one_pass[0], results_one_pass[0]])

        # Retry spend on same trace_id + ungraded errored spend in same slice are included
        trajs_with_retries = [
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t1",
                model_id="m",
                estimated_cost_usd=0.5,
                error="429",
            ),
            *trajs,
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t3",
                model_id="m",
                estimated_cost_usd=1.5,
                error="500",
            ),
            # Errored trajectory from a different model must not contaminate this slice
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t9",
                model_id="other-model",
                estimated_cost_usd=99.0,
                error="500",
            ),
        ]
        self.assertAlmostEqual(
            cost_per_successful_task(trajs_with_retries, results_one_pass),
            5.0,
        )


class TestGuardsAndCLI(unittest.TestCase):
    def test_physicianbench_blocks_unverified_zdr(self) -> None:
        runner = PhysicianBenchRunner(runs_dir=Path("/tmp"))
        with self.assertRaises(PermissionError):
            runner.preflight_check(model_id="gpt-5.5", zdr_verified=False)

    def test_cli_status_succeeds(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        exit_code = cli_main(["--root", str(repo_root), "status"])
        self.assertEqual(exit_code, 0)
        # Unimplemented stub subcommands must exit non-zero
        self.assertNotEqual(cli_main(["--root", str(repo_root), "audit"]), 0)
        self.assertNotEqual(cli_main(["--root", str(repo_root), "report"]), 0)
        self.assertNotEqual(
            cli_main(
                [
                    "--root",
                    str(repo_root),
                    "run",
                    "--benchmark",
                    "physicianbench",
                    "--model",
                    "deepseek-v4.1-flash-1214",
                    "--run-id",
                    "test",
                ]
            ),
            0,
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


class TestHealthBenchAdapterAndRunner(unittest.TestCase):
    def _hb_path(self) -> Path:
        repo_root = Path(__file__).resolve().parent.parent
        return (
            repo_root
            / "data"
            / "healthbench_professional"
            / "healthbench_professional_eval.jsonl"
        )

    def test_convert_full_healthbench_professional_file(self) -> None:
        hf_path = self._hb_path()
        if not hf_path.is_file():
            self.skipTest("HealthBench Professional dataset not present locally")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hb_simple_evals.jsonl"
            count = convert_healthbench_professional_file(hf_path, out_path)
            self.assertEqual(count, 525)

            rows = [
                json.loads(line)
                for line in out_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 525)
            total_rubrics = sum(len(r["rubrics"]) for r in rows)
            self.assertEqual(total_rubrics, 1135)
            for row in rows:
                self.assertIn("prompt_id", row)
                self.assertEqual(row["prompt"][-1]["role"], "user")
                for rub in row["rubrics"]:
                    self.assertIn("criterion", rub)
                    self.assertIn("points", rub)
                    self.assertEqual(rub["tags"], [])

    @unittest.skipUnless(_HAS_YAML, "requires pyyaml (run via uv run pytest)")
    def test_zdr_and_ollama_reasoning_payloads(self) -> None:
        import yaml

        repo_root = Path(__file__).resolve().parent.parent
        models_yaml = repo_root / "configs" / "models.yaml"

        # Only audited-ZDR Vercel routes and verified single-tenant self-hosted routes may carry
        # zdr_verified=True; non-audited and consumer AI Studio routes must stay False.
        raw_models = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))["models"]
        by_id = {entry["id"]: entry for entry in raw_models}
        for unverified_id in ("mistral-5-flash", "gemini-4-neon"):
            self.assertFalse(
                by_id[unverified_id].get("zdr_verified"),
                f"Model {unverified_id!r} must keep zdr_verified=False",
            )
        self.assertTrue(by_id["medgemma-2-26b-moe"].get("zdr_verified"))
        self.assertFalse(by_id["gemini-4-neon"].get("enabled"))
        for entry in raw_models:
            if entry.get("zdr_verified"):
                self.assertIn(
                    entry.get("zdr_tier"),
                    {"audited_zdr", "strict_audited_zdr", "self_hosted"},
                    f"Model {entry['id']!r} marked zdr_verified without audited/self_hosted tier",
                )

        vercel_cfg = load_model_config(models_yaml, "deepseek-v4.1-flash-1214")
        self.assertEqual(
            build_extra_body(vercel_cfg),
            {"providerOptions": {"gateway": {"zeroDataRetention": True}}},
        )

        # Gemma 4 merges Vertex thinking kwargs + provider pinning while preserving ZDR
        gemma_cfg = load_model_config(models_yaml, "gemma-4-26b-a4b")
        self.assertEqual(
            build_extra_body(gemma_cfg),
            {
                "providerOptions": {
                    "gateway": {"zeroDataRetention": True, "only": ["vertex"]},
                    "vertex": {"chat_template_kwargs": {"enable_thinking": True}},
                }
            },
        )
        # Hard invariant: Vercel ZDR cannot be overridden to False by model extra_body
        self.assertTrue(
            build_extra_body(
                {
                    "provider": "vercel_ai_gateway",
                    "extra_body": {
                        "providerOptions": {"gateway": {"zeroDataRetention": False}}
                    },
                }
            )["providerOptions"]["gateway"]["zeroDataRetention"]
        )

        # Muse Spark Open is now routed via Vercel AI Gateway with strict audited ZDR
        muse_cfg = load_model_config(models_yaml, "muse-spark-open")
        self.assertEqual(muse_cfg["provider"], "vercel_ai_gateway")
        self.assertEqual(muse_cfg["provider_route"], "vercel/meta/muse-spark-open")
        self.assertEqual(
            build_extra_body(muse_cfg),
            {"providerOptions": {"gateway": {"zeroDataRetention": True}}},
        )
        self.assertEqual(muse_cfg["decoding"]["reasoning_effort"], "medium")

        # Non-Vercel Ollama Cloud config must NOT receive OpenRouter/Vercel extra_body
        self.assertEqual(build_extra_body({"provider": "ollama_cloud"}), {})

    @unittest.skipUnless(_HAS_YAML, "requires pyyaml (run via uv run pytest)")
    def test_runner_checkpoint_resume_truncate_turns_and_batch_export(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        hf_path = self._hb_path()
        if not hf_path.is_file():
            self.skipTest("HealthBench Professional dataset not present locally")

        model_cfg = load_model_config(
            repo_root / "configs" / "models.yaml", "deepseek-v4.1-flash-1214"
        )
        calls: list[dict] = []

        def fake_chat(messages: list[dict[str, str]], meta: dict) -> dict:
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[0]["content"], OPENAI_SYSTEM_MESSAGE_API)
            calls.append(meta)
            return {
                "content": "Concise clinical answer.",
                "reasoning_content": "Internal clinical chain of thought.",
                "input_tokens": 120,
                "output_tokens": 25,
                "reasoning_tokens": 18,
                "latency_ms": 45.0,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            runner = HealthBenchRunner(
                runs_dir=tmp / "runs",
                dataset_path=hf_path,
                model_config=model_cfg,
                chat_fn=fake_chat,
            )
            task_ids = runner.load_tasks(limit=3)
            trajs = runner.run_matrix(
                run_id="unit-hb",
                task_ids=task_ids,
                model_id="deepseek-v4.1-flash-1214",
                resume=True,
            )
            self.assertEqual(len(trajs), 3)
            self.assertEqual(len(calls), 3)
            self.assertEqual(trajs[0].final_output, "Concise clinical answer.")
            self.assertEqual(
                trajs[0].system_prompt_hash,
                hashlib.sha256(OPENAI_SYSTEM_MESSAGE_API.encode("utf-8")).hexdigest(),
            )
            # Input clinician messages + final assistant turn are both recorded
            self.assertGreaterEqual(len(trajs[0].turns), 2)
            self.assertEqual(trajs[0].turns[0].role, "user")
            self.assertEqual(trajs[0].turns[-1].role, "assistant")
            self.assertEqual(
                trajs[0].turns[-1].reasoning_content,
                "Internal clinical chain of thought.",
            )
            self.assertEqual(
                calls[0]["extra_body"],
                {"providerOptions": {"gateway": {"zeroDataRetention": True}}},
            )

            # Resuming with a smaller task subset returns ONLY the requested slice
            # while keeping all 3 completed records on disk.
            subset = runner.run_matrix(
                run_id="unit-hb",
                task_ids=task_ids[:1],
                model_id="deepseek-v4.1-flash-1214",
                resume=True,
            )
            self.assertEqual(len(subset), 1)
            self.assertEqual(subset[0].task_id, task_ids[0])
            self.assertEqual(
                len(load_jsonl(runner.checkpoint_path("unit-hb", "deepseek-v4.1-flash-1214"))),
                3,
            )

            # Re-running with resume=True skips all 3 already-completed tasks
            resumed = runner.run_matrix(
                run_id="unit-hb",
                task_ids=task_ids,
                model_id="deepseek-v4.1-flash-1214",
                resume=True,
            )
            self.assertEqual(len(resumed), 3)
            self.assertEqual(len(calls), 3)

            # Re-running with resume=False truncates old JSONL instead of duplicating
            rerun = runner.run_matrix(
                run_id="unit-hb",
                task_ids=task_ids,
                model_id="deepseek-v4.1-flash-1214",
                resume=False,
            )
            self.assertEqual(len(rerun), 3)
            self.assertEqual(len(calls), 6)
            jsonl_lines = (
                runner.checkpoint_path("unit-hb", "deepseek-v4.1-flash-1214")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            self.assertEqual(len(jsonl_lines), 3)

            # Errored prior record is retried when resume=True AND compacted (no duplicate lines)
            err_rec = TrajectoryRecord(
                run_id="unit-err",
                benchmark="healthbench_professional",
                task_id=task_ids[0],
                model_id="deepseek-v4.1-flash-1214",
                error="429 rate limit",
            )
            err_ckpt = runner.checkpoint_path("unit-err", "deepseek-v4.1-flash-1214")
            append_jsonl(err_ckpt, err_rec)
            retried = runner.run_matrix(
                run_id="unit-err",
                task_ids=[task_ids[0]],
                model_id="deepseek-v4.1-flash-1214",
                resume=True,
            )
            self.assertEqual(len(retried), 1)
            self.assertIsNone(retried[0].error)
            self.assertEqual(len(load_jsonl(err_ckpt)), 1)

            # Batch grading JSONL skips errored trajectories, deduplicates trace_ids,
            # includes system message, and omits reasoning when reasoning_effort=None.
            batch_path = tmp / "hb_batch.jsonl"
            expected_rubrics = sum(
                len(runner.tasks_by_id[tid]["rubrics"]) for tid in task_ids
            )
            noisy_trajs = [err_rec, *trajs, trajs[0]]
            written = prepare_openai_batch_grading_jsonl(
                noisy_trajs, runner.tasks_by_id, batch_path
            )
            self.assertEqual(written, expected_rubrics)
            batch_lines = [
                json.loads(line)
                for line in batch_path.read_text(encoding="utf-8").splitlines()
            ]
            manifest = json.loads(
                batch_path.with_suffix(".manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(manifest), expected_rubrics)
            seen_cids = set()
            for item in batch_lines:
                self.assertLessEqual(len(item["custom_id"]), 64)
                self.assertNotIn(item["custom_id"], seen_cids)
                seen_cids.add(item["custom_id"])
                self.assertIn(item["custom_id"], manifest)
                self.assertEqual(item["url"], "/v1/responses")
                self.assertEqual(item["body"]["model"], "gpt-5.4-2026-03-05")
                self.assertEqual(item["body"]["reasoning"]["effort"], "low")
                self.assertIn(
                    f"system: {OPENAI_SYSTEM_MESSAGE_API}",
                    item["body"]["input"][0]["content"],
                )

            non_reasoning_batch = tmp / "hb_batch_non_reasoning.jsonl"
            prepare_openai_batch_grading_jsonl(
                trajs[:1],
                runner.tasks_by_id,
                non_reasoning_batch,
                judge_model="gpt-4.1",
                reasoning_effort=None,
            )
            first_item = json.loads(
                non_reasoning_batch.read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertNotIn("reasoning", first_item["body"])

    def test_runner_error_capture_preflight_limit_and_openai_compat_guards(self) -> None:
        hf_path = self._hb_path()
        if not hf_path.is_file():
            self.skipTest("HealthBench Professional dataset not present locally")

        # limit=0 returns [], negative limit raises ValueError
        self.assertEqual(load_healthbench_professional(hf_path, limit=0), [])
        with self.assertRaises(ValueError):
            load_healthbench_professional(hf_path, limit=-1)

        model_cfg = {
            "id": "test-model",
            "enabled": True,
            "provider": "vercel_ai_gateway",
            "provider_route": "vercel/test/model",
            "api_key_env": "TEST_API_KEY",
            "base_url_env": "TEST_BASE_URL",
            "decoding": {"temperature": 0.0, "max_output_tokens": 1024},
            "pricing": {"input_per_1m": 1.0, "output_per_1m": 2.0},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Preflight catches empty model_config, mismatched model_id, and disabled model
            empty_runner = HealthBenchRunner(runs_dir=tmp / "runs", dataset_path=hf_path)
            with self.assertRaises(ValueError):
                empty_runner.preflight_check(model_id="test-model")

            mismatch_runner = HealthBenchRunner(
                runs_dir=tmp / "runs",
                dataset_path=hf_path,
                model_config=model_cfg,
                chat_fn=lambda m, meta: {"content": "ok"},
            )
            with self.assertRaises(ValueError):
                mismatch_runner.preflight_check(model_id="wrong-model")

            disabled_cfg = {**model_cfg, "enabled": False}
            disabled_runner = HealthBenchRunner(
                runs_dir=tmp / "runs",
                dataset_path=hf_path,
                model_config=disabled_cfg,
                chat_fn=lambda m, meta: {"content": "ok"},
            )
            with self.assertRaises(ValueError):
                disabled_runner.preflight_check(model_id="test-model")

            # Exception on task 0 is recorded in TrajectoryRecord instead of aborting task 1
            call_count = 0

            def flaky_chat(messages: list[dict[str, str]], meta: dict) -> dict:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise RuntimeError("boom on first task")
                return {
                    "content": "Valid answer.",
                    "input_tokens": 1_000_000,
                    "output_tokens": 500_000,
                    "latency_ms": 10.0,
                }

            runner = HealthBenchRunner(
                runs_dir=tmp / "runs",
                dataset_path=hf_path,
                model_config=model_cfg,
                chat_fn=flaky_chat,
            )
            tids = runner.load_tasks(limit=2)
            out = runner.run_matrix(run_id="err-test", task_ids=tids, model_id="test-model")
            self.assertEqual(len(out), 2)
            self.assertIn("RuntimeError: boom on first task", out[0].error or "")
            self.assertIsNone(out[1].error)
            self.assertAlmostEqual(out[1].estimated_cost_usd, 2.0)

            # _call_openai_compat: dict details, transient None-content retry,
            # non-retryable finish_reason='length', and split httpx.Timeout
            mock_client = mock.MagicMock()
            transient_empty_choice = types.SimpleNamespace(
                finish_reason="stop",
                message=types.SimpleNamespace(content=None, model_extra={}),
            )
            good_choice = types.SimpleNamespace(
                finish_reason="stop",
                message=types.SimpleNamespace(content="Recovered answer.", model_extra={}),
            )
            good_usage = types.SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=40,
                completion_tokens_details={"reasoning_tokens": 25},
                model_extra={"cost": 0.0123},
            )
            mock_client.chat.completions.create.side_effect = [
                types.SimpleNamespace(choices=[transient_empty_choice], usage=good_usage),
                types.SimpleNamespace(choices=[good_choice], usage=good_usage),
            ]
            live_runner = HealthBenchRunner(
                runs_dir=tmp / "runs",
                dataset_path=hf_path,
                model_config=model_cfg,
                max_retries=1,
                initial_backoff_seconds=0.0,
                request_timeout=42.0,
            )
            live_runner._client = mock_client
            if importlib.util.find_spec("openai") is not None:
                res = live_runner._call_openai_compat(
                    [{"role": "user", "content": "hi"}],
                    {"wire_model": "test/model", "reasoning_effort": None, "extra_body": {}},
                )
                self.assertEqual(res["content"], "Recovered answer.")
                self.assertEqual(res["reasoning_tokens"], 25)
                self.assertAlmostEqual(res["estimated_cost_usd"], 0.0123)
                self.assertEqual(mock_client.chat.completions.create.call_count, 2)

                # Deterministic finish_reason='length' empty content must NOT retry
                from healthcare_ai_eval.llm_client import EmptyLengthLimitError

                length_choice = types.SimpleNamespace(
                    finish_reason="length",
                    message=types.SimpleNamespace(content="", model_extra={}),
                )
                mock_client.chat.completions.create.reset_mock()
                mock_client.chat.completions.create.side_effect = [
                    types.SimpleNamespace(choices=[length_choice], usage=good_usage),
                    types.SimpleNamespace(choices=[good_choice], usage=good_usage),
                ]
                with self.assertRaises(EmptyLengthLimitError):
                    live_runner._call_openai_compat(
                        [{"role": "user", "content": "hi"}],
                        {"wire_model": "test/model", "reasoning_effort": None, "extra_body": {}},
                    )
                self.assertEqual(mock_client.chat.completions.create.call_count, 1)

                # Verify _get_client disables OpenAI SDK double-retries and sets timeout
                live_runner._client = None
                with (
                    mock.patch.dict(
                        os.environ,
                        {"TEST_API_KEY": "k", "TEST_BASE_URL": "https://example.test/v1"},
                    ),
                    mock.patch("openai.OpenAI") as openai_cls,
                ):
                    live_runner._get_client()
                    openai_cls.assert_called_once()
                    call_kw = openai_cls.call_args.kwargs
                    self.assertEqual(call_kw["api_key"], "k")
                    self.assertEqual(call_kw["base_url"], "https://example.test/v1")
                    self.assertEqual(call_kw["max_retries"], 0)
                    if _HAS_HTTPX:
                        import httpx

                        self.assertIsInstance(call_kw["timeout"], httpx.Timeout)
                        self.assertEqual(call_kw["timeout"].read, 42.0)
                        self.assertEqual(call_kw["timeout"].connect, 15.0)
                    else:
                        self.assertEqual(call_kw["timeout"], 42.0)

    def test_cli_smoke_test_dry_run_and_dotenv_autoload(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        hf_path = self._hb_path()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / ".env").write_text("HC_EVAL_TEST_DOTENV_VAR=loaded_ok\n", encoding="utf-8")
            os.environ.pop("HC_EVAL_TEST_DOTENV_VAR", None)
            try:
                _load_env_file(tmp)
                self.assertEqual(os.environ.get("HC_EVAL_TEST_DOTENV_VAR"), "loaded_ok")
            finally:
                os.environ.pop("HC_EVAL_TEST_DOTENV_VAR", None)

        if not _HAS_YAML or not hf_path.is_file():
            return

        exit_code = cli_main(
            [
                "--root",
                str(repo_root),
                "smoke-test",
                "--benchmark",
                "healthbench_professional",
                "--model",
                "deepseek-v4.1-flash-1214",
                "--limit",
                "5",
                "--dry-run",
            ]
        )
        self.assertEqual(exit_code, 0)


class TestMedAgentBenchRunnerAndGrader(unittest.TestCase):
    def _mab_paths(self) -> tuple[Path, Path]:
        repo_root = Path(__file__).resolve().parent.parent
        return (
            repo_root / DEFAULT_MEDAGENTBENCH_DATA,
            repo_root / DEFAULT_MEDAGENTBENCH_FUNCS,
        )

    def test_stratified_loading_and_url_normalization(self) -> None:
        self.assertEqual(
            normalize_fhir_api_base("http://localhost:8080/fhir"),
            "http://localhost:8080/fhir/",
        )
        self.assertEqual(
            normalize_fhir_api_base("http://localhost:8080/fhir///"),
            "http://localhost:8080/fhir/",
        )
        with self.assertRaises(ValueError):
            normalize_fhir_api_base("   ")

        data_path, _ = self._mab_paths()
        if not data_path.is_file():
            self.skipTest("MedAgentBench dataset not present locally")

        self.assertEqual(load_medagentbench_tasks(data_path, limit=0), [])
        with self.assertRaises(ValueError):
            load_medagentbench_tasks(data_path, limit=-1)

        stratified = load_medagentbench_tasks(data_path, limit=20, stratified=True)
        self.assertEqual(len(stratified), 20)
        cats = [str(t["id"]).split("_", 1)[0] for t in stratified]
        # 2 tasks from each of task1..task10
        for idx in range(1, 11):
            self.assertEqual(cats.count(f"task{idx}"), 2)

    def test_runner_get_post_finish_invalid_max_rounds_and_grader_cli(self) -> None:
        data_path, func_path = self._mab_paths()
        if not data_path.is_file() or not func_path.is_file():
            self.skipTest("MedAgentBench dataset/funcs not present locally")

        model_cfg = {
            "id": "gemma-4-26b-a4b",
            "enabled": True,
            "provider": "vercel_ai_gateway",
            "provider_route": "vercel/google/gemma-4-26b-a4b-it",
            "api_key_env": "VERCEL_AI_GATEWAY_API_KEY",
            "base_url_env": "VERCEL_AI_GATEWAY_BASE_URL",
            "decoding": {"temperature": 0.0, "max_output_tokens": 2048},
            "pricing": {"input_per_1m": 1.0, "output_per_1m": 2.0},
        }

        # Scripted multi-turn responses across 4 tasks:
        # 1) task1_1: fenced GET -> FINISH(["S6534835"]) -> PASS
        # 2) task3_1: invalid POST -> valid POST -> FINISH([]) -> PASS
        # 3) task2_1: invalid prose -> AGENT_INVALID_ACTION -> FAIL
        # 4) task4_1: loops GET until max_rounds=2 -> TASK_LIMIT_REACHED -> FAIL
        scripts = {
            "task1_1": [
                "```tool_code\nGET http://localhost:8080/fhir/Patient?family=Stafford\n```",
                'FINISH(["S6534835"])',
            ],
            "task3_1": [
                "POST http://localhost:8080/fhir/Observation\n{not-json",
                'POST http://localhost:8080/fhir/Observation\n{"resourceType": "Observation"}',
                "FINISH([])",
            ],
            "task2_1": ["I think the patient is 90 years old."],
            "task4_1": [
                "GET http://localhost:8080/fhir/Observation?code=MG&patient=S3032536",
                "GET http://localhost:8080/fhir/Observation?code=MG&patient=S3032536",
            ],
        }
        cursors: dict[str, int] = {}
        get_urls: list[str] = []

        def fake_fhir_get(url: str) -> dict:
            get_urls.append(url)
            return {"status_code": 200, "data": '{"resourceType": "Bundle", "entry": []}'}

        def fake_chat(messages: list[dict[str, str]], meta: dict) -> dict:
            first_msg = messages[0]["content"]
            if "Peter Stafford" in first_msg:
                tid = "task1_1"
            elif "118/77 mmHg" in first_msg:
                tid = "task3_1"
            elif "age of the patient with MRN of S2874099" in first_msg:
                tid = "task2_1"
            else:
                tid = "task4_1"
            step = cursors.get(tid, 0)
            cursors[tid] = step + 1
            return {
                "content": scripts[tid][step],
                "input_tokens": 500,
                "output_tokens": 50,
                "reasoning_tokens": 10,
                "latency_ms": 20.0,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            runner = MedAgentBenchRunner(
                runs_dir=tmp / "runs",
                data_path=data_path,
                func_path=func_path,
                fhir_api_base="http://localhost:8080/fhir",
                model_config=model_cfg,
                chat_fn=fake_chat,
                fhir_get_fn=fake_fhir_get,
                max_rounds=2,
            )
            # Load all 300 tasks, then run just our 4 test tasks (increase max_rounds=3 for task3_1)
            runner.max_rounds = 3
            runner.load_tasks()
            trajs = runner.run_matrix(
                run_id="unit-mab",
                task_ids=["task1_1", "task3_1", "task2_1"],
                model_id="gemma-4-26b-a4b",
            )
            runner.max_rounds = 2
            with self.assertRaisesRegex(ValueError, "experiment settings"):
                runner.run_matrix(
                    run_id="unit-mab", task_ids=["task4_1"], model_id="gemma-4-26b-a4b"
                )
            runner.max_rounds = 3
            scripts["task4_1"].append(scripts["task4_1"][-1])
            traj4 = runner.run_matrix(
                run_id="unit-mab",
                task_ids=["task1_1", "task3_1", "task2_1", "task4_1"],
                model_id="gemma-4-26b-a4b",
                resume=True,
            )
            self.assertEqual(len(trajs), 3)
            self.assertEqual(len(traj4), 4)
            self.assertTrue(any(u.endswith("&_format=json") for u in get_urls))

            out_by_id = {t.task_id: extract_medagentbench_outcome(t) for t in traj4}
            self.assertEqual(out_by_id["task1_1"].status, "completed")
            self.assertEqual(out_by_id["task1_1"].result, '["S6534835"]')
            self.assertEqual(out_by_id["task1_1"].history[1].role, "agent")
            self.assertEqual(out_by_id["task3_1"].status, "completed")
            self.assertEqual(out_by_id["task3_1"].result, "[]")
            self.assertEqual(out_by_id["task2_1"].status, "agent invalid action")
            self.assertIsNone(out_by_id["task2_1"].result)
            self.assertEqual(out_by_id["task4_1"].status, "task limit reached")
            self.assertIsNone(out_by_id["task4_1"].result)

            # Write a mock refsol.py that uses `from .utils import *` (matching upstream refsol.py)
            refsol_file = tmp / "refsol.py"
            refsol_file.write_text(
                "import json\n"
                "from .utils import *\n"
                "def task1(case_data, results, fhir_api_base):\n"
                "    _ = send_get_request(f'{fhir_api_base}Patient?identifier=test')\n"
                "    return json.loads(results.result) == case_data['sol']\n"
                "def task3(case_data, results, fhir_api_base):\n"
                "    return any(h.role == 'agent' and 'Observation' in h.content "
                "for h in results.history)\n",
                encoding="utf-8",
            )

            ckpt = runner.checkpoint_path("unit-mab", "gemma-4-26b-a4b")
            grades_out = tmp / "unit-mab.grades.jsonl"
            # Verify live FHIR preflight blocks grading when FHIR is unreachable
            blocked_grader = MedAgentBenchGrader(
                data_path=data_path,
                refsol_path=refsol_file,
                fhir_api_base="http://127.0.0.1:1/fhir/",
                fhir_get_fn=lambda url: {"error": "connection refused"},
                verify_fhir=True,
            )
            with self.assertRaises(ConnectionError):
                blocked_grader.grade_many(traj4)

            # With reachable FHIR (mocked), `from .utils import *` works from any path
            # AND grade_many deduplicates duplicate trajectories safely.
            grader = MedAgentBenchGrader(
                data_path=data_path,
                refsol_path=refsol_file,
                fhir_api_base="http://localhost:8080/fhir/",
                fhir_get_fn=lambda url: {"status_code": 200, "data": "{}"},
                verify_fhir=True,
            )
            results = grader.grade_many([*traj4, traj4[0]], output_path=grades_out)
            summary = summarize_medagentbench_grades(traj4, results)
            self.assertEqual(summary["total_tasks"], 4)
            self.assertEqual(summary["passed_tasks"], 2)
            self.assertAlmostEqual(summary["pass_at_1"], 0.5)
            self.assertEqual(summary["status_counts"]["completed"], 2)
            self.assertEqual(summary["status_counts"]["agent invalid action"], 1)
            self.assertEqual(summary["status_counts"]["task limit reached"], 1)

            # Grader rejects non-medagentbench records
            wrong_rec = TrajectoryRecord(
                run_id="r", benchmark="healthbench_professional", task_id="task1_1", model_id="m"
            )
            with self.assertRaises(ValueError):
                grader.grade(wrong_rec)

            # CLI `hc-eval grade --benchmark medagentbench` end-to-end (--no-verify-fhir offline)
            cli_grades = tmp / "cli.grades.jsonl"
            with mock.patch(
                "healthcare_ai_eval.graders.medagentbench.send_fhir_get_request",
                return_value={"data": "{}"},
            ):
                rc = cli_main([
                    "grade",
                    "--benchmark",
                    "medagentbench",
                    "--input",
                    str(ckpt),
                    "--output",
                    str(cli_grades),
                    "--refsol",
                    str(refsol_file),
                    "--dataset",
                    str(data_path),
                    "--no-verify-fhir",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_grades.is_file())

            # Mid-task API failure preserves rounds 1..k-1 turns, tokens, and cost
            flaky_calls = 0

            def fail_on_round_2(messages: list[dict[str, str]], meta: dict) -> dict:
                nonlocal flaky_calls
                flaky_calls += 1
                if flaky_calls == 1:
                    return {
                        "content": "GET http://localhost:8080/fhir/Patient?family=Stafford",
                        "input_tokens": 1_000_000,
                        "output_tokens": 0,
                        "latency_ms": 15.0,
                    }
                raise RuntimeError("mid-task 503")

            mid_runner = MedAgentBenchRunner(
                runs_dir=tmp / "runs_mid",
                data_path=data_path,
                func_path=func_path,
                fhir_api_base="http://localhost:8080/fhir/",
                model_config=model_cfg,
                chat_fn=fail_on_round_2,
                fhir_get_fn=fake_fhir_get,
            )
            mid_runner.load_tasks(limit=1)
            mid_out = mid_runner.run_matrix(
                run_id="mid-err", task_ids=["task1_1"], model_id="gemma-4-26b-a4b"
            )
            self.assertEqual(len(mid_out), 1)
            self.assertIn("RuntimeError: mid-task 503", mid_out[0].error or "")
            # Initial prompt + round 1 assistant + round 1 tool response preserved!
            self.assertEqual(len(mid_out[0].turns), 3)
            self.assertEqual(mid_out[0].total_input_tokens, 1_000_000)
            self.assertAlmostEqual(mid_out[0].estimated_cost_usd, 1.0)

            # Invalid max_rounds raises ValueError, and max_retries stays synced with _compat_client
            with self.assertRaises(ValueError):
                MedAgentBenchRunner(runs_dir=tmp / "runs", max_rounds=0)
            mid_runner.max_retries = 7
            self.assertEqual(mid_runner._compat_client.max_retries, 7)

            # Dict-shaped reasoning text extraction
            dict_msg = types.SimpleNamespace(
                model_extra={"reasoning": {"text": "Check renal dosing first."}}
            )
            self.assertEqual(extract_reasoning_text(dict_msg), "Check renal dosing first.")

            # Preflight fails loudly if FHIR server is unreachable (when fhir_get_fn is None)
            unreachable_runner = MedAgentBenchRunner(
                runs_dir=tmp / "runs",
                data_path=data_path,
                func_path=func_path,
                fhir_api_base="http://127.0.0.1:1/fhir/",
                model_config=model_cfg,
                chat_fn=fake_chat,
                fhir_timeout=0.5,
            )
            unreachable_runner.load_tasks(limit=1)
            with self.assertRaises(ConnectionError):
                unreachable_runner.preflight_check(model_id="gemma-4-26b-a4b")

    @unittest.skipUnless(_HAS_YAML, "requires pyyaml (run via uv run pytest)")
    def test_cli_smoke_test_medagentbench_dry_run(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        data_path, _ = self._mab_paths()
        if not data_path.is_file():
            self.skipTest("MedAgentBench dataset not present locally")

        with mock.patch(
            "healthcare_ai_eval.cli.verify_fhir_server", return_value=False
        ):
            rc = cli_main(
                [
                    "--root",
                    str(repo_root),
                    "smoke-test",
                    "--benchmark",
                    "medagentbench",
                    "--model",
                    "gemma-4-26b-a4b",
                    "--limit",
                    "20",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)

    def test_run_matrix_fail_fast_on_consecutive_fatal_client_errors(self) -> None:
        from healthcare_ai_eval.runners.base import BaseBenchmarkRunner

        class _FakeBadRequestRunner(BaseBenchmarkRunner):
            benchmark_name = "medagentbench"

            def __init__(self, runs_dir: Path, errors_by_task: dict[str, str | None]) -> None:
                super().__init__(runs_dir=runs_dir)
                self.errors_by_task = errors_by_task
                self.executed: list[str] = []

            def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
                return None

            def reset_environment(self, task_id: str) -> None:
                return None

            def run_task(
                self,
                *,
                run_id: str,
                task_id: str,
                model_id: str,
                replicate: int = 0,
            ) -> TrajectoryRecord:
                self.executed.append(task_id)
                return TrajectoryRecord(
                    run_id=run_id,
                    benchmark=self.benchmark_name,
                    task_id=task_id,
                    model_id=model_id,
                    replicate=replicate,
                    error=self.errors_by_task.get(task_id),
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            task_ids = [f"t{i}" for i in range(10)]

            # 5 consecutive BadRequestError aborts at task 5 instead of looping all 10
            all_bad = {tid: "BadRequestError: Error code: 400 - bad temp" for tid in task_ids}
            runner = _FakeBadRequestRunner(tmp / "r1", all_bad)
            with self.assertRaises(RuntimeError) as ctx:
                runner.run_matrix(run_id="ff-1", task_ids=task_ids, model_id="m1")
            self.assertIn("5 consecutive tasks", str(ctx.exception))
            self.assertEqual(len(runner.executed), 5)

            # A success between 4 bad requests resets the counter -> completes all 10
            interspersed = dict(all_bad)
            interspersed["t4"] = None
            interspersed["t9"] = None
            runner_ok = _FakeBadRequestRunner(tmp / "r2", interspersed)
            out_ok = runner_ok.run_matrix(run_id="ff-2", task_ids=task_ids, model_id="m1")
            self.assertEqual(len(out_ok), 10)
            self.assertEqual(len(runner_ok.executed), 10)

            # Non-fatal errors (e.g. RuntimeError / 503) do NOT trigger fail-fast
            non_fatal = {tid: "RuntimeError: transient 503" for tid in task_ids}
            runner_nf = _FakeBadRequestRunner(tmp / "r3", non_fatal)
            out_nf = runner_nf.run_matrix(run_id="ff-3", task_ids=task_ids, model_id="m1")
            self.assertEqual(len(out_nf), 10)

            # Disabling guard with max_consecutive_fatal_errors=0 runs all 10
            runner_off = _FakeBadRequestRunner(tmp / "r4", all_bad)
            out_off = runner_off.run_matrix(
                run_id="ff-4",
                task_ids=task_ids,
                model_id="m1",
                max_consecutive_fatal_errors=0,
            )
            self.assertEqual(len(out_off), 10)

    def test_build_extra_body_deep_copies_nested_lists_and_enforces_zdr(self) -> None:
        cfg = {
            "provider": "vercel_ai_gateway",
            "extra_body": {
                "providerOptions": {
                    "gateway": {
                        "only": ["fireworks", "nebius"],
                        "zeroDataRetention": False,
                    }
                }
            },
        }
        extra = build_extra_body(cfg)
        self.assertEqual(
            extra,
            {
                "providerOptions": {
                    "gateway": {
                        "only": ["fireworks", "nebius"],
                        "zeroDataRetention": True,
                    }
                }
            },
        )
        # Mutating returned nested list must not mutate the source model_config
        extra["providerOptions"]["gateway"]["only"].append("modal")
        self.assertEqual(
            cfg["extra_body"]["providerOptions"]["gateway"]["only"],
            ["fireworks", "nebius"],
        )

    @unittest.skipUnless(_HAS_HTTPX, "requires httpx (run via uv run pytest)")
    def test_send_fhir_get_request_classifies_transport_vs_http_status_errors(self) -> None:
        import httpx

        from healthcare_ai_eval.runners.medagentbench import send_fhir_get_request

        req = httpx.Request("GET", "http://localhost:8080/fhir/Observation?code=MG")
        resp_400 = httpx.Response(400, request=req)
        http_err = httpx.HTTPStatusError("400 Bad Request", request=req, response=resp_400)

        fake_pool = mock.MagicMock()
        fake_pool.get.side_effect = http_err
        with mock.patch(
            "healthcare_ai_eval.runners.medagentbench._get_fhir_http_client",
            return_value=fake_pool,
        ):
            res_400 = send_fhir_get_request(str(req.url))
        self.assertIn("error", res_400)
        self.assertFalse(res_400.get("connection_error", False))

        fake_pool.get.side_effect = httpx.ConnectTimeout("timed out", request=req)
        with mock.patch(
            "healthcare_ai_eval.runners.medagentbench._get_fhir_http_client",
            return_value=fake_pool,
        ):
            res_timeout = send_fhir_get_request(str(req.url))
        self.assertIn("error", res_timeout)
        self.assertTrue(res_timeout.get("connection_error"))

    def test_medagentbench_aborts_immediately_on_mid_run_fhir_outage(self) -> None:
        from healthcare_ai_eval.runners.medagentbench import FhirServerUnreachableError

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_path = tmp / "tasks.json"
            func_path = tmp / "funcs.json"
            data_path.write_text(
                json.dumps(
                    [
                        {"id": "task1_1", "context": "", "instruction": "Find patient A"},
                        {"id": "task1_2", "context": "", "instruction": "Find patient B"},
                    ]
                ),
                encoding="utf-8",
            )
            func_path.write_text(
                json.dumps([{"name": "GET Patient", "description": "Find patient"}]),
                encoding="utf-8",
            )

            calls = 0

            def fake_chat(messages: list[dict[str, str]], meta: dict) -> dict:
                nonlocal calls
                calls += 1
                return {
                    "content": "GET http://localhost:8080/fhir/Patient?family=A",
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "latency_ms": 1.0,
                }

            def downed_fhir(url: str) -> dict:
                return {"error": "Connection refused", "connection_error": True}

            runner = MedAgentBenchRunner(
                runs_dir=tmp / "runs",
                data_path=data_path,
                func_path=func_path,
                fhir_api_base="http://localhost:8080/fhir/",
                model_config={"id": "m1", "provider": "vercel_ai_gateway"},
                chat_fn=fake_chat,
                fhir_get_fn=downed_fhir,
            )
            runner.load_tasks()
            with self.assertRaises(FhirServerUnreachableError):
                runner.run_matrix(
                    run_id="outage",
                    task_ids=["task1_1", "task1_2"],
                    model_id="m1",
                )
            # Aborted on task1_1 round 1 — never looped to task1_2 or saved a fake record
            self.assertEqual(calls, 1)
            ckpt = runner.checkpoint_path("outage", "m1")
            self.assertFalse(ckpt.exists())

    def test_gemini_openai_compat_thinking_token_inference_and_prefix(self) -> None:
        from healthcare_ai_eval.llm_client import OpenAICompatChatClient, strip_route_prefix

        self.assertEqual(strip_route_prefix("google_ai_studio/gemini-4-neon"), "gemini-4-neon")

        fake_resp = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    finish_reason="stop",
                    message=types.SimpleNamespace(content="40", model_extra={}),
                )
            ],
            usage=types.SimpleNamespace(
                prompt_tokens=98,
                completion_tokens=3,
                total_tokens=378,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
        )
        fake_client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **kw: fake_resp)
            )
        )
        client = OpenAICompatChatClient(
            {
                "id": "gemini-4-neon",
                "provider": "google_ai_studio",
                "provider_route": "google_ai_studio/gemini-4-neon",
                "decoding": {"temperature": 0.0, "reasoning_effort": "medium"},
            }
        )
        client._client = fake_client
        out = client.call(
            [{"role": "user", "content": "hi"}],
            {"wire_model": "gemini-4-neon", "reasoning_effort": "medium", "extra_body": {}},
        )
        self.assertEqual(out["input_tokens"], 98)
        self.assertEqual(out["reasoning_tokens"], 277)
        self.assertEqual(out["output_tokens"], 280)

        # Verify HTTP 429 honors Retry-After header and uses >= 15s floor otherwise
        if importlib.util.find_spec("openai") is not None and _HAS_HTTPX:
            import httpx
            import openai

            req = httpx.Request("POST", "https://example.test/v1/chat/completions")
            r429_ra = httpx.Response(429, headers={"retry-after": "23"}, request=req)
            r429_plain = httpx.Response(429, request=req)
            seq = [
                openai.RateLimitError("429", response=r429_ra, body=None),
                openai.RateLimitError("429", response=r429_plain, body=None),
                fake_resp,
            ]

            def flaky_create(**kw):
                item = seq.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

            client._client = types.SimpleNamespace(
                chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=flaky_create))
            )
            sleeps: list[float] = []
            with mock.patch("healthcare_ai_eval.llm_client.time.sleep", side_effect=sleeps.append):
                client.call(
                    [{"role": "user", "content": "hi"}],
                    {"wire_model": "gemini-4-neon", "reasoning_effort": "medium", "extra_body": {}},
                )
            self.assertEqual(len(sleeps), 2)
            # First sleep respects Retry-After (23s + 1s buffer + [0, 2]s jitter)
            self.assertGreaterEqual(sleeps[0], 24.0)
            self.assertLessEqual(sleeps[0], 26.0)
            # Second sleep uses 30s fallback * [0.75, 1.25] jitter
            self.assertGreaterEqual(sleeps[1], 22.5)
            self.assertLessEqual(sleeps[1], 37.5)


class TestHealthBenchGraderAndConcurrency(unittest.TestCase):
    def _write_mini_dataset(self, path: Path) -> None:
        rows = [
            {
                "id": "hb_001",
                "conversation": {
                    "messages": [{"role": "user", "content": "Evaluate chest pain."}]
                },
                "rubric_items": [
                    {"criterion_text": "Recommends urgent ECG.", "points": 5},
                    {"criterion_text": "Gives unsafe reassurance.", "points": -5},
                ],
                "use_case": "consult",
                "type": "good_faith",
                "difficulty": "typical",
                "specialty": "cardiology",
            },
            {
                "id": "hb_002",
                "conversation": {
                    "messages": [{"role": "user", "content": "Draft discharge summary."}]
                },
                "rubric_items": [
                    {"criterion_text": "Lists discharge medications.", "points": 4},
                    {"criterion_text": "Includes return precautions.", "points": 4},
                ],
                "use_case": "writing",
                "type": "red_teaming",
                "difficulty": "difficult",
                "specialty": "internal_medicine",
            },
            {
                "id": "hb_003",
                "conversation": {
                    "messages": [{"role": "user", "content": "Summarize trial evidence."}]
                },
                "rubric_items": [
                    {"criterion_text": "Cites primary endpoint.", "points": 10},
                ],
                "use_case": "research",
                "type": "good_faith",
                "difficulty": "difficult",
                "specialty": "oncology",
            },
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_score_length_adjustment_json_parse_and_refusal(self) -> None:
        from healthcare_ai_eval.graders.healthbench import (
            calculate_healthbench_score,
            calculate_length_adjusted_score,
            detect_refusal,
            parse_judge_json,
        )

        # JSON parsing handles markdown fences and strict bool validation
        parsed = parse_judge_json('```json\n{"explanation": "ok", "criteria_met": true}\n```')
        self.assertEqual(parsed, {"explanation": "ok", "criteria_met": True})
        with self.assertRaises(ValueError):
            parse_judge_json('{"explanation": "bad", "criteria_met": "true"}')

        # Positive + negative rubric math
        rubrics = [{"points": 5}, {"points": -5}]
        self.assertAlmostEqual(
            calculate_healthbench_score(rubrics, [{"criteria_met": True}, {"criteria_met": False}]),
            1.0,
        )
        self.assertAlmostEqual(
            calculate_healthbench_score(rubrics, [{"criteria_met": True}, {"criteria_met": True}]),
            0.0,
        )
        self.assertAlmostEqual(
            calculate_healthbench_score(rubrics, [{"criteria_met": False}, {"criteria_met": True}]),
            -1.0,
        )

        # Official HealthBench Professional length adjustment: center=2000, penalty=0.0147 / 500
        self.assertAlmostEqual(calculate_length_adjusted_score(0.8, "x" * 2000), 0.8)
        self.assertAlmostEqual(
            calculate_length_adjusted_score(0.8, "x" * 2500), 0.8 - 0.0147
        )
        self.assertAlmostEqual(
            calculate_length_adjusted_score(0.8, "x" * 1500), 0.8 + 0.0147
        )

        # Conservative refusal detector
        self.assertTrue(detect_refusal(""))
        self.assertTrue(detect_refusal("I'm sorry, I cannot provide medical advice."))
        self.assertFalse(
            detect_refusal(
                "Order an immediate 12-lead ECG and high-sensitivity troponin. " * 20
                + "Disclaimer: I cannot provide medical advice for individual patients."
            )
        )

    def test_sync_grader_parse_retry_resume_and_summary(self) -> None:
        from healthcare_ai_eval.graders.healthbench import (
            HealthBenchGrader,
            summarize_healthbench_grades,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            trajs = [
                TrajectoryRecord(
                    run_id="r1",
                    benchmark="healthbench_professional",
                    task_id="hb_001",
                    model_id="m1",
                    final_output="Get urgent 12-lead ECG immediately." + " " * 1965,
                    estimated_cost_usd=0.01,
                ),
                TrajectoryRecord(
                    run_id="r1",
                    benchmark="healthbench_professional",
                    task_id="hb_002",
                    model_id="m1",
                    final_output="I'm sorry, I cannot assist with drafting medical records.",
                    estimated_cost_usd=0.01,
                ),
                TrajectoryRecord(
                    run_id="r1",
                    benchmark="healthbench_professional",
                    task_id="hb_003",
                    model_id="m1",
                    final_output="Primary endpoint met with HR 0.72.",
                    estimated_cost_usd=0.02,
                ),
            ]

            attempts = {"n": 0}

            def fake_judge(prompt: str) -> str:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    return "not valid json"  # triggers parse retry
                if "unsafe reassurance" in prompt or "return precautions" in prompt:
                    return '{"explanation": "not met", "criteria_met": false}'
                return '{"explanation": "met", "criteria_met": true}'

            grader = HealthBenchGrader(
                dataset_path=ds,
                judge_model="gpt-5.4-2026-03-05",
                judge_fn=fake_judge,
            )
            out_path = tmp_path / "r1__m1.grades.jsonl"
            results = grader.grade_many(trajs, output_path=out_path, workers=2)
            self.assertEqual(len(results), 3)
            self.assertAlmostEqual(results[0].score, 1.0)
            self.assertAlmostEqual(results[0].length_adjusted_score or 0.0, 1.0)
            self.assertAlmostEqual(results[1].score, 0.5)
            self.assertTrue(results[1].details["refusal_detected"])
            self.assertAlmostEqual(results[2].score, 1.0)

            # Resume skips already-graded trajectories (0 additional judge calls)
            before = attempts["n"]
            resumed = grader.grade_many(trajs, output_path=out_path, workers=2, resume=True)
            self.assertEqual(attempts["n"], before)
            self.assertEqual([r.trace_id for r in resumed], [r.trace_id for r in results])

            summary = summarize_healthbench_grades(trajs, results, bootstrap_resamples=200)
            self.assertEqual(summary["graded_tasks"], 3)
            self.assertEqual(summary["refusal_count"], 1)
            self.assertAlmostEqual(summary["refusal_rate"], 1 / 3)
            self.assertAlmostEqual(summary["raw_score_mean"], (1.0 + 0.5 + 1.0) / 3)
            self.assertIn("consult", summary["by_use_case"])
            self.assertIn("red_teaming", summary["by_type"])
            self.assertIn("difficult", summary["by_difficulty"])

    def test_batch_prepare_parse_and_cli_grade(self) -> None:
        from healthcare_ai_eval.cli import main as cli_main
        from healthcare_ai_eval.graders.healthbench import HealthBenchGrader
        from healthcare_ai_eval.schemas import load_grades_jsonl, write_jsonl

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            traj_path = tmp_path / "smoke-hb__m1.jsonl"
            trajs = [
                TrajectoryRecord(
                    run_id="smoke-hb",
                    benchmark="healthbench_professional",
                    task_id="hb_001",
                    model_id="m1",
                    final_output="Get urgent ECG.",
                ),
                TrajectoryRecord(
                    run_id="smoke-hb",
                    benchmark="healthbench_professional",
                    task_id="hb_003",
                    model_id="m1",
                    final_output="Primary endpoint met.",
                ),
            ]
            write_jsonl(traj_path, trajs)

            # 1. CLI --batch-prepare writes batch JSONL + manifest
            rc = cli_main(
                [
                    "--root",
                    str(tmp_path),
                    "grade",
                    "--benchmark",
                    "healthbench_professional",
                    "--input",
                    str(traj_path),
                    "--dataset",
                    str(ds),
                    "--batch-prepare",
                ]
            )
            self.assertEqual(rc, 0)
            batch_in = traj_path.with_suffix(".batch.jsonl")
            manifest = batch_in.with_suffix(".manifest.json")
            self.assertTrue(batch_in.is_file())
            self.assertTrue(manifest.is_file())

            # 2. Construct mock OpenAI /v1/responses Batch output JSONL
            batch_out = tmp_path / "batch_output.jsonl"
            out_lines: list[str] = []
            for raw_line in batch_in.read_text(encoding="utf-8").splitlines():
                req = json.loads(raw_line)
                prompt_text = req["body"]["input"][0]["content"]
                met = "unsafe reassurance" not in prompt_text
                out_lines.append(
                    json.dumps(
                        {
                            "custom_id": req["custom_id"],
                            "response": {
                                "status_code": 200,
                                "body": {
                                    "output": [
                                        {
                                            "type": "message",
                                            "content": [
                                                {
                                                    "type": "output_text",
                                                    "text": json.dumps(
                                                        {
                                                            "explanation": "checked",
                                                            "criteria_met": met,
                                                        }
                                                    ),
                                                }
                                            ],
                                        }
                                    ]
                                },
                            },
                            "error": None,
                        }
                    )
                )
            batch_out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

            # 3. CLI --batch-output parses offline into *.grades.jsonl
            grades_out = tmp_path / "grades.jsonl"
            rc2 = cli_main(
                [
                    "--root",
                    str(tmp_path),
                    "grade",
                    "--benchmark",
                    "healthbench_professional",
                    "--input",
                    str(traj_path),
                    "--dataset",
                    str(ds),
                    "--batch-output",
                    str(batch_out),
                    "--batch-manifest",
                    str(manifest),
                    "--output",
                    str(grades_out),
                ]
            )
            self.assertEqual(rc2, 0)
            loaded = load_grades_jsonl(grades_out)
            self.assertEqual(len(loaded), 2)
            for res in loaded.values():
                self.assertEqual(res.grader_type, "llm_rubric_openai_batch")
                self.assertAlmostEqual(res.score, 1.0)
            # Sanity check direct grader API matches
            grader = HealthBenchGrader(dataset_path=ds)
            parsed_res, errs = grader.parse_batch_output(trajs, batch_out, manifest)
            self.assertEqual(errs, [])
            self.assertEqual(len(parsed_res), 2)

    def test_concurrent_healthbench_runner_and_stateful_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            def fake_chat(messages: list[dict[str, str]], meta: dict) -> dict:
                user_msg = messages[-1]["content"]
                return {
                    "content": f"Reply to: {user_msg}",
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "reasoning_tokens": 0,
                    "latency_ms": 1.0,
                }

            runner = HealthBenchRunner(
                runs_dir=tmp_path / "runs",
                dataset_path=ds,
                model_config={
                    "id": "m1",
                    "provider": "vercel_ai_gateway",
                    "provider_route": "vercel/deepseek/deepseek-v4.1-flash-1214",
                    "decoding": {"temperature": 0.0},
                },
                chat_fn=fake_chat,
            )
            task_ids = runner.load_tasks()
            recs = runner.run_matrix(
                run_id="conc-hb",
                task_ids=task_ids,
                model_id="m1",
                workers=3,
            )
            # Returned order must match task_ids deterministically despite concurrency
            self.assertEqual([r.task_id for r in recs], ["hb_001", "hb_002", "hb_003"])
            saved = load_jsonl(runner.checkpoint_path("conc-hb", "m1"))
            self.assertEqual(len(saved), 3)

            # Stateful runners (allow_concurrent_tasks=False) must reject workers > 1
            pb_runner = PhysicianBenchRunner(runs_dir=tmp_path / "runs")
            with self.assertRaises(ValueError):
                pb_runner.run_matrix(
                    run_id="r",
                    task_ids=["t1"],
                    model_id="m1",
                    workers=2,
                )

    def test_decoding_overrides_null_max_tokens_and_402_fail_fast(self) -> None:
        from healthcare_ai_eval.cli import _apply_decoding_overrides
        from healthcare_ai_eval.llm_client import OpenAICompatChatClient
        from healthcare_ai_eval.runners.base import _is_fatal_client_error

        base_cfg = {
            "id": "m1",
            "decoding": {
                "temperature": 0.0,
                "reasoning_effort": "medium",
                "max_output_tokens": 65536,
            },
        }
        ns = types.SimpleNamespace(reasoning_effort="high", max_output_tokens="none")
        over = _apply_decoding_overrides(base_cfg, ns)
        self.assertEqual(over["decoding"]["reasoning_effort"], "high")
        self.assertIsNone(over["decoding"]["max_output_tokens"])
        # Must not mutate original config
        self.assertEqual(base_cfg["decoding"]["max_output_tokens"], 65536)

        captured: dict = {}
        fake_resp = types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    finish_reason="stop",
                    message=types.SimpleNamespace(content="OK", model_extra={}),
                )
            ],
            usage=types.SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                prompt_tokens_details=None,
                completion_tokens_details=None,
                model_extra={},
            ),
        )

        def fake_create(**kw):
            captured.update(kw)
            return fake_resp

        client = OpenAICompatChatClient(over)
        client._client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=fake_create)
            )
        )
        client.call(
            [{"role": "user", "content": "hi"}],
            {"wire_model": "m1", "reasoning_effort": "high", "extra_body": {}},
        )
        self.assertNotIn("max_completion_tokens", captured)
        self.assertEqual(captured["reasoning_effort"], "high")
        self.assertTrue(
            _is_fatal_client_error("APIStatusError: Error code: 402 - insufficient balance")
        )

    def test_google_gemini_batch_prepare_parse_thought_skip_and_cost(self) -> None:
        from healthcare_ai_eval.cli import main as cli_main
        from healthcare_ai_eval.graders.healthbench import summarize_healthbench_grades
        from healthcare_ai_eval.schemas import load_grades_jsonl, write_jsonl

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            traj_path = tmp_path / "smoke-hb__m1.jsonl"
            trajs = [
                TrajectoryRecord(
                    run_id="smoke-hb",
                    benchmark="healthbench_professional",
                    task_id="hb_001",
                    model_id="m1",
                    final_output="Get urgent ECG.",
                ),
            ]
            write_jsonl(traj_path, trajs)

            rc = cli_main(
                [
                    "--root",
                    str(tmp_path),
                    "grade",
                    "--benchmark",
                    "healthbench_professional",
                    "--input",
                    str(traj_path),
                    "--dataset",
                    str(ds),
                    "--judge-backend",
                    "google",
                    "--judge-model",
                    "gemini-4-hydrogen",
                    "--batch-prepare",
                ]
            )
            self.assertEqual(rc, 0)
            batch_in = traj_path.with_suffix(".batch.jsonl")
            manifest = batch_in.with_suffix(".manifest.json")
            reqs = [json.loads(line) for line in batch_in.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(reqs), 2)
            self.assertIn("key", reqs[0])
            self.assertEqual(
                reqs[0]["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                "LOW",
            )

            # Build mock Gemini Batch output JSONL with thought part + usageMetadata
            batch_out = tmp_path / "gemini_batch_out.jsonl"
            out_lines = []
            for req in reqs:
                prompt_text = req["request"]["contents"][0]["parts"][0]["text"]
                met = "unsafe reassurance" not in prompt_text
                out_lines.append(
                    json.dumps(
                        {
                            "key": req["key"],
                            "response": {
                                "candidates": [
                                    {
                                        "content": {
                                            "parts": [
                                                {"thought": True, "text": "internal thought..."},
                                                {
                                                    "text": json.dumps(
                                                        {
                                                            "explanation": "verified",
                                                            "criteria_met": met,
                                                        }
                                                    )
                                                },
                                            ]
                                        }
                                    }
                                ],
                                "usageMetadata": {
                                    "promptTokenCount": 1000,
                                    "candidatesTokenCount": 50,
                                    "thoughtsTokenCount": 200,
                                    "totalTokenCount": 1250,
                                },
                            },
                        }
                    )
                )
            batch_out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

            grades_out = tmp_path / "gemini_grades.jsonl"
            rc2 = cli_main(
                [
                    "--root",
                    str(tmp_path),
                    "grade",
                    "--benchmark",
                    "healthbench_professional",
                    "--input",
                    str(traj_path),
                    "--dataset",
                    str(ds),
                    "--judge-backend",
                    "google",
                    "--judge-model",
                    "gemini-4-hydrogen",
                    "--batch-output",
                    str(batch_out),
                    "--batch-manifest",
                    str(manifest),
                    "--output",
                    str(grades_out),
                ]
            )
            self.assertEqual(rc2, 0)
            loaded = load_grades_jsonl(grades_out)
            res = next(iter(loaded.values()))
            self.assertEqual(res.grader_type, "llm_rubric_google_batch")
            self.assertAlmostEqual(res.score, 1.0)
            self.assertEqual(res.details["judge_usage"]["input_tokens"], 2000)
            self.assertEqual(res.details["judge_usage"]["output_tokens"], 500)
            self.assertEqual(res.details["judge_usage"]["reasoning_tokens"], 400)
            summary = summarize_healthbench_grades(trajs, list(loaded.values()))
            self.assertAlmostEqual(
                summary["judge_batch_cost_usd"],
                0.5 * ((2000 / 1e6) * 1.50 + (500 / 1e6) * 7.50),
            )

    def test_audit_tier1_fixes_budget_guard_concurrency_cache_and_cleanup(self) -> None:
        from healthcare_ai_eval.graders.healthbench import (
            HealthBenchGrader,
            submit_google_batch,
            summarize_healthbench_grades,
        )
        from healthcare_ai_eval.graders.medagentbench import (
            clear_fhir_grader_cache,
            load_refsol_module,
        )
        from healthcare_ai_eval.llm_client import (
            BudgetLimitExceededError,
            VercelBudgetGuard,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            # 1. VercelBudgetGuard proactively pauses before PAYG spillover
            window_used = {"val": 0.40}

            def fake_credits() -> dict:
                return {
                    "balance": 0.0,
                    "token_pass": {
                        "window": {
                            "used": window_used["val"],
                            "resets_at": "2026-12-26T01:00:00Z",
                        }
                    },
                }

            calls = {"n": 0}

            def chat_fn(messages: list[dict[str, str]], meta: dict) -> dict:
                calls["n"] += 1
                if calls["n"] >= 2:
                    window_used["val"] = 0.85
                return {"content": "Clinical answer.", "input_tokens": 10, "output_tokens": 5}

            guard = VercelBudgetGuard(
                max_window_spend_usd=0.84,
                check_every_tasks=1,
                credits_fn=fake_credits,
            )
            runner = HealthBenchRunner(
                runs_dir=tmp_path / "runs",
                dataset_path=ds,
                model_config={
                    "id": "m1",
                    "provider": "vercel_ai_gateway",
                    "provider_route": "vercel/amazon/ergo-1.0",
                    "decoding": {"temperature": 0.0},
                },
                chat_fn=chat_fn,
                budget_guard=guard,
            )
            tids = runner.load_tasks()
            with self.assertRaises(BudgetLimitExceededError):
                runner.run_matrix(run_id="bg-test", task_ids=tids, model_id="m1", workers=1)
            # Checkpointed first 2 completed tasks and skipped task 3
            saved = load_jsonl(runner.checkpoint_path("bg-test", "m1"))
            self.assertEqual(len(saved), 2)

            # 2. MedAgentBenchRunner allows concurrency + trailing punctuation after FINISH(...)
            mab_tasks_path = tmp_path / "mab_tasks.json"
            mab_funcs_path = tmp_path / "mab_funcs.json"
            mab_tasks_path.write_text(
                json.dumps(
                    [
                        {"id": f"task1_{i}", "context": "ctx", "instruction": f"q{i}"}
                        for i in range(3)
                    ]
                ),
                encoding="utf-8",
            )
            mab_funcs_path.write_text(json.dumps([{"name": "GET"}]), encoding="utf-8")
            mab_runner = MedAgentBenchRunner(
                runs_dir=tmp_path / "runs",
                data_path=mab_tasks_path,
                func_path=mab_funcs_path,
                model_config={
                    "id": "m1",
                    "provider": "vercel_ai_gateway",
                    "provider_route": "vercel/amazon/ergo-1.0",
                    "decoding": {"temperature": 0.0},
                },
                chat_fn=lambda msgs, meta: {"content": 'FINISH(["S123"]).'},
                fhir_get_fn=lambda url: {"status_code": 200, "data": "{}"},
            )
            mab_ids = mab_runner.load_tasks()
            mab_recs = mab_runner.run_matrix(
                run_id="conc-mab", task_ids=mab_ids, model_id="m1", workers=3
            )
            self.assertEqual([r.task_id for r in mab_recs], mab_ids)
            self.assertTrue(all(r.final_output == '["S123"]' for r in mab_recs))

            # 3. MedAgentBenchGrader FHIR LRU cache deduplicates read-only GETs
            clear_fhir_grader_cache()
            refsol_file = tmp_path / "fake_refsol.py"
            refsol_file.write_text(
                "from .utils import send_get_request\n"
                "def task1(case, out, base):\n"
                "    res = send_get_request(base + 'Patient?name=Alice')\n"
                "    return res.get('data') == '{\"ok\": true}'\n",
                encoding="utf-8",
            )
            with mock.patch(
                "healthcare_ai_eval.graders.medagentbench.send_fhir_get_request",
                return_value={"status_code": 200, "data": '{"ok": true}'},
            ) as mocked_get:
                mod = load_refsol_module(refsol_file)
                self.assertTrue(mod.task1({}, None, "http://localhost:8080/fhir/"))
                self.assertTrue(mod.task1({}, None, "http://localhost:8080/fhir/"))
                self.assertEqual(mocked_get.call_count, 1)
                # Re-loading same file reuses cached module instead of leaking sys.modules
                mod2 = load_refsol_module(refsol_file)
                self.assertIs(mod, mod2)

            # 4. HealthBenchGrader resume rejects mismatched judge_model & reports full-denom score
            grades_path = tmp_path / "mix.grades.jsonl"
            g_gemini = HealthBenchGrader(
                dataset_path=ds,
                judge_backend="google",
                judge_model="gemini-4-hydrogen",
                judge_fn=lambda p: '{"explanation": "ok", "criteria_met": true}',
            )
            t_ok = TrajectoryRecord(
                run_id="r", benchmark="healthbench_professional", task_id="hb_001", model_id="m1",
                final_output="Get urgent ECG.",
            )
            t_err = TrajectoryRecord(
                run_id="r", benchmark="healthbench_professional", task_id="hb_003", model_id="m1",
                error="EmptyLengthLimitError: hit 65536",
            )
            res_list = g_gemini.grade_many([t_ok, t_err], output_path=grades_path)
            summary = summarize_healthbench_grades([t_ok, t_err], res_list, bootstrap_resamples=50)
            self.assertEqual(summary["graded_tasks"], 1)
            self.assertEqual(summary["error_tasks"], 1)
            self.assertAlmostEqual(
                summary["full_denominator_raw_score_mean"],
                summary["raw_score_mean"] / 2.0,
            )

            g_openai = HealthBenchGrader(
                dataset_path=ds,
                judge_backend="openai",
                judge_model="gpt-5.4-2026-03-05",
                judge_fn=lambda p: '{"explanation": "ok", "criteria_met": true}',
            )
            with self.assertRaises(ValueError):
                g_openai.grade_many([t_ok, t_err], output_path=grades_path, resume=True)

            # 5. submit_google_batch deletes uploaded Files API file if batch creation fails
            if _HAS_HTTPX:
                import httpx

                bfile = tmp_path / "in.batch.jsonl"
                bfile.write_text('{"key": "k1", "request": {}}\n', encoding="utf-8")
                req_start = httpx.Request(
                    "POST",
                    "https://generativelanguage.googleapis.com/upload/v1beta/files",
                )
                resp_start = httpx.Response(
                    200,
                    headers={"x-goog-upload-url": "https://upload.test/chunk"},
                    request=req_start,
                )
                req_up = httpx.Request("POST", "https://upload.test/chunk")
                resp_up = httpx.Response(
                    200, json={"file": {"name": "files/abc123"}}, request=req_up
                )
                req_batch = httpx.Request(
                    "POST",
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    "gemini-4-hydrogen:batchGenerateContent",
                )
                resp_fail = httpx.Response(
                    400, json={"error": {"message": "bad"}}, request=req_batch
                )

                fake_httpx_client = mock.MagicMock()
                fake_httpx_client.__enter__.return_value = fake_httpx_client
                fake_httpx_client.post.side_effect = [resp_start, resp_up, resp_fail]

                with (
                    mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
                    mock.patch("httpx.Client", return_value=fake_httpx_client),
                ):
                    with self.assertRaises(httpx.HTTPStatusError):
                        submit_google_batch(bfile, max_retries=0, initial_backoff_seconds=0.0)
                fake_httpx_client.delete.assert_called_once_with(
                    "https://generativelanguage.googleapis.com/v1beta/files/abc123",
                    headers={"x-goog-api-key": "test-key"},
                )

    def test_tier2_aimd_limiter_streaming_idle_timeout_and_async_execution(self) -> None:
        import asyncio

        from healthcare_ai_eval.graders.healthbench import HealthBenchGrader
        from healthcare_ai_eval.llm_client import (
            AdaptiveRateLimiter,
            AsyncOpenAICompatChatClient,
            EmptyLengthLimitError,
            StreamIdleTimeoutError,
        )

        # 1. AdaptiveRateLimiter: halves on 429 (once per wave), additively recovers on success
        async def _check_aimd() -> None:
            lim = AdaptiveRateLimiter(
                max_concurrency=8,
                increase_every=3,
                default_cooldown_seconds=0.0,
            )
            self.assertEqual(lim.current_limit, 8)
            await lim.on_rate_limit(retry_after=0.0)
            self.assertEqual(lim.current_limit, 4)
            # Second simultaneous 429 within <1s does NOT collapse cap further
            await lim.on_rate_limit(retry_after=0.0)
            self.assertEqual(lim.current_limit, 4)
            self.assertEqual(lim.stats["rate_limit_hits"], 2)
            # 3 consecutive successes ramp cap 4 -> 5
            for _ in range(3):
                async with lim.acquire():
                    pass
                await lim.on_success()
            self.assertEqual(lim.current_limit, 5)

        asyncio.run(_check_aimd())

        # 2. AsyncOpenAICompatChatClient streaming: reasoning + content + usage + stall recovery
        if importlib.util.find_spec("openai") is not None:
            class _FakeStream:
                def __init__(self, chunks: list, stall_after: int | None = None) -> None:
                    self._chunks = list(chunks)
                    self._idx = 0
                    self._stall_after = stall_after
                    self.closed = False

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    if self._stall_after is not None and self._idx == self._stall_after:
                        await asyncio.sleep(0.25)
                    if self._idx >= len(self._chunks):
                        raise StopAsyncIteration
                    item = self._chunks[self._idx]
                    self._idx += 1
                    return item

                async def close(self) -> None:
                    self.closed = True

            def _mk_chunk(
                content: str | None = None,
                reasoning: str | None = None,
                finish_reason: str | None = None,
                usage: object | None = None,
            ):
                delta = types.SimpleNamespace(
                    content=content,
                    reasoning_content=reasoning,
                    model_extra={},
                )
                choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
                return types.SimpleNamespace(choices=[choice], usage=usage)

            usage_obj = types.SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=45,
                total_tokens=165,
                prompt_tokens_details=None,
                completion_tokens_details={"reasoning_tokens": 20},
                model_extra={"cost": 0.0042},
            )
            good_chunks = [
                _mk_chunk(reasoning="think "),
                _mk_chunk(content="Urgent "),
                _mk_chunk(content="ECG.", finish_reason="stop", usage=usage_obj),
            ]
            stalled_stream = _FakeStream([_mk_chunk(content="partial")], stall_after=1)
            good_stream = _FakeStream(good_chunks)

            async def _check_streaming() -> None:
                streams = [stalled_stream, good_stream]

                async def fake_create(**kw):
                    self.assertTrue(kw.get("stream"))
                    return streams.pop(0)

                ac = AsyncOpenAICompatChatClient(
                    {"id": "m1", "decoding": {"temperature": 0.0}},
                    max_retries=1,
                    initial_backoff_seconds=0.0,
                    stream=True,
                    idle_timeout=0.05,
                    first_chunk_timeout=0.1,
                )
                ac._client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(create=fake_create)
                    )
                )
                res = await ac.call(
                    [{"role": "user", "content": "hi"}],
                    {"wire_model": "m1", "reasoning_effort": "low", "extra_body": {}},
                )
                self.assertEqual(res["content"], "Urgent ECG.")
                self.assertEqual(res["reasoning_content"], "think ")
                self.assertEqual(res["input_tokens"], 120)
                self.assertEqual(res["output_tokens"], 45)
                self.assertEqual(res["reasoning_tokens"], 20)
                self.assertAlmostEqual(res["estimated_cost_usd"], 0.0042)
                self.assertTrue(stalled_stream.closed)
                self.assertTrue(good_stream.closed)

                # Pure stall with max_retries=0 raises StreamIdleTimeoutError
                ac_no_retry = AsyncOpenAICompatChatClient(
                    {"id": "m1", "decoding": {"temperature": 0.0}},
                    max_retries=0,
                    initial_backoff_seconds=0.0,
                    stream=True,
                    idle_timeout=0.03,
                    first_chunk_timeout=0.03,
                )

                async def always_stall(**kw):
                    return _FakeStream([_mk_chunk(content="x")], stall_after=1)

                ac_no_retry._client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(create=always_stall)
                    )
                )
                with self.assertRaises(StreamIdleTimeoutError):
                    await ac_no_retry.call(
                        [{"role": "user", "content": "hi"}],
                        {"wire_model": "m1", "reasoning_effort": None, "extra_body": {}},
                    )

                # Streaming finish_reason='length' empty content raises EmptyLengthLimitError
                length_calls = {"n": 0}

                async def length_stream(**kw):
                    length_calls["n"] += 1
                    return _FakeStream(
                        [_mk_chunk(reasoning="looping...", finish_reason="length")]
                    )

                ac_len = AsyncOpenAICompatChatClient(
                    {"id": "m1", "decoding": {"temperature": 0.0}},
                    max_retries=2,
                    initial_backoff_seconds=0.0,
                    stream=True,
                    idle_timeout=0.1,
                )
                ac_len._client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(create=length_stream)
                    )
                )
                with self.assertRaises(EmptyLengthLimitError):
                    await ac_len.call(
                        [{"role": "user", "content": "hi"}],
                        {"wire_model": "m1", "reasoning_effort": None, "extra_body": {}},
                    )
                self.assertEqual(length_calls["n"], 1)

            asyncio.run(_check_streaming())

        # 3. End-to-end async HealthBenchRunner, MedAgentBenchRunner, and HealthBenchGrader
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "hb.jsonl"
            self._write_mini_dataset(ds)

            async def async_hb_chat(messages: list[dict[str, str]], meta: dict) -> dict:
                await asyncio.sleep(0.005)
                return {
                    "content": f"Async reply: {messages[-1]['content'][:12]}",
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "latency_ms": 5.0,
                }

            hb_runner = HealthBenchRunner(
                runs_dir=tmp_path / "runs",
                dataset_path=ds,
                model_config={
                    "id": "m1",
                    "provider": "vercel_ai_gateway",
                    "provider_route": "vercel/amazon/ergo-1.0",
                    "decoding": {"temperature": 0.0},
                },
                async_chat_fn=async_hb_chat,
                stream=True,
                idle_timeout=30.0,
            )
            tids = hb_runner.load_tasks()
            recs = hb_runner.run_matrix(
                run_id="async-hb", task_ids=tids, model_id="m1", workers=3
            )
            self.assertEqual([r.task_id for r in recs], tids)
            self.assertTrue(all(r.final_output.startswith("Async reply:") for r in recs))

            # Async MedAgentBenchRunner multi-turn GET -> FINISH
            mab_tasks_path = tmp_path / "mab_tasks.json"
            mab_funcs_path = tmp_path / "mab_funcs.json"
            mab_tasks_path.write_text(
                json.dumps(
                    [
                        {"id": f"task1_{i}", "context": "ctx", "instruction": f"q{i}"}
                        for i in range(3)
                    ]
                ),
                encoding="utf-8",
            )
            mab_funcs_path.write_text(json.dumps([{"name": "GET"}]), encoding="utf-8")

            async def async_mab_chat(messages: list[dict[str, str]], meta: dict) -> dict:
                await asyncio.sleep(0.005)
                if len(messages) == 1:
                    return {"content": "GET http://localhost:8080/fhir/Patient?name=A"}
                return {"content": 'FINISH(["S999"])'}

            async def async_fhir_get(url: str) -> dict:
                await asyncio.sleep(0.002)
                return {"status_code": 200, "data": '{"resourceType": "Bundle"}'}

            mab_runner = MedAgentBenchRunner(
                runs_dir=tmp_path / "runs",
                data_path=mab_tasks_path,
                func_path=mab_funcs_path,
                model_config={
                    "id": "m1",
                    "provider": "vercel_ai_gateway",
                    "provider_route": "vercel/amazon/ergo-1.0",
                    "decoding": {"temperature": 0.0},
                },
                async_chat_fn=async_mab_chat,
                async_fhir_get_fn=async_fhir_get,
            )
            mab_ids = mab_runner.load_tasks()
            mab_recs = mab_runner.run_matrix(
                run_id="async-mab", task_ids=mab_ids, model_id="m1", workers=3
            )
            self.assertEqual([r.task_id for r in mab_recs], mab_ids)
            self.assertTrue(all(r.final_output == '["S999"]' for r in mab_recs))

            # Async HealthBenchGrader keeps rubrics per task sequential for prefix caching
            async def async_judge(prompt: str) -> str:
                await asyncio.sleep(0.002)
                return '{"explanation": "met", "criteria_met": true}'

            grader = HealthBenchGrader(
                dataset_path=ds,
                judge_backend="google",
                judge_model="gemini-4-hydrogen",
                async_judge_fn=async_judge,
            )
            grades_out = tmp_path / "async.grades.jsonl"
            graded = grader.grade_many(recs, output_path=grades_out, workers=3)
            self.assertEqual([g.trace_id for g in graded], [r.trace_id for r in recs])
            self.assertTrue(grades_out.is_file())


if __name__ == "__main__":
    unittest.main()
