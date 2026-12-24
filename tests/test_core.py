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

        # Every model must default to zdr_verified=False until live Phase 1 verification
        raw_models = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))["models"]
        for entry in raw_models:
            self.assertFalse(
                entry.get("zdr_verified"),
                f"Model {entry['id']!r} must keep zdr_verified=False before verification",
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

        # Ollama Cloud reasoning model must NOT receive OpenRouter-only extra_body["reasoning"]
        ollama_cfg = load_model_config(models_yaml, "muse-spark-open")
        self.assertEqual(build_extra_body(ollama_cfg), {})
        self.assertEqual(ollama_cfg["decoding"]["reasoning_effort"], "medium")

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

            # _call_openai_compat: dict details, None content retry, and max_retries=0
            mock_client = mock.MagicMock()
            bad_choice = types.SimpleNamespace(
                finish_reason="length",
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
                types.SimpleNamespace(choices=[bad_choice], usage=good_usage),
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
                    openai_cls.assert_called_once_with(
                        api_key="k",
                        base_url="https://example.test/v1",
                        max_retries=0,
                        timeout=42.0,
                    )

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
            # Run task4_1 with max_rounds=2 to exercise TASK_LIMIT_REACHED
            runner.max_rounds = 2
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
            rc = cli_main(
                [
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
                ]
            )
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

        with mock.patch("httpx.get", side_effect=http_err):
            res_400 = send_fhir_get_request(str(req.url))
        self.assertIn("error", res_400)
        self.assertFalse(res_400.get("connection_error", False))

        with mock.patch("httpx.get", side_effect=httpx.ConnectTimeout("timed out", request=req)):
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
            self.assertEqual(sleeps, [24.0, 30.0])


if __name__ == "__main__":
    unittest.main()
