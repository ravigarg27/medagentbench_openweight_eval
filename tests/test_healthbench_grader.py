from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.runners.healthbench import (
    HealthBenchRunner,
)
from healthcare_ai_eval.runners.medagentbench import (
    MedAgentBenchRunner,
)
from healthcare_ai_eval.runners.physicianbench import PhysicianBenchRunner
from healthcare_ai_eval.schemas import (
    TrajectoryRecord,
    load_jsonl,
)

_HAS_HTTPX = importlib.util.find_spec("httpx") is not None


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
        from healthcare_ai_eval.generation import _apply_decoding_overrides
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
                                "modelVersion": "gemini-4-hydrogen",
                                "candidates": [
                                    {
                                        "finishReason": "STOP",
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
