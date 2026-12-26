from __future__ import annotations

import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.graders.medagentbench import (
    MedAgentBenchGrader,
    extract_medagentbench_outcome,
    summarize_medagentbench_grades,
)
from healthcare_ai_eval.llm_client import extract_reasoning_text
from healthcare_ai_eval.runners.healthbench import (
    build_extra_body,
)
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_MEDAGENTBENCH_DATA,
    DEFAULT_MEDAGENTBENCH_FUNCS,
    MedAgentBenchRunner,
    load_medagentbench_tasks,
    normalize_fhir_api_base,
)
from healthcare_ai_eval.schemas import (
    TrajectoryRecord,
)

_HAS_YAML = importlib.util.find_spec("yaml") is not None
_HAS_HTTPX = importlib.util.find_spec("httpx") is not None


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
            "healthcare_ai_eval.generation.verify_fhir_server", return_value=False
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
