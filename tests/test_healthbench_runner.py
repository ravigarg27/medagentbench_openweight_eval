from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.commands import _load_env_file
from healthcare_ai_eval.healthbench_adapter import (
    OPENAI_SYSTEM_MESSAGE_API,
    convert_healthbench_professional_file,
    load_healthbench_professional,
    prepare_openai_batch_grading_jsonl,
)
from healthcare_ai_eval.runners.healthbench import (
    HealthBenchRunner,
    build_extra_body,
    load_model_config,
)
from healthcare_ai_eval.schemas import (
    TrajectoryRecord,
    append_jsonl,
    load_jsonl,
)

_HAS_YAML = importlib.util.find_spec("yaml") is not None
_HAS_HTTPX = importlib.util.find_spec("httpx") is not None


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
