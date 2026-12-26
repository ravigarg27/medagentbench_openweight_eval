from __future__ import annotations

import unittest
from pathlib import Path

from healthcare_ai_eval.cli import main as cli_main
from healthcare_ai_eval.runners.physicianbench import PhysicianBenchRunner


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
