"""MedAgentBench runner adapter stub (Docker HAPI FHIR, 300 tasks)."""

from __future__ import annotations

from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.schemas import TrajectoryRecord


class MedAgentBenchRunner(BaseBenchmarkRunner):
    """Adapter for `stanfordmlgroup/medagentbench` (FHIR read/write, deterministic grading)."""

    benchmark_name = "medagentbench"
    dua_restricted = False

    def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
        raise NotImplementedError(
            "Phase 0/1: verify MedAgentBench HAPI FHIR container and official harness."
        )

    def reset_environment(self, task_id: str) -> None:
        raise NotImplementedError(
            f"Reset MedAgentBench HAPI FHIR DB/container state before task {task_id!r}."
        )

    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
        raise NotImplementedError("Wire up official MedAgentBench task loop after Phase 0 setup.")
