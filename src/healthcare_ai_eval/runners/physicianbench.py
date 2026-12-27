"""PhysicianBench runner adapter stub (DUA-restricted Stanford Redivis FHIR Docker)."""

from __future__ import annotations

from healthcare_ai_eval.runners.base import BaseBenchmarkRunner
from healthcare_ai_eval.schemas import TrajectoryRecord


class PhysicianBenchRunner(BaseBenchmarkRunner):
    """Adapter for `HealthRex/PhysicianBench` with DUA / ZDR preflight guard."""

    benchmark_name = "physicianbench"
    dua_restricted = True

    def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
        if not zdr_verified:
            raise PermissionError(
                f"Blocked PhysicianBench run for model {model_id!r}: Redivis DUA compliance "
                "and zero-data-retention (ZDR) status are not verified. Review "
                "the applicable data-use agreement and provider retention policy. "
                "Set zdr_verified: true only after confirming DUA terms."
            )
        raise NotImplementedError(
            "Phase 0/1: load Redivis PhysicianBench FHIR Docker image and verify reset hook."
        )

    def reset_environment(self, task_id: str) -> None:
        raise NotImplementedError(
            f"Reset PhysicianBench Redivis FHIR state before task {task_id!r}."
        )

    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
        raise NotImplementedError("Wire up official PhysicianBench task loop after Phase 0 setup.")
