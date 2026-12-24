"""Abstract benchmark runner with checkpointed resume-on-error skeleton."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from healthcare_ai_eval.schemas import TrajectoryRecord, append_jsonl, load_jsonl, write_jsonl

if TYPE_CHECKING:
    from healthcare_ai_eval.tracing import TraceSink


def _validate_path_segment(label: str, value: str) -> None:
    """Reject empty or path-traversal values used in checkpoint filenames."""
    if not value or "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"Invalid {label} for checkpoint filename: {value!r}")


FATAL_CLIENT_ERROR_PREFIXES: tuple[str, ...] = (
    "BadRequestError:",
    "AuthenticationError:",
    "PermissionDeniedError:",
    "NotFoundError:",
    "UnprocessableEntityError:",
)


def _is_fatal_client_error(error: str | None) -> bool:
    """Return True for non-retryable 4xx client/config errors (e.g. rejected decoding params)."""
    if not error:
        return False
    return error.startswith(FATAL_CLIENT_ERROR_PREFIXES)


class BaseBenchmarkRunner(ABC):
    """Base contract separating trajectory generation from downstream grading."""

    benchmark_name: str
    dua_restricted: bool = False

    def __init__(self, runs_dir: Path, trace_sink: TraceSink | None = None) -> None:
        self.runs_dir = runs_dir
        self.trace_sink = trace_sink

    def checkpoint_path(self, run_id: str, model_id: str) -> Path:
        """Default JSONL path for a (benchmark, run_id, model_id) slice."""
        _validate_path_segment("run_id", run_id)
        _validate_path_segment("model_id", model_id)
        return self.runs_dir / self.benchmark_name / f"{run_id}__{model_id}.jsonl"

    @abstractmethod
    def preflight_check(self, *, model_id: str, zdr_verified: bool = False) -> None:
        """Verify environment, containers, and compliance requirements before running."""

    @abstractmethod
    def reset_environment(self, task_id: str) -> None:
        """Reset stateful external systems (e.g. HAPI FHIR) before a task attempt."""

    @abstractmethod
    def run_task(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
    ) -> TrajectoryRecord:
        """Execute a single benchmark task and return its TrajectoryRecord."""

    def run_matrix(
        self,
        *,
        run_id: str,
        task_ids: Sequence[str],
        model_id: str,
        replicates: int = 1,
        zdr_verified: bool = False,
        resume: bool = True,
        max_consecutive_fatal_errors: int = 5,
    ) -> list[TrajectoryRecord]:
        """Run all (task_id, replicate) pairs with JSONL checkpointing and resume support.

        - When `resume=False`, any prior checkpoint file at `path` is truncated first
          so re-runs never produce duplicate trajectories.
        - When `resume=True`, only prior records with `error is None` are treated as
          completed; previously errored tasks are retried, and superseded duplicate
          entries are compacted atomically at the end of the run.
        - Exceptions raised by `reset_environment` or `run_task` are captured into an
          errored `TrajectoryRecord` so batch runs continue rather than aborting,
          unless `max_consecutive_fatal_errors` (> 0) consecutive tasks fail with a
          non-retryable 4xx client/configuration error (fail-fast guard).
        - Returns records strictly for the requested `(task_ids, replicates)` slice.
        """
        if replicates < 1:
            raise ValueError(f"replicates must be >= 1, got {replicates}")
        if max_consecutive_fatal_errors < 0:
            raise ValueError(
                "max_consecutive_fatal_errors must be >= 0, "
                f"got {max_consecutive_fatal_errors}"
            )

        self.preflight_check(model_id=model_id, zdr_verified=zdr_verified)
        path = self.checkpoint_path(run_id, model_id)

        latest_by_key: dict[tuple[str, int], TrajectoryRecord] = {}
        needs_compaction = False

        if resume:
            existing = load_jsonl(path)
            for rec in existing:
                key = (rec.task_id, rec.replicate)
                if key in latest_by_key:
                    needs_compaction = True
                latest_by_key[key] = rec
            completed_keys = {
                key for key, rec in latest_by_key.items() if rec.error is None
            }
        else:
            if path.exists():
                path.unlink()
            completed_keys = set()

        consecutive_fatal_errors = 0

        for replicate in range(replicates):
            for task_id in task_ids:
                key = (task_id, replicate)
                if key in completed_keys:
                    continue
                if key in latest_by_key:
                    needs_compaction = True
                try:
                    self.reset_environment(task_id)
                    record = self.run_task(
                        run_id=run_id,
                        task_id=task_id,
                        model_id=model_id,
                        replicate=replicate,
                    )
                except Exception as exc:
                    if getattr(exc, "abort_run", False):
                        if needs_compaction and latest_by_key:
                            write_jsonl(path, list(latest_by_key.values()))
                        raise
                    record = TrajectoryRecord(
                        run_id=run_id,
                        benchmark=self.benchmark_name,
                        task_id=task_id,
                        model_id=model_id,
                        replicate=replicate,
                        error=f"{type(exc).__name__}: {exc}",
                        dua_restricted=self.dua_restricted,
                    )
                append_jsonl(path, record)
                if self.trace_sink is not None:
                    try:
                        self.trace_sink.record_trajectory(record)
                    except PermissionError:
                        raise
                    except Exception as sink_exc:
                        print(
                            f"Warning: trace_sink failed for {record.trace_id} "
                            f"(JSONL checkpoint saved safely): {sink_exc}",
                            file=sys.stderr,
                        )
                latest_by_key[key] = record
                if record.error is None:
                    completed_keys.add(key)
                    consecutive_fatal_errors = 0
                elif _is_fatal_client_error(record.error):
                    consecutive_fatal_errors += 1
                    if (
                        max_consecutive_fatal_errors > 0
                        and consecutive_fatal_errors >= max_consecutive_fatal_errors
                    ):
                        if needs_compaction and latest_by_key:
                            write_jsonl(path, list(latest_by_key.values()))
                        raise RuntimeError(
                            f"Aborting {self.benchmark_name} run {run_id!r} for "
                            f"{model_id!r}: {consecutive_fatal_errors} consecutive "
                            "tasks failed with a fatal client/configuration error "
                            f"(last error: {record.error}). Check decoding/model "
                            "settings in configs/models.yaml before retrying."
                        )
                else:
                    consecutive_fatal_errors = 0

        if needs_compaction and latest_by_key:
            write_jsonl(path, list(latest_by_key.values()))

        return [
            latest_by_key[(task_id, replicate)]
            for replicate in range(replicates)
            for task_id in task_ids
        ]
