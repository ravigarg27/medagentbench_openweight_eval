"""Abstract benchmark runner with checkpointed sync + async resume-on-error skeleton."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from healthcare_ai_eval.llm_client import AdaptiveRateLimiter
from healthcare_ai_eval.schemas import (
    TrajectoryRecord,
    append_jsonl,
    fingerprint,
    load_jsonl,
    recover_checkpoint_tail,
    write_jsonl,
)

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
    """Return True for non-retryable 4xx client/config/quota errors (fail-fast guard)."""
    if not error:
        return False
    if error.startswith(FATAL_CLIENT_ERROR_PREFIXES):
        return True
    return "Error code: 402" in error


def _has_running_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


class BaseBenchmarkRunner(ABC):
    """Base contract separating trajectory generation from downstream grading."""

    benchmark_name: str
    dua_restricted: bool = False
    allow_concurrent_tasks: bool = False
    use_async_concurrency: bool = False

    def __init__(
        self,
        runs_dir: Path,
        trace_sink: TraceSink | None = None,
        budget_guard: Any | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        self.trace_sink = trace_sink
        self.budget_guard = budget_guard

    def checkpoint_path(self, run_id: str, model_id: str) -> Path:
        """Default JSONL path for a (benchmark, run_id, model_id) slice."""
        _validate_path_segment("run_id", run_id)
        _validate_path_segment("model_id", model_id)
        return self.runs_dir / self.benchmark_name / f"{run_id}__{model_id}.jsonl"

    def close(self) -> None:
        """Release any open sync HTTP pools or external resources held by this runner."""
        return None

    async def aclose(self) -> None:
        """Release any open async HTTP pools held by this runner."""
        return None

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

    async def run_task_async(
        self,
        *,
        run_id: str,
        task_id: str,
        model_id: str,
        replicate: int = 0,
        rate_limiter: AdaptiveRateLimiter | None = None,
    ) -> TrajectoryRecord:
        """Async task execution hook (defaults to offloading sync `run_task` to a thread)."""
        del rate_limiter
        return await asyncio.to_thread(
            self.run_task,
            run_id=run_id,
            task_id=task_id,
            model_id=model_id,
            replicate=replicate,
        )

    def _emit_trace(self, record: TrajectoryRecord) -> None:
        """Mirror a finished record to `trace_sink` (outside checkpoint locks)."""
        if self.trace_sink is None:
            return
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

    def experiment_fingerprint(self) -> str:
        config = getattr(self, "model_config", {})
        endpoint = os.environ.get(config.get("base_url_env") or "")
        return fingerprint(
            self.benchmark_name, config, endpoint, getattr(self, "stream", False),
            getattr(self, "dataset_digest", None), getattr(self, "prompt_template", None),
            getattr(self, "_funcs", None), getattr(self, "fhir_api_base", None),
            getattr(self, "max_rounds", None),
        )

    def _prepare_matrix_state(
        self,
        *,
        run_id: str,
        task_ids: Sequence[str],
        model_id: str,
        replicates: int,
        zdr_verified: bool,
        resume: bool,
        max_consecutive_fatal_errors: int,
        workers: int,
    ) -> tuple[
        Path,
        dict[tuple[str, int], TrajectoryRecord],
        set[tuple[str, int]],
        list[tuple[str, int]],
        bool,
        str,
    ]:
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("Duplicate task IDs in the experiment")
        if replicates < 1:
            raise ValueError(f"replicates must be >= 1, got {replicates}")
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if workers > 1 and not self.allow_concurrent_tasks:
            raise ValueError(
                f"Benchmark {self.benchmark_name!r} does not allow concurrent task "
                f"execution (workers={workers})."
            )
        if max_consecutive_fatal_errors < 0:
            raise ValueError(
                "max_consecutive_fatal_errors must be >= 0, "
                f"got {max_consecutive_fatal_errors}"
            )

        self.preflight_check(model_id=model_id, zdr_verified=zdr_verified)
        path = self.checkpoint_path(run_id, model_id)

        latest_by_key: dict[tuple[str, int], TrajectoryRecord] = {}
        needs_compaction = False

        experiment_id = self.experiment_fingerprint()
        if resume:
            recover_checkpoint_tail(path)
            existing = load_jsonl(path)
            for rec in existing:
                if (rec.run_id, rec.benchmark, rec.model_id) != (
                    run_id, self.benchmark_name, model_id
                ):
                    raise ValueError(f"Wrong experiment in {path}")
                if rec.experiment_fingerprint != experiment_id and (
                    rec.experiment_fingerprint or rec.error is None
                ):
                    raise ValueError(
                        f"Changed or unverifiable experiment settings in {path}. "
                        "Use a new run ID or explicitly restart with --no-resume."
                    )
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

        pending_pairs = [
            (task_id, replicate)
            for replicate in range(replicates)
            for task_id in task_ids
            if (task_id, replicate) not in completed_keys
        ]
        for key in pending_pairs:
            if key in latest_by_key:
                needs_compaction = True

        return path, latest_by_key, completed_keys, pending_pairs, needs_compaction, experiment_id

    async def run_matrix_async(
        self,
        *,
        run_id: str,
        task_ids: Sequence[str],
        model_id: str,
        replicates: int = 1,
        zdr_verified: bool = False,
        resume: bool = True,
        max_consecutive_fatal_errors: int = 5,
        workers: int = 1,
        budget_guard: Any | None = None,
        adaptive_rate_limit: bool = True,
    ) -> list[TrajectoryRecord]:
        """Native `asyncio` matrix runner with AIMD adaptive rate limiting & instant cancel."""
        path, latest_by_key, completed_keys, pending_pairs, needs_compaction, experiment_id = (
            self._prepare_matrix_state(
                run_id=run_id,
                task_ids=task_ids,
                model_id=model_id,
                replicates=replicates,
                zdr_verified=zdr_verified,
                resume=resume,
                max_consecutive_fatal_errors=max_consecutive_fatal_errors,
                workers=workers,
            )
        )
        active_guard = budget_guard if budget_guard is not None else self.budget_guard
        if pending_pairs and active_guard is not None:
            await asyncio.to_thread(active_guard.check, force=True)

        consecutive_fatal_errors = 0
        compacted = False

        def _compact_once() -> None:
            nonlocal compacted
            if not compacted and needs_compaction and latest_by_key:
                write_jsonl(path, list(latest_by_key.values()))
                compacted = True

        def _checkpoint_record(key: tuple[str, int], record: TrajectoryRecord) -> None:
            nonlocal consecutive_fatal_errors
            record.experiment_fingerprint = experiment_id
            append_jsonl(path, record)
            latest_by_key[key] = record
            if record.error is None:
                completed_keys.add(key)
                consecutive_fatal_errors = 0
            elif not _is_fatal_client_error(record.error):
                consecutive_fatal_errors = 0
            else:
                consecutive_fatal_errors += 1
                if (
                    max_consecutive_fatal_errors > 0
                    and consecutive_fatal_errors >= max_consecutive_fatal_errors
                ):
                    raise RuntimeError(
                        f"Aborting {self.benchmark_name} run {run_id!r} for "
                        f"{model_id!r}: {consecutive_fatal_errors} consecutive "
                        "tasks failed with a fatal client/configuration error "
                        f"(last error: {record.error}). Check decoding/model "
                        "settings in configs/models.yaml before retrying."
                    )

        if pending_pairs:
            rate_limiter = (
                AdaptiveRateLimiter(max_concurrency=workers)
                if adaptive_rate_limit
                else None
            )
            queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
            for pair in pending_pairs:
                queue.put_nowait(pair)

            stop_event = asyncio.Event()
            abort_exc: Exception | None = None
            worker_tasks: list[asyncio.Task[None]] = []

            async def _worker() -> None:
                nonlocal abort_exc
                while not stop_event.is_set():
                    try:
                        task_id, replicate = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        self.reset_environment(task_id)
                        record = await self.run_task_async(
                            run_id=run_id,
                            task_id=task_id,
                            model_id=model_id,
                            replicate=replicate,
                            rate_limiter=rate_limiter,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if getattr(exc, "abort_run", False):
                            if abort_exc is None:
                                abort_exc = exc
                            stop_event.set()
                            return
                        record = TrajectoryRecord(
                            run_id=run_id,
                            benchmark=self.benchmark_name,
                            task_id=task_id,
                            model_id=model_id,
                            replicate=replicate,
                            error=f"{type(exc).__name__}: {exc}",
                            dua_restricted=self.dua_restricted,
                        )

                    try:
                        _checkpoint_record((task_id, replicate), record)
                        if self.trace_sink is not None:
                            await asyncio.to_thread(self._emit_trace, record)
                        if active_guard is not None:
                            await asyncio.to_thread(active_guard.check)
                    except Exception as exc:
                        if abort_exc is None:
                            abort_exc = exc
                        stop_event.set()
                        return

            num_workers = min(workers, len(pending_pairs))
            worker_tasks = [asyncio.create_task(_worker()) for _ in range(num_workers)]
            try:
                pending_set: set[asyncio.Task[None]] = set(worker_tasks)
                while pending_set:
                    done, pending_set = await asyncio.wait(
                        pending_set, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in done:
                        exc = t.exception() if not t.cancelled() else None
                        if exc is not None and abort_exc is None:
                            abort_exc = (
                                exc if isinstance(exc, Exception) else RuntimeError(str(exc))
                            )
                            stop_event.set()
                    if stop_event.is_set():
                        for t in pending_set:
                            t.cancel()
                        if pending_set:
                            await asyncio.gather(*pending_set, return_exceptions=True)
                        break
            except BaseException:
                for t in worker_tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*worker_tasks, return_exceptions=True)
                _compact_once()
                raise

            if abort_exc is not None:
                _compact_once()
                raise abort_exc

        _compact_once()
        return [
            latest_by_key[(task_id, replicate)]
            for replicate in range(replicates)
            for task_id in task_ids
        ]

    async def _run_matrix_async_and_close(self, **kwargs: Any) -> list[TrajectoryRecord]:
        try:
            return await self.run_matrix_async(**kwargs)
        finally:
            await self.aclose()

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
        workers: int = 1,
        budget_guard: Any | None = None,
        adaptive_rate_limit: bool = True,
    ) -> list[TrajectoryRecord]:
        """Run all (task_id, replicate) pairs with JSONL checkpointing and resume support.

        Uses native `asyncio` + `AsyncOpenAI` + AIMD adaptive concurrency when `workers > 1`
        (or streaming is enabled) on async-capable runners outside an existing event loop,
        falling back cleanly to sync / `ThreadPoolExecutor` otherwise.
        """
        wants_async = (
            self.use_async_concurrency
            and (workers > 1 or bool(getattr(self, "stream", False)))
            and not _has_running_event_loop()
        )
        if wants_async:
            return asyncio.run(
                self._run_matrix_async_and_close(
                    run_id=run_id,
                    task_ids=task_ids,
                    model_id=model_id,
                    replicates=replicates,
                    zdr_verified=zdr_verified,
                    resume=resume,
                    max_consecutive_fatal_errors=max_consecutive_fatal_errors,
                    workers=workers,
                    budget_guard=budget_guard,
                    adaptive_rate_limit=adaptive_rate_limit,
                )
            )

        path, latest_by_key, completed_keys, pending_pairs, needs_compaction, experiment_id = (
            self._prepare_matrix_state(
                run_id=run_id,
                task_ids=task_ids,
                model_id=model_id,
                replicates=replicates,
                zdr_verified=zdr_verified,
                resume=resume,
                max_consecutive_fatal_errors=max_consecutive_fatal_errors,
                workers=workers,
            )
        )
        active_guard = budget_guard if budget_guard is not None else self.budget_guard
        if pending_pairs and active_guard is not None:
            active_guard.check(force=True)

        consecutive_fatal_errors = 0
        stop_event = threading.Event()

        def _execute_one(task_id: str, replicate: int) -> TrajectoryRecord | None:
            if stop_event.is_set():
                return None
            try:
                self.reset_environment(task_id)
                return self.run_task(
                    run_id=run_id,
                    task_id=task_id,
                    model_id=model_id,
                    replicate=replicate,
                )
            except Exception as exc:
                if getattr(exc, "abort_run", False):
                    raise
                return TrajectoryRecord(
                    run_id=run_id,
                    benchmark=self.benchmark_name,
                    task_id=task_id,
                    model_id=model_id,
                    replicate=replicate,
                    error=f"{type(exc).__name__}: {exc}",
                    dua_restricted=self.dua_restricted,
                )

        def _checkpoint_record(key: tuple[str, int], record: TrajectoryRecord) -> None:
            nonlocal consecutive_fatal_errors
            record.experiment_fingerprint = experiment_id
            append_jsonl(path, record)
            latest_by_key[key] = record
            if record.error is None:
                completed_keys.add(key)
                consecutive_fatal_errors = 0
            elif not _is_fatal_client_error(record.error):
                consecutive_fatal_errors = 0
            else:
                consecutive_fatal_errors += 1
                if (
                    max_consecutive_fatal_errors > 0
                    and consecutive_fatal_errors >= max_consecutive_fatal_errors
                ):
                    raise RuntimeError(
                        f"Aborting {self.benchmark_name} run {run_id!r} for "
                        f"{model_id!r}: {consecutive_fatal_errors} consecutive "
                        "tasks failed with a fatal client/configuration error "
                        f"(last error: {record.error}). Check decoding/model "
                        "settings in configs/models.yaml before retrying."
                    )

        compacted = False

        def _compact_once() -> None:
            nonlocal compacted
            if not compacted and needs_compaction and latest_by_key:
                write_jsonl(path, list(latest_by_key.values()))
                compacted = True

        if workers == 1 or len(pending_pairs) <= 1:
            try:
                for task_id, replicate in pending_pairs:
                    record = _execute_one(task_id, replicate)
                    if record is None:
                        break
                    _checkpoint_record((task_id, replicate), record)
                    self._emit_trace(record)
                    if active_guard is not None:
                        active_guard.check()
            except Exception:
                _compact_once()
                raise
        else:
            lock = threading.Lock()
            abort_exc: Exception | None = None
            pool = ThreadPoolExecutor(max_workers=workers)
            fut_map = {
                pool.submit(_execute_one, task_id, replicate): (task_id, replicate)
                for task_id, replicate in pending_pairs
            }
            handled_futs: set[Any] = set()
            try:
                for fut in as_completed(fut_map):
                    handled_futs.add(fut)
                    key = fut_map[fut]
                    try:
                        record = fut.result()
                    except Exception as exc:
                        abort_exc = exc
                        stop_event.set()
                        for pending_fut in fut_map:
                            pending_fut.cancel()
                        break
                    if record is None:
                        continue
                    try:
                        with lock:
                            _checkpoint_record(key, record)
                        self._emit_trace(record)
                        if active_guard is not None:
                            active_guard.check()
                    except Exception as exc:
                        abort_exc = exc
                        stop_event.set()
                        for pending_fut in fut_map:
                            pending_fut.cancel()
                        break

                # Drain any already-finished futures on abort so paid responses aren't lost.
                if abort_exc is not None:
                    for fut, key in fut_map.items():
                        if fut in handled_futs or not fut.done() or fut.cancelled():
                            continue
                        try:
                            rec = fut.result()
                        except Exception:
                            continue
                        if rec is not None:
                            with lock:
                                rec.experiment_fingerprint = experiment_id
                                append_jsonl(path, rec)
                                latest_by_key[key] = rec
            finally:
                pool.shutdown(wait=abort_exc is None, cancel_futures=True)

            if abort_exc is not None:
                _compact_once()
                raise abort_exc

        _compact_once()

        return [
            latest_by_key[(task_id, replicate)]
            for replicate in range(replicates)
            for task_id in task_ids
        ]
