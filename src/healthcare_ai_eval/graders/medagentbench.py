"""Deterministic decoupled grader for MedAgentBench (`refsol.py` compatible).

Reconstructs the exact `TaskOutput` (`result` + `history` with `role="user"|"agent"`)
expected by `external/MedAgentBench/src/server/tasks/medagentbench/refsol.py` so
saved JSONL trajectories can be graded offline with zero LLM judge cost.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
import types
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from healthcare_ai_eval.graders.base import BaseGrader
from healthcare_ai_eval.metrics import cost_per_successful_task, pass_at_1, wilson_ci
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_FHIR_API_BASE,
    FhirGetFn,
    load_medagentbench_tasks,
    normalize_fhir_api_base,
    send_fhir_get_request,
    verify_fhir_server,
)
from healthcare_ai_eval.schemas import (
    GradingResult,
    TrajectoryRecord,
    deduplicate_trajectories,
    write_jsonl,
)

DEFAULT_REFSOL_CANDIDATES = (
    Path("external/MedAgentBench/src/server/tasks/medagentbench/refsol.py"),
    Path("data/medagentbench/refsol.py"),
)

REFSOL_DOWNLOAD_HINT = (
    "Download `refsol.py` from the Stanford Box link in `external/MedAgentBench/README.md` "
    "and place it at `external/MedAgentBench/src/server/tasks/medagentbench/refsol.py` "
    "(or pass `--refsol /path/to/refsol.py`)."
)


@dataclass
class MedAgentBenchHistoryItem:
    """Drop-in equivalent of `external/MedAgentBench/src/typings/general.py:ChatHistoryItem`."""

    role: str
    content: str


@dataclass
class MedAgentBenchTaskOutput:
    """Drop-in equivalent of `external/MedAgentBench/src/typings/output.py:TaskOutput`."""

    status: str
    result: Any
    history: list[MedAgentBenchHistoryItem]


MedAgentBenchEvalFn = Callable[[Mapping[str, Any], MedAgentBenchTaskOutput, str], bool]


def extract_medagentbench_outcome(trajectory: TrajectoryRecord) -> MedAgentBenchTaskOutput:
    """Convert a saved TrajectoryRecord into the `TaskOutput` shape expected by `refsol.py`."""
    history: list[MedAgentBenchHistoryItem] = []
    finished = False
    invalid_action = False

    for turn in trajectory.turns:
        role = "agent" if turn.role == "assistant" else "user"
        history.append(MedAgentBenchHistoryItem(role=role, content=turn.content))
        for tc in turn.tool_calls:
            if tc.name == "FINISH" and tc.response_status == "completed":
                finished = True
            elif tc.name == "INVALID_ACTION":
                invalid_action = True

    if trajectory.error is not None:
        return MedAgentBenchTaskOutput(status="task error", result=None, history=history)
    if finished:
        return MedAgentBenchTaskOutput(
            status="completed", result=trajectory.final_output, history=history
        )
    if invalid_action:
        return MedAgentBenchTaskOutput(
            status="agent invalid action", result=None, history=history
        )
    return MedAgentBenchTaskOutput(status="task limit reached", result=None, history=history)


def find_refsol_path(root: Path, explicit: Path | None = None) -> Path | None:
    """Locate `refsol.py` from an explicit path or standard repo locations."""
    if explicit is not None:
        return explicit if explicit.is_file() else None
    for rel in DEFAULT_REFSOL_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


_FHIR_GET_CACHE_MAXSIZE = 2048
_FHIR_GET_CACHE: OrderedDict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = (
    OrderedDict()
)
_FHIR_GET_CACHE_LOCK = threading.Lock()


def clear_fhir_grader_cache() -> None:
    """Clear the process-wide read-only FHIR GET cache used by `refsol.py` grading."""
    with _FHIR_GET_CACHE_LOCK:
        _FHIR_GET_CACHE.clear()


def _cached_fhir_get_request(
    url: str,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """LRU-cached wrapper around `send_fhir_get_request` for read-only HAPI FHIR grading."""
    if headers:
        return send_fhir_get_request(url, params=params, headers=headers)
    params_key = tuple(sorted((str(k), str(v)) for k, v in (params or {}).items()))
    cache_key = (url, params_key)
    with _FHIR_GET_CACHE_LOCK:
        cached = _FHIR_GET_CACHE.get(cache_key)
        if cached is not None:
            _FHIR_GET_CACHE.move_to_end(cache_key)
            return dict(cached)
    res = send_fhir_get_request(url, params=params)
    if "data" in res:
        with _FHIR_GET_CACHE_LOCK:
            _FHIR_GET_CACHE[cache_key] = dict(res)
            _FHIR_GET_CACHE.move_to_end(cache_key)
            while len(_FHIR_GET_CACHE) > _FHIR_GET_CACHE_MAXSIZE:
                _FHIR_GET_CACHE.popitem(last=False)
    return res


def load_refsol_module(
    refsol_path: Path,
    *,
    fhir_get_fn: FhirGetFn | None = None,
    use_fhir_cache: bool = True,
) -> Any:
    """Load `refsol.py` in an isolated synthetic package so `from .utils import *` always works.

    Reuses already-loaded modules for the same `(path, mtime, fhir_get_fn, use_fhir_cache)`
    tuple instead of leaking new synthetic packages into `sys.modules`, and LRU-caches
    read-only HAPI FHIR GET lookups across tasks and models (20x-50x faster multi-model grading).
    """
    resolved = refsol_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"refsol.py not found at {resolved}. {REFSOL_DOWNLOAD_HINT}")

    stat = resolved.stat()
    tag = hashlib.sha256(
        f"{resolved}:{stat.st_mtime_ns}:{id(fhir_get_fn)}:{use_fhir_cache}".encode()
    ).hexdigest()[:12]
    pkg_name = f"_hc_eval_mab_pkg_{tag}"
    utils_name = f"{pkg_name}.utils"
    mod_name = f"{pkg_name}.refsol"

    if mod_name in sys.modules:
        return sys.modules[mod_name]

    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(resolved.parent)]

    utils_mod = types.ModuleType(utils_name)

    def _send_get_request(
        url: str,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        if fhir_get_fn is not None:
            response = fhir_get_fn(url)
        elif use_fhir_cache:
            response = _cached_fhir_get_request(url, params=params, headers=headers)
        else:
            response = send_fhir_get_request(url, params=params, headers=headers)
        if "data" not in response:
            raise ConnectionError(f"Reference FHIR lookup failed: {response.get('error')}")
        return response

    def _verify_fhir_server(fhir_api_base: str) -> bool:
        return verify_fhir_server(fhir_api_base, fhir_get_fn=fhir_get_fn)

    utils_mod.send_get_request = _send_get_request  # type: ignore[attr-defined]
    utils_mod.verify_fhir_server = _verify_fhir_server  # type: ignore[attr-defined]
    utils_mod.__all__ = ["send_get_request", "verify_fhir_server"]  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location(mod_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {resolved}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name

    sys.modules[pkg_name] = pkg_mod
    sys.modules[utils_name] = utils_mod
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        sys.modules.pop(utils_name, None)
        sys.modules.pop(pkg_name, None)
        raise
    return module


class MedAgentBenchGrader(BaseGrader):
    """Deterministic `refsol.py` grader for saved MedAgentBench trajectories."""

    grader_name = "medagentbench_deterministic"

    def __init__(
        self,
        *,
        data_path: Path | None = None,
        tasks_by_id: Mapping[str, Mapping[str, Any]] | None = None,
        refsol_path: Path | None = None,
        fhir_api_base: str | None = None,
        grader_fn: MedAgentBenchEvalFn | None = None,
        fhir_get_fn: FhirGetFn | None = None,
        verify_fhir: bool = True,
    ) -> None:
        if tasks_by_id is not None:
            self.tasks_by_id: dict[str, dict[str, Any]] = {
                str(k): dict(v) for k, v in tasks_by_id.items()
            }
        elif data_path is not None:
            tasks = load_medagentbench_tasks(data_path)
            self.tasks_by_id = {str(t["id"]): t for t in tasks}
        else:
            raise ValueError("Provide either `data_path` or `tasks_by_id` to MedAgentBenchGrader.")

        resolved_fhir = (
            fhir_api_base
            or os.environ.get("MEDAGENTBENCH_FHIR_URL")
            or DEFAULT_FHIR_API_BASE
        )
        self.fhir_api_base = normalize_fhir_api_base(resolved_fhir)
        self.refsol_path = refsol_path
        self.grader_fn = grader_fn
        self.fhir_get_fn = fhir_get_fn
        self.verify_fhir = verify_fhir
        self._refsol_module: Any | None = None
        self._fhir_verified = False

    def _get_refsol_module(self) -> Any:
        if self._refsol_module is not None:
            return self._refsol_module
        if self.refsol_path is None:
            raise FileNotFoundError(
                f"refsol_path is not configured. {REFSOL_DOWNLOAD_HINT}"
            )
        self._refsol_module = load_refsol_module(
            self.refsol_path, fhir_get_fn=self.fhir_get_fn
        )
        return self._refsol_module

    def preflight_check(self) -> None:
        """Verify `refsol.py` loads and the live FHIR server is reachable before grading.

        Required because `task2`..`task10` in `refsol.py` query the live FHIR server to
        compute ground truth; grading without FHIR running would silently fail 270/300 tasks.
        """
        if self.grader_fn is not None:
            return
        self._get_refsol_module()
        if self.verify_fhir and not self._fhir_verified:
            if not verify_fhir_server(
                self.fhir_api_base, fhir_get_fn=self.fhir_get_fn, timeout=10.0
            ):
                raise ConnectionError(
                    f"MedAgentBench HAPI FHIR server unreachable at "
                    f"{self.fhir_api_base}metadata. Grading task2..task10 requires the "
                    "live FHIR server (`docker compose -f infra/docker-compose.fhir.yml "
                    "up -d medagentbench-fhir`)."
                )
            self._fhir_verified = True

    def grade(self, trajectory: TrajectoryRecord) -> GradingResult:
        if trajectory.benchmark != "medagentbench":
            raise ValueError(
                f"Expected benchmark='medagentbench', got {trajectory.benchmark!r} "
                f"(trace_id={trajectory.trace_id!r})."
            )
        case_data = self.tasks_by_id.get(trajectory.task_id)
        if case_data is None:
            raise KeyError(f"Task {trajectory.task_id!r} not found in MedAgentBench dataset.")

        task_type = trajectory.task_id.split("_", 1)[0]
        task_output = extract_medagentbench_outcome(trajectory)
        details: dict[str, Any] = {
            "task_type": task_type,
            "status": task_output.status,
            "turn_count": len(trajectory.turns),
        }

        if trajectory.error:
            details["trajectory_error"] = trajectory.error
            if not trajectory.error.startswith("EmptyLengthLimitError:"):
                raise RuntimeError(
                    f"Unresolved generation error for {trajectory.trace_id}: {trajectory.error}. "
                    "Resume generation before grading."
                )

        if task_output.result is None:
            return GradingResult(
                run_id=trajectory.run_id,
                benchmark=trajectory.benchmark,
                task_id=trajectory.task_id,
                model_id=trajectory.model_id,
                replicate=trajectory.replicate,
                passed=False,
                score=0.0,
                grader_type="deterministic_code",
                judge_model=None,
                details=details,
                trace_id=trajectory.trace_id,
            )

        if self.grader_fn is None:
            self.preflight_check()

        passed = False
        try:
            if self.grader_fn is not None:
                passed = self.grader_fn(case_data, task_output, self.fhir_api_base) is True
            else:
                refsol = self._get_refsol_module()
                grader_func = getattr(refsol, task_type)
                passed = grader_func(case_data, task_output, self.fhir_api_base) is True
        except Exception as exc:
            raise RuntimeError(
                f"Reference grading failed for {trajectory.trace_id}: {exc}"
            ) from exc

        return GradingResult(
            run_id=trajectory.run_id,
            benchmark=trajectory.benchmark,
            task_id=trajectory.task_id,
            model_id=trajectory.model_id,
            replicate=trajectory.replicate,
            passed=passed,
            score=1.0 if passed else 0.0,
            grader_type="deterministic_code",
            judge_model=None,
            details=details,
            trace_id=trajectory.trace_id,
        )

    def grade_many(
        self,
        trajectories: Sequence[TrajectoryRecord],
        *,
        output_path: Path | None = None,
    ) -> list[GradingResult]:
        """Deduplicate by `trace_id`, preflight-check FHIR, grade, and write atomically."""
        unique = deduplicate_trajectories(trajectories)
        if unique:
            self.preflight_check()
        results = [self.grade(traj) for traj in unique]
        if output_path is not None:
            write_jsonl(output_path, results)
        return results


def summarize_medagentbench_grades(
    trajectories: Sequence[TrajectoryRecord],
    results: Sequence[GradingResult],
) -> dict[str, Any]:
    """Compute overall pass@1, 95% Wilson CI, per-category breakdown, statuses, and cost."""
    expected = {t.trace_id for t in trajectories}
    if len(results) != len(expected) or {r.trace_id for r in results} != expected:
        raise ValueError("Expected exactly one grade for each trajectory")
    if any(r.details.get("eval_exception") for r in results):
        raise ValueError("Resolve reference grading exceptions before reporting pass rates")
    n = len(results)
    outcomes = [r.passed for r in results]
    successes = sum(1 for ok in outcomes if ok)
    rate = pass_at_1(outcomes)
    ci_low, ci_high = wilson_ci(successes, n) if n > 0 else (0.0, 0.0)

    by_category: dict[str, list[bool]] = defaultdict(list)
    statuses: Counter[str] = Counter()
    for res in results:
        task_type = str(res.details.get("task_type") or res.task_id.split("_", 1)[0])
        by_category[task_type].append(res.passed)
        statuses[str(res.details.get("status") or "unknown")] += 1

    def _cat_sort_key(item: tuple[str, list[bool]]) -> tuple[int, str]:
        name = item[0]
        if name.startswith("task") and name[4:].isdigit():
            return (int(name[4:]), name)
        return (999, name)

    category_summary = {
        cat: {
            "passed": sum(1 for ok in vals if ok),
            "total": len(vals),
            "pass_at_1": pass_at_1(vals),
        }
        for cat, vals in sorted(by_category.items(), key=_cat_sort_key)
    }

    return {
        "total_tasks": n,
        "passed_tasks": successes,
        "pass_at_1": rate,
        "wilson_ci_95": [ci_low, ci_high],
        "status_counts": dict(statuses),
        "by_category": category_summary,
        "cost_per_successful_task_usd": cost_per_successful_task(trajectories, results),
    }
