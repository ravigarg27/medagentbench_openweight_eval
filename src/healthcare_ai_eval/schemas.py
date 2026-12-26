"""Structured records and JSONL checkpoint helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from filelock import FileLock


class _JsonlSerializable(Protocol):
    def to_json(self) -> str: ...


def dumps_jsonl(obj: Any) -> str:
    """Serialize an object to a single JSONL-safe line (escaping U+2028/U+2029)."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def fingerprint(*values: Any) -> str:
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def require_distinct_paths(*paths: Path) -> None:
    seen: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or any(
            resolved.exists() and other.exists() and resolved.samefile(other) for other in seen
        ):
            raise ValueError(f"Input and output paths overlap: {path}")
        seen.append(resolved)


def checkpoint_lock(path: Path) -> FileLock:
    """Lock a stable sibling because atomic replacement changes the checkpoint inode."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(path.with_name(f".{path.name}.lock"), timeout=0)


def recover_checkpoint_tail(path: Path) -> None:
    """Repair only an interrupted final append. Preserve corrupt bytes for inspection."""
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) == b"\n":
            return
        stream.seek(0)
        for raw in stream:
            line = raw
    try:
        json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".partial-", delete=False
        ) as backup:
            backup.write(line)
        warnings.warn(f"Recovered interrupted checkpoint tail into {backup.name}", stacklevel=2)
        with path.open("r+b") as stream:
            stream.truncate(path.stat().st_size - len(line))
    else:
        with path.open("ab") as stream:
            stream.write(b"\n")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def make_trace_id(
    run_id: str,
    benchmark: str,
    task_id: str,
    model_id: str,
    replicate: int = 0,
) -> str:
    """Build a matching receipt ID linking trajectories, grades, and failure audits."""
    return f"{run_id}:{benchmark}:{task_id}:{model_id}:r{replicate}"


@dataclass
class ToolCallRecord:
    """Single tool/FHIR invocation recorded during an agent turn."""

    name: str
    arguments: dict[str, Any]
    response_status: str | None = None
    response_payload: str | None = None
    latency_ms: float | None = None
    error: str | None = None


@dataclass
class TurnRecord:
    """Single conversational or agentic step within a trajectory."""

    turn_index: int
    role: str
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class TrajectoryRecord:
    """Complete raw trajectory logged before grading so generation & grading stay decoupled."""

    run_id: str
    benchmark: str
    task_id: str
    model_id: str
    replicate: int = 0
    specialty: str | None = None
    system_prompt_hash: str | None = None
    provider_route: str | None = None
    checkpoint_id: str | None = None
    serving_precision: str | None = None
    decoding: dict[str, Any] = field(default_factory=dict)
    turns: list[TurnRecord] = field(default_factory=list)
    final_output: str = ""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str | None = None
    dua_restricted: bool = False
    trace_id: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    experiment_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.trace_id:
            self.trace_id = make_trace_id(
                self.run_id, self.benchmark, self.task_id, self.model_id, self.replicate
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return dumps_jsonl(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryRecord:
        turns: list[TurnRecord] = []
        for raw_turn in data.get("turns", []):
            tool_calls = [ToolCallRecord(**tc) for tc in raw_turn.get("tool_calls", [])]
            turns.append(
                TurnRecord(
                    turn_index=raw_turn["turn_index"],
                    role=raw_turn["role"],
                    content=raw_turn.get("content", ""),
                    reasoning_content=raw_turn.get("reasoning_content"),
                    tool_calls=tool_calls,
                    input_tokens=raw_turn.get("input_tokens", 0),
                    output_tokens=raw_turn.get("output_tokens", 0),
                    reasoning_tokens=raw_turn.get("reasoning_tokens", 0),
                    latency_ms=raw_turn.get("latency_ms", 0.0),
                )
            )
        kwargs = {k: v for k, v in data.items() if k != "turns"}
        return cls(**kwargs, turns=turns)

    @classmethod
    def from_json(cls, line: str) -> TrajectoryRecord:
        return cls.from_dict(json.loads(line))


@dataclass
class GradingResult:
    """Decoupled grading output associated with a TrajectoryRecord."""

    run_id: str
    benchmark: str
    task_id: str
    model_id: str
    passed: bool
    score: float
    replicate: int = 0
    grader_type: str = "deterministic_code"
    judge_model: str | None = None
    length_adjusted_score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    graded_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not self.trace_id:
            self.trace_id = make_trace_id(
                self.run_id, self.benchmark, self.task_id, self.model_id, self.replicate
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return dumps_jsonl(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradingResult:
        return cls(**data)

    @classmethod
    def from_json(cls, line: str) -> GradingResult:
        return cls.from_dict(json.loads(line))


@dataclass
class FailureAuditRecord:
    """Manual Phase 4 trajectory audit row supporting primary + secondary failure tags."""

    run_id: str
    benchmark: str
    task_id: str
    model_id: str
    passed: bool
    primary_failure_tag: str
    secondary_failure_tags: list[str] = field(default_factory=list)
    specialty: str | None = None
    turn_count: int = 0
    tool_calls: int = 0
    reviewer: str = ""
    clinician_verified: bool = False
    notes: str = ""
    replicate: int = 0
    trace_id: str = ""

    def __post_init__(self) -> None:
        if not self.trace_id:
            self.trace_id = make_trace_id(
                self.run_id, self.benchmark, self.task_id, self.model_id, self.replicate
            )


def deduplicate_trajectories(
    records: Sequence[TrajectoryRecord],
) -> list[TrajectoryRecord]:
    """Keep the latest TrajectoryRecord per `trace_id`, preserving last-seen order."""
    latest: dict[str, TrajectoryRecord] = {}
    for rec in records:
        if rec.trace_id in latest:
            del latest[rec.trace_id]
        latest[rec.trace_id] = rec
    return list(latest.values())


def append_jsonl(path: Path, record: _JsonlSerializable) -> None:
    """Append a single JSONL-serializable record to a checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.to_json() + "\n")
        handle.flush()


def write_jsonl(path: Path, records: Sequence[_JsonlSerializable]) -> None:
    """Atomically write JSONL-serializable records using a unique temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            for record in records:
                handle.write(record.to_json() + "\n")
            handle.flush()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def load_jsonl(
    path: Path,
    *,
    deduplicate: bool = False,
) -> list[TrajectoryRecord]:
    """Load TrajectoryRecord entries from a JSONL checkpoint file."""
    if not path.exists():
        return []
    records: list[TrajectoryRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(TrajectoryRecord.from_json(stripped))
    return deduplicate_trajectories(records) if deduplicate else records


def load_grades_jsonl(path: Path) -> dict[str, GradingResult]:
    """Load GradingResult entries from a JSONL file, keyed by latest `trace_id`."""
    if not path.exists():
        return {}
    grades: dict[str, GradingResult] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                res = GradingResult.from_json(stripped)
                grades[res.trace_id] = res
    return grades
