"""Resolve executable YAML settings separately from study planning metadata."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    smoke_tasks: PositiveInt
    replicates: PositiveInt = 1
    max_turns: PositiveInt = 8
    max_retries: NonNegativeInt = 3
    initial_backoff_seconds: float = Field(default=2.0, ge=0)
    backoff_multiplier: float = Field(default=2.0, gt=0)
    runs_dir: str = Field(default="runs", min_length=1)
    traces_dir: str = Field(default="traces", min_length=1)
    resume: bool = True
    bootstrap_resamples: PositiveInt = 1000
    decoding: dict = {}
    grader: dict = {}

    def retry_options(self) -> dict:
        return self.model_dump(
            include={"max_retries", "initial_backoff_seconds", "backoff_multiplier"}
        )


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def load_settings(root: Path, benchmark: str) -> Settings:
    directory = root / "configs"
    protocol = _read(directory / "protocol.yaml")
    benchmarks = _read(directory / "benchmarks.yaml")
    try:
        spec = benchmarks.get("benchmarks", {}).get(benchmark, {})
        counts = protocol.get("smoke_test", {}).get("task_counts", {})
        defaults = protocol.get("decoding_defaults", {})
        checkpoint = protocol.get("checkpointing", {})
        decoding = {k: defaults[k] for k in ("temperature", "max_output_tokens") if k in defaults}
        if "reasoning_effort_default" in defaults:
            decoding["reasoning_effort"] = defaults["reasoning_effort_default"]
        return Settings(
            smoke_tasks=counts.get(
                benchmark, 15 if benchmark == "healthbench_professional" else 20
            ),
            replicates=protocol.get("replicates", {}).get(benchmark, 1),
            max_turns=spec.get("max_turns", 8),
            grader=spec.get("grader", {}),
            runs_dir=checkpoint.get("runs_dir", "runs"),
            resume=checkpoint.get("resume_on_restart", True),
            traces_dir=protocol.get("tracing", {}).get("offline_html_export_dir", "traces"),
            bootstrap_resamples=protocol.get("statistics", {}).get("bootstrap_resamples", 1000),
            decoding=decoding,
            **protocol.get("retry_policy", {}),
        )
    except (TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid configuration structure in {directory}") from exc
