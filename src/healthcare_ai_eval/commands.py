"""Workspace readiness, environment and trace commands."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from healthcare_ai_eval.graders.medagentbench import (
    find_refsol_path,
)
from healthcare_ai_eval.llm_client import (
    VercelBudgetGuard,
    build_extra_body,
    strip_route_prefix,
)
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_MEDAGENTBENCH_DATA,
    DEFAULT_MEDAGENTBENCH_FUNCS,
)
from healthcare_ai_eval.schemas import (
    load_grades_jsonl,
    load_jsonl,
)
from healthcare_ai_eval.tracing import (
    LangfuseTraceSink,
    verify_langfuse_server,
)

REQUIRED_FILES = (
    "open-weights-healthcare-ai-eval-plan.md",
    "docs/evaluation-concerns-and-risks.md",
    "docs/harness-architecture-comparison.md",
    "README.md",
    "pyproject.toml",
    ".env.example",
    "configs/models.yaml",
    "configs/benchmarks.yaml",
    "configs/protocol.yaml",
    "configs/litellm_config.example.yaml",
    "infra/docker-compose.fhir.yml",
    "infra/README.md",
    "audits/failure_audit_template.csv",
)

REQUIRED_DIRS = (
    "configs",
    "docs",
    "infra",
    "audits",
    "data",
    "runs",
    "reports",
    "src/healthcare_ai_eval",
    "tests",
)


def _cmd_status(root: Path) -> int:
    _load_env_file(root)
    print(f"Workspace: {root}")
    missing = 0

    print("\nDirectories:")
    for rel in REQUIRED_DIRS:
        ok = (root / rel).is_dir()
        marker = "[OK]" if ok else "[MISSING]"
        print(f"  {marker:9s} {rel}/")
        if not ok:
            missing += 1

    print("\nScaffold files:")
    for rel in REQUIRED_FILES:
        ok = (root / rel).is_file()
        marker = "[OK]" if ok else "[MISSING]"
        print(f"  {marker:9s} {rel}")
        if not ok:
            missing += 1

    print("\nEnvironment & benchmark readiness (informational):")
    env_exists = (root / ".env").is_file()
    docker_found = shutil.which("docker") is not None
    uv_found = shutil.which("uv") is not None
    mab_data = (root / DEFAULT_MEDAGENTBENCH_DATA).is_file()
    mab_funcs = (root / DEFAULT_MEDAGENTBENCH_FUNCS).is_file()
    mab_refsol = find_refsol_path(root) is not None
    hb_data = (
        root / "data" / "healthbench_professional" / "healthbench_professional_eval.jsonl"
    ).is_file()
    print(f"  {'[OK]' if env_exists else '[PENDING]':9s} .env present")
    print(f"  {'[OK]' if uv_found else '[PENDING]':9s} uv available")
    print(
        f"  {'[OK]' if docker_found else '[PENDING]':9s} docker available "
        "(required for MedAgentBench / PhysicianBench)"
    )
    print(
        f"  {'[OK]' if (mab_data and mab_funcs) else '[PENDING]':9s} "
        "MedAgentBench dataset & funcs_v1.json"
    )
    print(
        f"  {'[OK]' if mab_refsol else '[PENDING]':9s} "
        "MedAgentBench refsol.py (deterministic grader)"
    )
    lf_host = (
        os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or "http://localhost:3000"
    )
    lf_ok = verify_langfuse_server(lf_host, timeout=1.5)
    print(f"  {'[OK]' if hb_data else '[PENDING]':9s} HealthBench Professional JSONL")
    print(f"  {'[OK]' if lf_ok else '[PENDING]':9s} langfuse-lite trace viewer ({lf_host})")

    if missing:
        print(f"\nStatus: {missing} scaffold item(s) missing.")
        return 1
    print(
        "\nStatus: Scaffold complete. Use `hc-eval run` / `hc-eval grade` to execute evaluations."
    )
    return 0


def _load_env_file(root: Path) -> None:
    """Auto-load `<root>/.env` if present (does not overwrite existing shell env vars)."""
    env_path = root / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
        return
    load_dotenv(env_path, override=False)


def _print_common_plan(
    *,
    label: str,
    benchmark: str,
    model_id: str,
    model_cfg: dict,
) -> None:
    provider_route = str(model_cfg.get("provider_route") or model_id)
    wire_model = strip_route_prefix(provider_route)
    decoding = model_cfg.get("decoding") or {}
    reasoning_effort = decoding.get("reasoning_effort")
    extra_body = build_extra_body(model_cfg)
    api_key_env = model_cfg.get("api_key_env")
    base_url_env = model_cfg.get("base_url_env")
    key_ok = (not api_key_env) or bool(os.environ.get(str(api_key_env)))
    url_ok = (not base_url_env) or bool(os.environ.get(str(base_url_env)))

    print(f"{label} ({benchmark}):")
    print(f"  Model ID:      {model_id}")
    print(f"  Provider:      {model_cfg.get('provider')} ({model_cfg.get('billing_bucket')})")
    print(f"  Wire model:    {wire_model}")
    max_out = decoding.get("max_output_tokens", 65536)
    print(f"  Reasoning:     {reasoning_effort or 'default'} | max_output_tokens={max_out}")
    print(f"  ZDR mode:      {model_cfg.get('zdr_mode')} | extra_body={extra_body}")
    print(f"  Env key ({api_key_env}): {'OK' if key_ok else 'MISSING'}")
    print(f"  Env URL ({base_url_env}): {'OK' if url_ok else 'MISSING'}")


def _build_langfuse_sink(
    args: argparse.Namespace,
    *,
    dua_restricted: bool = False,
    flush_each: bool = True,
) -> LangfuseTraceSink | None:
    """Create a LangfuseTraceSink when `--langfuse` is requested, enforcing DUA localhost rules."""
    if not getattr(args, "langfuse", False):
        return None
    sink = LangfuseTraceSink(
        host=getattr(args, "langfuse_host", None),
        flush_each=flush_each,
    )
    if dua_restricted:
        from healthcare_ai_eval.tracing import validate_local_host

        validate_local_host(sink.host, dua_restricted=True)
    return sink


def _build_budget_guard(
    args: argparse.Namespace,
    model_cfg: dict,
) -> VercelBudgetGuard | None:
    """Create a proactive Vercel Token Pass window guard when `--vercel-window-cap` is set."""
    cap = getattr(args, "vercel_window_cap", None)
    if cap is None:
        return None
    if model_cfg.get("provider") != "vercel_ai_gateway":
        raise ValueError("--vercel-window-cap requires a Vercel model")
    return VercelBudgetGuard(max_window_spend_usd=float(cap))


def _mirror_grades_to_langfuse(
    args: argparse.Namespace,
    raw_trajectories: Sequence,
    results: Sequence,
) -> int:
    """Mirror computed grades to Langfuse with batched flushing (`flush_each=False`)."""
    any_dua = any(t.dua_restricted for t in raw_trajectories)
    trace_sink = _build_langfuse_sink(args, dua_restricted=any_dua, flush_each=False)
    if trace_sink is None:
        return 0
    if not verify_langfuse_server(trace_sink.host, timeout=2.0):
        print(
            f"Error: --langfuse requested but Langfuse is unreachable at {trace_sink.host}. "
            "Start it with `uvx langfuse-lite serve` or omit `--langfuse`.",
            file=sys.stderr,
        )
        return 1
    dua_by_id = {t.trace_id: t.dua_restricted for t in raw_trajectories}
    try:
        for res in results:
            trace_sink.record_grade(res, dua_restricted=dua_by_id.get(res.trace_id, any_dua))
    finally:
        trace_sink.shutdown()
    print(f"Mirrored {len(results)} grade score(s) to Langfuse -> {trace_sink.host}")
    return 0


def _cmd_push_traces(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    input_path = args.input.resolve()
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    trajectories = load_jsonl(input_path, deduplicate=True)
    grades_map = None
    if args.grades is not None:
        grades_path = args.grades.resolve()
        if not grades_path.is_file():
            print(f"Error: grades file not found: {grades_path}", file=sys.stderr)
            return 1
        grades_map = load_grades_jsonl(grades_path)

    any_dua = any(t.dua_restricted for t in trajectories)
    sink = LangfuseTraceSink(host=args.host, flush_each=False)
    if any_dua:
        from healthcare_ai_eval.tracing import validate_local_host

        validate_local_host(sink.host, dua_restricted=True)

    if not args.skip_health_check and not verify_langfuse_server(sink.host, timeout=3.0):
        print(
            f"Error: Langfuse server unreachable at {sink.host}. "
            "Start local viewer with `uvx langfuse-lite serve`.",
            file=sys.stderr,
        )
        return 1

    try:
        for traj in trajectories:
            sink.record_trajectory(traj)
        grade_count = 0
        if grades_map:
            dua_by_id = {t.trace_id: t.dua_restricted for t in trajectories}
            for res in grades_map.values():
                sink.record_grade(res, dua_restricted=dua_by_id.get(res.trace_id, any_dua))
                grade_count += 1
    finally:
        sink.shutdown()
    print(f"Pushed {len(trajectories)} trace(s) and {grade_count} grade(s) to {sink.host}")
    return 0


def _cmd_stub(phase_label: str, detail: str) -> int:
    print(f"[{phase_label}] Not implemented yet — scaffolding only.", file=sys.stderr)
    print(f"Next step: {detail}", file=sys.stderr)
    return 1
