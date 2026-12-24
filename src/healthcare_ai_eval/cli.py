"""CLI entrypoint for healthcare-ai-eval."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from healthcare_ai_eval.graders.medagentbench import (
    REFSOL_DOWNLOAD_HINT,
    MedAgentBenchGrader,
    find_refsol_path,
    summarize_medagentbench_grades,
)
from healthcare_ai_eval.healthbench_adapter import (
    convert_healthbench_professional_file,
    load_healthbench_professional,
)
from healthcare_ai_eval.llm_client import (
    build_extra_body,
    load_model_config,
    strip_route_prefix,
    validate_model_config_preflight,
)
from healthcare_ai_eval.runners.healthbench import HealthBenchRunner
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_FHIR_API_BASE,
    DEFAULT_MEDAGENTBENCH_DATA,
    DEFAULT_MEDAGENTBENCH_FUNCS,
    MedAgentBenchRunner,
    load_medagentbench_functions,
    load_medagentbench_tasks,
    normalize_fhir_api_base,
    verify_fhir_server,
)
from healthcare_ai_eval.schemas import load_grades_jsonl, load_jsonl
from healthcare_ai_eval.tracing import (
    LangfuseTraceSink,
    export_traces_html,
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
    print(
        f"  {'[OK]' if lf_ok else '[PENDING]':9s} "
        f"langfuse-lite trace viewer ({lf_host})"
    )

    if missing:
        print(f"\nStatus: {missing} scaffold item(s) missing.")
        return 1
    print("\nStatus: Scaffold complete. Next: Phase 1A MedAgentBench smoke test.")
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
    print(f"  Reasoning:     {reasoning_effort or 'default'}")
    print(f"  ZDR mode:      {model_cfg.get('zdr_mode')} | extra_body={extra_body}")
    print(f"  Env key ({api_key_env}): {'OK' if key_ok else 'MISSING'}")
    print(f"  Env URL ({base_url_env}): {'OK' if url_ok else 'MISSING'}")


def _build_langfuse_sink(
    args: argparse.Namespace,
    *,
    dua_restricted: bool = False,
) -> LangfuseTraceSink | None:
    """Create a LangfuseTraceSink when `--langfuse` is requested, enforcing DUA localhost rules."""
    if not getattr(args, "langfuse", False):
        return None
    sink = LangfuseTraceSink(host=getattr(args, "langfuse_host", None))
    if dua_restricted:
        from healthcare_ai_eval.tracing import validate_local_host

        validate_local_host(sink.host, dua_restricted=True)
    return sink


def _run_medagentbench(
    args: argparse.Namespace,
    *,
    root: Path,
    model_cfg: dict,
    run_id: str,
    limit: int | None,
    stratified: bool,
    resume: bool,
    dry_run: bool,
    label: str,
) -> int:
    validate_model_config_preflight(model_cfg, model_id=args.model, require_env=False)
    data_path = (
        args.dataset.resolve() if args.dataset else root / DEFAULT_MEDAGENTBENCH_DATA
    )
    func_path = root / DEFAULT_MEDAGENTBENCH_FUNCS
    fhir_url = normalize_fhir_api_base(
        args.fhir_url or os.environ.get("MEDAGENTBENCH_FHIR_URL") or DEFAULT_FHIR_API_BASE
    )
    tasks = load_medagentbench_tasks(data_path, limit=limit, stratified=stratified)
    funcs = load_medagentbench_functions(func_path)
    cats = Counter(str(t["id"]).split("_", 1)[0] for t in tasks)

    def _cat_key(item: tuple[str, int]) -> tuple[int, str]:
        name = item[0]
        if name.startswith("task") and name[4:].isdigit():
            return (int(name[4:]), name)
        return (999, name)

    cat_str = ", ".join(f"{k}:{v}" for k, v in sorted(cats.items(), key=_cat_key))
    refsol_path = find_refsol_path(root)

    _print_common_plan(
        label=label,
        benchmark="medagentbench",
        model_id=args.model,
        model_cfg=model_cfg,
    )
    print(
        f"  Tasks loaded:  {len(tasks)} "
        f"({'stratified' if stratified else 'sequential'}: {cat_str})"
    )
    print(f"  FHIR funcs:    {len(funcs)} endpoint(s) ({func_path.name})")
    print(f"  FHIR URL:      {fhir_url}")
    print(f"  refsol.py:     {'OK' if refsol_path else 'MISSING (needed for grading)'}")
    trace_sink = _build_langfuse_sink(args, dua_restricted=False)
    lf_ok = True
    if trace_sink is not None:
        lf_ok = verify_langfuse_server(trace_sink.host, timeout=2.0)
        print(
            f"  Langfuse:      {trace_sink.host} "
            f"({'OK' if lf_ok else 'UNREACHABLE — run `uvx langfuse-lite serve`'})"
        )

    if dry_run:
        fhir_ok = verify_fhir_server(fhir_url, timeout=3.0)
        print(f"  FHIR server:   {'OK (HTTP 200)' if fhir_ok else 'UNREACHABLE (start Docker)'}")
        print("\nDry run complete — zero API calls made.")
        return 0

    if trace_sink is not None and not lf_ok:
        print(
            f"Error: --langfuse requested but Langfuse is unreachable at {trace_sink.host}. "
            "Start it with `uvx langfuse-lite serve` or omit `--langfuse`.",
            file=sys.stderr,
        )
        return 1

    runner = MedAgentBenchRunner(
        runs_dir=root / "runs",
        data_path=data_path,
        func_path=func_path,
        fhir_api_base=fhir_url,
        model_config=model_cfg,
        trace_sink=trace_sink,
    )
    task_ids = runner.load_tasks(limit=limit, stratified=stratified)
    try:
        trajectories = runner.run_matrix(
            run_id=run_id,
            task_ids=task_ids,
            model_id=args.model,
            replicates=1,
            zdr_verified=bool(model_cfg.get("zdr_verified", False)),
            resume=resume,
        )
    finally:
        if trace_sink is not None:
            trace_sink.shutdown()
    out_jsonl = runner.checkpoint_path(run_id, args.model)
    print(f"\nCompleted {len(trajectories)} trajectory(ies) -> {out_jsonl}")
    if trace_sink is not None:
        print(f"Mirrored traces to Langfuse -> {trace_sink.host}")

    if args.export_html:
        html_path = root / "traces" / "medagentbench" / f"{run_id}__{args.model}.html"
        export_traces_html(trajectories, html_path)
        print(f"Exported offline trace viewer -> {html_path}")
    return 0


def _run_healthbench(
    args: argparse.Namespace,
    *,
    root: Path,
    model_cfg: dict,
    run_id: str,
    limit: int | None,
    resume: bool,
    dry_run: bool,
    label: str,
) -> int:
    validate_model_config_preflight(model_cfg, model_id=args.model, require_env=False)
    dataset_path = (
        args.dataset.resolve()
        if args.dataset
        else root / "data" / "healthbench_professional" / "healthbench_professional_eval.jsonl"
    )
    rows = load_healthbench_professional(dataset_path, limit=limit)
    total_rubrics = sum(len(r["rubrics"]) for r in rows)

    _print_common_plan(
        label=label,
        benchmark="healthbench_professional",
        model_id=args.model,
        model_cfg=model_cfg,
    )
    print(f"  Tasks loaded:  {len(rows)} ({total_rubrics} total rubric items)")
    trace_sink = _build_langfuse_sink(args, dua_restricted=False)
    lf_ok = True
    if trace_sink is not None:
        lf_ok = verify_langfuse_server(trace_sink.host, timeout=2.0)
        print(
            f"  Langfuse:      {trace_sink.host} "
            f"({'OK' if lf_ok else 'UNREACHABLE — run `uvx langfuse-lite serve`'})"
        )

    if dry_run:
        print("\nDry run complete — zero API calls made.")
        return 0

    if trace_sink is not None and not lf_ok:
        print(
            f"Error: --langfuse requested but Langfuse is unreachable at {trace_sink.host}. "
            "Start it with `uvx langfuse-lite serve` or omit `--langfuse`.",
            file=sys.stderr,
        )
        return 1

    runner = HealthBenchRunner(
        runs_dir=root / "runs",
        dataset_path=dataset_path,
        model_config=model_cfg,
        trace_sink=trace_sink,
    )
    task_ids = runner.load_tasks(limit=limit)
    try:
        trajectories = runner.run_matrix(
            run_id=run_id,
            task_ids=task_ids,
            model_id=args.model,
            replicates=1,
            zdr_verified=bool(model_cfg.get("zdr_verified", False)),
            resume=resume,
        )
    finally:
        if trace_sink is not None:
            trace_sink.shutdown()
    out_jsonl = runner.checkpoint_path(run_id, args.model)
    print(f"\nCompleted {len(trajectories)} trajectory(ies) -> {out_jsonl}")
    if trace_sink is not None:
        print(f"Mirrored traces to Langfuse -> {trace_sink.host}")

    if args.export_html:
        html_path = (
            root / "traces" / "healthbench_professional" / f"{run_id}__{args.model}.html"
        )
        export_traces_html(trajectories, html_path)
        print(f"Exported offline trace viewer -> {html_path}")
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.limit < 1:
        print(f"Error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 1
    if args.benchmark == "physicianbench":
        return _cmd_stub(
            "Phase 1C",
            "PhysicianBench requires OrbStack/Docker + Redivis `fhir-full:v1` + ZDR verification.",
        )

    model_cfg = load_model_config(root / "configs" / "models.yaml", args.model)
    default_run_id = (
        "smoke-mab" if args.benchmark == "medagentbench" else "smoke-hb"
    )
    run_id = args.run_id or default_run_id

    if args.benchmark == "medagentbench":
        return _run_medagentbench(
            args,
            root=root,
            model_cfg=model_cfg,
            run_id=run_id,
            limit=args.limit,
            stratified=not args.sequential,
            resume=True,
            dry_run=args.dry_run,
            label="Smoke-test plan",
        )
    return _run_healthbench(
        args,
        root=root,
        model_cfg=model_cfg,
        run_id=run_id,
        limit=args.limit,
        resume=True,
        dry_run=args.dry_run,
        label="Smoke-test plan",
    )


def _cmd_run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.limit is not None and args.limit < 1:
        print(f"Error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 1
    if args.benchmark == "physicianbench":
        return _cmd_stub(
            "Phase 2",
            "PhysicianBench runner requires Phase 1C setup, ZDR verification & protocol lock.",
        )

    model_cfg = load_model_config(root / "configs" / "models.yaml", args.model)
    resume = not args.no_resume

    if args.benchmark == "medagentbench":
        return _run_medagentbench(
            args,
            root=root,
            model_cfg=model_cfg,
            run_id=args.run_id,
            limit=args.limit,
            stratified=args.stratified,
            resume=resume,
            dry_run=args.dry_run,
            label="Run plan",
        )
    return _run_healthbench(
        args,
        root=root,
        model_cfg=model_cfg,
        run_id=args.run_id,
        limit=args.limit,
        resume=resume,
        dry_run=args.dry_run,
        label="Run plan",
    )


def _cmd_grade(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.benchmark != "medagentbench":
        return _cmd_stub(
            "Phase 3",
            f"Grader for {args.benchmark!r} is not wired into CLI yet. "
            "MedAgentBench deterministic grading is ready via `--benchmark medagentbench`.",
        )

    input_path = args.input.resolve()
    if not input_path.is_file():
        print(f"Error: trajectory JSONL not found: {input_path}", file=sys.stderr)
        return 1

    data_path = (
        args.dataset.resolve() if args.dataset else root / DEFAULT_MEDAGENTBENCH_DATA
    )
    refsol_path = find_refsol_path(root, args.refsol.resolve() if args.refsol else None)
    if refsol_path is None:
        print(f"Error: refsol.py not found. {REFSOL_DOWNLOAD_HINT}", file=sys.stderr)
        return 1

    fhir_url = normalize_fhir_api_base(
        args.fhir_url or os.environ.get("MEDAGENTBENCH_FHIR_URL") or DEFAULT_FHIR_API_BASE
    )
    output_path = (
        args.output.resolve()
        if args.output
        else input_path.with_suffix(".grades.jsonl")
    )

    raw_trajectories = load_jsonl(input_path)
    wrong_bench = [t.benchmark for t in raw_trajectories if t.benchmark != "medagentbench"]
    if wrong_bench:
        print(
            f"Error: {input_path} contains non-medagentbench records ({wrong_bench[0]!r}).",
            file=sys.stderr,
        )
        return 1

    grader = MedAgentBenchGrader(
        data_path=data_path,
        refsol_path=refsol_path,
        fhir_api_base=fhir_url,
        verify_fhir=not args.no_verify_fhir,
    )
    try:
        results = grader.grade_many(raw_trajectories, output_path=output_path)
    except ConnectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    summary = summarize_medagentbench_grades(raw_trajectories, results)

    any_dua = any(t.dua_restricted for t in raw_trajectories)
    trace_sink = _build_langfuse_sink(args, dua_restricted=any_dua)
    if trace_sink is not None:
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
                trace_sink.record_grade(
                    res, dua_restricted=dua_by_id.get(res.trace_id, any_dua)
                )
        finally:
            trace_sink.shutdown()
        print(f"Mirrored {len(results)} grade score(s) to Langfuse -> {trace_sink.host}")

    ci_lo, ci_hi = summary["wilson_ci_95"]
    print(f"Graded {summary['total_tasks']} MedAgentBench task(s) -> {output_path}")
    print(
        f"  pass@1: {summary['passed_tasks']}/{summary['total_tasks']} "
        f"({summary['pass_at_1'] * 100:.1f}%, 95% Wilson CI: "
        f"[{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%])"
    )
    print(f"  Statuses: {summary['status_counts']}")
    if summary["cost_per_successful_task_usd"] is not None:
        print(
            f"  Cost / successful task: ${summary['cost_per_successful_task_usd']:.4f}"
        )
    print("  By category:")
    for cat, stats in summary["by_category"].items():
        print(
            f"    {cat:7s} {stats['passed']:2d}/{stats['total']:2d} "
            f"({stats['pass_at_1'] * 100:5.1f}%)"
        )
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
                sink.record_grade(
                    res, dua_restricted=dua_by_id.get(res.trace_id, any_dua)
                )
                grade_count += 1
    finally:
        sink.shutdown()
    print(
        f"Pushed {len(trajectories)} trace(s) and {grade_count} grade(s) to {sink.host}"
    )
    return 0


def _cmd_stub(phase_label: str, detail: str) -> int:
    print(f"[{phase_label}] Not implemented yet — scaffolding only.", file=sys.stderr)
    print(f"Next step: {detail}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hc-eval",
        description="Open-weights healthcare AI evaluation harness CLI.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to current working directory).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Check scaffold completeness and local tool readiness.")

    smoke_parser = sub.add_parser(
        "smoke-test",
        help="Phase 1: run a small smoke test (defaults to MedAgentBench, zero LLM judge).",
    )
    smoke_parser.add_argument(
        "--benchmark",
        default="medagentbench",
        choices=["medagentbench", "healthbench_professional", "physicianbench"],
    )
    smoke_parser.add_argument("--model", required=True, help="Model id from configs/models.yaml.")
    smoke_parser.add_argument("--limit", type=int, default=20, help="Number of tasks to run.")
    smoke_parser.add_argument(
        "--run-id",
        default=None,
        help="Run identifier prefix (defaults to smoke-mab or smoke-hb).",
    )
    smoke_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override path for the benchmark dataset file.",
    )
    smoke_parser.add_argument(
        "--fhir-url",
        default=None,
        help="Optional override for MedAgentBench FHIR base URL.",
    )
    smoke_parser.add_argument(
        "--sequential",
        action="store_true",
        help="For MedAgentBench, take the first N tasks sequentially instead of stratified.",
    )
    smoke_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, dataset, FHIR server, and env vars without calling any LLM API.",
    )
    smoke_parser.add_argument(
        "--export-html",
        action="store_true",
        help="Write an offline HTML trace viewer to traces/<benchmark>/ after completion.",
    )
    smoke_parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Mirror completed trajectories live to local langfuse-lite (http://localhost:3000).",
    )
    smoke_parser.add_argument(
        "--langfuse-host",
        default=None,
        help="Optional override for Langfuse base URL (defaults to LANGFUSE_BASE_URL / localhost).",
    )

    conv_parser = sub.add_parser(
        "convert-healthbench",
        help="Convert HF openai/healthbench-professional JSONL to simple-evals format.",
    )
    conv_parser.add_argument("--input", type=Path, required=True)
    conv_parser.add_argument("--output", type=Path, required=True)

    run_parser = sub.add_parser(
        "run",
        help="Phase 2: execute a benchmark run for a model with JSONL checkpointing.",
    )
    run_parser.add_argument(
        "--benchmark",
        default="medagentbench",
        choices=["medagentbench", "healthbench_professional", "physicianbench"],
    )
    run_parser.add_argument("--model", required=True, help="Model id from configs/models.yaml.")
    run_parser.add_argument("--run-id", required=True, help="Run identifier prefix.")
    run_parser.add_argument("--limit", type=int, default=None, help="Optional task cap.")
    run_parser.add_argument(
        "--stratified",
        action="store_true",
        help="For MedAgentBench with --limit, sample evenly across task1..task10.",
    )
    run_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Truncate existing checkpoint JSONL and rerun from scratch.",
    )
    run_parser.add_argument("--dataset", type=Path, default=None)
    run_parser.add_argument("--fhir-url", default=None)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--export-html", action="store_true")
    run_parser.add_argument("--langfuse", action="store_true")
    run_parser.add_argument("--langfuse-host", default=None)

    grade_parser = sub.add_parser(
        "grade",
        help="Phase 3: run decoupled graders on saved JSONL (MedAgentBench deterministic ready).",
    )
    grade_parser.add_argument(
        "--benchmark",
        default="medagentbench",
        choices=["medagentbench", "healthbench_professional", "physicianbench"],
    )
    grade_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a saved runs/<benchmark>/*.jsonl trajectory file.",
    )
    grade_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for *.grades.jsonl (defaults next to --input).",
    )
    grade_parser.add_argument(
        "--refsol",
        type=Path,
        default=None,
        help="Optional explicit path to MedAgentBench refsol.py.",
    )
    grade_parser.add_argument("--dataset", type=Path, default=None)
    grade_parser.add_argument("--fhir-url", default=None)
    grade_parser.add_argument(
        "--no-verify-fhir",
        action="store_true",
        help="Skip live FHIR /metadata reachability check before grading (offline task1 only).",
    )
    grade_parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Also attach computed pass/fail scores to matching traces in local langfuse-lite.",
    )
    grade_parser.add_argument("--langfuse-host", default=None)

    sub.add_parser("audit", help="Phase 4: summarize failure taxonomy audit CSV (stub).")
    sub.add_parser("report", help="Phase 5: generate cross-benchmark scorecards (stub).")

    export_parser = sub.add_parser(
        "export-traces",
        help="Convert a saved JSONL recording into a self-contained offline HTML viewer.",
    )
    export_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a saved runs/*.jsonl trajectory file.",
    )
    export_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the offline HTML viewer file.",
    )
    export_parser.add_argument(
        "--grades",
        type=Path,
        default=None,
        help="Optional path to a saved *.grades.jsonl file to attach pass/fail badges.",
    )

    push_parser = sub.add_parser(
        "push-traces",
        help="Push saved JSONL trajectories (and optional grades) to local langfuse-lite.",
    )
    push_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a saved runs/<benchmark>/*.jsonl trajectory file.",
    )
    push_parser.add_argument(
        "--grades",
        type=Path,
        default=None,
        help="Optional path to a saved *.grades.jsonl file to attach pass/fail scores.",
    )
    push_parser.add_argument(
        "--host",
        default=None,
        help="Langfuse base URL (defaults to LANGFUSE_BASE_URL / http://localhost:3000).",
    )
    push_parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip HTTP reachability check before pushing traces.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        return _cmd_status(args.root.resolve())
    if args.command == "smoke-test":
        return _cmd_smoke_test(args)
    if args.command == "convert-healthbench":
        count = convert_healthbench_professional_file(
            args.input.resolve(), args.output.resolve()
        )
        print(f"Converted {count} row(s) -> {args.output.resolve()}")
        return 0
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "grade":
        return _cmd_grade(args)
    if args.command == "audit":
        return _cmd_stub(
            "Phase 4",
            "Populate audits/failure_audit_template.csv from stratified failed trajectories.",
        )
    if args.command == "report":
        return _cmd_stub(
            "Phase 5",
            "Aggregate scorecards into reports/ (never publish raw DUA-restricted payloads).",
        )
    if args.command == "push-traces":
        return _cmd_push_traces(args)
    if args.command == "export-traces":
        input_path = args.input.resolve()
        if not input_path.is_file():
            print(f"Error: input file not found: {input_path}", file=sys.stderr)
            return 1
        grades = None
        if args.grades is not None:
            grades_path = args.grades.resolve()
            if not grades_path.is_file():
                print(f"Error: grades file not found: {grades_path}", file=sys.stderr)
                return 1
            grades = load_grades_jsonl(grades_path)
        trajectories = load_jsonl(input_path, deduplicate=True)
        out_path = export_traces_html(trajectories, args.output.resolve(), grades=grades)
        print(f"Exported {len(trajectories)} trace(s) to {out_path}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
