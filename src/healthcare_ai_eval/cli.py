"""CLI entrypoint for healthcare-ai-eval."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from healthcare_ai_eval.healthbench_adapter import (
    convert_healthbench_professional_file,
    load_healthbench_professional,
)
from healthcare_ai_eval.runners.healthbench import (
    HealthBenchRunner,
    build_extra_body,
    load_model_config,
    strip_route_prefix,
)
from healthcare_ai_eval.schemas import load_grades_jsonl, load_jsonl
from healthcare_ai_eval.tracing import export_traces_html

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

    print("\nEnvironment checks (informational):")
    env_exists = (root / ".env").is_file()
    docker_found = shutil.which("docker") is not None
    uv_found = shutil.which("uv") is not None
    print(f"  {'[OK]' if env_exists else '[PENDING]':9s} .env present")
    print(f"  {'[OK]' if uv_found else '[PENDING]':9s} uv available")
    print(
        f"  {'[OK]' if docker_found else '[PENDING]':9s} docker available "
        "(required for MedAgentBench / PhysicianBench)"
    )

    if missing:
        print(f"\nStatus: {missing} scaffold item(s) missing.")
        return 1
    print("\nStatus: Scaffold complete. Next: resolve docs/evaluation-concerns-and-risks.md.")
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


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.benchmark != "healthbench_professional":
        return _cmd_stub(
            "Phase 1",
            f"Benchmark {args.benchmark!r} requires OrbStack/Docker + FHIR container first. "
            "See infra/README.md.",
        )

    if args.limit < 1:
        print(f"Error: --limit must be >= 1, got {args.limit}", file=sys.stderr)
        return 1
    dataset_path = (
        args.dataset.resolve()
        if args.dataset
        else root / "data" / "healthbench_professional" / "healthbench_professional_eval.jsonl"
    )
    models_yaml = root / "configs" / "models.yaml"
    model_cfg = load_model_config(models_yaml, args.model)
    rows = load_healthbench_professional(dataset_path, limit=args.limit)
    total_rubrics = sum(len(r["rubrics"]) for r in rows)

    provider_route = str(model_cfg.get("provider_route") or args.model)
    wire_model = strip_route_prefix(provider_route)
    decoding = model_cfg.get("decoding") or {}
    reasoning_effort = decoding.get("reasoning_effort")
    extra_body = build_extra_body(model_cfg)
    api_key_env = model_cfg.get("api_key_env")
    base_url_env = model_cfg.get("base_url_env")
    key_ok = (not api_key_env) or bool(os.environ.get(str(api_key_env)))
    url_ok = (not base_url_env) or bool(os.environ.get(str(base_url_env)))

    print(f"Smoke-test plan ({args.benchmark}):")
    print(f"  Model ID:      {args.model}")
    print(f"  Provider:      {model_cfg.get('provider')} ({model_cfg.get('billing_bucket')})")
    print(f"  Wire model:    {wire_model}")
    print(f"  Reasoning:     {reasoning_effort or 'default'}")
    print(f"  ZDR mode:      {model_cfg.get('zdr_mode')} | extra_body={extra_body}")
    print(f"  Tasks loaded:  {len(rows)} ({total_rubrics} total rubric items)")
    print(f"  Env key ({api_key_env}): {'OK' if key_ok else 'MISSING'}")
    print(f"  Env URL ({base_url_env}): {'OK' if url_ok else 'MISSING'}")

    if args.dry_run:
        print("\nDry run complete — zero API calls made.")
        return 0

    runs_dir = root / "runs"
    runner = HealthBenchRunner(
        runs_dir=runs_dir,
        dataset_path=dataset_path,
        model_config=model_cfg,
    )
    task_ids = runner.load_tasks(limit=args.limit)
    trajectories = runner.run_matrix(
        run_id=args.run_id,
        task_ids=task_ids,
        model_id=args.model,
        replicates=1,
        zdr_verified=bool(model_cfg.get("zdr_verified", False)),
        resume=True,
    )
    out_jsonl = runner.checkpoint_path(args.run_id, args.model)
    print(f"\nCompleted {len(trajectories)} trajectory(ies) -> {out_jsonl}")

    if args.export_html:
        html_path = root / "traces" / args.benchmark / f"{args.run_id}__{args.model}.html"
        export_traces_html(trajectories, html_path)
        print(f"Exported offline trace viewer -> {html_path}")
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
        help="Phase 1: run a small smoke test (supports --dry-run on HealthBench Professional).",
    )
    smoke_parser.add_argument(
        "--benchmark",
        default="healthbench_professional",
        choices=["healthbench_professional", "medagentbench", "physicianbench"],
    )
    smoke_parser.add_argument("--model", required=True, help="Model id from configs/models.yaml.")
    smoke_parser.add_argument("--limit", type=int, default=15, help="Number of tasks to run.")
    smoke_parser.add_argument("--run-id", default="smoke-hb", help="Run identifier prefix.")
    smoke_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override path for HealthBench Professional JSONL.",
    )
    smoke_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, dataset, and env vars without calling any API.",
    )
    smoke_parser.add_argument(
        "--export-html",
        action="store_true",
        help="Write an offline HTML trace viewer to traces/ after completion.",
    )

    conv_parser = sub.add_parser(
        "convert-healthbench",
        help="Convert HF openai/healthbench-professional JSONL to simple-evals format.",
    )
    conv_parser.add_argument("--input", type=Path, required=True)
    conv_parser.add_argument("--output", type=Path, required=True)

    sub.add_parser("run", help="Phase 2: execute locked model/benchmark matrix (stub).")
    sub.add_parser("grade", help="Phase 3: run decoupled graders on saved JSONL (stub).")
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
        return _cmd_stub(
            "Phase 2",
            "Verify provider slugs/ZDR flags in configs/models.yaml and lock protocol.yaml.",
        )
    if args.command == "grade":
        return _cmd_stub(
            "Phase 3",
            "Run decoupled deterministic and LLM rubric graders over runs/**/*.jsonl.",
        )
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
