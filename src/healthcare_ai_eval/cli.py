"""CLI entrypoint for healthcare-ai-eval."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from filelock import Timeout as LockTimeout

from healthcare_ai_eval.commands import _cmd_push_traces, _cmd_status, _cmd_stub
from healthcare_ai_eval.generation import run_evaluation
from healthcare_ai_eval.graders.healthbench import (
    HEALTHBENCH_LENGTH_ADJUSTMENT_CENTER,
    HEALTHBENCH_LENGTH_ADJUSTMENT_PENALTY_PER_500_CHARS,
)
from healthcare_ai_eval.grading import _cmd_grade
from healthcare_ai_eval.healthbench_adapter import (
    convert_healthbench_professional_file,
)
from healthcare_ai_eval.schemas import (
    checkpoint_lock,
    load_grades_jsonl,
    load_jsonl,
    require_distinct_paths,
)
from healthcare_ai_eval.tracing import (
    export_traces_html,
)


def _execution_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent tasks (supported on HealthBench Professional & MedAgentBench).",
    )
    parser.add_argument(
        "--vercel-window-cap",
        type=float,
        default=None,
        help="Proactively pause Vercel runs when 5h Token Pass window spend reaches this USD cap.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream completions with per-chunk idle timeout instead of blocking per full call.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=45.0,
        help="Per-chunk idle timeout in seconds when --stream is enabled (default: 45).",
    )
    parser.add_argument(
        "--no-adaptive-rate-limit",
        action="store_true",
        help="Disable AIMD adaptive concurrency throttling on HTTP 429 bursts.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high", "none"],
        help="Override decoding.reasoning_effort from configs/models.yaml.",
    )
    parser.add_argument(
        "--max-output-tokens",
        default=None,
        help="Override decoding.max_output_tokens (integer or 'none' to omit cap).",
    )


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
    smoke_parser.add_argument(
        "--limit", type=int, default=None, help="Override protocol smoke count."
    )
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
    _execution_flags(smoke_parser)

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
    _execution_flags(run_parser)

    grade_parser = sub.add_parser(
        "grade",
        help="Phase 3: run decoupled graders on saved JSONL (MedAgentBench & HealthBench ready).",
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
    grade_parser.add_argument(
        "--judge-backend",
        default="openai",
        choices=["openai", "vercel", "google"],
        help=(
            "Judge backend for HealthBench sync grading "
            "(default: openai; google uses GEMINI_API_KEY)."
        ),
    )
    grade_parser.add_argument(
        "--judge-model",
        default=None,
        help="Override judge model slug (defaults to gpt-5.4-2026-03-05 or openai/gpt-5.4).",
    )
    grade_parser.add_argument(
        "--judge-reasoning-effort",
        default=None,
        help="Judge reasoning effort ('low', 'medium', 'high', or 'none'; default: low).",
    )
    grade_parser.add_argument(
        "--length-center",
        type=float,
        default=HEALTHBENCH_LENGTH_ADJUSTMENT_CENTER,
        help="HealthBench length adjustment center in chars (default: 2000.0).",
    )
    grade_parser.add_argument(
        "--length-penalty",
        type=float,
        default=HEALTHBENCH_LENGTH_ADJUSTMENT_PENALTY_PER_500_CHARS,
        help="HealthBench length penalty per 500 chars on [0, 1] scale (default: 0.0147).",
    )
    grade_parser.add_argument(
        "--batch-prepare",
        action="store_true",
        help="Export OpenAI Batch API JSONL + manifest for HealthBench without submitting.",
    )
    grade_parser.add_argument(
        "--batch-submit",
        action="store_true",
        help="Export and submit an OpenAI 24h Batch API job (50% off) for HealthBench.",
    )
    grade_parser.add_argument(
        "--batch-input",
        type=Path,
        default=None,
        help="Path for exported OpenAI Batch request JSONL (defaults next to --input).",
    )
    grade_parser.add_argument(
        "--batch-id",
        default=None,
        help="OpenAI Batch ID to poll/download and parse into *.grades.jsonl.",
    )
    grade_parser.add_argument(
        "--batch-output",
        type=Path,
        default=None,
        help="Local downloaded OpenAI Batch output JSONL to parse offline.",
    )
    grade_parser.add_argument(
        "--batch-manifest",
        type=Path,
        default=None,
        help="Sidecar .manifest.json matching --batch-output (defaults next to --batch-input).",
    )
    grade_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent worker threads for sync HealthBench grading (default: 4).",
    )
    grade_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-grade all tasks instead of resuming existing *.grades.jsonl.",
    )
    grade_parser.add_argument(
        "--no-adaptive-rate-limit",
        action="store_true",
        help="Disable AIMD adaptive concurrency throttling during sync HealthBench grading.",
    )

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
    if args.command in {"smoke-test", "run"}:
        try:
            return run_evaluation(args)
        except (LockTimeout, ValueError, RuntimeError, ConnectionError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.command == "convert-healthbench":
        count = convert_healthbench_professional_file(args.input.resolve(), args.output.resolve())
        print(f"Converted {count} row(s) -> {args.output.resolve()}")
        return 0
    if args.command == "grade":
        try:
            source = args.input.resolve()
            output = args.output or source.with_suffix(".grades.jsonl")
            require_distinct_paths(source, output)
            with checkpoint_lock(source), checkpoint_lock(output):
                return _cmd_grade(args)
        except (LockTimeout, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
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
        require_distinct_paths(input_path, args.output, *([args.grades] if args.grades else []))
        out_path = export_traces_html(trajectories, args.output.resolve(), grades=grades)
        print(f"Exported {len(trajectories)} trace(s) to {out_path}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
