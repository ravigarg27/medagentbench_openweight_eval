"""Grade saved trajectories and summarize benchmark results."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from healthcare_ai_eval.commands import _cmd_stub, _load_env_file, _mirror_grades_to_langfuse
from healthcare_ai_eval.config import load_settings
from healthcare_ai_eval.graders.healthbench import (
    DEFAULT_GOOGLE_HEALTHBENCH_JUDGE_MODEL,
    DEFAULT_HEALTHBENCH_DATASET,
    DEFAULT_HEALTHBENCH_JUDGE_MODEL,
    DEFAULT_HEALTHBENCH_JUDGE_REASONING_EFFORT,
    DEFAULT_VERCEL_HEALTHBENCH_JUDGE_MODEL,
    HealthBenchGrader,
    collect_google_batch,
    collect_openai_batch,
    submit_google_batch,
    submit_openai_batch,
    summarize_healthbench_grades,
)
from healthcare_ai_eval.graders.medagentbench import (
    REFSOL_DOWNLOAD_HINT,
    MedAgentBenchGrader,
    find_refsol_path,
    summarize_medagentbench_grades,
)
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_FHIR_API_BASE,
    DEFAULT_MEDAGENTBENCH_DATA,
    normalize_fhir_api_base,
)
from healthcare_ai_eval.schemas import (
    load_jsonl,
    require_distinct_paths,
)


def _print_healthbench_summary(
    summary: dict,
    *,
    output_path: Path,
) -> None:
    print(
        f"Graded {summary['graded_tasks']}/{summary['total_trajectories']} "
        f"HealthBench Professional task(s) -> {output_path}"
    )
    print(f"  Judge model:         {summary['judge_model']}")
    print(
        f"  Raw score (clipped): {summary['raw_score_mean'] * 100:.2f}% "
        f"(± {summary['raw_score_bootstrap_std'] * 100:.2f}% bootstrap std)"
    )
    print(
        f"  Length-adjusted:     {summary['length_adjusted_score_mean'] * 100:.2f}% "
        f"(± {summary['length_adjusted_bootstrap_std'] * 100:.2f}% bootstrap std)"
    )
    print(
        f"  Response chars:      mean={summary['mean_response_chars']:.0f}, "
        f"median={summary['median_response_chars']:.0f}"
    )
    print(
        f"  Refusals detected:   {summary['refusal_count']}/{summary['graded_tasks']} "
        f"({summary['refusal_rate'] * 100:.1f}%)"
    )
    if summary.get("judge_input_tokens") or summary.get("judge_output_tokens"):
        print(
            f"  Judge tokens:        in={summary['judge_input_tokens']:,} "
            f"out={summary['judge_output_tokens']:,} "
            f"(reasoning={summary['judge_reasoning_tokens']:,}) "
            f"across {summary['judge_rubric_calls']} rubric call(s)"
        )
        if summary.get("judge_sync_cost_usd") is not None:
            sync_c = summary["judge_sync_cost_usd"]
            batch_c = summary["judge_batch_cost_usd"]
            scale = (
                1135.0 / summary["judge_rubric_calls"] if summary.get("judge_rubric_calls") else 0.0
            )
            print(
                f"  Judge cost (est):    ${sync_c:.4f} sync / ${batch_c:.4f} batch "
                f"(525-task proj: ${sync_c * scale:.2f} sync / ${batch_c * scale:.2f} batch)"
            )
    if summary["error_tasks"]:
        print(
            f"  Errored trajectories:{summary['error_tasks']} "
            f"(full-denom raw={summary['full_denominator_raw_score_mean'] * 100:.2f}%, "
            f"len_adj={summary['full_denominator_length_adjusted_score_mean'] * 100:.2f}%)"
        )
    for axis_label, axis_key in (
        ("By use_case", "by_use_case"),
        ("By type", "by_type"),
        ("By difficulty", "by_difficulty"),
    ):
        groups = summary.get(axis_key) or {}
        if groups:
            print(f"  {axis_label}:")
            for k, stats in groups.items():
                print(
                    f"    {k:14s} n={stats['n']:3d}  "
                    f"raw={stats['raw_mean'] * 100:5.1f}%  "
                    f"len_adj={stats['length_adjusted_mean'] * 100:5.1f}%"
                )


def _grade_healthbench(args: argparse.Namespace, *, root: Path) -> int:
    input_path = args.input.resolve()
    if not input_path.is_file():
        print(f"Error: trajectory JSONL not found: {input_path}", file=sys.stderr)
        return 1

    dataset_path = args.dataset.resolve() if args.dataset else root / DEFAULT_HEALTHBENCH_DATASET
    output_path = args.output.resolve() if args.output else input_path.with_suffix(".grades.jsonl")
    raw_trajectories = load_jsonl(input_path)
    if not raw_trajectories:
        raise ValueError("Cannot grade an empty checkpoint")
    wrong_bench = [
        t.benchmark for t in raw_trajectories if t.benchmark != "healthbench_professional"
    ]
    if wrong_bench:
        print(
            f"Error: {input_path} contains non-healthbench_professional "
            f"records ({wrong_bench[0]!r}).",
            file=sys.stderr,
        )
        return 1

    settings = load_settings(root, args.benchmark)
    judge_backend = args.judge_backend
    if args.batch_id and args.batch_id.startswith("batches/") and judge_backend == "openai":
        judge_backend = "google"
    if args.judge_model:
        judge_model = args.judge_model
    elif judge_backend == "vercel":
        judge_model = DEFAULT_VERCEL_HEALTHBENCH_JUDGE_MODEL
    elif judge_backend == "google":
        judge_model = DEFAULT_GOOGLE_HEALTHBENCH_JUDGE_MODEL
    else:
        judge_model = settings.grader.get("llm_judge_model", DEFAULT_HEALTHBENCH_JUDGE_MODEL)
    reasoning_effort = args.judge_reasoning_effort or settings.grader.get(
        "llm_judge_reasoning_effort", DEFAULT_HEALTHBENCH_JUDGE_REASONING_EFFORT
    )
    if reasoning_effort == "none":
        reasoning_effort = None

    grader = HealthBenchGrader(
        max_api_retries=settings.max_retries,
        initial_backoff_seconds=settings.initial_backoff_seconds,
        backoff_multiplier=settings.backoff_multiplier,
        dataset_path=dataset_path,
        judge_backend=judge_backend,
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
        length_center=args.length_center,
        length_penalty_per_500_chars=args.length_penalty,
    )

    batch_jsonl_path = (
        args.batch_input.resolve() if args.batch_input else input_path.with_suffix(".batch.jsonl")
    )
    manifest_path = (
        args.batch_manifest.resolve()
        if args.batch_manifest
        else batch_jsonl_path.with_suffix(".manifest.json")
    )

    batch_output_path = args.batch_output.resolve() if args.batch_output else None
    download_path = batch_output_path or input_path.with_suffix(".batch_output.jsonl")
    require_distinct_paths(
        input_path,
        dataset_path,
        output_path,
        batch_jsonl_path,
        manifest_path,
        download_path,
        batch_jsonl_path.with_suffix(".batch_job.json"),
        download_path.with_suffix(".errors.jsonl"),
    )
    if (args.batch_prepare or args.batch_submit) and (
        manifest_path != batch_jsonl_path.with_suffix(".manifest.json")
    ):
        raise ValueError("Batch preparation writes the manifest next to the batch input")
    # 1. Batch prepare / submit (OpenAI or Google Gemini Batch API — 50% off)
    if args.batch_prepare or args.batch_submit:
        if judge_backend not in ("openai", "google"):
            print(
                f"Error: Batch API is only supported for --judge-backend openai or google "
                f"(got {judge_backend!r}).",
                file=sys.stderr,
            )
            return 1
        req_count, written_manifest = grader.prepare_batch(raw_trajectories, batch_jsonl_path)
        backend_label = "Google Gemini" if judge_backend == "google" else "OpenAI"
        print(
            f"Prepared {req_count} {backend_label} Batch request(s) -> {batch_jsonl_path} "
            f"(manifest: {written_manifest})"
        )
        if args.batch_prepare and not args.batch_submit:
            return 0
        meta_path = batch_jsonl_path.with_suffix(".batch_job.json")
        if judge_backend == "google":
            info = submit_google_batch(
                batch_jsonl_path,
                judge_model=judge_model,
                metadata_path=meta_path,
                display_name=f"hb-{input_path.stem}",
            )
        else:
            info = submit_openai_batch(
                batch_jsonl_path,
                metadata_path=meta_path,
                description=f"HealthBench Professional grading: {input_path.name}",
            )
        print(
            f"Submitted {backend_label} Batch job -> "
            f"batch_id={info['batch_id']} status={info['status']}"
        )
        print(f"Saved batch metadata -> {meta_path}")
        print(
            "Collect when ready with:\n"
            f"  hc-eval grade --benchmark healthbench_professional "
            f"--input {input_path} --judge-backend {judge_backend} "
            f"--judge-model {judge_model} --judge-reasoning-effort {args.judge_reasoning_effort} "
            f"--batch-input {batch_jsonl_path} --batch-id {info['batch_id']}"
        )
        return 0

    # 2. Batch collect (by batch_id) or parse local batch_output
    if args.batch_id:
        if judge_backend == "google" or args.batch_id.startswith("batches/"):
            info = collect_google_batch(args.batch_id, download_path)
        else:
            info = collect_openai_batch(args.batch_id, download_path)
        print(
            f"Batch {info['batch_id']}: status={info['status']} "
            f"completed={info['completed']}/{info['total']} failed={info['failed']}"
        )
        if not info["downloaded"]:
            state = str(info["status"]).lower()
            terminal = ("failed", "expired", "cancelled", "canceled", "completed", "succeeded")
            if state.endswith(terminal):
                print(f"Batch ended without usable output ({state})", file=sys.stderr)
                return 1
            print("Batch is not completed yet; re-run the same command later.")
            return 0
        batch_output_path = download_path

    if batch_output_path is not None:
        results, parse_errors = grader.parse_batch_output(
            raw_trajectories,
            batch_output_path,
            manifest_path,
            output_path=output_path,
        )
        if parse_errors:
            print(
                f"Error: {len(parse_errors)} batch item(s) had errors/missing verdicts "
                f"(first 5: {parse_errors[:5]})",
                file=sys.stderr,
            )
            return 1
    else:
        # 3. Direct / synchronous judging
        results = grader.grade_many(
            raw_trajectories,
            output_path=output_path,
            workers=args.workers,
            resume=settings.resume and not args.no_resume,
            adaptive_rate_limit=not getattr(args, "no_adaptive_rate_limit", False),
        )

    summary = summarize_healthbench_grades(
        raw_trajectories, results, bootstrap_resamples=settings.bootstrap_resamples
    )

    if _mirror_grades_to_langfuse(args, raw_trajectories, results) != 0:
        return 1

    _print_healthbench_summary(summary, output_path=output_path)
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.benchmark == "healthbench_professional":
        return _grade_healthbench(args, root=root)
    if args.benchmark != "medagentbench":
        return _cmd_stub(
            "Phase 3",
            f"Grader for {args.benchmark!r} is not wired into CLI yet. "
            "MedAgentBench and HealthBench Professional graders are ready.",
        )

    input_path = args.input.resolve()
    if not input_path.is_file():
        print(f"Error: trajectory JSONL not found: {input_path}", file=sys.stderr)
        return 1

    data_path = args.dataset.resolve() if args.dataset else root / DEFAULT_MEDAGENTBENCH_DATA
    refsol_path = find_refsol_path(root, args.refsol.resolve() if args.refsol else None)
    if refsol_path is None:
        print(f"Error: refsol.py not found. {REFSOL_DOWNLOAD_HINT}", file=sys.stderr)
        return 1

    fhir_url = normalize_fhir_api_base(
        args.fhir_url or os.environ.get("MEDAGENTBENCH_FHIR_URL") or DEFAULT_FHIR_API_BASE
    )
    output_path = args.output.resolve() if args.output else input_path.with_suffix(".grades.jsonl")

    require_distinct_paths(input_path, data_path, refsol_path, output_path)
    raw_trajectories = load_jsonl(input_path)
    if not raw_trajectories:
        raise ValueError("Cannot grade an empty checkpoint")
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

    if _mirror_grades_to_langfuse(args, raw_trajectories, results) != 0:
        return 1

    ci_lo, ci_hi = summary["wilson_ci_95"]
    print(f"Graded {summary['total_tasks']} MedAgentBench task(s) -> {output_path}")
    print(
        f"  pass@1: {summary['passed_tasks']}/{summary['total_tasks']} "
        f"({summary['pass_at_1'] * 100:.1f}%, 95% Wilson CI: "
        f"[{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%])"
    )
    print(f"  Statuses: {summary['status_counts']}")
    if summary["cost_per_successful_task_usd"] is not None:
        print(f"  Cost / successful task: ${summary['cost_per_successful_task_usd']:.4f}")
    print("  By category:")
    for cat, stats in summary["by_category"].items():
        print(
            f"    {cat:7s} {stats['passed']:2d}/{stats['total']:2d} "
            f"({stats['pass_at_1'] * 100:5.1f}%)"
        )
    return 0
