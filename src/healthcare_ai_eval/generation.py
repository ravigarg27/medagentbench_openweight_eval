"""Plan and execute benchmark runs with shared checkpoint and trace handling."""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from healthcare_ai_eval.commands import (
    _build_budget_guard,
    _build_langfuse_sink,
    _cmd_stub,
    _load_env_file,
    _print_common_plan,
)
from healthcare_ai_eval.config import load_settings
from healthcare_ai_eval.graders.healthbench import (
    DEFAULT_HEALTHBENCH_DATASET,
)
from healthcare_ai_eval.graders.medagentbench import (
    find_refsol_path,
)
from healthcare_ai_eval.llm_client import (
    load_model_config,
    validate_model_config_preflight,
)
from healthcare_ai_eval.runners.healthbench import HealthBenchRunner
from healthcare_ai_eval.runners.medagentbench import (
    DEFAULT_MEDAGENTBENCH_DATA,
    DEFAULT_MEDAGENTBENCH_FUNCS,
    MedAgentBenchRunner,
    verify_fhir_server,
)
from healthcare_ai_eval.schemas import (
    checkpoint_lock,
)
from healthcare_ai_eval.tracing import (
    export_traces_html,
    verify_langfuse_server,
)


def _apply_decoding_overrides(model_cfg: dict, args: argparse.Namespace) -> dict:
    """Return a copy of `model_cfg` with any CLI decoding overrides applied."""
    updated = dict(model_cfg)
    decoding = dict(updated.get("decoding") or {})
    effort = getattr(args, "reasoning_effort", None)
    if effort is not None:
        decoding["reasoning_effort"] = None if effort == "none" else effort
    max_out = getattr(args, "max_output_tokens", None)
    if max_out is not None:
        if max_out.lower() == "none":
            decoding["max_output_tokens"] = None
        else:
            parsed = int(max_out)
            if parsed < 1:
                raise ValueError(f"--max-output-tokens must be >= 1 or 'none', got {max_out!r}")
            decoding["max_output_tokens"] = parsed
    updated["decoding"] = decoding
    return updated


def run_evaluation(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    _load_env_file(root)
    if args.benchmark == "physicianbench":
        return _cmd_stub("PhysicianBench", "Requires Redivis setup and verified ZDR.")
    settings = load_settings(root, args.benchmark)
    smoke = args.command == "smoke-test"
    limit = settings.smoke_tasks if smoke and args.limit is None else args.limit
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}")
    model = load_model_config(root / "configs" / "models.yaml", args.model)
    model["decoding"] = {**settings.decoding, **(model.get("decoding") or {})}
    mab = args.benchmark == "medagentbench"
    model_cfg = _apply_decoding_overrides(model, args)
    validate_model_config_preflight(model_cfg, model_id=args.model, require_env=False)
    run_id = args.run_id or ("smoke-mab" if mab else "smoke-hb")
    workers = args.workers
    _print_common_plan(
        label="Smoke-test plan" if smoke else "Run plan",
        benchmark=args.benchmark,
        model_id=args.model,
        model_cfg=model_cfg,
    )
    print(f"  Workers: {workers} | Replicates: {settings.replicates}")
    trace_sink = _build_langfuse_sink(args, dua_restricted=False, flush_each=workers == 1)
    runner = None
    try:
        options = dict(
            runs_dir=root / settings.runs_dir,
            model_config=model_cfg,
            trace_sink=trace_sink,
            budget_guard=_build_budget_guard(args, model_cfg),
            stream=args.stream,
            idle_timeout=args.idle_timeout,
            **settings.retry_options(),
        )
        if mab:
            runner = MedAgentBenchRunner(
                data_path=args.dataset.resolve()
                if args.dataset
                else root / DEFAULT_MEDAGENTBENCH_DATA,
                func_path=root / DEFAULT_MEDAGENTBENCH_FUNCS,
                fhir_api_base=args.fhir_url,
                max_rounds=settings.max_turns,
                **options,
            )
            stratified = not args.sequential if smoke else args.stratified
            task_ids = runner.load_tasks(limit=limit, stratified=stratified)
            cats = Counter(task.split("_", 1)[0] for task in task_ids)
            print(f"  Tasks loaded:  {len(task_ids)} ({dict(cats)})")
            print(f"  FHIR URL:      {runner.fhir_api_base}")
            print(f"  refsol.py:     {'OK' if find_refsol_path(root) else 'MISSING'}")
            if args.dry_run:
                ok = verify_fhir_server(runner.fhir_api_base, timeout=3.0)
                print(f"  FHIR server:   {'OK (HTTP 200)' if ok else 'UNREACHABLE (start Docker)'}")
        else:
            runner = HealthBenchRunner(
                dataset_path=args.dataset.resolve()
                if args.dataset
                else root / DEFAULT_HEALTHBENCH_DATASET,
                **options,
            )
            task_ids = runner.load_tasks(limit=limit)
            total = sum(len(row["rubrics"]) for row in runner.tasks_by_id.values())
            print(f"  Tasks loaded:  {len(task_ids)} ({total} total rubric items)")
        if trace_sink is not None and not verify_langfuse_server(trace_sink.host, timeout=2.0):
            print(f"Langfuse unreachable at {trace_sink.host}", file=sys.stderr)
            if not args.dry_run:
                return 1
        if args.dry_run:
            print("Dry run complete — zero model calls made.")
            return 0
        out_jsonl = runner.checkpoint_path(run_id, args.model)
        with checkpoint_lock(out_jsonl):
            trajectories = runner.run_matrix(
                run_id=run_id,
                task_ids=task_ids,
                model_id=args.model,
                replicates=settings.replicates,
                zdr_verified=bool(model_cfg.get("zdr_verified")),
                resume=settings.resume and not getattr(args, "no_resume", False),
                workers=workers,
                adaptive_rate_limit=not args.no_adaptive_rate_limit,
            )
    finally:
        if runner is not None:
            runner.close()
        if trace_sink is not None:
            trace_sink.shutdown()
    print(f"Completed {len(trajectories)} trajectories -> {out_jsonl}")
    if args.export_html:
        path = root / settings.traces_dir / args.benchmark / f"{run_id}__{args.model}.html"
        export_traces_html(trajectories, path)
        print(f"Exported offline trace viewer -> {path}")
    return 0
