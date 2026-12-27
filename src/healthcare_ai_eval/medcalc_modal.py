"""Reuse finished HealthBench Modal endpoints for Phase 3. No deployments."""

import argparse
import os
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from filelock import FileLock

from .medcalc import load
from .medcalc_study import ROOT, jobs, read, run

MODELS = {
    "gemma-4-26b-a4b": ("gemma", "A100-80GB", {"enable_thinking": True}),
    "qwen4-35b-a3b": ("qwen", "H200", {"reasoning_effort": "high"}),
}


def ready(root):
    for model in MODELS:
        path = (
            root
            / "runs"
            / "healthbench_professional"
            / f"phase2-hb-modal-thinking-v1__{model}.jsonl"
        )
        rows = {r["task_id"]: r for r in read(path)}
        if len(rows) != 525 or any(
            r["model_id"] != model
            or not (
                (r["final_output"] and not r["error"])
                or ("empty content (finish_reason=" in str(r["error"]))
            )
            for r in rows.values()
        ):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="HealthBench checkout")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--phase", choices=["pilot", "direct", "ablation"], default="pilot")
    parser.add_argument("--after-checkpoint", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        for model in MODELS:
            checkpoint = (
                args.root
                / "runs"
                / "healthbench_professional"
                / f"phase2-hb-modal-thinking-v1__{model}.jsonl"
            )
            if not checkpoint.exists():
                raise SystemExit("Phase 2 checkpoint missing")
            stack.enter_context(FileLock(str(checkpoint) + ".lock", timeout=15))
        if not ready(args.root):
            raise SystemExit("Phase 2 incomplete")
    if not args.model:
        print("Both Phase 2 generation runs complete")
        return
    name, gpu, kwargs = MODELS[args.model]
    load_dotenv(args.root / ".env")
    host = urlparse(os.environ["MODAL_VLLM_BASE_URL"]).hostname
    if not host or "--" not in host or not host.endswith(".modal.run"):
        raise ValueError("Expected the existing Modal workspace")
    workspace = host.split("--", 1)[0]
    url = f"https://{workspace}--hb-{name}-bf16-serve.us-east.modal.run"
    if url not in (args.root / "runs" / f"{name}-deploy.log").read_text():
        raise ValueError("Check the Phase 2 deployment address")
    os.environ["PHASE3_MODAL_URL"] = url + "/v1"
    model = {
        "id": args.model,
        "gpu": gpu,
        "phase2_modal": True,
        "provider": "self_hosted_vllm",
        "provider_route": "local/" + args.model,
        "api_key_env": "MODAL_VLLM_API_KEY",
        "base_url_env": "PHASE3_MODAL_URL",
        "decoding": {"temperature": 0.0},
        "extra_body": {"chat_template_kwargs": kwargs},
    }
    if args.phase != "pilot":
        model["sampling"] = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64 if name == "gemma" else 20,
            "seed": 553,
        }
        model["decoding"]["max_output_tokens"] = 16384
        if name == "qwen":
            model["sampling"].update(min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
    rows = load()
    with FileLock(str(ROOT / f"{args.model}.lock"), timeout=0):
        for phase in ("pilot", "direct", "ablation"):
            records = read(ROOT / f"{args.model}-{phase}.jsonl")
            if any(x.get("route") != model["provider_route"] for x in records):
                raise SystemExit("Refusing to mix routes")
            if phase == args.phase:
                tasks = jobs(rows, phase)
                if phase == "direct":
                    tasks = jobs(rows, "google-full")
                    first = {r["Row Number"] + "-direct" for r, _ in tasks[:100]}
                    checked = first.issubset({x["key"] for x in records})
                    if args.after_checkpoint and not checked:
                        raise ValueError("Checkpoint incomplete")
                    if not args.after_checkpoint:
                        if checked:
                            return
                        tasks = tasks[:100]
                run(model, phase, tasks, 32, False)
                break
            if len(records) != len(jobs(rows, phase)):
                raise SystemExit(f"Finish {phase} first")


if __name__ == "__main__":
    main()
