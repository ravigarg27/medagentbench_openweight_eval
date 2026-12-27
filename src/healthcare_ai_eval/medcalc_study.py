"""Resumable local MedCalc study. No network unless --execute is supplied."""

import argparse
import hashlib
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv
from filelock import FileLock

from .llm_client import build_extra_body, parse_retry_after, strip_route_prefix
from .medcalc import answer_case, correct, load, messages, pilot
from .pricing import estimate_cost_usd

ROOT = Path("runs/medcalc")
CAPS = {"pilot": 5, "direct": 45, "ablation": 10, "retry": 10}
LOCK = threading.Lock()


def ablation(rows):
    import hashlib
    from collections import Counter

    quotas = Counter(
        {
            "date": 5,
            "diagnosis": 6,
            "dosage": 4,
            "severity": 7,
            "risk": 22,
            "physical": 22,
            "lab test": 34,
        }
    )
    used = {r["Patient Note"] for r in pilot(rows)}
    selected = []
    for r in sorted(
        rows, key=lambda r: hashlib.sha256(f"ablation-1/{r['Row Number']}".encode()).digest()
    ):
        if quotas[r["Category"]] and r["Patient Note"] not in used:
            selected.append(r)
            used.add(r["Patient Note"])
            quotas[r["Category"]] -= 1
    if sum(quotas.values()):
        raise ValueError(quotas)
    return selected


def jobs(rows, phase):
    if phase in ("pilot16k", "google16k"):
        return [(row, False) for row in pilot(rows)]
    if phase == "pilot":
        return [(row, arm) for row in pilot(rows) for arm in (False, True)]
    if phase == "google-full":
        ranked = sorted(
            rows,
            key=lambda r: hashlib.sha256(f"medcalc-full-553/{r['Row Number']}".encode()).digest(),
        )
        return [(row, False) for row in ranked]
    if phase == "direct":
        return [(row, False) for row in rows]
    return [(row, True) for row in ablation(rows)]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append(path, item):
    with path.open("a") as f:
        print(json.dumps(item), file=f)


def estimate(model, tasks):
    if not model.get("pricing"):
        return None
    total = 0
    for row, arm in tasks:
        size = sum(len(m["content"]) for m in messages(row, arm))
        calls = 3 if arm else 1
        total += estimate_cost_usd({}, model, calls * (math.ceil(size / 4) + 100), calls * 1024)
    return round(total, 4)


def run(model, phase, tasks, workers, retry):
    gpu = model["provider"] == "self_hosted_vllm"
    full = phase == "google-full" or (
        gpu and phase == "ablation" and model["id"] == "medgemma-2-26b-moe"
    )
    diagnostic = full or phase in ("pilot16k", "google16k")
    if diagnostic and (not gpu or model["id"] != "medgemma-2-26b-moe"):
        raise ValueError("The 16k diagnostic is specific to MedGemma")
    limit = 16384 if diagnostic else 2048
    bucket = "pilot" if diagnostic else ("retry" if retry else phase)
    ledger = ROOT / "ledger.jsonl"
    output = ROOT / f"{model['id']}-{phase}.jsonl"
    done = {r["key"] for r in read(output)}
    if len(done) == len(tasks):
        return
    outstanding = {r["id"]: r["usd"] for r in read(ledger) if r["bucket"] == bucket}
    spent = sum(outstanding.values())
    stop = threading.Event()
    start = time.monotonic()
    base = os.environ[model["base_url_env"]].rstrip("/")
    if not base.startswith("https://") or (not gpu and base != "https://ai-gateway.vercel.sh/v1"):
        raise ValueError("Unexpected endpoint")
    headers = {"Authorization": "Bearer " + os.environ[model["api_key_env"]]}
    decoding = model["decoding"]
    shared = model.get("phase2_modal", False)
    restart = ROOT / f"{model['id']}-restart.json"
    if (full or shared) and restart.exists():
        deadline = json.loads(restart.read_text())["stop"] - 90
        limit = 16384
        if time.time() >= deadline:
            raise RuntimeError("Restart allocation exhausted")
    elif full:
        window = ROOT / "medgemma-google-full-window.json"
        if not window.exists():
            window.write_text(json.dumps({"start": time.time(), "hours": 3}))
        deadline = json.loads(window.read_text())["start"] + 3 * 3600
        if time.time() >= deadline:
            raise RuntimeError("MedGemma runtime budget exhausted")
    elif shared:
        limit = model["decoding"].get("max_output_tokens", 2048)
        # One continuous window per model across pilot, direct and assisted work.
        window = ROOT / f"{model['id']}-modal-window.json"
        if not window.exists():
            window.write_text(json.dumps({"start": time.time(), "gpu": model["gpu"]}))
        # Shared $15 budget. H200 gets one hour, A100 up to 2.5 hours.
        runtime = 9000 if model["gpu"] == "A100-80GB" else 3600
        deadline = json.loads(window.read_text())["start"] + runtime
        if time.time() >= deadline:
            raise RuntimeError("Phase 3 Modal window exhausted")
    elif gpu:
        # Reserve a full hour per invocation including startup and idle tail.
        gpu_log = ROOT / "gpu.jsonl"
        if len(read(gpu_log)) >= 5:
            raise RuntimeError("GPU session limit")
        append(gpu_log, {"start": time.time(), "phase": phase, "reserved_usd": 5})

    def evaluate(task):
        row, arm = task
        key = f"{row['Row Number']}-{'assisted' if arm else 'direct'}"
        if key in done or stop.is_set():
            return
        result = {"key": key, "calls": 0, "input": 0, "output": 0, "usd": None if gpu else 0.0}
        if shared:
            result.update(
                route=model["provider_route"],
                gpu=model["gpu"],
                limit=limit,
                template=model["extra_body"]["chat_template_kwargs"],
            )
        then = time.monotonic()

        def complete(chat):
            nonlocal spent
            if (shared or full) and time.time() >= deadline:
                stop.set()
                raise RuntimeError("Phase 3 Modal window exhausted")
            if stop.is_set() or (
                gpu and not shared and not full and time.monotonic() - start > 2700
            ):
                raise RuntimeError("Stopped")
            body = {
                "model": strip_route_prefix(model["provider_route"]),
                "messages": chat,
                "max_completion_tokens": limit,
                **build_extra_body(model),
            }
            for field in ("temperature", "reasoning_effort"):
                if decoding.get(field) is not None:
                    body[field] = decoding[field]
            if shared and "sampling" in model:
                body.update(model["sampling"])
                result["sampling"] = model["sampling"]
            if full or phase == "google16k":
                sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 553}
                body.update(sampling)
                result["sampling"] = sampling
            reserve = (
                0
                if gpu
                else estimate_cost_usd({}, model, len(json.dumps(chat).encode()) + 512, 2048)
            )
            event = {
                "id": f"{time.time_ns()}-{key}",
                "bucket": bucket,
                "usd": reserve,
                "model": model["id"],
                "key": key,
                "phase": phase,
            }
            with LOCK:
                if spent + reserve > CAPS[bucket]:
                    raise RuntimeError("Budget exhausted")
                spent += reserve
                append(ledger, event)
            for attempt in range(5):
                response = client.post("/chat/completions", json=body)
                if response.status_code != 429 or gpu or attempt == 4:
                    break
                delay = parse_retry_after(response.headers) or 2 ** (attempt + 1)
                if stop.wait(delay):
                    raise RuntimeError("Stopped")
            if not response.is_success:
                raise RuntimeError(f"HTTP {response.status_code}")
            data = response.json()
            usage = data["usage"]
            i, o = usage["prompt_tokens"], usage["completion_tokens"]
            if not gpu:
                cost = float(usage.get("cost") or estimate_cost_usd({}, model, i, o))
                if not math.isfinite(cost) or cost < 0:
                    raise RuntimeError("Invalid cost")
                with LOCK:
                    spent += cost - reserve
                    append(ledger, {**event, "usd": cost, "settled": True})
                result["usd"] += cost
            result["input"] += i
            result["output"] += o
            result["calls"] += 1
            choice = data["choices"][0]
            result["finish"] = choice.get("finish_reason")
            content = choice["message"].get("content") or ""
            if arm and phase == "ablation":
                result.setdefault("turns", []).append(content)
            if shared:
                result["reasoning_tokens"] = result.get("reasoning_tokens", 0) + (
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                )
            if diagnostic:
                details = usage.get("completion_tokens_details") or {}
                result.update(
                    limit=limit,
                    visible=content,
                    reasoning_tokens=details.get("reasoning_tokens"),
                    has_reasoning=bool(
                        choice["message"].get("reasoning")
                        or choice["message"].get("reasoning_content")
                    ),
                )
            if full or shared:
                from .medcalc import unwrap

                result["visible"] = content
                result["fenced"] = content != unwrap(content)
                return unwrap(content)
            return content

        try:
            answer = answer_case(row, arm, complete)
        except (httpx.HTTPError, RuntimeError, KeyError, IndexError, ValueError) as exc:
            stop.set()
            print(
                model["id"],
                key,
                str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
                flush=True,
            )
            return
        result.update(answer=answer, correct=correct(row, answer), seconds=time.monotonic() - then)
        with LOCK:
            append(output, result)
            done.add(key)
            if len(done) % 25 == 0:
                print(model["id"], phase, len(done), round(spent, 4), flush=True)

    with (
        httpx.Client(
            base_url=base,
            headers=headers,
            timeout=1200 if diagnostic or shared else 300,
            follow_redirects=gpu,
        ) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        list(pool.map(evaluate, tasks))
    print(model["id"], phase, len(done), "/", len(tasks), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["pilot", "pilot16k", "google16k", "google-full", "direct", "ablation"],
        default="pilot",
    )
    parser.add_argument("--after-checkpoint", action="store_true")
    parser.add_argument("--execute", metavar="MODEL_ID")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    models = [
        m for m in yaml.safe_load(Path("configs/models.yaml").read_text())["models"] if m["enabled"]
    ]
    rows = load()
    if not args.execute:
        plans = [jobs(rows, p) for p in ("pilot", "direct", "ablation")]
        for m in models:
            print(m["id"], *[estimate(m, t) for t in plans])
        return
    load_dotenv(args.env)
    ROOT.mkdir(parents=True, exist_ok=True)
    model = next(m for m in models if m["id"] == args.execute)
    with FileLock(
        str(
            ROOT
            / (
                "gpu.lock"
                if model["provider"] == "self_hosted_vllm"
                else ("study.lock" if args.phase == "pilot" else args.phase + ".lock")
            )
        )
    ):
        tasks = jobs(rows, args.phase)
        if args.phase == "google-full":
            from .medcalc_report import validated

            path = ROOT / f"{model['id']}-google-full.jsonl"
            records = validated(path, tasks)
            first = {r["Row Number"] + "-direct" for r, _ in tasks[:100]}
            if args.after_checkpoint:
                if not first.issubset(records):
                    raise ValueError("Incomplete checkpoint")
            elif first.issubset(records):
                return
            else:
                tasks = tasks[:100]
        run(model, args.phase, tasks, args.workers, args.retry)


if __name__ == "__main__":
    main()
