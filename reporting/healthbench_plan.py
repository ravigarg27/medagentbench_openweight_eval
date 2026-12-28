"""Offline calibration and primary study planning. No upload or inference."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from healthcare_ai_eval.cli import build_parser
from healthcare_ai_eval.graders.healthbench import HealthBenchGrader
from healthcare_ai_eval.llm_client import build_request_meta, validate_model_config_preflight
from healthcare_ai_eval.schemas import TrajectoryRecord

from .healthbench import (
    BENCH,
    DATA,
    DS,
    ERGO,
    GLM,
    JUDGE,
    MED,
    ROOT,
    audit,
    check,
    history,
    inputs,
    interval,
    price,
    read,
    report,
    score,
    table,
    unique,
)

REFERENCE = "gpt-5.4-2026-03-05"
PILOT = ROOT / "calibration-v1"
PRIMARY = {DS: "medium", GLM: "medium", MED: "modal-bf16"}
NEW = [
    ERGO,
    "inkling-2-small",
    "kimi-k3.1-pro",
    "gemma-4-26b-a4b",
    "qwen4-35b-a3b",
    "mistral-5-flash",
    "muse-spark-open",
]
RUN = "phase2-hb-primary-v1"


def sample(tasks, runs):
    groups = defaultdict(list)
    for key, task in tasks.items():
        if all(runs[item][key]["status"] == "ok" for item in PRIMARY.items()):
            tags = dict(x.split(":", 1) for x in task["example_tags"])
            groups[tags["use_case"], tags["type"], tags["difficulty"]].append(key)
    n = sum(map(len, groups.values()))
    check(n >= 50 and len(groups) <= 50, "pilot population")
    seats = dict.fromkeys(groups, 1)
    for _ in range(50 - len(groups)):
        s = max(sorted(groups), key=lambda s: 50 * len(groups[s]) / n - seats[s])
        seats[s] += 1

    def order(k):
        return hashlib.sha256(("hb-v1:" + k).encode()).digest()

    return [k for s in sorted(groups) for k in sorted(groups[s], key=order)[: seats[s]]]


def selected(keys):
    sources = {m: read(ROOT / f"phase2-hb-{s}__{m}.jsonl", "task_id") for m, s in PRIMARY.items()}
    return [TrajectoryRecord.from_dict(sources[m][k]) for k in keys for m in PRIMARY]


def prepare(grader, records, folder):
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    folder.mkdir(mode=0o700, exist_ok=False)
    path = folder / "reference.jsonl"
    count, _ = grader.prepare_batch(records, path)
    requests = read(path, "custom_id")
    check(len(requests) == count, "pilot requests")
    tokens = sum(
        len(enc.encode_ordinary(r["body"]["input"][0]["content"])) + 64 for r in requests.values()
    )
    cap = min(1024, int((2.95e6 - 1.25 * tokens) / (7.5 * count)))
    check(cap >= 512, "pilot budget")
    with (folder / "capped.jsonl").open("x") as out:
        for r in requests.values():
            r["body"].update(max_output_tokens=cap, store=False)
            out.write(json.dumps(r) + "\n")
    print(
        "Requests, buffered input, output cap, projected ceiling USD",
        count,
        tokens,
        cap,
        price((tokens, count * cap), (1.25, 7.5)),
    )


def kappa(x, y):
    observed = np.mean(x == y)
    expected = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def compare(grader, records, keys, runs, output):
    response = read(output, "custom_id")
    for item in response.values():
        body = item["response"]["body"]
        check(body["model"] == REFERENCE and body["status"] == "completed", "reference output")
    grades, errors = grader.parse_batch_output(records, output, PILOT / "reference.manifest.json")
    check(not errors and len(grades) == 150, "reference coverage")
    by_trace = unique([vars(g) for g in grades], "trace_id")
    ranks = []
    passed = True
    for m, s in PRIMARY.items():
        old = [runs[m, s][k] for k in keys]
        new = [by_trace[t.trace_id] for t in records if t.model_id == m]
        x = np.array([v for r in old for v in r["met"]])
        y = np.array([v["criteria_met"] for r in new for v in r["details"]["rubric_grades"]])
        a = np.array([r["scores"] for r in old])
        b = np.array(
            [
                score(
                    [v["points"] for v in g["details"]["rubric_grades"]],
                    [v["criteria_met"] for v in g["details"]["rubric_grades"]],
                    g["details"]["response_chars"],
                )
                for g in new
            ]
        )
        delta = interval(b, a)
        ranks.append([a[:, 1].mean(), b[:, 1].mean()])
        print(
            m,
            "disagreements",
            sum(x != y),
            "of",
            len(x),
            "kappa",
            kappa(x, y),
            "raw and adjusted changes",
            delta,
        )
        passed &= kappa(x, y) >= 0.7 and abs(delta[1, 0]) <= 5
    a, b = np.array(ranks).T
    print("Adjusted scores (Hydrogen, reference)", ranks, "Spearman", spearmanr(a, b).statistic)
    reversal = any(
        abs(a[i] - a[j]) >= 0.05 and (a[i] - a[j]) * (b[i] - b[j]) <= 0
        for i in range(3)
        for j in range(i)
    )
    print("Calibration gate", "PASS" if passed and not reversal else "HOLD")
    usage = [v["response"]["body"]["usage"] for v in response.values()]
    print(
        "Uncached reference USD",
        price([sum(u[k] for u in usage) for k in ("input_tokens", "output_tokens")], (1.25, 7.5)),
    )


def plan(models):
    check(set(models) == set(PRIMARY) | set(NEW), "enabled roster")
    parser = build_parser()
    rows = []
    for m, cfg in models.items():
        validate_model_config_preflight(cfg, model_id=m, require_env=False)
        meta = build_request_meta(cfg, m)
        dec = meta["decoding"]
        effort = dec["reasoning_effort"]
        if m != MED:
            options = meta["extra_body"]["providerOptions"]
            check(
                options["gateway"]["zeroDataRetention"] and dec["max_output_tokens"] == 65536,
                "gateway plan",
            )
            check(effort == (None if m.startswith(("qwen", "gemma")) else "medium"), "effort")
            if m.startswith("gemma"):
                check(options["vertex"]["chat_template_kwargs"]["enable_thinking"], "Gemma")
        check(
            dec["temperature"] == (None if m.startswith(("mistral", "muse")) else 0), "temperature"
        )
        if m in NEW:
            path = ROOT / f"{RUN}__{m}.jsonl"
            parser.parse_args(["run", "--benchmark", BENCH, "--model", m, "--run-id", RUN])
            parser.parse_args(
                [
                    "grade",
                    "--benchmark",
                    BENCH,
                    "--input",
                    str(path),
                    "--judge-backend",
                    "google",
                    "--judge-model",
                    JUDGE,
                    "--judge-reasoning-effort",
                    "low",
                    "--batch-prepare",
                ]
            )
            rates = [cfg["pricing"][k + "_per_1m"] for k in ("input", "output")]
            cost = [f"{price([310000, n], rates):.2f}" for n in (1825000, 2800000)]
        else:
            cost = ["0", "0"]
        rows.append(
            [
                m,
                effort or ("Vertex on" if m.startswith("gemma") else "omitted"),
                "reuse" if m in PRIMARY else "fresh",
                *cost,
            ]
        )
    table(["Model", "Effort", "Source", "Base $", "Higher $"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--primary", action="store_true")
    group.add_argument("--available", action="store_true", help="Report completed primaries only")
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    tasks, models = inputs()
    runs = history(tasks, models)
    if args.primary or args.available:
        full = {item: runs[item] for item in PRIMARY.items()}
        for model in NEW:
            if args.available and not any(ROOT.glob(f"phase2-hb-*-v1__{model}.grades.jsonl")):
                continue
            if model in {"gemma-4-26b-a4b", "qwen4-35b-a3b"}:
                setting = "modal-thinking-v1"
                path = ROOT / f"phase2-hb-{setting}__{model}.config.json"
                cfg = json.loads(path.read_text())
                expected = (
                    {"enable_thinking": True}
                    if model.startswith("gemma")
                    else {"reasoning_effort": "high"}
                )
                check(
                    cfg["id"] == model
                    and cfg["precision"] == "bf16"
                    and cfg["extra_body"]["chat_template_kwargs"] == expected,
                    "Modal settings",
                )
            else:
                setting, cfg = "primary-v1", models[model]
            full[model, setting] = audit(tasks, cfg, setting)
        report(full, models)
        return
    plan(models)
    keys = sample(tasks, runs)
    proxy = np.sum([runs[item][key]["judge"] for key in keys for item in PRIMARY.items()], axis=0)
    print(
        "Paired prompts, answers, criteria, proxy USD",
        len(keys),
        len(keys) * 3,
        sum(len(tasks[k]["rubrics"]) for k in keys) * 3,
        price(proxy, (1.25, 7.5)),
    )
    grader = HealthBenchGrader(dataset_path=DATA, judge_model=REFERENCE)
    if args.prepare:
        prepare(grader, selected(keys), PILOT)
    if args.compare:
        compare(grader, selected(keys), keys, runs, args.compare)


if __name__ == "__main__":
    main()
