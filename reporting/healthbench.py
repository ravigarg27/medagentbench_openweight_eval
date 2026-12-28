"""Read-only Phase 2 replay. Run from the project root with python -m reporting.healthbench."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from healthcare_ai_eval.graders.healthbench import DEFAULT_HEALTHBENCH_DATASET as DATA
from healthcare_ai_eval.graders.healthbench import (
    detect_refusal,
    parse_judge_json,
)
from healthcare_ai_eval.healthbench_adapter import (
    GRADER_TEMPLATE,
    OPENAI_SYSTEM_MESSAGE_API,
    build_rubric_grader_prompt,
    load_healthbench_professional,
    make_batch_custom_id,
)
from healthcare_ai_eval.schemas import fingerprint, make_trace_id

BENCH = "healthbench_professional"
ROOT = Path("runs") / BENCH
JUDGE = "gemini-4-hydrogen"
DS, GLM, MED, ERGO = "deepseek-v4.1-flash-1214", "glm-5.3", "medgemma-2-26b-moe", "ergo-1.0"
EFFORTS = ("low", "medium", "high")
DIGEST = "d44b08e6e952e04c945e2c406f02533d9e7a989a84e35820ee7efdff20c9e4e2"
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens")


def check(ok, label):
    if not ok:
        raise ValueError(f"HealthBench evidence mismatch: {label}")


def unique(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        check(value and value not in result, f"duplicate or empty {key}")
        result[value] = row
    return result


def read(path, key):
    with path.open() as stream:
        return unique(map(json.loads, stream), key)


def inputs():
    check(hashlib.sha256(DATA.read_bytes()).hexdigest() == DIGEST, "dataset")
    tasks = unique(load_healthbench_professional(DATA), "prompt_id")
    check(len(tasks) == 525 and sum(len(x["rubrics"]) for x in tasks.values()) == 1135, "coverage")
    models = yaml.safe_load(Path("configs/models.yaml").read_text())["models"]
    return tasks, unique((m for m in models if m["enabled"]), "id")


def score(weights, verdicts, chars):
    earned = sum(w for w, v in zip(weights, verdicts, strict=True) if v)
    raw = earned / sum(w for w in weights if w > 0)
    return raw, raw - 0.0147 * ((chars - 2000) / 500)


def audit_candidate(t, task, config, effort):
    usage = [t["total_" + k] for k in TOKENS]
    check(all(type(n) is int and n >= 0 for n in usage), "candidate usage")
    if t["error"]:
        check(
            not any(usage)
            and not t["turns"]
            and not t["final_output"]
            and t["estimated_cost_usd"] == 0,
            "error payload",
        )
        if "finish_reason='length'" in t["error"]:
            return "length"
        if "finish_reason='stop'" in t["error"]:
            return "stop"
        check("402 - API key budget exceeded" in t["error"], "unclassified error")
        return "budget"
    expected = dict(config["decoding"], reasoning_effort=effort)
    check(
        t["decoding"] == expected
        and t["provider_route"] == config["provider_route"]
        and t["checkpoint_id"] == config["checkpoint_id"]
        and t["serving_precision"] == config["precision"],
        "candidate config",
    )
    turns = t["turns"]
    check(
        [dict(role=x["role"], content=x["content"]) for x in turns[:-1]] == task["prompt"],
        "conversation",
    )
    check(
        t["system_prompt_hash"] == hashlib.sha256(OPENAI_SYSTEM_MESSAGE_API.encode()).hexdigest(),
        "system prompt",
    )
    check(
        turns[-1]["content"] == t["final_output"]
        and turns[-1]["role"] == "assistant"
        and t["final_output"].strip(),
        "answer",
    )
    check([sum(x[k] for x in turns) for k in TOKENS] == usage, "turn totals")
    return "ok"


def audit_rubrics(t, task, manifest, requests, outputs):
    grades = []
    omissions = 0
    usage = Counter()
    for i, r in enumerate(task["rubrics"]):
        prompt = build_rubric_grader_prompt(task, t["final_output"], r)
        digest = (
            fingerprint("google", JUDGE, "low", prompt) if t.get("experiment_fingerprint") else ""
        )
        key = make_batch_custom_id(t["trace_id"] + digest, i)
        meta = {k: t[k] for k in ("trace_id", "model_id", "task_id")}
        if digest:
            meta["request_hash"] = digest
        check(manifest.pop(key) == dict(meta, rubric_index=i, points=r["points"]), "manifest")
        check(
            requests.pop(key)["request"]
            == {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": 4096,
                    "thinkingConfig": {"thinkingLevel": "LOW"},
                },
            },
            "judge request",
        )
        item = outputs.pop(key)
        resp = item["response"]
        (candidate,) = resp["candidates"]
        check(
            not item.get("error")
            and resp["modelVersion"] == JUDGE
            and candidate["finishReason"] == "STOP",
            "judge provenance",
        )
        parts = candidate["content"]["parts"]
        text = "\n".join(p["text"] for p in parts if not p.get("thought") and p.get("text"))
        try:
            verdict = parse_judge_json(text)
        except ValueError:
            raise ValueError("Malformed judge verdict") from None
        if '"explanation\n"' in text:
            check(
                t["model_id"] == GLM
                and t["run_id"] == "phase2-hb-high"
                and len(verdict["explanation"]) == 352,
                "legacy explanation",
            )
            verdict["explanation"] = ""
            omissions += 1
        grades.append(dict(rubric_index=i, points=r["points"], criterion=r["criterion"], **verdict))
        u = resp["usageMetadata"]
        counts = (u["promptTokenCount"], u["candidatesTokenCount"], u.get("thoughtsTokenCount", 0))
        check(sum(counts) == u["totalTokenCount"], "judge tokens")
        usage.update(dict(zip(TOKENS, (counts[0], counts[1] + counts[2], counts[2]), strict=True)))
    return grades, dict(usage), omissions


def audit(tasks, config, setting):
    model = config["id"]
    run = "phase2-hb-" + setting
    base = ROOT / f"{run}__{model}"

    def file(suffix):
        return Path(str(base) + suffix)

    trajectories = read(file(".jsonl"), "task_id")
    current = setting in {"primary-v1", "modal-thinking-v1"}
    if current:
        ids = {t.get("experiment_fingerprint") for t in trajectories.values()}
        check(len(ids) == 1 and all(ids), "mixed or missing fingerprints")
    partial = model == ERGO and not current
    check(
        trajectories.keys() <= tasks.keys() and len(trajectories) == (270 if partial else 525),
        "trajectory set",
    )
    if not partial:
        prefix = "" if model == MED or current else "." + JUDGE
        grades = read(
            file(("" if model == MED or current else ".judge-" + JUDGE) + ".grades.jsonl"),
            "task_id",
        )
        check(grades.keys() == tasks.keys(), "grade set")
        job = json.loads(file(prefix + ".batch.batch_job.json").read_text())
        check(
            job["backend"] == "google"
            and job.get("judge_model", JUDGE) == JUDGE
            and Path(job.get("batch_jsonl_path", file(prefix + ".batch.jsonl"))).name
            == file(prefix + ".batch.jsonl").name,
            "job metadata",
        )
        if current:
            check(job.get("judge_model") == JUDGE and job.get("batch_jsonl_path"), "job provenance")
            if "parts" in job:
                parts = job["parts"]
                check(
                    parts and len({part["batch_id"] for part in parts}) == len(parts),
                    "duplicate or missing part receipts",
                )
                for i, part in enumerate(parts):
                    req = Path(str(base) + ".parts") / f"part{i}.jsonl"
                    check(
                        part == json.loads(req.with_suffix(".job.json").read_text())
                        and part["backend"] == "google"
                        and part["judge_model"] == JUDGE
                        and Path(part["batch_jsonl_path"]).name == req.name,
                        "part provenance",
                    )
                    check(
                        read(req, "key").keys()
                        == read(req.with_suffix(".output.jsonl"), "key").keys(),
                        "part coverage",
                    )
                for ext, combined in [
                    (".jsonl", ".batch.jsonl"),
                    (".output.jsonl", ".batch_output.jsonl"),
                ]:
                    shards = (
                        Path(str(base) + ".parts") / f"part{i}{ext}" for i in range(len(parts))
                    )
                    check(
                        [line for shard in shards for line in shard.read_bytes().splitlines()]
                        == file(combined).read_bytes().splitlines(),
                        "merged batch content",
                    )
            else:
                check(job.get("batch_id"), "missing job receipt")
        manifest = json.loads(file(prefix + ".batch.manifest.json").read_text())
        requests = read(file(prefix + ".batch.jsonl"), "key")
        outputs = read(file(".batch_output.jsonl"), "key")
        check(manifest.keys() == requests.keys() == outputs.keys(), "batch key sets")
    results = {}
    for key, task in tasks.items():
        if key not in trajectories:
            continue
        t = trajectories[key]
        identity = dict(run_id=run, benchmark=BENCH, task_id=key, model_id=model, replicate=0)
        identity["trace_id"] = make_trace_id(**identity)
        check(
            identity.items() <= t.items() and bool(t.get("experiment_fingerprint")) == current,
            "trajectory identity",
        )
        status = audit_candidate(
            t,
            task,
            config,
            config["decoding"]["reasoning_effort"] if current or model == MED else setting,
        )
        row = dict(
            status=status,
            usage=[t["total_" + k] for k in TOKENS],
            recorded=t["estimated_cost_usd"],
            chars=len(t["final_output"]),
        )
        results[key] = row
        if partial:
            continue
        g = grades[key]
        check(
            identity.items() <= g.items()
            and g["judge_model"] == JUDGE
            and g["grader_type"]
            == ("llm_rubric" if t["error"] and model == DS else "llm_rubric_google_batch"),
            "grade identity",
        )
        if t["error"]:
            raw = adj = 0.0
            details = dict(trajectory_error=t["error"], refusal_detected=False)
        else:
            items, usage, row["omissions"] = audit_rubrics(t, task, manifest, requests, outputs)
            raw, adj = score(
                [r["points"] for r in items], [r["criteria_met"] for r in items], row["chars"]
            )
            tags = dict(x.split(":", 1) for x in task["example_tags"])
            details = dict(
                response_chars=row["chars"],
                refusal_detected=detect_refusal(t["final_output"]),
                length_center=2000,
                length_penalty_per_500_chars=0.0147,
                rubric_count=len(items),
                rubric_grades=items,
                judge_usage=usage,
                **tags,
            )
        if current:
            details["grade_fingerprint"] = fingerprint(
                t["final_output"],
                t["error"],
                task,
                GRADER_TEMPLATE,
                OPENAI_SYSTEM_MESSAGE_API,
                "google",
                JUDGE,
                "low",
                2000.0,
                0.0147,
            )
        check(g["details"] == details, "grade details")
        check(
            g["score"] == raw and g["length_adjusted_score"] == adj and g["passed"] is (raw >= 1),
            "scores",
        )
        row.update(
            scores=(raw, adj),
            refusal=details["refusal_detected"],
            judge=[details.get("judge_usage", {}).get(k, 0) for k in TOKENS],
            met=[r["criteria_met"] for r in details.get("rubric_grades", [])],
        )
    if not partial:
        check(not (requests or manifest or outputs), "extra rubric evidence")
    check(
        sum(x.get("omissions", 0) for x in results.values())
        == int(model == GLM and setting == "high"),
        "explanation count",
    )
    return results


def interval(a, b=None):
    """Paired percentile bootstrap in percentage points. Clip each aggregate separately."""
    rng = np.random.default_rng(20261226)

    def estimate(idx):
        value = a[idx].mean(axis=-2).clip(0, 1)
        if b is not None:
            value -= b[idx].mean(axis=-2).clip(0, 1)
        return value * 100

    samples = np.concatenate(
        [estimate(rng.integers(len(a), size=(200, len(a)))) for _ in range(50)]
    )
    return np.column_stack([estimate(slice(None)), np.percentile(samples, [2.5, 97.5], axis=0).T])


def price(tokens, rates):
    return sum(n * r for n, r in zip(tokens[:2], rates, strict=True)) / 1e6


def fmt(values):
    return " | ".join(f"{m:z.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in values)


def table(headers, rows):
    print("\n| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def report(runs, models):
    summary, costs, pairs = [], [], []
    for (model, setting), rows in runs.items():
        name = f"{model} {setting}"
        values = list(rows.values())
        tokens = np.sum([x["usage"] for x in values], axis=0)
        rates = None if setting == "modal-thinking-v1" else models[model].get("pricing")
        estimate = (
            price(tokens, [rates[k + "_per_1m"] for k in ["input", "output"]]) if rates else None
        )
        recorded = sum(x["recorded"] for x in values)
        judge = np.sum([x.get("judge", [0] * 3) for x in values], axis=0)
        costs.append(
            [
                name,
                *tokens,
                f"{recorded:.4f}",
                f"{estimate:.4f}" if rates else "unknown",
                *judge,
                f"{price(judge, [0.75, 3.75]):.4f}",
            ]
        )
        if "scores" not in values[0]:
            continue
        ok = [x for x in values if x["status"] == "ok"]
        summary.append(
            [
                name,
                len(ok),
                sum(x["refusal"] for x in ok),
                sum(len(x["met"]) for x in ok),
                round(np.mean([x["chars"] for x in ok])),
                fmt(interval(np.array([x["scores"] for x in values]))),
            ]
        )
    if (DS, "low") in runs:
        contrasts = [
            (model, hi + " − " + lo, runs[model, hi], runs[model, lo])
            for model in (DS, GLM)
            for lo, hi in combinations(EFFORTS, 2)
        ]
    else:
        contrasts = [
            (model, "vs DeepSeek medium", rows, runs[DS, "medium"])
            for (model, _), rows in runs.items()
            if model != DS
        ]
    for model, label, a, b in contrasts:
        check(a.keys() == b.keys(), "pair coverage")
        check(any(a[k]["status"] == b[k]["status"] == "ok" for k in a), "no paired answers")
        ok = [k for k in a if a[k]["status"] == b[k]["status"] == "ok"]
        x, y = (np.array([r[k]["scores"] for k in a]) for r in (a, b))
        delta = np.mean([np.subtract(a[k]["scores"], b[k]["scores"]) for k in ok], axis=0) * 100
        pairs.append(
            [
                model,
                label,
                fmt(interval(x, y)),
                len(ok),
                f"{delta[0]:.2f}",
                f"{delta[1]:.2f}",
            ]
        )
    table(["Setting", "Answers", "Flags", "Verdicts", "Mean chars", "Raw %", "Adjusted %"], summary)
    if pairs:
        table(
            [
                "Model",
                "Contrast",
                "Raw Δ",
                "Adjusted Δ",
                "Both answered",
                "Paired raw Δ",
                "Paired adjusted Δ",
            ],
            pairs,
        )
    table(
        [
            "Setting",
            "Input",
            "Output",
            "Thinking",
            "Saved $",
            "List $",
            "Judge input",
            "Judge output",
            "Judge thinking",
            "Batch $",
        ],
        costs,
    )


def history(tasks, models):
    runs = {}
    for model in [DS, GLM, MED, ERGO]:
        for setting in (
            EFFORTS if model in (DS, GLM) else ["medium" if model == ERGO else "modal-bf16"]
        ):
            runs[model, setting] = audit(tasks, models[model], setting)
    return runs


if __name__ == "__main__":
    tasks, models = inputs()
    report(history(tasks, models), models)
