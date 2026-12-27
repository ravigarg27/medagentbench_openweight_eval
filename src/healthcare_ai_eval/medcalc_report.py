"""Offline aggregate report. No note text or model answers in the output."""

import json
from collections import Counter, defaultdict

import numpy as np

from .medcalc import answer_case, correct, load, unwrap
from .medcalc_study import ROOT, jobs, read


def interval(pairs, unit="%"):
    """Percentile cluster bootstrap over exact notes, weighting rows equally."""
    groups = defaultdict(list)
    for row, value in pairs:
        groups[row["Patient Note"]].append(value)
    totals = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(553)
    samples = []
    for _ in range(20):
        idx = rng.integers(0, len(groups), size=(250, len(groups)))
        samples.extend(totals[idx].sum(axis=1) / sizes[idx].sum(axis=1))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return f"{100 * totals.sum() / sizes.sum():.1f}{unit} ({100 * lo:.1f} to {100 * hi:.1f})"


def validated(path, tasks):
    expected = {f"{r['Row Number']}-{'assisted' if a else 'direct'}": r for r, a in tasks}
    records = {}
    for x in read(path):
        k = x["key"]
        if k in records or k not in expected or x["correct"] != correct(expected[k], x["answer"]):
            raise ValueError(f"Unexpected, duplicate or inconsistent record {k}")
        records[k] = x
    return records


def summary(records):
    if not records:
        return "—"
    n = len(records)
    cost = "GPU" if records[0]["usd"] is None else f"${sum(x['usd'] for x in records):.4f}"
    p50, p95 = np.percentile([x["seconds"] for x in records], [50, 95])
    return (
        f"{sum(x['correct'] for x in records)}/{n} correct, "
        f"{sum(not x['answer'] for x in records)} empty or invalid, "
        f"{sum(x['finish'] == 'length' for x in records)} truncated, "
        f"{sum(x['calls'] > 1 for x in records)} used arithmetic, "
        f"{cost}, {p50:.2f}/{p95:.2f} s"
    )


MED = "medgemma-2-26b-moe"
MODELS = {
    "deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash",
    "ergo-1.0": "Ergo 1.0",
    "glm-5.3": "GLM 5.3",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
    "qwen4-35b-a3b": "Qwen4 35B A3B",
    "gemma-4-26b-a4b": "Gemma 4 26B",
    MED: "MedGemma 2 BF16",
    "inkling-2-small": "Inkling 2 Small",
}


def cohort(model, plans):
    result = {}
    for phase, tasks in plans.items():
        suffix = "google-full" if model == MED and phase == "direct" else phase
        data = validated(ROOT / f"{model}-{suffix}.jsonl", tasks)
        if phase != "pilot":
            for row, assisted in tasks:
                key = row["Row Number"] + ("-assisted" if assisted else "-direct")
                if key not in data:
                    continue
                x = data[key]
                gpu = model in (MED, "qwen4-35b-a3b", "gemma-4-26b-a4b")
                if gpu:
                    if x["limit"] != 16384 or x["sampling"]["seed"] != 553:
                        raise ValueError(f"Protocol mismatch {key}")
                    if model != MED and x["route"] != "local/" + model:
                        raise ValueError(f"Route mismatch {key}")
                turns = x.get("turns") if assisted else ([x["visible"]] if gpu else None)
                if turns is None:
                    continue
                if len(turns) != x["calls"]:
                    raise ValueError(f"Missing turn {key}")
                replies = iter(turns)
                answer = answer_case(
                    row,
                    assisted,
                    lambda _, it=replies, clean=gpu: unwrap(next(it)) if clean else next(it),
                )
                if answer != x["answer"] or next(replies, None) is not None:
                    raise ValueError(f"Replay mismatch {key}")
                replies = iter(turns)
                x["strict"] = correct(
                    row, answer_case(row, assisted, lambda _, it=replies: next(it))
                )
                x["any_fence"] = any(unwrap(t) != t for t in turns)
        result[phase] = data
    return result


def invalid_reason(record):
    if record["finish"] == "length":
        return "token limit"
    if "turns" not in record:
        return "no raw turn retained"
    text = record["turns"][-1]
    if record["usd"] is None:
        text = unwrap(text)
    if not text.strip():
        return "empty reply"
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError):
        return "invalid JSON"
    if isinstance(payload, dict) and "answer" in payload:
        return "empty string" if payload["answer"] == "" else "non-string answer"
    return "turn limit" if record["calls"] == 9 else "invalid request"


def transitions(pairs):
    return dict(
        gained=sum(not d["correct"] and a["correct"] for d, a in pairs),
        lost=sum(d["correct"] and not a["correct"] for d, a in pairs),
        invalid_loss=sum(d["correct"] and not a["answer"] for d, a in pairs),
        invalid_before=sum(not a["answer"] and a["calls"] == 1 for _, a in pairs),
        invalid_after=sum(not a["answer"] and a["calls"] > 1 for _, a in pairs),
        used=sum(a["calls"] > 1 for _, a in pairs),
        used_correct=sum(a["calls"] > 1 and a["correct"] for _, a in pairs),
    )


def report(rows, models):
    plans = {p: jobs(rows, p) for p in ("pilot", "direct", "ablation")}
    out = [
        "# MedCalc-Bench v1.2 study",
        "",
        "Latency is median / p95 wall seconds per case. Costs cover completed API cases only. "
        "Partial results describe observed cases only. Intervals are 95% note bootstrap intervals.",
        "",
    ]
    errors = defaultdict(dict)
    completed = {}
    for model in models:
        out.extend([f"## {model}", ""])
        data = cohort(model, plans)
        for p, records in data.items():
            for arm in ("direct", "assisted"):
                n = sum(a == (arm == "assisted") for r, a in plans[p])
                if not n:
                    continue
                values = [v for k, v in records.items() if k.endswith("-" + arm)]
                label = {"direct": "Primary", "ablation": "Ablation", "pilot": "Pilot"}[p]
                out.append(f"- {label} ({arm}), {len(values)}/{n} covered, {summary(values)}")
                if values and all("strict" in v for v in values):
                    out.append(
                        f"  - Strict replay {sum(v['strict'] for v in values)}/{len(values)}"
                        f" correct, {sum(v['any_fence'] for v in values)} with fences"
                    )
        reasons = Counter(invalid_reason(v) for v in data["ablation"].values() if not v["answer"])
        if reasons:
            out.append(
                "- Invalid assisted replies, limit flags take precedence. "
                + ", ".join(f"{label} {n}" for label, n in sorted(reasons.items()))
            )
        direct = data["direct"]
        if len(direct) == len(rows):
            pairs = [(r, direct[r["Row Number"] + "-direct"]["correct"]) for r in rows]
            completed[model] = pairs
            out.append(f"- Primary accuracy {interval(pairs)}")
            grouped = defaultdict(list)
            for r, score in pairs:
                grouped[r["Calculator Name"]].append(score)
            for name, scores in grouped.items():
                errors[name][model] = f"{len(scores) - sum(scores)}/{len(scores)}"
            if len(data["ablation"]) == len(plans["ablation"]):
                diffs = [
                    (
                        r,
                        int(data["ablation"][r["Row Number"] + "-assisted"]["correct"])
                        - int(direct[r["Row Number"] + "-direct"]["correct"]),
                    )
                    for r, _ in plans["ablation"]
                ]
                matched = [direct[r["Row Number"] + "-direct"] for r, _ in plans["ablation"]]
                out.append(f"- Matched direct subset, {summary(matched)}")
                if all("strict" in x for x in matched):
                    strict = [
                        (
                            r,
                            direct[r["Row Number"] + "-direct"]["strict"],
                            data["ablation"][r["Row Number"] + "-assisted"]["strict"],
                        )
                        for r, _ in plans["ablation"]
                    ]
                    delta = interval([(r, a - d) for r, d, a in strict], " pp")
                    out.append(
                        f"- Strict matched replay {sum(d for _, d, _ in strict)} direct, "
                        f"{sum(a for _, _, a in strict)} assisted, change {delta}"
                    )
                stats = transitions(
                    [
                        (x, data["ablation"][x["key"].replace("-direct", "-assisted")])
                        for x in matched
                    ]
                )
                out.append(
                    f"- Invalid before any successful operation {stats['invalid_before']}, "
                    f"after an operation {stats['invalid_after']}. "
                    f"Correct among tool users {stats['used_correct']}/{stats['used']}"
                    if stats["used"]
                    else f"- No successful operations. Invalid outputs {stats['invalid_before']}"
                )
                invalid_losses = sum(
                    case["correct"]
                    and not data["ablation"][case["key"].replace("-direct", "-assisted")]["answer"]
                    for case in matched
                )
                out.append(
                    f"- Correct direct answers lost to invalid assisted output {invalid_losses}"
                )
                out.append(
                    f"- Assisted minus direct on the matched subset {interval(diffs, ' pp')} "
                    f"({sum(d > 0 for _, d in diffs)} gains, {sum(d < 0 for _, d in diffs)} losses)"
                )
        out.append("")
    if len(completed) > 1:
        from itertools import combinations

        out.extend(
            [
                "## Exploratory paired differences",
                "",
                "Direct accuracy differences in percentage points, with unadjusted "
                "95% intervals. Only complete runs are compared.",
                "",
            ]
        )
        for a, b in combinations(completed, 2):
            contrasts = [
                (r, int(x) - int(y))
                for (r, x), (_, y) in zip(completed[a], completed[b], strict=True)
            ]
            out.append(f"- {a} minus {b} {interval(contrasts, ' pp')}")
        out.append("")
    if errors:
        models = [m for m in models if any(m in counts for counts in errors.values())]
        out.extend(
            [
                "## Direct errors per calculator",
                "",
                "| Calculator | " + " | ".join(models) + " |",
                "|---|" + "---|" * len(models),
            ]
        )
        for name, counts in sorted(errors.items()):
            out.append(f"| {name} | " + " | ".join(counts.get(m, "—") for m in models) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(report(load(), MODELS))
