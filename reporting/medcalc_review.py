"""Offline cross-model review. No requests and no changes to checkpoints."""

from collections import Counter, defaultdict
from math import comb, fsum, isclose, isfinite
from pathlib import Path

from healthcare_ai_eval.medcalc import load, pilot
from healthcare_ai_eval.medcalc_report import MED, MODELS, cohort
from healthcare_ai_eval.medcalc_study import ROOT, jobs, read


def exact_p(gains, losses):
    """Two-sided exact McNemar test, conditioning on discordant pairs."""
    n = gains + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)


def holm(values):
    adjusted = {}
    previous = 0
    for i, key in enumerate(sorted(values, key=values.get)):
        previous = max(previous, min(1, (len(values) - i) * values[key]))
        adjusted[key] = previous
    return adjusted


def check(condition, label):
    if not condition:
        raise ValueError(label)


def review():
    rows = load()
    plans = {p: jobs(rows, p) for p in ("direct", "ablation")}
    subset = [r for r, _ in plans["ablation"]]
    check(len({r["Row Number"] for r in rows}) == len(rows) == 1100, "Direct cohort")
    check(
        Counter(Counter(r["Calculator Name"] for r in rows).values()) == {20: 55},
        "Calculator coverage",
    )
    check(
        len(subset) == 100 and len({r["Patient Note"] for r in pilot(rows) + subset}) == 125,
        "Matched sample or pilot overlap",
    )
    charges = defaultdict(list)
    settled = set()
    for event in read(ROOT / "ledger.jsonl"):
        if event.get("settled"):
            check(event["id"] not in settled, "Repeated settlement")
            settled.add(event["id"])
            charges[event["model"], event["phase"], event["key"]].append(event["usd"])
    results = {}
    tests = {}
    raw = calls = 0
    for model, name in MODELS.items():
        arms = cohort(model, plans)
        if model == "inkling-2-small" and not any(arms.values()):
            continue
        gpu = model in (MED, "gemma-4-26b-a4b", "qwen4-35b-a3b")
        for phase, records in arms.items():
            check(len(records) == len(plans[phase]), f"Incomplete {model} {phase}")
            suffix = "google-full" if model == MED and phase == "direct" else phase
            for key, x in records.items():
                label = f"{model} {phase} {key}"
                check(isfinite(x["seconds"]) and x["seconds"] > 0, label)
                check(1 <= x["calls"] <= (1 if phase == "direct" else 9), label)
                check(0 <= x["output"] <= x["calls"] * (16384 if gpu else 2048), label)
                check(x["input"] > 0 and (x["usd"] is None) == gpu, label)
                raw += "strict" in x
                if not gpu:
                    costs = charges.pop((model, suffix, key), [])
                    check(len(costs) == x["calls"] and isclose(fsum(costs), x["usd"]), label)
                    calls += len(costs)
                else:
                    qwen = model.startswith("qwen")
                    sampling = dict(temperature=1, top_p=0.95, top_k=20 if qwen else 64, seed=553)
                    if qwen:
                        sampling.update(min_p=0, presence_penalty=0, repetition_penalty=1)
                    check(x["sampling"] == sampling and "strict" in x, label)
                    if model != MED:
                        template = (
                            {"reasoning_effort": "high"} if qwen else {"enable_thinking": True}
                        )
                        check(
                            x["template"] == template
                            and x["gpu"] == ("H200" if qwen else "A100-80GB"),
                            label,
                        )
            check(not any(k[:2] == (model, suffix) for k in charges), "Unmatched settlement")
        direct = list(arms["direct"].values())
        pairs = [
            (
                arms["direct"][r["Row Number"] + "-direct"],
                arms["ablation"][r["Row Number"] + "-assisted"],
            )
            for r in subset
        ]
        counts = Counter((d["correct"], a["correct"]) for d, a in pairs)
        gain, loss = counts[False, True], counts[True, False]
        tests[name] = exact_p(gain, loss)

        def score(xs, strict=False):
            return sum(x.get("strict", x["correct"]) if strict else x["correct"] for x in xs)

        before, after = zip(*pairs, strict=True)
        results[name] = (
            score(direct),
            score(direct, True),
            score(before),
            score(after),
            score(before, True),
            score(after, True),
            gain,
            loss,
        )
    adjusted = holm(tests)
    significant = [name for name, p in adjusted.items() if p < 0.05]
    lines = [
        "# Phase 3 cross-model quality review",
        "",
        f"{len(results)} complete configurations. Each has 1,100 direct scores and the "
        f"same 100 assisted cases across {len({r['Calculator ID'] for r in subset})} "
        "calculators. All paired notes are distinct and separate from pilot notes. "
        "The primary set includes the pilot questions in fresh conversations.",
        "",
        "## Scoring sensitivity",
        "",
        "Direct counts use 1,100 questions. Arrows compare the same 100 questions "
        "without and with calculator access. The study removes outer Markdown fences "
        "on GPU routes. Strict scoring requires JSON without that recovery on every route.",
        "",
        "| Model | Direct | Strict direct | Study pair | Strict pair | Gains | Losses | "
        "Adjusted p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (n, s, d, a, sd, sa, g, lost) in results.items():
        lines.append(
            f"| {name} | {n} | {s} | {d} → {a} | {sd} → {sa} | {g} | {lost} | "
            f"{adjusted[name]:.4g} |"
        )
    lines.extend(
        [
            "",
            "Exploratory two-sided exact McNemar tests use only gains and losses "
            "under study scoring. Holm adjustment covers the completed models in this "
            "table. The original bootstrap intervals remain unadjusted. "
            "These tests concern the full interaction, including failures to format a "
            "response. A large p-value does not establish equivalent performance.",
            "",
            "Models crossing the adjusted 0.05 threshold under study scoring include "
            + (", ".join(significant) or "none")
            + ".",
            "",
            "## Record checks",
            "",
            f"- Regraded {len(results) * 1200:,} extracted answers. Replayed {raw:,} "
            "cases with saved visible responses. Other cases retain the original "
            "strict extraction. Their raw formatting cannot be recovered.",
            f"- Matched {calls:,} settled gateway calls to the scored cases by model, "
            "phase and case, including follow-up calls. This excludes pilots and "
            "unresolved reserves. GPU billing is separate.",
            "- Checked unique keys, call counts, token bounds, positive latency, recorded "
            "GPU sampling settings and available route metadata. The superseded greedy "
            "MedGemma checkpoint is excluded. Gateway records lack per-case decoding "
            "metadata. These checks cannot establish backend revision or clinical validity.",
            "",
            "Rebuild locally with `.venv/bin/python -m reporting.medcalc_review` "
            "using the original checkpoints and ledger.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("reports/medcalc-phase-3-review.md").write_text(review())
