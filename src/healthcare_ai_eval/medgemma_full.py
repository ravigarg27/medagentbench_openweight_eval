"""Validate the sampled MedGemma direct run and reproduce its aggregate report."""

from collections import defaultdict
from statistics import mean, median

import numpy as np

from .medcalc import answer_case, correct, load, unwrap
from .medcalc_report import interval, validated
from .medcalc_study import ROOT, jobs


def audit(tasks, records):
    rows = {r["Row Number"] + "-direct": r for r, _ in tasks}
    data = []
    for key, row in rows.items():
        if key not in records:
            continue
        x = records[key]
        if x["sampling"] != {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 553} or (
            x["limit"] != 16384
            or x["calls"] != 1
            or not 0 <= x["output"] <= 16384
            or not 0 <= x["reasoning_tokens"] <= x["output"]
        ):
            raise ValueError(f"Inconsistent settings or usage at {key}")
        raw = x["visible"]
        strict = answer_case(row, False, lambda _, s=raw: s)
        clean = answer_case(row, False, lambda _, s=raw: unwrap(s))
        if (
            clean != x["answer"]
            or correct(row, clean) != x["correct"]
            or (unwrap(raw) != raw) != x["fenced"]
        ):
            raise ValueError(f"Replay mismatch at {key}")
        data.append((row, dict(x, strict=correct(row, strict), strict_valid=bool(strict))))
    return data


def summarize(pairs):
    xs = [x for _, x in pairs]
    n = len(xs)
    if not n:
        return "No responses yet."

    def accuracy(field):
        return interval([(row, x[field]) for row, x in pairs])

    return "\n".join(
        [
            f"- Correct once unwrapped {sum(x['correct'] for x in xs)}/{n}, {accuracy('correct')}",
            f"- Strictly correct {sum(x['strict'] for x in xs)}/{n}, {accuracy('strict')}",
            f"- Accepted answers {sum(bool(x['answer']) for x in xs)}/{n} after fence removal, "
            f"{sum(x['strict_valid'] for x in xs)}/{n} strict",
            f"- Fenced responses {sum(x['fenced'] for x in xs)}, "
            f"empty responses {sum(not x['visible'].strip() for x in xs)}, "
            f"truncated responses {sum(x['finish'] == 'length' for x in xs)}",
            f"- Median reasoning tokens {median(x['reasoning_tokens'] for x in xs):,.0f}, "
            f"mean completion tokens {mean(x['output'] for x in xs):,.0f}",
            f"- Total input tokens {sum(x['input'] for x in xs):,}, "
            f"completion tokens {sum(x['output'] for x in xs):,}",
            f"- Median request time {median(x['seconds'] for x in xs):.1f} s, "
            f"95th percentile {np.percentile([x['seconds'] for x in xs], 95):.1f} s",
            f"- Calculators represented {len({r['Calculator ID'] for r, x in pairs})}",
        ]
    )


def main():
    rows = load()
    tasks = jobs(rows, "google-full")
    records = validated(ROOT / "medgemma-2-26b-moe-google-full.jsonl", tasks)
    # Use dataset order for the same seeded bootstrap as the cohort report.
    pairs = audit(jobs(rows, "direct"), records)
    print("# MedGemma 2 · MedCalc-Bench v1.2 direct evaluation\n")
    print(
        "Google sampling with thinking enabled, 16,384 completion tokens, temperature 1.0, "
        "top-p 0.95, top-k 64 and seed 553. Rows are ordered by SHA-256 of "
        "`medcalc-full-553/ROW`. The 100-case checkpoint is included once in the full run. "
        "Earlier pilots and the interrupted greedy run are excluded. Intervals use 5,000 "
        "bootstrap draws over exact note text and describe case mix only. Strict extraction "
        "requires a JSON string answer. The alternative removes only outer Markdown fences. "
        "Numerical scoring is identical. Latency includes queueing and cold start.\n"
    )
    print(f"## Coverage · {len(pairs)}/{len(tasks)}\n")
    print(summarize(pairs))
    checkpoint = audit(tasks[:100], records)
    if len(checkpoint) == 100 and len(pairs) > 100:
        print("\n## First 100 cases\n")
        print(summarize(checkpoint))
    if len(pairs) == len(tasks):
        print("\n## Errors by calculator\n")
        print("| Calculator | After fence removal | Strict | Truncated |\n|---|---:|---:|---:|")
        groups = defaultdict(list)
        for row, x in pairs:
            groups[row["Calculator Name"]].append(x)
        for name, xs in sorted(groups.items()):
            print(
                f"| {name} | {sum(not x['correct'] for x in xs)}/{len(xs)} "
                f"| {sum(not x['strict'] for x in xs)}/{len(xs)} "
                f"| {sum(x['finish'] == 'length' for x in xs)} |"
            )


if __name__ == "__main__":
    main()
