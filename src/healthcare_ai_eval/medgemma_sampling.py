"""Compare the paired 16k MedGemma diagnostics without exposing patient text."""

from statistics import median

from .medcalc import answer_case, correct, load, unwrap
from .medcalc_report import validated
from .medcalc_study import ROOT, jobs


def compare():
    tasks = jobs(load(), "pilot16k")
    cases = {row["Row Number"] + "-direct": row for row, _ in tasks}
    summaries = []
    scores = []
    for phase in ("pilot16k", "google16k"):
        records = validated(ROOT / f"medgemma-2-26b-moe-{phase}.jsonl", tasks)
        if records.keys() != cases.keys():
            raise ValueError(f"{phase} has {len(records)}/{len(cases)} records")
        relaxed = {}
        for key, row in cases.items():
            x = records[key]
            if x["limit"] != 16384 or x["calls"] != 1:
                raise ValueError("Expected one 16k direct request per row")
            if phase == "google16k" and x["sampling"] != {
                "temperature": 1,
                "top_k": 64,
                "top_p": 0.95,
                "seed": 553,
            }:
                raise ValueError("Unexpected sampling settings")
            raw = x["visible"]
            if answer_case(row, False, lambda _, raw=raw: raw) != x["answer"]:
                raise ValueError("Saved answer differs from replay")
            answer = answer_case(row, False, lambda _, raw=raw: unwrap(raw))
            relaxed[key] = correct(row, answer)
        rows = list(records.values())
        strict = {k: x["correct"] for k, x in records.items()}
        scores.append((strict, relaxed))
        summaries.append(
            {
                "Strictly correct": sum(strict.values()),
                "Correct after removing outer fences": sum(relaxed.values()),
                "Accepted answer strings": sum(bool(x["answer"]) for x in rows),
                "Fenced responses": sum(unwrap(x["visible"]) != x["visible"] for x in rows),
                "Empty visible responses": sum(not x["visible"].strip() for x in rows),
                "Truncated responses": sum(x["finish"] == "length" for x in rows),
                "Median reasoning tokens": median(x["reasoning_tokens"] for x in rows),
                "Total completion tokens": sum(x["output"] for x in rows),
                "Median latency (seconds)": round(median(x["seconds"] for x in rows), 1),
            }
        )
    a, b = summaries
    print("| Metric | Greedy | Google sampling |\n|---|---:|---:|")
    for k in a:
        print(f"| {k} | {a[k]:,} | {b[k]:,} |")
    for name, (before, after) in zip(
        ("Strict", "Fence removal"), zip(*scores, strict=True), strict=True
    ):
        gains = sum(after[k] and not before[k] for k in cases)
        losses = sum(before[k] and not after[k] for k in cases)
        print(f"\n{name} scoring gained {gains} cases and lost {losses}.")


if __name__ == "__main__":
    compare()
