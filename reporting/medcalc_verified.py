"""Compare answer keys on unchanged prompts only, using the original study grader."""

import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

from healthcare_ai_eval.medcalc import correct, load
from healthcare_ai_eval.medcalc_report import MODELS, cohort
from healthcare_ai_eval.medcalc_study import jobs

VERIFIED = Path("data/medcalc/verified.csv")
DIGEST = "9d296b09668d945d7c4ad8136032e984a3a3b8b0a7b046eb0f9f787331d9d97d"


def prompt_key(row):
    return row["Calculator ID"], row["Patient Note"], row["Question"]


def changed(a, b):
    try:
        return float(a) != float(b)
    except ValueError:
        return a != b


def compare():
    raw = VERIFIED.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected MedCalc-Bench Verified v1.0.8")
    rows = load()
    other = list(csv.DictReader(io.StringIO(raw.decode(), newline="")))
    index = {r["Row Number"]: r for r in other}
    if not len(other) == len(index) == len({r["Row Number"] for r in rows}) == len(rows) == 1100:
        raise ValueError("Missing or duplicate prompts")
    matched = [
        (r, index[r["Row Number"]])
        for r in rows
        if prompt_key(r) == prompt_key(index[r["Row Number"]])
    ]
    if len({prompt_key(r) for r, _ in matched}) != len(matched):
        raise ValueError("Duplicate matched prompts")
    revisions = Counter(
        r["Calculator Name"]
        for r, y in matched
        if changed(r["Ground Truth Answer"], y["Ground Truth Answer"])
    )
    print(len(matched), "identical prompts,", sum(revisions.values()), "changed references")
    print(revisions)
    outcomes = Counter()
    for model in MODELS:
        if model == "inkling-2-small":
            continue
        answers = cohort(model, {"direct": jobs(rows, "direct")})["direct"]
        counts = Counter()
        for original, new in matched:
            x = answers[original["Row Number"] + "-direct"]
            counts[x["correct"], correct(new, x["answer"])] += 1
        print(model, counts)
        outcomes.update(counts)
    return len(matched), sum(revisions.values()), outcomes


if __name__ == "__main__":
    print(compare())
