"""Post hoc error checks against the pinned split and existing local responses."""

import ast
import calendar
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from healthcare_ai_eval.medcalc import calculate, correct, load, unwrap
from healthcare_ai_eval.medcalc_report import MED, MODELS, cohort
from healthcare_ai_eval.medcalc_study import jobs

CHECKS = {
    13: "Calendar months",
    48: "Complement of PERC count",
    63: "Extra bicarbonate adjustment",
    66: "Extra bicarbonate adjustment",
    46: "Percent sign removed",
}


def framingham(e):
    # Sex-specific coefficients from the pinned Framingham hard CHD implementation.
    male = e["sex"] == "Male"
    age = e["age"][0]
    a = math.log(age)
    chol = math.log(e["Total cholesterol"][0])
    smoke = e.get("Smoker", False)
    inputs = (
        a,
        chol,
        math.log(e["high-density lipoprotein cholesterol"][0]),
        math.log(e["Systolic Blood Pressure"][0]),
        e.get("Blood pressure being treated with medicines", False),
        smoke,
        a * chol,
        math.log(min(age, 70 if male else 78)) * smoke,
        a * a,
        1,
    )
    weights = (
        (
            52.00961,
            20.014077,
            -0.905964,
            1.305784,
            0.241549,
            12.096316,
            -4.605038,
            -2.84367,
            -2.93323,
            -172.300168,
        )
        if male
        else (
            31.764001,
            22.465206,
            -1.187731,
            2.552905,
            0.420251,
            13.07543,
            -5.060998,
            -2.996945,
            0,
            -146.5933061,
        )
    )
    risk = math.exp(sum(x * y for x, y in zip(inputs, weights, strict=True)))
    return round(100 * (1 - (0.9402 if male else 0.98767) ** risk), 3)


def date(s):
    return datetime.strptime(s, "%m/%d/%Y").date()


def reference_and_alternative(cid, e):
    if cid == 13:
        start = date(e["Last menstrual date"])
        shift = timedelta(days=e["cycle length"] - 28)
        year, month = divmod(start.year * 12 + start.month - 1 + 9, 12)
        calendar_date = start.replace(
            year=year, month=month + 1, day=min(start.day, calendar.monthrange(year, month + 1)[1])
        )
        return start + timedelta(days=280) + shift, calendar_date + timedelta(days=7) + shift
    if cid == 48:
        score = sum(
            [
                e["age"][0] >= 50,
                e["Heart Rate or Pulse"][0] >= 100,
                e["O₂ saturation percentage"][0] < 95,
                e.get("Unilateral Leg Swelling", False),
                e.get("Hemoptysis", False),
                e.get("Recent surgery or trauma", False),
                e.get("Previously Documented Pulmonary Embolism", False)
                or e.get("Previously documented Deep Vein Thrombosis", False),
                e.get("Hormone use", False),
            ]
        )
        return score, 8 - score
    if cid in (63, 66):
        b = e["Bicarbonate"][0]
        score = e["Sodium"][0] - e["Chloride"][0] - b - 12
        if cid == 66:
            albumin, unit = e["Albumin"]
            score += 2.5 * (4 - albumin / (10 if unit == "g/L" else 1))
        return score, score - (24 - b)
    if cid == 46:
        return framingham(e), None
    raise ValueError(cid)


def matches(cid, r, answer, alternative):
    if cid == 46:
        return bool(re.fullmatch(r"\d+(?:\.\d+)?%", answer) and correct(r, answer[:-1]))
    if cid == 13:
        try:
            return date(answer) == alternative
        except ValueError:
            return False
    return bool(
        re.fullmatch(r"-?\d+(?:\.\d+)?", answer)
        and math.isclose(float(answer), alternative, abs_tol=1e-7, rel_tol=0)
    )


def qt_trace(cid, e, record):
    """Check the operations, operands and returned number, separately."""
    hr = e["Heart Rate or Pulse"][0]
    qt = e["QT Interval"][0]
    exponent = 0.5 if cid == 11 else 1 / 3
    factor = (60 / hr) ** exponent
    steps = [json.loads(unwrap(t)) for t in record["turns"][:-1]]
    if len(steps) != 3:
        raise ValueError("QT trace length changed")
    for step, (x, y, op) in zip(
        steps,
        [(60, hr, "divide"), (60 / hr, exponent, "power"), (qt, factor, steps[-1]["operation"])],
        strict=True,
    ):
        if step["operation"] != op or not (
            math.isclose(step["x"], x) and math.isclose(step["y"], y)
        ):
            raise ValueError("Unexpected operands")
    end = steps[-1]
    return end["operation"], math.isclose(calculate(**end), float(record["answer"]), abs_tol=0.01)


def medication_trace(e, record):
    # Only the two-drug cases with retained calls. Check the benchmark table,
    # never use these dataset-specific constants as clinical guidance.
    factors = {"Methadone": 4.7, "HYDROmorphone": 5, "Tapentadol": 0.4}
    expected = {
        e[k][0] * e[k + " Per Day"][0]: factors[k.removesuffix(" Dose")]
        for k in e
        if k.endswith(" Dose")
    }
    steps = [json.loads(unwrap(t)) for t in record["turns"][:-1]]
    if len(steps) != 4 or [t["operation"] for t in steps] != ["multiply"] * 3 + ["add"]:
        raise ValueError("Medication trace structure changed")
    if len(expected) != 2 or {steps[1]["x"], steps[2]["x"]} != set(expected):
        raise ValueError("Daily amounts differ")
    if not math.isclose(
        calculate(**steps[0]), e["Methadone Dose"][0] * e["Methadone Dose Per Day"][0]
    ):
        raise ValueError("First daily total differs")
    if sorted(calculate(**t) for t in steps[1:3]) != sorted([steps[3]["x"], steps[3]["y"]]):
        raise ValueError("Sum inputs differ")
    if not math.isclose(calculate(**steps[-1]), float(record["answer"])):
        raise ValueError("Final sum differs")
    return sum(t["y"] != expected[t["x"]] for t in steps[1:3])


def analyze():
    rows = load()
    plans = {p: jobs(rows, p) for p in ("direct", "ablation")}
    runs = {m: cohort(m, plans) for m in MODELS if m != "inkling-2-small"}
    if any(len(d[p]) != len(tasks) for d in runs.values() for p, tasks in plans.items()):
        raise ValueError("Missing records")
    summary = Counter()
    medication = Counter()
    patterns = {i: Counter() for i in CHECKS}
    by_model = {MODELS[m]: {str(i): [0, 0] for i in CHECKS} for m in runs}
    qt = Counter()
    agreement = Counter()
    for r in rows:
        cid = int(r["Calculator ID"])
        key = r["Row Number"]
        direct = [run["direct"][key + "-direct"] for run in runs.values()]
        agreement[sum(x["correct"] for x in direct)] += 1
        for x in direct:
            if not x["correct"]:
                summary["wrong" if x["answer"] else "invalid"] += 1
                summary["length"] += x["finish"] == "length"
        if cid in CHECKS:
            counts = patterns[cid]
            ref, alt = reference_and_alternative(cid, ast.literal_eval(r["Relevant Entities"]))
            gold = r["Ground Truth Answer"]
            counts["references"] += 1
            counts["agree"] += (
                date(gold) == ref if cid == 13 else math.isclose(float(gold), ref, abs_tol=1e-7)
            )
            if cid == 46:
                no_integer = math.ceil(float(r["Lower Limit"])) > math.floor(
                    float(r["Upper Limit"])
                )
                counts["no_integer_range"] += no_integer
                counts["all_missed"] += not any(x["correct"] for x in direct)
                for record in direct:
                    value = record["answer"].strip().removesuffix("%")
                    if re.fullmatch(r"\d+(?:\.0+)?", value):
                        counts["whole"] += 1
                        if no_integer:
                            counts["whole_outside"] += 1
                            counts["nearest"] += float(value) == round(float(gold))
            for name, x in zip(by_model, direct, strict=True):
                if x["correct"]:
                    continue
                counts["miss"] += 1
                answer = x["answer"].strip()
                counts["invalid"] += not answer
                match = matches(cid, r, answer, alt)
                counts["match"] += match
                by_model[name][str(cid)][0] += match
                by_model[name][str(cid)][1] += 1
                if cid == 46:
                    counts["percent"] += "%" in answer
                if cid == 13 and answer:
                    counts["near"] += abs((date(answer) - date(gold)).days) <= 3
        if cid == 49:
            for model, run in runs.items():
                record = run["ablation"].get(key + "-assisted")
                if record and record["calls"] > 1 and "turns" in record:
                    e = ast.literal_eval(r["Relevant Entities"])
                    if record["correct"]:
                        raise ValueError("Medication outcome changed")
                    medication[MODELS[model]] += 1
                    summary["medication_traces"] += 1
                    summary["factor_mismatches"] += medication_trace(e, record)
        if cid in (11, 56):
            a = runs[MED]["ablation"].get(key + "-assisted")
            if a:
                e = ast.literal_eval(r["Relevant Entities"])
                op, same = qt_trace(cid, e, a)
                qt[op, same, a["correct"]] += 1
                computed = e["QT Interval"][0] / (60 / e["Heart Rate or Pulse"][0]) ** (
                    0.5 if cid == 11 else 1 / 3
                )
                if not correct(r, str(computed)) or not all(d["correct"] for d in direct):
                    raise ValueError("QT reference or direct outcome changed")
    return {
        "direct": dict(summary),
        "medication_models": dict(medication),
        "by_model": by_model,
        "checks": {str(i): dict(c) for i, c in patterns.items()},
        "qt": [
            {"operation": op, "followed": same, "correct": ok, "count": n}
            for (op, same, ok), n in sorted(qt.items())
        ],
        "models_correct": {str(i): agreement[i] for i in range(8)},
    }


if __name__ == "__main__":
    Path(__file__).with_name("medcalc_errors.json").write_text(
        json.dumps(analyze(), indent=2) + "\n"
    )
