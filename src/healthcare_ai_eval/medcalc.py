"""Offline MedCalc-Bench v1.2 pilot. No provider or network dependencies."""

import argparse
import csv
import hashlib
import io
import json
import math
import operator
import re
from datetime import datetime
from pathlib import Path

DATA = Path("data/medcalc/test.csv")
SHA256 = "c9d219a30e43f50646b73fa5fe5fe86d1ef47e7d9b2c7403a0edb7f3e5290e3a"
INTEGER = {4, 15, 16, 17, 18, 20, 21, 25, 27, 28, 29, 32, 33, 36, 43, 45, 48, 51}
DECIMAL = {
    2,
    3,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    19,
    22,
    23,
    24,
    26,
    30,
    31,
    38,
    39,
    40,
    44,
    46,
    49,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    66,
    67,
}
QUOTAS = {
    "date": 3,
    "diagnosis": 1,
    "dosage": 1,
    "severity": 2,
    "risk": 5,
    "physical": 5,
    "lab test": 8,
}
NUMBER = r"-?\d+(?:\.\d+)?"
PAIR = re.compile(r"""\(?["']?(\d+)\s*(?:weeks?)?["']?,?\s*["']?(\d+)\s*(?:days?)?["']?\)?""")
Row = dict[str, str]


def load(path: Path = DATA) -> list[Row]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected pinned ncbi/MedCalc-Bench v1.2 test CSV")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def correct(row: Row, answer: str) -> bool:
    """Score the extracted answer field, never execute model text."""
    cid = int(row["Calculator ID"])
    gold = row["Ground Truth Answer"]
    if not isinstance(answer, str) or len(answer) > 2048 or "str(" in answer:
        return False
    answer = answer.strip()
    if cid in (13, 68):
        match = re.match(r"\d{1,2}/\d{1,2}/\d{4}", answer)
        try:
            return bool(
                match
                and datetime.strptime(match[0], "%m/%d/%Y") == datetime.strptime(gold, "%m/%d/%Y")
            )
        except ValueError:
            return False
    if cid == 69:
        pair = PAIR.search(answer)
        expected = PAIR.search(gold)
        return bool(pair and expected and pair.groups() == expected.groups())
    numbers = re.findall(NUMBER, answer)
    if cid in INTEGER:
        fraction = re.search(r"(\d+) out of", answer)
        series = re.search(r"-?\d+(?:, ?-?\d+)+", answer)
        if fraction:
            return int(fraction[1]) == int(gold)
        if series:
            return len(series[0].split(",")) == int(gold)
        if not numbers:
            return False
        value = float(numbers[-1])
        return math.isfinite(value) and round(value) == float(gold)
    if cid not in DECIMAL:
        raise ValueError(f"Unknown calculator ID {cid}")
    renal = re.search(rf"({NUMBER})\s*mL/min/1.73", answer)
    percentages = re.findall(rf"({NUMBER})%", answer)
    if renal:
        value = float(renal[1])
    elif percentages:
        value = float(percentages[-1]) / 100
    elif numbers:
        value = float(numbers[-1])
    else:
        return False
    return float(row["Lower Limit"]) <= value <= float(row["Upper Limit"])


def pilot(rows: list[Row]) -> list[Row]:
    def rank(row):
        return hashlib.sha256(f"medcalc-v1.2-pilot-1/{row['Row Number']}".encode()).digest()

    selected = []
    calculators, notes = set(), set()
    ordered = sorted(rows, key=rank)
    for category, quota in QUOTAS.items():
        for row in ordered:
            if (
                row["Category"] != category
                or row["Calculator ID"] in calculators
                or row["Note ID"] in notes
            ):
                continue
            selected.append(row)
            calculators.add(row["Calculator ID"])
            notes.add(row["Note ID"])
            quota -= 1
            if not quota:
                break
        if quota:
            raise ValueError(f"Insufficient distinct cases for {category}")
    return selected


OPS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "power": math.pow,
}


def calculate(operation: str, x: float, y: float) -> float:
    if operation not in OPS or any(
        type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)
    ):
        raise ValueError("Invalid operation or operand")
    result = OPS[operation](float(x), float(y))
    if not math.isfinite(result):
        raise ValueError("Nonfinite result")
    return result


def messages(row: Row, assisted: bool):
    instruction = (
        'Return only {"answer":"value"} in the requested units, omitting unit labels. '
        "Use M/D/YYYY for dates and (weeks, days) for gestational age. "
        "Use ordinary decimal notation for numbers."
    )
    if assisted:
        instruction += (
            " Before answering you may request up to eight calculations, one per turn, "
            'as {"operation":"add","x":2,"y":3}. Operations are add, subtract, '
            "multiply, divide and power (x raised to y)."
        )
    return [
        {"role": "system", "content": instruction},
        {
            "role": "user",
            "content": f"Patient note:\n{row['Patient Note']}\n\nQuestion:\n{row['Question']}",
        },
    ]


def unwrap(text):
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.I | re.S)
    return match[1] if match else text


def answer_case(row: Row, assisted: bool, complete) -> str:
    """complete receives only chat messages and returns one JSON response as text."""
    chat = messages(row, assisted)
    for turn in range(9):
        raw = complete(chat)
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                return ""
            if "answer" in obj:
                return obj["answer"] if isinstance(obj["answer"], str) else ""
            if not assisted or turn == 8:
                return ""
            result = calculate(**obj)
        except (ValueError, TypeError, ArithmeticError, RecursionError):
            return ""
        chat.extend(
            [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": json.dumps({"result": result})},
            ]
        )
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--prepare", action="store_true", help="Write local paired request files")
    args = parser.parse_args()
    rows = load(args.csv)
    cases = pilot(rows)
    passed = sum(correct(r, r["Ground Truth Answer"]) for r in rows)
    print(f"Reference round trips: {passed}/{len(rows)}")
    if passed != len(rows):
        raise ValueError("Reference mismatch")
    print("Pilot rows:", ",".join(r["Row Number"] for r in cases))
    for arm in ("direct", "assisted"):
        requests = [
            {"id": r["Row Number"], "messages": messages(r, arm == "assisted")} for r in cases
        ]
        chars = sum(len(m["content"]) for req in requests for m in req["messages"])
        print(f"{arm}: {len(requests)} requests, {chars} prompt characters")
        if args.prepare:
            path = Path("runs/medcalc") / f"{arm}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(req) + "\n" for req in requests), encoding="utf-8")


if __name__ == "__main__":
    main()
