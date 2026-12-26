"""Check public aggregates without exporting private trajectory data."""

import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "runs/adjusted-f3ba71d/cases.csv"


def report_rows():
    html = (ROOT / "index.html").read_text()
    data = html.split("const MODELS = [", 1)[1].split("];", 1)[0]
    for row in re.findall(r"\{([^{}]+)\}", data):
        yield json.loads("{" + re.sub(r"(\w+): ", r'"\1": ', row) + "}")


def test_public_report_totals():
    models = list(report_rows())
    assert len(models) == 11
    assert sum(m["strict"] for m in models) == 1914
    primary = [m for m in models if m["id"] not in {"neon", "medgemma2", "gemmaThink"}]
    assert sum(m["clin"] for m in primary) == 1999
    assert sum(m["fmt"] for m in primary) == 574
    assert [sum(m["dna"][i] for m in primary) for i in range(6)] == [141, 182, 63, 13, 2, 0]
    readme = (ROOT / "README.md").read_text()
    for m in models:
        assert sum(m["sCats"]) == m["strict"]
        assert sum(m["cCats"]) == m["clin"] == m["strict"] + m["fmt"] + m["spec"] + m["noteR4"]
        assert sum(m["dna"]) == m["real"] == 300 - m["clin"]
        line = next(line for line in readme.splitlines() if line.startswith(f"| {m['name']} |"))
        for field in ("strict", "clin"):
            assert f"{m[field]} · {m[field] / 3:.1f}%" in line


@pytest.mark.skipif(not LEDGER.exists(), reason="Local adjusted audit ledger unavailable")
def test_task_family_counts_against_ledger():
    with LEDGER.open() as source:
        cases = list(csv.DictReader(source))
    assert len({r["trace_id"] for r in cases}) == len(cases) == 3300
    for model in report_rows():
        key = model["id"]
        prefix = {
            "neon": "gemini",
            "gemmaThink": "gemma",
            "gemmaOff": "gemma",
            "medgemma2": "medgemma",
        }.get(key, key)
        rows = [
            r
            for r in cases
            if r["model"].startswith(prefix) and r["run"].endswith("think") == (key == "gemmaThink")
        ]
        for family in range(1, 11):
            group = [r for r in rows if int(r["family"]) == family]
            assert len(group) == 30
            for field, score in [("sCats", "strict"), ("cCats", "sensitivity")]:
                assert model[field][family - 1] == sum(int(r[score]) for r in group)
