"""Public builds are independent of the optional private audit cross-check."""

import csv
import json
import re
import shutil
from collections import Counter

import pytest

from reporting.generate import END, ROOT, START, generate, outputs

LEDGER = ROOT / "runs/adjusted-f3ba71d/cases.csv"
SOURCE = ROOT / "reporting/results.json"


def report_rows():
    html = (ROOT / "index.html").read_text()
    return json.loads(html.split("const MODELS = ", 1)[1].split(";", 1)[0])


def test_public_report_totals():
    assert generate(ROOT, check=True) == []
    models = report_rows()
    assert len(models) == 11
    assert sum(m["strict"] for m in models) == 1914
    assert {m["id"] for m in models if m["cohort"] == "comparison"} == {
        "neon",
        "medgemma2",
        "gemmaThink",
    }
    primary = [m for m in models if m["cohort"] == "primary"]
    assert sum(m["strict"] for m in primary) == 1398
    assert sum(m["clin"] for m in primary) == 1999
    assert sum(m["fmt"] for m in primary) == 574
    assert [sum(m["dna"][i] for m in primary) for i in range(6)] == [141, 182, 63, 13, 2, 0]
    readme = (ROOT / "README.md").read_text()
    tables = (ROOT / "reports/medagentbench_tables.md").read_text()
    overview, details = readme.split("<details>", 1)
    ranking = sorted(models, key=lambda m: -m["strict"])
    rows = [line for line in overview.splitlines() if line.startswith("| ")][1:]
    for row, model in zip(rows, ranking, strict=True):
        s, a = model["strict"], model["clin"]
        assert row == (
            f"| {model['name']} | {s} ({s / 3:.1f}%) | {a} ({a / 3:.1f}%) | "
            f"\\${model['cost0']:.2f} | {model['lat']}s |"
        )
    assert "Inkling alone passed 28 of them, and Gemini alone passed 29" in overview
    for m in models:
        assert sum(m["sCats"]) == m["strict"]
        assert sum(m["cCats"]) == m["clin"] == m["strict"] + m["fmt"] + m["spec"] + m["noteR4"]
        assert sum(m["dna"]) == m["real"] == 300 - m["clin"]
        line = next(line for line in details.splitlines() if line.startswith(f"| {m['name']} |"))
        for field in ("strict", "clin"):
            assert f"{m[field]} · {m[field] / 3:.1f}% ({m[field + 'Ci']})" in line
        assert tables.count(f"| {m['name']} |") == 3
    assert "170 · 56.7% (51.0% to 62.2%)" in readme
    assert "171 strict and 232 adjusted" in tables
    assert "114/399" in tables
    for content in outputs(ROOT).values():
        assert not re.search(r"@@|S\d{7}|trace_id|4[- ]?bit|fhir\.json", content, re.I)


@pytest.fixture
def public_copy(tmp_path):
    source = tmp_path / "reporting"
    source.mkdir()
    for path in [SOURCE, *SOURCE.parent.glob("*.in")]:
        shutil.copy(path, source)
    (tmp_path / "README.md").write_text(f"intro\n{START}\nstale\n{END}\nlocal notes\n")
    return tmp_path


def test_drift_is_read_only_and_generation_is_idempotent(public_copy):
    root = public_copy
    expected = ["README.md", "index.html", "reports/medagentbench_tables.md"]
    assert generate(root, check=True) == expected
    assert not (root / "index.html").exists()
    assert generate(root, check=False) == expected
    assert generate(root, check=False) == []
    assert (root / "README.md").read_text().endswith("local notes\n")
    for name in expected:
        path = root / name
        stale = path.read_bytes().replace(b"Gemini", b"changed", 1)
        path.write_bytes(stale)
        assert generate(root, check=True) == [name]
        assert path.read_bytes() == stale
        assert generate(root, check=False) == [name]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("strict", [31] * 10),
        ("adjusted", [0] * 10),
        ("failures", [0] * 6),
        ("route", -1),
        ("cohort", "primary"),
        ("format_only", 61),
        ("name", "other"),
        ("trace_id", "private"),
        ("cost80", 1.01),
        ("lat", False),
    ],
)
def test_invalid_input_fails_before_writing(public_copy, field, value):
    data = json.loads(SOURCE.read_text())
    data["models"]["medgemma2"][field] = value
    (public_copy / "reporting/results.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        generate(public_copy, check=False)
    assert "stale" in (public_copy / "README.md").read_text()


def test_missing_marker_fails_closed(public_copy):
    (public_copy / "README.md").write_text("handwritten")
    with pytest.raises(ValueError, match="marked"):
        generate(public_copy, check=False)


@pytest.mark.skipif(not LEDGER.exists(), reason="Local adjusted audit ledger unavailable")
def test_aggregates_against_ledger():
    with LEDGER.open() as source:
        cases = list(csv.DictReader(source))
    assert len({r["trace_id"] for r in cases}) == len(cases) == 3300
    data = json.loads(SOURCE.read_text())
    tags = [
        "fhir_tool_schema_error",
        "incomplete_chart_retrieval",
        "safety_or_critical_omission",
        "looping_or_premature_stop",
        "clinical_knowledge_gap",
        "review",
    ]
    passed = {}
    for model in report_rows():
        key = model["id"]
        run = {"gemmaThink": "phase2-mab-think", "medgemma2": "phase2-mab-modal-bf16"}.get(
            key, "phase2-mab"
        )
        prefix = {
            "neon": "gemini",
            "gemmaThink": "gemma",
            "gemmaOff": "gemma",
            "medgemma2": "medgemma",
        }.get(key, key)
        rows = [r for r in cases if r["model"].startswith(prefix + "-") and r["run"] == run]
        passed[key] = {r["task"] for r in rows if r["strict"] == "1"}
        assert len({r["task"] for r in rows}) == len(rows) == 300
        assert all(int(r["primary"]) == (model["cohort"] == "primary") for r in rows)
        for family in range(1, 11):
            group = [r for r in rows if int(r["family"]) == family]
            assert len(group) == 30
            for field, score in [("sCats", "strict"), ("cCats", "sensitivity")]:
                assert model[field][family - 1] == sum(int(r[score]) for r in group)
        misses = Counter(r["sensitivity_tag"] for r in rows if r["sensitivity"] == "0")
        assert model["dna"] == [misses[tag] for tag in tags]
        audit = data["models"][key]
        for change in ("route", "note"):
            assert audit[change] == sum(
                r["field_change"] == change and r["sensitivity"] == "1" for r in rows
            )
        assert audit["withdrawn"] == sum(
            int(r["adjusted"]) - int(r["timing_checked"]) for r in rows
        )
        assert audit["utc"] == sum(int(r["utc_only"]) for r in rows)
    repaired = [r for r in cases if r["primary"] == "1" and r["raw_repair"] == "1"]
    assert len(repaired) == data["prefix"] + data["unwrap"]
    assert sum(r["order_repair"] == "prefix" for r in repaired) == data["prefix"]
    for left, right, field in [
        ("neon", "inkling", "discordant_inkling"),
        ("neon", "kimi", "discordant_kimi"),
        ("gemmaOff", "gemmaThink", "discordant_gemma"),
    ]:
        assert len(passed[left] ^ passed[right]) == data[field]


def test_frozen_scores_match_adjusted_audit():
    audit = (ROOT / "reports/medagentbench_adjusted_revalidation.md").read_text()
    aliases = {
        "medgemma2": "MedGemma 2 BF16",
        "gemmaThink": "Gemma 4, thinking on",
        "gemmaOff": "Gemma 4, thinking off",
    }
    for key, run in json.loads(SOURCE.read_text())["models"].items():
        name = aliases.get(key, run["name"])
        revised = sum(run["adjusted"])
        timing = revised - run["utc"]
        original = timing + run["withdrawn"]
        assert f"| {name} | {sum(run['strict'])} | {original} | {timing} | {revised} |" in audit


def test_duplicate_model_rejected(public_copy):
    path = public_copy / "reporting/results.json"
    path.write_text(path.read_text().replace('"neon":', '"neon": {}, "neon":'))
    with pytest.raises(ValueError, match="Duplicate"):
        outputs(public_copy)
