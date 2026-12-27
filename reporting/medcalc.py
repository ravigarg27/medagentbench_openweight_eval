"""Generate the offline MedCalc article from audited, local checkpoints."""

import json
from pathlib import Path

from healthcare_ai_eval.medcalc import load
from healthcare_ai_eval.medcalc_report import MODELS, cohort, interval, report, transitions
from healthcare_ai_eval.medcalc_study import CAPS, ROOT, jobs, read


def accounting():
    latest = {x["id"]: x for x in read(ROOT / "ledger.jsonl")}
    lines = [
        "## Gateway accounting",
        "",
        "All attempts, including pilots and routes outside the final cohort. "
        "Open reserves bound unresolved requests and include rejected requests. "
        "The gateway may discount usage. GPU calls carry zero gateway dollars.",
        "",
        "| Bucket | Settled USD | Unresolved reserve USD | Ceiling USD |",
        "|---|---:|---:|---:|",
    ]
    for bucket, cap in CAPS.items():
        xs = [x for x in latest.values() if x["bucket"] == bucket]
        settled = sum(x["usd"] for x in xs if x.get("settled"))
        reserved = sum(x["usd"] for x in xs if not x.get("settled"))
        if settled + reserved > cap:
            raise ValueError(f"Cap exceeded for {bucket}")
        lines.append(f"| {bucket} | {settled:.5f} | {reserved:.5f} | {cap} |")
    return "\n".join(lines)


def modal_cost():
    path = ROOT / "billing.json"
    if not path.exists():
        return "Modal billing export unavailable."
    apps = {
        json.loads(p.read_text())["app"]: MODELS[p.name.removesuffix("-restart.json")]
        for p in ROOT.glob("*-restart.json")
    }
    totals = dict.fromkeys(apps.values(), 0.0)
    for x in json.loads(path.read_text()):
        if x["interval_start"] < "2026-12-26T15:00:00":
            continue
        name = apps.get(x["object_id"])
        if x["description"] == "healthcare-eval-medgemma2":
            name = "MedGemma 2 BF16"
        if name:
            totals[name] += float(x["cost"])
    med = totals["MedGemma 2 BF16"]
    shared = sum(totals.values()) - med
    lines = [
        "## Modal accounting",
        "",
        "Workspace hourly export, USD before credits. Includes startup, pilots, "
        "diagnostics, interrupted attempts and idle time. Excludes Phase 2 deployments. "
        "MedGemma includes all activity under its app name since 15 UTC on December 26, "
        "including the serving audit. Billing can lag shutdown.",
        "",
    ]
    lines.extend(f"- {k} ${v:.4f}" for k, v in sorted(totals.items()))
    lines.extend(
        [
            f"- Gemma and Qwen combined ${shared:.4f} of $15",
            f"- All three ${shared + med:.4f} of $30",
        ]
    )
    return "\n".join(lines)


def aggregate(rows):
    plans = {phase: jobs(rows, phase) for phase in ("direct", "ablation")}
    data = []
    for model, name in MODELS.items():
        arms = cohort(model, plans)
        direct, assisted = arms["direct"], arms["ablation"]
        item = dict(name=name, n=len(direct), a=len(assisted))
        data.append(item)
        if len(direct) != len(rows):
            continue
        results = [(r, direct[r["Row Number"] + "-direct"]) for r in rows]
        item.update(
            score=sum(x["correct"] for _, x in results),
            ci=interval([(r, x["correct"]) for r, x in results]),
            errors={},
        )
        for r, x in results:
            calc = r["Calculator Name"]
            item["errors"][calc] = item["errors"].get(calc, 0) + int(not x["correct"])
        if len(assisted) != 100:
            continue
        cases = [r for r, _ in plans["ablation"]]
        pairs = [
            (direct[r["Row Number"] + "-direct"], assisted[r["Row Number"] + "-assisted"])
            for r in cases
        ]
        if all("strict" in d for d, _ in pairs):
            item["strict"] = [sum(x["strict"] for x in arm) for arm in zip(*pairs, strict=True)]
            item["strict_full"] = sum(x["strict"] for _, x in results)
        item.update(
            transitions(pairs),
            before=sum(d["correct"] for d, _ in pairs),
            after=sum(a["correct"] for _, a in pairs),
            change=interval(
                [(r, a["correct"] - d["correct"]) for r, (d, a) in zip(cases, pairs, strict=True)],
                " pp",
            ),
        )
    return data


def main():
    rows = load()
    out = Path("reports")
    (out / "medcalc-phase-3.md").write_text(
        report(rows, MODELS) + "\n" + accounting() + "\n\n" + modal_cost() + "\n"
    )


if __name__ == "__main__":
    main()
