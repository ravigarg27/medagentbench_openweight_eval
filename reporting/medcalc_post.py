"""Build the public MedCalc post entirely from aggregate data."""

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
POST = HERE.parent / "studies/medcalc-bench/index.html"
SNAPSHOT = HERE / "medcalc_results.json"


def render(data):
    audit = json.loads((HERE / "medcalc_errors.json").read_text())
    if len(data) != 7 or len({x["name"] for x in data}) != 7:
        raise ValueError("Review the article and series summary when changing the roster")
    for x in data:
        if (x["n"], x["a"]) != (1100, 100) or len(x["errors"]) != 55:
            raise ValueError("Incomplete results")
        if x["score"] != 1100 - sum(x["errors"].values()):
            raise ValueError("Incorrect direct total")
        if x["after"] - x["before"] != x["gained"] - x["lost"]:
            raise ValueError("Incorrect paired change")
    checks = audit["checks"]
    names = {"48": "PERC", "63": "Delta Gap", "66": "Albumin-corrected Delta Gap", "13": "Due date"}
    if set(audit["by_model"]) != {x["name"] for x in data}:
        raise ValueError("Audit roster differs")
    for cid, check in checks.items():
        counts = [model[cid] for model in audit["by_model"].values()]
        if check["agree"] != 20 or [sum(v) for v in zip(*counts, strict=True)] != [
            check["match"],
            check["miss"],
        ]:
            raise ValueError("Review reference and alternative counts")
    patterns = "\n".join(
        f"<tr><td>{name}</td><td>{checks[cid]['miss']}</td><td>{checks[cid]['match']}</td></tr>"
        for cid, name in names.items()
    )
    template = (HERE / "medcalc_post.html.in").read_text()
    pairs = "\n".join(
        f"<tr><td>{escape(x['name'])}</td><td>{x['before']}</td><td>{x['after']}</td>"
        f"<td>{x['used']}</td><td>{escape(x['change'])}</td></tr>"
        for x in sorted(data, key=lambda x: -x["score"])
    )
    template = template.replace("__PAIRS__", pairs).replace("__PATTERNS__", patterns)
    return template.replace(
        "__RESULTS__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Read local audited checkpoints")
    args = parser.parse_args()
    if args.refresh:
        from healthcare_ai_eval.medcalc import load
        from reporting.medcalc import aggregate

        completed = [x for x in aggregate(load()) if x["n"] == 1100 and x["a"] == 100]
        render(completed)
        SNAPSHOT.write_text(json.dumps(completed, indent=2, ensure_ascii=False) + "\n")
    POST.parent.mkdir(parents=True, exist_ok=True)
    POST.write_text(render(json.loads(SNAPSHOT.read_text())))
