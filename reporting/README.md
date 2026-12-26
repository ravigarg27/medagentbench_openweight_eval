# Rebuild the MedAgentBench report

From the repository root, use the project environment (Python 3.11 or newer, installed with `uv sync --locked --extra dev`). Once installed, these commands work offline.

```sh
.venv/bin/python -m reporting.generate
.venv/bin/python -m reporting.generate --check
.venv/bin/python -m pytest -q tests/test_report.py
```

The first command writes the marked results section in [README](../README.md), the entire [interactive article](../index.html) and the [research tables](../reports/medagentbench_tables.md). Open the HTML directly. Its charts, styles and scripts are embedded. External citations require connectivity.

The second command compares bytes and exits nonzero on drift or invalid input without writing files. The test suite runs the same check. Handwritten README text outside the markers is preserved. Missing or repeated markers stop generation. Edit the matching `.in` template for prose or layout and use `@@key@@` for values supplied by [generate.py](generate.py). Regenerate and review the diff together with the source edit.

## Public inputs and scope

[results.json](results.json) is the sole report dataset. It describes the retained runs of baseline `f3ba71d`. The generator validates the fixed roster, comparison membership, array sizes, bounds, score accounting, replay totals and paired counts before rendering. Changing study scope requires reviewing these checks and the study-specific narrative.

- Each run has ten strict and ten adjusted counts in task-family order, with 30 tasks per family. Strict uses historical grades, including the BF16 exception as a miss. The diagnostic pass stays separate. The [historical replay](../reports/medagentbench_historical_revalidation.md) explains the exception and length failures.
- Adjusted means the [audit](../reports/medagentbench_adjusted_revalidation.md) sensitivity result. Original adjusted minus timing withdrawals plus UTC credits gives the revised count. Format-only, route, note and UTC credits are disjoint. The article's internal `clin` key stores adjusted benchmark passes. It implies no clinician review.
- Failure counts follow payload, retrieval, order decision, limit, age and grader exception order. Only primary runs enter pooled totals. Historical retrieval evidence and write repairs retain their original denominators. The repair counts, missing-baseline count and retrieval examples come from the adjusted audit.
- Strict discordant counts come from matched task IDs. They support exact paired tests without storing individual outcomes. Wilson intervals describe task sampling. Recorded latency, token totals, historical rates and rounded cost estimates carry forward from the Phase 3 article at `27f01c3`. BF16 uses the same GPU estimate in both cost views.

## Evidence boundaries

Generation reads only the public JSON, templates and README. It needs no credentials, FHIR service, trajectory files or inference. The original revalidation reports remain independent records. Public tests compare all run totals with the adjusted audit. When the private ledger at `runs/adjusted-f3ba71d/cases.csv` exists, an additional read-only test checks 3,300 cases, family counts, cohort membership, failure labels, timing and field changes, repairs and paired counts. That test skips in a public checkout.

Keep case records, identifiers, answers, order bodies and FHIR bundles out of the dataset and templates. Use reviewed aggregate counts only. The commands neither refresh evidence nor publish results.
