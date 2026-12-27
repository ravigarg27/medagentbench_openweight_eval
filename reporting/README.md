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
- Strict discordant counts come from matched task IDs. They support exact paired tests without storing individual outcomes. Wilson intervals describe task sampling. The generator recomputes both list-cost scenarios from frozen rates per million tokens and checks the recorded estimates to the cent. The cache scenario prices 80% of input at the cached rate. Output includes reasoning tokens, which are counted once. BF16 uses the historical $0.99 compute estimate in both views. These estimates do not verify provider invoices.

## Evidence boundaries

Generation reads only the public JSON, templates and README. It needs no credentials, FHIR service, trajectory files or inference. The original revalidation reports remain independent records. Public tests compare all run totals with the adjusted audit. When the private ledger at `runs/adjusted-f3ba71d/cases.csv` exists, an additional read-only test checks 3,300 cases, family counts, cohort membership, failure labels, timing and field changes, repairs and paired counts. That test skips in a public checkout.

Keep case records, identifiers, answers, order bodies and FHIR bundles out of the dataset and templates. Use reviewed aggregate counts only. The commands neither refresh evidence nor publish results.

## Validation before publishing

Stage the intended files and run these commands from the repository root.

```sh
.venv/bin/python reporting/check_publication.py
.venv/bin/python -m reporting.generate --check
.venv/bin/ruff check src tests reporting infra
.venv/bin/python -m pytest -q -rs
```

The first command reads the Git index. It flags private directories, common credential patterns, raw export formats and selected record markers without printing matched contents. Python fixtures contain synthetic cases, so record pattern checks exclude Python source. Review staged changes manually as well. GitHub Actions repeats these checks after a push and on pull requests. A failed workflow cannot retract a push or prevent a separate Pages deployment.

Public tests compare Wilson intervals and two-sided exact McNemar tests with SciPy. The three paired comparisons are exploratory and unadjusted for multiple testing. Intervals describe individual task proportions and do not measure variation across repeated generations. When the private baseline is present, tests also match strict grades by task and reconcile per-turn tokens and latency with all 11 published runs. Private tests skip on GitHub.

## Healthcare AI studies

The [series index](https://ravigarg27.github.io/medagentbench_openweight_eval/studies/)
lists posts newest first. Keep the original MedAgentBench page at the repository
root. Give each new study a permanent directory under `studies/` with its own
`index.html`, link back to the series, and add an entry to `studies/index.html`.
Use relative links so GitHub Pages can serve the project under its repository path.

Rebuild the [MedCalc-Bench article](https://ravigarg27.github.io/medagentbench_openweight_eval/studies/medcalc-bench/)
offline with `.venv/bin/python -m reporting.medcalc_post`. The public inputs are
`medcalc_results.json`, `medcalc_errors.json`, `medcalc_post.html.in` and `studies/series.css`.
The page uses only aggregate results. The private checkpoints are needed only
for the [full audit and data refresh](../reports/medcalc-error-analysis.md).

Before adding Inkling, finish both arms, update the roster in `medcalc_errors.py`, rerun both audits and review the sample
size, paired tests, claims, index summary and roster validation. Then regenerate
the snapshot with `--refresh`. Never fill a missing run with zero scores.
