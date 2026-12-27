# Phase 3 · MedCalc-Bench

## Source and scope

The public [NCBI dataset card](https://huggingface.co/datasets/ncbi/MedCalc-Bench/blob/83a1a56d6b53f8d4c0e03f0ba9699becf524a595/README.md)
identifies v1.2, CC BY-SA 4.0, 10,543 training examples and 1,100 test examples.
Attribute the creators (Khandekar et al., [MedCalc-Bench](https://github.com/ncbi-nlp/MedCalc-Bench/tree/20b10f9d66a8c3b0356ae3138533f5ec91666b6a)),
link the [license](https://creativecommons.org/licenses/by-sa/4.0/), mark changes and
apply share-alike terms to shared adaptations. This study keeps all examples local except
for the note and question sent to the configured inference endpoint. No training split
or newer MedCalc-Bench Verified examples enter the study.

The [original tag](https://github.com/ncbi-nlp/MedCalc-Bench/blob/version-1.0/dataset/test_data.csv)
contains 1,047 test records. Both subsequent tags have 1,100. The current
[GitHub test file](https://github.com/ncbi-nlp/MedCalc-Bench/blob/20b10f9d66a8c3b0356ae3138533f5ec91666b6a/datasets/test_data.csv)
matches the pinned Hub bytes, unlike the historical version-1.2 tag. Compare scores only
on matched revisions and protocols. No conclusions about clinical safety follow from this test.

## Reproduction

Run from the checkout root. Only the initial download and dependency installation require
connectivity. The loader checks the complete file digest before reading any records.

```sh
uv sync --frozen --extra dev
mkdir -p data/medcalc
curl -fsSL https://huggingface.co/datasets/ncbi/MedCalc-Bench/resolve/83a1a56d6b53f8d4c0e03f0ba9699becf524a595/test_data_11_18_final.csv -o data/medcalc/test.csv
.venv/bin/python -m healthcare_ai_eval.medcalc --prepare
.venv/bin/python -m pytest -q tests/test_medcalc.py
.venv/bin/python -m healthcare_ai_eval.medcalc_study
.venv/bin/python -m reporting.medcalc
.venv/bin/python -m reporting.medcalc_review
.venv/bin/python -m healthcare_ai_eval.medgemma_full > reports/medgemma-full.md
```

The plan prints uncached US dollar estimates per enabled model for pilot, direct and
assisted follow-up. It assumes four characters per token plus 100 tokens of overhead,
1,024 output tokens per call and three calls per assisted case. The nine API routes
total approximately $3.26, $34.96 and $9.71 before discounts. The tenth route uses
a single self-hosted MedGemma GPU. GPU cost depends on container runtime, including
startup and idle time. The study reserves $5 per GPU invocation and another $5 for the
initial readiness probe. Authorized ceilings are $5 pilot, $45 direct, $10 ablation,
$10 retries and $30 GPU. Keep the ledger across restarts. Failed requests retain
their reservations. Never count reservations as actual charges.

For authorized live work, add `--execute MODEL_ID --phase pilot --env ENV_PATH` to
the study command. Review coverage, truncations, usage and scoring before invoking
`--phase direct` or `--phase ablation`. Repeating a phase resumes missing keys.
Keep raw answers, request files, costs and any diagnostics under ignored runs/medcalc.
The report recomputes every verdict and rejects duplicate or unexpected keys.

## Methods for the series and paper

The revised cohort covers DeepSeek, Ergo, GLM, Kimi, Inkling, Qwen, Gemma and
MedGemma. Mistral and Muse are deferred. The original ten-route cost plan above
is retained for provenance. The gateway requests zero retention and uses the
configured decoding settings with 2,048 completion tokens per turn. Qwen and Gemma
moved to the Phase 2 BF16 Modal deployments after the Phase 2 runs finished. Both
share a $15 sublimit within the $30 GPU ceiling. Each deployment permits one GPU.
For both arms, the three GPU routes use thinking, 16,384 completion tokens per
turn, temperature 1, top-p 0.95 and seed 553. Qwen uses high reasoning effort,
top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Both Google
models use top-k 64. The GPU runs use the same hashed order for direct cases,
including the first 100 once. MedGemma reads only the google-full checkpoint.
The 167 greedy responses and all pilots are excluded from primary estimates.

Each independent chat received only the
original patient note and question plus output instructions. No examples, calculator
IDs, extracted entities, solutions, limits, prior responses from other cases or grades
were provided. Calculator availability was the sole intervention. Assisted models could
request up to eight binary operations on self-selected operands. No clinical formula
or reference-derived arguments were supplied. A response without a tool call remains
in the assisted arm. Report actual uptake separately.

The paired pilot selected 25 distinct calculators across lab tests (8), physical (5),
risk (5), dates (3), severity (2), diagnosis (1) and dosage (1). Rank rows by SHA-256
of `medcalc-v1.2-pilot-1/ROW` and greedily enforce the code's category order and
distinct note IDs. The direct primary run independently evaluates all 1,100 rows.
For the paired secondary analysis, rank by `ablation-1/ROW` and take 34, 22, 22, 5,
7, 6 and 4 respectively in the same category listing, excluding pilot note text and
duplicate texts. Compare with the same rows in the primary run. Pilot observations
are excluded from estimates. Exact text identifies 1,073 notes. Numeric note IDs
are reused for unrelated cases. The 5,000-replicate percentile bootstrap (seed 553)
resamples exact notes, preserving pairs. Intervals describe case mix uncertainty only.
Report row accuracy, paired percentage-point changes, errors per calculator, tool
uptake, case latency and API spend. Missing transport responses are coverage gaps.
Invalid returned answers count as errors. Public training contamination is unknown.

## Grading

Follow upstream [extraction](https://github.com/ncbi-nlp/MedCalc-Bench/blob/20b10f9d66a8c3b0356ae3138533f5ec91666b6a/evaluation/run.py#L52-L147)
and [correctness](https://github.com/ncbi-nlp/MedCalc-Bench/blob/20b10f9d66a8c3b0356ae3138533f5ec91666b6a/evaluation/evaluate.py)
by calculator ID. Dates 13/68 compare calendar days and 69 compares weeks and days.
Integer scores round to nearest, ties to even. Decimal scores use inclusive stored
limits, generally ±5%, without recomputing rounded endpoints. IDs 24 and 49 use
decimal bounds despite integer metadata. Percent signs immediately after numbers
divide by 100. The renal mL/min/1.73 pattern protects the preceding value. Other
unit suffixes receive no dimensional validation or conversion. A numerically correct
answer with a wrong label can pass. This is a benchmark limitation.

We require a JSON object with a string answer and reject executable str(...) expressions.
Upstream also attempts recovery from malformed text and evaluates expressions. We
avoid execution of generated text. These parsing differences limit direct comparison.
The 1,100 reference round trips and 6,260 upstream comparisons (references, stored
endpoints, ±0.01 outside, renal and percent examples, half-integer ties and out-of
scores) check implementation agreement, not medical validity.

## Audit details

To reproduce the optional differential test, place a checkout of
[the authors' repository](https://github.com/ncbi-nlp/MedCalc-Bench) under the ignored
`external/MedCalc-Bench` directory, including commit
`20b10f9d66a8c3b0356ae3138533f5ec91666b6a`. The test loads only the two functions
from that revision and passes pinned references and synthetic probes to them.
The live grader never invokes upstream Python on model answers.

[Modal's list rates](https://modal.com/pricing) put the A100 80 GB GPU at $0.000747
per second, about $2.69 per hour before CPU, memory and credits. Report the elapsed
GPU estimate separately from API charges. Gateway costs use the usage field when
available and configured token prices otherwise. Concurrent request wall latency
includes tool follow-ups and queueing. It is not an isolated throughput test.
A successful tool request followed by an interrupted chat can consume tokens without
yielding a scored case. The ledger retains those charges.

For GPU primary and assisted runs the parser first removes an outer Markdown
code fence. Gateway runs retain strict parsing. Strict GPU sensitivity estimates
replay the saved visible messages, stopping at the first invalid message. This
does not simulate alternative generations after a rejected request. A valid
tool operation requires a subsequent model call to count as uptake. On older
gateway runs there are no visible messages for retrospective fence removal.
The strict string-answer requirement is part of this experiment. Empty/invalid counts
include unparseable JSON, non-string answers, bad tool requests and empty generations.
Truncation is a separate overlapping flag. The saved local record contains the extracted
answer and finish reason, without raw hidden reasoning. It cannot distinguish every
malformed response subtype retrospectively. Tool uptake counts cases with a second
model call after a successful calculation. Malformed tool requests do not qualify.


## Local rebuild and accounting

Run the reproduction commands with the existing ignored checkpoints to regenerate
the aggregate Markdown tables and quality review. To refresh the public article after reviewing the completed roster, run `.venv/bin/python -m reporting.medcalc_post --refresh`. The public CSV alone
cannot recreate sampled generations. The generator reads the latest event for
each gateway request ID. It keeps settled costs separate from maximum unresolved
reservations and includes all phases in the budget audit. Repeated API runs share
the phase lock. Never start a second worker pool for the same arm and model.

For the December 26 run the ignored restart files map Modal app IDs to model names
and record fixed stop times. The original runtime files are untouched. The restart
supervisors reserved 1,800 seconds on H200 for Qwen, 8,400 seconds on A100 for
Gemma and 10,300 seconds on A100 for MedGemma, with a 90-second drain period
included. The earlier hourly billing export showed $2.80 for Qwen and Gemma
combined and $3.36 for MedGemma. At conservative rates of $5.70/h for H200 and
$3.40/h for A100 including overhead, these allocations fit both limits. Refresh
the local billing snapshot after shutdown with the Modal CLI in the authenticated
environment. Use UTC hours and an exclusive end after the last billable hour.

```sh
modal billing report --start 2026-12-26 --end 2026-12-28 -r h --json > runs/medcalc/billing.json
.venv/bin/python -m reporting.medcalc
```

The cost report excludes pre-study MedGemma hours and earlier Phase 2 app IDs.
It includes the MedGemma serving audit. Credits can reduce the invoice.
