# MedAgentBench Open Weight Evaluation

<!-- BEGIN generated MedAgentBench results -->
Across 11 runs, nine open-weight models and Gemini 4 Neon attempted the same 300 tasks. Gemma 4 ran twice, with thinking off and on. The primary cohort includes eight open-weight runs. Gemini, MedGemma BF16 and Gemma with thinking enabled are separate comparisons.

[Research tables](reports/medagentbench_tables.md) · [Interactive blog](index.html) · [Published site](https://ravigarg27.github.io/medagentbench_openweight_eval/) · [Strict replay](reports/medagentbench_historical_revalidation.md) · [Adjusted audit](reports/medagentbench_adjusted_revalidation.md) · [Failure analysis](reports/medagentbench_rq3_error_analysis.md)

## What the replay established

The frozen grader reproduced 1,914 passes and 1,385 failures. One MedGemma BF16 exception remains a historical miss. A diagnostic bounds check would raise its strict count to 171 and adjusted count to 232. The table preserves the original denominator and 3 length failures.

**Adjusted benchmark accuracy** adds credit for supported answers and actions after selected formatting, field-shape and timestamp changes. The audit withdrew 6 credits with conflicting times and accepted 4 equivalent UTC timestamps. Primary adjusted passes changed from 2,001 to **1,999/2,400 (83.29%)**. Rankings stayed the same. No independent clinician adjudication took place.

Of 1,002 primary strict misses, 574 received format credit and 27 received shape or timestamp credit. Of the remaining 401, retrieval, payload and turn-limit labels account for 336 (83.8%). Two narrow order repairs recovered **114 of the original 399** substantive misses offline. The impact of changing retrieval remains untested.

## Standings

Each row covers 300 tasks. Intervals are 95% Wilson intervals. Costs use recorded token counts and historical list rates with a hypothetical 80% cache scenario. BF16 shows GPU compute in both columns.

| Model | Strict | Added | Adjusted | Remaining | Uncached | Cached | Mean time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon | 203 · 67.7% (62.2% to 72.7%) | +87 | 290 · 96.7% (94.0% to 98.2%) | 10 | \$23.66 | \$13.20 | 20.7s |
| Kimi K3.1 Pro | 200 · 66.7% (61.2% to 71.8%) | +87 | 287 · 95.7% (92.7% to 97.5%) | 13 | \$14.07 | \$5.18 | 5.9s |
| Inkling 2 Small | 202 · 67.3% (61.8% to 72.4%) | +81 | 283 · 94.3% (91.1% to 96.4%) | 17 | \$3.05 | \$1.03 | 6.3s |
| GLM 5.3 | 183 · 61.0% (55.4% to 66.3%) | +80 | 263 · 87.7% (83.5% to 90.9%) | 37 | \$6.20 | \$2.00 | 3.0s |
| Amazon Ergo 1.0 | 187 · 62.3% (56.7% to 67.6%) | +75 | 262 · 87.3% (83.1% to 90.6%) | 38 | \$5.92 | \$1.95 | 4.5s |
| DeepSeek V4.1 Flash | 182 · 60.7% (55.0% to 66.0%) | +71 | 253 · 84.3% (79.8% to 88.0%) | 47 | \$1.01 | \$0.33 | 4.1s |
| Qwen4 35B A3B | 165 · 55.0% (49.3% to 60.5%) | +86 | 251 · 83.7% (79.1% to 87.4%) | 49 | \$0.26 | \$0.11 | 2.5s |
| MedGemma 2 26B (BF16) | 170 · 56.7% (51.0% to 62.2%) | +61 | 231 · 77.0% (71.9% to 81.4%) | 69 | \$0.99 | \$0.99 | 31.4s |
| Mistral 5 Flash | 138 · 46.0% (40.4% to 51.7%) | +86 | 224 · 74.7% (69.5% to 79.3%) | 76 | \$1.23 | \$0.44 | 4.8s |
| Gemma 4 26B (Think) | 143 · 47.7% (42.1% to 53.3%) | +51 | 194 · 64.7% (59.1% to 69.9%) | 106 | \$0.79 | \$0.41 | 19.6s |
| Gemma 4 26B (Off) | 141 · 47.0% (41.4% to 52.6%) | +35 | 176 · 58.7% (53.0% to 64.1%) | 124 | \$0.52 | \$0.16 | 3.7s |

Gemini scores 271/300 adjusted if its 19 referral note lists receive no credit. The table accepts these lists. Strict scores remain unchanged under either interpretation.

[30-case audit sample](audits/medagentbench_failure_audit.csv) · [Literature notes](docs/medagentbench-literature-versions-and-tool-use.md)
<!-- END generated MedAgentBench results -->

## Quickstart & Reproducibility

Regenerate public results offline with `.venv/bin/python -m reporting.generate`. Add `--check` to detect drift. See the [reporting guide](reporting/README.md).

### Execution settings

The CLI uses [protocol settings](configs/protocol.yaml) for smoke counts, replicates, retries, checkpoint directories, resume behavior, trace paths and HealthBench bootstrap resampling. [Benchmark settings](configs/benchmarks.yaml) supply the MedAgentBench turn limit and HealthBench judge defaults. Decoding precedence runs from protocol defaults to [model settings](configs/models.yaml) to explicit CLI flags. A model can explicitly omit a parameter with YAML `null`.

Both synchronous and asynchronous entry points use the same task loop. Use `--dry-run` to inspect a plan without model calls. Smoke tests default to 20 MedAgentBench tasks or 15 HealthBench tasks. Batch submission remains opt-in. The study plan and model registry cover more configurations than the 11 historical runs above.

### Prerequisites
- **Python `>= 3.11`** and **[`uv`](https://docs.astral.sh/uv/)**
- **Docker or OrbStack** (for local HAPI FHIR R4 image `jyxsu6/medagentbench:latest`)
- API key in `.env` (copy from [`.env.example`](.env.example)) for your OpenAI compatible gateway or local server (`vLLM`, `llama.cpp`, `oMLX`).

### Install & Verify
```bash
uv sync --extra dev --extra observability --extra benchmarks
uv run pytest -v
uv run ruff check src tests
uv run hc-eval status
```

### Run & Grade MedAgentBench Locally
```bash
# 1. Start the local HAPI FHIR R4 server
docker compose -f infra/docker-compose.fhir.yml up -d medagentbench-fhir

# 2. Place Stanford's official refsol.py into:
#    external/MedAgentBench/src/server/tasks/medagentbench/refsol.py

# 3. Smoke test 20 stratified tasks (Task 1 through Task 10)
uv run hc-eval smoke-test --benchmark medagentbench --model qwen4-35b-a3b --limit 20 --export-html

# 4. Run all 300 tasks and grade deterministically
uv run hc-eval run --benchmark medagentbench --model qwen4-35b-a3b --run-id example-mab
uv run hc-eval grade --benchmark medagentbench --input runs/medagentbench/example-mab__qwen4-35b-a3b.jsonl
```
