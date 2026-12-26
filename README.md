# How do open-weight models perform on MedAgentBench?

<!-- BEGIN generated MedAgentBench results -->
**Inkling 2 Small passed 202 of 300 tasks, one fewer than Gemini 4 Neon.** At historical list prices, the same 300 tasks cost an estimated \$3.05 for Inkling and \$23.66 for Gemini. Kimi K3.1 Pro was close behind with 200 passes.

The totals hide an important difference. **The grader gave Inkling and Gemini different verdicts on 57 tasks.** Inkling alone passed 28 of them, and Gemini alone passed 29. On orthopedic referrals, for example, Inkling passed 30 of 30 and Gemini passed 11. Accepting Gemini’s referral notes as lists closed that gap.

[**Explore the interactive report →**](https://ravigarg27.github.io/medagentbench_openweight_eval/) · [Results by task](reports/medagentbench_tables.md#task-families) · [Failure analysis](reports/medagentbench_rq3_error_analysis.md)

## What we tested

We compared nine open-weight models with Gemini 4 Neon on [Stanford’s MedAgentBench](https://github.com/stanfordmlgroup/MedAgentBench). Each model worked through the same 300 tasks in a simulated hospital record system. Tasks ranged from finding a patient’s latest glucose reading to deciding whether to order a follow-up test. Models had up to eight turns to query records, submit simulated orders and return an answer.

We ran Gemma 4 twice, with thinking off and on, for **11 runs and 3,300 trajectories** in total.

## Main findings

- **The scoring rules mattered.** Across eight primary open-weight runs, models passed 1,398 of 2,400 tasks (58.25%) under the official grader. After allowing equivalent answer formats, order fields and timestamps, the score rose to 1,999 of 2,400 (83.29%). Answer formatting alone accounted for 574 of 1,002 strict misses (57.3%).
- **Qwen4 had the lowest estimated API cost.** At \$0.26 for all 300 tasks, it passed 165 under strict grading and 251 after adjustment. Inkling passed 37 more tasks under strict grading for \$2.79 more.
- **Thinking added time with little change in strict passes.** Gemma 4 went from 141 to 143 strict passes as mean time rose from 3.7 to 19.6 seconds per task. Its adjusted score improved more, from 58.7% to 64.7%.
- **MedGemma 2 BF16 outscored both Gemma 4 runs** with 170 strict passes and 231 adjusted passes. The runs also differed in serving configuration, so this comparison cannot isolate the effect of medical training.

## Standings

Sorted by **strict passes** under Stanford’s grader. **Adjusted** adds credit when the recorded answer and action satisfy the benchmark after specific changes to formatting, order fields or timestamp representation. Both scores measure benchmark performance. No clinician independently assessed the trajectories.

| Model | Strict / 300 | Adjusted / 300 | Cost per 300 | Mean time per task |
|---|---:|---:|---:|---:|
| Gemini 4 Neon | 203 (67.7%) | 290 (96.7%) | \$23.66 | 20.7s |
| Inkling 2 Small | 202 (67.3%) | 283 (94.3%) | \$3.05 | 6.3s |
| Kimi K3.1 Pro | 200 (66.7%) | 287 (95.7%) | \$14.07 | 5.9s |
| Amazon Ergo 1.0 | 187 (62.3%) | 262 (87.3%) | \$5.92 | 4.5s |
| GLM 5.3 | 183 (61.0%) | 263 (87.7%) | \$6.20 | 3.0s |
| DeepSeek V4.1 Flash | 182 (60.7%) | 253 (84.3%) | \$1.01 | 4.1s |
| MedGemma 2 26B (BF16) | 170 (56.7%) | 231 (77.0%) | \$0.99 | 31.4s |
| Qwen4 35B A3B | 165 (55.0%) | 251 (83.7%) | \$0.26 | 2.5s |
| Gemma 4 26B (Think) | 143 (47.7%) | 194 (64.7%) | \$0.79 | 19.6s |
| Gemma 4 26B (Off) | 141 (47.0%) | 176 (58.7%) | \$0.52 | 3.7s |
| Mistral 5 Flash | 138 (46.0%) | 224 (74.7%) | \$1.23 | 4.8s |

API estimates use recorded tokens and uncached list prices. MedGemma’s figure covers GPU compute only. The [paired tests](reports/medagentbench_tables.md#paired-strict-comparisons) do not establish that the leading models are equivalent.

<details>
<summary>95% Wilson intervals, additional passes and estimated costs with 80% input caching</summary>

Each interval describes one run across 300 tasks. It does not capture variation across repeated runs. The cache scenario discounts 80% of input tokens and leaves output prices unchanged.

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

</details>

## Where the agents struggled

The eight primary runs exclude Gemini, MedGemma BF16 and Gemma with thinking enabled. After adjustment, **401 tasks still failed** in those runs.

| What went wrong | Cases |
|---|---:|
| The agent missed a record or selected the wrong value | 182 |
| The submitted order had incorrect fields or structure | 141 |
| The agent omitted an order or placed an extra one | 63 |
| The agent ran out of turns | 13 |
| The agent calculated the wrong age | 2 |

Of the 63 order decisions, 57 involved the same ambiguity. When a patient had no prior HbA1c result, the prompt specified how to report the missing value. The grader also expected a new order.

**How much could software fix?** We replayed saved orders after adding a missing `Patient/` prefix to matching identifiers or removing brackets around a single order. Those two edits recovered **114 of 399 misses (28.6%)** in the original analysis. The revised analysis above uses 401 misses after timing checks. Testing better chart retrieval requires new runs because a different search result can change the agent’s next action.

## How to interpret the scores

A model can report the right lab value with units and fail a grader expecting just a number. Adjusted scoring checks the value against the reference and keeps the recorded order history. It cannot establish that a model is safe for patient care.

The treatment of referral notes matters for the adjusted ranking. Gemini scored **96.7%** when we accepted 19 notes supplied as lists. Requiring the single object shown in the prompt lowers its adjusted score to **90.3%**, below Kimi and Inkling. Its strict score stays at 67.7%.

[Scoring rules and sensitivity analysis](reports/medagentbench_adjusted_revalidation.md) · [Strict grader replay](reports/medagentbench_historical_revalidation.md) · [30-case audit sample](audits/medagentbench_failure_audit.csv) · [Related research](docs/medagentbench-literature-versions-and-tool-use.md)
<!-- END generated MedAgentBench results -->

## Reproduce the results

### Verify the published numbers

With Python 3.11 or newer and [uv](https://docs.astral.sh/uv/), run the following commands from the repository root. They use the public aggregates and require no model credentials or FHIR server.

```bash
uv sync --locked --extra dev
uv run python -m reporting.generate --check
uv run pytest -q
```

The [reporting guide](reporting/README.md) explains how to rebuild the tables and [standalone article](index.html). Tests that require private trajectories or local datasets skip in a public checkout.

### Run a new evaluation

1. Clone [MedAgentBench](https://github.com/stanfordmlgroup/MedAgentBench) into `external/MedAgentBench`. Follow Stanford’s instructions to obtain `refsol.py` and place it in `external/MedAgentBench/src/server/tasks/medagentbench/`.
2. Copy [`.env.example`](.env.example) to `.env` and configure the provider for your chosen [model](configs/models.yaml).
3. Start the local FHIR server with Docker or OrbStack and check the plan without making model calls.

```bash
docker compose -f infra/docker-compose.fhir.yml up -d medagentbench-fhir
uv run hc-eval smoke-test --benchmark medagentbench --model qwen4-35b-a3b --dry-run
```

The following commands make live model calls and may incur charges. The smoke test selects two tasks from each of the ten task families. The full run saves trajectories locally for strict grading.

```bash
uv run hc-eval smoke-test --benchmark medagentbench --model qwen4-35b-a3b --export-html
uv run hc-eval run --benchmark medagentbench --model qwen4-35b-a3b --run-id example-mab
uv run hc-eval grade --benchmark medagentbench --input runs/medagentbench/example-mab__qwen4-35b-a3b.jsonl
```

See the [experiment protocol](configs/protocol.yaml) and [benchmark settings](configs/benchmarks.yaml) for defaults. Model settings override protocol decoding defaults, and explicit CLI flags take precedence. Keep credentials, raw trajectories and FHIR responses local.
