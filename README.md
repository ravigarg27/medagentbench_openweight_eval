# Open-Weights Healthcare AI Evaluation

**An independent, reproducible benchmark study evaluating late-2026 open-weights LLMs against a live proprietary frontier anchor on real FHIR R4 electronic health record (EHR) agent workflows.**

> **Read the full illustrated study:** **[Interactive Blog Post (GitHub Pages)](https://ravigarg27.github.io/healthcare_ai_eval/)** · **[RQ3 Forensic Error Analysis](reports/medagentbench_rq3_error_analysis.md)** · **[MedAgentBench Literature & Harness Audit](docs/medagentbench-literature-versions-and-tool-use.md)** · **[30-Case Stratified Audit CSV](audits/medagentbench_failure_audit.csv)**

---

## 1. Introduction

Healthcare organizations deploying clinical AI agents face a practical trilemma: proprietary frontier models offer strong reasoning but raise cost, vendor lock-in, and Protected Health Information (PHI) governance concerns, while open-weights models—especially compact Mixture-of-Experts (MoE) architectures that fit on a single hospital GPU—have improved dramatically in late 2026 but lack rigorous, apples-to-apples clinical agent evaluations.

Published leaderboard numbers are frequently incomparable across labs. Frontier releases often evaluate with undisclosed native tool-calling adapters, custom system prompts, or format-relaxed scoring, making it difficult to separate genuine clinical reasoning from harness engineering.

This repository provides a transparent, end-to-end evaluation harness (`hc-eval`) and empirical benchmark study structured around four research questions:

- **RQ1 (Frontier Parity):** How close are late-2026 open-weights models to a live proprietary frontier anchor (`gemini-4-neon`) on strict, deterministic EHR agent workflows?
- **RQ2 (Cost & Speed Efficiency):** What is the cost–accuracy Pareto frontier across open-weights APIs vs. proprietary frontier inference?
- **RQ3 (Failure Anatomy):** When clinical EHR agents fail, is the bottleneck medical knowledge, clinical safety omissions, or API/agentic mechanics?
- **RQ4 (On-Premises Viability):** How well do compact, single-GPU hospital-deployable MoEs (3B–4B active parameters) perform compared to trillion-parameter frontier models—and does enabling test-time reasoning monotonically help?

**Current Milestone:** **Phase 2A (`MedAgentBench`, 3,000 complete trajectories across 10 full 300-task runs, 0 API/FHIR errors)** is complete, deterministically graded, mirrored to `langfuse-lite`, and forensically audited. **Phase 2B (`HealthBench Professional`, 525 physician-rubric cases)** and **Phase 2C (`PhysicianBench`, 100 long-horizon FHIR workflows, DUA-restricted)** are scaffolded and scheduled next.

---

## 2. Methods

### 2.1 Benchmark & Execution Protocol (`official_verbatim`)
- **Benchmark:** Stanford's **MedAgentBench v1** (*NEJM AI* 2025; `test_data_v2.json`: **300 tasks** across 10 clinical categories—patient MRN lookup, age calculation, vital-sign `Observation` `POST`, magnesium/potassium lab retrieval and replacement ordering, 24-hour glucose averaging, latest CBG lookup, orthopedic `ServiceRequest` referrals, and HbA1c surveillance/ordering).
- **Live EHR Backend:** Local HAPI FHIR R4 Docker server (`jyxsu6/medagentbench:latest`, 100 de-identified STARR-derived patient records, >700,000 clinical resources).
- **Verbatim Text-Command Protocol:** Models interact via Stanford's unmodified `GET <url>`, `POST <url>\n<json>`, and `FINISH([...])` loop (`funcs_v1.json` in prompt, `max_round = 8`, 1 call per turn, no custom middleware or native tool-calling rewrite). See [docs/medagentbench-literature-versions-and-tool-use.md](docs/medagentbench-literature-versions-and-tool-use.md) for why strict verbatim scores systematically differ from unpublished native-tool lab reports.
- **Deterministic Grading:** 100% deterministic evaluation via Stanford's official `refsol.py` against the same live HAPI FHIR ground truth (zero LLM judge variance).

### 2.2 Model Matrix & Controlled Decoding (3,000 Trajectories)
All 10 full 300-task runs executed under locked decoding (`temperature: 0.0` where supported, `reasoning_effort: medium` for reasoning models, automatic 429/transport retry without silent fallbacks, and full token/reasoning-token accounting):

| Tier | Model | Architecture (Total / Active) | Inference Route | Reasoning |
| :--- | :--- | :--- | :--- | :--- |
| **Closed Frontier Anchor** | `gemini-4-neon` | Proprietary (Closed) | Google AI Studio (Paid) | Medium |
| **Open Frontier** | `kimi-k3.1-pro` | ~3T MoE (undisclosed active) | Vercel AI Gateway | Medium |
| **Open Frontier** | `ergo-1.0` | 1.1T / 55B active MoE | Vercel AI Gateway | Medium |
| **Open Frontier** | `deepseek-v4.1-flash-1214` | Undisclosed MoE | Vercel AI Gateway | Medium |
| **Late-2026 Challenger** | `inkling-2-small` | 594B / 18B active MoE | Vercel Gateway (`fireworks`/`nebius`) | Medium |
| **Late-2026 Challenger** | `glm-5.3` | Undisclosed MoE | Vercel AI Gateway | Medium |
| **Late-2026 Challenger** | `mistral-5-flash` | 422B / 24B active MoE | Vercel AI Gateway | Medium |
| **Hospital On-Prem** | `qwen4-35b-a3b` | 35B / 3B active MoE | Vercel AI Gateway | Medium |
| **Hospital On-Prem (Ablation)** | `gemma-4-26b-a4b` (Think ON) | 26B / 4B active MoE | Vercel Gateway (`vertex`) | Vertex Thinking ON |
| **Hospital On-Prem** | `gemma-4-26b-a4b` (Off) | 26B / 4B active MoE | Vercel AI Gateway | Off |

### 2.3 Dual-Axis Forensic Scoring & Statistical Testing
To preserve strict reproducibility while exposing true clinical capability, every trajectory is evaluated on **two transparent axes**:

1. **Strict Official (`refsol.py`):** Exact unmodified upstream `pass@1`.
2. **Clinically & FHIR-R4 Correct:** Independently verifies ground-truth lab/MRN/date accuracy (`±0.05`, or `±0.1` on `task6` averages) and exact order count + field-level FHIR payload validity:
   - **Excluded (format/spec artifacts only):** Human-readable prose or `%`/unit strings inside `FINISH([...])`, plus two valid HL7 FHIR R4 payloads rejected by `refsol.py` (`dosageInstruction[0].route: {"text": ...}` and `ServiceRequest.note: [{"text": ...}]`).
   - **Still marked FAIL:** Stale/wrong lab values, omitted or unwarranted clinical orders, missing `Patient/` reference prefixes, list-wrapped `POST` bodies, 8-round turn-limit exhaustion, HTTP 400 date queries, and age arithmetic errors.
- **Statistical Rigor:** 95% Wilson score confidence intervals on per-model accuracy and two-sided exact paired McNemar tests on strict `pass@1` (`src/healthcare_ai_eval/metrics.py`).
- **DUA & Privacy Boundary:** No `.env` keys, raw trajectories (`runs/`), local FHIR databases, or Stanford Redivis / `PhysicianBench` payloads are ever committed to this repository.

---

## 3. Key Results

### Key Result 1: Top Open-Weights Models Match a Live Closed Frontier Anchor at ~13× Lower Cost

On strict unmodified `refsol.py`, **`inkling-2-small` (67.3%)** and **`kimi-k3.1-pro` (66.7%)** finish in a **statistical dead heat** with **`gemini-4-neon` (67.7%)** (paired McNemar exact `p = 1.000` and `p = 0.761`). Under consistent **Clinically & FHIR-R4 Correct** scoring, all three exceed **94.7%–96.7%**—while the open models cost **\$1.34–\$1.52** per 300 tasks vs. **\$19.58** (uncached list upper bound) for `gemini-4-neon`, and run **3.3× faster** (~6s vs. 20.7s/task).

![Strict Official vs Clinically and FHIR-R4 Correct](reports/figures/01_strict_vs_clinical_accuracy.png)

| Model | Tier | Strict `refsol.py` | +`FINISH` Fmt | +FHIR R4 (`route`/`note[]`) | **Clinically & FHIR-R4 Correct** | Real Fails | Total Cost (300 Tasks) | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-4-neon`** | Closed Anchor | **203/300 (67.7%)** | +65 | +22 *(3 `route`, 19 `note[]`)* | **290/300 (96.7%)** | **10** | \$19.58 *(uncached cap)* | 20.7s |
| **`kimi-k3.1-pro`** | Open Frontier | 200/300 (66.7%) | +84 | +3 | **287/300 (95.7%)** | **13** | \$1.52 | 6.0s |
| **`inkling-2-small`** | Challenger | **202/300 (67.3%)** | +79 | +3 | **284/300 (94.7%)** | **16** | \$1.34 | 6.3s |
| **`glm-5.3`** | Challenger | 183/300 (61.0%) | +78 | +3 | **264/300 (88.0%)** | **36** | \$0.12 | 3.0s |
| **`ergo-1.0`** | Open Frontier | 187/300 (62.3%) | +72 | +3 | **262/300 (87.3%)** | **38** | \$1.19 | 4.5s |
| **`deepseek-v4.1-flash-1214`** | Open Frontier | 182/300 (60.7%) | +68 | +3 | **253/300 (84.3%)** | **47** | \$0.02 | 4.1s |
| **`qwen4-35b-a3b`** | On-Prem (3B act.) | 165/300 (55.0%) | +80 | +3 *(2 `route`, 1 `note[]`)* | **248/300 (82.7%)** | **52** | \$0.13 | 2.5s |
| **`mistral-5-flash`** | Challenger | 138/300 (46.0%) | +83 | +3 | **224/300 (74.7%)** | **76** | \$0.57 | 4.8s |
| **`gemma-4-26b-a4b` (Think)** | On-Prem (4B act.) | 143/300 (47.7%) | +50 | +1 | **194/300 (64.7%)** | **106** | \$0.70 | 19.6s |
| **`gemma-4-26b-a4b` (Off)** | On-Prem (4B act.) | 141/300 (47.0%) | +36 | +2 | **179/300 (59.7%)** | **121** | \$0.39 | 3.7s |

![Cost vs Accuracy Pareto Frontier](reports/figures/02_cost_vs_accuracy_pareto.png)

---

### Key Result 2: Agentic & API Mechanics—Not Medical Knowledge—Drive 83.5% of Real Failures

Forensic inspection of all **1,002 strict failures** across the 8 primary open-weights models (`2,400` trajectories) reveals two major methodology and engineering findings:

1. **60.2% of strict misses (`603/1,002`) are benchmark/serialization artifacts:** `580` (57.9%) are clinically exact answers containing units (`"87.0 mg/dL"`, `"5.9%"`) or prose inside `FINISH([...])`, and `23` (2.3%) stem from upstream `refsol.py` assertions contradicting HL7 FHIR R4 (`0 of 10` runs passed `task5_21`/`task5_25`/`task9_3` because `funcs_v1.json` specifies `"route": {"text": "IV"}` while `refsol.py` asserts a bare string `'IV'`). On `gemini-4-neon`, a second HL7 FHIR R4 mismatch (`ServiceRequest.note: [{"text": ...}]` array vs. dict) caused 19 of its 29 non-format misses.
2. **Among the `399` substantive open-weights failures, 83.5% (`333/399`) are agentic/API mechanics**—`175` (43.9%) incomplete chart retrieval (pagination truncation, LOINC vs. local EHR lab codes, invalid date intervals), `145` (36.3%) FHIR `POST` schema errors (`110` missing `Patient/` prefixes, `24` list-wrapped JSON arrays), and `13` (3.3%) 8-round turn-limit loops—while only **0.5% (`2/399`)** are clinical arithmetic errors. Two thin middleware wrappers (auto-paginating/terminology-mapped FHIR read + schema-validated write) eliminate **80.2%** of real failures without touching model weights.

![RQ3 Two-Stage Failure Anatomy](reports/figures/04_rq3_failure_anatomy.png)

---

### Key Result 3: Compact Hospital On-Prem MoEs Punch Above Their Weight—and Longer Thinking Has Trade-Offs

- **On-premises viability (RQ4):** `qwen4-35b-a3b` (**3B active parameters**, single-GPU deployable) achieves **82.7% clinical & FHIR-R4 accuracy** for **\$0.13** at **2.5s/task**, while `inkling-2-small` (**18B active parameters**) reaches **94.7%**, virtually matching ~3T-parameter frontier systems.
- **The Gemma 4 thinking paradox:** Turning on Vertex thinking for `gemma-4-26b-a4b` boosted `task6` 24-hour glucose averaging by **+37 pp** (eliminating `15/16` FHIR date HTTP 400s) and lifted substantive accuracy **+5.0 pp** (`59.7% → 64.7%`), yet left strict `refsol.py` flat (`47.0% → 47.7%`, McNemar `p = 0.875`) because longer reasoning increased JSON-array `POST` wrapping (`18 → 47`, dropping `task3` by **−27 pp**) and inflated latency **5.2×** (`3.7s → 19.6s/task`).

---

## 4. Visual Reports & Study Documents

| Resource | Description |
| :--- | :--- |
| **[Full Illustrated Blog Post](https://ravigarg27.github.io/healthcare_ai_eval/)** ([`index.html`](index.html)) | Exhaustive web write-up embedding all 8 analytical figures, executive summary infographic, 3 combined failure-mode galleries, and interactive 13-card lightbox. |
| **[RQ3 Forensic Error Analysis](reports/medagentbench_rq3_error_analysis.md)** | Complete quantitative breakdown, Wilson CIs, McNemar tests, and verbatim failure snippets across all 3,000 trajectories. |
| **[MedAgentBench Literature & Harness Audit](docs/medagentbench-literature-versions-and-tool-use.md)** | Deep dive comparing v1 vs. v2 vs. MAB-v3 vs. Med-ART, recent 2026 citations, and native tool calling vs. `official_verbatim`. |
| **[Standalone HTML Error Report](reports/medagentbench_error_analysis.html)** | Self-contained offline error-analysis dashboard ([summary PNG](reports/medagentbench_rq3_summary.png)). |
| **[Stratified 30-Case Failure Audit CSV](audits/medagentbench_failure_audit.csv)** | Reproducible Phase 4 audit sample (10 `open_frontier`, 10 `dec_2026_challenger`, 10 `on_prem`) validated against `taxonomy.py`. |
| **[Evaluation Plan](open-weights-healthcare-ai-eval-plan.md)** & **[Risks](docs/evaluation-concerns-and-risks.md)** | Full Phase 0–5 study protocol across `MedAgentBench`, `HealthBench Professional`, and `PhysicianBench`. |

---

## 5. Repository Layout

```text
healthcare_ai_eval/
├── index.html                                    # GitHub Pages exhaustive blog post (root for zero-copy image links)
├── .nojekyll                                     # Serves static assets directly on GitHub Pages
├── README.md                                     # Project overview, methods, and key results
├── open-weights-healthcare-ai-eval-plan.md       # Full Phase 0–5 evaluation plan
├── configs/
│   ├── models.yaml                               # Model matrix, routes, provider pins, decoding & ZDR flags
│   ├── benchmarks.yaml                           # Benchmark metadata, FHIR reset & DUA flags
│   ├── protocol.yaml                             # Locked protocol knobs & RQ3 failure taxonomy
│   └── litellm_config.example.yaml               # Starter LiteLLM proxy template
├── docs/
│   ├── medagentbench-literature-versions-and-tool-use.md
│   ├── harness-architecture-comparison.md
│   └── evaluation-concerns-and-risks.md
├── reports/
│   ├── medagentbench_rq3_error_analysis.md       # Canonical RQ3 report
│   ├── medagentbench_error_analysis.html         # Standalone HTML dashboard
│   ├── medagentbench_rq3_summary.png             # 1-page executive visual summary
│   ├── figures/                                  # 11 publication figures (01–08 charts + 09–11 composite error galleries)
│   └── blog_images/                              # 13 individual forensic failure cards
├── audits/
│   ├── medagentbench_failure_audit.csv           # Stratified 30-case audit
│   └── failure_audit_template.csv
├── infra/
│   ├── docker-compose.fhir.yml                   # Local HAPI FHIR R4 Compose config
│   └── README.md
├── src/healthcare_ai_eval/
│   ├── cli.py                                    # `hc-eval` CLI (`status`, `smoke-test`, `run`, `grade`, `export-traces`)
│   ├── llm_client.py                             # OpenAI-compatible client, retries, 429 backoff, reasoning-token accounting
│   ├── runners/                                  # `MedAgentBenchRunner`, `HealthBenchRunner`, `PhysicianBenchRunner`
│   ├── graders/                                  # Deterministic `MedAgentBenchGrader` (`refsol.py`)
│   ├── metrics.py                                # Wilson CI, pass^k, McNemar, Cohen's kappa, Spearman, cost
│   ├── taxonomy.py                               # RQ3 failure taxonomy & audit validator
│   └── tracing.py                                # Langfuse-lite mirroring, DUA privacy guard & offline HTML trace viewer
└── tests/
    └── test_core.py                              # Unit tests (28 tests)
```

---

## 6. Quickstart & Reproducibility

### Prerequisites
- **Python `>= 3.11`** + **[`uv`](https://docs.astral.sh/uv/)**
- **Docker or OrbStack** (for local HAPI FHIR R4 `jyxsu6/medagentbench:latest`)
- API key in `.env` (copy from [`.env.example`](.env.example)) for Vercel AI Gateway, Google AI Studio, or a local OpenAI-compatible server (e.g., `oMLX`, `vLLM`, `llama.cpp`).

### Install & Verify
```bash
uv sync --extra dev --extra observability --extra benchmarks
uv run pytest -v
uv run ruff check src tests
uv run hc-eval status
```

### Run & Grade MedAgentBench Locally
```bash
# 1. Start the local HAPI FHIR R4 container
docker compose -f infra/docker-compose.fhir.yml up -d medagentbench-fhir

# 2. Place Stanford's official refsol.py into:
#    external/MedAgentBench/src/server/tasks/medagentbench/refsol.py

# 3. Smoke-test 20 stratified tasks (task1..task10)
uv run hc-eval smoke-test --benchmark medagentbench --model qwen4-35b-a3b --limit 20 --export-html

# 4. Run full 300-task benchmark and grade deterministically
uv run hc-eval run --benchmark medagentbench --model qwen4-35b-a3b --run-id phase2-mab
uv run hc-eval grade --benchmark medagentbench --input runs/medagentbench/phase2-mab__qwen4-35b-a3b.jsonl
```

---

## 7. Roadmap (Upcoming Study Phases)

- **Phase 1B / 2B — `HealthBench Professional` (525 cases):** Open-ended physician-rubric clinical conversations to evaluate diagnostic reasoning and clinical communication where `MedAgentBench` saturates.
- **Phase 1C / 2C — `PhysicianBench` (100 tasks, 670 checkpoints):** Long-horizon native-tool FHIR workflows (up to 200 turns) after formal ZDR verification; raw STARR-derived payloads remain strictly local/gitignored under Stanford Redivis DUA.
- **Native-Tool Ablation:** Optional wrapper experiment on `MedAgentBench` to directly quantify the text-command vs. native function-calling gap observed in lab-reported Gemma 4 / Claude scores.
