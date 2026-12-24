# Evaluation Concerns, Methodological Risks & Pre-Run Decisions

This document tracks the methodological, compliance, and operational concerns identified during the review of [open-weights-healthcare-ai-eval-plan.md](../open-weights-healthcare-ai-eval-plan.md). Resolve or explicitly accept each item before locking Phase 2 (`configs/protocol.yaml`).

---

## 1. Redivis DUA & Data Governance *(Critical)*

- **Risk / Gap:** `PhysicianBench` is built on de-identified Stanford STARR EHR records distributed via Stanford Redivis under a Data Use Agreement (DUA). The original plan assumes hosted API inference across third-party providers and states in Phase 5 that the study will "release evaluation configs, harness scripts, and archived trajectories for reproducibility."
- **Why It Matters:**
  - Sending Redivis-governed EHR payloads to external LLM inference APIs may be restricted or require zero-data-retention (ZDR) endpoints and approved sub-processors.
  - Redistributing raw or even lightly anonymized `PhysicianBench` FHIR responses or trajectories may violate DUA redistribution clauses.
  - Redivis access approval is the single largest calendar-time blocker in Phase 0.
- **Recommended Mitigation:**
  - Submit the Stanford Redivis access request immediately.
  - Verify DUA terms before running any hosted API on `PhysicianBench`: specifically (a) whether external inference APIs are allowed, (b) whether ZDR contracts/headers are required, and (c) what artifacts may be publicly released (likely harness code, configs, aggregate metrics, and redacted/synthetic case studies only).
  - Keep `dua_restricted: true` and `allow_raw_trajectory_publish: false` in `configs/benchmarks.yaml`, and `zdr_verified: false` in `configs/models.yaml` until explicitly confirmed.
- **Decision / Action Status:**
  - [x] Submit Redivis access request for `PhysicianBench` *(downloaded & SHA-256 verified in `data/physicianbench-fhir-v1.tar.gz`)*
  - [x] Confirm personal, non-commercial research scope
  - [x] Lock API/compute policy: **self-hosted models or verified ZDR APIs only** for `PhysicianBench` (both agent and judge)
  - [x] Lock public release policy: **never publish raw trajectories** (code, configs, aggregate stats, and high-level summaries only)
  - [ ] Verify individual provider ZDR flags before flipping `zdr_verified: true` in `configs/models.yaml`

---

## 2. Missing Base-Model Control for RQ2 (`Gemma 4 26B A4B`)

- **Risk / Gap:** Research Question 2 asks whether `MedGemma 2 26B MoE` (4B active parameters, built on Gemma 4) matches or beats larger generalists, while the hospital self-hosting comparison only pairs it against `Qwen4 35B A3B`.
- **Why It Matters:** Comparing `MedGemma 2 26B MoE` solely against `Qwen4 35B A3B` confounds *medical domain post-training* with *base model family/architecture*. Without its direct base model, any gap (positive or negative) cannot be cleanly attributed to clinical specialization.
- **Recommended Mitigation:**
  - Add `Gemma 4 26B A4B` as a controlled generalist baseline alongside `Qwen4 35B A3B`. Google's published `MedAgentBench` figures (`86.3%` for `MedGemma 2 26B MoE` vs. `81.3%` for `Gemma 4 26B`) provide a direct published anchor to validate harness parity.
  - `gemma-4-26b-a4b` is pre-registered as an optional/recommended entry in `configs/models.yaml`.
- **Decision / Action Status:**
  - [x] Add `Gemma 4 26B A4B` to the primary matrix (`enabled: true` in `configs/models.yaml`, part of the finalized **9 open-weights models**)

---

## 3. Decoding, Reasoning Effort, Token Budget & Quantization Parity

- **Risk / Gap:** Phase 2 specifies `temperature = 0` uniformly across all models, and Section 5 mentions running `MedGemma 2 26B MoE` via Ollama / `llama.cpp` / MLX / vLLM / Vertex while other models run via hosted APIs.
- **Why It Matters:**
  - Several modern reasoning models (e.g., `GPT-5.5`, `Muse Spark Open`) reject `temperature = 0`, ignore it, or suffer degraded reasoning under greedy decoding, and expose tunable reasoning effort (`low` / `medium` / `high` / `xhigh`).
  - Unmatched output/thinking token budgets can cause silent truncation on long-horizon EHR turns.
  - Running `MedGemma 2 26B MoE` locally at 4-bit quantization (Q4) while API-hosted models serve at BF16/FP8 skews RQ2 (specialized vs. generalist) and RQ4 (on-prem viability).
- **Recommended Mitigation:**
  - Lock per-model decoding settings (`temperature`, `reasoning_effort`, `max_output_tokens`, thinking budget) in `configs/models.yaml` and report any model that deviates from `temperature = 0`.
  - Match precision (BF16/FP8 via vLLM on an 80 GB GPU or equivalent hosted endpoint) for the primary RQ2 comparison, and report quantized local runtimes (Q4/Q8 via Ollama/MLX/`llama.cpp`) explicitly as a separate deployment-tier sensitivity variant.
- **Decision / Action Status:**
  - [x] Lock decoding/reasoning policy: `temperature = 0.0` where supported (exceptions logged per model); `reasoning_effort = medium` and `max_output_tokens = 16384` for tunable reasoning models (`Muse Spark Open`, etc.)
  - [x] Lock on-prem primary precision: **BF16 or FP8** on the Phase 2 Linux GPU VM for `MedGemma 2 26B MoE`, `Gemma 4 26B A4B`, and `Qwen4 35B A3B` (quantized Q4/Q8 local runs kept strictly as a separate edge appendix)
  - [ ] Verify exact upstream decoding/temperature notes for each model during Phase 0

---

## 4. Official vs. Unified Harness Comparability

- **Risk / Gap:** The plan calls for "identical system prompts and FHIR tool definitions" across models, while also intending to compare directly against published scores (`GPT-5.5` 46% and `DeepSeek V4-Pro` 19% on `PhysicianBench`; `MedGemma 2` 86.3% on `MedAgentBench`).
- **Why It Matters:** Even small differences in system prompts, FHIR tool schemas, max-turn limits, or tool-call parsing (native function calling vs. text/XML fallback through LiteLLM) can swing agentic EHR pass rates by several percentage points, making direct comparisons to published papers misleading.
- **Recommended Mitigation:**
  - Document explicitly whether each benchmark runs its **official upstream harness verbatim** (`harness_mode: official_verbatim`) or a custom unified loop.
  - In `langfuse-lite` / `inspect view` during Phase 1, verify native tool-call support vs. text-parsed fallback for every model route, and log raw provider tool-call payloads in JSONL.
  - Reproduce one known published baseline (e.g., `MedGemma 2 26B MoE` or `Gemma 4 26B` on a slice of `MedAgentBench`) before scaling up.
- **Decision / Action Status:**
  - [x] Lock `harness_mode: official_verbatim` for `PhysicianBench`, `HealthBench Professional`, and `MedAgentBench` (detailed comparison in [docs/harness-architecture-comparison.md](harness-architecture-comparison.md))
  - [ ] Verify native vs. parsed tool-call handling across all provider routes in Phase 1

---

## 5. Stateful EHR / FHIR Isolation

- **Risk / Gap:** Both `MedAgentBench` and `PhysicianBench` perform write (`POST`) actions against a live HAPI FHIR server. The plan does not yet specify how database state is reset between tasks or between models.
- **Why It Matters:** Leftover resources (orders, observations, medication requests, notes) created by one task or model run will contaminate subsequent tasks or grading checks—especially during retries, resume-on-error, or parallel execution.
- **Recommended Mitigation:**
  - Define an explicit `fhir_reset_strategy` per benchmark in `configs/benchmarks.yaml` (e.g., container restart from immutable image, database snapshot rollback, or per-task isolated namespace/patient copy).
  - Run `reset_environment(task_id)` unconditionally before every task attempt, including retries.
  - Avoid concurrent runs against a shared mutable HAPI FHIR instance unless the harness guarantees strict isolation.
- **Decision / Action Status:**
  - [x] Container hosting plan locked: **Option C (Hybrid)** — OrbStack (Rosetta 2 for `linux/amd64` `fhir-full:v1`) on this Mac for Phase 0/1 setup & smoke tests; x86_64 Linux GPU VM for Phase 2 heavy runs & full-precision self-hosting
  - [x] Verified `MedAgentBench` reset mechanism: `POST` commands are mocked in Python (read-only FHIR server; no resets needed). *Note: download `refsol.py` separately from Stanford Box link in `external/MedAgentBench/README.md`.*
  - [x] Verified `PhysicianBench` reset mechanism: `scripts/run_task.py` launches a fresh `fhir-full:v1` container per task and deletes it after `pytest` grading *(measure boot time under OrbStack during Phase 1)*.
  - [x] Write thin field-mapping adapter for `data/healthbench_professional/healthbench_professional_eval.jsonl` → `simple-evals` schema (`src/healthcare_ai_eval/healthbench_adapter.py`)

---

## 6. Statistical Power & Multi-Run Reliability (`PhysicianBench`, N = 100)

- **Risk / Gap:** `PhysicianBench` has 100 tasks, and Phase 3 focuses on single-run `pass@1`.
- **Why It Matters:** At `N = 100`, single-run `pass@1` proportions carry wide 95% Wilson confidence intervals (roughly ±6 to ±10 percentage points depending on score). Apparent gaps of 5–8 points between two models may be pure noise. Moreover, clinical deployment cares heavily about run-to-run consistency, not just whether an agent succeeded once.
- **Recommended Mitigation:**
  - Always report 95% Wilson confidence intervals alongside `pass@1`.
  - Use paired statistical tests (McNemar's exact test for binary pass/fail outcomes, paired bootstrap for rubric means) when comparing models on the same tasks.
  - Budget permitting, run `k = 3` replicates on `PhysicianBench` to report both mean `pass@1` and `pass^3` (probability of passing all 3 runs). Use `src/healthcare_ai_eval/metrics.py` for consistent computation.
- **Decision / Action Status:**
  - [x] Lock two-stage `PhysicianBench` replicate plan: `k = 1` across all 9 open-weights models first, then `k = 3` (2 extra repeats) on the top 4 contenders (`pass^3` reliability)
  - [x] Primary paired comparisons defined: top open frontier vs. closed anchor, and `MedGemma 2 26B MoE` vs. `Gemma 4 26B A4B` / `Qwen4 35B A3B` (using Wilson 95% CIs + exact McNemar's test)

---

## 7. Same-Family Judge Bias

- **Risk / Gap:** `HealthBench Professional` uses `gpt-5.4` (low reasoning) as its official rubric judge, while the proposed closed anchor is `GPT-5.5` (with `Claude Opus 5.5` only listed as an alternative).
- **Why It Matters:** LLM judges exhibit subtle self-preference/family-preference bias (style, formatting, phrasing conventions). Evaluating `GPT-5.5` solely with `gpt-5.4` can inflate the perceived open-vs.-closed gap on rubric-graded benchmarks.
- **Recommended Mitigation:**
  - Consider running **both** `GPT-5.5` and `Claude Opus 5.5` as closed anchors to decouple closed-model capability from OpenAI-family style effects.
  - Extend the optional RQ5 open-weights cross-judge sensitivity audit (Cohen's kappa and Spearman rank correlation) to a stratified slice of `PhysicianBench` LLM checkpoints in addition to `HealthBench Professional`.
- **Decision / Action Status:**
  - [x] Narrowed scope to **9 open-weights models only** (closed models cited as published references in `configs/models.yaml`), eliminating OpenAI same-family judge bias and cutting estimated spend by >65%
  - [x] Enable RQ5 cross-judge validation on **50 `HealthBench Professional` + 25 `PhysicianBench`** stratified cases (`configs/protocol.yaml`)

---

## 8. Cost, Token Volume & Runtime Budget

- **Risk / Gap:** The plan does not yet include rough call volume, token cost, or wall-clock estimates before Phase 2.
- **Why It Matters (Updated for Finalized 9-Model Open-Weights "Fast & Clean" Setup):**
  - **Measured from downloaded data:** `HealthBench Professional` has **`1,135` total rubric items** (`2.16` avg/task, range 1–5 — not 10–15!), so across 9 models that is **`10,215` `gpt-5.4-2026-03-05` judge calls** (cut ~50% further via OpenAI Batch API).
  - `PhysicianBench`: `100 tasks × ~27 tool calls/task × 9 models ≈ 24,300` long-context generation turns (plus `670 checkpoints × 9 = 6,030` checkpoint evaluations), scaling for the 4 top models if `k = 3` in Stage 2.
  - `MedAgentBench`: `300 tasks × 9 models = 2,700` multi-turn EHR tasks (zero judge cost).
  - **Estimated total (`k = 1`, Fast & Clean):** **~\$123** (~\$63 open models/subs: \$20 Ollama Cloud Pro + \$20 Vercel Token Pass Plus + overflow/PAYG; ~\$54 judges w/ OpenAI Batch API; ~\$6 parallelized A100 80GB GPU VM for `MedGemma 2 26B MoE`).
- **Decision / Action Status:**
  - [x] Lock execution order (cheapest → most expensive): `MedAgentBench` → `HealthBench Professional` → `PhysicianBench`
  - [x] Lock Phase 1 smoke-test cost gate: 15 tasks × 2 models (`MedAgentBench`, `HealthBench Professional`) + 5 tasks × 2 models (`PhysicianBench`)
  - [x] Lock OpenAI Batch API (50% off) for `HealthBench Professional` judging + parallelized FHIR containers on the GPU VM
  - [x] Lock **"Fast & Clean"** routing (`Ollama Cloud Pro` + `Vercel AI Gateway Token Pass Plus & PAYG` + rented A100 80GB VM)
  - [ ] Record measured per-task token/cost estimates from Phase 1 smoke test and set hard provider budget caps before Phase 2

---

## 9. Unresolved Model Matrix Choices

- **Risk / Gap:** Section 6 of the plan checks off `[x] Finalize December 2026 model matrix`, yet Section 3 retains three unresolved `or` placeholders:
  1. `GLM-5.4` *(or `GLM-5.3 Flash`)*
  2. `Muse Spark Open` *(or `Inkling 2 Small`)*
  3. `GPT-5.5` *(or `Claude Opus 5.5`)*
- **Why It Matters:** Reproducibility and apples-to-apples comparisons require exact model checkpoint IDs, release dates/snapshots, and pinned provider routes—not ambiguous family names.
- **Recommended Mitigation:**
  - Resolve all placeholders in `configs/models.yaml` and flip each entry's `status` from `tbd_resolve_placeholder` to `pinned` with its exact `checkpoint_id` and `provider_route` before Phase 2.
  - Note that hosted providers sometimes silently update aliases; prefer immutable dated snapshots or open-weight hashes whenever available.
- **Decision / Action Status:**
  - [x] Pin `GLM-5.4` (resolved `GLM-5.4` vs. `GLM-5.3 Flash`)
  - [x] Include **both** `Muse Spark Open` and `Inkling 2 Small`
  - [x] Narrowed active matrix to **9 open-weights models only** (closed anchors moved to `published_references:` in `configs/models.yaml`)
  - [ ] Verify exact live provider slugs and immutable snapshot/checkpoint IDs for all 9 open-weights models

---

## 10. On-Prem Economics & Phase 4 Failure-Audit Rigor

- **Risk / Gap:** Phase 3 currently tracks latency alongside accuracy, and Phase 4 says "sample and manually inspect failed trajectories" without specifying sample size, multi-label rules, or reviewer validation.
- **Why It Matters:**
  - For RQ4 (hospital self-hosting viability), raw latency is insufficient; health systems evaluate **VRAM/hardware footprint, tokens per task, throughput, and cost per successful task**.
  - Agentic EHR failures frequently compound (e.g., incomplete chart retrieval leading directly to a safety omission); forcing a single tag can distort failure-mode distributions.
  - Manual tagging by a single non-clinician reviewer risks misclassifying subtle clinical knowledge gaps vs. safety omissions.
- **Recommended Mitigation:**
  - Record VRAM/GPU footprint, serving precision, token usage, and `cost_per_successful_task` (implemented in `src/healthcare_ai_eval/metrics.py`).
  - Pre-specify a stratified Phase 4 audit sample (e.g., 30 failed trajectories per model tier or 20–25 per benchmark), record one **primary** tag plus optional **secondary** tags in `audits/failure_audit_template.csv`, and flag clinician-reviewed rows via `clinician_verified`.
- **Decision / Action Status:**
  - [x] Lock Phase 4 stratified failure-audit target: **60 failed cases total** (30 `PhysicianBench` + 30 `MedAgentBench`, balanced across Open Frontier, Dec 2026 Challenger, and On-Prem tiers), with 1 primary + optional secondary tags
  - [x] Lock clinician spot-check rule: optional 15–20 cases drawn from MIT-licensed `MedAgentBench` / `HealthBench Professional` unless reviewer registers individually on Stanford Redivis
