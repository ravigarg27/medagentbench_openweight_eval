# Open-Weights Healthcare AI Evaluation Plan

**Objective:** Independently benchmark late-2026 open-weights language models — including both generalist frontier models and compact, hospital-deployable medical models — across agentic EHR workflows and clinician-grade medical reasoning, anchored against published proprietary frontier references.

> **Note:** The active model matrix and execution protocol have been finalized to **9 open-weights models** (including `Gemma 4 26B A4B` as the RQ2 base-model control and both `Muse Spark Open` and `Inkling 2 Small`), with proprietary frontier anchors cited from published sources rather than re-run. See [configs/models.yaml](configs/models.yaml), [configs/protocol.yaml](configs/protocol.yaml), and [docs/evaluation-concerns-and-risks.md](docs/evaluation-concerns-and-risks.md) for the authoritative configuration.

---

## 1. Research Questions

1. **Open vs. closed gap:** How close are top December 2026 open-weights models to a proprietary frontier anchor on long-horizon EHR execution (`PhysicianBench`) versus conversational clinical reasoning (`HealthBench Professional`)?
2. **Generalist vs. medical-specialized:** Does a compact, domain-specialized clinical agent model (`MedGemma 2 26B MoE`, 4B active parameters) match or beat much larger generalist open-weights models on FHIR tool use and clinical rubrics?
3. **Root causes of failure:** When open-weights models fail on agentic EHR benchmarks, is the bottleneck clinical knowledge, safety omissions, or agentic mechanics (FHIR schema errors, incomplete chart retrieval, tool-call loops, premature stopping)?
4. **On-prem viability:** How capable are compact MoE models that a health system can realistically self-host behind its firewall (`MedGemma 2 26B MoE`, `Qwen4 35B A3B`) relative to massive frontier models?
5. **Optional secondary question (judge validity):** On a stratified 50–100 task slice of `HealthBench Professional`, how closely does a strong open-weights judge agree with the official `gpt-5.4` judge (Cohen's kappa and rank correlation)?

---

## 2. Benchmarks to Test

### Core Suite (Prioritized)

| Priority | Benchmark | Scale | What It Tests | Execution Environment | Grading & Judge | Access |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (Primary)** | **PhysicianBench** | 100 long-horizon tasks | End-to-end primary care and subspecialty clinical workflows: chart review, clinical reasoning, order placement, and documentation. | Live Dockerized FHIR EHR instance (data via Stanford Redivis) | Task-specific checkpoints: FHIR state code graders + hybrid extraction + LLM rubric grading (pass / partial / fail). Configurable LLM judge. | Apache-2.0 code; FHIR image via Redivis |
| **2 (Core)** | **HealthBench Professional** | 525 physician-authored tasks | Clinician-grade conversational reasoning across 26 specialties and 50 countries, enriched for hard clinical scenarios. | Stateless API runner (`simple-evals` or `medicalsphere/HealthBench`); no Docker needed | Per-criterion binary physician rubrics (~10–15 criteria/task) with length adjustment. Official judge: `gpt-5.4` (low reasoning). | MIT license (`openai/healthbench-professional` on Hugging Face) |
| **3 (Smoke Test & Baseline)** | **MedAgentBench** | 300 EHR tasks | Structured FHIR querying, longitudinal patient data retrieval, and write actions (POST requests) inside a virtual EHR. | Local Docker HAPI FHIR server | 100% deterministic reference-answer matching and POST payload rule checks (`refsol.py`). No LLM judge. | MIT license (`stanfordmlgroup/medagentbench` on GitHub) |

**Why these three:**
- **PhysicianBench** offers the highest publishable signal: in the May 2026 paper, the strongest open model (`DeepSeek V4-Pro`) scored 19% vs. `GPT-5.5` at 46%, and no independent run covers the December 2026 open-weights wave.
- **HealthBench Professional** cleanly separates conversational clinical knowledge from multi-step tool execution.
- **MedAgentBench** provides a fast, zero-judge, deterministic testbed to shake out FHIR tool calling and container orchestration before scaling up (and gives a direct comparison against Google's published `MedGemma 2` MedAgentBench score of 86.3%).

### Optional Stretch Benchmark

- **Actava χ-Bench (CHI-Bench)** (Apache-2.0, Harbor Hub): Multi-domain clinical workflows combining deterministic contract checks with a 3-vote majority `Claude Opus 4.7` rubric judge. Pairs natively with `harbor-observability-plugin` for streaming trajectories into Langfuse.

### Excluded Benchmarks (Rationale)

- **ClinicianBench (Alterra Labs):** Strictly private dataset and harness; unavailable for independent runs.
- **Microsoft SDBench:** Open harness, but only 5 synthetic cases are bundled; the 304 NEJM and MIMIC sets are gated.
- **NOHARM:** Only 30 of 1,100 tasks are public; too small for a primary leaderboard study (useful later as a targeted safety check).

---

## 3. Models to Test (As of Dec 23, 2026)

| Model | Lab | Tier | Released | Weights / Profile | Role in Study |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Kimi K3.1 Pro** | Moonshot AI | Open Frontier | Nov 2026 | Open weights (1.05M context) | Current overall open-weights leader; tests whether top general capability transfers to clinical workflows. |
| **DeepSeek V4.1 Flash (1214)** | DeepSeek | Open Frontier | Dec 14, 2026 | Open weights (1M context) | Direct successor to `DeepSeek V4-Pro` (previous open leader on PhysicianBench); measures May-to-Dec 2026 progress. |
| **Mistral 5 Flash** | Mistral AI | Dec 2026 Challenger | Dec 17, 2026 | Open weights | Leading European open-weights model; adds geographic and training-corpus diversity. |
| **GLM-5.4** *(or GLM-5.3 Flash)* | Zhipu AI | Dec 2026 Challenger | Dec 2026 | Open weights | Fresh December 2026 contender with strong agentic tool-use performance. |
| **Muse Spark Open** *(or Inkling 2 Small)* | Meta / Thinking Machines | Dec 2026 Challenger | Nov–Dec 2026 | Open weights | US-trained open-weights representation to compare US clinical guideline phrasing and EHR conventions. |
| **MedGemma 2 26B MoE** | Google Research | Medical-Specialized On-Prem | Dec 3, 2026 | Open weights (26B total / 4B active MoE, Gemma 4 base) | Purpose-built clinical agent model with native FHIR/SQL/Python tool calling; directly tests specialized vs. generalist open models. *(Optional: include `MedGemma 2 E4B` for edge/on-device comparison.)* |
| **Qwen4 35B A3B** | Alibaba (Qwen) | Generalist On-Prem | Dec 3, 2026 | Open weights (35B total / 3B active MoE) | Compact generalist MoE baseline to pair directly against `MedGemma 2 26B MoE` in the hospital self-hosting tier. |
| **GPT-5.5** *(or Claude Opus 5.5)* | OpenAI / Anthropic | Closed Anchor | 2026 | Proprietary | Controlled apples-to-apples frontier reference run on the exact same harness and prompts. |

---

## 4. Phased Execution & Tasks to Accomplish

### Phase 0 — Environment, Data Access & Harness Setup
- Create a single reproducible experiment repository with pinned Python dependencies and structured config files.
- Request and download the `PhysicianBench` FHIR Docker image via Stanford Redivis.
- Pull and verify the `MedAgentBench` HAPI FHIR Docker container.
- Download `openai/healthbench-professional` from Hugging Face and verify schema compatibility with `simple-evals` / `medicalsphere/HealthBench`.
- Stand up local trajectory tracing using `langfuse-lite` (single process + SQLite) or `Inspect AI` (`inspect view`).
- Configure unified OpenAI-compatible model routing (via LiteLLM) for all hosted models, plus local or GPU-hosted serving for `MedGemma 2 26B MoE` (e.g., Ollama / llama.cpp / vLLM / Vertex) if not yet on your primary gateway.

### Phase 1 — Smoke Test & Tool-Calling Verification (10–20 Tasks, 2 Models)
- Run `DeepSeek V4.1 Flash` and `MedGemma 2 26B MoE` (or `Qwen4 35B A3B`) on 10–20 tasks from `MedAgentBench` and `HealthBench Professional`.
- Verify strict JSON/FHIR tool-call formatting, multi-turn state retention, retry/backoff handling, and checkpointed resume-on-error.
- Inspect the smoke-test traces in `langfuse-lite` / `inspect view` to ensure no silent truncation, broken tool schemas, or parser mismatches.

### Phase 2 — Protocol Lock & Full Matrix Execution
- Freeze all experimental knobs across every model:
  - `temperature = 0` (deterministic decoding where supported)
  - Identical system prompts and FHIR tool definitions
  - Identical max-turn limits per benchmark
  - Checkpointed JSONL logging of every raw prompt, tool call, FHIR response, and final output before grading
- Execute the full 8-model matrix across:
  1. `MedAgentBench` (300 tasks)
  2. `HealthBench Professional` (525 tasks)
  3. `PhysicianBench` (100 tasks)

### Phase 3 — Grading & Metric Aggregation
- Run deterministic FHIR graders for `MedAgentBench` (`refsol.py`) and `PhysicianBench` code checkpoints.
- Run official LLM rubric graders for `HealthBench Professional` (`gpt-5.4`, low reasoning effort, length-adjusted) and `PhysicianBench` LLM checkpoints.
- Aggregate `pass@1`, mean rubric scores, per-specialty breakdowns, average tool calls per task, turn-count distributions, and latency.

### Phase 4 — Trajectory Audit & Failure Taxonomy
- Sample and manually inspect failed trajectories across `PhysicianBench` and `MedAgentBench` in `langfuse-lite` / `inspect view`.
- Tag every audited failure with a primary root cause:
  1. **Clinical knowledge gap:** Retrieved the right chart facts, but chose the wrong diagnosis, contraindicated medication, or outdated guideline.
  2. **Safety or critical omission:** Plausible answer that misses a red-flag warning, allergy check, or mandatory follow-up.
  3. **FHIR / tool schema error:** Malformed JSON, wrong FHIR resource type, invalid search parameter, or missing required POST field.
  4. **Incomplete chart retrieval:** Stopped querying after one call and missed relevant labs, medications, or consult notes elsewhere in the EHR.
  5. **Looping or premature stop:** Repeated identical tool calls until max turns, or stopped before executing the required write action.
- *(Optional)* Re-grade a stratified 50–100 task slice of `HealthBench Professional` with a top open-weights judge to compute Cohen's kappa and Spearman rank correlation against `gpt-5.4`.

### Phase 5 — Final Report & Reproducible Artifacts
- Publish cross-benchmark scorecards comparing open frontier, medical-specialized (`MedGemma 2`), compact generalist (`Qwen4 35B A3B`), and closed anchor models.
- Include conversational vs. agentic capability comparisons, failure-taxonomy distributions, and anonymized trace case studies.
- Release evaluation configs, harness scripts, and archived trajectories for reproducibility.

---

## 5. Infrastructure Overview

- **Compute host:** One Linux workstation or VM (8–16 vCPU, 32 GB RAM, 100 GB SSD) running Docker for HAPI FHIR containers and Python eval runners. No local GPU cluster is required for API-hosted open models; a single 80 GB GPU (or quantized local runtime via `llama.cpp` / `Ollama` / `MLX`) can host `MedGemma 2 26B MoE` if self-hosted.
- **Model gateway:** LiteLLM for unified OpenAI-compatible routing, retries, and rate-limit pacing across providers.
- **Observability & storage:** `langfuse-lite` (SQLite) or `Inspect AI` (`inspect view`) + raw local JSONL files so generation and grading stay completely decoupled.

---

## 6. Readiness Checklist

- [x] Finalize core benchmark suite (`PhysicianBench`, `HealthBench Professional`, `MedAgentBench`)
- [x] Finalize December 2026 model matrix (including `MedGemma 2 26B MoE` and closed anchor)
- [x] Obtain `PhysicianBench` FHIR Docker image access via Stanford Redivis (`data/physicianbench-fhir-v1.tar.gz` downloaded & SHA-256 verified)
- [ ] Stand up local Docker HAPI FHIR server and tracing viewer (`langfuse-lite` or `inspect view`)
- [ ] Complete 10–20 task smoke test across 2 models and lock harness config
- [ ] Execute full model matrix and archive raw JSONL trajectories
- [ ] Run official graders, aggregate scorecards, and complete failure-taxonomy audit
