# MedAgentBench: Literature Review, Version Comparison, and Native Tool-Use Analysis

> **Compiled:** December 24, 2026  
> **Scope:** Consolidated synthesis of three research threads supporting the `healthcare_ai_eval` project:
> 1. **MedAgentBench Repository, Frontier Lab Results & Recent Citations** ([conversation](conversation://00db1270-17a4-454b-9858-3f74c156777a))
> 2. **Comparing Version Differences (v1, v2, v3 & Med-ART) vs. Local Experiments** ([conversation](conversation://74ba0982-65a0-41f4-b18e-3ec11a7b6bc3))
> 3. **Native Tool Use, Strict Grading & Experimental Methodology Comparison** ([conversation](conversation://3728b12e-6b9f-4b72-92ae-373a0f3ed795))

---

## 1. Benchmark Overview, Official Repositories & Citation Impact

**MedAgentBench** (Stanford Machine Learning Group) is a foundational interactive benchmark for evaluating LLM agents on multi-step clinical workflows inside a FHIR-compliant virtual Electronic Health Record (EHR) environment—moving beyond static multiple-choice medical QA (e.g., USMLE) toward active patient lookup, clinical calculation, and order placement.

* **Original Paper:** *MedAgentBench: A Realistic Virtual EHR Environment to Benchmark Medical LLM Agents* — Yixing Jiang, Kameron C. Black, Gloria Geng, Danny Park, James Zou, Andrew Y. Ng, Jonathan H. Chen ([arXiv:2501.14654](https://arxiv.org/abs/2501.14654), published in *NEJM AI*, 2025; DOI: `10.1056/AIdbp2500144`).
* **Citations:** **366 citations** on Google Scholar (as of December 2026).
* **Core Environment:** 100 de-identified realistic patient profiles (>700,000 data elements derived from Stanford STARR) served via a local HAPI FHIR R4 Docker image (`jyxsu6/medagentbench:latest`), built on top of `AgentBench`.
* **Repositories & Assets Across Versions:**
  * **MedAgentBench v1 (original Stanford benchmark):** [github.com/stanfordmlgroup/MedAgentBench](https://github.com/stanfordmlgroup/MedAgentBench) (dev fork: [github.com/stanfordmlgroup/MedAgentBench-dev](https://github.com/stanfordmlgroup/MedAgentBench-dev)). Contains `data/medagentbench/test_data_v2.json` (300 tasks), `funcs_v1.json` (9 FHIR endpoints), and README instructions for downloading `refsol.py` from Stanford Box.
  * **MedAgentBench v2 (PSB 2026 — Eric Chen et al.):** [github.com/ericoericochen/medagentbenchv2](https://github.com/ericoericochen/medagentbenchv2). Contains the upgraded v2 agent scaffold (structured EHR tools, calculator, output formatter, memory module) and 300 new multi-step tasks running on the same Stanford HAPI FHIR backend.
  * **MedAgentBench-v3 / MAB-v3 (Centific Research Lab — Mantravadi et al., Jul 2026):** Introduced in [arXiv:2607.01470](https://arxiv.org/abs/2607.01470) and *Rethinking MedAgentBench* (OpenReview / ACM CAIS RLEval Workshop). **The full 508-task `MAB-v3` dataset and patched verifier codebase do not appear to be publicly released** on GitHub, Hugging Face, Zenodo, or in arXiv/OpenReview metadata (worth checking the PDF appendix or contacting Centific Research Lab for access).
  * **Related Public Centific FHIR Benchmark (`Med-ART`):** [`CentificResearchLab/Med-ART_Clinical_Agent_EHR_Dataset`](https://huggingface.co/datasets/CentificResearchLab/Med-ART_Clinical_Agent_EHR_Dataset) on [huggingface.co/CentificResearchLab](https://huggingface.co/CentificResearchLab) — a public 120-task stratified sample from Centific's separate **ART v2** benchmark ([arXiv:2601.08988](https://arxiv.org/abs/2601.08988)).

---

## 2. Frontier Lab Reports & Most Important 2026 Results

### 2.1 Most Recent Frontier Lab Reports

| Lab | Date | Announcement / Source | Models & Reported MedAgentBench Scores | Harness / Methodology Disclosure |
| :--- | :--- | :--- | :--- | :--- |
| **Google Research** *(most recent)* | **Dec 3, 2026** | *Introducing MedGemma 2* (`research.google/blog`) & HF model cards (`google/medgemma-2-26B-A4B-it`, `google/medgemma-2-E4B-it`) | **MedGemma 2 26B MoE:** **86.3%** (vs. **81.3%** base Gemma 4 26B)<br>**MedGemma 2 E4B:** **53.3%** (vs. **48.7%** base Gemma 4 E4B) | Highlights **native tool calling** & lightweight agentic harness; exact MedAgentBench harness/adapter code is **not public**. |
| **Anthropic** | **Jan 2026** | *Advancing Claude in healthcare and the life sciences* ([anthropic.com](https://www.anthropic.com/news/healthcare-life-sciences)); secondary coverage (R&D World Online, Flobotics) | **Claude Opus 4.5:** **92.3%**<br>**Claude Sonnet 4.5:** **91.0%**<br>*(vs. Claude 3.5 Sonnet v2 baseline of 69.67% in Jan 2025)* | Confirmed **extended thinking (64k budget)** + **native tool use**. Harness/prompts **not public**; note Anthropic docs also associate 92.3% with multi-agent/subagent Opus 4.5 runs. |
| **OpenAI** | *(Not officially reported)* | GPT-5.2 & ChatGPT Health releases did not publish official MedAgentBench numbers | Independently evaluated by MedicalSphere.ai (see below) | Evaluated externally under strict vs. format-adjusted harnesses. |

### 2.2 Key 2026 Empirical Results Across the Ecosystem

1. **Open-Weights Catch-Up & System Design Gains (v1/v2):**
   * On v1, Google's **MedGemma 2 26B MoE** (activating ~4B parameters/token) reached **86.3%** (+5.0 pp over base Gemma 4 26B), demonstrating that domain post-training with native tool calling closes much of the gap with proprietary frontier models.
   * **MedAgentBench v2** (*PSB 2026*, Eric Chen et al.) showed that replacing raw HTTP commands with structured EHR tools, a sandboxed Python calculator (`math`/`datetime`/`decimal`), an output-formatting tool, Chain-of-Thought planning prompts, and a failure-learning memory module pushed GPT-4-era agents (e.g., GPT-4.1) to **91%–98%**—though later audits showed v2 scores were partially inflated by a 41.7% no-action floor.
2. **Strict vs. Format-Adjusted Audits on Frontier Models (MedicalSphere.ai, 2026):**
   * **GPT-5.2:** **77.7% raw** (233/300) vs. **95.0% adjusted** (285/300; **52** format-only errors).
   * **GPT-5.4:** **80.7% raw** (242/300) vs. **92.3% adjusted** (277/300; **35** format-only errors). While GPT-5.4 improved lookup formatting (e.g., Task 7 glucose retrieval 67% → 96%), its adjusted score dropped -2.7 pp due to functional regressions on action-heavy order placement (Task 10).
   * **Claude Opus 4.6 & Sonnet 4.6:** Format-only errors accounted for **~61%** of Opus 4.6's failures and **~60%** of Sonnet 4.6's failures (compared to ~78%–79% on earlier Opus 4.5 and GPT-5.2 strict runs).
3. **Forensic Audit & MedAgentBench-v3 Results (Centific Research Lab, Jul 2026):**
   * Auditing v1 and v2 exposed severe evaluation artifacts (41.7% do-nothing ceiling on v2, 70%–97% no-action skew, undocumented format constraints, and wall-clock date bugs).
   * On the corrected 508-task **MAB-v3** (8.9% do-nothing floor), frontier models drop to **50%–79% overall** (+27 to +70 pp net above baseline), led by **GPT-5.5 (78.7%)** and **Gemini 3.1 Pro (78.1%)**.
   * On **Qwen3-8B** trained on MAB-v3, pure RL from world feedback (**GRPO**) reached only **18.2% pass@1**, lagging rule-based **SFT (34.1% pass@1)** by **15.9 pp**.
4. **Action-Level Instability & Grader Blind Spots (Sep–Nov 2026):**
   * Repeated identical-input runs (`arXiv:2609.13582`) revealed widespread order, dosage, and omission divergence hidden behind identical pass/fail scores.
   * Fault-injection auditing (`arXiv:2611.33012`) showed original graders can accept trajectories that skip critical lab checks, while hybrid EHR-grounded LLM judges + rule-based checkers catch up to **97%** of injected clinical faults.

---

## 3. Comparing MedAgentBench Versions (v1, v2, v3 & Med-ART)

### 3.1 Which Version Our Workspace Experiments Ran On

All `phase2-mab` experiments in this workspace ran on **MedAgentBench v1** (the original Stanford *NEJM AI* / `arXiv:2501.14654` benchmark, 300 tasks across 10 categories) — **not** Eric Chen et al.'s PSB 2026 MedAgentBench v2 paper or Centific's MedAgentBench-v3.

* **Critical filename disambiguation:** Inside `external/MedAgentBench/data/medagentbench/`:
  * `test_data_v1.json` is an early **100-task subset** (`task1_1`..`task10_10`).
  * `test_data_v2.json` is the **official 300-task dataset of the original MedAgentBench v1 paper** (`task1_1`..`task10_30`), paired with `funcs_v1.json` and `refsol.py`.
* Both Stanford's official config (`external/MedAgentBench/configs/tasks/medagentbench.yaml`) and our workspace runner (`src/healthcare_ai_eval/runners/medagentbench.py`, `configs/benchmarks.yaml`) load `test_data_v2.json` with the verbatim v1 text-command `GET`/`POST`/`FINISH([...])` loop (`max_round: 8`) and deterministic `refsol.py` grader.
* Notably, our forensic error analysis (`reports/medagentbench_rq3_error_analysis.md`) **independently identified the exact same v1 `task5`/`task9` `route` grader bug** (`funcs_v1.json` specifying FHIR R4 `CodeableConcept` vs. `refsol.py` asserting bare string `'IV'`/`'oral'`) and strict `FINISH([...])` formatting failures that Centific later documented when constructing v3.

### 3.2 Side-by-Side Comparison: v1 vs. v2 vs. v3

| Dimension | **MedAgentBench v1** (Stanford, Jan 2025, *NEJM AI*) | **MedAgentBench v2** (Eric Chen et al., Stanford/MIT, *PSB 2026*) | **MedAgentBench-v3 / MAB-v3** (Centific Research Lab, Jul 2026, `arXiv:2607.01470`) |
| :--- | :--- | :--- | :--- |
| **Tasks & Categories** | **300 tasks** across **10 categories** (`task1`–`task10`: MRN lookup, age, vitals/BP, Mg/K replacement, glucose, referrals, HbA1c). | **300 new tasks** across **10 new multi-step clinical categories** (e.g., longitudinal CT follow-ups) on the same Stanford patient cohort. | **508 audited & rebalanced tasks** across **20 task types** (463 action-required, 45 no-action; combining & fixing v1 + v2 task families). |
| **Agent / Tool Interface** | Raw text-parsed `GET`/`POST`/`FINISH([...])` over 9 FHIR endpoints (`funcs_v1.json`), 8-round cap. | Upgraded agent scaffold: structured EHR tool wrappers (no raw HTTP), sandboxed Python calculator (`math`/`datetime`/`decimal`), output-formatting tool, CoT/planning prompt, failure-learning memory. | Clean **Reinforcement Learning from World Feedback (RLWF)** and evaluation environment over offline FHIR with patched rule-based verifiers. |
| **"Do-Nothing" (Silent-Finish) Ceiling** | **5.3%** | **41.7%** (severe cohort imbalance: 70%–97% of instances in several task types mapped to no-action). | **8.9%** (enforced strict **1:1 action / no-action** balance across conditional branches). |
| **Known Bugs / Fixes** | Undocumented formatting constraints (`FINISH([...])` exact JSON; `task5`/`task9` `route` string vs. `CodeableConcept` contradiction). | Wall-clock bug in `v2-T1` (12-month follow-up window anchored to real calendar time instead of scenario date) + undocumented format rules (`v2-T3`). | **Frozen scenario timestamps**, patched graders/schemas, explicit code/format taxonomy, balanced branches. |
| **Typical Frontier Scores** | ~69.7% (2025) → ~86%–92% (lab-reported 2026); ~67%–81% strict raw / ~92%–96% format-adjusted. | 91%–98% with v2's memory + tool scaffold (inflated in part by the 41.7% no-action floor). | **50%–79%** for frontier models (Qwen3-8B: 18.2% pure GRPO RL vs. 34.1% rule-based SFT). |
| **Public Availability** | Public: `stanfordmlgroup/MedAgentBench` + Docker + Box `refsol.py`. | Public: `ericoericochen/medagentbenchv2`. | **Not publicly released** (papers only; related 120-task `Med-ART` dataset is public on HF). |

### 3.3 Detailed Findings of Centific's Two MAB-v3 Papers

1. ***World Feedback for Clinical Agents: Diagnosing RL in FHIR Environments*** (Mantravadi, Rajgarhia, Desikan, Mukherji — Jul 2026, [arXiv:2607.01470](https://arxiv.org/abs/2607.01470), ICML 2026):
   * **Problem:** Evaluates **Reinforcement Learning from World Feedback (RLWF)**—using deterministic SME-encoded verifiers over offline FHIR rollouts instead of per-episode human annotations.
   * **Why v1/v2 broke RL:** v2's **41.7% silent-finish ceiling** makes *inaction* the dominant low-effort RL policy, starving active exploration of reward signal. Rebalancing into **MAB-v3 (508 tasks)** cuts the silent-finish ceiling to **8.9%**.
   * **GRPO vs. SFT on Qwen3-8B (MAB-v3 `pass@1`):** Pure RL (**GRPO** from base model) achieved **18.2%** vs. **34.1%** for rule-based **SFT (Programmatic Distillation)**—a **15.9 pp gap**.
   * **Two structural bottlenecks explaining the gap:**
     1. *Capability ceiling:* **10 of 20** task types yield **0% base pass rate**, giving GRPO zero reward gradient during exploration.
     2. *Format-knowledge barrier:* **3 of 20** task types require exact clinical/FHIR codes (e.g., NDC/SNOMED/billing codes) that cannot be guessed via trial-and-error rollouts.
   * **Prescriptive taxonomy (*Decision / Format-Knowledge / Lookup*):** Use **SFT** (programmatic distillation) to inject exact clinical codes/schemas and clear 0% capability floors; use **RL (GRPO)** from world feedback for **Decision** tasks (multi-turn conditional logic and clinical thresholds). An **SFT + RL hybrid** is required.

2. ***Rethinking MedAgentBench: A Framework for Fair Medical LLM Agent Evaluation*** (Mantravadi, Desikan, Mukherji — OpenReview, ACM CAIS RLEval Workshop):
   * **Four audited flaws in v1/v2:** (1) 70%–97% no-action cohort skew in v2, (2) 41.7% v2 (vs. 5.3% v1) silent-finish inflation, (3) undocumented grader format rules in v1 T5/T9 & v2 T3 causing 0% pass rates on clinically correct answers, and (4) `v2-T1` wall-clock dependency breaking cross-year reproducibility.
   * **Frontier performance on MAB-v3:** Frontier models score **50%–79% overall** (+27 to +70 pp net over the 8.9% do-nothing baseline). **GPT-5.5** led overall at **78.7%** (**77.3%** action branch), followed closely by **Gemini 3.1 Pro** at **78.1%** overall (highest on no-action at **95.6%**).
   * **Hidden clinical calibration gap:** Top frontier models show a **15–20 pp gap** between *no-action* and *action* accuracy, masking over-/under-prescribing tendencies behind aggregate scores. **GPT-4o** was the most uniformly calibrated across branches (**68.9%** no-action vs. **74.7%** action).

### 3.4 How the Public 120-Task `Med-ART` Dataset Differs From v1 & v2

[`CentificResearchLab/Med-ART_Clinical_Agent_EHR_Dataset`](https://huggingface.co/datasets/CentificResearchLab/Med-ART_Clinical_Agent_EHR_Dataset) is a **separate, programmatically generated benchmark**—not a subset of MedAgentBench v1's 300 tasks or v2's 300 tasks:

* **Origin:** A **120-task stratified public sample** from **ART v2**, introduced in *ART: Action-based Reasoning Task Benchmarking for Medical AI Agents* (Mantravadi, Dalmia, Mukherji — Jan 2026, [arXiv:2601.08988](https://arxiv.org/abs/2601.08988)).
* **Construction:** Unlike v1 and v2's physician-authored task templates, ART uses a 4-stage automated pipeline (*scenario identification → programmatic task generation → quality audit → AgentBench/FHIR execution*) over real FHIR records.
* **Clinical focus:** Engineered specifically to expose **data retrieval failures**, **multi-record aggregation/calculation errors** (28%–64% error rates even after retrieval prompt refinement), and **conditional/threshold logic misjudgments** (32%–38% error rates), with deterministic grading on `MedicationRequest`/`ServiceRequest` payloads (resource types, patient references, codes, tiered doses, temporal triggers).

---

## 4. Native Tool Use, Strict Checking & Comparison With Our Experiments

### 4.1 Did Google & Anthropic Use Native Tool Use and Strict `refsol.py` Checking?

* **Native Tool Use:**
  * **Anthropic (Claude Opus 4.5 / Sonnet 4.5, Jan 2026): Yes.** Official announcement explicitly states Claude 4.5 healthcare/life-sciences evaluations (including MedAgentBench and MedCalc) ran with **extended thinking (64k token budget)** and **native tool use**.
  * **Google (MedGemma 2 / Gemma 4, Dec 2026): Almost certainly yes**, though the exact harness script is unpublished. Google explicitly positions MedGemma 2 around newly added **native tool calling** (unlike MedGemma 1.5) and reports MedAgentBench inside its native tool-use evaluations.
  * **Empirical clue from our own runs:** In our strict verbatim text-command runs (`reports/medagentbench_rq3_error_analysis.md`), `gemma-4-26b-a4b` scored **47.0%** (no thinking) and **47.7%** (thinking) on strict `refsol.py`—and **59.7% / 64.7%** even on relaxed "Clinical & Action Exact"—compared to Google's **81.3%** for Gemma 4 26B. This **~34-point gap** strongly indicates Google's harness differs substantially from Stanford's verbatim text-command loop (e.g., native function calling, structured tool schemas, and/or higher turn limits and output-formatting guidance).
* **Strict `refsol.py` Checking:**
  * **Neither Google nor Anthropic has publicly confirmed running Stanford's unmodified `refsol.py` verbatim** or open-sourced its MedAgentBench adapter/grader.
  * Both report binary task success rate (%) with no mention of an LLM judge, **but unmodified `refsol.py` cannot grade native tool calls directly without a translation adapter**:
    * `refsol.py` slices `result` literally from `FINISH(...)` and asserts exact JSON equality (`json.loads(result) == ref_sol`), and
    * parses `POST` payloads out of plain-text `agent` turns (`POST <url>\n<json>`) immediately followed by `"POST request accepted..."` in `session.history`.
  * **Why strict verbatim `refsol.py` scores are systematically lower everywhere:**
    * In our 2,400-trajectory primary audit (`reports/medagentbench_rq3_error_analysis.md`), **57.9% (580/1,002)** of all strict failures were purely `FINISH([...])` serialization formatting (prose or `%` units inside the JSON list), and **0 of 9 models** passed the 3 `MedicationRequest` tasks (`task5_21`, `task5_25`, `task9_3`) because `refsol.py` contradicts `funcs_v1.json` on `dosageInstruction[0].route`.
    * On our exact verbatim harness, **`gemini-4-neon`** scored **67.7% strict** vs. **90.3% clinical/action exact** (**96.7%** allowing FHIR R4 `note[]`), while **`kimi-k3.1-pro`** scored **66.7% strict** vs. **95.7% clinical/action exact** and **`inkling-2-small`** scored **67.3% strict** vs. **94.7% clinical/action exact**—putting top open-weights models in a statistical dead heat with `gemini-4-neon` (`p = 1.000` and `p = 0.761`, paired McNemar).
    * Independent strict-harness audits (MedicalSphere.ai) replicate this exact ~12–17 pp strict-vs-adjusted gap on GPT-5.2, GPT-5.4, and Claude 4.6.
  * **Bottom line:** Google's published **81.3% / 86.3%** and Anthropic's **91% / 92.3%** are **not apples-to-apples** with strict `official_verbatim` `refsol.py` scores; native function calling eliminates large classes of `POST` JSON-shape and `FINISH` serialization failures.

### 4.2 Native Tool Use vs. Our `official_verbatim` MedAgentBench Harness

**Native tool use (structured function calling)** passes formal JSON Schema declarations via the API's `tools` / `function_declarations` parameter. Models post-trained with dedicated tool-call control tokens/grammars emit structured `tool_calls` / `tool_use` objects and receive structured `role="tool"` / `tool_result` responses. *(In our workspace, **PhysicianBench** uses this paradigm via `agent/tool_registry.py`; see `docs/harness-architecture-comparison.md`.)*

By contrast, our **MedAgentBench** experiments faithfully replicate Stanford's **text-command protocol** (`src/healthcare_ai_eval/runners/medagentbench.py`, matching `external/MedAgentBench/src/server/tasks/medagentbench/__init__.py`):

| Dimension | Native Tool Use (Structured Function Calling) | Our MedAgentBench Experiments (`official_verbatim`) |
| :--- | :--- | :--- |
| **Tool Declaration** | Passed via API `tools` / `function_declarations` with typed JSON Schemas (names, required fields, types, nested objects). | No `tools` API field; `funcs_v1.json` is dumped as plain JSON text inside a single `role="user"` prompt. |
| **Invocation Mechanism** | Structured `tool_calls` / `tool_use` payloads emitted via post-trained tool tokens/grammars (often schema-validated or constrained-decoded). | Raw assistant text that must begin *literally* with `GET <url>`, `POST <url>\n<json>`, or `FINISH([...])` with zero surrounding prose. |
| **Response Channel** | Dedicated `role="tool"` / `tool_result` message tied to a `tool_call_id`. | Appended as a plain `role="user"` message (`"Here is the response from the GET request:..."`). |
| **Parallelism & Turn Cap** | Supports parallel tool calls per turn and flexible step budgets (e.g., PhysicianBench defaults up to 200 turns). | Strictly **1 call per turn** with a hard **`max_round = 8`** cap. |
| **Failure Handling** | Validation/schema errors return structured tool errors allowing next-turn self-correction; prose explanations do not crash execution. | Any assistant output not starting with `GET`, `POST`, or `FINISH(` (after stripping `` ```tool_code `` fences) **immediately aborts the task** as `INVALID_ACTION`. |
| **Impact on Observed Failures** | Typed arguments (e.g., `patient_id` auto-prefixed to `Patient/<id>`, typed object schemas, typed `finish(answers: list[float\|str])`) directly prevent most serialization/schema errors. | Drives the majority of strict failures in our audit: **580** `FINISH` prose/unit errors, **110** missing `Patient/` prefixes, **24–47** array-wrapped `POST` payloads (`[...]`), and **21** invalid FHIR date query strings. |

---

## 5. Summary of Recent Citing Literature (May–November 2026)

| Date | Paper & Authors | Venue / ID | Core Contribution & MedAgentBench Findings |
| :--- | :--- | :--- | :--- |
| **Nov 2026** | *Can LLM Judges Catch Unsafe Clinical Actions? A Fault-Injection Study* — Neda Ghafouri | [arXiv:2611.33012](https://arxiv.org/abs/2611.33012) | Injects **416 controlled clinical errors** (8 categories) into MedAgentBench trajectories to audit LLM-as-a-judge safety monitors. Final-answer-only judges falsely flag ~56% of valid trajectories; adding EHR evidence boosts detection (+0.39); showing agent chain-of-thought *hurts* detection of wrong reported values (-0.18); original graders miss skipped lab checks; hybrid EHR-grounded LLM + rule-based checkers catch up to **97%** of faults. |
| **Sep 2026** | *Same Patient, Different Order: Action-Level Reliability of Clinical LLM Agents Under Repeated Runs* — Bellibatlu, Singh, Han, Zhang | [arXiv:2609.13582](https://arxiv.org/abs/2609.13582) | Runs **1,000 identical-input replays** across 50 MedAgentBench tasks ("same-input rerun"). All 43 ordering groups for an 8B model (T=0.7) varied across 5 identical runs (orders, dosages, omissions), often masked behind identical pass/fail scores; also exposes cases where backend EHR server rejections were silently reported as successes. |
| **Jul 2026** | *LLM-as-a-Verifier: A General-Purpose Verification Framework* — Kwok et al. (Stanford / UC Berkeley / NVIDIA) | [arXiv:2607.05391](https://arxiv.org/abs/2607.05391) | Introduces a fine-grained general-purpose agent trajectory verification framework and evaluates it on MedAgentBench (achieving **73.3%**). |
| **Jul 2026** | *World Feedback for Clinical Agents: Diagnosing RL in FHIR Environments* & *Rethinking MedAgentBench* — Mantravadi, Rajgarhia, Desikan, Mukherji (Centific Research Lab) | [arXiv:2607.01470](https://arxiv.org/abs/2607.01470) / ICML 2026 & OpenReview (ACM CAIS RLEval) | Audits v1/v2 flaws, releases corrected 508-task **MedAgentBench-v3** (8.9% do-nothing floor; frontier models 50%–79%; 15–20 pp action/no-action calibration gap), and diagnoses GRPO vs. SFT bottlenecks in FHIR RL. |
| **Jun 2026** | *Autoformalization of Agent Instructions into Policy-as-Code* — Mondl et al. | [arXiv:2606.26649](https://arxiv.org/abs/2606.26649) (ICML 2026 AIWILD Workshop) | Uses MedAgentBench to evaluate translating natural-language clinical agent instructions into formal **Cedar Policy Language** rules for enforceable runtime safety governance. |
| **May 2026** | *$\chi$-Bench (CHI-Bench): Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?* | [arXiv:2605.16679](https://arxiv.org/abs/2605.16679) | Cites MedAgentBench as the clinical EHR baseline and expands to enterprise multi-role operations (prior authorization, payer UM, population health) across 20 MCP-connected apps and 1,200+ policy docs, where frontier agents resolve at most **~28%**. |
| **Jan 2026** | *ART: Action-based Reasoning Task Benchmarking for Medical AI Agents* — Mantravadi, Dalmia, Mukherji | [arXiv:2601.08988](https://arxiv.org/abs/2601.08988) | Programmatically constructs FHIR action-based reasoning tasks targeting retrieval, temporal aggregation (28%–64% error rates), and conditional threshold logic (32%–38% error rates); 120-task ART v2 sample is public on Hugging Face. |

---

## 6. Takeaways & Implications for `healthcare_ai_eval`

1. **Always disclose harness parity when citing lab numbers:** Do not directly compare our strict `official_verbatim` `refsol.py` MedAgentBench scores (e.g., `gemma-4-26b-a4b` at 47.0%–47.7%, `gemini-4-neon` at 67.7%, `inkling-2-small` at 67.3%, `kimi-k3.1-pro` at 66.7%) against Google's 81.3%/86.3% or Anthropic's 91%/92.3% without flagging that those labs used native tool calling and unpublished adapters/graders.
2. **Independent validation of our RQ3 findings:** Our audit finding that **57.9%** of strict failures are `FINISH` formatting errors, **0/9 models** pass the broken `route` tasks, and **80.3%** of substantive failures are harness/schema issues aligns directly with MedicalSphere.ai's 2026 frontier audits (60%–79% format-only failures) and Centific's v1/v2 forensic audit.
3. **Why moving to `HealthBench Professional` & `PhysicianBench` is the right next step:** Because MedAgentBench v1 embeds explicit dosing rules in short 8-turn prompts and suffers from text-command serialization noise, clinical knowledge explains only **0.5%** of substantive failures. Running **HealthBench Professional** (525 physician-rubric conversations) and **PhysicianBench** (100 long-horizon native-tool FHIR workflows, 670 checkpoints) directly tests true clinical reasoning, native tool orchestration, and safety.
4. **Optional extensions if we want deeper FHIR agent coverage:**
   * **Native-tool ablation on MedAgentBench:** Wrapping the 9 FHIR endpoints + `finish` as typed native tool calls (translating back to `refsol.py` format) would directly quantify the text-command vs. native-tool gap (e.g., explaining the 47.7% vs. 81.3% Gemma 4 26B gap).
   * **Public FHIR reasoning expansion:** Add Centific's public 120-task [`Med-ART`](https://huggingface.co/datasets/CentificResearchLab/Med-ART_Clinical_Agent_EHR_Dataset) dataset, or construct a v3-style balanced evaluation by combining v1 + `ericoericochen/medagentbenchv2` with a frozen scenario clock (`v2-T1` fix), patched `route` assertions, and stratified action/no-action reporting.
   * **Reliability & safety checks:** Incorporate multi-run action stability (`pass^k` / order-level consistency, per `arXiv:2609.13582`) and EHR-grounded judge verification (per `arXiv:2611.33012`) in Phase 3–4 analyses.
