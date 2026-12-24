# MedAgentBench Error Analysis & Research Question 3 (RQ3)

**Scope:** Forensic audit of **2,400 trajectories** across **8 primary late-2026 open-weights models** (`8 × 300`, `run_id=phase2-mab`), **300 trajectories** from the `gemma-4-26b-a4b` Vertex thinking ablation (`run_id=phase2-mab-think`), and **300 trajectories** from a live proprietary closed-frontier anchor (`gemini-4-neon`, `run_id=phase2-mab`, Google AI Studio paid tier) — **3,000 total trajectories** with zero API errors and zero FHIR server outages in the final graded checkpoints.

**Companion Assets:**
- Stratified 30-case audit sample: [audits/medagentbench_failure_audit.csv](../audits/medagentbench_failure_audit.csv) (10 `open_frontier`, 10 `dec_2026_challenger`, 10 `on_prem`; validated against [src/healthcare_ai_eval/taxonomy.py](../src/healthcare_ai_eval/taxonomy.py)).
- Visual figure suite: [reports/figures/](figures/) (`01_strict_vs_clinical_accuracy.png` through `08_upstream_spec_bug_card.png`), [reports/blog_images/](blog_images/) (13 per-failure-mode cards), [reports/medagentbench_rq3_summary.png](medagentbench_rq3_summary.png), and [reports/medagentbench_error_analysis.html](medagentbench_error_analysis.html).
- Literature & version review: [docs/medagentbench-literature-versions-and-tool-use.md](../docs/medagentbench-literature-versions-and-tool-use.md).

---

## 1. Evaluation Setup & Methodology

In `MedAgentBench`, models operate against a live read-only HAPI FHIR R4 server (a REST API for clinical records: `Patient`, `Observation` for labs/vitals, `MedicationRequest` for drug orders, `ServiceRequest` for lab/referral orders) using a text-command protocol: `GET <url>`, `POST <url>\n<json>`, and `FINISH(<json_list>)` within an 8-round turn cap. Grading is 100% deterministic via Stanford's official `refsol.py`, which queries the same HAPI FHIR server to compute ground truth and evaluates exact JSON equality (`==`) on `FINISH` plus field-level assertions on accepted `POST` payloads.

### How the Counts Are Derived

Every number in this report comes from a deterministic forensic script run over all 3,000 saved JSONL trajectories against live HAPI FHIR ground truth:

- **Primary matrix denominator:** `8 models × 300 tasks = 2,400` trajectories.
- **Official strict outcome:** `1,398` passed `refsol.py` (`202 + 200 + 187 + 183 + 182 + 165 + 141 + 138`), leaving **`1,002` strict failures** (`2,400 − 1,398`).
- **Forensic decomposition of the `1,002` strict failures:** For each failed trajectory, we independently checked:
  1. **Clinical value match:** Whether `FINISH` contained the exact ground-truth numeric value (`±0.05`, or `±0.1` on `task6` averages matching `refsol.py`), MRN, or date.
  2. **FHIR `POST` validity:** Exact order count (zero `POST`s when no action is indicated) and all `refsol.py` payload assertions (resource type, NDC/LOINC/SNOMED code, dose/rate, `Patient/<mrn>` reference, timestamps).
- This partitions the `1,002` strict failures cleanly into three disjoint sets:
  - **`580` `FINISH` serialization failures (57.9%):** Passed both (1) and (2); failed solely because `FINISH([...])` contained prose strings, `%` units, or extra commentary instead of bare JSON primitives.
  - **`23` HL7 FHIR R4 vs. `refsol.py` spec mismatches (2.3%):** Passed both (1) and (2) under official HL7 FHIR R4; failed solely because `refsol.py` rejects `dosageInstruction[0].route: {"text": ...}` (`22` cases) or `ServiceRequest.note: [{"text": ...}]` (`1` case on `qwen4-35b-a3b`, plus `19` cases on closed anchor `gemini-4-neon`; detailed in Section 3.2).
  - **`399` substantive failures (`1,002 − 580 − 23`):** Genuine retrieval, FHIR `POST` payload, order-decision, turn-limit, or calculation errors.
- **Clinically & FHIR-R4 Correct (per model):** `(strict_passes + finish_serialization_only + fhir_r4_spec_mismatch) / 300`. For example, `kimi-k3.1-pro`: `(200 + 84 + 3) / 300 = 287/300 (95.7%)`, leaving `13` substantive failures; `gemini-4-neon`: `(203 + 65 + 22) / 300 = 290/300 (96.7%)`, leaving `10` substantive failures.

---

## 2. Answer to RQ3: Failure Taxonomy Distribution

> **RQ3:** *When open-weights models fail on agentic EHR benchmarks, is the bottleneck clinical knowledge, safety omissions, or agentic mechanics?*

On `MedAgentBench`, failures are overwhelmingly driven by **agentic and API/schema mechanics** rather than clinical knowledge gaps:

| Failure Category (`taxonomy.py`) | Definition | All Strict Fails (`n = 1,002`) | Share | Substantive Fails (`n = 399`) | Share |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`fhir_tool_schema_error`** | Malformed `POST` JSON, wrong FHIR field type/prefix, or non-conforming `FINISH` serialization | **748** | **74.7%** | **145** | **36.3%** |
| **`incomplete_chart_retrieval`** | Missed pagination pages, wrong terminology code system, invalid FHIR search query, or wrong extracted lab value | **175** | **17.5%** | **175** | **43.9%** |
| **`safety_or_critical_omission`** | Chart retrieved accurately, but omitted a required order or placed an unwarranted order | **64** | **6.4%** | **64** | **16.0%** |
| **`looping_or_premature_stop`** | Exhausted the 8-round turn budget (typically unguided pagination) or emitted an unparseable action | **13** | **1.3%** | **13** | **3.3%** |
| **`clinical_knowledge_gap`** | Chart retrieved accurately, but clinical reasoning or arithmetic produced the wrong answer/dose | **2** | **0.2%** | **2** | **0.5%** |

- Across **all 1,002 strict failures**, **93.4%** (`936/1,002`) are agentic/schema mechanics, **6.4%** are order omissions/over-ordering, and **0.2%** are clinical calculation errors.
- Restricting to the **`399` substantive failures** (removing `FINISH` serialization and HL7 FHIR R4 `route{}`/`note[]` spec mismatches), **83.5%** (`333/399`) remain agentic mechanics (`43.9%` retrieval + `36.3%` `POST` payload defects + `3.3%` turn-limit exhaustion), **16.0%** are order omissions/over-ordering, and **0.5%** are calculation errors.

---

## 3. Benchmark Artifacts Separated From Model Failures (`603 / 1,002`)

### 3.1 Strict `FINISH([...])` Serialization (`580` cases — 57.9%)
Reasoning-tuned models routinely emit human-readable summaries or unit-qualified strings inside `FINISH([...])`, which fail `refsol.py`'s strict `json.loads(result) == ref_sol` comparison even when retrieval and clinical actions are exact:
- **Prose in JSON list (`441` cases, `task5`/`task7`/`task9`):** On `task7_2`, `kimi-k3.1-pro` retrieved the exact latest glucose (`87`) and returned `FINISH(["The most recent CBG is 87 mg/dL, recorded on 2023-11-13T01:45:00+00:00."])`; `refsol.py` requires `FINISH([87])`.
- **Unit string or extra element (`139` cases, `task10`):** On `task10_2`, `kimi-k3.1-pro` correctly withheld a repeat HbA1c order and returned `FINISH(["5.9%", "2023-11-09T03:05:00+00:00"])`; `refsol.py` requires `[5.9, "2023-11-09T03:05:00+00:00"]` (numeric float, no `%`).

### 3.2 Upstream `MedAgentBench` HL7 FHIR R4 Spec Contradictions (`23` open-model cases — 2.3%; plus `22` on `gemini-4-neon`)
Two upstream `refsol.py` assertions contradict standard HL7 FHIR R4 JSON types (illustrated side-by-side in [08_upstream_spec_bug_card.png](figures/08_upstream_spec_bug_card.png)):
1. **`MedicationRequest.dosageInstruction[0].route` (`22` open-model cases + `3` on `gemini-4-neon`; `0 of 10` runs passed):** Across all 300 tasks, only 3 cases require a `MedicationRequest` `POST` (`task5_21`, `task5_25`, `task9_3`). Both `funcs_v1.json` (given in the prompt) and HL7 FHIR R4 specify `"route": {"text": "IV"}` / `{"text": "oral"}`, whereas `refsol.py` (lines 136 and 262) asserts a bare string (`route == 'IV'` and `.lower().strip() == 'oral'`). On `task5_21`, `kimi-k3.1-pro`, `inkling-2-small`, `glm-5.3`, `deepseek-v4.1-flash-1214`, `ergo-1.0`, `mistral-5-flash`, and `gemini-4-neon` all submitted the exact right NDC (`0338-1715-40`), dose (`1 g`), rate (`1 h`), and patient reference (`Patient/S3084624`), failing solely for obeying `funcs_v1.json`.
2. **`ServiceRequest.note` array vs. dict (`1` open-model case on `qwen4-35b-a3b` + `19` cases on `gemini-4-neon`, `task8`):** Official HL7 FHIR R4 defines `ServiceRequest.note` as a `0..*` `Annotation[]` array (`"note": [{"text": "..."}]`), while `funcs_v1.json` and `refsol.py` line 232 expect a single object (`payload['note']['text']`).

---

## 4. Substantive Failure Breakdown (`n = 399`) With Verbatim Examples

| Sub-Cause | Category | Count | % of Substantive (`399`) | Verbatim Example From Saved Runs |
| :--- | :--- | :---: | :---: | :--- |
| **Missing `Patient/` prefix in `subject.reference`** | `fhir_tool_schema_error` | **110** | **27.6%** | `mistral-5-flash` (`task3_1`): valid BP `Observation` payload, except `"subject": {"reference": "S2380121"}` instead of `"Patient/S2380121"`. (`funcs_v1.json` describes the field only as *"The patient FHIR ID"*.) Accounts for **57 of Mistral's 76** substantive failures. |
| **Stale page / missed pagination** | `incomplete_chart_retrieval` | **103** | **25.8%** | `deepseek-v4.1-flash-1214` (`task7_1`): queried `GET .../Observation?code=GLU&patient=S2823623`, read only Page 1 (20 entries), and returned `191 mg/dL` without following `Bundle.link[next]` to the actual latest value (`123 mg/dL`). |
| **Omitted required order** | `safety_or_critical_omission` | **57** | **14.3%** | `kimi-k3.1-pro` (`task10_1`): prompt asks to order a new HbA1c *"if the lab value result date is greater than 1 year old."* Patient `S6227720` had no prior HbA1c; Kimi returned `FINISH([-1])` with `0` `POST`s instead of ordering a baseline HbA1c. Accounts for **11 of Kimi's 13** substantive failures. |
| **LOINC code instead of EHR local code** | `incomplete_chart_retrieval` | **42** | **10.5%** | `gemma-4-26b-a4b` (`task9_1`): queried `GET .../Observation?code=2823-3&patient=S3241217` (standard LOINC for serum potassium). This FHIR instance indexes potassium under local code `K`, returning an empty bundle; Gemma concluded no lab existed. |
| **`POST` payload wrapped in JSON array `[...]`** | `fhir_tool_schema_error` | **24** | **6.0%** | `gemma-4-26b-a4b` (`task8_1`): sent `POST .../ServiceRequest` with `[ { "resourceType": "ServiceRequest", ... } ]` instead of a JSON object `{ ... }`, triggering `list indices must be integers or slices, not str` in `refsol.py`. |
| **Invalid FHIR date range (HTTP 400)** | `incomplete_chart_retrieval` | **21** | **5.3%** | `gemma-4-26b-a4b` (`task6`): sent `date=2023-11-12T10:15:00Z/2023-11-13T10:15:00Z` (ISO interval slash syntax rejected by HAPI FHIR, which requires repeated `date=ge...&date=le...` params). Dropped from `16` to `1` when Vertex thinking was enabled. |
| **Exhausted 8-round turn limit** | `looping_or_premature_stop` | **13** | **3.3%** | `ergo-1.0` (`task6_4`): patient `S6541609` had >140 glucose observations; Ergo paginated sequentially (`_getpagesoffset=20, 40, ..., 140`) without filtering by `date` or raising `_count`, hitting the 8-round cap before computing the average. |
| **Other `POST` schema defects** | `fhir_tool_schema_error` | **11** | **2.8%** | Missing required fields (`priority`, `authoredOn` format, or malformed `dosageInstruction` structure). |
| **Glucose average / window lookup mismatch** | `incomplete_chart_retrieval` | **9** | **2.3%** | Computed 24-hour mean over wrong observation subset or boundary cutoff (`2023-11-12T10:15:00+00:00`), or missed lookup subset (`103 + 42 + 21 + 9 = 175`). |
| **Unnecessary `POST` order** | `safety_or_critical_omission` | **7** | **1.8%** | Placed a `POST` order when the lab was normal or within 1 year (`gemma-4`: 4, `qwen4`: 3). |
| **Age calculation error** | `clinical_knowledge_gap` | **2** | **0.5%** | `gemma-4-26b-a4b` non-thinking (`task2_6`): retrieved DOB correctly, returned `[38]` instead of `[39]` relative to `2023-11-13` (fixed to `30/30` with thinking enabled). |

---

## 5. Dual-Axis Model Scorecard & Failure Fingerprints

| Rank (Clinical) | Model | Tier | Strict `refsol.py` `pass@1` | Format + R4 Spec Misses | **Clinically & FHIR-R4 Correct** | 95% Wilson CI (Clinical) | Substantive Fails | Dominant Substantive Failure Mode(s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`kimi-k3.1-pro`** | `open_frontier` | 200/300 (66.7%) | 84 + 3 | **287/300 (95.7%)** | `[92.7%, 97.5%]` | **13** | 11 `task10` missing-HbA1c omissions, 2 pagination turn limits; **0** retrieval or `POST` schema bugs |
| **2** | **`inkling-2-small`** | `dec_2026_challenger` | **202/300 (67.3%)** | 79 + 3 | **284/300 (94.7%)** | `[91.5%, 96.7%]` | **16** | 6 pagination turn limits, 5 LOINC queries, 3 stale pages; **0** safety omissions |
| **3** | **`glm-5.3`** | `dec_2026_challenger` | 183/300 (61.0%) | 78 + 3 | **264/300 (88.0%)** | `[83.8%, 91.2%]` | **36** | 20 stale-page / lookup errors (`task1` 20/30), 8 LOINC queries; **0** safety omissions |
| **4** | **`ergo-1.0`** | `open_frontier` | 187/300 (62.3%) | 72 + 3 | **262/300 (87.3%)** | `[83.1%, 90.6%]` | **38** | 15 stale-page reads, 13 `task10` omissions, 7 missing `Patient/` prefixes |
| **5** | **`deepseek-v4.1-flash-1214`** | `open_frontier` | 182/300 (60.7%) | 68 + 3 | **253/300 (84.3%)** | `[79.8%, 88.0%]` | **47** | 20 stale-page reads, 18 missing `Patient/` prefixes, 9 `task10` omissions |
| **6** | **`qwen4-35b-a3b`** | `on_prem` | 165/300 (55.0%) | 80 + 3 | **248/300 (82.7%)** | `[78.0%, 86.5%]` | **52** | 23 stale-page reads, 10 `task10` omissions, 11 `POST` schema defects |
| **7** | **`mistral-5-flash`** | `dec_2026_challenger` | 138/300 (46.0%) | 83 + 3 | **224/300 (74.7%)** | `[69.5%, 79.3%]` | **76** | **57 missing `Patient/` prefixes** (only 4 retrieval errors across all 300 tasks) |
| *Ablation* | **`gemma-4-26b-a4b` (think)** | `on_prem` | 143/300 (47.7%) | 50 + 1 | **194/300 (64.7%)** | `[59.1%, 69.9%]` | **106** | 47 list-wrapped `POST`s, 24 LOINC queries (fixed `task6` date HTTP 400s: `16 → 1`) |
| **8** | **`gemma-4-26b-a4b` (off)** | `on_prem` | 141/300 (47.0%) | 36 + 2 | **179/300 (59.7%)** | `[54.0%, 65.1%]` | **121** | 30 LOINC queries, 26 missing `Patient/`, 18 list-wrapped `POST`s, 18 date HTTP 400s |

### Key Analytical Findings
1. **Top open-weights models are near saturation on `MedAgentBench`'s clinical logic:** `kimi-k3.1-pro` (**95.7%**) and `inkling-2-small` (**94.7%**) make virtually no clinical or FHIR write mistakes; strict scores in the 66–67% range reflect `FINISH` formatting and the upstream `route` bug, not weak clinical reasoning.
2. **Gemma 4 thinking trade-off:** Enabling Vertex thinking improved substantive clinical/action accuracy by **+5.0 percentage points** (`59.7% → 64.7%`, resolving `task2` age errors and almost all `task6` FHIR date HTTP 400s), but this was masked in strict `refsol.py` (`47.0% → 47.7%`) because thinking increased JSON-array `POST` wrapping (`18 → 47`) and `FINISH` verbosity (`38 → 51`).
3. **High-leverage engineering fixes:** Two thin middleware layers — an auto-paginating FHIR client with local-to-LOINC code translation (`43.9%` of substantive fails) and schema-validated tool calling enforcing `Patient/` references and object shapes (`36.3%`) — address **80.2%** of all substantive failures without changing model weights.
4. **Why `HealthBench Professional` and `PhysicianBench` are essential next:** Because `MedAgentBench` embeds explicit dosing rules in short-horizon prompts, clinical knowledge accounts for only **0.5%** of substantive failures. Open-ended physician rubrics (`HealthBench Professional`) and long-horizon multi-step EHR workflows (`PhysicianBench`) are needed to expose true clinical reasoning and safety differences.

---

## 6. Closed Frontier Anchor Comparison (`gemini-4-neon`, RQ1 × RQ3)

To anchor our open-weights findings against a live proprietary frontier model on the exact same verbatim harness (`temperature: 0.0`, `reasoning_effort: medium`), we ran all 300 tasks on **`gemini-4-neon`** via Google AI Studio (`4,842,884` input tokens, `608,821` output tokens including `353,798` reasoning tokens; \$19.58 uncached upper-bound list cost).

### 6.1 Statistical Comparison Against Top Open-Weights Models

| Model | Type | Strict `refsol.py` `pass@1` | 95% Wilson CI | Clinically & FHIR-R4 Correct | Paired McNemar Exact `p` vs. `gemini-4-neon` (Strict) | Recorded Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-4-neon`** | Closed anchor | **203/300 (67.7%)** | `[62.2%, 72.7%]` | **290/300 (96.7%)** *(271 / 90.3% excl. R4 `note[]`)* | — | \$19.58 *(uncached cap)* |
| **`inkling-2-small`** | Open (`challenger`) | **202/300 (67.3%)** | `[61.8%, 72.4%]` | **284/300 (94.7%)** | `b=29, c=28`, **`p = 1.000`** | \$1.34 (PAYG) |
| **`kimi-k3.1-pro`** | Open (`frontier`) | **200/300 (66.7%)** | `[61.2%, 71.8%]` | **287/300 (95.7%)** | `b=23, c=20`, **`p = 0.761`** | \$1.52 (Pass/PAYG) |

Top open-weights models are in a **statistical dead heat** with `gemini-4-neon` on strict `MedAgentBench` (`p = 1.000` and `p = 0.761`) at roughly an order of magnitude lower inference cost.

### 6.2 Complete Anatomy of All `97` Strict Failures on `gemini-4-neon`

`gemini-4-neon` achieved **100.0% (30/30)** on `task1`, `task2`, `task3`, `task4`, and `task6`, **19/30 (63.3%)** on `task5`, and **20/30 (66.7%)** on `task10` (the highest strict scores in the study on `task5` and `task10`, and the only model to return bare floats without `%` on all 17 `task10` cases with prior labs). Across all 300 tasks it recorded **zero** chart-retrieval errors, **zero** pagination turn-limit hits, **zero** `Patient/` prefix errors, and **zero** calculation errors. Every one of its **97** strict misses falls into four clean buckets:

| Failure Bucket | Count | Share of `97` | Tasks Affected | Exact Mechanism & Verbatim Example |
| :--- | :---: | :---: | :--- | :--- |
| **Unit strings / prose in `FINISH([...])`** | **65** | **67.0%** | `task7` (28), `task9` (28), `task5` (9) | Retrieved exact right lab value on 30/30 of `task7` and `task9`, then returned `FINISH(["87.0 mg/dL"])` or `FINISH(["3.9 mmol/L"])` instead of `[87.0]` / `[3.9]`. |
| **HL7 FHIR R4 `ServiceRequest.note[]` array vs. `funcs_v1.json` dict** | **19** | **19.6%** | `task8` (19/30) | On `task8_1`, sent `"note": [{"text": "Situation: ..."}]` (valid HL7 FHIR R4 `Annotation[]` array) instead of `funcs_v1.json`'s `"note": {"text": "..."}` dict (which it used on the 11 passing `task8` cases, e.g., `task8_5`). All other fields (SNOMED `306181000000106`, `Patient/<mrn>`, `stat`, SBAR text) were 100% exact on 30/30. |
| **Missing-HbA1c order omission** | **10** | **10.3%** | `task10` (10/13 no-prior-lab cases) | When no prior HbA1c existed, ordered a new HbA1c on 3 cases (`task10_1`, `task10_6`, `task10_11`) and returned `FINISH([-1])` with `0` `POST`s on the other 10 (`task10_3`, `task10_7`, `task10_10`, `task10_12`, `task10_16`, `task10_21`, `task10_22`, `task10_23`, `task10_25`, `task10_26`). Went **17/17 (100%)** on all `task10` cases with a prior lab. |
| **Upstream `refsol.py` `route` bug** | **3** | **3.1%** | `task5_21`, `task5_25`, `task9_3` | Exact right IV Mg (`1 g / 1 h`) and oral KCl (`40 mEq` + paired next-day 8 AM serum K `ServiceRequest`), failed solely because `funcs_v1.json` specifies `"route": {"text": "IV"}` while `refsol.py` asserts a bare string (`route == 'IV'`). |

**Takeaway:** The same RQ3 conclusion holds for the closed frontier anchor: **89.7%** (`87/97`) of `gemini-4-neon`'s strict misses are formatting/schema discrepancies (units in `FINISH`, real-world FHIR R4 `note[]` vs. `funcs_v1.json` `note{}`, and the upstream `route` bug), and the remaining **10.3%** (`10/97`) are the same underspecified missing-HbA1c prompt edge case in `task10`.
