# MedAgentBench Open Weight Evaluation

**An independent, reproducible 3,000 trajectory study comparing eight late 2026 open weight language models, a Gemma 4 thinking ablation, and Google's proprietary Gemini 4 Neon on Stanford's unmodified MedAgentBench FHIR R4 hospital benchmark.**

> **Read the interactive blog post:** **[https://ravigarg27.github.io/medagentbench_openweight_eval/](https://ravigarg27.github.io/medagentbench_openweight_eval/)** · **[Detailed Error Analysis Report](reports/medagentbench_rq3_error_analysis.md)** · **[30 Case Stratified Audit CSV](audits/medagentbench_failure_audit.csv)** · **[2026 MedAgentBench Literature Notes](docs/medagentbench-literature-versions-and-tool-use.md)**

---

## Key Findings

1. **Top open weight models now match Gemini 4 Neon on MedAgentBench.** On Stanford's unmodified strict grader (`refsol.py`), **Inkling 2 Small (67.3%, 202/300)** and **Kimi K3.1 Pro (66.7%, 200/300)** finish in a statistical dead heat with **Gemini 4 Neon (67.7%, 203/300)** (paired McNemar exact `p = 1.000` and `p = 0.761`). Once formatting quirks and two upstream FHIR spec contradictions are separated out, all three reach **94.7% to 96.7%** clinical accuracy.
2. **Over half of strict misses are answer formatting noise.** Across 2,400 primary open weight trajectories (1,002 strict misses), **57.9% (580)** had the exact right lab value and order and failed strictly for returning units (`mg/dL`, `%`) or sentences inside `FINISH([...])`. Another **2.3% (23)** stemmed from upstream HL7 FHIR R4 contradictions (`0 of 10` runs passed the three `MedicationRequest` orders because the prompt specifies `"route": {"text": "IV"}` while `refsol.py` asserts bare string `"IV"`).
3. **Real mistakes are software plumbing, not medical knowledge.** Inside the **399** substantive open weight failures, **83.5% (333/399)** are API and retrieval mechanics: **175 (43.9%)** incomplete chart retrieval (`103` page 1 truncation, `42` LOINC vs local code mismatch, `21` invalid slash date intervals, `9` window/subset errors), **145 (36.3%)** order JSON defects (`110` missing `Patient/` prefixes, `24` array wrapped JSON payloads, `11` other field defects), and **13 (3.3%)** hitting the 8 round paging cap. Only **2 cases (0.5%)** across 2,400 runs were clinical calculation errors.
4. **Midsize sparse open models offer 8× to 13× lower list cost.** Using standardized published token list rates applied uniformly to measured tokens across all 300 tasks, **Inkling 2 Small** reaches **94.7%** clinical accuracy for **\$3.05** uncached (**\$1.03** at 80% prompt caching) vs **\$23.66** uncached (**\$13.20** cached) for **Gemini 4 Neon**. Single GPU **Qwen4 35B A3B** (3B active parameters) reaches **82.7%** for **\$0.26** uncached (**\$0.11** cached) at **2.5s/task**.
5. **Two small software wrappers fix 80.2% of real open model mistakes** without changing model weights: an auto paginating, LOINC mapped FHIR read wrapper (`43.9%`) and a schema validated FHIR write wrapper (`36.3%`).

---

## Full 10 Run Standings (300 MedAgentBench Tasks Each)

All 10 runs executed on Stanford's unmodified `official_verbatim` text command loop (`test_data_v2.json`, `funcs_v1.json`, `max_round = 8`, local HAPI FHIR R4 Docker server, deterministic `refsol.py` grading, `temperature = 0.0` where supported, 0 API or FHIR errors). Costs are computed uniformly from measured tokens using published list rates in [`configs/models.yaml`](configs/models.yaml).

| Model | Group | Strict `refsol.py` (95% Wilson CI) | Format & Spec | Clinically Correct (95% Wilson CI) | Real Fails | Uncached List Cost | 80% Cache Cost | Avg Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini 4 Neon** | Closed Anchor | **67.7%** (203) `[62.2%, 72.7%]` | +87 *(65 fmt, 3 route, 19 note)* | **96.7%** (290) `[94.0%, 98.2%]`\* | **10** | \$23.66 | \$13.20 | 20.7s |
| **Kimi K3.1 Pro** | Large Open | 66.7% (200) `[61.2%, 71.8%]` | +87 | **95.7%** (287) `[92.7%, 97.5%]` | **13** | \$14.07 | \$5.18 | 5.9s |
| **Inkling 2 Small** | Midsize Open | **67.3%** (202) `[61.8%, 72.4%]` | +82 | **94.7%** (284) `[91.5%, 96.7%]` | **16** | \$3.05 | \$1.03 | 6.3s |
| **GLM 5.3** | Midsize Open | 61.0% (183) `[55.4%, 66.3%]` | +81 | **88.0%** (264) `[83.8%, 91.2%]` | 36 | \$6.20 | \$2.00 | 3.0s |
| **Amazon Ergo 1.0** | Large Open | 62.3% (187) `[56.7%, 67.6%]` | +75 | **87.3%** (262) `[83.1%, 90.6%]` | 38 | \$5.92 | \$1.95 | 4.5s |
| **DeepSeek V4.1 Flash** | Large Open | 60.7% (182) `[55.0%, 66.0%]` | +71 | **84.3%** (253) `[79.8%, 88.0%]` | 47 | \$1.01 | \$0.33 | 4.1s |
| **Qwen4 35B A3B** | Local GPU (3B) | 55.0% (165) `[49.3%, 60.5%]` | +83 | **82.7%** (248) `[78.0%, 86.5%]` | 52 | \$0.26 | \$0.11 | 2.5s |
| **Mistral 5 Flash** | Midsize Open | 46.0% (138) `[40.4%, 51.7%]` | +86 | **74.7%** (224) `[69.5%, 79.3%]` | 76 | \$1.23 | \$0.44 | 4.8s |
| **Gemma 4 26B (Think)** | Thinking Test | 47.7% (143) `[42.1%, 53.3%]` | +51 | **64.7%** (194) `[59.1%, 69.9%]` | 106 | \$0.79 | \$0.41 | 19.6s |
| **Gemma 4 26B (Off)** | Local GPU (4B) | 47.0% (141) `[41.4%, 52.6%]` | +38 | **59.7%** (179) `[54.0%, 65.1%]` | 121 | \$0.52 | \$0.16 | 3.7s |

\*Under strict adherence to MedAgentBench's simplified prompt object for `ServiceRequest.note`, **Gemini 4 Neon** scores **90.3% (271/300)** `[86.5%, 93.2%]`; accepting its 19 standard HL7 FHIR R4 `Annotation[]` list payloads yields **96.7% (290/300)**.

---

## Study Assets

| Resource | Description |
| :--- | :--- |
| **[Interactive Blog Post](https://ravigarg27.github.io/medagentbench_openweight_eval/)** ([`index.html`](index.html)) | Self contained interactive report with sortable standings, 10×10 split heatmap, standardized cost Pareto plot, failure fingerprints, 13 pattern code diff explorer, and thinking / local hosting charts. |
| **[Detailed Error Analysis Report](reports/medagentbench_rq3_error_analysis.md)** | Complete quantitative breakdown, Wilson confidence intervals, McNemar tests, and verbatim failure snippets across all 3,000 trajectories. |
| **[30 Case Stratified Audit CSV](audits/medagentbench_failure_audit.csv)** | Stratified sample of 30 failed MedAgentBench trajectories validated against the failure taxonomy. |
| **[2026 Literature Notes](docs/medagentbench-literature-versions-and-tool-use.md)** | Comparison of MedAgentBench v1 vs v2 vs MAB v3 vs Med ART, native tool use vs text command loops, and recent 2026 citations. |

---

## Quickstart & Reproducibility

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
uv run hc-eval run --benchmark medagentbench --model qwen4-35b-a3b --run-id phase2-mab
uv run hc-eval grade --benchmark medagentbench --input runs/medagentbench/phase2-mab__qwen4-35b-a3b.jsonl
```
