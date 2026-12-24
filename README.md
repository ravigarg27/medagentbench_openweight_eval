# Open-Weights Healthcare AI Evaluation

Independent evaluation harness and experiment scaffolding for benchmarking late-2026 open-weights language models—both frontier generalists and compact, hospital-deployable medical models—across agentic EHR workflows and clinician-grade medical reasoning.

> **Current status:** Phase 0 setup + **MedAgentBench** (verbatim runner + deterministic `refsol.py` grader + CLI `smoke-test`/`run`/`grade`) and **HealthBench Professional** (runner + schema/Batch API adapter) implemented. Execution is structured **MedAgentBench-first** (zero LLM judge) -> HealthBench Professional -> PhysicianBench.

## Key Documents

- **Evaluation Plan:** [open-weights-healthcare-ai-eval-plan.md](open-weights-healthcare-ai-eval-plan.md) — research questions, core benchmarks (`PhysicianBench`, `HealthBench Professional`, `MedAgentBench`), December 2026 model matrix, and Phase 0–5 plan.
- **Concerns & Risks:** [docs/evaluation-concerns-and-risks.md](docs/evaluation-concerns-and-risks.md) — compliance, DUA, experimental-control, statistical, judge-bias, and budget risks to resolve before locking Phase 2.
- **Harness Deep-Dive:** [docs/harness-architecture-comparison.md](docs/harness-architecture-comparison.md) — detailed technical comparison of `PhysicianBench`, `MedAgentBench`, and `HealthBench Professional` (prompts, tools, context management, grading, and `official_verbatim` notes).
- **Infrastructure Setup:** [infra/README.md](infra/README.md) — Docker FHIR setup, local serving notes, and tracing viewer options.

## Repository Layout

```text
healthcare_ai_eval/
├── open-weights-healthcare-ai-eval-plan.md   # Primary evaluation plan
├── docs/
│   ├── evaluation-concerns-and-risks.md      # Pre-run risks, gaps, and decision checklist
│   └── harness-architecture-comparison.md    # Technical comparison of all 3 official harnesses
├── configs/
│   ├── models.yaml                           # Model matrix, routes, decoding & ZDR flags
│   ├── benchmarks.yaml                       # Benchmark metadata, FHIR reset & DUA flags
│   ├── protocol.yaml                         # Locked protocol knobs & failure taxonomy
│   └── litellm_config.example.yaml           # Starter LiteLLM routing template
├── infra/
│   ├── docker-compose.fhir.yml               # Starter HAPI FHIR Compose template
│   └── README.md                             # Local serving & container checklist
├── src/healthcare_ai_eval/
│   ├── cli.py                                # `hc-eval` entrypoint (`status`, `smoke-test`, `run`, `grade`, `convert-healthbench`, `export-traces`)
│   ├── llm_client.py                         # Shared OpenAI-compatible routing, ZDR payload, retry, reasoning & cost helpers
│   ├── healthbench_adapter.py                # HF -> simple-evals converter & OpenAI Batch API exporter
│   ├── schemas.py                            # Trajectory, grading & audit dataclasses + `trace_id` & JSONL I/O
│   ├── tracing.py                            # Local trace sinks, DUA privacy guard & offline HTML viewer
│   ├── taxonomy.py                           # Phase 4 failure categories & validation
│   ├── metrics.py                            # Wilson CI, pass^k, McNemar, kappa, Spearman, cost
│   ├── runners/                              # `MedAgentBenchRunner`, `HealthBenchRunner`, `PhysicianBenchRunner` (stub)
│   └── graders/                              # `MedAgentBenchGrader` (`refsol.py` deterministic) & base grader interface
├── audits/
│   └── failure_audit_template.csv            # Stratified Phase 4 failure-tagging template
├── data/                                     # Local datasets & Redivis images (gitignored)
├── runs/                                     # Raw JSONL trajectories (gitignored)
├── reports/                                  # Generated scorecards & figures (gitignored)
├── tests/
│   └── test_core.py                          # Stdlib unit tests for core modules
├── pyproject.toml                            # Package metadata & optional dependency groups
└── .env.example                              # Placeholder environment variables
```

## Prerequisites

- **Python** `>= 3.11` + **uv** for virtual environment and dependency management (`uv sync --extra dev --extra observability --extra benchmarks`)
- **OrbStack or Docker** (for `MedAgentBench` and `PhysicianBench` HAPI FHIR containers; `linux/amd64` via Rosetta 2 on Apple Silicon or native x86_64 Linux VM)
- **Stanford Redivis access** for the `PhysicianBench` FHIR Docker image (`data/physicianbench-fhir-v1.tar.gz`, DUA-restricted)

## Quick Verification

Run the full test suite inside the `uv` virtual environment (includes PyYAML config tests):

```bash
uv run pytest -v
uv run ruff check src tests
```

Core stdlib modules can also be verified offline without installing packages (YAML-dependent tests auto-skip if `pyyaml` is absent):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m healthcare_ai_eval.cli status
PYTHONPATH=src python3 -m healthcare_ai_eval.cli export-traces --input runs/example.jsonl --output traces/example.html
```

## Phase 0–5 Workflow Overview (MedAgentBench-First)

1. **Phase 0 — Access & Setup:** Resolve items in [docs/evaluation-concerns-and-risks.md](docs/evaluation-concerns-and-risks.md), copy `.env.example` to `.env`, install OrbStack/Docker, start `medagentbench-fhir` (`docker compose -f infra/docker-compose.fhir.yml up -d medagentbench-fhir`), and download `refsol.py` into `external/MedAgentBench/src/server/tasks/medagentbench/refsol.py`.
2. **Phase 1A — MedAgentBench Smoke Test & Deterministic Grading (Zero Judge Cost):** Run 20 stratified tasks (`task1`–`task10`) with `uv run hc-eval smoke-test --benchmark medagentbench --model gemma-4-26b-a4b --limit 20 --export-html`, grade deterministically with `uv run hc-eval grade --benchmark medagentbench --input runs/medagentbench/smoke-mab__gemma-4-26b-a4b.jsonl`, and inspect traces (`export-traces --grades ...`).
3. **Phase 1B / 1C — HealthBench Professional & PhysicianBench Smoke Tests:** Validate stateless `HealthBench Professional` (15 tasks + Batch API export) and DUA-restricted `PhysicianBench` (5 tasks after live ZDR verification).
4. **Phase 2 & 3 — Lock Protocol, Run Matrix & Grade:** Freeze `configs/models.yaml` and `configs/protocol.yaml`; run and grade in order `MedAgentBench` (300 × 9) → `HealthBench Professional` (525 × 9) → `PhysicianBench` (100 × 9 Stage 1 `k=1`, then top-4 `k=3`).
5. **Phase 4 — Failure Audit:** Populate `audits/failure_audit_template.csv` from 60 stratified failed trajectories (30 `PhysicianBench` + 30 `MedAgentBench`); run RQ5 open-judge validation.
6. **Phase 5 — Report:** Generate scorecards in `reports/` and release permitted artifacts (never commit or publish DUA-restricted raw `PhysicianBench` payloads).
