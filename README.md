# Open-Weights Healthcare AI Evaluation

Independent evaluation harness and experiment scaffolding for benchmarking late-2026 open-weights language models—both frontier generalists and compact, hospital-deployable medical models—across agentic EHR workflows and clinician-grade medical reasoning.

> **Current status:** Phase 0 setup & `HealthBench Professional` runner/adapter implemented (`smoke-test`, `convert-healthbench`, `export-traces`, offline trace viewer, and unit tests). `MedAgentBench` and `PhysicianBench` runners await Docker/OrbStack FHIR container setup.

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
│   ├── cli.py                                # `hc-eval` entrypoint (`status`, `smoke-test`, `convert-healthbench`, `export-traces` + stubs)
│   ├── healthbench_adapter.py                # HF -> simple-evals converter & OpenAI Batch API exporter
│   ├── schemas.py                            # Trajectory, grading & audit dataclasses + `trace_id` & JSONL I/O
│   ├── tracing.py                            # Local trace sinks, DUA privacy guard & offline HTML viewer
│   ├── taxonomy.py                           # Phase 4 failure categories & validation
│   ├── metrics.py                            # Wilson CI, pass^k, McNemar, kappa, Spearman, cost
│   ├── runners/                              # Benchmark runner interface & adapters
│   └── graders/                              # Decoupled grader interface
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

## Phase 0–5 Workflow Overview

1. **Phase 0 — Access & Setup:** Resolve items in [docs/evaluation-concerns-and-risks.md](docs/evaluation-concerns-and-risks.md), request Redivis access, install dependencies (`uv sync --extra dev --extra observability --extra benchmarks`), copy `.env.example` to `.env`, and stand up FHIR containers.
2. **Phase 1 — Smoke Test:** Run 10–20 tasks on 2 models (`MedAgentBench` + `HealthBench Professional`) and inspect traces for tool-schema or truncation issues.
3. **Phase 2 — Lock Protocol & Run Matrix:** Freeze `configs/models.yaml` and `configs/protocol.yaml`; execute full matrix with checkpointed JSONL logging in `runs/`.
4. **Phase 3 — Grade & Aggregate:** Run decoupled deterministic and LLM rubric graders; compute `pass@1`, `pass^k`, Wilson CIs, paired tests, and cost per successful task.
5. **Phase 4 — Failure Audit:** Populate `audits/failure_audit_template.csv` from a stratified sample of failed trajectories; run optional RQ5 cross-judge validation.
6. **Phase 5 — Report:** Generate scorecards and release permitted artifacts (never commit or publish DUA-restricted raw `PhysicianBench` payloads).
