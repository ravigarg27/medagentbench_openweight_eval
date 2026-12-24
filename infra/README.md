# Infrastructure Setup Checklist

Complete these steps to finish Phase 0 local & VM infrastructure setup:

## 1. Local Tooling
- [ ] Install OrbStack (Apple Silicon Mac with Rosetta 2 for `linux/amd64` `fhir-full:v1`) or Docker Engine on an x86_64 Linux VM (8–16 vCPU, 32 GB RAM, 100 GB SSD).
- [x] Install Python dependencies with `uv sync --extra dev --extra observability --extra benchmarks`.
- [ ] Copy `.env.example` to `.env` and populate API keys / endpoints.

## 2. FHIR Containers
- [ ] **MedAgentBench:** Pull `jyxsu6/medagentbench:latest` (`infra/docker-compose.fhir.yml`) and download `refsol.py` from Stanford Box into `external/MedAgentBench/src/server/tasks/medagentbench/refsol.py` (FHIR server is read-only during eval; POSTs are mocked in Python).
- [ ] **PhysicianBench:** Load the downloaded Stanford Redivis tarball (`data/physicianbench-fhir-v1.tar.gz`, gitignored) via `docker load -i data/physicianbench-fhir-v1.tar.gz`, verify `fhir-full:v1` startup under `infra/docker-compose.fhir.yml`, and verify fresh per-task container isolation via `external/PhysicianBench/scripts/run_task.py`. Never push the image to any registry.

## 3. On-Prem Model Serving (`MedGemma 2 26B MoE`)
- [ ] For strict RQ2 parity against API-hosted models, serve at **BF16 or FP8** via `vLLM` (e.g., single A100 80 GB GPU VM with `--served-model-name medgemma-2-26b-moe`) exposing an OpenAI-compatible `/v1` endpoint.
- [ ] If testing quantized local runtimes (`Ollama`, `llama.cpp`, `MLX`), record exact quantization level (e.g., `Q4_K_M`, `Q8_0`) and keep results tagged separately from full-precision runs.

## 4. Trajectory Tracing Viewer
- [ ] Stand up either `langfuse-lite` (single-process SQLite, localhost only for DUA data) or `Inspect AI` (`inspect view`), or use `hc-eval export-traces` for offline HTML inspection of Phase 1 smoke-test traces and Phase 4 audited failures.
