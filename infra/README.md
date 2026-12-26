# Infrastructure Setup Checklist

Complete these steps to finish Phase 0 local & VM infrastructure setup:

## 1. Local Tooling
- [ ] Install OrbStack (Apple Silicon Mac with Rosetta 2 for `linux/amd64` `fhir-full:v1`) or Docker Engine on an x86_64 Linux VM (8–16 vCPU, 32 GB RAM, 100 GB SSD).
- [x] Install Python dependencies with `uv sync --extra dev --extra observability --extra benchmarks`.
- [ ] Copy `.env.example` to `.env` and populate API keys / endpoints.

## 2. FHIR Containers
- [ ] **MedAgentBench:** Pull `jyxsu6/medagentbench:latest` (`infra/docker-compose.fhir.yml`) and download `refsol.py` from Stanford Box into `external/MedAgentBench/src/server/tasks/medagentbench/refsol.py` (FHIR server is read-only during eval; POSTs are mocked in Python).
- [ ] **PhysicianBench:** Load the downloaded Stanford Redivis tarball (`data/physicianbench-fhir-v1.tar.gz`, gitignored) via `docker load -i data/physicianbench-fhir-v1.tar.gz`, verify `fhir-full:v1` startup under `infra/docker-compose.fhir.yml`, and verify fresh per-task container isolation via `external/PhysicianBench/scripts/run_task.py`. Never push the image to any registry.

## 3. On-Prem Model Serving (`MedGemma 2 26B MoE` via Modal — $30/mo Free Credits)
- [ ] For strict RQ2 parity against API-hosted models, deploy [`infra/modal_vllm_server.py`](modal_vllm_server.py) on Modal (`A100-80GB`, native `bfloat16`, `--served-model-name medgemma-2-26b-moe`, `--reasoning-parser gemma4`, `--tool-call-parser gemma4`, `--enable-prefix-caching`, scales to zero after 3 min idle, capped at `max_containers=1`):
  ```bash
  # 1. Install modal CLI in the project venv and sign in (opens browser once)
  uv sync --extra modal
  uv run modal setup

  # 2. Store HF_TOKEN (accept google/medgemma-2-26B-A4B-it license first) & a random bearer key
  uv run modal secret create huggingface-secret HF_TOKEN="$HF_TOKEN"
  VLLM_KEY="$(openssl rand -hex 24)"
  uv run modal secret create healthcare-eval-vllm VLLM_API_KEY="$VLLM_KEY"
  echo "Save this into .env as MODAL_VLLM_API_KEY=$VLLM_KEY"

  # 3. Pre-download weights on a cheap CPU worker (~$0.01 vs burning GPU time)
  uv run modal run infra/modal_vllm_server.py::prefetch_weights

  # 4. Deploy the authenticated OpenAI-compatible vLLM endpoint
  uv run modal deploy infra/modal_vllm_server.py
  ```
- [ ] Copy the printed URL (with `/v1` suffix) and bearer key into `.env` as `MODAL_VLLM_BASE_URL` and `MODAL_VLLM_API_KEY`, then verify with:
  ```bash
  uv run hc-eval smoke-test --benchmark healthbench_professional --model medgemma-2-26b-moe --limit 5
  ```
- [ ] If testing quantized local runtimes (`oMLX`, `Ollama`, `llama.cpp`, `MLX`), record exact quantization level (e.g., `4bit-omlx`, `Q4_K_M`, `Q8_0`) and keep results tagged separately from full-precision runs.

## 4. Trajectory Tracing Viewer
- [ ] Stand up either `langfuse-lite` (single-process SQLite, localhost only for DUA data) or `Inspect AI` (`inspect view`), or use `hc-eval export-traces` for offline HTML inspection of Phase 1 smoke-test traces and Phase 4 audited failures.
