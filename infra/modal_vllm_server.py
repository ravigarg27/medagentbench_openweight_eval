"""Serverless OpenAI-compatible vLLM server on Modal for MedGemma 2 26B MoE.

Designed to stay well within Modal's $30/month free Starter credits while giving
full-precision (BF16 on A100-80GB) single-tenant ZDR-equivalent serving for:
  - MedAgentBench (300 tasks)
  - HealthBench Professional (525 tasks)
  - PhysicianBench (100 tasks, Redivis DUA — single-tenant isolated container)

Quickstart:
  1. Authenticate Modal (one-time browser login):
       uv run modal setup

  2. Create two Modal secrets (HF token for gated MedGemma 2 weights + bearer key):
       uv run modal secret create huggingface-secret HF_TOKEN="$HF_TOKEN"
       uv run modal secret create healthcare-eval-vllm VLLM_API_KEY="$(openssl rand -hex 24)"

     (Make sure you have accepted Google's Health AI Developer Foundations license on
      https://huggingface.co/google/medgemma-2-26B-A4B-it first.)

  3. Pre-download weights on a cheap CPU container (~$0.01 instead of burning GPU time):
       uv run modal run infra/modal_vllm_server.py::prefetch_weights

  4. Deploy the OpenAI-compatible vLLM server (scales to 0 after 3 min idle):
       uv run modal deploy infra/modal_vllm_server.py

  5. Copy the printed `.modal.run` URL + `/v1` and your VLLM_API_KEY into `.env`:
       MODAL_VLLM_BASE_URL=https://<workspace>--healthcare-eval-medgemma2-serve.modal.run/v1
       MODAL_VLLM_API_KEY=<the-VLLM_API_KEY-you-created>

  6. Smoke test with your existing eval harness:
       uv run hc-eval smoke-test --benchmark healthbench_professional \
         --model medgemma-2-26b-moe --limit 5

Optional overrides (set before `modal deploy`):
  - MODAL_MODEL_ID=google/gemma-4-26B-A4B-it  (or Qwen/Qwen4-35B-A3B)
  - MODAL_SERVED_MODEL_NAME=medgemma-2-26b-moe
  - MODAL_GPU=A100-80GB                       (use L40S with MODAL_QUANTIZATION=fp8)
  - MODAL_QUANTIZATION=                       (empty for BF16, or "fp8")
  - MODAL_MAX_MODEL_LEN=32768
  - MODAL_ENABLE_THINKING=true                (set "false" for non-thinking ablation)
"""

from __future__ import annotations

import os
import subprocess

import modal

# --- Configuration (override via environment before `modal deploy`) ---
MODEL_ID = os.environ.get("MODAL_MODEL_ID", "google/medgemma-2-26B-A4B-it")
SERVED_MODEL_NAME = os.environ.get("MODAL_SERVED_MODEL_NAME", "medgemma-2-26b-moe")
GPU_TYPE = os.environ.get("MODAL_GPU", "A100-80GB")
QUANTIZATION = os.environ.get("MODAL_QUANTIZATION", "").strip()  # "" (BF16) or "fp8"
MAX_MODEL_LEN = int(os.environ.get("MODAL_MAX_MODEL_LEN", "32768"))
ENABLE_THINKING = os.environ.get("MODAL_ENABLE_THINKING", "true").lower() in {
    "1",
    "true",
    "yes",
}
SCALEDOWN_SECONDS = int(os.environ.get("MODAL_SCALEDOWN_SECONDS", "180"))
MAX_CONCURRENT_REQUESTS = int(os.environ.get("MODAL_MAX_CONCURRENT", "16"))

VLLM_PORT = 8000
MINUTES = 60

# --- Modal App, Volumes & Images ---
app = modal.App("healthcare-eval-medgemma2")

hf_cache_vol = modal.Volume.from_name("healthcare-eval-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("healthcare-eval-vllm-cache", create_if_missing=True)

# CPU-only lightweight image for cheap weight prefetching into the persistent Volume.
prefetch_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub>=0.36.0", "hf-transfer>=0.1.9")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
)

# CUDA 12.8 + vLLM >= 0.19.0 (required for native Gemma 4 / MedGemma 2 MoE + parsers).
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm>=0.19.0",
        "huggingface-hub>=0.36.0",
        "hf-transfer>=0.1.9",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_USE_V1": "1",
        }
    )
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")
VLLM_AUTH_SECRET = modal.Secret.from_name("healthcare-eval-vllm")


@app.function(
    image=prefetch_image,
    cpu=4.0,
    memory=8192,
    timeout=45 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[HF_SECRET],
)
def prefetch_weights(model_id: str = MODEL_ID) -> str:
    """Download model weights into the Modal Volume on a cheap CPU worker."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing from Modal secret 'huggingface-secret'. "
            "Create it with: uv run modal secret create huggingface-secret HF_TOKEN=..."
        )
    print(f"Downloading {model_id} into persistent Modal Volume /root/.cache/huggingface ...")
    local_path = snapshot_download(
        repo_id=model_id,
        token=token,
        ignore_patterns=["*.pt", "*.bin", "original/*"],
    )
    hf_cache_vol.commit()
    print(f"Committed weights to Modal Volume at {local_path}")
    return local_path


@app.function(
    image=vllm_image,
    gpu=GPU_TYPE,
    max_containers=1,  # Hard credit guardrail: never autoscale past 1 GPU
    scaledown_window=SCALEDOWN_SECONDS,  # Scale to 0 after 3 min idle
    timeout=30 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[HF_SECRET, VLLM_AUTH_SECRET],
)
@modal.concurrent(max_inputs=MAX_CONCURRENT_REQUESTS)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
def serve() -> None:
    """Launch an authenticated, OpenAI-compatible vLLM server for MedGemma 2 26B MoE."""
    api_key = os.environ.get("VLLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "VLLM_API_KEY is missing from Modal secret 'healthcare-eval-vllm'. "
            "Refusing to expose an unauthenticated GPU endpoint."
        )

    is_gemma4_family = any(
        token in MODEL_ID.lower() for token in ("medgemma-2", "gemma-4")
    )

    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        api_key,
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--enable-prefix-caching",
        "--uvicorn-log-level",
        "warning",
    ]

    if QUANTIZATION:
        cmd.extend(["--quantization", QUANTIZATION])
    else:
        cmd.extend(["--dtype", "bfloat16"])

    if is_gemma4_family:
        thinking_flag = "true" if ENABLE_THINKING else "false"
        cmd.extend(
            [
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
                "--default-chat-template-kwargs",
                f'{{"enable_thinking": {thinking_flag}}}',
            ]
        )

    # Redact the API key before logging startup command.
    safe_cmd = [
        "<REDACTED>" if idx > 0 and cmd[idx - 1] == "--api-key" else part
        for idx, part in enumerate(cmd)
    ]
    print(f"Starting vLLM server ({GPU_TYPE}, max_containers=1): {' '.join(safe_cmd)}")
    subprocess.Popen(cmd)


@app.local_entrypoint()
def main() -> None:
    """Prefetch weights into the Modal Volume and print deploy/usage instructions."""
    path = prefetch_weights.remote(MODEL_ID)
    print("\nWeights cached successfully:", path)
    print("\nNext step — deploy the serverless vLLM endpoint:")
    print("  uv run modal deploy infra/modal_vllm_server.py")
    print(
        "\nThen add the printed URL (with /v1 suffix) and VLLM_API_KEY to .env as:\n"
        "  MODAL_VLLM_BASE_URL=https://<workspace>--healthcare-eval-medgemma2-serve.modal.run/v1\n"
        "  MODAL_VLLM_API_KEY=<your-VLLM_API_KEY>"
    )
