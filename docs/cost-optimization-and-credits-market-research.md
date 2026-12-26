# Cost Optimization, Free Credits & Market Research for Open-Weights Healthcare AI Evals

*Prepared: December 25, 2026 — tailored to the active 10-model matrix in [`configs/models.yaml`](../configs/models.yaml), remaining runs on **HealthBench Professional** (525 MIT-licensed tasks) and **PhysicianBench** (100 Stanford Redivis DUA tasks + `k=3` top-4 replicates), and LLM rubric judging.*

---

## Executive Summary: How to Cut Your Remaining Spend by 60%–90%+

Your study splits cleanly into **two compliance regimes** — and exploiting the difference between them is the single biggest lever for lowering cost:

1. **MIT-Licensed / Non-DUA (`HealthBench Professional` + remaining `MedAgentBench` BF16 parity):** Zero Data Retention (ZDR) is **not** legally required. You can legally use **free tiers, Batch APIs (50% off), Spot/Flex tiers, cloud free trial credits (\$200 Azure + \$200 AWS), and free daily token programs** to drive most of HealthBench Professional generation and judging close to **\$0**.
2. **Stanford Redivis DUA (`PhysicianBench` — agent + judge):** Strict **ZDR or single-tenant self-hosting is mandatory**. Here, your best levers are **high-multiplier ZDR subscriptions** (Vercel Token Pass 5×–20×, Ollama Cloud Pro 3×, NanoGPT PRO), **ZDR cloud credits** (AWS Bedrock \$200 Free Tier, Modal \$30/mo free GPU credits, Nebius AI Builder \$25+ credits), and **single-provider prompt caching** (70%–88% off multi-turn input tokens).

### Quick-Win Stack (Immediate Value Available Today)

| Source | Value / Discount | ZDR / PhysicianBench Safe? | Best Use in This Study |
| :--- | :--- | :---: | :--- |
| **Modal Starter Plan** | **\$30/month FREE** serverless GPU credits (renews monthly) | **Yes** (single-tenant container) | **100% free** BF16/FP8 hosting for `MedGemma 2 26B MoE` (replaces ~\$6 GPU VM budget with \$0, with 5× headroom). |
| **AWS Free Tier (Amazon Bedrock)** | **Up to \$200 FREE** credits (\$100 signup + \$100 onboarding, 6 mo) | **Yes** (Bedrock ZDR) | `Amazon Ergo 1.0` (first-party AWS) + Bedrock-hosted open models + **50%-off Bedrock Batch** (= up to \$400 list value). |
| **Microsoft Azure Free Account (AI Foundry)** | **\$200 FREE** credits (30 days) | **HealthBench Pro ONLY** *(Azure ZDR requires manual approval; Batch is non-ZDR)* | Official `gpt-5.4` HealthBench Pro judging + `Muse Spark Open`, `Kimi K3.1 Pro`, `DeepSeek`, `Mistral` on HealthBench Pro. |
| **Vercel AI Gateway Token Pass** | **\$5/mo → \$100** (5-hr cap) or **\$20/mo Plus → \$200** (no cap) | **Yes** (blanket ZDR) | `Kimi K3.1 Pro` (5×), `DeepSeek V4.1 Flash` (10×), `GLM-5.3` (20×), `Amazon Ergo 1.0` (5×). |
| **Ollama Cloud Pro** | **\$20/mo → \$60** monthly credits (**3× / 67% off**) | **Yes** (blanket US/EU ZDR) | **`Muse Spark Open`** & **`Inkling 2 Small`** (currently full-price PAYG on Vercel!), plus Kimi/GLM/DeepSeek overflow. |
| **Nebius AI Builder Program** | **\$25–\$250+ FREE** Token Factory / AI Cloud credits (no VC/`.edu`) | **Yes** (org-level ZDR toggle) | `Muse Spark Open`, `Inkling 2 Small`, `DeepSeek`, `Qwen`, `Gemma`. |
| **Google AI Studio Free Tier** | **\$0** (rate-limited RPM/TPM/RPD) | **NO** *(HealthBench Pro ONLY)* | `Gemma 4 26B A4B` generation + `Gemini 4 Hydrogen` HealthBench Pro judging for \$0. |
| **Alibaba Cloud Model Studio (Intl)** | **1,000,000 FREE tokens/model** (90 days) + 50% Batch | Optional Enterprise ZDR | `Qwen4 35B A3B` (easily covers 525 HealthBench Pro tasks for \$0). |
| **NanoGPT PRO** | **\$12/mo** (~60M input tokens/wk open-weights pool) | **Yes** (strict ZDR toggle, no fallback) | Flat-rate cap for `Muse Spark Open`, `Inkling 2 Small`, `Kimi`, `Mistral`, `GLM`, `DeepSeek` (check model multipliers). |
| **Cloudflare Workers AI** | **10,000 FREE Neurons/day** (permanent) | Check enterprise terms | Free daily trickle for `Inkling 2 Small` & `Gemma 4 26B` on HealthBench Pro. |
| **Prime Intellect Fast Compute Grants** | **\$500 – \$100,000** GPU grants (open to independent researchers) | **Yes** (self-hosted GPUs) | No `.edu` or VC needed; pitch your published MedAgentBench open-weights benchmark study. |

---

## 1. Free Credits, Trials & Zero-Cost Tiers

### A. Cloud Hyperscaler Credits (Biggest Raw Dollar Value)

1. **AWS Free Tier — Up to \$200 in Promotional Credits (Amazon Bedrock)**
   - **Offer:** New AWS accounts receive **\$100 automatically on signup** plus up to **\$100 more** (\$20 increments) for completing guided onboarding tasks (EC2, RDS, Lambda, Budgets, and **Amazon Bedrock**), valid for 6 months ([AWS Free Tier](https://aws.amazon.com/free/)).
   - **Models:** Native first-party **`Amazon Ergo 1.0`** (`amazon.ergo-1.0`), plus managed Bedrock catalog options across DeepSeek, Mistral, Qwen, GLM, Gemma, and Kimi integrations.
   - **Multiplier:** Pair with **Amazon Bedrock Batch Inference (50% off)** for HealthBench Professional to stretch \$200 into **\$400** of list-value inference.
   - **ZDR / Caveat:** Bedrock does not store or train on prompts/completions (ZDR-compliant for PhysicianBench). Verify in **Billing → Credits** whether promotional credits apply to third-party/Marketplace partner models vs. first-party `amazon.ergo-1.0` before running large third-party jobs.

2. **Microsoft Azure Free Account — \$200 Credit (Azure AI Foundry)**
   - **Offer:** New Azure accounts receive **\$200 in credits for 30 days** with default spending protection ([Azure Free Account](https://azure.microsoft.com/en-us/free/)).
   - **Models:** Azure AI Foundry hosts **`GPT-5` / `GPT-5.4`**, **`Kimi K3.1 Pro`**, **`DeepSeek V4`**, **`Mistral`**, and **`Muse Spark`** serverless endpoints that draw directly from the \$200 balance.
   - **Best Strategy:** Spend this entire \$200 inside 30 days on **MIT-licensed HealthBench Professional** — both for expensive PAYG open-weights generation (`Muse Spark Open`, `Kimi K3.1 Pro`) AND for running the **official `gpt-5.4` rubric judge** (10 models × 1,135 criteria = 11,350 judge calls) for \$0 out of pocket.
   - **DUA / ZDR Warning:** Do **not** run PhysicianBench on Azure OpenAI unless you formally apply for and obtain **Modified Abuse Monitoring** approval (`ContentLogging: false`) from Microsoft. Note that Azure's Batch API is excluded from ZDR.

### B. Free GPU Compute Credits (For `MedGemma 2 26B MoE` BF16/FP8)

3. **Modal Starter Plan — \$30/Month Recurring Free Compute Credits**
   - **Offer:** **\$30/month** in free serverless compute billed strictly per second on A100 80GB, H100, and L40S GPUs ([Modal Pricing](https://modal.com/pricing)).
   - **Impact on Your Budget:** Your protocol estimates **~\$6** for self-hosting `MedGemma 2 26B MoE` (BF16/FP8). Modal's free \$30/mo provides roughly **7–10+ hours of A100/H100** (or ~20+ hours of L40S 48GB for FP8!) **every month for \$0** — with zero idle VM billing and full single-tenant isolation suitable for PhysicianBench DUA.
   - **Bonus:** You can also serve **`Gemma 4 26B A4B`** and **`Qwen4 35B A3B`** in BF16/FP8 on Modal using the leftover free credits for exact RQ2/RQ4 precision parity.

4. **Backup Free GPU Tiers**
   - **Lightning AI:** Free signup credits (~22–50 spot GPU hours depending on tier) with persistent VS Code environments.
   - **Kaggle (30 hrs/wk free T4/P100) & Google Colab:** Useful for quantized/4B runs (`MedGemma 2 E4B`), though 16 GB VRAM is too small for BF16/FP8 26B MoE.

### C. Developer Free Tiers & Builder Credit Programs

5. **Nebius AI Builder Program — \$25–\$250+ Free Credits**
   - **Offer:** Open to **individual developers and independent researchers** (no VC funding and no `.edu` email required; requires a non-disposable corporate/personal domain or verified professional email) ([Nebius AI Builder Program](https://nebius.com/)). Grants baseline **\$25+** in AI Cloud / Token Factory credits, with larger compute grants available for open-source research.
   - **Models & ZDR:** Nebius hosts **`Muse Spark Open`** (\$1.25/\$4.25), **`Inkling 2 Small`** (\$0.30/\$1.00), DeepSeek, Qwen, Gemma, and Mistral — and exposes an **organization-level Zero Data Retention (ZDR) toggle** in the Token Factory console (note: enabling ZDR may disable speculative decoding).

6. **Google AI Studio Free Tier — \$0 for `Gemma 4 26B A4B` & `Gemini 4 Hydrogen`**
   - **Offer:** Both **`gemma-4-26b-a4b-it`** and **`gemini-4-hydrogen`** are available on Google AI Studio's free tier (no credit card required; rate-limited by RPM, TPM, and RPD per Cloud project).
   - **DUA Warning:** Free-tier prompts/responses may be used by Google to improve products and reviewed by humans. Use **strictly for MIT-licensed HealthBench Professional** (generation of `Gemma 4 26B` + judging with `Gemini 4 Hydrogen`), **never** for PhysicianBench.

7. **Alibaba Cloud Model Studio (DashScope International) — 1M Free Tokens/Model**
   - **Offer:** New international (Singapore) workspaces receive **1,000,000 free tokens per eligible model** valid for 90 days, covering **`Qwen4 35B A3B`** (list \$0.06 in / \$0.36 out). Also supports **50%-off Batch API** and Enterprise ZDR controls.

8. **OpenAI Data-Sharing Free Daily Tokens (HealthBench Pro Judging ONLY)**
   - **Offer:** API organizations that opt into sharing evals/completions with OpenAI (must hold a positive balance and have ZDR disabled) receive free daily tokens resetting at 00:00 UTC: typically **250K–1M tokens/day** on eligible flagship models and **2.5M–10M tokens/day** on mini models.
   - **Usage Rule:** Verify in the OpenAI Dashboard whether `gpt-5.4` is currently eligible, and use a **strictly separate OpenAI org** from any PhysicianBench DUA work.

9. **NVIDIA NIM (`build.nvidia.com`), Cloudflare Workers AI & OpenRouter `:free`**
   - **NVIDIA NIM:** Free developer account grants complimentary evaluation API credits (no card required) across hosted NIM open models.
   - **Cloudflare Workers AI:** Permanent **10,000 free Neurons/day**; hosts `@cf/thinkingmachines/inkling-2-small` and `Gemma 4 26B`.
   - **OpenRouter `:free`:** Free accounts get 50 req/day; a **one-time \$10 cumulative deposit** unlocks **1,000 free requests/day** on `:free` endpoints (non-DUA HealthBench Pro only unless ZDR-filtered).

---

## 2. High-Multiplier ZDR Subscriptions (Best for PhysicianBench & Expensive Open Models)

When free credits are exhausted — or for **PhysicianBench** where strict ZDR is non-negotiable — flat-rate / credit-multiplied ZDR subscriptions dramatically beat PAYG:

1. **Vercel AI Gateway Token Pass (Blanket ZDR)**
   - **Token Pass (\$5/mo):** Up to **\$100** list-price value (**20× multiplier**!), capped at 20% of monthly allowance (\$20 list value) per rolling 5-hour window.
   - **Token Pass Plus (\$20/mo — your current plan):** Up to **\$200** list-price value (**10× multiplier**), **no** 5-hour rolling cap.
   - **Covered Models:** `Kimi K3.1 Pro` (5× off), `DeepSeek V4.1 Flash` (10× off), `GLM-5.3` (20× off), `Amazon Ergo 1.0` (5× off).
   - **Tip:** If you run overnight batches at steady pace rather than bursts, downgrading to the **\$5/mo Token Pass** cuts your fixed subscription cost by 75% while still delivering \$100/mo of ZDR inference.

2. **Ollama Cloud Pro — \$20/mo for \$60 Monthly Credits (3× / 67% Off, Blanket US/EU ZDR)**
   - **Why This Matters Most Right Now:** In [`configs/models.yaml`](../configs/models.yaml), **`Muse Spark Open`** (\$1.25/\$4.25 — your 2nd most expensive model!) and **`Inkling 2 Small`** (\$0.30/\$1.00) are paying **full Vercel PAYG**.
   - **Coverage:** Ollama Cloud hosts `muse-spark-open:cloud`, `inkling-2-small:cloud`, `kimi-k3.1-pro:cloud`, `glm-5.3:cloud`, and `deepseek-v4.1-flash:cloud` under **strict US/EU ZDR** (zero prompt logging, zero training).
   - **Math:** One month of Pro (**\$20**) yields **\$60** in token credits (3 concurrent requests), slashing your `Muse Spark Open` + `Inkling 2 Small` PhysicianBench & HealthBench Pro spend by **67%**. (Max is \$100/mo for \$300 credits + 10 concurrency if running heavy `k=3` sweeps.)

3. **NanoGPT PRO — \$12/mo with Strict ZDR Toggle**
   - **Offer:** **\$12/month** includes a heavy weekly open-weights token allowance (~60M input tokens/week) across hundreds of open models including `Muse Spark Open`, `Inkling 2 Small`, `Kimi K3.1 Pro`, `DeepSeek`, `GLM`, and `Mistral` variants.
   - **ZDR Guarantee:** Enabling the account-level **ZDR toggle** restricts routing strictly to ZDR-verified hosts and returns an error rather than silently falling back to a non-ZDR provider.
   - **Check Before Buying:** Confirm whether massive frontier models (`Kimi K3.1 Pro`, `Muse Spark Open`) apply a weighted quota multiplier on the PRO pool.

4. **Synthetic.new (\$9 Go / \$30 Standard, ZDR) & LM Studio Bionic+ (\$20/mo, US ZDR)**
   - **Synthetic.new:** Flat monthly subscriptions (`\$9` / `\$30` / `\$90`) + discounted token rates covering `DeepSeek V4.1 Flash`, `Kimi K3.1 Pro`, `GLM`, `Muse Spark`, and `Inkling` with ZDR routing.
   - **LM Studio Bionic+ (\$20/mo):** US-hosted ZDR cloud for open-weights models (`DeepSeek`, `GLM`, etc.) with discounted bulk tokens; local MLX/`llama.cpp` remains \$0.

---

## 3. Cheapest Per-Model Routing Matrix (List vs. Optimized)

| Model | Current Rate (Vercel List) | Cheapest **HealthBench Pro** Route (Non-DUA, Stateless) | Cheapest **PhysicianBench** Route (Strict ZDR, Multi-Turn) |
| :--- | :--- | :--- | :--- |
| **Kimi K3.1 Pro** | \$2.00 / \$10.00 *(5× off on Token Pass)* | **Vercel Token Pass** (eff. \$0.40/\$2.00), **Azure \$200 credit**, **OpenRouter `:batch`** (~\$0.37–\$0.55 / \$5.58), or **Fireworks Spot** (\$1.00/\$5.00) | **Vercel Token Pass** (ZDR, 5× off) → **Ollama Cloud Pro** (ZDR, 3× off) → **DeepInfra Flex** (ZDR, \$1.52/\$7.60) |
| **Muse Spark Open** | \$1.25 / \$4.25 *(Full PAYG!)* | **Azure \$200 credit** / **Nebius Builder \$25+ credit** → **Fireworks Batch** (50% off: \$0.625/\$2.125) → **Ollama Cloud Pro** (3× off) | **Ollama Cloud Pro** (ZDR, 3× off → eff. \$0.42/\$1.42) + **Nebius Builder credit** (ZDR toggle) + **NanoGPT PRO** (\$12/mo ZDR) |
| **GLM-5.3** | \$1.40 / \$4.40 *(20× off on Token Pass)* | **Vercel Token Pass** (eff. **\$0.07/\$0.22** — unbeatable!) | **Vercel Token Pass** (ZDR, 20× off) → **Ollama Cloud Pro** (ZDR, 3× off) |
| **Amazon Ergo 1.0** | \$1.00 / \$3.00 *(5× off on Token Pass)* | **AWS \$200 Free Tier + Bedrock Batch** (50% off → **\$0 out of pocket**) or **Vercel Token Pass** (5× off) | **AWS \$200 Free Tier on Bedrock** (ZDR, **\$0**) → **Vercel Token Pass** (ZDR, 5× off) |
| **DeepSeek V4.1 Flash** | \$0.25 / \$1.00 *(10× off on Token Pass)* | **Vercel Token Pass** (eff. **\$0.025/\$0.10**), or DeepInfra promo (~\$0.08/\$0.24), or DeepSeek Direct off-peak 01–04 / 06–10 UTC (\$0.15/\$0.60) | **Vercel Token Pass** (ZDR, 10× off) → **DeepInfra Flex** (ZDR, 20% off) → **Ollama Cloud Pro** (ZDR) |
| **Inkling 2 Small** | \$0.30 / \$1.00 *(Full PAYG)* | **Nebius Builder \$25+ credit** / **Cloudflare free tier** → **Fireworks Batch** (50% off: \$0.15/\$0.50) | **Ollama Cloud Pro** (ZDR, 3× off → eff. \$0.10/\$0.33) + **Nebius Builder credit** (ZDR toggle) + **Fireworks** (\$0.03 cache read!) |
| **Mistral 5 Flash** | \$0.21 / \$0.60 *(Full PAYG)* | **Mistral Batch API** (50% off → **\$0.105/\$0.30**) or **Azure \$200 credit** | **Mistral Direct (ZDR)** or **AWS Bedrock** (check exact Mistral 5 slug) or **NanoGPT PRO** (ZDR) |
| **Gemma 4 26B A4B** | \$0.15 / \$0.60 *(Vertex PAYG)* | **Google AI Studio Free Tier (\$0!)** or **DeepInfra Flex** (~\$0.06–\$0.10 in / \$0.24–\$0.32 out) | **Modal \$30/mo Free GPU** (self-hosted BF16/FP8, **\$0**) or **DeepInfra** (ZDR, \$0.07–\$0.13 / \$0.30–\$0.40) |
| **Qwen4 35B A3B** | \$0.06 / \$0.36 *(Full PAYG)* | **Alibaba Model Studio 1M Free Tokens (\$0!)** + **50%-off Batch** (\$0.03/\$0.18) | **Modal \$30/mo Free GPU** (**\$0**) or **Alibaba Enterprise ZDR** or **DeepInfra Flex** (ZDR) |
| **MedGemma 2 26B MoE** | ~\$6 A100 80GB VM | **Modal \$30/mo Free GPU (\$0!)** (FP8 fits on 48GB L40S; BF16 fits on 80GB A100/H100) + local `oMLX` 4-bit (\$0) for edge appendix | **Modal \$30/mo Free GPU (\$0!)** — if overflow occurs, **Lambda / RunPod Secure L40S** (\$0.74–\$1.00/hr for FP8) or **A100 80GB** (\$1.99–\$2.09/hr for BF16) |

---

## 4. LLM Judge Cost Optimization

Grading is often **40%–50% of total eval spend** (`configs/protocol.yaml` budgeted ~\$54 for judges). Ways to slash it:

1. **HealthBench Professional (`1,135` rubric items/model, MIT-licensed):**
   - **Official `gpt-5.4-2026-03-05` Judge:** List is \$2.50 in / \$15.00 out; **OpenAI Batch API (50% off)** cuts it to **\$1.25 / \$7.50**. Better yet, run `gpt-5.4` on **Azure AI Foundry using your \$200 free trial credit** → **\$0 out of pocket**!
   - **`gemini-4-hydrogen` Judge (already in your pipeline):** Batch API is **50% off** (\$0.75 in / \$3.75 out, with **\$0.075/1M implicit cache read**). For MIT-licensed HealthBench Pro, you can also pace calls through **Google AI Studio Free Tier (\$0)**.
   - **Prefix-Cache Sorting Trick:** Sort the Batch JSONL by `task_id` so all 2–5 rubric criteria for the same clinical conversation run consecutively and share the identical conversation prefix — unlocking **90%–95% cached input discounts** (\$0.075/1M on Hydrogen, \$0.25/1M on GPT-5.4).
2. **PhysicianBench (`670` checkpoints/model, Redivis DUA — STRICT ZDR):**
   - Do **not** use OpenAI Data-Sharing free tokens, Google AI Studio Free Tier, or unapproved Azure OpenAI endpoints.
   - Use **paid ZDR endpoints only** (e.g., direct OpenAI with ZDR if eligible, or Vercel AI Gateway audited ZDR, or **self-hosted open-weights judge** for your RQ5 cross-judge slice on Modal's \$30/mo free GPU credits).

---

## 5. Independent Researcher Grants (For Scaling / `k=3` / Future Benchmarks)

| Program | Grant Size | Independent Researcher Eligible (No `.edu` / No VC)? | Notes |
| :--- | :---: | :---: | :--- |
| **Prime Intellect Fast Compute Grants** | **\$500 – \$100,000** | **Yes** | Explicitly designed to bypass `.edu`/VC gatekeepers; judged on technical merit. Pitch your published MedAgentBench study + open-weights PhysicianBench follow-up. |
| **Hugging Face Community GPU Grants** | Free ZeroGPU / Space hardware | **Yes** | Publish an interactive Healthcare Open-Weights Eval leaderboard/explorer on HF Spaces and apply via Space hardware settings. |
| **OpenAI Researcher Access Program** | Up to **\$1,000** API credits (12 mo) | **Institutional / Non-profit** | Best if you have a university/hospital/non-profit research collaborator to co-apply (would fully fund official `gpt-5.4` & `gpt-5` judging). |
| **Google Cloud / AWS Research Credits** | \$1K–\$5K+ | **No** (strict `.edu` / accredited org required) | Skip unless you have an active academic/non-profit affiliation. |

---

## 6. Protocol & Engineering Cost-Cutters (Stack With Everything Above)

1. **Pin a Single Upstream Provider on PhysicianBench for 70%–88% Prompt Caching:**
   - PhysicianBench averages ~27 turns/task (up to 200 turns). Every turn re-sends the system prompt, 14 FHIR tool schemas, and all prior turns.
   - If Vercel AI Gateway or OpenRouter load-balances turn 1 to Fireworks and turn 2 to Nebius, **your KV prefix cache misses every turn** (paying 10× more for input tokens!).
   - **Fix:** Pin a single ZDR provider per model in `configs/models.yaml` (`providerOptions.gateway.only: ["fireworks"]` — which you already partially did for `inkling-2-small`!) or hit a single provider directly (Ollama Cloud, Fireworks, Bedrock). Cached reads drop to **\$0.003–\$0.20/1M** (80%–98% off).
2. **Use `FP8` on a 48 GB L40S Instead of `BF16` on an 80 GB A100 for `MedGemma 2 26B MoE`:**
   - Your protocol (`configs/protocol.yaml`) already accepts **`bf16_or_fp8`** as primary precision. A 26B MoE in FP8 needs ~27 GB weights + KV cache, fitting cleanly on an **L40S 48GB** (**\$0.74–\$1.00/hr** secure cloud vs **\$1.99–\$2.09/hr** A100 80GB — cutting overflow GPU spend in half!).
3. **Add Batch Mode to the HealthBench Pro Generation Runner:**
   - HealthBench Pro is 525 single-turn stateless requests — ideal for **50%-off Batch APIs** (Fireworks, Mistral, AWS Bedrock, Alibaba DashScope, OpenRouter `:batch`) rather than synchronous chat completions.
4. **Use Your `low`/`medium`/`high` Ablation Data Before Running Expensive Models:**
   - You already finished `low`/`medium`/`high` on `DeepSeek V4.1 Flash` and `GLM-5.3` in HealthBench Pro. Compare scores vs. output token counts before running `Kimi K3.1 Pro` (\$10/1M out) or `Muse Spark Open` (\$4.25/1M out) at `high` reasoning effort — `medium` or `low` often preserves nearly all clinical accuracy at 2×–3× fewer output tokens.

---

## 7. Traps, Dead Ends & Compliance Warnings (As of Late Dec 2026)

- **Google Cloud \$300 Free Trial Excludes Gemini/Vertex AI:** For accounts created or upgraded after mid-November 2026, Google Cloud's \$300 welcome credit **cannot** be applied to Gemini API / Vertex AI Model Garden services. Do not rely on it for Vertex MaaS.
- **GitHub Models Is Retired:** Shut down completely on **July 30, 2026**.
- **Hugging Face Free Inference Credits Are \$0:** Free accounts get \$0/mo; HF Pro (\$9/mo) includes only \$2/mo in inference credits (negative ROI for evals).
- **Z.ai GLM Coding Plan (\$18/mo) & Kimi Code Membership (\$15–\$39/mo):** Strictly restricted by ToS to approved coding IDE/CLI tools (Cursor, Cline, Claude Code, etc.) and explicitly prohibit general-purpose API/benchmark scripts. Do not use for evals.
- **Fireworks AI / Together AI / Baseten Free Signups:** None currently offer automatic self-serve free credits for individuals (Together requires a \$15 minimum top-up; startup grants require VC backing).
- **Chutes.ai Free Tier:** Phased out (now PAYG balance only).
- **Strict Redivis DUA Firewall:** Never route **PhysicianBench** tasks through Google AI Studio Free Tier, OpenAI Data-Sharing Free Tokens, DeepSeek Direct API, OpenRouter `:free`, Azure OpenAI (without approved Modified Abuse Monitoring), or peer-to-peer Vast.ai nodes.
