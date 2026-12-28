# HealthBench Professional · Seven-model results

Kimi K3.1 Pro had the highest observed raw score (64.07%) and length-adjusted score (60.62%). Qwen4 averaged 6,277 characters per answer. Its score fell from 57.58% to 45.20% after adjustment, illustrating how response length can change the ordering. These benchmark results do not establish clinical safety.

These are exploratory Gemini 4 Hydrogen grades before GPT-5.4 calibration. Each row represents 525 unique prompts. Empty responses receive zero on both endpoints. Answers exclude errors, flags count possible refusals, and verdicts count individual rubric judgments. The adjusted metric deducts 2.94 points per 1,000 characters above 2,000 and credits shorter answers symmetrically. Means are clipped only after aggregation.

The brackets show pointwise 95% bootstrap intervals over 10,000 prompt resamples. Differences use matched prompts and are in percentage points. The last two contrast columns restrict the analysis to pairs with two answers. Thinking tokens are included in output. Saved zero cost on Modal excludes GPU time. Batch estimates use reported usage and local rates. Missing usage on failed generations makes saved generation costs incomplete.

With the private run evidence available, reproduce the tables with `python -m reporting.healthbench_plan --available`. The replay checks the original Gemini batch receipts, request and output keys, merged parts, rubric judgments, score calculations and token usage. See the [scoring and reasoning-effort analysis](healthbench_professional.md). Raw prompts, answers and judge outputs are excluded from the repository.

| Setting | Answers | Flags | Verdicts | Mean chars | Raw % | Adjusted % |
|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 medium | 525 | 0 | 1135 | 2554 | 51.65 [46.57, 56.65] | 50.02 [45.03, 54.97] |
| glm-5.3 medium | 525 | 3 | 1135 | 3228 | 51.66 [46.71, 56.43] | 48.05 [43.15, 52.78] |
| medgemma-2-26b-moe modal-bf16 | 509 | 8 | 1103 | 3602 | 34.49 [29.32, 39.42] | 29.92 [24.79, 34.84] |
| ergo-1.0 primary-v1 | 515 | 0 | 1116 | 2745 | 55.52 [51.00, 60.00] | 53.37 [48.82, 57.80] |
| kimi-k3.1-pro primary-v1 | 522 | 0 | 1128 | 3183 | 64.07 [59.63, 68.31] | 60.62 [56.19, 64.83] |
| gemma-4-26b-a4b modal-thinking-v1 | 518 | 4 | 1117 | 3606 | 34.49 [29.44, 39.55] | 29.84 [24.83, 34.83] |
| qwen4-35b-a3b modal-thinking-v1 | 517 | 3 | 1119 | 6277 | 57.58 [53.03, 62.03] | 45.20 [40.42, 49.82] |

| Model | Contrast | Raw Δ | Adjusted Δ | Both answered | Paired raw Δ | Paired adjusted Δ |
|---|---|---|---|---|---|---|
| glm-5.3 | vs DeepSeek medium | 0.01 [-4.57, 4.59] | -1.97 [-6.56, 2.58] | 525 | 0.01 | -1.97 |
| medgemma-2-26b-moe | vs DeepSeek medium | -17.16 [-22.34, -12.11] | -20.10 [-25.26, -14.99] | 509 | -16.90 | -19.92 |
| ergo-1.0 | vs DeepSeek medium | 3.87 [-0.73, 8.59] | 3.35 [-1.33, 8.10] | 515 | 5.31 | 4.73 |
| kimi-k3.1-pro | vs DeepSeek medium | 12.42 [8.44, 16.39] | 10.59 [6.55, 14.58] | 522 | 12.59 | 10.69 |
| gemma-4-26b-a4b | vs DeepSeek medium | -17.16 [-21.86, -12.62] | -20.19 [-24.87, -15.63] | 518 | -16.42 | -19.48 |
| qwen4-35b-a3b | vs DeepSeek medium | 5.93 [1.33, 10.51] | -4.82 [-9.60, -0.01] | 517 | 7.03 | -3.90 |

| Setting | Input | Output | Thinking | Saved $ | List $ | Judge input | Judge output | Judge thinking | Batch $ |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 medium | 307863 | 1822385 | 1475191 | 0.1137 | 1.8994 | 2291117 | 321439 | 242639 | 2.9237 |
| glm-5.3 medium | 309317 | 627102 | 178159 | 0.1596 | 3.1923 | 2481309 | 329720 | 249680 | 3.0974 |
| medgemma-2-26b-moe modal-bf16 | 307573 | 847238 | 381850 | 0.0000 | unknown | 2463999 | 312650 | 236831 | 3.0204 |
| ergo-1.0 primary-v1 | 322280 | 2574241 | 2256066 | 2.9894 | 8.0450 | 2239070 | 316694 | 238924 | 2.8669 |
| kimi-k3.1-pro primary-v1 | 357125 | 1874391 | 1463492 | 7.7626 | 19.4582 | 2374454 | 319387 | 239390 | 2.9785 |
| gemma-4-26b-a4b modal-thinking-v1 | 330054 | 942751 | 483793 | 0.0000 | unknown | 2500047 | 317731 | 241543 | 3.0665 |
| qwen4-35b-a3b modal-thinking-v1 | 335055 | 2209129 | 1290278 | 0.0000 | unknown | 3594159 | 345294 | 261490 | 3.9905 |

## Study design

We used one primary configuration per model on the same 525 [HealthBench Professional](https://huggingface.co/datasets/openai/healthbench-professional) prompts. DeepSeek, GLM, Ergo and Kimi used medium effort. Ergo and Kimi used new, fingerprinted checkpoints. The earlier partial Ergo checkpoint was excluded. DeepSeek and GLM low and high runs appear only in the separate effort analysis.

Gemma and Qwen ran with thinking enabled in BF16 on Modal using vLLM 0.36.0. Gemma used an A100 80 GB. Qwen used an H200, high reasoning effort and the checkpoint’s compatibility tokenizer after the native tokenizer failed to load. One nonempty Qwen answer reached the 65,536-token limit. MedGemma used a lower cap of 16,384 tokens. Differences in serving and decoding limit conclusions about the effect of model training alone.

Gemini 4 Hydrogen evaluated one criterion per request at low thinking effort. Each successful answer received the full set of criteria for its prompt. The replay verified the decisions and usage against saved outputs, including the separate batch parts for Qwen, Ergo and Kimi. The planned reference-judge comparison will use the same 50 prompts across three saved configurations, stratified by use case, prompt type and difficulty. Until that comparison is complete, treat rankings as specific to this judge.
