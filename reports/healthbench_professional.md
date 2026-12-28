# HealthBench Professional · Does higher reasoning effort help?

**Interim research note · 26 December 2026 · Phase 2A**

This analysis covers seven settings across three models. See the [seven-model comparison](healthbench_primary.md) for the expanded results. The ten-model study and reference-judge comparison remain open.

Higher effort produced no clear score gain on these 525 clinician prompts. From low to high, DeepSeek V4.1 Flash gained 0.65 length-adjusted points and GLM 5.3 lost 0.97. Both paired intervals include gains and losses of several points. DeepSeek used 73% more output tokens at high effort. GLM used 4% more, with its lowest usage at medium. An effort label alone tells us little about realized computation. Keep medium as the primary setting for both families. These exploratory results do not establish equivalence or justify a separate claim of an effort advantage.

The two medium settings were almost tied on raw score. GLM wrote about 674 more characters per answer, which accounts for almost all of its two-point adjusted deficit. MedGemma 2 had the lowest scores and most empty replies. Its different serving setup and smaller output cap prevent attributing that gap to specialization.

## What the tables measure

Each question contributes equally. Sum points for met criteria, including negative weights, and divide by all available positive points. Subtract 0.0147 for every 500 characters above 2,000, with a symmetric credit below it. Clip only the aggregate to [0, 1]. A failed trajectory gets zero on both endpoints, without a brevity credit. Scores are percentages of rubric credit. A score of 50 does not mean half the tasks passed.

Brackets give pointwise 95% percentile intervals from 10,000 prompt resamples with replacement, NumPy seed 20261226. Each contrast resamples the same prompt IDs in both arms and subtracts the clipped means in percentage points. The last two contrast columns restrict analysis to pairs with two answers. No multiplicity adjustment or confirmatory tests. Single generations and one judge leave model and judge variability unmeasured. Prompt resampling cannot address unknown dependence between cases or establish clinical safety.

Answers and mean characters exclude errors. Flags count conservative refusal-pattern matches among answers, without manual adjudication. Verdicts count rubric decisions. The last table separates saved generation estimates, uncached candidate list estimates and estimated Google Batch judging, all in USD. Thinking is included in output. Ergo appears only for accounting.

| Setting | Answers | Flags | Verdicts | Mean chars | Raw % | Adjusted % |
|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 low | 524 | 0 | 1134 | 2436 | 51.31 [46.31, 56.23] | 50.03 [45.08, 54.92] |
| deepseek-v4.1-flash-1214 medium | 525 | 0 | 1135 | 2554 | 51.65 [46.57, 56.65] | 50.02 [45.03, 54.97] |
| deepseek-v4.1-flash-1214 high | 524 | 0 | 1132 | 2551 | 52.29 [47.26, 57.14] | 50.67 [45.75, 55.46] |
| glm-5.3 low | 525 | 3 | 1135 | 3255 | 52.18 [47.21, 56.93] | 48.49 [43.53, 53.25] |
| glm-5.3 medium | 525 | 3 | 1135 | 3228 | 51.66 [46.71, 56.43] | 48.05 [43.15, 52.78] |
| glm-5.3 high | 525 | 4 | 1135 | 3236 | 51.15 [46.12, 56.00] | 47.52 [42.55, 52.30] |
| medgemma-2-26b-moe modal-bf16 | 509 | 8 | 1103 | 3602 | 34.49 [29.32, 39.42] | 29.92 [24.79, 34.84] |

| Model | Contrast | Raw Δ | Adjusted Δ | Both answered | Paired raw Δ | Paired adjusted Δ |
|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 | medium − low | 0.35 [-3.18, 3.84] | 0.00 [-3.52, 3.49] | 524 | 0.35 | 0.01 |
| deepseek-v4.1-flash-1214 | high − low | 0.98 [-2.48, 4.44] | 0.65 [-2.80, 4.12] | 523 | 0.99 | 0.67 |
| deepseek-v4.1-flash-1214 | high − medium | 0.64 [-2.88, 4.16] | 0.65 [-2.86, 4.16] | 524 | 0.64 | 0.65 |
| glm-5.3 | medium − low | -0.51 [-4.19, 3.16] | -0.43 [-4.08, 3.25] | 525 | -0.51 | -0.43 |
| glm-5.3 | high − low | -1.03 [-4.40, 2.26] | -0.97 [-4.33, 2.33] | 525 | -1.03 | -0.97 |
| glm-5.3 | high − medium | -0.51 [-3.89, 2.83] | -0.54 [-3.88, 2.79] | 525 | -0.51 | -0.54 |

| Setting | Input | Output | Thinking | Saved $ | List $ | Judge input | Judge output | Judge thinking | Batch $ |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 low | 307764 | 1472268 | 1144780 | 0.0929 | 1.5492 | 2242621 | 319249 | 240505 | 2.8791 |
| deepseek-v4.1-flash-1214 medium | 307863 | 1822385 | 1475191 | 0.1137 | 1.8994 | 2291117 | 321439 | 242639 | 2.9237 |
| deepseek-v4.1-flash-1214 high | 307818 | 2539843 | 2192720 | 0.4942 | 2.6168 | 2287290 | 321241 | 242133 | 2.9201 |
| glm-5.3 low | 309317 | 814180 | 360856 | 0.2008 | 4.0154 | 2487567 | 328274 | 247760 | 3.0967 |
| glm-5.3 medium | 309317 | 627102 | 178159 | 0.1596 | 3.1923 | 2481309 | 329720 | 249680 | 3.0974 |
| glm-5.3 high | 309317 | 850490 | 398024 | 0.2025 | 4.1752 | 2483609 | 324533 | 244655 | 3.0797 |
| medgemma-2-26b-moe modal-bf16 | 307573 | 847238 | 381850 | 0.0000 | unknown | 2463999 | 312650 | 236831 | 3.0204 |
| ergo-1.0 medium | 141153 | 1397578 | 1227027 | 0.8668 | 4.3339 | 0 | 0 | 0 | 0.0000 |

## Evidence reconciliation

The dataset contains 525 unique prompts and 1,135 criteria. All seven processed sets match the prompt IDs exactly, with one replicate per ID. The replay checked all 3,657 saved answers against the conversation turns, default system-message hash, route, checkpoint, decoding, final text and summed turn usage. It reconstructed each judge request from the prompt, response and criterion. The legacy manifest keys link trace and rubric index. Reconstructing the actual request is necessary because these keys predate request fingerprints.

All 7,909 returned decisions identify Gemini 4 Hydrogen and ended normally. Requests used Google Batch, low thinking and a 4,096-token output cap. All booleans, weights, explanations except one, usage totals, flags, pass indicators and 3,675 raw and adjusted grade pairs reconcile. One GLM high response split the explanation key across parts. The historical parser saved an empty explanation. The normalized parser recovers 352 characters from the raw output with the same verdict. The audit explicitly checks for this single exception. Job sidecars captured pending submission status, with no model field in three. The output model versions and grade records establish the observed judge. They cannot certify provider internals or invoices. The configured GPT-5.4 reference judge was not used in these batches.

**18 errors, 18 separate refusal flags.** DeepSeek low and high each returned empty content at a length stop on different prompts, skipping one and three criteria respectively. Those two grades carry the generic rubric label. MedGemma had 14 empty length stops and two empty normal stops, skipping 32 criteria. Its 509 answered cases alone average 35.57 raw and 30.86 adjusted. One returned answer also reached the 16,384-token cap. We cannot infer the cause of an empty reply or recover missing token counts from the error records. No failed trajectory contains saved turns or a judge call. Error prompts can be linked by ID only. MedGemma's BF16 label follows the Modal run and serving code. The saved precision field alone allows either BF16 or FP8.

The seven runs recorded 2,158,969 input and 8,973,506 output tokens, including 6,131,580 thinking tokens. The six gateway runs saved $1.264 in estimates versus $17.448 at registry list prices. The saved estimates vary relative to list, and cache counts, gateway multipliers and retry receipts are insufficient to reconcile charges. MedGemma's saved zero does not price GPU time. Judge usage was 16,737,512 input and 2,257,106 output including 1,704,203 thinking tokens. At $0.75/$3.75 per million under the local Batch assumption this is $21.017. Combined list and judge estimate is $38.47 before GPU time and unobserved charges. Count unsuccessful calls separately when receipts become available.

### Ergo recovery

The independent medium checkpoint has 270 distinct in-set IDs, 264 usable answers, one empty length stop and five consecutive HTTP 402 budget failures at the end. There are 255 unseen IDs and six failed IDs. No grades exist. Its observed rate implies roughly $4.28 in uncached generation for 261 replacements, before judging, if compatible continuation were possible. Successful records match the current visible route, checkpoint, precision label, temperature 0, medium effort and 65,536 cap. They lack the experiment fingerprint that also binds configuration, endpoint, stream mode, dataset and template. The current runner rejects such legacy successes. The expanded comparison uses a fresh 525-task Ergo run and excludes the incomplete checkpoint.

## Reproduction and boundaries

From the project root with the project environment active, run `python -m reporting.healthbench` for the three tables and `pytest -q tests/test_healthbench_study.py` for arithmetic, drift and simulated calibration checks. The private replay test skips without evidence. The script reads only local files and emits aggregates. Full-run prefixes are `phase2-hb-{low,medium,high}` and `phase2-hb-modal-bf16`, each followed by two underscores and the table's model ID. The partial checkpoint shares the medium prefix. The release SHA-256 is `d44b08e6e952e04c945e2c406f02533d9e7a989a84e35820ee7efdff20c9e4e2`. The scoring reference is the local simple-evals checkout at `652c89d`. The dataset card describes this as an external approximation to the internal evaluation.
