# MedGemma 2 · 25 paired direct questions

We repeated the same 25 direct questions with the same prompt and endpoint at
16,384 total completion tokens per turn. This changes the combined reasoning and
answer allowance. It does not reserve space for an answer. The 167-case run stays
separate and paused.

| Metric | 2,048 | 16,384 |
|---|---:|---:|
| Strictly correct | 4/25 | 5/25 |
| Accepted by the original JSON parser | 5/25 | 6/25 |
| Reached completion limit | 17/25 | 12/25 |
| Mean completion tokens | 1,675 | 9,156 |
| Median request time, seconds | 43 | 300 |

Two strict answers improved and one regressed. At the higher limit, all 12 truncated
responses reported 16,383 reasoning tokens and no visible answer. Across all 25,
the endpoint attributed 228,705 of 228,910 completion tokens to reasoning.
The other 13 returned answers. Seven enclosed JSON in Markdown code fences.

Removing only outer Markdown fences before applying the same parser and scorer
recovered six correct answers, for **11/25** overall. This exploratory result is
not directly comparable with the original strict score. The earlier run did not
retain raw visible output for equivalent reprocessing. No case was dropped.

The run took about 8 minutes 40 seconds including startup at concurrency 16.
At [Modal's A100 80 GB list rate](https://modal.com/pricing) of $0.000747 per
second, this implies about $0.39 of GPU time, or $0.52 including a three-minute
idle tail. Actual billing, CPU, memory and credits may differ.

Keep the full run paused. Check the serving configuration and test thinking disabled
on the same cases before considering a higher limit. Assess fence handling consistently
across models before changing the primary scoring rule.

The study runner's pilot16k phase is restricted to the self-hosted MedGemma route.
The local records include visible answers and token counts. They exclude the separate
reasoning text. The original pilot and full run are unchanged.

## Sampling follow-up

We repeated the same 25 direct questions on the same Modal endpoint, keeping
thinking enabled, concurrency 16 and the 16,384-token cap. We used Google's
recommended temperature 1.0, top-p 0.95 and top-k 64 with seed 553. The
[serving audit](../docs/medgemma-vllm-audit.md) documents the earlier override.
Reproduce these paired counts locally with
`python -m healthcare_ai_eval.medgemma_sampling`.

| Metric | Greedy | Google sampling |
|---|---:|---:|
| Strictly correct | 5 | 4 |
| Correct after removing outer fences | 11 | 16 |
| Accepted answer strings | 6 | 6 |
| Fenced responses | 7 | 19 |
| Empty visible responses | 12 | 0 |
| Truncated responses | 12 | 0 |
| Median reasoning tokens | 6,662 | 2,462 |
| Total completion tokens | 228,910 | 79,221 |
| Median latency (seconds) | 299.7 | 194.7 |

Strict scoring gained 2 cases and lost 3.

Fence removal scoring gained 6 cases and lost 1.

All 25 responses were parseable after removing only outer Markdown fences.
The longest completion used 9,950 tokens. This single seeded run suggests that
sampling deserves further testing with thinking enabled. It does not establish a
general accuracy improvement. Strict scoring remains primary. Use the same
normalization on both arms for any sensitivity analysis. Median latency includes
cold start and queueing. The approximately 341-second window implies about $0.25
for GPU time or $0.39 including a 180-second idle tail, before CPU, memory and credits.
