# Phase 3 cross-model quality review

7 complete configurations. Each has 1,100 direct scores and the same 100 assisted cases across 49 calculators. All paired notes are distinct and separate from pilot notes. The primary set includes the pilot questions in fresh conversations.

## Scoring sensitivity

Direct counts use 1,100 questions. Arrows compare the same 100 questions without and with calculator access. The study removes outer Markdown fences on GPU routes. Strict scoring requires JSON without that recovery on every route.

| Model | Direct | Strict direct | Study pair | Strict pair | Gains | Losses | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 899 | 899 | 86 → 83 | 86 → 83 | 0 | 3 | 0.9062 |
| Ergo 1.0 | 850 | 850 | 83 → 76 | 83 → 76 | 4 | 11 | 0.7108 |
| GLM 5.3 | 806 | 806 | 76 → 47 | 76 → 47 | 6 | 35 | 3.412e-05 |
| Kimi K3.1 Pro | 936 | 936 | 85 → 87 | 85 → 87 | 4 | 2 | 1 |
| Qwen4 35B A3B | 866 | 866 | 77 → 72 | 77 → 72 | 3 | 8 | 0.9062 |
| Gemma 4 26B | 706 | 269 | 67 → 65 | 29 → 63 | 4 | 6 | 1 |
| MedGemma 2 BF16 | 747 | 200 | 73 → 67 | 15 → 52 | 4 | 10 | 0.8978 |

Exploratory two-sided exact McNemar tests use only gains and losses under study scoring. Holm adjustment covers the completed models in this table. The original bootstrap intervals remain unadjusted. These tests concern the full interaction, including failures to format a response. A large p-value does not establish equivalent performance.

Models crossing the adjusted 0.05 threshold under study scoring include GLM 5.3.

## Record checks

- Regraded 8,400 extracted answers. Replayed 3,700 cases with saved visible responses. Other cases retain the original strict extraction. Their raw formatting cannot be recovered.
- Matched 4,921 settled gateway calls to the scored cases by model, phase and case, including follow-up calls. This excludes pilots and unresolved reserves. GPU billing is separate.
- Checked unique keys, call counts, token bounds, positive latency, recorded GPU sampling settings and available route metadata. The superseded greedy MedGemma checkpoint is excluded. Gateway records lack per-case decoding metadata. These checks cannot establish backend revision or clinical validity.

Rebuild locally with `.venv/bin/python -m reporting.medcalc_review` using the original checkpoints and ledger.
