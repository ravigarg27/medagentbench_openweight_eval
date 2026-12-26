# RQ3 — What explains MedAgentBench misses?

The eight primary runs cover 2,400 trajectories with 1,398 strict passes. Gemini, the Gemma thinking ablation and BF16 MedGemma are comparisons. The [strict replay](medagentbench_historical_revalidation.md) covers all 11 runs.

## Where scoring matters

Of 1,002 primary strict misses, 574 received credit for answer representation, 22 for route shape plus answer formatting, one for referral note shape and four for equivalent UTC timestamps. Each case counts once. Six previous credits conflicted with the recorded time window. The revised adjusted total is **1,999/2,400**. A stricter treatment of ambiguous timestamps would yield 1,995. The [adjusted audit](medagentbench_adjusted_revalidation.md) documents the decisions and reconstruction.

| Primary label after adjustment | Cases | Interpretation |
|---|---:|---|
| Retrieval or selection | 182 | Includes wrong values even when the required records were returned |
| Order payload | 141 | Order representation or content still failed |
| Order decision | 63 | 57 missing-baseline HbA1c cases and six extra orders |
| Turn limit | 13 | Agent exhausted the available rounds |
| Age calculation | 2 | Explicitly identified arithmetic errors |
| **Total** | **401** | **One primary label per remaining miss** |

Wrong values take precedence over downstream action errors. The 57 missing-baseline cases reflect ambiguity over whether an order is required when no previous result exists. The [30-case sample](../audits/medagentbench_failure_audit.csv) agrees with the reconstruction. It offers no independent clinical adjudication. Two age errors cannot bound the number of reasoning errors across mixed cases.

## Which interventions have evidence?

Retrieval, payload and turn-limit labels cover 336/401 (83.8%). The earlier 80.2% counted retrieval and payload labels under the original taxonomy. Neither percentage estimates how often a wrapper succeeds.

Holding answers fixed, adding a missing patient prefix recovered 93 historical cases and unwrapping single-item arrays recovered 21. Combined recovery was **114/399 (28.6%)** on the original set. Adding answer and field normalization increased that to 133/399. A fresh paired evaluation would be needed to measure retrieval changes because new observations affect later decisions.

## Comparisons

Gemini passed 203 tasks strictly, Inkling 202 and Kimi 200. Paired exact McNemar tests against Gemini gave p = 1.000 and 0.761 respectively. These tests do not establish equivalence. The [standings](../README.md#standings) show all scores and costs. The observed differences between BF16 MedGemma and the Gemma configurations combine model and serving differences. They cannot isolate the effect of medical training.
