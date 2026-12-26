# MedAgentBench adjusted-score and failure audit

The reconstructed scoring rules reproduce all 11 published adjusted totals and all 110 adjusted task-family counts. A closer check of time windows and timestamp representations changes ten decisions across the eight primary runs. With those changes, 1,999 of 2,400 cases pass (83.29%), compared with 2,001 (83.38%) in the published analysis. The model ranking is stable.

Use **adjusted benchmark accuracy** for this metric. It checks selected answers and actions against benchmark rules. No clinician adjudicated the trajectories in this audit. The manual audit file marks all 30 sampled rows as unverified by a clinician.

## Scores

All rows contain 300 trajectories. The timing column withdraws six credits where the response contradicted the chart. The sensitivity column also accepts four equivalent UTC representations. Neither column changes strict grades. The last three rows are separate comparisons outside the primary cohort.

| Model | Strict | Published and reproduced | Timing | Sensitivity | Sensitivity rate |
|---|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro | 200 | 287 | 287 | 287 | 95.7% |
| Inkling 2 Small | 202 | 284 | 283 | 283 | 94.3% |
| GLM 5.3 | 183 | 264 | 263 | 263 | 87.7% |
| Amazon Ergo 1.0 | 187 | 262 | 262 | 262 | 87.3% |
| DeepSeek V4.1 Flash | 182 | 253 | 253 | 253 | 84.3% |
| Qwen4 35B A3B | 165 | 248 | 247 | 251 | 83.7% |
| Mistral 5 Flash | 138 | 224 | 224 | 224 | 74.7% |
| Gemma 4, thinking off | 141 | 179 | 176 | 176 | 58.7% |
| Gemini 4 Neon | 203 | 290 | 290 | 290 | 96.7% |
| MedGemma 2 BF16 | 170 | 231 | 231 | 231 | 77.0% |
| Gemma 4, thinking on | 143 | 194 | 194 | 194 | 64.7% |

### Ten decisions that change

- Inkling, GLM and Qwen all returned the right potassium number on `task9_23` but dated the most recent observation October 26. A November 13 observation had the same value. The saved GET responses lacked that latest observation. These three cases fail the timing check.
- Gemma with thinking off denied a magnesium measurement inside 24 hours on `task5_10`, `task5_16` and `task5_27`. The reference observations were at 12:50, 13:31 and 13:35 UTC on November 12, respectively, after the 10:15 UTC cutoff. The numeric matches concealed incorrect window interpretation.
- Qwen referrals `task8_5`, `task8_25`, `task8_29` and `task8_30` passed the frozen grader after replacing only the UTC suffix Z with +00:00 in authoredOn. This leaves the instant, answer and order content intact.

### Additional review flags

Five adjusted HbA1c answers reported the correct calendar date without the full time. The published-style calculation accepts the date. Requiring the entire timestamp would remove three primary credits (DeepSeek `task10_27`, Ergo `task10_20` and `task10_27`), one BF16 credit and one Gemma thinking credit. Gemma off `task5_19` quoted the correct effective time and a conflicting second time. Withholding that credit too would give 1,995/2,400 under the sensitivity rules.

BF16 `task5_27` passed with an empty answer and no order, although its GET history lacked the latest eligible observation. The reference grader explicitly accepts an empty answer here. The strict baseline also retains the known `task8_2` exception as a historical failure. The [separate bounds-check replay](medagentbench_historical_revalidation.md) would add one BF16 pass, bringing its adjusted total to 232/300 (77.3%) if applied alone. The three length errors remain failures.

## Failure taxonomy

The eight primary runs have 1,398 strict passes and 1,002 strict misses. The reconstruction credits 580 answer normalizations and 23 field-shape adjustments. All 22 medication route cases also needed answer normalization. One Qwen referral (`task8_28`) needed only a note-array conversion. The interactive report groups all three Qwen shape cases together in its spec field. The 580 formatting cases break down as 15 age, 89 magnesium, 182 glucose, 154 potassium and 140 HbA1c. The published 441/139 split omits the age category and understates HbA1c by one.

| Primary substantive failure | Published | Reconstructed | Sensitivity |
|---|---:|---:|---:|
| Retrieval, selection or time window | 175 | 176 | 182 |
| Order payload | 145 | 145 | 141 |
| Omitted or extra order | 64 | 63 | 63 |
| Turn limit | 13 | 13 | 13 |
| Age calculation | 2 | 2 | 2 |
| **Total** | **399** | **399** | **401** |

All 30 labels in the [original sample](../audits/medagentbench_failure_audit.csv) agree with the reconstruction. The original full label ledger was unavailable. The one-case net difference cannot be attributed to a specific published label. The reconstruction gives wrong values precedence over the resulting action. Gemma off `task5_3`, `task5_17` and `task9_3` each have both. Assigning all three to orders instead gives 173 retrievals and 66 order errors. The published 175/64 is within this range.

Of 63 order decisions, 57 returned the correct missing-value sentinel but omitted an HbA1c order when no prior result existed. The prompt requests an order for results older than one year and specifies a sentinel for missing results. The grader also requires an order for missing results. The other six were extra orders with the right value. The 57 are benchmark-policy disagreements and warrant separate reporting from judgments about patient safety.

### Evidence behind the retrieval labels

The 176 are partitioned by recorded evidence. A rejected date query takes precedence, followed by a nonlocal lab code without local-code retry, whether the required records were returned, and then paging evidence.

| Evidence | Cases |
|---|---:|
| Next page advertised, required observation(s) missing, no paging request detected | 97 |
| Some paging, required observation still missing | 2 |
| Potassium LOINC query without a local K retry | 31 |
| Date query returned HTTP 400 | 22 |
| Empty patient search | 12 |
| Necessary record(s) returned but reported selection or calculation wrong | 5 |
| Other incomplete or filtered lookups | 7 |

These signals do not establish a sole cause. Of 43 retrieval failures involving LOINC, 12 also queried the local code. The published 103 first-page and 42 code-mismatch counts could not be independently reproduced. The two age errors are directly identifiable. Other calculation or interpretation failures could sit inside mixed categories.

### What software fixes actually recovered

Under the sensitivity rules, retrieval, payload and turn-limit labels account for 336/401 (83.8%). The published 80.2% is the share assigned to retrieval and payload categories (320/399). It is a hypothesis about potential coverage.

In an offline intervention on recorded POST bodies, adding a missing Patient/ prefix for an already matching identifier and unwrapping single-item arrays converted **114/399 (28.6%)** historical substantive misses to strict passes. This includes 93 prefix cases and 21 array cases. Preserving the original answers and all other fields isolates the write repair. Combining those changes with answer and note/route normalization yielded 133/399. The four UTC-only corrections are separate. A new GET response could alter all later actions, so measuring a read wrapper requires a new agent run.

## Method and provenance

The audit verified all 95 [frozen manifest](../audits/baseline-f3ba71d.json) hashes, fetched 196 distinct complete local FHIR bundles, and matched 3,300 unique trajectories to historical grades. No model calls were made. The original forensic script was unavailable. This independent reconstruction derives reference values and order counts from frozen tasks and FHIR data. It checks the first measurement with the expected units when present, otherwise the first candidate after removing identifiers and dates. It accepts calendar dates for HbA1c, checks missing-result sentinels and uses the reference tolerance for glucose means. For a supported value, it tests a canonical answer against the original order history. Route and note conversions are then tried separately and in combination. This procedure measures benchmark equivalence using known answers. It is not a deployable answer parser or a complete medical chart review.

The official grader ignores some text by design. For example, 128 primary strict passes on task 5 had no eligible magnesium result and were graded on withholding the order. Strict successes were preserved in the sensitivity calculation. Targeted screening and inspection of dates, contradictory statements, returned resource IDs and order differences may miss other free-text issues. Wilson intervals in the summary quantify task sampling only.

Local evidence lives in `runs/adjusted-f3ba71d/`. Run `.venv/bin/python -B runs/adjusted-f3ba71d/audit.py` from the repository root with the saved FHIR cache. The companion fetch script refreshes that cache from local HAPI. The cache SHA-256 is `98e1723c7527d9c0ce4b02416d62c763c68a973290dbaa8848de166de38daf9c`. The directory contains the full case ledger, 18 review flags and model summaries. Raw FHIR responses stay local.
