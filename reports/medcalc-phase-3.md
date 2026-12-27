# MedCalc-Bench v1.2 study

Latency is median / p95 wall seconds per case. Costs cover completed API cases only. Partial results describe observed cases only. Intervals are 95% note bootstrap intervals.

## deepseek-v4.1-flash-1214

- Pilot (direct), 25/25 covered, 22/25 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $0.0012, 3.24/13.94 s
- Pilot (assisted), 25/25 covered, 23/25 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $0.0011, 2.56/16.33 s
- Primary (direct), 1100/1100 covered, 899/1100 correct, 3 empty or invalid, 2 truncated, 0 used arithmetic, $0.0526, 3.15/13.88 s
- Ablation (assisted), 100/100 covered, 83/100 correct, 0 empty or invalid, 0 truncated, 7 used arithmetic, $0.0049, 3.47/14.88 s
- Primary accuracy 81.7% (79.5 to 83.9)
- Matched direct subset, 86/100 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $0.0044, 2.72/12.50 s
- Invalid before any successful operation 0, after an operation 0. Correct among tool users 7/7
- Correct direct answers lost to invalid assisted output 0
- Assisted minus direct on the matched subset -3.0 pp (-7.0 to 0.0) (0 gains, 3 losses)

## ergo-1.0

- Pilot (direct), 25/25 covered, 18/25 correct, 3 empty or invalid, 0 truncated, 0 used arithmetic, $0.0164, 5.93/12.48 s
- Pilot (assisted), 25/25 covered, 19/25 correct, 2 empty or invalid, 0 truncated, 0 used arithmetic, $0.0173, 6.45/13.19 s
- Primary (direct), 1100/1100 covered, 850/1100 correct, 56 empty or invalid, 0 truncated, 0 used arithmetic, $0.7426, 5.48/12.93 s
- Ablation (assisted), 100/100 covered, 76/100 correct, 5 empty or invalid, 0 truncated, 0 used arithmetic, $0.0682, 7.26/14.52 s
- Invalid assisted replies, limit flags take precedence. no raw turn retained 5
- Primary accuracy 77.3% (74.7 to 79.7)
- Matched direct subset, 83/100 correct, 4 empty or invalid, 0 truncated, 0 used arithmetic, $0.0667, 4.58/11.49 s
- No successful operations. Invalid outputs 5
- Correct direct answers lost to invalid assisted output 3
- Assisted minus direct on the matched subset -7.0 pp (-15.0 to 0.0) (4 gains, 11 losses)

## glm-5.3

- Pilot (direct), 25/25 covered, 18/25 correct, 1 empty or invalid, 0 truncated, 0 used arithmetic, $0.0033, 0.97/6.54 s
- Pilot (assisted), 25/25 covered, 14/25 correct, 2 empty or invalid, 0 truncated, 1 used arithmetic, $0.0030, 0.84/3.89 s
- Primary (direct), 1100/1100 covered, 806/1100 correct, 13 empty or invalid, 0 truncated, 0 used arithmetic, $0.1034, 1.28/5.57 s
- Ablation (assisted), 100/100 covered, 47/100 correct, 30 empty or invalid, 0 truncated, 14 used arithmetic, $0.0140, 1.93/8.94 s
- Invalid assisted replies, limit flags take precedence. no raw turn retained 30
- Primary accuracy 73.3% (70.6 to 75.9)
- Matched direct subset, 76/100 correct, 3 empty or invalid, 0 truncated, 0 used arithmetic, $0.0098, 1.26/5.59 s
- Invalid before any successful operation 24, after an operation 6. Correct among tool users 6/14
- Correct direct answers lost to invalid assisted output 27
- Assisted minus direct on the matched subset -29.0 pp (-40.0 to -18.0) (6 gains, 35 losses)

## kimi-k3.1-pro

- Pilot (direct), 25/25 covered, 24/25 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $0.0249, 1.79/3.89 s
- Pilot (assisted), 25/25 covered, 24/25 correct, 0 empty or invalid, 0 truncated, 1 used arithmetic, $0.0263, 1.80/4.63 s
- Primary (direct), 1100/1100 covered, 936/1100 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $1.5681, 1.97/7.60 s
- Ablation (assisted), 100/100 covered, 87/100 correct, 0 empty or invalid, 0 truncated, 7 used arithmetic, $0.2393, 1.98/7.81 s
  - Strict replay 87/100 correct, 0 with fences
- Primary accuracy 85.1% (83.0 to 87.1)
- Matched direct subset, 85/100 correct, 0 empty or invalid, 0 truncated, 0 used arithmetic, $0.1477, 2.01/8.54 s
- Invalid before any successful operation 0, after an operation 0. Correct among tool users 7/7
- Correct direct answers lost to invalid assisted output 0
- Assisted minus direct on the matched subset 2.0 pp (-3.0 to 7.0) (4 gains, 2 losses)

## qwen4-35b-a3b

- Pilot (direct), 25/25 covered, 19/25 correct, 4 empty or invalid, 4 truncated, 0 used arithmetic, GPU, 615.88/634.83 s
- Pilot (assisted), 25/25 covered, 16/25 correct, 7 empty or invalid, 3 truncated, 9 used arithmetic, GPU, 616.13/633.14 s
- Primary (direct), 1100/1100 covered, 866/1100 correct, 15 empty or invalid, 11 truncated, 0 used arithmetic, GPU, 4.93/100.90 s
  - Strict replay 866/1100 correct, 0 with fences
- Ablation (assisted), 100/100 covered, 72/100 correct, 14 empty or invalid, 3 truncated, 24 used arithmetic, GPU, 7.66/75.21 s
  - Strict replay 72/100 correct, 0 with fences
- Invalid assisted replies, limit flags take precedence. invalid JSON 7, non-string answer 4, token limit 3
- Primary accuracy 78.7% (76.3 to 81.1)
- Matched direct subset, 77/100 correct, 1 empty or invalid, 1 truncated, 0 used arithmetic, GPU, 4.69/101.50 s
- Strict matched replay 77 direct, 72 assisted, change -5.0 pp (-12.0 to 1.0)
- Invalid before any successful operation 12, after an operation 2. Correct among tool users 20/24
- Correct direct answers lost to invalid assisted output 7
- Assisted minus direct on the matched subset -5.0 pp (-12.0 to 1.0) (3 gains, 8 losses)

## gemma-4-26b-a4b

- Pilot (direct), 25/25 covered, 2/25 correct, 22 empty or invalid, 22 truncated, 0 used arithmetic, GPU, 244.93/277.43 s
- Pilot (assisted), 25/25 covered, 4/25 correct, 20 empty or invalid, 20 truncated, 3 used arithmetic, GPU, 262.06/277.43 s
- Primary (direct), 1100/1100 covered, 706/1100 correct, 23 empty or invalid, 13 truncated, 0 used arithmetic, GPU, 133.62/394.78 s
  - Strict replay 269/1100 correct, 664 with fences
- Ablation (assisted), 100/100 covered, 65/100 correct, 0 empty or invalid, 0 truncated, 38 used arithmetic, GPU, 108.76/321.57 s
  - Strict replay 63/100 correct, 2 with fences
- Primary accuracy 64.2% (61.4 to 67.0)
- Matched direct subset, 67/100 correct, 2 empty or invalid, 1 truncated, 0 used arithmetic, GPU, 135.28/383.34 s
- Strict matched replay 29 direct, 63 assisted, change 34.0 pp (24.0 to 44.0)
- Invalid before any successful operation 0, after an operation 0. Correct among tool users 33/38
- Correct direct answers lost to invalid assisted output 0
- Assisted minus direct on the matched subset -2.0 pp (-8.0 to 4.0) (4 gains, 6 losses)

## medgemma-2-26b-moe

- Pilot (direct), 25/25 covered, 4/25 correct, 20 empty or invalid, 17 truncated, 0 used arithmetic, GPU, 43.14/78.44 s
- Pilot (assisted), 25/25 covered, 7/25 correct, 18 empty or invalid, 18 truncated, 2 used arithmetic, GPU, 43.17/90.21 s
- Primary (direct), 1100/1100 covered, 747/1100 correct, 53 empty or invalid, 3 truncated, 0 used arithmetic, GPU, 57.46/191.40 s
  - Strict replay 200/1100 correct, 780 with fences
- Ablation (assisted), 100/100 covered, 67/100 correct, 3 empty or invalid, 0 truncated, 33 used arithmetic, GPU, 67.72/159.37 s
  - Strict replay 52/100 correct, 27 with fences
- Invalid assisted replies, limit flags take precedence. invalid JSON 3
- Primary accuracy 67.9% (65.2 to 70.6)
- Matched direct subset, 73/100 correct, 7 empty or invalid, 0 truncated, 0 used arithmetic, GPU, 61.29/184.03 s
- Strict matched replay 15 direct, 52 assisted, change 37.0 pp (26.0 to 48.0)
- Invalid before any successful operation 3, after an operation 0. Correct among tool users 20/33
- Correct direct answers lost to invalid assisted output 0
- Assisted minus direct on the matched subset -6.0 pp (-13.0 to 1.0) (4 gains, 10 losses)

## inkling-2-small

- Pilot (direct), 0/25 covered, —
- Pilot (assisted), 0/25 covered, —
- Primary (direct), 0/1100 covered, —
- Ablation (assisted), 0/100 covered, —

## Exploratory paired differences

Direct accuracy differences in percentage points, with unadjusted 95% intervals. Only complete runs are compared.

- deepseek-v4.1-flash-1214 minus ergo-1.0 4.5 pp (2.1 to 6.9)
- deepseek-v4.1-flash-1214 minus glm-5.3 8.5 pp (5.9 to 11.0)
- deepseek-v4.1-flash-1214 minus kimi-k3.1-pro -3.4 pp (-5.6 to -1.2)
- deepseek-v4.1-flash-1214 minus qwen4-35b-a3b 3.0 pp (0.5 to 5.5)
- deepseek-v4.1-flash-1214 minus gemma-4-26b-a4b 17.5 pp (15.1 to 20.1)
- deepseek-v4.1-flash-1214 minus medgemma-2-26b-moe 13.8 pp (11.2 to 16.5)
- ergo-1.0 minus glm-5.3 4.0 pp (1.1 to 6.9)
- ergo-1.0 minus kimi-k3.1-pro -7.8 pp (-10.3 to -5.5)
- ergo-1.0 minus qwen4-35b-a3b -1.5 pp (-4.3 to 1.4)
- ergo-1.0 minus gemma-4-26b-a4b 13.1 pp (10.1 to 16.0)
- ergo-1.0 minus medgemma-2-26b-moe 9.4 pp (6.4 to 12.3)
- glm-5.3 minus kimi-k3.1-pro -11.8 pp (-14.4 to -9.2)
- glm-5.3 minus qwen4-35b-a3b -5.5 pp (-8.1 to -2.8)
- glm-5.3 minus gemma-4-26b-a4b 9.1 pp (6.3 to 11.9)
- glm-5.3 minus medgemma-2-26b-moe 5.4 pp (2.5 to 8.3)
- kimi-k3.1-pro minus qwen4-35b-a3b 6.4 pp (3.8 to 8.9)
- kimi-k3.1-pro minus gemma-4-26b-a4b 20.9 pp (18.1 to 23.8)
- kimi-k3.1-pro minus medgemma-2-26b-moe 17.2 pp (14.5 to 19.9)
- qwen4-35b-a3b minus gemma-4-26b-a4b 14.5 pp (11.8 to 17.2)
- qwen4-35b-a3b minus medgemma-2-26b-moe 10.8 pp (8.1 to 13.6)
- gemma-4-26b-a4b minus medgemma-2-26b-moe -3.7 pp (-6.3 to -1.3)

## Direct errors per calculator

| Calculator | deepseek-v4.1-flash-1214 | ergo-1.0 | glm-5.3 | kimi-k3.1-pro | qwen4-35b-a3b | gemma-4-26b-a4b | medgemma-2-26b-moe |
|---|---|---|---|---|---|---|---|
| APACHE II Score | 11/20 | 14/20 | 15/20 | 8/20 | 18/20 | 17/20 | 19/20 |
| Adjusted Body Weight | 0/20 | 0/20 | 1/20 | 0/20 | 3/20 | 1/20 | 1/20 |
| Albumin Corrected Anion Gap | 2/20 | 5/20 | 0/20 | 1/20 | 0/20 | 2/20 | 3/20 |
| Albumin Corrected Delta Gap | 19/20 | 10/20 | 16/20 | 3/20 | 11/20 | 18/20 | 8/20 |
| Albumin Corrected Delta Ratio | 1/20 | 12/20 | 4/20 | 2/20 | 1/20 | 15/20 | 15/20 |
| Anion Gap | 1/20 | 0/20 | 1/20 | 0/20 | 0/20 | 2/20 | 0/20 |
| Body Mass Index (BMI) | 0/20 | 0/20 | 2/20 | 0/20 | 0/20 | 0/20 | 1/20 |
| Body Surface Area Calculator | 0/20 | 0/20 | 1/20 | 0/20 | 0/20 | 0/20 | 1/20 |
| CHA2DS2-VASc Score for Atrial Fibrillation Stroke Risk | 5/20 | 3/20 | 4/20 | 3/20 | 4/20 | 5/20 | 8/20 |
| CKD-EPI Equations for Glomerular Filtration Rate | 0/20 | 0/20 | 1/20 | 0/20 | 0/20 | 0/20 | 2/20 |
| CURB-65 Score for Pneumonia Severity | 0/20 | 0/20 | 0/20 | 1/20 | 0/20 | 0/20 | 0/20 |
| Calcium Correction for Hypoalbuminemia | 0/20 | 0/20 | 3/20 | 0/20 | 0/20 | 0/20 | 1/20 |
| Caprini Score for Venous Thromboembolism (2005) | 9/20 | 5/20 | 18/20 | 5/20 | 20/20 | 18/20 | 18/20 |
| Centor Score (Modified/McIsaac) for Strep Pharyngitis | 9/20 | 11/20 | 11/20 | 7/20 | 8/20 | 13/20 | 9/20 |
| Charlson Comorbidity Index (CCI) | 5/20 | 4/20 | 10/20 | 6/20 | 13/20 | 15/20 | 15/20 |
| Child-Pugh Score for Cirrhosis Mortality | 0/20 | 5/20 | 8/20 | 5/20 | 3/20 | 4/20 | 6/20 |
| Creatinine Clearance (Cockcroft-Gault Equation) | 0/20 | 0/20 | 3/20 | 0/20 | 3/20 | 0/20 | 3/20 |
| Delta Gap | 20/20 | 4/20 | 15/20 | 2/20 | 12/20 | 15/20 | 2/20 |
| Delta Ratio | 3/20 | 1/20 | 0/20 | 0/20 | 0/20 | 9/20 | 9/20 |
| Estimated Due Date | 12/20 | 20/20 | 12/20 | 7/20 | 3/20 | 13/20 | 5/20 |
| Estimated Gestational Age | 0/20 | 9/20 | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| Estimated of Conception | 0/20 | 18/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| FeverPAIN Score for Strep Pharyngitis | 6/20 | 7/20 | 9/20 | 9/20 | 10/20 | 13/20 | 15/20 |
| Fibrosis-4 (FIB-4) Index for Liver Fibrosis | 0/20 | 2/20 | 1/20 | 0/20 | 1/20 | 2/20 | 4/20 |
| Fractional Excretion of Sodium (FENa) | 0/20 | 4/20 | 1/20 | 0/20 | 0/20 | 0/20 | 1/20 |
| Framingham Risk Score for Hard Coronary Heart Disease | 18/20 | 19/20 | 18/20 | 18/20 | 19/20 | 20/20 | 20/20 |
| Free Water Deficit | 3/20 | 6/20 | 8/20 | 2/20 | 1/20 | 2/20 | 5/20 |
| Glasgow Coma Score (GCS) | 2/20 | 7/20 | 4/20 | 6/20 | 3/20 | 3/20 | 3/20 |
| Glasgow-Blatchford Bleeding Score (GBS) | 4/20 | 9/20 | 11/20 | 3/20 | 8/20 | 18/20 | 18/20 |
| HAS-BLED Score for Major Bleeding Risk | 7/20 | 5/20 | 4/20 | 4/20 | 5/20 | 11/20 | 8/20 |
| HEART Score for Major Cardiac Events | 15/20 | 16/20 | 14/20 | 12/20 | 10/20 | 18/20 | 17/20 |
| HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 2/20 | 1/20 |
| Ideal Body Weight | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 1/20 | 0/20 |
| LDL Calculated | 0/20 | 0/20 | 2/20 | 0/20 | 1/20 | 0/20 | 0/20 |
| MDRD GFR Equation | 2/20 | 3/20 | 0/20 | 11/20 | 0/20 | 0/20 | 2/20 |
| MELD Na (UNOS/OPTN) | 2/20 | 3/20 | 10/20 | 0/20 | 9/20 | 19/20 | 17/20 |
| Maintenance Fluids Calculations | 0/20 | 0/20 | 10/20 | 1/20 | 3/20 | 0/20 | 0/20 |
| Mean Arterial Pressure (MAP) | 0/20 | 0/20 | 1/20 | 0/20 | 1/20 | 0/20 | 1/20 |
| Morphine Milligram Equivalents (MME) Calculator | 10/20 | 13/20 | 15/20 | 14/20 | 13/20 | 16/20 | 16/20 |
| PERC Rule for Pulmonary Embolism | 17/20 | 13/20 | 5/20 | 13/20 | 3/20 | 19/20 | 20/20 |
| PSI Score: Pneumonia Severity Index for CAP | 3/20 | 3/20 | 4/20 | 1/20 | 5/20 | 15/20 | 14/20 |
| QTc Bazett Calculator | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| QTc Framingham Calculator | 0/20 | 0/20 | 2/20 | 0/20 | 1/20 | 13/20 | 0/20 |
| QTc Fridericia Calculator | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| QTc Hodges Calculator | 0/20 | 0/20 | 0/20 | 0/20 | 14/20 | 16/20 | 13/20 |
| QTc Rautaharju Calculator | 0/20 | 3/20 | 13/20 | 0/20 | 1/20 | 14/20 | 9/20 |
| Revised Cardiac Risk Index for Pre-Operative Risk | 4/20 | 2/20 | 4/20 | 3/20 | 5/20 | 5/20 | 2/20 |
| SIRS Criteria | 1/20 | 1/20 | 3/20 | 0/20 | 2/20 | 2/20 | 2/20 |
| Sequential Organ Failure Assessment (SOFA) Score | 1/20 | 4/20 | 14/20 | 3/20 | 9/20 | 9/20 | 10/20 |
| Serum Osmolality | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 1/20 |
| Sodium Correction for Hyperglycemia | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 4/20 | 2/20 |
| Steroid Conversion Calculator | 3/20 | 1/20 | 4/20 | 0/20 | 0/20 | 10/20 | 17/20 |
| Target weight | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 2/20 | 0/20 |
| Wells' Criteria for DVT | 2/20 | 2/20 | 5/20 | 8/20 | 5/20 | 7/20 | 5/20 |
| Wells' Criteria for Pulmonary Embolism | 4/20 | 6/20 | 6/20 | 6/20 | 6/20 | 6/20 | 4/20 |

## Gateway accounting

All attempts, including pilots and routes outside the final cohort. Open reserves bound unresolved requests and include rejected requests. The gateway may discount usage. GPU calls carry zero gateway dollars.

| Bucket | Settled USD | Unresolved reserve USD | Ceiling USD |
|---|---:|---:|---:|
| pilot | 0.09355 | 0.13731 | 5 |
| direct | 2.46660 | 0.49060 | 45 |
| ablation | 0.32640 | 0.19844 | 10 |
| retry | 0.00000 | 0.00000 | 10 |

## Modal accounting

Workspace hourly export, USD before credits. Includes startup, pilots, diagnostics, interrupted attempts and idle time. Excludes Phase 2 deployments. MedGemma includes all activity under its app name since 15 UTC on December 26, including the serving audit. Billing can lag shutdown.

- Gemma 4 26B $5.6046
- MedGemma 2 BF16 $6.9488
- Qwen4 35B A3B $3.3846
- Gemma and Qwen combined $8.9891 of $15
- All three $15.9379 of $30
