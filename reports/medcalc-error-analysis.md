# Why medical calculations missed the benchmark

[Read the interactive article](https://ravigarg27.github.io/medagentbench_openweight_eval/studies/medcalc-bench/) · [Aggregate evidence](../reporting/medcalc_errors.json) · [Audit code](../reporting/medcalc_errors.py)

Across 7,700 direct answers, the grader marked 1,890 wrong. In 163 cases it
could not extract a nonempty answer. The other 1,727 returned a nonempty string
that failed scoring. This includes malformed values as well as incorrect numbers.
The 29 length stops overlap the misses. All seven models passed 476 questions
and all seven missed 51. The total score alone cannot show what went wrong.

## How much did the answer key change?

The authors recommend [Verified v1.0.8](https://github.com/nikhilk7153/MedCalc-Bench-Verified/tree/v1.0.8)
over v1.2. For a sensitivity check I required identical row number, calculator ID,
note and question text. The original file contains one repeated prompt. Matching
only on text would count it twice. Of 977 unchanged questions, 32 reference
answers changed, including seven HEART scores and four Wells PE scores.

With the original scoring code and the new references and bounds, 71 of 1,564
previous misses passed. Of 5,275 original passes, 31 failed. Across 6,839 responses
this raised agreement by 0.58 percentage points. Changes in either direction
demonstrate dependence on the answer key. The newer version may still contain
errors. The 123 changed prompts were excluded. No full Verified score is claimed.

For the six ECG examples I checked both values against the notes. The Bazett and
Fridericia equations in [Vandenberk et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4937268/)
require division. The [CDC table](https://www.cdc.gov/mmwr/volumes/71/rr/rr7103a1.htm)
supports the factors used by the benchmark in the two medication examples.
Verified names that guideline explicitly in the revised medication questions.

## Recomputing references and testing alternative answers

I selected these five groups after reviewing score patterns. Each has 20 questions
with seven responses each. I recomputed the 100 references from the dataset's
structured inputs with the [pinned benchmark definitions](https://github.com/ncbi-nlp/MedCalc-Bench/tree/20b10f9d66a8c3b0356ae3138533f5ec91666b6a/calculator_implementations).
All 100 matched. This checks arithmetic against dataset conventions. It cannot
verify the original chart annotations, formula selection or medical validity.

Cells show **matches to the alternative / all misses**, including invalid replies
in the denominator. No primary verdict changed.

| Model | PERC | Delta Gap | Corrected Delta Gap | Due date | Framingham risk |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 15/17 | 19/20 | 19/19 | 11/12 | 1/18 |
| Ergo 1.0 | 10/13 | 3/4 | 2/10 | 0/20 | 0/19 |
| GLM 5.3 | 4/5 | 13/15 | 14/16 | 11/12 | 0/18 |
| Kimi K3.1 Pro | 13/13 | 0/2 | 0/3 | 6/7 | 0/18 |
| Qwen4 35B A3B | 0/3 | 11/12 | 10/11 | 2/3 | 0/19 |
| Gemma 4 26B | 16/19 | 8/15 | 4/18 | 10/13 | 1/20 |
| MedGemma 2 BF16 | 12/20 | 0/2 | 0/8 | 5/5 | 0/20 |
| **All** | **70/90** | **54/70** | **49/85** | **45/72** | **2/132** |

- **PERC** counts risk findings out of eight. I tested whether a plain numeric
  answer equaled eight minus that count. The small number of possible scores
  makes coincidental matches plausible. The name of the checklist alone does
  not settle how a model interpreted “criteria met.”
- **Delta Gap** uses the anion gap minus 12. I tested subtracting another
  (24 − bicarbonate), also after the albumin adjustment in the corrected variant.
  Both this and the PERC test require absolute error at most 0.0000001, with
  no relative tolerance. No explanations were inferred from hidden reasoning.
- **Due date** uses 280 days plus the difference between cycle length and 28.
  I compared dates after adding nine calendar months, clipping to the last
  valid day of the destination month, then adding seven days and the same
  cycle adjustment. Of 52 wrong dates, 51 differed by at most three days.
  The other 20 misses had no answer.
- **Framingham hard coronary heart disease** uses sex-specific continuous
  equations, with missing smoking or treatment flags set to zero and the final
  percentage rounded to three decimals. Of 132 misses, 43 contained a percent
  sign. I removed a trailing sign only from simple numeric percentages and
  applied the original bounds. Two passed. The other 130 misses remain unresolved
  by that check. Seven scoring intervals contained no integer. Out of 49 replies
  on those questions, 38 supplied whole numbers (optional trailing percent sign
  or zero decimals). Twelve matched the nearest integer to the reference. These
  diagnostics can overlap and do not confer additional credit. This differs from the ECG formula also called Framingham.

## Evidence from calculator calls

The 100 assisted questions were selected before this audit. The following
subgroups were examined after seeing outcomes. The requests reveal operands
and operations. They do not show every step a model took internally.

- Across the six Bazett and Fridericia cases, MedGemma supplied the annotated
  inputs and computed the correct square or cube root in every case. Of five
  requests to multiply at the last step, four returned the erroneous product
  within 0.01 ms. One returned a passing result different from the product.
  The sixth request divided and passed. The formula requires division in both
  families. All 42 direct answers on these questions passed.
- On two daily morphine milligram equivalent questions, Gemma and MedGemma
  produced four retained multi-step traces. All used the annotated daily amounts,
  and all eight multipliers differed from the benchmark's table. Each final
  sum reproduced the answer and failed the reference. The third assisted question
  in this family had no retained calculation sequence. These are observations
  about a benchmark, unsuitable for dosing decisions.

All four gateway models lack complete direct raw transcripts. Three lack assisted
turn histories too. I cannot partition all misses into extraction, arithmetic,
unit conversion, formula choice and faulty references. The patterns were selected
after inspection, and outputs on a shared question are correlated. The counts are
descriptive. No causal rates or corrected leaderboard follow from them.

## Reproduction

With the [pinned v1.2 split](https://huggingface.co/datasets/ncbi/MedCalc-Bench/blob/83a1a56d6b53f8d4c0e03f0ba9699becf524a595/test_data_11_18_final.csv)
and local checkpoints, save the [Verified test CSV](https://raw.githubusercontent.com/nikhilk7153/MedCalc-Bench-Verified/801592132bfd833f049b517a4e013e00a5fc40fa/datasets/test_data.csv)
as `data/medcalc/verified.csv`. Run `.venv/bin/python -m reporting.medcalc_verified`
for the answer-key comparison. For the original pattern analysis, run
`.venv/bin/python -m reporting.medcalc_errors`. This reads the same seven runs
as the December review, excludes the superseded MedGemma run and makes no
requests. The public checkout needs only the two aggregate JSON files to rebuild
the post with `.venv/bin/python -m reporting.medcalc_post`.
