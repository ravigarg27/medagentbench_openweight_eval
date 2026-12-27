# Can you trust AI to do medical math? I tested seven models on 1,100 questions.

[Read the full interactive article](https://ravigarg27.github.io/medagentbench_openweight_eval/studies/medcalc-bench/) · [Read the error investigation](medcalc-error-analysis.md)

Kimi answered 936 questions correctly, but even the highest scoring model missed
164. On 51 questions all seven models missed. I looked beyond the scores to find
out what went wrong.

- On the eight-item PERC checklist, 70 of 90 misses counted exactly the opposite
  side of the checklist. A match alone cannot show how the model interpreted it.
- Across two Delta Gap variants, 103 of 155 misses matched a related formula with
  one extra subtraction. That pattern fit 38 of DeepSeek’s 39 misses.
- On estimated due dates, 45 of 52 incorrect dates matched adding nine months and
  seven days instead of 280 days, with the same cycle adjustment.
- On Framingham heart disease risk, only eight of 140 attempts passed.
  Removing a percent sign rescued just two more.

The strongest evidence came from six ECG questions that MedGemma got right
directly. With calculator access, it missed four. In each miss it computed the
right correction factor, then multiplied by it when the formula required division.
The calculator did exactly what the model asked.

## What happened when I offered a calculator?

On 100 medical calculation questions, GLM-5.3 answered 76 correctly on its own.
When we offered a calculator, it answered 47 correctly. The most informative number
was 27. That many previously correct answers became empty or failed our response
format checks.

This matters for anyone evaluating a model with tools. A second way to respond
can introduce a second way to fail. These results measure the complete interaction,
including whether the model returns a usable answer. We cannot infer that using a
calculator made the arithmetic worse.

## How we tested it

We used [NCBI's MedCalc-Bench](https://huggingface.co/datasets/ncbi/MedCalc-Bench/blob/83a1a56d6b53f8d4c0e03f0ba9699becf524a595/README.md)
with 20 questions for each of 55 calculators. The older 1,047-question release
has a different denominator. Our primary test asked for an answer to each of
1,100 questions. Each model saw the note and question in a new conversation.
We supplied no worked example, extracted inputs, formula, or answer key.

For a separate 100-question comparison, each model could request up to eight
arithmetic operations, choosing both the operation and operands. We matched each
assisted answer to that model's direct answer on the same question. We excluded
the 25 pilot notes from this comparison. The model could also answer immediately.
The comparison measures the effect of offering that interface, including the
additional instructions. Models chose when to use it, so users and nonusers
of the calculator are not randomized groups.

## What the aggregate score hides

DeepSeek V4.1 Flash answered 899 of 1,100 questions correctly (81.7%, 95% interval
79.5–83.9%). GLM-5.3 answered 806 correctly (73.3%, 70.6–75.9%). Ergo 1.0 scored 850 of 1,100
(77.3%, 74.7–79.7%). The paired difference between DeepSeek and GLM was 8.5
percentage points (5.9–11.0). We resampled notes 5,000 times
so identical notes stayed together. These intervals reflect variation in the
questions sampled, with no adjustment for multiple comparisons.

Even the higher overall score obscured concentrated misses. DeepSeek missed all
20 Delta Gap questions and 19 of 20 Albumin Corrected Delta Gap questions. DeepSeek
and GLM each missed 18 of 20 Framingham hard coronary heart disease risk questions.
The scores tell us where to inspect the calculation conventions and model answers.
They cannot identify a clinical cause for each disagreement.

On the matched subset, DeepSeek went from 86 to 83 correct (−3 percentage points,
95% interval −7 to 0). It used the calculator on seven questions. GLM used it
on 14. GLM gained six correct answers and lost 35 (net −29 points, −40 to −18).
Its empty or invalid response count rose from three to 30. The older logs cannot distinguish malformed tool requests from other invalid replies.

Ergo scored 83 directly and 76 with access (−7 points, −15 to 0). It never
completed a calculator operation in those 100 cases. Its results illustrate why
a change between prompts cannot be attributed to arithmetic execution alone.

## The answer parser can change the conclusion

Kimi K3.1 Pro answered 936 of 1,100 questions correctly (85.1%). On the matched
questions it moved from 85 to 87 correct, a two-point change with a 95% interval
from −3 to +7. Qwen4 answered 866 correctly (78.7%) and moved from 77 to 72
on the paired comparison (−12 to +1 points). Seven of its eight losses became
invalid responses. Of the 14 invalid assisted answers overall, seven failed JSON
parsing, four supplied a non-string answer and three hit the token limit.

MedGemma 2 offers a caution about evaluation design. Strict JSON parsing accepted
only 15 correct direct answers on the matched questions and 52 assisted answers.
Removing a surrounding Markdown fence before parsing raised those counts to 73
and 67. That changes the estimated effect from +37 points to −6 (95% interval
−13 to +1). The model had already generated these answers. Only the parser
changed. Direct replies often wrapped JSON in a code block, while assisted replies
did so less often. We cannot attribute the apparent strict-score gain to arithmetic.

Gemma 4 showed the same pattern. Its strict paired score rose from 29 to 63.
With outer fences removed, it went from 67 to 65 (−2 points, 95% interval
−8 to +4). It used the calculator on 38 questions and got 33 of those right.

Across all direct questions, fence removal raised MedGemma from 200 to 747 correct
(67.9%) and Gemma 4 from 269 to 706 (64.2%). Qwen had no fences. Older gateway
runs retained only the extracted answer, so the same replay is unavailable there.

The ordering of the two Google models reverses under strict JSON scoring. It
would be misleading to describe the gap as a difference in arithmetic ability.
The [cross-model review](medcalc-phase-3-review.md) also tests the seven paired
changes using exact McNemar tests with Holm adjustment. Only GLM's decline
crossed the adjusted 0.05 threshold. These exploratory tests describe the 100
selected questions, covering 49 of the 55 calculators.

## Cost, latency and comparability

The gateway ledger recorded $1.5681 for Kimi's 1,100 direct cases. The median was 1.97
seconds per case. MedGemma's median was 57.46 seconds, and Gemma's was 133.62.
These are concurrent wall times, including queueing and startup. The
[accounting tables](medcalc-phase-3.md) separate gateway spend, unresolved
reservations and Modal runtime across pilots, diagnostics and the main runs.

Seven of eight configurations completed both arms. Inkling required positive
pay-as-you-go credit. The prior 167 greedy MedGemma cases are excluded.
The three GPU configurations used thinking with 16,384 completion tokens per
turn. Gateway models used 2,048. The calculator intervention was matched within
each model. Decoding, provider and parsing differences complicate cross-model
comparisons.

Published scores may use older data, MedCalc-Bench Verified, different prompts,
other extraction rules or different tools. Even releases with 1,100 cases can
differ. The grader follows calculator-specific rounding and stored bounds and
does not independently verify units. Training exposure is unknown. These scores
cannot establish clinical readiness. See the [methods](../docs/medcalc-phase-3.md)
for pinned sources, protocol details and reproduction commands.
