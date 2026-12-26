# Historical MedAgentBench revalidation

Stanford’s frozen reference grader returned 3,299 verdicts across 3,300 saved trajectories. All 1,914 passes and 1,385 failures matched their historical grades. The remaining trajectory raised a reference-grader exception that the original harness had counted as a failure.

## Results

Each run covers the same 300 tasks. The strict replay column counts passes, with the one missing verdict shown separately. The diagnostic pass changed only the array bounds check in the reference grader.

| Model | Historical passes | Strict replay passes | Diagnostic passes |
| --- | ---: | ---: | ---: |
| Gemini 4 Neon | 203 | 203 | 203 |
| Inkling 2 Small | 202 | 202 | 202 |
| Kimi K3.1 Pro | 200 | 200 | 200 |
| Amazon Ergo 1.0 | 187 | 187 | 187 |
| GLM 5.3 | 183 | 183 | 183 |
| DeepSeek V4.1 Flash | 182 | 182 | 182 |
| MedGemma 2 BF16 | 170 | 170 plus 1 exception | 171 |
| Qwen4 35B A3B | 165 | 165 | 165 |
| Gemma 4, thinking on | 143 | 143 | 143 |
| Gemma 4, thinking off | 141 | 141 | 141 |
| Mistral 5 Flash | 138 | 138 | 138 |

## BF16 MedGemma

On `task8_2`, the final assistant message mentioned `POST`. The reference helper `extract_posts` attempted to read the following history item, which was past the end of the list. The historical grade recorded both a failure and an IndexError. The current harness surfaced the exception. The strict replay therefore has 170 passes, 129 failures and one unresolved verdict.

A second replay used a temporary copy of the grader with `idx < len(results.history)` changed to `idx + 1 < len(results.history)` before accessing the next item. This yielded a pass for `task8_2` and reproduced the other 3,299 verdicts. The diagnostic result is 171/300 (57.0%), a 0.33 percentage point increase over the historical 170/300 (56.7%). Both results place MedGemma seventh.

Three other BF16 trajectories hit the generation length limit with empty answers. Both passes counted `task3_1`, `task3_23` and `task4_24` as failures. Their recovery would require new generation.

## Verification and scope

- The [historical manifest](../audits/baseline-f3ba71d.json) pins baseline `f3ba71d`. All 95 frozen file hashes matched before and after replay. All 22 retained full-run MedAgentBench trajectory and grade files matched their frozen copies.
- The replay used harness `b043ef4`, frozen v2 tasks, and the local HAPI FHIR server. Both passes together made 4,588 successful uncached reference lookups and two metadata checks. The running image ID was `sha256:3fb83d7ed71c5476f9eb6212bd440a909ef7505922bbc757dc488a8fc0701966`. The historical manifest does not pin the original database state.
- All 3,300 initial prompts matched the reconstructed prompts. All 3,282 recorded FINISH results matched upstream extraction. The other trajectories comprised 13 turn limits, two invalid actions and three length errors.
- All 110 historical task-category pass counts matched the frozen interactive report. The comparison used unique trace IDs and checked task, run, model and replicate alignment. No new model responses were generated. Adjusted clinical accuracy and manual failure classifications were outside this strict replay.
- Local artifacts are in `runs/revalidation-f3ba71d/`. The CSV uses 1 for pass, 0 for failure and a blank strict verdict for the exception. Its SHA-256 is `79c61e74491ce58d31e0b52defaac18e3295157ed321b6b2fcaf9efb1acd412c`.
