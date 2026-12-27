# MedGemma 2 serving audit · 26 December 2026

## Finding

The MedCalc runner sent temperature 0.0, overriding Google's recommended 1.0.
In [vLLM 0.36.0 sampling](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/sampling_params.py#L657-L662)
this selects greedy decoding and resets top-p to 1 and top-k to 0. The server
startup log showed model defaults of 1.0, 0.95 and 64 respectively. The request
overrides those defaults via [model configuration](../configs/models.yaml#L308)
and [the request builder](../src/healthcare_ai_eval/medcalc_study.py).
This is a reproducible configuration difference. Its effect on truncation is
untested. The [model card](https://huggingface.co/google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/README.md#best-practices)
also puts 16,384 within the typical thinking-enabled range.

## Checks performed without inference

- Read the Modal startup logs for the 20:41 UTC pilot and the cached snapshot
  7b3cfd24a9016d61812993108993b225c840f38e. The server loaded Gemma4ForConditionalGeneration
  under vLLM 0.36.0, BF16, single A100 80 GB, 32,768 context, Gemma 4 reasoning
  and tool parsers, and thinking enabled. The [deployment](../infra/modal_vllm_server.py)
  allows version drift. It uses main and a minimum vLLM version.
- Rendered the cached [template](https://huggingface.co/google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/chat_template.jinja)
  offline using OpenAI content blocks for all 25 direct prompts. Each enabled
  rendering had one thinking trigger and ended at the model turn. Disabled
  renderings omitted the trigger and appended an empty closed thought channel.
  This checks template behavior, without observing live prompt token IDs.
- Verified tokenizer SHA-256 against Hub metadata. Channel tokens 100 and 101
  match the [parser transitions](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/parser/gemma4.py#L355-L401).
  The [generation configuration](https://huggingface.co/google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/generation_config.json)
  stops at EOS (1), turn end (106) or tool response start (50). Closing the
  reasoning channel (101) should permit an answer. The client sent no custom stops.
- Replayed the [pilot records](../reports/medgemma-16k-pilot.md). Maximum combined
  input and completion length was 17,746. All 12 empty responses ended by length
  with 16,383 reasoning tokens reported. Thirteen produced visible content, including
  seven fenced answers. Fences affect the downstream JSON grader separately.
  Token counts alone cannot distinguish repetition, long reasoning or a missing or
  unrecognized channel boundary. No raw reasoning was retained.

## Next controlled comparison

Keep the same 25 direct prompts, thinking enabled, limit 16,384, server and strict
scorer. Use request-level temperature 1.0, top-p 0.95 and top-k 64, logging the
seed and sampling settings. Compare truncation and visible answers first. Report
fence-tolerant scoring separately. A single stochastic run is exploratory.
If failures persist, count channel boundaries and repeated token sequences in
memory on synthetic examples without retaining reasoning. Keep the main study
configuration unchanged until the comparison is reviewed.
