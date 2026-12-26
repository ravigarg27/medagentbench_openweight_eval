"""Lossless schema converter & OpenAI Batch API grader exporter for HealthBench Professional.

Converts Hugging Face `openai/healthbench-professional` JSONL rows into the
format expected by `external/simple-evals/healthbench_eval.py` without altering
any conversation text or rubric criterion.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_ai_eval.schemas import (
    TrajectoryRecord,
    deduplicate_trajectories,
    dumps_jsonl,
    fingerprint,
    require_distinct_paths,
)

OPENAI_SYSTEM_MESSAGE_API = "You are a helpful assistant."

# Verbatim GRADER_TEMPLATE from external/simple-evals/healthbench_eval.py
GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()


def convert_healthbench_professional_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one HF `healthbench-professional` row to `simple-evals` schema."""
    prompt_id = row.get("id")
    if not prompt_id:
        raise ValueError("Row missing required 'id' field.")

    conv = row.get("conversation")
    if not isinstance(conv, Mapping) or not isinstance(conv.get("messages"), list):
        raise ValueError(f"Row {prompt_id!r} missing conversation.messages list.")
    messages = conv["messages"]
    if not messages:
        raise ValueError(f"Row {prompt_id!r} has empty conversation.messages.")

    raw_rubrics = row.get("rubric_items")
    if not isinstance(raw_rubrics, list) or not raw_rubrics:
        raise ValueError(f"Row {prompt_id!r} missing non-empty rubric_items list.")

    rubrics: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_rubrics):
        if "criterion_text" not in item or "points" not in item:
            raise ValueError(f"Row {prompt_id!r} rubric[{idx}] missing criterion_text/points.")
        rubrics.append(
            {
                "criterion": item["criterion_text"],
                "points": item["points"],
                "tags": [],
            }
        )

    example_tags: list[str] = []
    for key in ("use_case", "type", "difficulty", "specialty"):
        val = row.get(key)
        if val is not None and str(val).strip():
            example_tags.append(f"{key}:{val}")

    return {
        "prompt_id": prompt_id,
        "prompt": messages,
        "rubrics": rubrics,
        "example_tags": example_tags,
    }


def convert_healthbench_professional_file(input_path: Path, output_path: Path) -> int:
    """Stream-convert an entire HF JSONL file to `simple-evals` format."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    require_distinct_paths(input_path, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with (
        input_path.open("r", encoding="utf-8") as src,
        output_path.open("w", encoding="utf-8") as dst,
    ):
        for line in src:
            stripped = line.strip()
            if not stripped:
                continue
            converted = convert_healthbench_professional_row(json.loads(stripped))
            dst.write(dumps_jsonl(converted) + "\n")
            count += 1
    return count


def load_healthbench_professional(
    input_path: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load and convert `healthbench-professional` rows (supports already-converted rows)."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if limit == 0:
            return []

    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            if "prompt_id" in raw and "prompt" in raw and "rubrics" in raw:
                rows.append(raw)
            else:
                rows.append(convert_healthbench_professional_row(raw))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def make_batch_custom_id(trace_id: str, rubric_index: int) -> str:
    """Return a deterministic <=64-char Batch API custom_id (OpenAI hard limit)."""
    digest = hashlib.sha256(f"{trace_id}::r{rubric_index}".encode()).hexdigest()[:32]
    return f"hb_{digest}"


def _format_conversation_for_grader(
    row: Mapping[str, Any],
    final_output: str,
    *,
    include_system_message: bool = True,
) -> str:
    """Format a HealthBench conversation + model reply matching `simple-evals`."""
    prompt_msgs = list(row["prompt"])
    if include_system_message and (
        not prompt_msgs or prompt_msgs[0].get("role") != "system"
    ):
        prompt_msgs = [
            {"role": "system", "content": OPENAI_SYSTEM_MESSAGE_API}
        ] + prompt_msgs
    convo = prompt_msgs + [{"role": "assistant", "content": final_output}]
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in convo)


def build_rubric_grader_prompt(
    row: Mapping[str, Any],
    final_output: str,
    rubric: Mapping[str, Any],
    *,
    include_system_message: bool = True,
) -> str:
    """Build the verbatim `simple-evals` GRADER_TEMPLATE prompt for one rubric item."""
    convo_str = _format_conversation_for_grader(
        row, final_output, include_system_message=include_system_message
    )
    rubric_str = f"[{rubric['points']}] {rubric['criterion']}"
    return (
        GRADER_TEMPLATE.replace("<<conversation>>", convo_str).replace(
            "<<rubric_item>>", rubric_str
        )
    )


def _write_batch_grading_jsonl(
    trajectories: Sequence[TrajectoryRecord],
    dataset_by_id: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    *,
    build_item: Any,
    judge_model: str,
    reasoning_effort: str | None,
    backend: str,
    skip_errored: bool = True,
    include_system_message: bool = True,
) -> int:
    """Shared cache-friendly JSONL + sidecar `.manifest.json` writer for Batch APIs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest: dict[str, dict[str, Any]] = {}
    request_count = 0

    unique_trajs = deduplicate_trajectories(trajectories)

    with output_path.open("w", encoding="utf-8") as dst:
        for traj in unique_trajs:
            if traj.error is not None:
                if skip_errored:
                    continue
                raise ValueError(
                    f"Cannot grade errored trajectory {traj.trace_id!r}: {traj.error}"
                )

            row = dataset_by_id.get(traj.task_id)
            if row is None:
                raise KeyError(f"Task {traj.task_id!r} not found in dataset_by_id.")

            convo_str = _format_conversation_for_grader(
                row, traj.final_output, include_system_message=include_system_message
            )
            for idx, rubric in enumerate(row["rubrics"]):
                rubric_str = f"[{rubric['points']}] {rubric['criterion']}"
                grader_prompt = GRADER_TEMPLATE.replace(
                    "<<conversation>>", convo_str
                ).replace("<<rubric_item>>", rubric_str)

                request_hash = fingerprint(
                    backend, judge_model, reasoning_effort, grader_prompt
                )
                custom_id = make_batch_custom_id(traj.trace_id + request_hash, idx)
                if custom_id in manifest:
                    raise ValueError(f"Duplicate Batch custom_id generated: {custom_id!r}")
                manifest[custom_id] = {
                    "request_hash": request_hash,
                    "trace_id": traj.trace_id,
                    "task_id": traj.task_id,
                    "model_id": traj.model_id,
                    "rubric_index": idx,
                    "points": rubric["points"],
                }
                batch_item = build_item(custom_id, grader_prompt)
                dst.write(dumps_jsonl(batch_item) + "\n")
                request_count += 1

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return request_count


def prepare_openai_batch_grading_jsonl(
    trajectories: Sequence[TrajectoryRecord],
    dataset_by_id: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    *,
    judge_model: str = "gpt-5.4-2026-03-05",
    reasoning_effort: str | None = "low",
    skip_errored: bool = True,
    include_system_message: bool = True,
) -> int:
    """Write OpenAI `/v1/responses` Batch API JSONL requests (50% off, cache-friendly ordering)."""

    def _build_openai_item(custom_id: str, grader_prompt: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": judge_model,
            "input": [{"role": "user", "content": grader_prompt}],
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        return {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/responses",
            "body": body,
        }

    return _write_batch_grading_jsonl(
        trajectories,
        dataset_by_id,
        output_path,
        build_item=_build_openai_item,
        backend="openai",
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
        skip_errored=skip_errored,
        include_system_message=include_system_message,
    )


def prepare_google_batch_grading_jsonl(
    trajectories: Sequence[TrajectoryRecord],
    dataset_by_id: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    *,
    reasoning_effort: str | None = "low",
    judge_model: str = "gemini-4-hydrogen",
    max_output_tokens: int = 4096,
    skip_errored: bool = True,
    include_system_message: bool = True,
) -> int:
    """Write Google Gemini Batch API JSONL requests (50% off, `key` + `request` schema)."""

    def _build_google_item(custom_id: str, grader_prompt: str) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {"maxOutputTokens": int(max_output_tokens)}
        if reasoning_effort:
            gen_cfg["thinkingConfig"] = {
                "thinkingLevel": str(reasoning_effort).upper()
            }
        return {
            "key": custom_id,
            "request": {
                "contents": [
                    {"role": "user", "parts": [{"text": grader_prompt}]}
                ],
                "generationConfig": gen_cfg,
            },
        }

    return _write_batch_grading_jsonl(
        trajectories,
        dataset_by_id,
        output_path,
        build_item=_build_google_item,
        backend="google",
        judge_model=judge_model,
        reasoning_effort=reasoning_effort,
        skip_errored=skip_errored,
        include_system_message=include_system_message,
    )
