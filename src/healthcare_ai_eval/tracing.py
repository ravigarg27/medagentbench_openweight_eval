"""Local-first trace sinks, privacy guardrails, and offline HTML trace viewer (stdlib-only)."""

from __future__ import annotations

import html
import json
import os
import threading
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from healthcare_ai_eval.schemas import (
    GradingResult,
    TrajectoryRecord,
    append_jsonl,
    dumps_jsonl,
)

LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_local_host(host: str, *, dua_restricted: bool) -> None:
    """Block non-local trace destinations when a run contains DUA-restricted records."""
    if not dua_restricted:
        return
    parsed = urlparse(host if "://" in host else f"http://{host}")
    hostname = (parsed.hostname or "").lower()
    if hostname not in LOCAL_HOSTNAMES:
        raise PermissionError(
            f"Blocked trace export to non-local host {host!r} for DUA-restricted data. "
            "Use localhost / 127.0.0.1 / ::1 or offline HTML export so records never leave "
            "this computer."
        )


class TraceSink(ABC):
    """Pluggable destination for mirroring completed trajectories and grades."""

    @abstractmethod
    def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
        """Record a single finished TrajectoryRecord."""

    @abstractmethod
    def record_grade(self, result: GradingResult, *, dua_restricted: bool = False) -> None:
        """Attach a GradingResult to the matching trace_id."""


class NoopTraceSink(TraceSink):
    """Disable optional trace mirroring (master JSONL saving still applies)."""

    def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
        return None

    def record_grade(self, result: GradingResult, *, dua_restricted: bool = False) -> None:
        return None


class LocalJsonlTraceSink(TraceSink):
    """Append mirrored trajectories and grades into a local directory."""

    def __init__(self, traces_dir: Path) -> None:
        self.traces_dir = traces_dir

    def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
        out_path = self.traces_dir / trajectory.benchmark / f"{trajectory.run_id}.jsonl"
        append_jsonl(out_path, trajectory)

    def record_grade(self, result: GradingResult, *, dua_restricted: bool = False) -> None:
        out_path = self.traces_dir / result.benchmark / f"{result.run_id}.grades.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(dumps_jsonl(result.to_dict()) + "\n")
            handle.flush()


def verify_langfuse_server(host: str, *, timeout: float = 3.0) -> bool:
    """Return True if a local/target Langfuse server responds on HTTP."""
    base = host.rstrip("/")
    for suffix in ("/api/public/health", "/"):
        try:
            req = urllib.request.Request(f"{base}{suffix}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if int(getattr(resp, "status", 0)) < 500:
                    return True
        except Exception:
            continue
    return False


class LangfuseTraceSink(TraceSink):
    """Live Langfuse v5 / `langfuse-lite` trace sink with strict localhost DUA guard.

    Mirrors completed trajectories (root agent span + per-turn generation spans +
    per-tool spans) and decoupled grades (scores attached to the exact same
    deterministic OTel trace ID) to a local `langfuse-lite` server (`http://localhost:3000`).
    Enforces a strict localhost-only check whenever `dua_restricted=True` so
    protected hospital records are never accidentally sent to an external cloud.
    """

    def __init__(
        self,
        host: str | None = None,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        client: Any | None = None,
        flush_each: bool = True,
    ) -> None:
        self.host = (
            host
            or os.environ.get("LANGFUSE_BASE_URL")
            or os.environ.get("LANGFUSE_HOST")
            or "http://localhost:3000"
        )
        self.public_key = (
            public_key or os.environ.get("LANGFUSE_PUBLIC_KEY") or "pk-lf-local"
        )
        self.secret_key = (
            secret_key or os.environ.get("LANGFUSE_SECRET_KEY") or "sk-lf-local"
        )
        self._client = client
        self._client_lock = threading.Lock()
        self.flush_each = flush_each

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                from langfuse import Langfuse
            except ImportError as exc:
                raise ImportError(
                    "Langfuse SDK is not installed. Run `uv sync --extra observability`."
                ) from exc
            self._client = Langfuse(
                public_key=self.public_key,
                secret_key=self.secret_key,
                base_url=self.host,
            )
            return self._client

    def _langfuse_trace_id(self, client: Any, receipt_trace_id: str) -> str:
        return str(client.create_trace_id(seed=receipt_trace_id))

    def record_trajectory(self, trajectory: TrajectoryRecord) -> None:
        validate_local_host(self.host, dua_restricted=trajectory.dua_restricted)
        client = self._get_client()
        lf_trace_id = self._langfuse_trace_id(client, trajectory.trace_id)

        first_input = trajectory.turns[0].content if trajectory.turns else ""
        root_metadata: dict[str, Any] = {
            "receipt_trace_id": trajectory.trace_id,
            "run_id": trajectory.run_id,
            "benchmark": trajectory.benchmark,
            "task_id": trajectory.task_id,
            "model_id": trajectory.model_id,
            "replicate": trajectory.replicate,
            "specialty": trajectory.specialty,
            "provider_route": trajectory.provider_route,
            "checkpoint_id": trajectory.checkpoint_id,
            "serving_precision": trajectory.serving_precision,
            "system_prompt_hash": trajectory.system_prompt_hash,
            "dua_restricted": trajectory.dua_restricted,
            "total_input_tokens": trajectory.total_input_tokens,
            "total_output_tokens": trajectory.total_output_tokens,
            "total_reasoning_tokens": trajectory.total_reasoning_tokens,
            "total_latency_ms": trajectory.total_latency_ms,
            "estimated_cost_usd": trajectory.estimated_cost_usd,
        }
        tags = [trajectory.benchmark, trajectory.model_id, f"run:{trajectory.run_id}"]
        if trajectory.specialty:
            tags.append(f"specialty:{trajectory.specialty}")
        if trajectory.dua_restricted:
            tags.append("dua_restricted")

        try:
            from langfuse import propagate_attributes
        except ImportError:
            propagate_attributes = None

        trace_name = f"{trajectory.benchmark}/{trajectory.task_id}"
        session_id = f"{trajectory.benchmark}:{trajectory.run_id}"

        def _is_prompt_context_turn(idx: int, turn_role: str) -> bool:
            if turn_role == "user":
                return True
            turn = trajectory.turns[idx]
            # Multi-turn HealthBench prompts include historical assistant turns with zero
            # token/latency/tool telemetry; treat them as conversation context, not generations.
            is_final = idx == len(trajectory.turns) - 1
            return (
                not is_final
                and turn.input_tokens == 0
                and turn.output_tokens == 0
                and turn.reasoning_tokens == 0
                and turn.latency_ms == 0.0
                and not turn.tool_calls
                and turn.reasoning_content is None
            )

        def _emit_spans() -> None:
            root_kwargs: dict[str, Any] = {
                "trace_context": {"trace_id": lf_trace_id},
                "name": trace_name,
                "as_type": "agent",
                "input": first_input,
                "output": trajectory.final_output,
                "metadata": root_metadata,
                "level": "ERROR" if trajectory.error else "DEFAULT",
                "status_message": trajectory.error,
            }
            if trajectory.estimated_cost_usd > 0:
                root_kwargs["cost_details"] = {"total": trajectory.estimated_cost_usd}

            with client.start_as_current_observation(**root_kwargs):
                context_messages: list[dict[str, str]] = []
                for idx, turn in enumerate(trajectory.turns):
                    if _is_prompt_context_turn(idx, turn.role):
                        context_messages.append({"role": turn.role, "content": turn.content})
                        continue
                    # OpenAI `output_tokens` already includes `reasoning_tokens`; pass explicit
                    # `total` (and non-overlapping visible `output`) so Langfuse never double-counts.
                    usage_details: dict[str, int] = {
                        "input": turn.input_tokens,
                        "total": turn.input_tokens + turn.output_tokens,
                    }
                    if turn.reasoning_tokens > 0 and turn.output_tokens >= turn.reasoning_tokens:
                        usage_details["output"] = turn.output_tokens - turn.reasoning_tokens
                        usage_details["reasoning"] = turn.reasoning_tokens
                    else:
                        usage_details["output"] = turn.output_tokens
                        if turn.reasoning_tokens > 0:
                            usage_details["reasoning"] = turn.reasoning_tokens

                    gen_meta: dict[str, Any] = {
                        "turn_index": turn.turn_index,
                        "role": turn.role,
                        "latency_ms": turn.latency_ms,
                    }
                    if turn.reasoning_content:
                        gen_meta["reasoning_content"] = turn.reasoning_content
                    gen_input: Any = (
                        context_messages[-1]["content"]
                        if len(context_messages) == 1
                        else list(context_messages)
                        if context_messages
                        else None
                    )
                    with client.start_as_current_observation(
                        name=f"turn-{turn.turn_index + 1}-{turn.role}",
                        as_type="generation",
                        model=trajectory.checkpoint_id or trajectory.model_id,
                        model_parameters=trajectory.decoding or None,
                        input=gen_input,
                        output=turn.content,
                        usage_details=usage_details,
                        metadata=gen_meta,
                    ):
                        for tc in turn.tool_calls:
                            tool_obs = client.start_observation(
                                name=tc.name,
                                as_type="tool",
                                input=tc.arguments,
                                output=tc.response_payload,
                                level="ERROR" if tc.error else "DEFAULT",
                                status_message=tc.error,
                                metadata={
                                    "response_status": tc.response_status,
                                    "latency_ms": tc.latency_ms,
                                },
                            )
                            tool_obs.end()
                    context_messages.append({"role": turn.role, "content": turn.content})

        if propagate_attributes is not None:
            with propagate_attributes(
                session_id=session_id,
                tags=tags,
                trace_name=trace_name,
                metadata={
                    "benchmark": trajectory.benchmark,
                    "model_id": trajectory.model_id,
                    "run_id": trajectory.run_id,
                    "task_id": trajectory.task_id,
                },
            ):
                _emit_spans()
        else:
            _emit_spans()

        if self.flush_each:
            client.flush()

    def record_grade(self, result: GradingResult, *, dua_restricted: bool = False) -> None:
        validate_local_host(self.host, dua_restricted=dua_restricted)
        client = self._get_client()
        lf_trace_id = self._langfuse_trace_id(client, result.trace_id)

        comment = None
        if isinstance(result.details, Mapping):
            status = result.details.get("status")
            if status:
                comment = str(status)

        passed_name = f"{result.benchmark}_passed"
        client.create_score(
            score_id=f"{lf_trace_id}:{passed_name}",
            name=passed_name,
            value=1.0 if result.passed else 0.0,
            trace_id=lf_trace_id,
            data_type="BOOLEAN",
            comment=comment,
            metadata=result.details or None,
        )
        score_name = f"{result.benchmark}_score"
        client.create_score(
            score_id=f"{lf_trace_id}:{score_name}",
            name=score_name,
            value=float(result.score),
            trace_id=lf_trace_id,
            data_type="NUMERIC",
            metadata={
                "grader_type": result.grader_type,
                "judge_model": result.judge_model,
                "receipt_trace_id": result.trace_id,
            },
        )
        if result.length_adjusted_score is not None:
            la_name = f"{result.benchmark}_length_adjusted"
            client.create_score(
                score_id=f"{lf_trace_id}:{la_name}",
                name=la_name,
                value=float(result.length_adjusted_score),
                trace_id=lf_trace_id,
                data_type="NUMERIC",
            )
        if self.flush_each:
            client.flush()

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()

    def shutdown(self) -> None:
        if self._client is not None:
            self._client.flush()
            if hasattr(self._client, "shutdown"):
                self._client.shutdown()


def _format_tool_call(
    name: str,
    args: dict[str, object],
    status: str | None,
    payload: str | None,
    error: str | None,
    *,
    max_payload_chars: int = 8000,
) -> str:
    esc = html.escape
    args_text = esc(json.dumps(args, indent=2, ensure_ascii=False, default=str))
    parts = [f'<div class="tool-call"><div class="tool-head">Tool: <strong>{esc(name)}</strong>']
    if status:
        parts.append(f' <span class="badge">{esc(status)}</span>')
    parts.append(f'</div><pre class="code">{args_text}</pre>')
    if error:
        parts.append(f'<div class="error">Error: {esc(error)}</div>')
    if payload:
        shown_payload = payload
        if max_payload_chars > 0 and len(payload) > max_payload_chars:
            omitted = len(payload) - max_payload_chars
            shown_payload = (
                f"{payload[:max_payload_chars]}\n\n"
                f"... [truncated {omitted:,} chars for HTML viewer; full payload is in JSONL]"
            )
        parts.append(
            f'<details><summary>Response ({len(payload):,} chars)</summary>'
            f'<pre class="code">{esc(shown_payload)}</pre></details>'
        )
    parts.append("</div>")
    return "".join(parts)


def export_traces_html(
    trajectories: Sequence[TrajectoryRecord],
    output_path: Path,
    grades: Mapping[str, GradingResult] | None = None,
) -> Path:
    """Write a self-contained offline HTML viewer for inspecting saved trajectories."""
    esc = html.escape
    grade_map = grades or {}
    cards: list[str] = []

    for traj in trajectories:
        grade = grade_map.get(traj.trace_id)
        if grade is not None:
            status_label = "PASS" if grade.passed else "FAIL"
            status_class = "pass" if grade.passed else "fail"
            score_html = (
                f'<span class="badge {status_class}">{status_label} '
                f'({grade.score:.2f})</span>'
            )
        else:
            score_html = '<span class="badge neutral">UNGRADED</span>'

        dua_banner = (
            '<div class="dua-banner">DUA-RESTRICTED RECORD — Keep strictly local; do not upload or publish raw output.</div>'
            if traj.dua_restricted
            else ""
        )

        turn_blocks: list[str] = []
        for turn in traj.turns:
            tools_html = "".join(
                _format_tool_call(
                    tc.name,
                    tc.arguments,
                    tc.response_status,
                    tc.response_payload,
                    tc.error,
                )
                for tc in turn.tool_calls
            )
            reasoning_html = (
                f'<details><summary>Reasoning ({turn.reasoning_tokens} tokens)</summary>'
                f'<pre class="code">{esc(turn.reasoning_content)}</pre></details>'
                if turn.reasoning_content
                else ""
            )
            reasoning_tok_str = (
                f", {turn.reasoning_tokens} reasoning" if turn.reasoning_tokens > 0 else ""
            )
            content_html = f'<div class="turn-text">{esc(turn.content)}</div>' if turn.content else ""
            turn_blocks.append(
                f'<details class="turn">'
                f'<summary>Step {turn.turn_index + 1} — {esc(turn.role)} '
                f'<span class="muted">({len(turn.tool_calls)} tool call(s), '
                f'{turn.input_tokens} in / {turn.output_tokens} out{reasoning_tok_str}, '
                f'{turn.latency_ms:.0f} ms)</span></summary>'
                f'<div class="turn-body">{reasoning_html}{content_html}{tools_html}</div>'
                f'</details>'
            )

        error_html = f'<div class="error">Run error: {esc(traj.error)}</div>' if traj.error else ""
        final_html = esc(traj.final_output) if traj.final_output else "<em>(empty)</em>"
        total_reas_html = (
            f' / {traj.total_reasoning_tokens} reasoning'
            if traj.total_reasoning_tokens > 0
            else ""
        )

        cards.append(
            f'<section class="card">'
            f'<header class="card-head">'
            f'<div><h2>{esc(traj.benchmark)} / {esc(traj.task_id)}</h2>'
            f'<div class="trace-id">ID: <code>{esc(traj.trace_id)}</code></div></div>'
            f'<div>{score_html}</div>'
            f'</header>'
            f'{dua_banner}'
            f'<div class="meta">'
            f'<span><strong>Model:</strong> {esc(traj.model_id)}</span>'
            f'<span><strong>Steps:</strong> {len(traj.turns)}</span>'
            f'<span><strong>Tokens:</strong> {traj.total_input_tokens} in / {traj.total_output_tokens} out{total_reas_html}</span>'
            f'<span><strong>Time:</strong> {traj.total_latency_ms:.0f} ms</span>'
            f'<span><strong>Est. Cost:</strong> &#36;{traj.estimated_cost_usd:.4f}</span>'
            f'</div>'
            f'{error_html}'
            f'<div class="turns">{"".join(turn_blocks)}</div>'
            f'<div class="final"><strong>Final Answer</strong><pre class="code">{final_html}</pre></div>'
            f'</section>'
        )

    body = "\n".join(cards) if cards else '<p class="muted">No trajectories found in input file.</p>'
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Healthcare AI Trace Viewer (Offline)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #f6f7f9; color: #1b1f24; }}
  h1 {{ margin-top: 0; font-size: 1.5rem; }}
  .subtitle {{ color: #57606a; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 16px 20px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }}
  .card-head h2 {{ margin: 0 0 4px; font-size: 1.15rem; }}
  .trace-id {{ color: #57606a; font-size: 0.85rem; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 16px; margin: 12px 0; font-size: 0.9rem; color: #24292f; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #eaeef2; color: #24292f; }}
  .badge.pass {{ background: #dafbe1; color: #1a7f37; }}
  .badge.fail {{ background: #ffebe9; color: #cf222e; }}
  .dua-banner {{ background: #fff8c5; border: 1px solid #d4a72c; color: #5c4300; padding: 8px 12px; border-radius: 6px; margin: 10px 0; font-size: 0.85rem; font-weight: 600; }}
  .turn {{ border-top: 1px solid #eaeef2; padding: 8px 0; }}
  .turn summary {{ cursor: pointer; font-weight: 500; }}
  .turn-body {{ padding: 8px 0 4px 12px; }}
  .turn-text {{ margin-bottom: 8px; white-space: pre-wrap; }}
  .tool-call {{ background: #f6f8fa; border: 1px solid #d8dee4; border-radius: 6px; padding: 8px; margin-top: 8px; }}
  .tool-head {{ font-size: 0.88rem; margin-bottom: 4px; }}
  .code {{ background: #f6f8fa; border-radius: 6px; padding: 10px; overflow-x: auto; white-space: pre-wrap; word-break: break-word; font-size: 0.82rem; margin: 6px 0 0; }}
  .final {{ border-top: 1px solid #d0d7de; margin-top: 12px; padding-top: 12px; }}
  .error {{ background: #ffebe9; color: #cf222e; padding: 8px 10px; border-radius: 6px; margin: 8px 0; font-size: 0.88rem; }}
  .muted {{ color: #57606a; font-weight: 400; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>Healthcare AI Trace Viewer (Offline)</h1>
<p class="subtitle">Showing {len(trajectories)} saved recording(s). Open locally in your browser — no internet required.</p>
{body}
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path
