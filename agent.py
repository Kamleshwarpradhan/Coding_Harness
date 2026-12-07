"""Lesson 6: resumable agent turn engine shared by both the CLI and HTTP server."""

import os
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import types

from context import (
    AUTO_COMPACT_TOKEN_THRESHOLD,
    SessionStats,
    compact_old_tool_outputs,
    summarize_older_history,
)
from tools import GEMINI_TOOLS, TOOL_REGISTRY, run_tool

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS_PER_TURN = 10

SYSTEM_INSTRUCTION = (
    "You are a concise coding assistant working inside a local workspace. "
    "You have tools to list files, read files, write files, make exact-match edits, "
    "and run shell commands. Always inspect relevant files before editing. "
    "Prefer edit_file over write_file for existing files, and respect user denials."
)


@dataclass
class PendingCall:
    """One model-requested tool call waiting to be executed."""

    name: str
    args: dict[str, Any]
    call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args, "call_id": self.call_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingCall":
        return cls(
            name=str(data.get("name", "")),
            args=dict(data.get("args") or {}),
            call_id=data.get("call_id"),
        )


@dataclass
class PendingTurn:
    """In-progress tool batch paused while waiting for human approval."""

    step: int
    remaining_calls: list[PendingCall]
    completed_responses: list[dict[str, Any]] = field(default_factory=list)

    def next_action(self) -> dict[str, Any] | None:
        if not self.remaining_calls:
            return None
        return self.remaining_calls[0].to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "remaining_calls": [c.to_dict() for c in self.remaining_calls],
            "completed_responses": list(self.completed_responses),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingTurn":
        return cls(
            step=int(data["step"]),
            remaining_calls=[
                PendingCall.from_dict(item) for item in data.get("remaining_calls", [])
            ],
            completed_responses=list(data.get("completed_responses", [])),
        )


@dataclass
class TurnResult:
    """Outcome of starting or resuming a turn."""

    status: str  # "completed" or "needs_approval"
    reply: str = ""
    history: list[types.Content] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    pending_action: dict[str, Any] | None = None
    pending_turn: PendingTurn | None = None


def _build_response_part(entry: dict[str, Any]) -> types.Part:
    return types.Part.from_function_response(
        name=str(entry.get("name", "")),
        response={"result": str(entry.get("result", ""))},
        id=entry.get("call_id"),
    )


def _process_pending_calls(
    pending: PendingTurn,
    *,
    approve_fn: Callable[[str, dict[str, Any]], bool] | None,
    tool_events: list[dict[str, Any]],
    on_log: Callable[[str], None] | None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> bool:
    """Execute calls in `pending.remaining_calls` until finished or paused for approval.

    Returns True if all calls completed, or False if paused on an approval gate.
    """
    while pending.remaining_calls:
        call = pending.remaining_calls[0]
        spec = TOOL_REGISTRY.get(call.name)

        # In non-interactive mode (approve_fn is None), pause before state-changing tools.
        if spec is not None and spec.requires_approval and approve_fn is None:
            return False

        pending.remaining_calls.pop(0)
        if on_log is not None:
            on_log(f"[tool step {pending.step}/{MAX_STEPS_PER_TURN}] {call.name}({call.args})")
        if on_event is not None:
            on_event(
                "tool_start",
                {"step": pending.step, "name": call.name, "args": call.args},
            )

        result = run_tool(call.name, call.args, approve_fn=approve_fn)
        event_payload = {"name": call.name, "args": call.args, "result": result}
        tool_events.append(event_payload)
        if on_event is not None:
            on_event("tool_result", event_payload)
        pending.completed_responses.append(
            {"name": call.name, "call_id": call.call_id, "result": result}
        )

    return True


def _generate_step_response(
    client: genai.Client,
    model: str,
    history: list[types.Content],
    config: types.GenerateContentConfig,
    *,
    stream: bool,
    on_event: Callable[[str, dict[str, Any]], None] | None,
) -> tuple[
    types.Content | None,
    list[types.FunctionCall],
    str,
    types.GenerateContentResponseUsageMetadata | None,
]:
    """Call Gemini (blocking or streaming) and return normalized step outputs."""
    if not stream:
        response = client.models.generate_content(
            model=model,
            contents=history,
            config=config,
        )
        content = (
            response.candidates[0].content
            if response.candidates and response.candidates[0].content
            else None
        )
        function_calls = list(response.function_calls or [])
        reply_text = "" if function_calls else (response.text or "")
        return content, function_calls, reply_text, response.usage_metadata

    merged_parts: list[types.Part] = []
    text_buffer: list[str] = []
    reply_chunks: list[str] = []
    function_calls: list[types.FunctionCall] = []
    latest_usage: types.GenerateContentResponseUsageMetadata | None = None

    def flush_text() -> None:
        if text_buffer:
            merged_parts.append(types.Part.from_text(text="".join(text_buffer)))
            text_buffer.clear()

    for chunk in client.models.generate_content_stream(
        model=model,
        contents=history,
        config=config,
    ):
        if chunk.usage_metadata is not None:
            latest_usage = chunk.usage_metadata
        if chunk.function_calls:
            function_calls.extend(chunk.function_calls)

        if not (chunk.candidates and chunk.candidates[0].content and chunk.candidates[0].content.parts):
            continue

        for part in chunk.candidates[0].content.parts:
            is_plain_text = (
                part.text is not None
                and not part.thought
                and part.thought_signature is None
                and part.function_call is None
            )
            if is_plain_text:
                text_buffer.append(part.text)
                reply_chunks.append(part.text)
                if on_event is not None:
                    on_event("delta", {"text": part.text})
            else:
                flush_text()
                merged_parts.append(part)

    flush_text()
    content = types.Content(role="model", parts=merged_parts) if merged_parts else None
    return content, function_calls, "".join(reply_chunks), latest_usage


def _finish_turn(
    client: genai.Client,
    model: str,
    history: list[types.Content],
    stats: SessionStats,
    reply: str,
    tool_events: list[dict[str, Any]],
    *,
    auto_compact: bool,
    on_log: Callable[[str], None] | None,
) -> TurnResult:
    """Apply post-turn context management and return a completed TurnResult."""
    if auto_compact:
        if saved := compact_old_tool_outputs(history):
            if on_log is not None:
                on_log(f"[context] pruned {saved:,} chars from older tool outputs")
        if stats.last_prompt_tokens >= AUTO_COMPACT_TOKEN_THRESHOLD:
            compacted, did_compact = summarize_older_history(client, model, history, stats)
            if did_compact:
                history[:] = compacted
                if on_log is not None:
                    on_log("[context] auto-compacted older turns to stay within token budget")

    return TurnResult(
        status="completed",
        reply=reply,
        history=history,
        tool_events=tool_events,
    )


def _run_loop(
    client: genai.Client,
    history: list[types.Content],
    stats: SessionStats,
    *,
    model: str,
    tools: list[types.Tool] | None,
    system_instruction: str,
    approve_fn: Callable[[str, dict[str, Any]], bool] | None,
    start_step: int,
    auto_compact: bool,
    stream: bool,
    on_log: Callable[[str], None] | None,
    on_event: Callable[[str, dict[str, Any]], None] | None,
    tool_events: list[dict[str, Any]],
) -> TurnResult:
    """Shared Gemini model/tool loop used for both fresh and resumed turns."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=GEMINI_TOOLS if tools is None else tools,
    )

    for step in range(start_step, MAX_STEPS_PER_TURN + 1):
        if on_event is not None:
            on_event("step", {"step": step, "max_steps": MAX_STEPS_PER_TURN})

        content, function_calls, reply_text, usage = _generate_step_response(
            client,
            model,
            history,
            config,
            stream=stream,
            on_event=on_event,
        )
        if token_line := stats.record(usage):
            if on_log is not None:
                on_log(token_line)
            if on_event is not None:
                on_event(
                    "tokens",
                    {
                        "line": token_line,
                        "last_prompt_tokens": stats.last_prompt_tokens,
                        "total_tokens": stats.total_tokens,
                        "requests": stats.requests,
                    },
                )

        if not function_calls:
            if content is not None:
                history.append(content)
            reply = reply_text or "(Gemini returned no text.)"
            return _finish_turn(
                client,
                model,
                history,
                stats,
                reply,
                tool_events,
                auto_compact=auto_compact,
                on_log=on_log,
            )

        # Stop before leaving an unanswered function_call in history.
        if step == MAX_STEPS_PER_TURN:
            stop_msg = (
                f"(Stopped after reaching the {MAX_STEPS_PER_TURN}-step limit for this turn.)"
            )
            history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=stop_msg)])
            )
            return _finish_turn(
                client,
                model,
                history,
                stats,
                stop_msg,
                tool_events,
                auto_compact=auto_compact,
                on_log=on_log,
            )

        if content is not None:
            history.append(content)

        pending = PendingTurn(
            step=step,
            remaining_calls=[
                PendingCall(
                    name=call.name or "",
                    args=dict(call.args or {}),
                    call_id=call.id,
                )
                for call in function_calls
            ],
        )

        if not _process_pending_calls(
            pending,
            approve_fn=approve_fn,
            tool_events=tool_events,
            on_log=on_log,
            on_event=on_event,
        ):
            return TurnResult(
                status="needs_approval",
                history=history,
                tool_events=tool_events,
                pending_action=pending.next_action(),
                pending_turn=pending,
            )

        response_parts = [_build_response_part(entry) for entry in pending.completed_responses]
        history.append(types.Content(role="user", parts=response_parts))

    return _finish_turn(
        client,
        model,
        history,
        stats,
        "(Stopped: step limit reached.)",
        tool_events,
        auto_compact=auto_compact,
        on_log=on_log,
    )


def run_resumable_turn(
    client: genai.Client,
    history: list[types.Content],
    stats: SessionStats,
    *,
    model: str = DEFAULT_MODEL,
    tools: list[types.Tool] | None = None,
    system_instruction: str = SYSTEM_INSTRUCTION,
    approve_fn: Callable[[str, dict[str, Any]], bool] | None = None,
    auto_compact: bool = True,
    stream: bool = False,
    on_log: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> TurnResult:
    """Run one turn, pausing if an approval-gated tool needs confirmation."""
    return _run_loop(
        client,
        history,
        stats,
        model=model,
        tools=tools,
        system_instruction=system_instruction,
        approve_fn=approve_fn,
        start_step=1,
        auto_compact=auto_compact,
        stream=stream,
        on_log=on_log,
        on_event=on_event,
        tool_events=[],
    )


def resume_pending_turn(
    client: genai.Client,
    history: list[types.Content],
    stats: SessionStats,
    pending: PendingTurn,
    *,
    approved: bool,
    model: str = DEFAULT_MODEL,
    tools: list[types.Tool] | None = None,
    system_instruction: str = SYSTEM_INSTRUCTION,
    auto_compact: bool = True,
    stream: bool = False,
    on_log: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> TurnResult:
    """Apply a user's approval decision to a paused tool call and resume the turn."""
    if not pending.remaining_calls:
        raise ValueError("Pending turn has no remaining tool calls.")

    tool_events: list[dict[str, Any]] = []
    current = pending.remaining_calls.pop(0)
    if on_event is not None:
        on_event(
            "tool_start",
            {"step": pending.step, "name": current.name, "args": current.args},
        )

    if approved:
        result = run_tool(current.name, current.args, approve_fn=lambda *_: True)
    else:
        result = "Error: action denied by user."

    event_payload = {"name": current.name, "args": current.args, "result": result}
    tool_events.append(event_payload)
    if on_event is not None:
        on_event("tool_result", event_payload)

    pending.completed_responses.append(
        {"name": current.name, "call_id": current.call_id, "result": result}
    )

    if not _process_pending_calls(
        pending,
        approve_fn=None,
        tool_events=tool_events,
        on_log=on_log,
        on_event=on_event,
    ):
        return TurnResult(
            status="needs_approval",
            history=history,
            tool_events=tool_events,
            pending_action=pending.next_action(),
            pending_turn=pending,
        )

    response_parts = [_build_response_part(entry) for entry in pending.completed_responses]
    history.append(types.Content(role="user", parts=response_parts))

    return _run_loop(
        client,
        history,
        stats,
        model=model,
        tools=tools,
        system_instruction=system_instruction,
        approve_fn=None,
        start_step=pending.step + 1,
        auto_compact=auto_compact,
        stream=stream,
        on_log=on_log,
        on_event=on_event,
        tool_events=tool_events,
    )
