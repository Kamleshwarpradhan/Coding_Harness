"""Lesson 4: token usage tracking and turn-safe context compaction."""

from dataclasses import dataclass

from google import genai
from google.genai import types

KEEP_RECENT_TURNS = 2
OLD_TOOL_OUTPUT_CHAR_LIMIT = 300
AUTO_COMPACT_TOKEN_THRESHOLD = 20_000


@dataclass
class SessionStats:
    """Tracks token usage and context compactions across the current session."""

    requests: int = 0
    last_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    compactions: int = 0

    def record(
        self,
        usage: types.GenerateContentResponseUsageMetadata | None,
        *,
        update_prompt_size: bool = True,
    ) -> str | None:
        """Record token counts from one model response and return a short summary line."""
        self.requests += 1
        if usage is None:
            return None

        prompt = usage.prompt_token_count or 0
        output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        total = usage.total_token_count or (prompt + output)

        if update_prompt_size:
            self.last_prompt_tokens = prompt
        self.total_prompt_tokens += prompt
        self.total_output_tokens += output
        self.total_tokens += total
        return (
            f"[tokens] prompt={prompt:,} output={output:,} "
            f"total={total:,} (session={self.total_tokens:,})"
        )


def is_user_prompt(content: types.Content) -> bool:
    """Return True for a human prompt turn (not a tool function_response turn)."""
    if content.role != "user" or not content.parts:
        return False
    has_text = any(part.text is not None for part in content.parts)
    has_tool_response = any(part.function_response is not None for part in content.parts)
    return has_text and not has_tool_response


def split_history_by_user_turns(
    history: list[types.Content],
    keep_recent_turns: int = KEEP_RECENT_TURNS,
) -> tuple[list[types.Content], list[types.Content]]:
    """Split history at a user-prompt boundary so tool call/response pairs stay intact."""
    if keep_recent_turns <= 0:
        return list(history), []

    prompt_indices = [idx for idx, item in enumerate(history) if is_user_prompt(item)]
    if len(prompt_indices) <= keep_recent_turns:
        return [], list(history)

    split_at = prompt_indices[-keep_recent_turns]
    return list(history[:split_at]), list(history[split_at:])


def compact_old_tool_outputs(
    history: list[types.Content],
    keep_recent_turns: int = KEEP_RECENT_TURNS,
    max_old_chars: int = OLD_TOOL_OUTPUT_CHAR_LIMIT,
) -> int:
    """Shrink bulky tool outputs in older turns without changing recent turns.

    Returns the number of characters removed.
    """
    older, _ = split_history_by_user_turns(history, keep_recent_turns)
    if not older:
        return 0

    chars_saved = 0
    for idx in range(len(older)):
        content = history[idx]
        if not content.parts:
            continue

        changed = False
        new_parts: list[types.Part] = []
        for part in content.parts:
            fr = part.function_response
            if fr is not None and isinstance(fr.response, dict):
                raw_result = fr.response.get("result")
                if isinstance(raw_result, str) and len(raw_result) > max_old_chars:
                    chars_saved += len(raw_result)
                    stub = f"[compacted earlier '{fr.name}' output: {len(raw_result):,} chars]"
                    new_parts.append(
                        types.Part.from_function_response(
                            name=fr.name or "",
                            response={"result": stub},
                            id=fr.id,
                        )
                    )
                    changed = True
                    continue
            new_parts.append(part)

        if changed:
            history[idx] = types.Content(role=content.role, parts=new_parts)

    return chars_saved


def _format_history_for_summary(messages: list[types.Content]) -> str:
    """Render Content objects into a compact plain-text transcript for summarization."""
    lines: list[str] = []
    for item in messages:
        role = item.role or "unknown"
        for part in item.parts or []:
            if part.text:
                lines.append(f"{role}: {part.text[:1500]}")
            elif part.function_call:
                lines.append(
                    f"{role} [tool_call]: {part.function_call.name}({dict(part.function_call.args or {})})"
                )
            elif part.function_response:
                result = str((part.function_response.response or {}).get("result", ""))
                lines.append(
                    f"tool_result [{part.function_response.name}]: {result[:500]}"
                )
    return "\n".join(lines)


def summarize_older_history(
    client: genai.Client,
    model: str,
    history: list[types.Content],
    stats: SessionStats,
    keep_recent_turns: int = KEEP_RECENT_TURNS,
) -> tuple[list[types.Content], bool]:
    """Summarize turns older than `keep_recent_turns` into a compact preamble."""
    older, recent = split_history_by_user_turns(history, keep_recent_turns)
    if not older:
        return history, False

    transcript = _format_history_for_summary(older)
    prompt = (
        "Summarize the earlier coding-assistant conversation below into concise bullet points. "
        "Preserve user goals, files read/created/edited, commands run, errors encountered, "
        "and key technical facts. Omit raw file contents.\n\n"
        f"{transcript}"
    )

    response = client.models.generate_content(model=model, contents=prompt)
    stats.record(response.usage_metadata, update_prompt_size=False)
    summary = (response.text or "(No summary generated.)").strip()

    compacted = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"[Earlier conversation summary]\n{summary}")],
        ),
        types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="Understood. I will use that summary as context for the rest of our session."
                )
            ],
        ),
        *recent,
    ]
    stats.compactions += 1
    return compacted, True


def format_context_report(history: list[types.Content], stats: SessionStats) -> str:
    """Return a human-readable snapshot of history size and token usage."""
    user_turns = sum(1 for item in history if is_user_prompt(item))
    total_chars = 0
    tool_chars = 0
    for item in history:
        for part in item.parts or []:
            if part.text:
                total_chars += len(part.text)
            elif part.function_response and isinstance(part.function_response.response, dict):
                res = str(part.function_response.response.get("result", ""))
                total_chars += len(res)
                tool_chars += len(res)

    return (
        f"[context] user_turns={user_turns} messages={len(history)} "
        f"chars={total_chars:,} (tool_outputs={tool_chars:,}) | "
        f"requests={stats.requests} last_prompt_tokens={stats.last_prompt_tokens:,} "
        f"session_tokens={stats.total_tokens:,} compactions={stats.compactions}"
    )
