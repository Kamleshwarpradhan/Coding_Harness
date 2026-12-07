"""Lesson 5: verification and phased execution for larger, multi-step tasks."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from context import (
    AUTO_COMPACT_TOKEN_THRESHOLD,
    SessionStats,
    compact_old_tool_outputs,
    format_context_report,
    summarize_older_history,
)
from phases import Phase, run_phased_goal, verify_command
from tools import GEMINI_TOOLS, run_tool

# Load .env before reading environment variables like GEMINI_MODEL or GEMINI_API_KEY.
load_dotenv()

# Keep the model choice in one place so it is easy to swap later.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS_PER_TURN = 10

# A system instruction tells the model what role it plays and how to use its tools.
SYSTEM_INSTRUCTION = (
    "You are a concise coding assistant working inside a local workspace. "
    "You have tools to list files, read files, write files, make exact-match edits, "
    "and run shell commands. Always inspect relevant files before editing. "
    "Prefer edit_file over write_file for existing files, and respect user denials."
)


def prompt_approval(name: str, args: dict[str, object]) -> bool:
    """Ask the user before running any tool that writes files or executes commands."""
    if name == "run_command":
        summary = f"command: {args.get('command')}"
    elif name == "write_file":
        content = str(args.get("content", ""))
        summary = f"write {len(content)} chars to '{args.get('path')}'"
    elif name == "edit_file":
        summary = f"edit '{args.get('path')}'"
    else:
        summary = str(args)

    answer = input(f"[approve?] {name} -> {summary} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def confirm_plan(phases: list[Phase]) -> bool:
    """Ask the user to confirm a multi-phase plan before executing any phase."""
    answer = input(f"\n[approve?] Run {len(phases)} phase(s)? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def run_agent_turn(
    client: genai.Client,
    history: list[types.Content],
    stats: SessionStats,
    *,
    tools: list[types.Tool] | None = None,
    system_instruction: str = SYSTEM_INSTRUCTION,
) -> str:
    """Run one turn, recording token usage and enforcing a step cap."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=GEMINI_TOOLS if tools is None else tools,
    )

    for step in range(1, MAX_STEPS_PER_TURN + 1):
        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=config,
        )
        if token_line := stats.record(response.usage_metadata):
            print(token_line)

        # If the model did not request any tools, record the answer and return.
        if not response.function_calls:
            if response.candidates and response.candidates[0].content:
                history.append(response.candidates[0].content)
            return response.text or "(Gemini returned no text.)"

        # Stop before leaving an unanswered function_call in history.
        if step == MAX_STEPS_PER_TURN:
            stop_msg = (
                f"(Stopped after reaching the {MAX_STEPS_PER_TURN}-step limit for this turn.)"
            )
            history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=stop_msg)])
            )
            return stop_msg

        # Record the model's function_call turn, then execute each requested tool.
        if response.candidates and response.candidates[0].content:
            history.append(response.candidates[0].content)

        tool_response_parts: list[types.Part] = []
        for call in response.function_calls:
            call_name = call.name or ""
            call_args = dict(call.args or {})
            print(f"[tool step {step}/{MAX_STEPS_PER_TURN}] {call_name}({call_args})")

            result = run_tool(call_name, call_args, approve_fn=prompt_approval)
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=call_name,
                    response={"result": result},
                    id=call.id,
                )
            )

        history.append(types.Content(role="user", parts=tool_response_parts))

    return "(Stopped: step limit reached.)"


def main() -> None:
    """Start the terminal chat and keep its conversation history in memory."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit(
            "GEMINI_API_KEY is not set. Create a key in Google AI Studio and "
            "export it in your terminal before running this program."
        )

    # The client handles authentication and communication with the Gemini API.
    client = genai.Client(api_key=api_key)

    # This list is the only memory the program has between model requests.
    history: list[types.Content] = []
    stats = SessionStats()

    print(
        "Gemini coding harness — Lesson 5 "
        "(commands: /goal <task>, /verify <cmd>, /context, /compact, /quit)"
    )

    try:
        while True:
            user_text = input("\nyou> ").strip()

            if not user_text:
                continue

            command = user_text.lower()
            if command == "/quit":
                break
            if command == "/context":
                print(format_context_report(history, stats))
                continue
            if command == "/compact":
                saved = compact_old_tool_outputs(history)
                history, did_compact = summarize_older_history(
                    client, MODEL, history, stats
                )
                if did_compact or saved:
                    print(
                        f"[context] compacted history (pruned {saved:,} tool chars). "
                        + format_context_report(history, stats)
                    )
                else:
                    print("[context] nothing old enough to compact yet (need >2 turns).")
                continue
            if command == "/verify" or command.startswith("/verify "):
                verify_cmd = user_text[len("/verify") :].strip()
                if not verify_cmd:
                    print("Usage: /verify <shell command> (e.g. /verify python3 -m py_compile main.py)")
                    continue
                passed, verify_output = verify_command(verify_cmd, prompt_approval)
                status = "PASS" if passed else "FAIL"
                print(f"[verify] {status}\n{verify_output}")
                continue
            if command == "/goal" or command.startswith("/goal "):
                goal_text = user_text[len("/goal") :].strip()
                if not goal_text:
                    print("Usage: /goal <task description>")
                    continue
                run_phased_goal(
                    client,
                    goal_text,
                    stats,
                    prompt_approval,
                    run_agent_turn,
                    confirm_plan,
                )
                continue

            # Add the new user turn before entering the model/tool loop.
            history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_text)])
            )

            answer = run_agent_turn(client, history, stats)
            print(f"\ngemini> {answer}")

            # Keep recent turns intact while pruning bulky tool outputs from older turns.
            if saved := compact_old_tool_outputs(history):
                print(f"[context] pruned {saved:,} chars from older tool outputs")

            # Auto-summarize older turns if the prompt grows past the token budget.
            if stats.last_prompt_tokens >= AUTO_COMPACT_TOKEN_THRESHOLD:
                history, did_compact = summarize_older_history(
                    client, MODEL, history, stats
                )
                if did_compact:
                    print("[context] auto-compacted older turns to stay within token budget")
    finally:
        # Close the underlying HTTP resources when the conversation ends.
        client.close()


if __name__ == "__main__":
    main()
