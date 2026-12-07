"""Lesson 6: terminal CLI wired to the shared resumable agent engine."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent import DEFAULT_MODEL, SYSTEM_INSTRUCTION, run_resumable_turn
from context import (
    SessionStats,
    compact_old_tool_outputs,
    format_context_report,
    summarize_older_history,
)
from phases import Phase, run_phased_goal, verify_command

# Load .env before reading environment variables like GEMINI_MODEL or GEMINI_API_KEY.
load_dotenv()

MODEL = DEFAULT_MODEL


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
    """Run one interactive CLI turn using the shared resumable engine."""
    result = run_resumable_turn(
        client,
        history,
        stats,
        model=MODEL,
        tools=tools,
        system_instruction=system_instruction,
        approve_fn=prompt_approval,
        auto_compact=True,
        on_log=print,
    )
    return result.reply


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
        "Gemini coding harness — Lesson 6 CLI "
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
    finally:
        # Close the underlying HTTP resources when the conversation ends.
        client.close()


if __name__ == "__main__":
    main()
