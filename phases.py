"""Lesson 5: splitting larger goals into fresh, bounded phases with verification."""

import json
import re
from dataclasses import dataclass
from typing import Callable

from google import genai
from google.genai import types

from context import SessionStats
from tools import READ_ONLY_GEMINI_TOOLS, run_tool

MAX_PHASES = 5
MAX_RECOVERY_ATTEMPTS = 1

PLANNER_SYSTEM_INSTRUCTION = (
    "You are a software planner. Inspect the workspace using list_files and read_file, "
    "then break the user's goal into 1 to 4 small, sequential, independently verifiable phases. "
    "Return ONLY valid JSON: an array of objects with keys "
    '"title" (short string), "task" (clear action for one phase), and '
    '"verify_command" (a shell command such as python3 -m unittest or python3 -m py_compile ..., '
    'or "" if no shell check applies).'
)


@dataclass(frozen=True)
class Phase:
    """One bounded unit of work with an optional deterministic check."""

    title: str
    task: str
    verify_command: str = ""


def parse_plan_json(raw_text: str) -> list[Phase]:
    """Extract and validate a list of Phases from the planner's JSON response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    # Fallback: locate the outermost JSON array if the model added brief prose around it.
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("Planner output must be a non-empty JSON array of phases.")

    phases: list[Phase] = []
    for item in data[:MAX_PHASES]:
        if not isinstance(item, dict):
            raise ValueError("Each phase entry must be a JSON object.")
        title = str(item.get("title", "")).strip()
        task = str(item.get("task", "")).strip()
        verify_cmd = str(item.get("verify_command", "")).strip()
        if not title or not task:
            raise ValueError("Each phase must include non-empty 'title' and 'task'.")
        phases.append(Phase(title=title, task=task, verify_command=verify_cmd))

    return phases


def verify_command(
    command: str,
    approve_fn: Callable[[str, dict[str, object]], bool] | None,
) -> tuple[bool, str]:
    """Run a deterministic verification command and return (passed, output)."""
    result = run_tool("run_command", {"command": command}, approve_fn=approve_fn)
    first_line = result.splitlines()[0] if result else ""
    passed = first_line.strip() == "exit_code: 0"
    return passed, result


def plan_phases(
    client: genai.Client,
    goal: str,
    stats: SessionStats,
    run_turn_fn: Callable[..., str],
) -> list[Phase]:
    """Use read-only tools in a fresh context to split `goal` into bounded phases."""
    plan_history = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Goal:\n{goal}\n\nReturn the JSON phase plan.")],
        )
    ]
    raw_plan = run_turn_fn(
        client,
        plan_history,
        stats,
        tools=READ_ONLY_GEMINI_TOOLS,
        system_instruction=PLANNER_SYSTEM_INSTRUCTION,
    )
    return parse_plan_json(raw_plan)


def run_phased_goal(
    client: genai.Client,
    goal: str,
    stats: SessionStats,
    approve_fn: Callable[[str, dict[str, object]], bool],
    run_turn_fn: Callable[..., str],
    confirm_plan_fn: Callable[[list[Phase]], bool],
) -> bool:
    """Plan a larger goal, execute each phase in a fresh context, and verify each step."""
    print("\n[phase 0: planning with read-only tools]")
    try:
        phases = plan_phases(client, goal, stats, run_turn_fn)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"[plan error] Could not parse phase plan: {exc}")
        return False

    print("\nProposed plan:")
    for idx, phase in enumerate(phases, start=1):
        verify_note = f" | verify: {phase.verify_command}" if phase.verify_command else ""
        print(f"  {idx}. {phase.title}: {phase.task}{verify_note}")

    if not confirm_plan_fn(phases):
        print("[plan] Cancelled by user.")
        return False

    handoff_notes: list[str] = []

    for idx, phase in enumerate(phases, start=1):
        print(f"\n=== Phase {idx}/{len(phases)}: {phase.title} ===")

        # Each phase starts with a fresh history seeded only with the goal and prior handoffs.
        prior_context = "\n".join(handoff_notes) if handoff_notes else "(none yet)"
        phase_prompt = (
            f"Overall goal: {goal}\n"
            f"Completed earlier phases:\n{prior_context}\n\n"
            f"Your bounded task for Phase {idx}/{len(phases)} ({phase.title}):\n"
            f"{phase.task}\n\n"
            "Focus only on this phase. Do not claim checks passed unless they were run."
        )
        phase_history = [
            types.Content(role="user", parts=[types.Part.from_text(text=phase_prompt)])
        ]

        summary = run_turn_fn(client, phase_history, stats)
        print(f"\ngemini (phase {idx})> {summary}")

        if not phase.verify_command:
            handoff_notes.append(f"- Phase {idx} ({phase.title}): {summary}")
            continue

        # Deterministic verification + bounded recovery if the check fails.
        passed = False
        for attempt in range(MAX_RECOVERY_ATTEMPTS + 1):
            print(f"[verify] running: {phase.verify_command}")
            passed, verify_output = verify_command(phase.verify_command, approve_fn)
            print(verify_output)

            if passed:
                print(f"[verify] PASS for Phase {idx}: {phase.title}")
                break

            if verify_output == "Error: action denied by user.":
                print(f"[verify] skipped by user; stopping before Phase {idx + 1}.")
                return False

            if attempt < MAX_RECOVERY_ATTEMPTS:
                print(f"[recover] Phase {idx} failed verification; asking agent to fix...")
                recovery_prompt = (
                    f"Verification command `{phase.verify_command}` failed:\n"
                    f"{verify_output}\n\n"
                    "Diagnose and fix the issue, then summarize what you changed."
                )
                phase_history.append(
                    types.Content(
                        role="user", parts=[types.Part.from_text(text=recovery_prompt)]
                    )
                )
                summary = run_turn_fn(client, phase_history, stats)
                print(f"\ngemini (recovery)> {summary}")

        if not passed:
            print(f"[verify] FAIL for Phase {idx}: {phase.title}. Stopping phased run.")
            return False

        handoff_notes.append(
            f"- Phase {idx} ({phase.title}) [verified `{phase.verify_command}`]: {summary}"
        )

    print(f"\n[done] All {len(phases)} phase(s) completed and verified.")
    return True
