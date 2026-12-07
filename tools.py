"""Lesson 3: tool registry with shell execution, approval flags, and output limits."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from google.genai import types

WORKSPACE_ROOT = Path.cwd().resolve()
IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".sessions"}
PROTECTED_PARTS = {".git", ".venv", ".env", ".sessions"}
MAX_LIST_ENTRIES = 200
MAX_TOOL_OUTPUT_CHARS = 8_000
COMMAND_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ToolSpec:
    """Pairs a tool's model-facing JSON schema with its implementation and safety policy."""

    name: str
    description: str
    parameters_json_schema: dict[str, Any]
    handler: Callable[..., str]
    requires_approval: bool = False

    def to_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self.parameters_json_schema,
        )


def resolve_workspace_path(path: str) -> Path:
    """Resolve `path` inside WORKSPACE_ROOT or raise ValueError if it escapes."""
    if not path.strip():
        raise ValueError("path must be non-empty.")

    target = (WORKSPACE_ROOT / path).resolve()
    try:
        target.relative_to(WORKSPACE_ROOT)
    except ValueError as exc:
        raise ValueError(f"'{path}' is outside the workspace.") from exc
    return target


def _check_writable(target: Path, raw_path: str) -> str | None:
    """Return an error string if `target` is inside a protected path."""
    rel_parts = set(target.relative_to(WORKSPACE_ROOT).parts)
    if rel_parts & PROTECTED_PARTS:
        return f"Error: modifying protected path '{raw_path}' is not allowed."
    if target.exists() and target.is_dir():
        return f"Error: '{raw_path}' is a directory, not a file."
    return None


def read_file(path: str) -> str:
    """Read a UTF-8 text file inside the workspace."""
    target = resolve_workspace_path(path)
    if not target.exists():
        return f"Error: file not found: '{path}'"
    if not target.is_file():
        return f"Error: '{path}' is a directory, not a file."

    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: '{path}' is not a valid UTF-8 text file."


def list_files(directory: str = ".") -> str:
    """List files in `directory` recursively, skipping noisy/virtual directories."""
    target = resolve_workspace_path(directory)
    if not target.exists():
        return f"Error: directory not found: '{directory}'"
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."

    entries: list[str] = []
    for root, dirs, files in os.walk(target):
        # Prune ignored directories in-place so os.walk never descends into them.
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for filename in sorted(files):
            rel = (Path(root) / filename).relative_to(WORKSPACE_ROOT).as_posix()
            entries.append(rel)
            if len(entries) >= MAX_LIST_ENTRIES:
                entries.append(f"... (truncated at {MAX_LIST_ENTRIES} files)")
                return "\n".join(entries)

    return "\n".join(entries) if entries else "(no files found)"


def write_file(path: str, content: str) -> str:
    """Create or overwrite a UTF-8 file inside the workspace."""
    target = resolve_workspace_path(path)
    if blocked := _check_writable(target, path):
        return blocked

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    line_count = len(content.splitlines())
    return f"Wrote {len(content)} characters ({line_count} lines) to '{path}'."


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact occurrence of `old_text` with `new_text` in `path`."""
    if not old_text:
        return "Error: 'old_text' must be non-empty."
    if old_text == new_text:
        return "Error: 'new_text' must differ from 'old_text'."

    target = resolve_workspace_path(path)
    if blocked := _check_writable(target, path):
        return blocked
    if not target.exists():
        return f"Error: file not found: '{path}'"

    try:
        current = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: '{path}' is not a valid UTF-8 text file."

    matches = current.count(old_text)
    if matches == 0:
        return (
            f"Error: 'old_text' not found in '{path}'. "
            "Read the file first and match the exact text including whitespace."
        )
    if matches > 1:
        return (
            f"Error: 'old_text' matched {matches} times in '{path}'. "
            "Include more surrounding lines so the match is unique."
        )

    updated = current.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    return f"Edited '{path}' (replaced 1 occurrence)."


def run_command(command: str) -> str:
    """Execute a shell command inside WORKSPACE_ROOT with a timeout."""
    if not command.strip():
        return "Error: 'command' must be non-empty."

    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {COMMAND_TIMEOUT_SECONDS}s."

    parts = [f"exit_code: {completed.returncode}"]
    if completed.stdout.strip():
        parts.append(f"stdout:\n{completed.stdout.rstrip()}")
    if completed.stderr.strip():
        parts.append(f"stderr:\n{completed.stderr.rstrip()}")
    return "\n".join(parts)


def truncate_output(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Cap tool output length so a single large file or command cannot blow up context."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars; total {len(text)} chars]"


_SPECS = [
    ToolSpec(
        name="list_files",
        description="List files in the workspace (optionally under a subdirectory).",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative directory path to inspect. Defaults to '.'.",
                }
            },
        },
        handler=list_files,
    ),
    ToolSpec(
        name="read_file",
        description="Read the contents of a UTF-8 text file in the workspace.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file in the workspace.",
                }
            },
            "required": ["path"],
        },
        handler=read_file,
    ),
    ToolSpec(
        name="write_file",
        description="Create a new file or overwrite an existing file in the workspace.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Complete UTF-8 content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
        handler=write_file,
        requires_approval=True,
    ),
    ToolSpec(
        name="edit_file",
        description=(
            "Edit an existing file by replacing one exact snippet (`old_text`) "
            "with `new_text`. Fails if `old_text` is missing or matches multiple times."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to edit.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text to replace (must match uniquely).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
        handler=edit_file,
        requires_approval=True,
    ),
    ToolSpec(
        name="run_command",
        description=(
            "Run a shell command in the workspace directory (e.g. pytest, python, git status). "
            "Requires user approval before executing."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run inside the workspace.",
                }
            },
            "required": ["command"],
        },
        handler=run_command,
        requires_approval=True,
    ),
]

TOOL_REGISTRY: dict[str, ToolSpec] = {spec.name: spec for spec in _SPECS}
GEMINI_TOOLS = [types.Tool(function_declarations=[spec.to_declaration() for spec in _SPECS])]
READ_ONLY_GEMINI_TOOLS = [
    types.Tool(
        function_declarations=[
            spec.to_declaration() for spec in _SPECS if not spec.requires_approval
        ]
    )
]


def run_tool(
    name: str,
    args: dict[str, Any],
    approve_fn: Callable[[str, dict[str, Any]], bool] | None = None,
) -> str:
    """Validate arguments, enforce approval for state-changing tools, and cap output."""
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        return f"Error: unknown tool '{name}'."

    props = spec.parameters_json_schema.get("properties", {})
    for key in spec.parameters_json_schema.get("required", []):
        if key not in args:
            return f"Error: missing required argument '{key}'."
    for key, value in args.items():
        if key not in props:
            return f"Error: unexpected argument '{key}'."
        if props[key].get("type") == "string" and not isinstance(value, str):
            return f"Error: '{key}' must be a string."

    if spec.requires_approval and (approve_fn is None or not approve_fn(name, args)):
        return "Error: action denied by user."

    try:
        output = spec.handler(**args)
    except (ValueError, OSError) as exc:
        return f"Error: {exc}"

    return truncate_output(output)
