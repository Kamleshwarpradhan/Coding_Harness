# Coding Agent Harness (Python + Gemini)

A hands-on, production-inspired coding agent harness built incrementally in Python using Google's `google-genai` SDK and Python's standard library, following the concepts from [How to Build a Coding Agent Harness](https://tej.as/blog/how-to-build-a-coding-agent-harness).

Rather than hiding tool execution behind opaque framework magic, every layer—tool schemas, manual tool loop, human-in-the-loop approvals, context compaction, phased verification, pause-and-resume persistence, SSE streaming, Web UI, unit tests, and evals—is explicit and inspectable.

---

## Architecture

```mermaid
flowchart TB
    CLI["main.py (Terminal CLI + /goal)"] --> Engine["agent.py (Resumable Turn Engine)"]
    UI["static/index.html (Web UI)"] -->|HTTP + SSE| Server["server.py (ThreadingHTTPServer)"]
    HTTP["curl / API Clients"] -->|JSON + SSE| Server
    Server --> Store["sessions.py (Atomic JSON in .sessions/)"]
    Server --> Engine
    Phases["phases.py (Planner + Verification)"] --> Engine
    Engine --> Tools["tools.py (Tool Registry + Guardrails)"]
    Engine --> Context["context.py (Token Stats + Compaction)"]
    Eval["eval_harness.py (Isolated Benchmark)"] --> Engine
```

### Core Request Lifecycle
1. **Input**: A user prompt arrives from the CLI (`main.py`), HTTP API (`server.py`), Web UI (`static/index.html`), or benchmark runner (`eval_harness.py`).
2. **Model + Manual Tool Loop (`agent.py`)**:
   - Sends `history` + `SYSTEM_INSTRUCTION` + `GEMINI_TOOLS` to Gemini (blocking or `generate_content_stream`).
   - Read-only tools (`list_files`, `read_file`) execute automatically and feed observations back into `history`.
   - State-changing tools (`write_file`, `edit_file`, `run_command`) require explicit approval:
     - **CLI mode**: blocks on `[approve?] ... [y/N]: `.
     - **HTTP/Web UI mode**: pauses mid-batch, saves `PendingTurn` to `.sessions/<id>.json`, and returns `status="needs_approval"` until the client calls `POST /sessions/<id>/approve`.
3. **Context Management (`context.py`)**:
   - Tracks per-request and session token counts via `SessionStats`.
   - After each completed turn, shrinks bulky tool outputs (`> 300` chars) in turns older than the last `2` user turns, and auto-summarizes older turns if `last_prompt_tokens >= 20,000`.
4. **Phased Goals & Verification (`phases.py`)**:
   - `/goal <task>` plans using `READ_ONLY_GEMINI_TOOLS` (`list_files`, `read_file` only), executes each phase in a **fresh** `phase_history` seeded with prior handoff notes, and runs deterministic shell checks (`exit_code: 0`) with 1 bounded recovery attempt on failure.

---

## Project Layout

| File / Directory | Responsibility |
| --- | --- |
| `main.py` | Interactive terminal CLI (`/goal`, `/verify`, `/context`, `/compact`, `/quit`) |
| `agent.py` | Shared resumable turn engine (`run_resumable_turn`, `resume_pending_turn`, SSE event hooks, `MAX_STEPS_PER_TURN = 10`) |
| `tools.py` | `ToolSpec` / `TOOL_REGISTRY`, workspace boundary checks, protected paths, `run_command` (`30s` timeout), `8,000`-char output truncation |
| `context.py` | `SessionStats`, turn-boundary history splitting, old tool-output pruning, LLM history summarization |
| `phases.py` | Read-only planner (`plan_phases`), fresh-context phase execution (`run_phased_goal`), deterministic `verify_command` + recovery |
| `sessions.py` | `Session` serialization (`Content`, `SessionStats`, `PendingTurn`) and thread-safe atomic JSON `SessionStore` in `.sessions/` |
| `server.py` | Zero-dependency `ThreadingHTTPServer` serving the Web UI, JSON endpoints, and `text/event-stream` SSE |
| `static/index.html` | Single-page Web UI with session sidebar, live token bar, streaming output, tool cards, and **Allow / Deny** buttons |
| `eval_harness.py` | 6 isolated coding benchmark tasks measuring pass rate, request count, tool calls, tokens, and runtime |
| `tests/` | Offline `unittest` suite (`test_tools.py`, `test_context.py`, `test_sessions_and_server.py`) |

---

## Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt python-dotenv
```

Create a `.env` file (or export variables in your shell):
```env
GEMINI_API_KEY="your-google-ai-studio-key"
GEMINI_MODEL="gemini-3.5-flash-lite"   # optional (defaults to gemini-3.5-flash-lite)
HOST="127.0.0.1"                       # optional for server.py
PORT="8000"                            # optional for server.py
```

---

## Usage

### Option A: Terminal CLI
```bash
python main.py
```
Built-in CLI commands:
- `/goal <task>` — Plan and execute a multi-phase task in fresh contexts with deterministic verification
- `/verify <cmd>` — Run a shell verification check (e.g. `/verify python3 -m unittest discover -s tests`)
- `/context` — Print turn count, message count, character breakdown, and token usage
- `/compact` — Prune old tool outputs and summarize turns older than the last `2` turns
- `/quit` — Exit the session

### Option B: Web UI & HTTP API
Start the server:
```bash
python server.py
```
Open **`http://127.0.0.1:8000`** in your browser for the Web UI (session sidebar, live token counter, streamed responses, and **Allow / Deny** approval cards).

#### HTTP API Endpoints
| Method & Path | Description |
| --- | --- |
| `GET /` | Serves the single-page Web UI (`static/index.html`) |
| `GET /health` | Returns `{"status": "ok", "model": "..."}` |
| `GET /sessions` | Lists all persisted sessions ordered by `updated_at` |
| `POST /sessions` | Creates and persists a new session (`201`) |
| `GET /sessions/<id>` | Returns session metadata, `stats`, `pending_action`, and `messages` transcript |
| `POST /sessions/<id>/messages` | Sends `{"message": "..."}`; returns `status` (`completed` or `needs_approval`). Append `?stream=true` (or `Accept: text/event-stream`) for SSE |
| `POST /sessions/<id>/approve` | Sends `{"approved": true \| false}` to resume a paused tool call. Supports `?stream=true` for SSE |
| `POST /sessions/<id>/compact` | Compacts older turns and persists updated session state |

#### Example `curl` Flow (Pause, Restart, Resume)
```bash
# 1. Create a session
export SID=$(curl -s -X POST http://127.0.0.1:8000/sessions | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

# 2. Ask for a file edit (pauses with status="needs_approval")
curl -s -X POST "http://127.0.0.1:8000/sessions/$SID/messages" \
  -H "Content-Type: application/json" \
  -d '{"message": "Create hello.txt containing hello world"}'

# 3. Approve (works even if server.py was restarted while paused!)
curl -s -X POST "http://127.0.0.1:8000/sessions/$SID/approve" \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

SSE event types emitted when `?stream=true`:
- `step` — `{"step": 1, "max_steps": 10}`
- `delta` — `{"text": "..."}` (streamed response text chunks)
- `tool_start` / `tool_result` — tool name, arguments, and capped output
- `tokens` — updated `last_prompt_tokens`, `total_tokens`, `requests`
- `done` — final `TurnResult` payload (`status`, `reply`, `tool_events`, `pending_action`, `stats`)

---

## Testing & Benchmarking

### Unit Tests (Offline)
```bash
python -m unittest discover -s tests -v
```
Runs 9 deterministic unit tests covering `tools.py`, `context.py`, `sessions.py`, `agent.py`, and `server.py` (using temporary directories and mocked Gemini responses).

### Eval Harness
Run the 6-task coding benchmark in isolated temporary workspaces:
```bash
# Offline dry-run using a deterministic mock client
python eval_harness.py --mock

# Live benchmark against Gemini (saves JSON metrics report)
python eval_harness.py --out eval_report.json

# Compare another model
python eval_harness.py --model gemini-3.5-flash --out eval_flash.json
```

---

## Step-by-Step Development Log

This repository was built one milestone at a time so each harness capability solves a concrete failure mode:

| Stage | What Was Built | The Problem It Solved |
| --- | --- | --- |
| **Lesson 0 — Chat Loop** | Gemini request loop with explicit `history` list and `SYSTEM_INSTRUCTION` | A raw model call has no memory between turns |
| **Lesson 1 — First Tool** | Read-only `read_file` with JSON schema `FunctionDeclaration`, workspace path check, and manual tool loop | A chat model cannot inspect local files; returning errors as strings lets the model recover |
| **Lesson 2 — Tool Registry** | `tools.py` (`ToolSpec`, `TOOL_REGISTRY`, `list_files`, scoped `write_file`, unique exact-match `edit_file`) | Models need bounded, schema-validated actions and unique edits instead of risky full-file rewrites |
| **Lesson 3 — Shell & Guardrails** | `run_command` (`30s` timeout), `requires_approval` (`[y/N]` fail-closed prompt), `8,000`-char output cap, `10`-step limit | State-changing actions and shell commands need human control, timeouts, and loop/output bounds |
| **Lesson 4 — Context Management** | `context.py` (`SessionStats`, turn-boundary splitting, pruning old tool outputs, `/compact` + auto-summarization) | Re-sending growing tool outputs balloons token cost; naive slicing breaks `function_call`/`function_response` pairs |
| **Lesson 5 — Verification & Phases** | `phases.py` (read-only `READ_ONLY_GEMINI_TOOLS` planner, fresh per-phase `history`, deterministic `/verify`, 1-retry recovery) | Long jobs suffer context rot and hallucinated "tests pass" claims without deterministic shell checks |
| **Lesson 6 — Service & Persistence** | `agent.py` (resumable `PendingTurn`), `sessions.py` (atomic `.sessions/*.json` + locks), `server.py` (`ThreadingHTTPServer`) | Terminal `input()` cannot serve HTTP/UI clients; state and mid-turn approvals must survive server restarts |
| **Upgrades — Streaming, Web UI, Tests & Evals** | `generate_content_stream` SSE, `static/index.html` UI with Allow/Deny cards, `tests/` (`unittest`), and `eval_harness.py` | Live token/tool visibility in a browser UI plus repeatable offline tests and cross-model benchmarks |

---

## Built-In Safety Guardrails

- **Fail-closed approvals**: `write_file`, `edit_file`, and `run_command` require explicit approval (`approve_fn`) and return `"Error: action denied by user."` if missing or rejected.
- **Workspace & protected-path isolation**: `resolve_workspace_path` blocks `../` escapes; `write_file` and `edit_file` cannot modify `.git`, `.venv`, `.env`, or `.sessions`.
- **Bounded execution**: `MAX_STEPS_PER_TURN = 10` (cleanly terminating without dangling `function_call` turns), `COMMAND_TIMEOUT_SECONDS = 30`, `MAX_TOOL_OUTPUT_CHARS = 8_000`, `MAX_LIST_ENTRIES = 200`.
- **Valid `history` invariants**: Streamed chunks coalesce cleanly, compaction splits only at human user-prompt boundaries, and step-limit exits never leave unanswered `function_call` parts in `history`.
