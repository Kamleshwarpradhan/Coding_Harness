# Build a Coding Agent Harness with Python and Gemini

This is a hands-on, incremental version of the coding-agent harness described in [the reference article](https://tej.as/blog/how-to-build-a-coding-agent-harness). We will use Python and Google's `google-genai` SDK. The goal is to understand why each part exists, not just copy a finished program.

## How we will learn

We will add one capability at a time and pause after each milestone so you can run it, inspect the behavior, and ask questions.

| Lesson | We will add | The problem it solves |
| --- | --- | --- |
| 0 — Chat loop | Gemini request, terminal input, and in-memory history | A model call by itself forgets earlier turns |
| 1 — First tool | A read-only `read_file` function and a manual tool-call cycle | The model cannot inspect your project by itself |
| 2 — Tool registry | `list_files`, then carefully scoped `write_file` and exact-match `edit_file` | A model needs a clear, bounded set of actions |
| 3 — Shell and guardrails | Shell command tool, approval prompt, step and output limits | Actions that change state need control |
| 4 — Context management | Keep useful history, cap tool output, and inspect token usage | Re-sending a growing conversation gets expensive |
| 5 — Verification and phases | Run checks and split larger jobs into fresh, bounded tasks | Long jobs need recovery and verification |
| 6 — Optional service layer | Sessions and an HTTP API | A terminal program can later serve other clients |

The reference article also explores provider-specific prompt caching/compaction, local models, and a browser-agent domain. Those are follow-up extensions; we will focus first on the coding harness and use Gemini-supported features where available.

## Lesson 0 — A model call with memory

### 1. Create an environment

From this folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`venv` gives this project its own Python packages. Activating it makes `python` and `pip` refer to that environment. `requirements.txt` lists the one external library used by the starter.

### 2. Set a Gemini API key

Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey), then set it in your terminal. Keep the key private; do not paste it into source code or commit it.

```bash
export GEMINI_API_KEY="paste-your-key-here"
```

The SDK reads this environment variable when we create its client. You only need to set it again in a new terminal session.

### 3. Run the chat loop

```bash
python main.py
```

Try two messages that refer to each other, then type `/quit`. In this first lesson, Gemini is only a chat model: it cannot read or change files. We will add those capabilities in the next lesson through explicit tools.

### Read `main.py` line by line

- `import os` gives us access to environment variables, which is where the API key lives.
- `from google import genai` imports the SDK's client interface.
- `MODEL = ...` puts the model identifier in one place so it can be changed without editing the loop.
- `SYSTEM_INSTRUCTION` sets the program's role and constraints for each request.
- `main()` groups the application startup and terminal loop into a callable function.
- `os.environ.get(...)` reads a setting without hard-coding a secret.
- The `if not api_key` block detects missing setup early and prints a direct fix.
- `genai.Client(api_key=api_key)` creates the SDK client used to make requests.
- `history = []` is this program's memory. A model request does not automatically remember previous requests.
- `while True` repeats the prompt/respond cycle until the user exits.
- `input(...)` waits for a line from the person running the program.
- `.strip()` removes surrounding whitespace; the empty-input check avoids sending a blank request.
- The `/quit` check provides a simple, explicit exit command.
- `history.append(...)` records the user turn before asking Gemini, so the next request includes it.
- `client.models.generate_content(...)` sends the model name, full history, and system instruction to Gemini.
- `response.text` is the model's plain-text answer. We print it and then add it to history for the next turn.
- `finally: client.close()` releases the SDK's network resources even if the loop exits with an error.
- The `__name__` check makes `main()` run when this file is launched, but not when another Python file imports it.

One important idea: history is a list of role/content messages managed by our program. Every request includes that history. Later, the same list will also carry the model's tool requests and the results returned by our code.

