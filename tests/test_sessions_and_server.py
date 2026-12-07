"""Unit tests for sessions.py, agent.py pause/resume + streaming, and server.py."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from google.genai import types

import server
import tools
from sessions import SessionStore


def _chunk(text: str | None = None, fc: types.FunctionCall | None = None, usage: int | None = None):
    parts: list[types.Part] = []
    if text is not None:
        parts.append(types.Part.from_text(text=text))
    if fc is not None:
        parts.append(types.Part(function_call=fc))
    content = types.Content(role="model", parts=parts) if parts else None
    meta = (
        types.GenerateContentResponseUsageMetadata(
            prompt_token_count=usage,
            candidates_token_count=10,
            total_token_count=usage + 10,
        )
        if usage is not None
        else None
    )
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)] if content else [],
        function_calls=[fc] if fc else None,
        text=text,
        usage_metadata=meta,
    )


class FakeGeminiClient:
    """Deterministic client supporting both generate_content and generate_content_stream."""

    def __init__(self) -> None:
        self.step = 0

    def _next_chunks(self, **kwargs):
        self.step += 1
        if self.step == 1:
            return [
                _chunk(
                    fc=types.FunctionCall(
                        name="write_file",
                        args={"path": "note.txt", "content": "hello"},
                        id="call_1",
                    ),
                    usage=100,
                )
            ]
        return [_chunk(text="Created ", usage=120), _chunk(text="note.txt!", usage=130)]

    def generate_content(self, **kwargs):
        chunks = self._next_chunks(**kwargs)
        last = chunks[-1]
        text = "".join(c.text for c in chunks if c.text) or None
        return SimpleNamespace(
            candidates=last.candidates,
            function_calls=chunks[0].function_calls,
            text=text,
            usage_metadata=last.usage_metadata,
        )

    def generate_content_stream(self, **kwargs):
        for item in self._next_chunks(**kwargs):
            yield item


class _InMemorySocket:
    """Minimal socket stub so BaseHTTPRequestHandler runs without binding TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    @property
    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


class ServerAndPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_root = tools.WORKSPACE_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace_dir = Path(self.tmp.name) / "workspace"
        self.sessions_dir = Path(self.tmp.name) / "sessions"
        self.workspace_dir.mkdir()
        tools.WORKSPACE_ROOT = self.workspace_dir.resolve()

        self.fake_models = FakeGeminiClient()
        self.fake_client = SimpleNamespace(models=self.fake_models)
        self.store = SessionStore(self.sessions_dir)
        self.app_server = SimpleNamespace(
            client=self.fake_client,
            store=self.store,
            model="gemini-test",
        )

    def tearDown(self) -> None:
        tools.WORKSPACE_ROOT = self.orig_root
        self.tmp.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None):
        payload = json.dumps(body).encode("utf-8") if body is not None else b""
        lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
        if body is not None:
            lines.append("Content-Type: application/json")
            lines.append(f"Content-Length: {len(payload)}")
        raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + payload

        sock = _InMemorySocket(raw_req)
        server.AgentRequestHandler(sock, ("127.0.0.1", 0), self.app_server)  # type: ignore[arg-type]

        head, _, resp_body = sock.raw_response.partition(b"\r\n\r\n")
        header_lines = head.decode("utf-8").split("\r\n")
        status_code = int(header_lines[0].split(" ")[1])
        headers = {
            k.strip().lower(): v.strip()
            for line in header_lines[1:]
            if ":" in line
            for k, v in [line.split(":", 1)]
        }
        return status_code, headers.get("content-type", ""), resp_body.decode("utf-8")

    def test_web_ui_and_health_endpoints(self) -> None:
        status, ctype, html = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("Coding Agent", html)

        status, _, raw = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["model"], "gemini-test")

    def test_sse_pause_persist_restart_and_resume(self) -> None:
        status, _, raw_created = self._request("POST", "/sessions", {})
        self.assertEqual(status, 201)
        sid = json.loads(raw_created)["session_id"]

        # 1. Stream a message that triggers write_file -> pauses for approval
        status, ctype, sse_body = self._request(
            "POST",
            f"/sessions/{sid}/messages?stream=true",
            {"message": "Write note.txt"},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", ctype)
        self.assertIn("event: done", sse_body)
        self.assertIn('"status": "needs_approval"', sse_body)

        # Sending another message while paused returns 409 Conflict
        status_conflict, _, conflict_body = self._request(
            "POST", f"/sessions/{sid}/messages", {"message": "hi"}
        )
        self.assertEqual(status_conflict, 409)
        self.assertIn("pending_action", conflict_body)

        # 2. Simulate server restart by creating a new SessionStore from the same directory
        restarted_store = SessionStore(self.sessions_dir)
        reloaded = restarted_store.get(sid)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.status, "needs_approval")
        self.app_server.store = restarted_store

        # 3. Approve via SSE stream and verify streamed deltas + file write
        status, ctype, sse_resume = self._request(
            "POST",
            f"/sessions/{sid}/approve?stream=true",
            {"approved": True},
        )
        self.assertEqual(status, 200)
        self.assertIn("event: tool_result", sse_resume)
        self.assertIn("event: delta", sse_resume)
        self.assertIn("Created note.txt!", sse_resume)
        self.assertEqual((self.workspace_dir / "note.txt").read_text(encoding="utf-8"), "hello")

        # 4. Inspect detail transcript
        status, _, detail_raw = self._request("GET", f"/sessions/{sid}")
        self.assertEqual(status, 200)
        detail = json.loads(detail_raw)
        self.assertEqual(detail["status"], "idle")
        self.assertEqual(detail["messages"][-1]["text"], "Created note.txt!")


if __name__ == "__main__":
    unittest.main()
