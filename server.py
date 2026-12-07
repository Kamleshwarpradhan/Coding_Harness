"""Lesson 6: stdlib HTTP API exposing sessions, pause-and-resume approvals, and persistence."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent import DEFAULT_MODEL, resume_pending_turn, run_resumable_turn
from context import compact_old_tool_outputs, summarize_older_history
from sessions import Session, SessionStore

load_dotenv()

DEFAULT_HOST = os.environ.get("HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("PORT", "8000"))
MAX_REQUEST_BYTES = 1_048_576
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class AgentHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying the shared Gemini client, model, and SessionStore."""

    def __init__(
        self,
        server_address: tuple[str, int],
        client: genai.Client,
        store: SessionStore,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.client = client
        self.store = store
        self.model = model
        super().__init__(server_address, AgentRequestHandler)


class AgentRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler for coding-agent sessions."""

    server: AgentHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        print(f"[http] {self.address_string()} - {format % args}")

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path) -> None:
        if not path.exists():
            self._send_json(404, {"error": "Web UI not found."})
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _wants_stream(self, parsed_url: Any) -> bool:
        query = parse_qs(parsed_url.query)
        if query.get("stream", [""])[0].lower() in {"1", "true", "yes"}:
            return True
        return "text/event-stream" in self.headers.get("Accept", "")

    def _begin_sse(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _send_sse_event(self, event_name: str, payload: dict[str, Any]) -> None:
        frame = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc

        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body size out of allowed bounds.")
        if length == 0:
            return {}

        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _load_session(self, session_id: str) -> Session | None:
        session = self.server.store.get(session_id)
        if session is None:
            self._send_json(404, {"error": f"Session '{session_id}' not found."})
            return None
        return session

    def _turn_payload(self, session: Session, result: Any) -> dict[str, Any]:
        return {
            "session_id": session.session_id,
            "status": result.status,
            "reply": result.reply,
            "tool_events": result.tool_events,
            "pending_action": result.pending_action,
            "stats": session.summary()["stats"],
        }

    def _execute_and_respond(
        self,
        session: Session,
        *,
        stream: bool,
        runner: Callable[[bool, Callable[[str, dict[str, Any]], None] | None], Any],
    ) -> None:
        if not stream:
            result = runner(False, None)
            session.history = result.history
            session.pending_turn = result.pending_turn
            self.server.store.save(session)
            self._send_json(200, self._turn_payload(session, result))
            return

        self._begin_sse()
        try:
            result = runner(True, self._send_sse_event)
            session.history = result.history
            session.pending_turn = result.pending_turn
            self.server.store.save(session)
            self._send_sse_event("done", self._turn_payload(session, result))
        except Exception as exc:  # pragma: no cover - streamed error safety net
            self.server.store.save(session)
            self._send_sse_event("error", {"error": str(exc)})

    def do_GET(self) -> None:
        parts = [p for p in urlparse(self.path).path.split("/") if p]

        if parts == []:
            self._send_html(STATIC_INDEX_PATH)
            return

        if parts == ["health"]:
            self._send_json(200, {"status": "ok", "model": self.server.model})
            return

        if parts == ["sessions"]:
            self._send_json(200, {"sessions": self.server.store.list_sessions()})
            return

        if len(parts) == 2 and parts[0] == "sessions":
            session_id = parts[1]
            try:
                with self.server.store.lock_for(session_id):
                    session = self._load_session(session_id)
                    if session is not None:
                        self._send_json(200, session.detail())
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        stream = self._wants_stream(parsed)

        if parts == ["sessions"]:
            session = self.server.store.create()
            self._send_json(201, session.summary())
            return

        if len(parts) == 3 and parts[0] == "sessions":
            session_id, action = parts[1], parts[2]
            try:
                body = self._read_json_body()
                with self.server.store.lock_for(session_id):
                    session = self._load_session(session_id)
                    if session is None:
                        return
                    self._handle_session_action(session, action, body, stream=stream)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Endpoint not found."})

    def _handle_session_action(
        self,
        session: Session,
        action: str,
        body: dict[str, Any],
        *,
        stream: bool = False,
    ) -> None:
        if action == "messages":
            if session.pending_turn is not None:
                self._send_json(
                    409,
                    {
                        "error": "Session is waiting for tool approval. Call /approve first.",
                        "pending_action": session.pending_turn.next_action(),
                    },
                )
                return

            message = body.get("message")
            if not isinstance(message, str) or not message.strip():
                self._send_json(400, {"error": "'message' must be a non-empty string."})
                return

            session.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=message.strip())])
            )
            self._execute_and_respond(
                session,
                stream=stream,
                runner=lambda use_stream, emit: run_resumable_turn(
                    self.server.client,
                    session.history,
                    session.stats,
                    model=self.server.model,
                    stream=use_stream,
                    on_event=emit,
                ),
            )
            return

        if action == "approve":
            if session.pending_turn is None:
                self._send_json(409, {"error": "Session has no pending tool call to approve."})
                return

            approved = body.get("approved")
            if not isinstance(approved, bool):
                self._send_json(400, {"error": "'approved' must be a boolean (true/false)."})
                return

            self._execute_and_respond(
                session,
                stream=stream,
                runner=lambda use_stream, emit: resume_pending_turn(
                    self.server.client,
                    session.history,
                    session.stats,
                    session.pending_turn,
                    approved=approved,
                    model=self.server.model,
                    stream=use_stream,
                    on_event=emit,
                ),
            )
            return

        if action == "compact":
            if session.pending_turn is not None:
                self._send_json(
                    409,
                    {"error": "Cannot compact while a tool call is waiting for approval."},
                )
                return

            saved = compact_old_tool_outputs(session.history)
            session.history, did_compact = summarize_older_history(
                self.server.client,
                self.server.model,
                session.history,
                session.stats,
            )
            self.server.store.save(session)
            self._send_json(
                200,
                {
                    "compacted": did_compact,
                    "pruned_tool_chars": saved,
                    "session": session.summary(),
                },
            )
            return

        self._send_json(404, {"error": f"Unknown session action '{action}'."})


def main() -> None:
    """Start the HTTP service for the coding agent harness."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit(
            "GEMINI_API_KEY is not set. Create a key in Google AI Studio and "
            "set it in .env or export it in your terminal before running this program."
        )

    client = genai.Client(api_key=api_key)
    store = SessionStore()
    server = AgentHTTPServer((DEFAULT_HOST, DEFAULT_PORT), client, store, model=DEFAULT_MODEL)

    print(f"Gemini coding harness HTTP server listening on http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    print(f"Persisting sessions to: {store.directory}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HTTP server...")
    finally:
        server.server_close()
        client.close()


if __name__ == "__main__":
    main()
