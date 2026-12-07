"""Lesson 6: JSON-persisted session store so conversations survive server restarts."""

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.genai import types

from agent import PendingTurn
from context import SessionStats, is_user_prompt

SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
DEFAULT_SESSIONS_DIR = Path(".sessions")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    """In-memory and JSON-serializable state for one agent conversation."""

    session_id: str
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    history: list[types.Content] = field(default_factory=list)
    stats: SessionStats = field(default_factory=SessionStats)
    pending_turn: PendingTurn | None = None

    @property
    def status(self) -> str:
        return "needs_approval" if self.pending_turn is not None else "idle"

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe status snapshot for API responses."""
        user_turns = sum(1 for item in self.history if is_user_prompt(item))
        return {
            "session_id": self.session_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "user_turns": user_turns,
            "message_count": len(self.history),
            "pending_action": self.pending_turn.next_action() if self.pending_turn else None,
            "stats": asdict(self.stats),
        }

    def transcript(self) -> list[dict[str, Any]]:
        """Render history into UI-friendly entries for GET /sessions/<id>."""
        items: list[dict[str, Any]] = []
        for entry in self.history:
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for part in entry.parts or []:
                if part.text and not part.thought:
                    texts.append(part.text)
                elif part.function_call:
                    tool_calls.append(
                        {
                            "name": part.function_call.name or "",
                            "args": dict(part.function_call.args or {}),
                        }
                    )
                elif part.function_response:
                    tool_results.append(
                        {
                            "name": part.function_response.name or "",
                            "result": str((part.function_response.response or {}).get("result", "")),
                        }
                    )
            if texts or tool_calls or tool_results:
                items.append(
                    {
                        "role": entry.role or "model",
                        "text": "".join(texts),
                        "tool_calls": tool_calls,
                        "tool_results": tool_results,
                    }
                )
        return items

    def detail(self) -> dict[str, Any]:
        """Return full session summary plus conversation transcript."""
        payload = self.summary()
        payload["messages"] = self.transcript()
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "history": [
                item.model_dump(mode="json", exclude_none=True) for item in self.history
            ],
            "stats": asdict(self.stats),
            "pending_turn": self.pending_turn.to_dict() if self.pending_turn else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        stats_data = data.get("stats") or {}
        pending_data = data.get("pending_turn")
        return cls(
            session_id=str(data["session_id"]),
            created_at=str(data.get("created_at", _utc_now())),
            updated_at=str(data.get("updated_at", _utc_now())),
            history=[types.Content.model_validate(item) for item in data.get("history", [])],
            stats=SessionStats(
                requests=int(stats_data.get("requests", 0)),
                last_prompt_tokens=int(stats_data.get("last_prompt_tokens", 0)),
                total_prompt_tokens=int(stats_data.get("total_prompt_tokens", 0)),
                total_output_tokens=int(stats_data.get("total_output_tokens", 0)),
                total_tokens=int(stats_data.get("total_tokens", 0)),
                compactions=int(stats_data.get("compactions", 0)),
            ),
            pending_turn=PendingTurn.from_dict(pending_data) if pending_data else None,
        )


class SessionStore:
    """Stores each Session as an atomic JSON file on disk."""

    def __init__(self, directory: Path = DEFAULT_SESSIONS_DIR) -> None:
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def lock_for(self, session_id: str) -> threading.Lock:
        """Return a per-session lock so concurrent HTTP requests serialize cleanly."""
        self._validate_id(session_id)
        with self._guard:
            if session_id not in self._locks:
                self._locks[session_id] = threading.Lock()
            return self._locks[session_id]

    def _validate_id(self, session_id: str) -> None:
        if not SESSION_ID_RE.match(session_id):
            raise ValueError(f"Invalid session_id: '{session_id}'")

    def _path_for(self, session_id: str) -> Path:
        self._validate_id(session_id)
        return self.directory / f"{session_id}.json"

    def create(self) -> Session:
        """Create, persist, and return a brand-new Session."""
        session = Session(session_id=uuid.uuid4().hex[:12])
        self.save(session)
        return session

    def get(self, session_id: str) -> Session | None:
        """Load a Session from disk, or return None if it does not exist."""
        path = self._path_for(session_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return Session.from_dict(data)

    def save(self, session: Session) -> None:
        """Atomically persist `session` as JSON."""
        session.updated_at = _utc_now()
        path = self._path_for(session.session_id)
        tmp_path = path.with_suffix(".json.tmp")
        payload = json.dumps(session.to_dict(), indent=2)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return summaries of all persisted sessions ordered by most recently updated."""
        summaries: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                session = Session.from_dict(json.loads(path.read_text(encoding="utf-8")))
                summaries.append(session.summary())
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
        summaries.sort(key=lambda item: item["updated_at"], reverse=True)
        return summaries
