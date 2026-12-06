"""The engine's data contract (task assigner section 4.2). Het's API reads Answer fields by name."""
from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["internal", "broker", "client"]
Status = Literal["ok", "clarify", "refused", "failed"]


class UserContext(BaseModel):
    """Who is asking. Brokers and clients only see their own client_ids; internal users see every client."""
    model_config = ConfigDict(frozen=True)
    user_id: str = "local"
    role: Role = "internal"
    client_ids: tuple[str, ...] = ()

    @classmethod
    def of(cls, user) -> UserContext:
        """From the API's User (or any object with role and client_ids), or a UserContext."""
        if isinstance(user, cls):
            return user
        return cls(user_id=str(getattr(user, "email", None) or getattr(user, "user_id", None) or "unknown"),
                   role=getattr(user, "role", "internal"),
                   client_ids=tuple(str(c) for c in (getattr(user, "client_ids", None) or ())))


class Intent(BaseModel):
    """What the model decided: answer with SQL, ask one clarifying question, or refuse."""
    action: Literal["sql", "clarify", "refuse"] = "sql"
    views: list[str] = Field(default_factory=list)
    sql: str | None = None
    clarification: str | None = None
    reason: str | None = None


class Answer(BaseModel):
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    question: str
    status: Status
    clarification: str | None = None
    intent: dict | None = None
    sql_generated: str | None = None
    sql_executed: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    model: str | None = None
    model_digest: str | None = None
    prompt_version: str | None = None
    guard: dict | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    tokens: dict | None = None
    reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    # For the app's pipeline and governance panels: what the engine did, step by step (understand, generate,
    # repair, validate, execute; each with status, ms and details), and the semantic-layer definitions it used.
    steps: list[dict] = Field(default_factory=list)
    definitions: dict = Field(default_factory=dict)

    def records(self) -> list[dict]:
        """Rows as dicts (column -> value)."""
        return [dict(zip(self.columns, row)) for row in self.rows]

    def audit(self) -> dict:
        """The audit-log line: never row values."""
        return {"request_id": self.request_id, "question": self.question, "status": self.status,
                "sql_executed": self.sql_executed, "row_count": self.row_count, "model": self.model,
                "prompt_version": self.prompt_version, "attempts": self.attempts, "latency_ms": self.latency_ms,
                "reasons": self.reasons}
