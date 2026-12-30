"""Typed data contracts for MemAudit-Lite inputs, intermediate items and audits."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

SCHEMA_VERSION = "mia-lite.audit.v1"


def iso(dt: datetime | None) -> str | None:
    """Serialise a datetime as an ISO-8601 UTC string."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="seconds")


def to_jsonable(value: Any) -> Any:
    """Recursively convert dataclasses/datetimes to JSON-compatible values."""
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return iso(value)
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        try:
            return value.item()
        except Exception:  # pragma: no cover - defensive
            return str(value)
    return value


@dataclass
class ValidationIssue:
    level: str  # "error" | "warning"
    code: str
    message: str
    path: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "path": self.path,
        }


class InputValidationError(ValueError):
    """Raised when an input file is structurally invalid."""

    def __init__(self, issues: list[ValidationIssue], message: str | None = None):
        self.issues = issues
        errors = [i for i in issues if i.level == "error"]
        if message is None:
            message = "input validation failed: " + "; ".join(
                f"{i.path or i.code}: {i.message}" for i in errors[:5]
            )
        super().__init__(message)


@dataclass
class DialogTurn:
    turn_id: str
    speaker: str
    text: str
    timestamp: datetime | None = None


@dataclass
class Dialog:
    conversation_id: str
    query_id: str
    question: str
    time_reference: datetime
    turns: list[DialogTurn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def message_count(self) -> int:
        return len(self.turns)


@dataclass
class Memory:
    memory_id: str
    text: str
    created_at: datetime | None = None
    source_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredCandidate:
    """A candidate memory after scoring, ranking and selection."""

    memory_id: str
    text: str
    token_count: int
    score: float
    secondary: float = 0.0
    components: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    source_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0
    selected: bool = False
    reason: str = "pending"
    reason_detail: str = ""
    cumulative_tokens: int = 0
    selection_order: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out = to_jsonable(self)
        out["created_at"] = iso(self.created_at)
        return out


@dataclass
class AuditInputMeta:
    dialog_path: str | None = None
    memory_path: str | None = None
    dialog_sha256: str | None = None
    memory_sha256: str | None = None
    memory_count: int = 0


@dataclass
class AuditResult:
    audit_id: str
    generated_at: datetime
    config: dict[str, Any]
    input_meta: AuditInputMeta
    dialog: dict[str, Any]
    tokenizer: dict[str, Any]
    environment: dict[str, Any]
    candidates: list[ScoredCandidate]
    overview: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    dp_reference: dict[str, Any] | None = None
    runtime_ms: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        out = to_jsonable(self)
        out["generated_at"] = iso(self.generated_at)
        out["candidates"] = [c.to_dict() for c in self.candidates]
        return out

    @property
    def selected(self) -> list[ScoredCandidate]:
        return [c for c in self.candidates if c.selected]

    @property
    def rejected(self) -> list[ScoredCandidate]:
        return [c for c in self.candidates if not c.selected]
