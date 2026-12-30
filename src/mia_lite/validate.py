"""Input loading, normalisation and validation for MemAudit-Lite.

Canonical inputs
----------------
dialog.json ::

    {
      "conversation_id": "conv-26",
      "query_id": "q001",
      "question": "When did Caroline go to the LGBTQ support group?",
      "time_reference": "2024-01-05T00:00:00",
      "messages": [
        {"turn_id": "D1:1", "speaker": "Caroline", "text": "...",
         "timestamp": "2023-05-08T13:56:00"}
      ]
    }

memory.json ::

    {
      "conversation_id": "conv-26",
      "memories": [
        {"memory_id": "m001", "text": "...",
         "created_at": "2023-05-08T13:56:00",
         "source_ids": ["D1:3"]}
      ]
    }

Aliases are accepted for convenience (see README).  Structural problems are
fatal errors; recoverable data-quality problems are non-fatal warnings that are
recorded in the audit report.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import (
    AuditInputMeta,
    Dialog,
    DialogTurn,
    InputValidationError,
    Memory,
    ValidationIssue,
)
from .timeutil import ANOMALY_INVALID, parse_datetime


@dataclass
class LoadedInputs:
    dialog: Dialog
    memories: list[Memory]
    warnings: list[ValidationIssue]
    meta: AuditInputMeta


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: str | Path, kind: str) -> Any:
    p = Path(path)
    if not p.exists():
        raise InputValidationError(
            [ValidationIssue("error", "file_not_found", f"{kind} file not found: {p}", str(p))]
        )
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise InputValidationError(
            [
                ValidationIssue(
                    "error",
                    "invalid_json",
                    f"{kind} is not valid JSON: {exc}",
                    str(p),
                )
            ]
        ) from exc
    except OSError as exc:
        raise InputValidationError(
            [ValidationIssue("error", "io_error", f"cannot read {kind}: {exc}", str(p))]
        ) from exc


def _first(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def parse_dialog(
    obj: Any,
    *,
    source: str = "dialog.json",
    default_tz: str = "UTC",
) -> tuple[Dialog, list[ValidationIssue]]:
    """Validate and normalise a dialog object."""
    issues: list[ValidationIssue] = []
    if not isinstance(obj, dict):
        raise InputValidationError(
            [ValidationIssue("error", "dialog_root", "dialog root must be a JSON object", source)]
        )

    conversation_id = _first(obj, "conversation_id", "conversationId", "dialog_id", "session_id")
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        conversation_id = "conversation"
        issues.append(
            ValidationIssue(
                "warning",
                "missing_conversation_id",
                "conversation_id missing; using 'conversation'",
                "$.conversation_id",
            )
        )
    else:
        conversation_id = conversation_id.strip()

    query_id = _first(obj, "query_id", "queryId", "question_id", "qa_id")
    if not isinstance(query_id, str) or not query_id.strip():
        query_id = f"{conversation_id}-q1"
        issues.append(
            ValidationIssue(
                "warning",
                "missing_query_id",
                f"query_id missing; using '{query_id}'",
                "$.query_id",
            )
        )
    else:
        query_id = query_id.strip()

    question = _first(obj, "question", "query", "current_question", "user_query")
    if not isinstance(question, str) or not question.strip():
        raise InputValidationError(
            [
                ValidationIssue(
                    "error",
                    "missing_question",
                    "dialog must contain a non-empty 'question' (alias: query)",
                    "$.question",
                )
            ],
            "missing required field: question",
        )
    question = question.strip()

    time_raw = _first(
        obj,
        "time_reference",
        "reference_time",
        "current_time",
        "time_base",
        "question_time",
        "question_date",
        "time",
    )
    time_reference = parse_datetime(time_raw, default_tz)
    if time_reference is None:
        raise InputValidationError(
            [
                ValidationIssue(
                    "error",
                    "invalid_time_reference",
                    "dialog must contain a parseable time_reference "
                    "(alias: reference_time / current_time / time_base / question_time / question_date)",
                    "$.time_reference",
                )
            ],
            "missing or invalid time_reference",
        )

    raw_messages = _first(obj, "messages", "dialog", "turns", "context", "conversation")
    if raw_messages is None:
        raw_messages = []
        issues.append(
            ValidationIssue(
                "warning",
                "missing_messages",
                "dialog has no messages array; continuing with empty context",
                "$.messages",
            )
        )
    if not isinstance(raw_messages, list):
        raise InputValidationError(
            [ValidationIssue("error", "messages_type", "messages must be an array", "$.messages")]
        )

    turns: list[DialogTurn] = []
    seen_turn_ids: set[str] = set()
    for idx, raw in enumerate(raw_messages):
        path = f"$.messages[{idx}]"
        if isinstance(raw, str):
            turns.append(
                DialogTurn(
                    turn_id=f"t{idx + 1:04d}",
                    speaker="context",
                    text=raw,
                    timestamp=None,
                )
            )
            continue
        if not isinstance(raw, dict):
            raise InputValidationError(
                [ValidationIssue("error", "turn_type", "each message must be an object", path)]
            )
        turn_id = _first(raw, "turn_id", "id", "dia_id", "message_id")
        if not isinstance(turn_id, str) or not turn_id.strip():
            turn_id = f"t{idx + 1:04d}"
            issues.append(
                ValidationIssue(
                    "warning",
                    "missing_turn_id",
                    f"turn_id missing; using '{turn_id}'",
                    path,
                )
            )
        turn_id = turn_id.strip()
        if turn_id in seen_turn_ids:
            raise InputValidationError(
                [
                    ValidationIssue(
                        "error",
                        "duplicate_turn_id",
                        f"duplicate turn_id: {turn_id}",
                        path,
                    )
                ]
            )
        seen_turn_ids.add(turn_id)

        speaker = _first(raw, "speaker", "role", "author", default="unknown")
        speaker = str(speaker).strip() if speaker is not None else "unknown"
        text = _first(raw, "text", "content", "message", default="")
        if text is None:
            text = ""
        if not isinstance(text, str):
            issues.append(
                ValidationIssue(
                    "warning",
                    "turn_text_type",
                    "non-string message text converted with str()",
                    path,
                )
            )
            text = str(text)
        if not text.strip():
            issues.append(
                ValidationIssue(
                    "warning",
                    "empty_turn_text",
                    "message has empty text",
                    path,
                )
            )
        ts_raw = _first(raw, "timestamp", "created_at", "time", "date")
        ts = parse_datetime(ts_raw, default_tz) if ts_raw is not None else None
        if ts_raw is not None and ts is None:
            issues.append(
                ValidationIssue(
                    "warning",
                    "invalid_turn_timestamp",
                    f"could not parse turn timestamp {ts_raw!r}; stored as null",
                    path + ".timestamp",
                )
            )
        turns.append(DialogTurn(turn_id=turn_id, speaker=speaker, text=text, timestamp=ts))

    metadata = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    dialog = Dialog(
        conversation_id=conversation_id,
        query_id=query_id,
        question=question,
        time_reference=time_reference,
        turns=turns,
        metadata=metadata,
    )
    return dialog, issues


def _normalise_sources(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set)):
        return [str(x) for x in raw if x is not None]
    return [str(raw)]


def parse_memory(
    obj: Any,
    *,
    source: str = "memory.json",
    default_tz: str = "UTC",
    conversation_id: str | None = None,
) -> tuple[list[Memory], list[ValidationIssue]]:
    """Validate and normalise a memory collection."""
    issues: list[ValidationIssue] = []
    if isinstance(obj, list):
        items = obj
        top_conv = None
    elif isinstance(obj, dict):
        items = _first(obj, "memories", "memory", "items", "records")
        top_conv = _first(obj, "conversation_id", "conversationId", "dialog_id")
        if items is None and "memory_id" in obj:
            items = [obj]
        if items is None:
            raise InputValidationError(
                [
                    ValidationIssue(
                        "error",
                        "missing_memories",
                        "memory root must contain a 'memories' array",
                        "$.memories",
                    )
                ]
            )
        if top_conv is not None and conversation_id is not None and str(top_conv) != conversation_id:
            issues.append(
                ValidationIssue(
                    "warning",
                    "conversation_id_mismatch",
                    f"memory conversation_id {top_conv!r} != dialog {conversation_id!r}",
                    "$.conversation_id",
                )
            )
    else:
        raise InputValidationError(
            [ValidationIssue("error", "memory_root", "memory root must be an object or array", source)]
        )
    if not isinstance(items, list):
        raise InputValidationError(
            [ValidationIssue("error", "memories_type", "memories must be an array", "$.memories")]
        )

    memories: list[Memory] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(items):
        path = f"$.memories[{idx}]"
        if not isinstance(raw, dict):
            raise InputValidationError(
                [ValidationIssue("error", "memory_item_type", "each memory must be an object", path)]
            )
        memory_id = _first(raw, "memory_id", "id", "memoryId", "mid")
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise InputValidationError(
                [
                    ValidationIssue(
                        "error",
                        "missing_memory_id",
                        "memory must contain a non-empty 'memory_id' (alias: id)",
                        path,
                    )
                ]
            )
        memory_id = memory_id.strip()
        if memory_id in seen_ids:
            raise InputValidationError(
                [
                    ValidationIssue(
                        "error",
                        "duplicate_memory_id",
                        f"duplicate memory_id: {memory_id}",
                        path,
                    )
                ]
            )
        seen_ids.add(memory_id)

        text = _first(raw, "text", "content", "memory", default="")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise InputValidationError(
                [ValidationIssue("error", "memory_text_type", "memory text must be a string", path + ".text")]
            )
        if not text.strip():
            raise InputValidationError(
                [
                    ValidationIssue(
                        "error",
                        "empty_memory_text",
                        f"memory {memory_id!r} has empty text",
                        path + ".text",
                    )
                ]
            )

        ts_raw = _first(raw, "created_at", "created_time", "timestamp", "time", "date")
        created_at = parse_datetime(ts_raw, default_tz) if ts_raw is not None else None
        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        metadata = dict(metadata)
        if ts_raw is None:
            issues.append(
                ValidationIssue(
                    "warning",
                    "missing_created_at",
                    f"memory {memory_id!r} has no created_at; time score will be 0",
                    path + ".created_at",
                )
            )
        elif created_at is None:
            metadata["_time_anomaly"] = ANOMALY_INVALID
            issues.append(
                ValidationIssue(
                    "warning",
                    "invalid_created_at",
                    f"memory {memory_id!r} has unparseable created_at {ts_raw!r}; time score will be 0",
                    path + ".created_at",
                )
            )
        if not isinstance(raw.get("source_ids", raw.get("source_id", raw.get("sources"))), list):
            # source_ids is optional and may be a scalar; no warning for absence
            pass
        source_ids = _normalise_sources(
            _first(raw, "source_ids", "source_id", "sources", "source")
        )
        memories.append(
            Memory(
                memory_id=memory_id,
                text=text,
                created_at=created_at,
                source_ids=source_ids,
                metadata=metadata,
            )
        )
    return memories, issues


def load_dialog_file(path: str | Path, *, default_tz: str = "UTC") -> tuple[Dialog, list[ValidationIssue]]:
    return parse_dialog(_read_json(path, "dialog"), source=str(path), default_tz=default_tz)


def load_memory_file(
    path: str | Path,
    *,
    default_tz: str = "UTC",
    conversation_id: str | None = None,
) -> tuple[list[Memory], list[ValidationIssue], str]:
    obj = _read_json(path, "memory")
    memories, issues = parse_memory(
        obj,
        source=str(path),
        default_tz=default_tz,
        conversation_id=conversation_id,
    )
    return memories, issues, sha256_file(path)


def load_inputs(
    dialog_path: str | Path,
    memory_path: str | Path,
    *,
    default_tz: str = "UTC",
) -> LoadedInputs:
    """Load both files, raise on fatal errors, and return warnings + metadata."""
    dialog, dialog_issues = load_dialog_file(dialog_path, default_tz=default_tz)
    try:
        memories, memory_issues, memory_sha = load_memory_file(
            memory_path, default_tz=default_tz, conversation_id=dialog.conversation_id
        )
    except InputValidationError:
        raise
    issues = dialog_issues + memory_issues
    warnings = [i for i in issues if i.level == "warning"]
    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise InputValidationError(errors)
    meta = AuditInputMeta(
        dialog_path=str(dialog_path),
        memory_path=str(memory_path),
        dialog_sha256=sha256_file(dialog_path),
        memory_sha256=memory_sha,
        memory_count=len(memories),
    )
    return LoadedInputs(dialog=dialog, memories=memories, warnings=warnings, meta=meta)
