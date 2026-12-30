"""Loaders for the three MemAudit-Lite source datasets.

Only the raw JSON files shipped under ``data/raw/`` are read; no network access
is performed.  Each loader returns plain Python objects whose structure mirrors
the source files, with parsed UTC timestamps attached where available.  The
loaders are deliberately thin: label policy and chunking live in
``labeling.py`` / ``chunking.py`` so that they can be unit-tested on synthetic
fixtures without touching the 277 MB LongMemEval file.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from .timeparse import (
    parse_lme_datetime,
    parse_locomo_datetime,
    to_iso,
)

_EVIDENCE_TOKEN_RE = re.compile(r"^D\s*:?\s*(\d+)\s*:\s*(\d+)$")
_SESSION_DATE_KEY_RE = re.compile(r"^session_(\d+)_date_time$")
_SESSION_TURNS_KEY_RE = re.compile(r"^session_(\d+)$")


# ---------------------------------------------------------------------------
# LoCoMo
# ---------------------------------------------------------------------------
def normalize_locomo_evidence(evidence: Any) -> tuple[list[str], list[str]]:
    """Normalise LoCoMo evidence ids.

    The released file contains both lists of ``"D1:3"`` strings and a handful
    of malformed strings such as ``"D8:6; D9:17"`` or ``"D:11:26"``.  We split
    on ``;``/whitespace/commas and canonicalise ``D<num>:<turn>`` tokens.  The
    return value is ``(resolved_tokens, unresolved_tokens)``; the caller keeps
    only ids that actually exist in the conversation.
    """
    tokens: list[str] = []
    if evidence is None:
        return tokens, tokens
    if isinstance(evidence, str):
        evidence = [evidence]
    for item in evidence:
        if item is None:
            continue
        for raw in re.split(r"[;,\s]+", str(item).strip()):
            if not raw:
                continue
            match = _EVIDENCE_TOKEN_RE.match(raw)
            if match:
                tokens.append(f"D{int(match.group(1))}:{int(match.group(2))}")
            else:
                tokens.append(f"?{raw}")
    valid = [t for t in tokens if not t.startswith("?")]
    unresolved = [t for t in tokens if t.startswith("?")]
    # Preserve order, drop duplicates.
    valid = list(dict.fromkeys(valid))
    return valid, unresolved


def load_locomo(path: str | Path) -> list[dict]:
    """Load ``locomo10.json``.

    Returns one record per conversation with parsed session timestamps and
    normalised QA evidence.  Sessions whose ``session_<n>`` turn list is absent
    (LoCoMo ships date keys for sessions beyond the released 20 turns in some
    conversations) are represented with an empty ``turns`` list but still keep
    their ``date_time`` so that the time reference can use the last session
    timestamp exactly as documented.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    conversations: list[dict] = []
    for index, sample in enumerate(raw):
        conv = sample.get("conversation", {})
        sample_id = str(sample.get("sample_id") or f"conv-{index}")
        session_numbers: set[int] = set()
        date_raw: dict[int, str] = {}
        for key, value in conv.items():
            match = _SESSION_DATE_KEY_RE.match(key)
            if match:
                number = int(match.group(1))
                session_numbers.add(number)
                date_raw[number] = str(value)
                continue
            match = _SESSION_TURNS_KEY_RE.match(key)
            if match and isinstance(value, list):
                session_numbers.add(int(match.group(1)))

        sessions: list[dict] = []
        all_turn_ids: set[str] = set()
        for number in sorted(session_numbers):
            raw_date = date_raw.get(number)
            dt = parse_locomo_datetime(raw_date) if raw_date is not None else None
            turns_raw = conv.get(f"session_{number}")
            turns: list[dict] = []
            if isinstance(turns_raw, list):
                for turn_index, turn in enumerate(turns_raw):
                    if not isinstance(turn, dict):
                        continue
                    dia_id = str(turn.get("dia_id") or f"D{number}:{turn_index + 1}")
                    turns.append(
                        {
                            "dia_id": dia_id,
                            "speaker": str(turn.get("speaker") or "unknown"),
                            "text": str(turn.get("text") or ""),
                            "turn_index": turn_index,
                        }
                    )
                    all_turn_ids.add(dia_id)
            sessions.append(
                {
                    "session_no": number,
                    "session_id": f"D{number}",
                    "date_time_raw": raw_date,
                    "date_time": dt,
                    "date_time_iso": to_iso(dt),
                    "turns": turns,
                }
            )

        # Time reference: last session timestamp + 1 day (documented in stats).
        last_session = None
        for session in sessions:
            if session["date_time"] is not None:
                last_session = session
        qa: list[dict] = []
        for qa_index, item in enumerate(sample.get("qa", []) or []):
            if not isinstance(item, dict):
                continue
            evidence_valid, evidence_unresolved = normalize_locomo_evidence(
                item.get("evidence")
            )
            resolved = [e for e in evidence_valid if e in all_turn_ids]
            qa.append(
                {
                    "qa_index": qa_index,
                    "question": str(item.get("question") or ""),
                    "answer": str(item.get("answer") if item.get("answer") is not None else ""),
                    "evidence_raw": item.get("evidence"),
                    "evidence": resolved,
                    "evidence_unresolved": evidence_unresolved
                    + [e for e in evidence_valid if e not in resolved],
                    "category": int(item.get("category")) if item.get("category") is not None else None,
                }
            )

        conversations.append(
            {
                "index": index,
                "sample_id": sample_id,
                "speakers": {
                    "a": conv.get("speaker_a"),
                    "b": conv.get("speaker_b"),
                },
                "sessions": sessions,
                "last_session_no": last_session["session_no"] if last_session else None,
                "last_session_time": last_session["date_time"] if last_session else None,
                "last_session_time_iso": last_session["date_time_iso"] if last_session else None,
                "qa": qa,
            }
        )
    return conversations


# ---------------------------------------------------------------------------
# LongMemEval-S
# ---------------------------------------------------------------------------
def load_longmemeval(path: str | Path) -> list[dict]:
    """Load ``longmemeval_s_cleaned.json`` once.

    The 277 MB JSON is parsed exactly once and returned as a list of records;
    callers must not re-open the file per query.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    records: list[dict] = []
    for row_index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        question_dt = parse_lme_datetime(item.get("question_date"))
        haystack_dates = list(item.get("haystack_dates") or [])
        session_dts = [parse_lme_datetime(d) for d in haystack_dates]
        records.append(
            {
                "row_index": row_index,
                "source_query_id": str(item.get("question_id") or f"row{row_index}"),
                "question_type": str(item.get("question_type") or "unknown"),
                "question": str(item.get("question") or ""),
                "answer": str(item.get("answer") if item.get("answer") is not None else ""),
                "question_date_raw": item.get("question_date"),
                "question_datetime": question_dt,
                "question_datetime_iso": to_iso(question_dt),
                "haystack_session_ids": [str(s) for s in (item.get("haystack_session_ids") or [])],
                "haystack_dates": haystack_dates,
                "session_datetimes": session_dts,
                "session_date_isos": [to_iso(d) for d in session_dts],
                "haystack_sessions": item.get("haystack_sessions") or [],
                "answer_session_ids": [str(s) for s in (item.get("answer_session_ids") or [])],
            }
        )
    return records


# ---------------------------------------------------------------------------
# PerLTQA v2
# ---------------------------------------------------------------------------
def social_relationship_items(value: Any) -> list[tuple[str, dict]]:
    """Return ``(key, relation_dict)`` pairs for PerLTQA social relationships.

    The released v2 file stores three characters' social relationships as a
    Python-repr string of the dict (a serialisation bug upstream).  We parse
    it with ``ast.literal_eval`` (safe: literals only).  Anything that still
    cannot be parsed is kept as a single opaque unit under key ``_raw``.
    """
    if isinstance(value, dict):
        return [(str(k), v if isinstance(v, dict) else {"Description": str(v)}) for k, v in value.items()]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{"):
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, dict):
                return [
                    (str(k), v if isinstance(v, dict) else {"Description": str(v)})
                    for k, v in parsed.items()
                ]
        if text:
            return [("_raw", {"Description": text})]
    return []


def flatten_perltqa_qa(qa_records: list[dict]) -> list[dict]:
    """Flatten the nested PerLTQA QA structure into one record per question.

    Each returned record carries ``character_index``, ``character``,
    ``memory_type`` (``profile`` / ``social_relationship`` / ``events`` /
    ``dialogues``), ``ref_key`` (the parent key when the file nests questions
    under one, e.g. ``"4_0_0"``), ``qa_index`` (position within the memory
    type for that character), ``question``, ``answer``, ``reference_memory``
    and ``memory_anchors``.
    """
    out: list[dict] = []
    for character_index, entry in enumerate(qa_records):
        if not isinstance(entry, dict) or not entry:
            continue
        character = next(iter(entry))
        payload = entry[character]
        if not isinstance(payload, dict):
            continue
        for memory_type in ("profile", "social_relationship", "events", "dialogues"):
            items = payload.get(memory_type) or []
            qa_index = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                if "Question" in item:
                    out.append(
                        {
                            "character_index": character_index,
                            "character": character,
                            "memory_type": memory_type,
                            "ref_key": None,
                            "qa_index": qa_index,
                            **item,
                        }
                    )
                    qa_index += 1
                    continue
                for key, value in item.items():
                    if isinstance(value, dict) and "Question" in value:
                        value = [value]
                    if not isinstance(value, list):
                        continue
                    for question in value:
                        if isinstance(question, dict) and "Question" in question:
                            out.append(
                                {
                                    "character_index": character_index,
                                    "character": character,
                                    "memory_type": memory_type,
                                    "ref_key": str(key),
                                    "qa_index": qa_index,
                                    **question,
                                }
                            )
                            qa_index += 1
    return out


def load_perltqa(mem_path: str | Path, qa_path: str | Path) -> tuple[dict, list[dict]]:
    """Load PerLTQA memory and QA files (both JSON).

    The QA file is returned in its nested, original form; use
    :func:`flatten_perltqa_qa` (or ``prepare_perltqa``) to obtain flat QA
    records.
    """
    with Path(mem_path).open("r", encoding="utf-8") as fh:
        memory = json.load(fh)
    with Path(qa_path).open("r", encoding="utf-8") as fh:
        qa_raw = json.load(fh)
    return memory, qa_raw
