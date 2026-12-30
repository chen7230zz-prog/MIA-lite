"""Reproducible benchmark builder for MemAudit-Lite (docs/02 Section 4).

The builder reads the raw datasets once, selects the 200 evaluation queries
(100 LongMemEval-S + 50 LoCoMo + 50 PerLTQA v2), chunks every candidate pool,
assigns evidence-grounded silver labels, constructs the 20-candidate primary
subset, and writes all artefacts under ``data/``.

All random choices are derived from ``seed`` with domain-separated RNGs
(``random.Random("mia-lite:<seed>:<stage>:<id>")``), so a rebuild on the same
raw files is byte-identical.  No wall-clock timestamps are written into the
data artefacts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

from ..token_count import TokenCounter
from .chunking import chunk_plain_text, chunk_turns, parse_speaker_line
from .labeling import (
    BM25_B,
    BM25_K1,
    BM25_TOP_K,
    LABEL_POLICY,
    LABEL_REASON_DEFINITIONS,
    MAX_PRIMARY,
    MAX_REL1,
    build_primary,
    label_locomo,
    label_longmemeval,
    label_perltqa,
)
from .loaders import (
    flatten_perltqa_qa,
    load_locomo,
    load_longmemeval,
    load_perltqa,
    social_relationship_items,
)
from .timeparse import (
    add_days,
    parse_perltqa_datetime,
    parse_perltqa_dialogue_timestamp,
    to_iso,
)

DEFAULT_SEED = 20261229
DATASET_VERSION = {
    "longmemeval": "longmemeval_s_cleaned",
    "locomo": "locomo10",
    "perltqa": "perltqa_en_v2",
}
LME_QUOTAS = {
    "temporal-reasoning": 27,
    "multi-session": 27,
    "knowledge-update": 15,
    "single-session-user": 14,
    "single-session-assistant": 11,
    "single-session-preference": 6,
}
PERLTQA_TYPE_ORDER = ["profile", "social_relationship", "events", "dialogues"]
PERLTQA_QUOTAS = {
    "profile": 12,
    "social_relationship": 9,
    "events": 17,
    "dialogues": 12,
}
PERLTQA_MAX_PER_CHARACTER = 2
LOCOMO_PER_CONVERSATION = 5
FALLBACK_TARGETS = (48, 36, 32)
MIN_POOL_SIZE = 200
RAW_FILES = {
    "longmemeval": ["longmemeval_s_cleaned.json"],
    "locomo": ["locomo10.json"],
    "perltqa": ["perltmem_en_v2.json", "perltqa_en_v2.json"],
}
UNUSED_RAW_FILES = ["longmemeval_oracle.json", "perltqa_en.json", "perltqa_zh.json"]

DATASET_META = {
    "longmemeval": {
        "name": "LongMemEval-S (cleaned)",
        "version": "longmemeval_s_cleaned (Hugging Face commit 98d7416c24c778c2fee6e6f3006e7a073259d48f, last modified 2025-09-19)",
        "homepage": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned",
        "code_repo": "https://github.com/xiaowu0162/LongMemEval (MIT; commit main as of 2026-12-29)",
        "license": "MIT",
        "license_verified": True,
        "license_evidence": (
            "Hugging Face dataset card metadata `license: mit` (retrieved via hf-mirror on 2026-12-29; "
            "saved as data/manifests/license_evidence/longmemeval_HF_metadata.json and "
            "longmemeval_HF_README.md); code repository LICENSE is MIT "
            "(data/manifests/license_evidence/longmemeval_LICENSE.txt)."
        ),
        "license_url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned",
        "citation": "Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2024/2025). LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. ICLR 2025. arXiv:2410.10813.",
        "subset_used": "100 of 500 questions stratified by question_type (exact quotas); longmemeval_oracle.json unused (fallback only)",
    },
    "locomo": {
        "name": "LoCoMo",
        "version": "locomo10.json (ACL 2024 release; repo commit 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376, 2024-08-13)",
        "homepage": "https://github.com/snap-research/locomo",
        "code_repo": "https://github.com/snap-research/locomo",
        "license": "CC BY-NC 4.0",
        "license_verified": True,
        "license_evidence": (
            "Repository LICENSE.txt is the Creative Commons Attribution-NonCommercial 4.0 "
            "International text (saved as data/manifests/license_evidence/locomo_LICENSE.txt). "
            "GitHub API reports SPDX 'NOASSERTION' because the file is not named LICENSE, but the "
            "license text itself is CC BY-NC 4.0."
        ),
        "license_url": "https://github.com/snap-research/locomo/blob/main/LICENSE.txt",
        "citation": "Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL 2024.",
        "subset_used": "10 conversations; 5 QA per conversation from categories 1-4 with at least one resolvable evidence turn (category 5 adversarial excluded); 50 queries",
    },
    "perltqa": {
        "name": "PerLTQA v2",
        "version": "PerLTQA v2 (perltmem_en_v2.json + perltqa_en_v2.json; repo commit 8d9e19868e239740ef701e603ec205cd581f221b, 2025-12-22 update)",
        "homepage": "https://github.com/Elvin-Yiming-Du/PerLTQA",
        "code_repo": "https://github.com/Elvin-Yiming-Du/PerLTQA",
        "license": "CC BY-NC 4.0",
        "license_verified": True,
        "license_evidence": (
            "Repository LICENSE.txt and README both state CC BY-NC 4.0 (saved as "
            "data/manifests/license_evidence/perltqa_LICENSE.txt)."
        ),
        "license_url": "https://github.com/Elvin-Yiming-Du/PerLTQA/blob/main/LICENSE.txt",
        "citation": "Du, Y., Wang, H., Zhao, Z., Liang, B., Wang, B., Zhong, W., Wang, Z., & Wong, K.-F. (2024). PerLTQA: A Personal Long-Term Memory Dataset for Memory Classification, Retrieval, and Fusion in Question Answering. SIGHAN-10, ACL 2024, pp. 152-164.",
        "subset_used": "50 QA across usable characters (max 2 per character) stratified profile 12 / social_relationship 9 / events 17 / dialogues 12; one of 32 QA characters ('dragon beautiful') has no memory record; QA with unresolvable Reference Memory excluded",
    },
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class BuildConfig:
    seed: int = DEFAULT_SEED
    target_tokens: int = 64
    fallback_targets: tuple[int, ...] = FALLBACK_TARGETS
    min_pool_size: int = MIN_POOL_SIZE
    lme_quotas: dict[str, int] = field(default_factory=lambda: dict(LME_QUOTAS))
    locomo_per_conversation: int = LOCOMO_PER_CONVERSATION
    perltqa_quotas: dict[str, int] = field(default_factory=lambda: dict(PERLTQA_QUOTAS))
    perltqa_max_per_character: int = PERLTQA_MAX_PER_CHARACTER
    max_primary: int = MAX_PRIMARY
    max_rel1: int = MAX_REL1
    bm25_top_k: int = BM25_TOP_K
    bm25_k1: float = BM25_K1
    bm25_b: float = BM25_B


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def slugify(value: object) -> str:
    text = str(value or "").strip().lower()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "x"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_info(path: str | Path) -> dict:
    path = Path(path)
    stat = path.stat()
    return {
        "size_bytes": stat.st_size,
        "sha256": sha256_file(path),
        "modified_utc": _mtime_iso(stat.st_mtime),
    }


def _mtime_iso(value: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(value, tz=UTC).isoformat(timespec="seconds")


def _summary(values: Sequence[float]) -> dict:
    vals = list(values)
    if not vals:
        return {"min": None, "mean": None, "median": None, "max": None, "n": 0}
    return {
        "min": min(vals),
        "mean": round(statistics.mean(vals), 3),
        "median": statistics.median(vals),
        "max": max(vals),
        "n": len(vals),
    }


def make_candidate(
    memory_id: str,
    text: str,
    token_count: int,
    created_at: str | None,
    source_ids: Sequence[str],
    session_id: str | None,
    metadata: dict,
) -> dict:
    return {
        "memory_id": memory_id,
        "text": text,
        "created_at": created_at,
        "source_ids": list(source_ids),
        "session_id": session_id,
        "metadata": metadata,
        "token_count": int(token_count),
    }


def _chunk_pool(
    targets: Sequence[int],
    min_pool_size: int,
    build_fn: Callable[[int], list[dict]],
) -> tuple[list[dict], int, list[dict]]:
    """Try chunking targets in order until the pool reaches ``min_pool_size``."""
    attempts: list[dict] = []
    pool: list[dict] = []
    used = targets[0]
    for target in targets:
        pool = build_fn(target)
        attempts.append({"target_tokens": target, "pool_size": len(pool)})
        used = target
        if len(pool) >= min_pool_size:
            break
    return pool, used, attempts


# ---------------------------------------------------------------------------
# LoCoMo
# ---------------------------------------------------------------------------
def pick_locomo_eligible(conversation: dict) -> list[dict]:
    return [
        qa
        for qa in conversation["qa"]
        if qa["category"] in (1, 2, 3, 4) and qa["evidence"] and qa["question"].strip()
    ]


def build_locomo_pool(conversation: dict, counter: TokenCounter, target: int) -> list[dict]:
    candidates: list[dict] = []
    sample_id = conversation["sample_id"]
    for session in conversation["sessions"]:
        if not session["turns"]:
            continue
        turns = [
            {"speaker": t["speaker"], "text": t["text"], "turn_id": t["dia_id"]}
            for t in session["turns"]
        ]
        chunks = chunk_turns(turns, counter, target)
        num_chunks = len(chunks)
        for chunk in chunks:
            memory_id = (
                f"locomo_{sample_id}_s{session['session_no']:02d}_c{chunk.chunk_index + 1:02d}"
            )
            metadata = {
                "dataset": "locomo",
                "session_no": session["session_no"],
                "session_id": session["session_id"],
                "turn_start": chunk.turn_start,
                "turn_end": chunk.turn_end,
                "dia_ids": list(chunk.turn_ids),
                "speakers": list(chunk.speakers),
                "chunk_index": chunk.chunk_index,
                "num_chunks_in_session": num_chunks,
            }
            candidates.append(
                make_candidate(
                    memory_id=memory_id,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    created_at=session["date_time_iso"],
                    source_ids=list(chunk.turn_ids),
                    session_id=session["session_id"],
                    metadata=metadata,
                )
            )
    candidates.sort(key=lambda c: c["memory_id"])
    return candidates


def select_locomo_queries(
    conversations: Sequence[dict],
    seed: int,
    per_conversation: int,
) -> list[dict]:
    """Deterministically sample QA items per conversation.

    Returns a list of ``{"conversation": conv, "qa": qa}`` sorted by
    (conversation index, original qa index).
    """
    selected: list[dict] = []
    for conv in conversations:
        eligible = pick_locomo_eligible(conv)
        rng = random.Random(f"mia-lite:{seed}:locomo:{conv['sample_id']}")
        take = min(per_conversation, len(eligible))
        chosen = rng.sample(eligible, take) if take else []
        chosen.sort(key=lambda qa: qa["qa_index"])
        for qa in chosen:
            selected.append({"conversation": conv, "qa": qa})
    selected.sort(key=lambda item: (item["conversation"]["index"], item["qa"]["qa_index"]))
    return selected


def build_locomo_queries(
    conversations: Sequence[dict],
    counter: TokenCounter,
    config: BuildConfig,
) -> tuple[list[dict], dict]:
    """Build fully labelled LoCoMo query records (candidate pool = full pool)."""
    selected = select_locomo_queries(
        conversations, config.seed, config.locomo_per_conversation
    )
    targets = (config.target_tokens,) + tuple(t for t in config.fallback_targets if t < config.target_tokens)
    pool_cache: dict[int, dict] = {}
    queries: list[dict] = []
    deviations: list[dict] = []
    per_conversation: list[dict] = []

    for item in selected:
        conv = item["conversation"]
        qa = item["qa"]
        conv_index = conv["index"]
        if conv_index not in pool_cache:
            pool, used_target, attempts = _chunk_pool(
                targets, config.min_pool_size, lambda t: build_locomo_pool(conv, counter, t)
            )
            pool_cache[conv_index] = {
                "pool": pool,
                "target": used_target,
                "attempts": attempts,
            }
            if used_target != config.target_tokens:
                deviations.append(
                    {
                        "dataset": "locomo",
                        "scope": "conversation",
                        "id": conv["sample_id"],
                        "issue": "candidate_pool_below_min_at_default_target",
                        "detail": attempts,
                        "action": f"rechunked_with_target_{used_target}",
                    }
                )
            if len(pool) < config.min_pool_size:
                deviations.append(
                    {
                        "dataset": "locomo",
                        "scope": "conversation",
                        "id": conv["sample_id"],
                        "issue": "candidate_pool_still_below_min_after_fallback",
                        "detail": {"pool_size": len(pool), "min_pool_size": config.min_pool_size},
                        "action": "kept_with_deviation",
                    }
                )
            per_conversation.append(
                {
                    "sample_id": conv["sample_id"],
                    "pool_size": len(pool),
                    "chunk_target_tokens": used_target,
                    "attempts": attempts,
                    "time_reference": to_iso(add_days(conv["last_session_time"], 1)),
                    "last_session_no": conv["last_session_no"],
                }
            )
        cached = pool_cache[conv_index]
        labels = label_locomo(cached["pool"], qa["evidence"])
        rel2_ids = sorted(c["memory_id"] for c in labels if c["label"] == 2)
        evidence_sessions = sorted(
            {dia.split(":", 1)[0] for dia in qa["evidence"] if ":" in dia},
            key=lambda s: int(s[1:]) if s[1:].isdigit() else 0,
        )
        query = {
            "query_id": None,
            "source_query_id": f"{conv['sample_id']}:qa{qa['qa_index']:03d}",
            "dataset": "locomo",
            "dataset_version": DATASET_VERSION["locomo"],
            "question_type": f"category_{qa['category']}",
            "source_category": qa["category"],
            "question": qa["question"],
            "answer": qa["answer"],
            "time_reference": to_iso(add_days(conv["last_session_time"], 1)),
            "time_reference_source": "last_session_time+1day",
            "conversation_id": f"locomo_{conv['sample_id']}",
            "candidate_pool_size": len(labels),
            "num_candidates": len(labels),
            "chunk_target_tokens": cached["target"],
            "candidates": labels,
            "gold_evidence": {
                "session_ids": evidence_sessions,
                "turn_ids": list(qa["evidence"]),
                "memory_ids": rel2_ids,
            },
            "source": {
                "raw_file": "locomo10.json",
                "row_index": conv["index"],
                "sample_id": conv["sample_id"],
                "qa_index": qa["qa_index"],
                "category": qa["category"],
                "evidence_raw": qa["evidence_raw"],
                "evidence_unresolved": qa["evidence_unresolved"],
            },
            "label_policy": LABEL_POLICY,
            "annotation_status": "silver",
        }
        queries.append(query)

    for index, query in enumerate(queries, start=1):
        query["query_id"] = f"locomo_{index:04d}"

    meta = {
        "per_conversation": per_conversation,
        "deviations": deviations,
        "eligible_counts": {
            conv["sample_id"]: len(pick_locomo_eligible(conv)) for conv in conversations
        },
        "selected_qa_indices": {
            item["conversation"]["sample_id"]: sorted(
                x["qa"]["qa_index"]
                for x in selected
                if x["conversation"]["index"] == item["conversation"]["index"]
            )
            for item in selected
        },
    }
    return queries, meta


# ---------------------------------------------------------------------------
# LongMemEval-S
# ---------------------------------------------------------------------------
def record_has_answer_turn(record: dict) -> bool:
    for session in record["haystack_sessions"]:
        for turn in session:
            if isinstance(turn, dict) and turn.get("has_answer") is True:
                return True
    return False


def answer_session_marker_status(record: dict) -> tuple[bool, list[str]]:
    """Return ``(any_has_answer_turn, unmarked_answer_session_ids)``.

    A query is eligible for primary sampling only when *every* session in
    ``answer_session_ids`` contains at least one ``has_answer=true`` turn.
    Queries without any marker (21 in the released file) or with at least one
    answer session lacking a marker (41) are excluded from primary sampling;
    the contract's ``answer_session_fallback`` rule remains implemented for
    full-pool labelling and unit tests.
    """
    sessions_by_id: dict[str, list] = {}
    for index, session_id in enumerate(record["haystack_session_ids"]):
        if session_id not in sessions_by_id:
            sessions_by_id[session_id] = (
                record["haystack_sessions"][index]
                if index < len(record["haystack_sessions"])
                else []
            )
    any_marker = record_has_answer_turn(record)
    unmarked: list[str] = []
    for session_id in record["answer_session_ids"]:
        session = sessions_by_id.get(session_id)
        marked = session is not None and any(
            isinstance(turn, dict) and turn.get("has_answer") is True for turn in session
        )
        if not marked:
            unmarked.append(session_id)
    return any_marker, unmarked


def select_lme_records(
    records: Sequence[dict],
    quotas: dict[str, int],
    seed: int,
) -> tuple[list[dict], dict]:
    """Stratified selection of LongMemEval questions.

    Primary sampling requires every answer session to contain at least one
    ``has_answer=true`` turn.  Questions without any marker (21) or with an
    unmarked answer session (41) are excluded; the contract's
    ``answer_session_fallback`` labelling rule remains implemented for
    full-pool use and unit tests.
    """
    eligible_by_type: dict[str, list[dict]] = defaultdict(list)
    excluded_no_turn_marker = 0
    excluded_unmarked_answer_session = 0
    excluded_no_time = 0
    excluded_other_type = 0
    for record in records:
        any_marker, unmarked = answer_session_marker_status(record)
        if not any_marker:
            excluded_no_turn_marker += 1
            continue
        if unmarked:
            excluded_unmarked_answer_session += 1
            continue
        if record["question_datetime"] is None:
            excluded_no_time += 1
            continue
        if record["question_type"] not in quotas:
            excluded_other_type += 1
            continue
        eligible_by_type[record["question_type"]].append(record)

    selected: list[dict] = []
    selected_by_type: dict[str, int] = {}
    available: dict[str, int] = {}
    shortfalls: dict[str, int] = {}
    for question_type, quota in quotas.items():
        eligible = eligible_by_type.get(question_type, [])
        available[question_type] = len(eligible)
        take = min(quota, len(eligible))
        if take < quota:
            shortfalls[question_type] = quota - take
        rng = random.Random(f"mia-lite:{seed}:lme:{question_type}")
        chosen = rng.sample(eligible, take) if take else []
        chosen.sort(key=lambda r: r["row_index"])
        selected.extend(chosen)
        selected_by_type[question_type] = take
    selected.sort(key=lambda r: r["row_index"])

    meta = {
        "quotas": {k: int(v) for k, v in quotas.items()},
        "available_after_exclusions": available,
        "selected_by_type": selected_by_type,
        "selected_total": len(selected),
        "shortfalls": shortfalls,
        "n_excluded_no_turn_marker": excluded_no_turn_marker,
        "n_excluded_unmarked_answer_session": excluded_unmarked_answer_session,
        "n_excluded_total": (
            excluded_no_turn_marker
            + excluded_unmarked_answer_session
            + excluded_no_time
            + excluded_other_type
        ),
        "n_eligible": sum(available.values()),
        "n_excluded_no_question_date": excluded_no_time,
        "n_excluded_other_question_type": excluded_other_type,
        "n_total_questions": len(records),
        "eligibility_rule": (
            "every session in answer_session_ids must contain at least one has_answer=true turn; "
            "queries with no marker at all or any unmarked answer session are excluded from primary sampling"
        ),
    }
    return selected, meta


def build_lme_pool(record: dict, counter: TokenCounter, target: int) -> list[dict]:
    source_query_id = record["source_query_id"]
    candidates: list[dict] = []
    sessions = record["haystack_sessions"]
    for session_index, session in enumerate(sessions):
        session_id = (
            record["haystack_session_ids"][session_index]
            if session_index < len(record["haystack_session_ids"])
            else f"session_{session_index}"
        )
        created = (
            record["session_date_isos"][session_index]
            if session_index < len(record["session_date_isos"])
            else None
        )
        turns = []
        for turn_index, turn in enumerate(session):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "unknown")
            content = str(turn.get("content") or "")
            turns.append(
                {
                    "speaker": role,
                    "text": content,
                    "turn_id": f"{session_id}#t{turn_index:02d}",
                }
            )
        if not turns:
            continue
        chunks = chunk_turns(turns, counter, target)
        num_chunks = len(chunks)
        for chunk in chunks:
            memory_id = (
                f"lme_{source_query_id}_s{session_index + 1:03d}_c{chunk.chunk_index + 1:02d}"
            )
            metadata = {
                "dataset": "longmemeval",
                "session_id": session_id,
                "session_index": session_index,
                "turn_start": chunk.turn_start,
                "turn_end": chunk.turn_end,
                "turn_ids": list(chunk.turn_ids),
                "speakers": list(chunk.speakers),
                "chunk_index": chunk.chunk_index,
                "num_chunks_in_session": num_chunks,
            }
            candidates.append(
                make_candidate(
                    memory_id=memory_id,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    created_at=created,
                    source_ids=[session_id],
                    session_id=session_id,
                    metadata=metadata,
                )
            )
    candidates.sort(key=lambda c: c["memory_id"])
    return candidates


def _lme_answer_turn_ids(record: dict) -> list[str]:
    answer_sessions = set(record["answer_session_ids"])
    ids: list[str] = []
    for session_index, session in enumerate(record["haystack_sessions"]):
        session_id = (
            record["haystack_session_ids"][session_index]
            if session_index < len(record["haystack_session_ids"])
            else f"session_{session_index}"
        )
        if session_id not in answer_sessions:
            continue
        for turn_index, turn in enumerate(session):
            if isinstance(turn, dict) and turn.get("has_answer") is True:
                ids.append(f"{session_id}#t{turn_index:02d}")
    return ids


def build_lme_queries(
    selected_records: Sequence[dict],
    counter: TokenCounter,
    config: BuildConfig,
) -> tuple[list[dict], dict]:
    targets = (config.target_tokens,) + tuple(t for t in config.fallback_targets if t < config.target_tokens)
    queries: list[dict] = []
    deviations: list[dict] = []
    pool_sizes: dict[str, int] = {}
    target_used: dict[str, int] = {}

    for index, record in enumerate(selected_records, start=1):
        query_id = f"lme_{index:04d}"
        pool, used_target, attempts = _chunk_pool(
            targets, config.min_pool_size, lambda t: build_lme_pool(record, counter, t)
        )
        pool_sizes[query_id] = len(pool)
        target_used[query_id] = used_target
        if used_target != config.target_tokens:
            deviations.append(
                {
                    "dataset": "longmemeval",
                    "scope": "query",
                    "id": query_id,
                    "issue": "candidate_pool_below_min_at_default_target",
                    "detail": attempts,
                    "action": f"rechunked_with_target_{used_target}",
                }
            )
        if len(pool) < config.min_pool_size:
            deviations.append(
                {
                    "dataset": "longmemeval",
                    "scope": "query",
                    "id": query_id,
                    "issue": "candidate_pool_still_below_min_after_fallback",
                    "detail": {"pool_size": len(pool), "min_pool_size": config.min_pool_size},
                    "action": "kept_with_deviation",
                }
            )
        answer_turn_ids = _lme_answer_turn_ids(record)
        labels = label_longmemeval(pool, record["answer_session_ids"], answer_turn_ids)
        rel2_ids = sorted(c["memory_id"] for c in labels if c["label"] == 2)
        question_dt_iso = record["question_datetime_iso"]
        query = {
            "query_id": query_id,
            "source_query_id": record["source_query_id"],
            "dataset": "longmemeval",
            "dataset_version": DATASET_VERSION["longmemeval"],
            "question_type": record["question_type"],
            "question": record["question"],
            "answer": record["answer"],
            "time_reference": question_dt_iso,
            "time_reference_source": "question_date",
            "conversation_id": f"lme_{record['source_query_id']}",
            "candidate_pool_size": len(labels),
            "num_candidates": len(labels),
            "chunk_target_tokens": used_target,
            "candidates": labels,
            "gold_evidence": {
                "session_ids": list(record["answer_session_ids"]),
                "turn_ids": answer_turn_ids,
                "memory_ids": rel2_ids,
            },
            "source": {
                "raw_file": "longmemeval_s_cleaned.json",
                "row_index": record["row_index"],
                "question_id": record["source_query_id"],
                "question_date_raw": record["question_date_raw"],
            },
            "label_policy": LABEL_POLICY,
            "annotation_status": "silver",
        }
        queries.append(query)

    meta = {
        "pool_sizes": pool_sizes,
        "chunk_target_tokens": target_used,
        "deviations": deviations,
    }
    return queries, meta


# ---------------------------------------------------------------------------
# PerLTQA v2
# ---------------------------------------------------------------------------
def parse_reference_memory(value: Any) -> list[str]:
    """Parse the ``Reference Memory`` field into a list of parent keys."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text.replace("'", '"'))
        except Exception:
            try:
                import ast

                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
    return [text]


def perltqa_time_info(record: dict) -> dict:
    event_dts = []
    event_null = 0
    for event in (record.get("events") or {}).values():
        if not isinstance(event, dict):
            continue
        dt, _precision = parse_perltqa_datetime(event.get("Creation Time"))
        if dt is None:
            event_null += 1
        else:
            event_dts.append(dt)
    dialogue_dts = []
    dialogue_null = 0
    for dialogue in (record.get("dialogues") or {}).values():
        if not isinstance(dialogue, dict):
            continue
        for timestamp in (dialogue.get("contents") or {}):
            dt = parse_perltqa_dialogue_timestamp(timestamp)
            if dt is None:
                dialogue_null += 1
            else:
                dialogue_dts.append(dt)
    all_dts = event_dts + dialogue_dts
    max_dt = max(all_dts) if all_dts else None
    reference = add_days(max_dt, 1) if max_dt is not None else None
    return {
        "max_datetime": max_dt,
        "time_reference": reference,
        "time_reference_iso": to_iso(reference),
        "max_source": (
            "event_creation_time"
            if event_dts and max_dt == max(event_dts)
            else ("dialogue_timestamp" if dialogue_dts else None)
        ),
        "event_parsed": len(event_dts),
        "event_null": event_null,
        "dialogue_parsed": len(dialogue_dts),
        "dialogue_null": dialogue_null,
    }


def perltqa_empty_speaker_counts(memory: dict) -> dict[str, int]:
    """Count raw PerLTQA dialogue lines whose speaker field is empty (": text")."""
    counts: dict[str, int] = {}
    for character, record in memory.items():
        if not isinstance(record, dict):
            continue
        n = 0
        for dialogue in (record.get("dialogues") or {}).values():
            if not isinstance(dialogue, dict):
                continue
            for lines in (dialogue.get("contents") or {}).values():
                if not isinstance(lines, list):
                    lines = [lines]
                for line in lines:
                    if str(line).lstrip().startswith(":"):
                        n += 1
        if n:
            counts[character] = n
    return counts


def build_perltqa_units(
    character: str, record: dict, counter: TokenCounter, target: int
) -> list[dict]:
    """Build all candidate memory units for one PerLTQA character."""
    slug = slugify(character)
    candidates: list[dict] = []

    profile = record.get("profile") or {}
    for field_index, (field, value) in enumerate(profile.items()):
        text = f"{field}: {value}"
        memory_id = f"perltqa_{slug}_pf_{slugify(field)}"
        metadata = {
            "dataset": "perltqa",
            "unit_type": "profile",
            "field": str(field),
            "field_index": field_index,
        }
        candidates.append(
            make_candidate(
                memory_id=memory_id,
                text=text,
                token_count=counter.count(text),
                created_at=None,
                source_ids=[f"profile:{field}"],
                session_id=None,
                metadata=metadata,
            )
        )

    for social_index, (key, relation) in enumerate(
        social_relationship_items(record.get("social_relationship"))
    ):
        supporting = str(relation.get("Supporting Characters") or "").strip()
        description = str(relation.get("Description") or "").strip()
        relationship = str(relation.get("Relationship") or "").strip()
        head = supporting + (f" ({relationship})" if relationship else "")
        if head and description:
            text = f"{head}: {description}"
        else:
            text = head or description
        if not text:
            continue
        memory_id = f"perltqa_{slug}_sr_{slugify(key)}"
        metadata = {
            "dataset": "perltqa",
            "unit_type": "social",
            "social_key": key,
            "social_index": social_index,
            "supporting_character": supporting,
            "relationship": relationship,
        }
        candidates.append(
            make_candidate(
                memory_id=memory_id,
                text=text,
                token_count=counter.count(text),
                created_at=None,
                source_ids=[f"social:{key}"],
                session_id=None,
                metadata=metadata,
            )
        )

    events = record.get("events") or {}
    for event_index, (event_id, event) in enumerate(events.items()):
        if not isinstance(event, dict):
            continue
        raw_creation = event.get("Creation Time")
        dt, precision = parse_perltqa_datetime(raw_creation)
        created_at = to_iso(dt)
        content = str(event.get("content") or "")
        chunks = chunk_plain_text(content, counter, target) if content.strip() else []
        for chunk_index, (text, token_count) in enumerate(chunks):
            memory_id = f"perltqa_{slug}_ev_{slugify(event_id)}_c{chunk_index + 1:02d}"
            metadata = {
                "dataset": "perltqa",
                "unit_type": "event_content",
                "event_id": str(event_id),
                "event_index": event_index,
                "chunk_index": chunk_index,
                "num_chunks": len(chunks),
                "creation_time_raw": raw_creation,
                "creation_time_precision": precision,
                "theme": event.get("Theme"),
                "characters": event.get("Characters"),
            }
            candidates.append(
                make_candidate(
                    memory_id=memory_id,
                    text=text,
                    token_count=token_count,
                    created_at=created_at,
                    source_ids=[f"event:{event_id}"],
                    session_id=None,
                    metadata=metadata,
                )
            )
        summary = str(event.get("summary") or "").strip()
        if summary:
            memory_id = f"perltqa_{slug}_ev_{slugify(event_id)}_sum"
            metadata = {
                "dataset": "perltqa",
                "unit_type": "event_summary",
                "event_id": str(event_id),
                "event_index": event_index,
                "creation_time_raw": raw_creation,
                "creation_time_precision": precision,
                "theme": event.get("Theme"),
                "characters": event.get("Characters"),
            }
            candidates.append(
                make_candidate(
                    memory_id=memory_id,
                    text=summary,
                    token_count=counter.count(summary),
                    created_at=created_at,
                    source_ids=[f"event:{event_id}"],
                    session_id=None,
                    metadata=metadata,
                )
            )

    dialogues = record.get("dialogues") or {}
    for dialogue_index, (dialogue_id, dialogue) in enumerate(dialogues.items()):
        if not isinstance(dialogue, dict):
            continue
        parent = dialogue.get("events")
        if isinstance(parent, (list, tuple)):
            parent = str(parent[0]) if parent else ""
        parent = str(parent or "")
        chunk_no = 0
        for timestamp_raw, turn_lines in (dialogue.get("contents") or {}).items():
            if not isinstance(turn_lines, list):
                turn_lines = [turn_lines]
            dt = parse_perltqa_dialogue_timestamp(timestamp_raw)
            timestamp_iso = to_iso(dt)
            turns = []
            for turn_index, line in enumerate(turn_lines):
                speaker, text = parse_speaker_line(str(line))
                turns.append(
                    {
                        "speaker": speaker,
                        "text": text,
                        "turn_id": f"{dialogue_id}:{timestamp_raw}:t{turn_index:02d}",
                    }
                )
            chunks = chunk_turns(turns, counter, target)
            for chunk in chunks:
                chunk_no += 1
                memory_id = (
                    f"perltqa_{slug}_dl_{slugify(dialogue_id)}_c{chunk_no:02d}"
                )
                metadata = {
                    "dataset": "perltqa",
                    "unit_type": "dialogue",
                    "dialogue_id": str(dialogue_id),
                    "dialogue_index": dialogue_index,
                    "event_id": parent,
                    "chunk_index": chunk_no - 1,
                    "timestamp_raw": timestamp_raw,
                    "timestamp_iso": timestamp_iso,
                    "turn_start": chunk.turn_start,
                    "turn_end": chunk.turn_end,
                    "turn_ids": list(chunk.turn_ids),
                    "speakers": list(chunk.speakers),
                }
                candidates.append(
                    make_candidate(
                        memory_id=memory_id,
                        text=chunk.text,
                        token_count=chunk.token_count,
                        created_at=timestamp_iso,
                        source_ids=[f"dialogue:{dialogue_id}"],
                        session_id=None,
                        metadata=metadata,
                    )
                )

    candidates.sort(key=lambda c: c["memory_id"])
    return candidates


def resolve_perltqa_evidence(record: dict, qa: dict) -> tuple[dict | None, list[str]]:
    """Map a QA item's Reference Memory to an evidence descriptor.

    Returns ``(evidence_or_None, unresolved_reference_keys)``.
    """
    memory_type = qa["memory_type"]
    references = parse_reference_memory(qa.get("Reference Memory"))
    if not references and qa.get("ref_key"):
        references = [str(qa["ref_key"])]

    if memory_type == "profile":
        profile = record.get("profile") or {}
        fields = [key for key in references if key in profile]
        if not fields:
            return None, references
        return {"memory_type": "profile", "profile_fields": fields}, [
            key for key in references if key not in fields
        ]

    if memory_type == "social_relationship":
        social = {key for key, _ in social_relationship_items(record.get("social_relationship"))}
        keys = [key for key in references if key in social]
        if not keys:
            return None, references
        return {"memory_type": "social_relationship", "social_keys": keys}, [
            key for key in references if key not in keys
        ]

    if memory_type == "events":
        events = record.get("events") or {}
        keys = [key for key in references if key in events]
        if not keys:
            return None, references
        return {"memory_type": "events", "event_ids": keys}, [
            key for key in references if key not in keys
        ]

    if memory_type == "dialogues":
        dialogues = record.get("dialogues") or {}
        keys = [key for key in references if key in dialogues]
        if not keys:
            return None, references
        same_event_ids: set[str] = set()
        for key in keys:
            parent = dialogues[key].get("events")
            if isinstance(parent, (list, tuple)):
                parent = parent[0] if parent else ""
            if parent:
                same_event_ids.add(str(parent))
        return {
            "memory_type": "dialogues",
            "dialogue_ids": keys,
            "same_event_ids": sorted(same_event_ids),
        }, [key for key in references if key not in keys]

    return None, references


def prepare_perltqa(
    memory: dict,
    qa_records: Sequence[dict],
    counter: TokenCounter,
    config: BuildConfig,
) -> tuple[list[dict], dict]:
    """Build per-character candidate pools and resolve eligible QA items."""
    merged_qa = flatten_perltqa_qa(qa_records)
    qa_characters: list[str] = []
    for item in merged_qa:
        if item["character"] not in qa_characters:
            qa_characters.append(item["character"])

    targets = (config.target_tokens,) + tuple(t for t in config.fallback_targets if t < config.target_tokens)
    char_infos: list[dict] = []
    deviations: list[dict] = []
    excluded: list[dict] = []

    for character in qa_characters:
        qa_items = [item for item in merged_qa if item["character"] == character]
        if character not in memory:
            excluded.append(
                {
                    "character": character,
                    "reason": "no_memory_record_in_perltmem_en_v2",
                    "pool_size": 0,
                }
            )
            char_infos.append(
                {
                    "character": character,
                    "usable": False,
                    "excluded_reason": "no_memory_record_in_perltmem_en_v2",
                    "pool_size": 0,
                    "qa_items": qa_items,
                }
            )
            continue
        record = memory[character]
        time_info = perltqa_time_info(record)
        pool, used_target, attempts = _chunk_pool(
            targets,
            config.min_pool_size,
            lambda t: build_perltqa_units(character, record, counter, t),
        )
        pool_size = len(pool)
        excluded_reason = None
        if time_info["time_reference"] is None:
            excluded_reason = "no_parseable_event_or_dialogue_time"
        elif pool_size < config.min_pool_size:
            excluded_reason = "candidate_pool_below_min_after_fallback"
        if used_target != config.target_tokens:
            deviations.append(
                {
                    "dataset": "perltqa",
                    "scope": "character",
                    "id": character,
                    "issue": "candidate_pool_below_min_at_default_target",
                    "detail": attempts,
                    "action": f"rechunked_with_target_{used_target}",
                }
            )
        if excluded_reason:
            excluded.append(
                {
                    "character": character,
                    "reason": excluded_reason,
                    "pool_size": pool_size,
                    "chunk_target_tokens": used_target,
                    "attempts": attempts,
                }
            )
        char_infos.append(
            {
                "character": character,
                "character_index": qa_items[0]["character_index"] if qa_items else None,
                "usable": excluded_reason is None,
                "excluded_reason": excluded_reason,
                "pool": pool,
                "pool_size": pool_size,
                "chunk_target_tokens": used_target,
                "attempts": attempts,
                "time_info": time_info,
                "time_reference": time_info["time_reference_iso"],
                "qa_items": qa_items,
            }
        )

    # Resolve QA -> evidence for usable characters.
    eligible_by_character: dict[str, dict[str, list[dict]]] = {}
    unresolved_by_type: Counter[str] = Counter()
    resolved_by_type: Counter[str] = Counter()
    partial_reference_count = 0
    for info in char_infos:
        if not info.get("usable"):
            continue
        character = info["character"]
        record = memory[character]
        eligible: dict[str, list[dict]] = {t: [] for t in PERLTQA_TYPE_ORDER}
        for item in info["qa_items"]:
            memory_type = item["memory_type"]
            if memory_type not in eligible:
                continue
            evidence, unresolved = resolve_perltqa_evidence(record, item)
            if evidence is None:
                unresolved_by_type[memory_type] += 1
                continue
            if unresolved:
                partial_reference_count += 1
            eligible[memory_type].append({"qa": item, "evidence": evidence})
            resolved_by_type[memory_type] += 1
        info["eligible_by_type"] = eligible
        eligible_by_character[character] = eligible

    # Characters that are usable but have no eligible QA at all are also excluded.
    for info in char_infos:
        if info.get("usable") and not any(info["eligible_by_type"].values()):
            info["usable"] = False
            info["excluded_reason"] = "no_resolvable_qa"
            excluded.append(
                {
                    "character": info["character"],
                    "reason": "no_resolvable_qa",
                    "pool_size": info["pool_size"],
                }
            )

    meta = {
        "qa_characters": qa_characters,
        "memory_characters_in_mem": len(memory),
        "qa_characters_missing_memory": [
            item["character"] for item in excluded if item["reason"].startswith("no_memory_record")
        ],
        "resolved_qa_by_type": dict(resolved_by_type),
        "unresolved_qa_by_type": dict(unresolved_by_type),
        "partial_reference_resolved_count": partial_reference_count,
        "excluded_characters": excluded,
        "character_pool_sizes": {
            info["character"]: info["pool_size"]
            for info in char_infos
            if info.get("pool_size") is not None
        },
        "character_time_references": {
            info["character"]: info.get("time_reference")
            for info in char_infos
            if info.get("time_reference") is not None
        },
        "character_chunk_targets": {
            info["character"]: info.get("chunk_target_tokens")
            for info in char_infos
            if info.get("chunk_target_tokens") is not None
        },
        "character_attempts": {
            info["character"]: info.get("attempts")
            for info in char_infos
            if info.get("attempts") is not None
        },
        "time_null_counts": {
            info["character"]: {
                "event_null": info["time_info"]["event_null"],
                "dialogue_null": info["time_info"]["dialogue_null"],
            }
            for info in char_infos
            if info.get("time_info") is not None
        },
        "deviations": deviations,
        "char_infos": {info["character"]: info for info in char_infos},
    }
    return char_infos, meta


def select_perltqa_queries(
    char_infos: Sequence[dict],
    quotas: dict[str, int],
    max_per_character: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """Select PerLTQA QA with exact type quotas and at most 2 per character."""
    usable = [info for info in char_infos if info.get("usable")]
    usable_by_name = {info["character"]: info for info in usable}
    characters = [info["character"] for info in usable]
    rng = random.Random(f"mia-lite:{seed}:perltqa")
    remaining = {t: int(quotas.get(t, 0)) for t in PERLTQA_TYPE_ORDER}
    counts = {character: 0 for character in characters}
    used: set[tuple[str, str, int]] = set()
    selected: list[dict] = []

    def unused_items(character: str, memory_type: str) -> list[dict]:
        items = usable_by_name[character]["eligible_by_type"].get(memory_type, [])
        return [
            item
            for item in items
            if (character, memory_type, item["qa"]["qa_index"]) not in used
        ]

    def add(character: str, memory_type: str, item: dict) -> None:
        selected.append(
            {
                "character": character,
                "memory_type": memory_type,
                "qa": item["qa"],
                "evidence": item["evidence"],
            }
        )
        used.add((character, memory_type, item["qa"]["qa_index"]))
        counts[character] += 1
        remaining[memory_type] -= 1

    # Phase A: cover as many distinct characters as possible (one query each).
    order = list(characters)
    rng.shuffle(order)
    for character in order:
        if sum(remaining.values()) <= 0:
            break
        types = [
            t
            for t in PERLTQA_TYPE_ORDER
            if remaining.get(t, 0) > 0 and unused_items(character, t)
        ]
        if not types:
            continue
        memory_type = max(
            types, key=lambda t: (remaining[t], -PERLTQA_TYPE_ORDER.index(t))
        )
        item = rng.choice(unused_items(character, memory_type))
        add(character, memory_type, item)

    # Phase B: fill remaining type quotas, preferring uncovered characters and
    # characters that do not yet have a query of this type.
    while sum(remaining.values()) > 0:
        progressed = False
        for memory_type in PERLTQA_TYPE_ORDER:
            if remaining.get(memory_type, 0) <= 0:
                continue
            chosen: str | None = None
            for type_unused_only in (True, False):
                base = [
                    c
                    for c in characters
                    if counts[c] < max_per_character
                    and unused_items(c, memory_type)
                    and (
                        not type_unused_only
                        or not any(
                            key[0] == c and key[1] == memory_type for key in used
                        )
                    )
                ]
                for target_count in (0, 1):
                    pool = [c for c in base if counts[c] == target_count]
                    if pool:
                        rng.shuffle(pool)
                        chosen = pool[0]
                        break
                if chosen is not None:
                    break
            if chosen is None:
                continue
            item = rng.choice(unused_items(chosen, memory_type))
            add(chosen, memory_type, item)
            progressed = True
        if not progressed:
            break

    type_order_index = {t: i for i, t in enumerate(PERLTQA_TYPE_ORDER)}
    selected.sort(
        key=lambda s: (
            usable_by_name[s["character"]].get("character_index") or 0,
            type_order_index[s["memory_type"]],
            s["qa"]["qa_index"],
        )
    )

    by_type = Counter(s["memory_type"] for s in selected)
    per_character = Counter(s["character"] for s in selected)
    covered = [c for c in characters if per_character.get(c, 0) > 0]
    meta = {
        "quotas": {t: int(quotas.get(t, 0)) for t in PERLTQA_TYPE_ORDER},
        "selected_by_type": {t: int(by_type.get(t, 0)) for t in PERLTQA_TYPE_ORDER},
        "selected_total": len(selected),
        "unfilled": {t: int(v) for t, v in remaining.items() if v > 0},
        "max_per_character": max_per_character,
        "usable_characters": len(characters),
        "covered_characters": len(covered),
        "character_coverage": covered,
        "selected_per_character": {c: int(per_character.get(c, 0)) for c in characters},
        "uncovered_characters": [c for c in characters if per_character.get(c, 0) == 0],
    }
    return selected, meta


def build_perltqa_queries(
    char_infos: Sequence[dict],
    memory: dict,
    config: BuildConfig,
) -> tuple[list[dict], dict]:
    selected, selection_meta = select_perltqa_queries(
        char_infos, config.perltqa_quotas, config.perltqa_max_per_character, config.seed
    )
    by_name = {info["character"]: info for info in char_infos}
    queries: list[dict] = []
    for index, item in enumerate(selected, start=1):
        character = item["character"]
        info = by_name[character]
        qa = item["qa"]
        evidence = item["evidence"]
        labels = label_perltqa(info["pool"], evidence)
        rel2_ids = sorted(c["memory_id"] for c in labels if c["label"] == 2)
        gold = {
            "session_ids": [],
            "turn_ids": [],
            "memory_ids": rel2_ids,
            "profile_fields": list(evidence.get("profile_fields") or []),
            "social_keys": list(evidence.get("social_keys") or []),
            "event_ids": list(evidence.get("event_ids") or []),
            "dialogue_ids": list(evidence.get("dialogue_ids") or []),
            "same_event_ids": list(evidence.get("same_event_ids") or []),
        }
        query = {
            "query_id": f"perltqa_{index:04d}",
            "source_query_id": f"{character}:{qa['memory_type']}:{qa['qa_index']:03d}",
            "dataset": "perltqa",
            "dataset_version": DATASET_VERSION["perltqa"],
            "question_type": qa["memory_type"],
            "question": str(qa.get("Question") or ""),
            "answer": str(qa.get("Answer") if qa.get("Answer") is not None else ""),
            "time_reference": info["time_reference"],
            "time_reference_source": "max_parseable_event_or_dialogue_time+1day",
            "conversation_id": f"perltqa_{character}",
            "candidate_pool_size": len(labels),
            "num_candidates": len(labels),
            "chunk_target_tokens": info["chunk_target_tokens"],
            "candidates": labels,
            "gold_evidence": gold,
            "source": {
                "raw_file": "perltqa_en_v2.json",
                "memory_file": "perltmem_en_v2.json",
                "row_index": info.get("character_index"),
                "character": character,
                "memory_type": qa["memory_type"],
                "qa_index": qa["qa_index"],
                "ref_key": qa.get("ref_key"),
                "reference_memory_raw": qa.get("Reference Memory"),
            },
            "label_policy": LABEL_POLICY,
            "annotation_status": "silver",
        }
        queries.append(query)

    meta = {
        "selection": selection_meta,
        "deviations": [],
    }
    return queries, meta


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def _jsonl(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _candidate_source(dataset: str, query: dict) -> dict:
    source = query.get("source", {})
    return {
        "dataset": dataset,
        "raw_file": source.get("raw_file"),
        "conversation_id": query.get("conversation_id"),
    }


def queue_rng(seed: int, query_id: str) -> random.Random:
    """Domain-separated RNG for the blind annotation queue order."""
    return random.Random(f"mia-lite:{seed}:queue:{query_id}")


def build_queue_record(query: dict, primary_candidates: Sequence[dict], seed: int) -> dict:
    """Blind annotation queue record: no labels, evidence ids or answer.

    Candidate order is shuffled with a fixed seed so that the selection recipe
    order (and therefore label grouping) is not exposed.  ``memory_id`` is kept
    as required for joining with the adjudication sheet; annotators are told
    in docs/03 that id structure is not evidence.
    """
    rng = queue_rng(seed, query["query_id"])
    shuffled = list(primary_candidates)
    rng.shuffle(shuffled)
    candidates = []
    for position, candidate in enumerate(shuffled):
        candidates.append(
            {
                "position": position + 1,
                "candidate_id": candidate["memory_id"],
                "memory_id": candidate["memory_id"],
                "text": candidate["text"],
                "created_at": candidate["created_at"],
                "token_count": candidate["token_count"],
                "source": _candidate_source(query["dataset"], query),
            }
        )
    return {
        "query_id": query["query_id"],
        "dataset": query["dataset"],
        "question_type": query["question_type"],
        "question": query["question"],
        "time_reference": query["time_reference"],
        "conversation_id": query["conversation_id"],
        "candidate_count": len(candidates),
        "candidates": candidates,
        "blind": True,
        "annotation_status": "unlabeled",
        "instructions": "docs/03_标注手册.md",
        "note": "Candidate order is shuffled with a fixed seed; no silver labels, evidence ids or answers are included.",
    }


class BenchmarkWriter:
    """Streams the four per-query artefacts and accumulates statistics."""

    def __init__(self, processed_dir: Path, labels_dir: Path, seed: int, config: BuildConfig):
        self.processed_dir = processed_dir
        self.labels_dir = labels_dir
        self.seed = seed
        self.config = config
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.primary_fh = (processed_dir / "benchmark_primary.jsonl").open("w", encoding="utf-8", newline="\n")
        self.full_fh = (processed_dir / "benchmark_full.jsonl").open("w", encoding="utf-8", newline="\n")
        self.queue_fh = (labels_dir / "annotation_queue.jsonl").open("w", encoding="utf-8", newline="\n")
        self.silver_fh = (labels_dir / "silver_labels.csv").open("w", encoding="utf-8", newline="")
        self.template_fh = (labels_dir / "annotation_template.csv").open("w", encoding="utf-8", newline="")
        self.silver_writer = csv.DictWriter(
            self.silver_fh,
            fieldnames=[
                "query_id",
                "candidate_id",
                "text",
                "created_at",
                "silver_label",
                "label_reason",
                "dataset",
                "question_type",
                "in_primary",
            ],
        )
        self.silver_writer.writeheader()
        self.template_writer = csv.DictWriter(
            self.template_fh,
            fieldnames=[
                "query_id",
                "candidate_id",
                "text",
                "annotator_a",
                "annotator_b",
                "adjudicated",
                "reason",
            ],
        )
        self.template_writer.writeheader()
        self.stats: dict[str, Any] = {
            "per_query": [],
            "datasets": defaultdict(
                lambda: {
                    "pool_sizes": [],
                    "primary_labels": Counter(),
                    "full_labels": Counter(),
                    "primary_reasons": Counter(),
                    "full_reasons": Counter(),
                    "types": Counter(),
                    "rel2_total": [],
                    "rel1_total": [],
                    "rel2_selected": [],
                    "rel1_selected": [],
                    "bm25_selected": [],
                    "random_fill_selected": [],
                    "fallback_fill_selected": [],
                    "bm25_zero_score_queries": [],
                    "rel2_truncated_queries": [],
                    "all_rel2_queries": [],
                    "fallback_queries": [],
                    "chunk_targets": Counter(),
                    "unknown_speaker_primary_queries": [],
                    "unknown_speaker_primary_candidates": 0,
                    "unknown_speaker_full_queries": [],
                    "unknown_speaker_full_candidates": 0,
                    "unknown_prefix_primary_candidates": 0,
                    "unknown_prefix_primary_queries": [],
                    "unknown_prefix_full_candidates": 0,
                    "unknown_prefix_full_queries": [],
                }
            ),
        }

    def write_query(self, query: dict) -> None:
        dataset = query["dataset"]
        full_candidates = query["candidates"]
        primary_candidates, selection_meta = build_primary(
            full_candidates,
            query["question"],
            query["query_id"],
            self.seed,
            max_primary=self.config.max_primary,
            max_rel1=self.config.max_rel1,
            bm25_top_k=self.config.bm25_top_k,
            bm25_k1=self.config.bm25_k1,
            bm25_b=self.config.bm25_b,
        )

        full_row = dict(query)
        full_row["candidates"] = full_candidates
        full_row["num_candidates"] = len(full_candidates)
        self.full_fh.write(_jsonl(full_row) + "\n")

        primary_row = dict(query)
        primary_row["candidates"] = primary_candidates
        primary_row["num_candidates"] = len(primary_candidates)
        primary_row["selection"] = selection_meta
        self.primary_fh.write(_jsonl(primary_row) + "\n")

        queue_record = build_queue_record(query, primary_candidates, self.seed)
        self.queue_fh.write(_jsonl(queue_record) + "\n")

        for candidate in primary_candidates:
            self.silver_writer.writerow(
                {
                    "query_id": query["query_id"],
                    "candidate_id": candidate["memory_id"],
                    "text": candidate["text"],
                    "created_at": candidate["created_at"] or "",
                    "silver_label": candidate["label"],
                    "label_reason": candidate["label_reason"],
                    "dataset": dataset,
                    "question_type": query["question_type"],
                    "in_primary": 1,
                }
            )
            self.template_writer.writerow(
                {
                    "query_id": query["query_id"],
                    "candidate_id": candidate["memory_id"],
                    "text": candidate["text"],
                    "annotator_a": "",
                    "annotator_b": "",
                    "adjudicated": "",
                    "reason": "",
                }
            )

        ds = self.stats["datasets"][dataset]
        ds["pool_sizes"].append(query["candidate_pool_size"])
        ds["types"][query["question_type"]] += 1
        ds["chunk_targets"][query["chunk_target_tokens"]] += 1
        primary_dist = Counter(c["label"] for c in primary_candidates)
        full_dist = Counter(c["label"] for c in full_candidates)
        for label in (0, 1, 2):
            ds["primary_labels"][label] += primary_dist.get(label, 0)
            ds["full_labels"][label] += full_dist.get(label, 0)
        for candidate in primary_candidates:
            ds["primary_reasons"][candidate["label_reason"]] += 1
        for candidate in full_candidates:
            ds["full_reasons"][candidate["label_reason"]] += 1
        ds["rel2_total"].append(selection_meta["rel2_total"])
        ds["rel1_total"].append(selection_meta["rel1_total"])
        ds["rel2_selected"].append(selection_meta["rel2_selected"])
        ds["rel1_selected"].append(selection_meta["rel1_selected"])
        ds["bm25_selected"].append(len(selection_meta["bm25_selected"]))
        ds["random_fill_selected"].append(selection_meta["random_fill_selected"])
        ds["fallback_fill_selected"].append(selection_meta["fallback_fill_selected"])
        if selection_meta["bm25_positive_score_selected"] < len(selection_meta["bm25_selected"]):
            ds["bm25_zero_score_queries"].append(query["query_id"])
        if selection_meta["rel2_truncated"] > 0:
            ds["rel2_truncated_queries"].append(query["query_id"])
        if primary_dist.get(2, 0) >= self.config.max_primary:
            ds["all_rel2_queries"].append(query["query_id"])
        if any(c["label_reason"] == "answer_session_fallback" for c in primary_candidates):
            ds["fallback_queries"].append(query["query_id"])
        # PerLTQA raw turns with an empty speaker field surface as "unknown: : ...".
        unknown_primary = sum(1 for c in primary_candidates if "unknown: : " in c["text"])
        if unknown_primary:
            ds["unknown_speaker_primary_queries"].append(query["query_id"])
            ds["unknown_speaker_primary_candidates"] += unknown_primary
        unknown_full = sum(1 for c in full_candidates if "unknown: : " in c["text"])
        if unknown_full:
            ds["unknown_speaker_full_queries"].append(query["query_id"])
            ds["unknown_speaker_full_candidates"] += unknown_full
        # Any line beginning "unknown: " (covers both "unknown: : text" and the
        # single-colon variant produced when a chunk starts mid-turn).
        prefix_primary = sum(
            1 for c in primary_candidates if re.search(r"(?:^|\n)unknown: ", c["text"])
        )
        if prefix_primary:
            ds["unknown_prefix_primary_queries"].append(query["query_id"])
            ds["unknown_prefix_primary_candidates"] += prefix_primary
        prefix_full = sum(
            1 for c in full_candidates if re.search(r"(?:^|\n)unknown: ", c["text"])
        )
        if prefix_full:
            ds["unknown_prefix_full_queries"].append(query["query_id"])
            ds["unknown_prefix_full_candidates"] += prefix_full
        self.stats["per_query"].append(
            {
                "query_id": query["query_id"],
                "dataset": dataset,
                "question_type": query["question_type"],
                "candidate_pool_size": query["candidate_pool_size"],
                "chunk_target_tokens": query["chunk_target_tokens"],
                "primary_rel0": primary_dist.get(0, 0),
                "primary_rel1": primary_dist.get(1, 0),
                "primary_rel2": primary_dist.get(2, 0),
                "full_rel0": full_dist.get(0, 0),
                "full_rel1": full_dist.get(1, 0),
                "full_rel2": full_dist.get(2, 0),
                "rel2_total": selection_meta["rel2_total"],
                "rel2_truncated": selection_meta["rel2_truncated"],
                "bm25_selected": len(selection_meta["bm25_selected"]),
                "bm25_positive_score_selected": selection_meta["bm25_positive_score_selected"],
                "random_fill_selected": selection_meta["random_fill_selected"],
                "fallback_fill_selected": selection_meta["fallback_fill_selected"],
            }
        )

    def close(self) -> None:
        for handle in (
            self.primary_fh,
            self.full_fh,
            self.queue_fh,
            self.silver_fh,
            self.template_fh,
        ):
            handle.close()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
LICENSE_RETRIEVAL_DATE = "2026-12-29"
SOURCE_URLS = {
    "locomo10.json": "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json",
    "longmemeval_s_cleaned.json": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json",
    "perltmem_en_v2.json": "https://raw.githubusercontent.com/Elvin-Yiming-Du/PerLTQA/8d9e19868e239740ef701e603ec205cd581f221b/Dataset/en_v2/perltmem_en_v2.json",
    "perltqa_en_v2.json": "https://raw.githubusercontent.com/Elvin-Yiming-Du/PerLTQA/8d9e19868e239740ef701e603ec205cd581f221b/Dataset/en_v2/perltqa_en_v2.json",
}
OUTPUT_FILES = [
    "data/processed/benchmark_primary.jsonl",
    "data/processed/benchmark_full.jsonl",
    "data/processed/benchmark_stats.json",
    "data/processed/composition.csv",
    "data/processed/composition.md",
    "data/labels/annotation_queue.jsonl",
    "data/labels/annotation_template.csv",
    "data/labels/silver_labels.csv",
    "data/manifests/datasets.json",
    "data/manifests/build_manifest.json",
    "data/manifests/build_notes.md",
]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _collect_raw_info(raw_dir: Path, datasets: Sequence[str]) -> dict:
    raw_info: dict[str, dict] = {}
    for dataset in datasets:
        for filename in RAW_FILES[dataset]:
            path = raw_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"required raw file not found: {path}")
            info = file_info(path)
            info["path"] = f"data/raw/{filename}"
            info["source_url"] = SOURCE_URLS.get(filename)
            info["download_date_utc"] = info["modified_utc"][:10]
            raw_info[filename] = info
    return raw_info


def _unused_raw_info(raw_dir: Path) -> list[dict]:
    out: list[dict] = []
    for filename in UNUSED_RAW_FILES:
        path = raw_dir / filename
        if not path.exists():
            continue
        info = file_info(path)
        out.append(
            {
                "path": f"data/raw/{filename}",
                "sha256": info["sha256"],
                "size_bytes": info["size_bytes"],
                "modified_utc": info["modified_utc"],
                "note": "present in data/raw but NOT used by this build (fallback/unused variant)",
            }
        )
    return out


def build_benchmark(
    root: str | Path,
    config: BuildConfig | None = None,
    datasets: Sequence[str] = ("longmemeval", "locomo", "perltqa"),
    raw_dir: str | Path | None = None,
) -> dict:
    """Build all benchmark artefacts under ``root/data`` and return stats."""
    import gc

    config = config or BuildConfig()
    root = Path(root)
    raw = Path(raw_dir) if raw_dir is not None else root / "data" / "raw"
    processed = root / "data" / "processed"
    labels_dir = root / "data" / "labels"
    manifests = root / "data" / "manifests"
    processed.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)

    raw_info = _collect_raw_info(raw, datasets)
    counter = TokenCounter("tiktoken", "cl100k_base")
    tokenizer_desc = counter.describe()

    writer = BenchmarkWriter(processed, labels_dir, config.seed, config)
    sampling: dict[str, Any] = {}
    deviations: list[dict] = []
    dataset_order = [d for d in ("longmemeval", "locomo", "perltqa") if d in datasets]

    if "longmemeval" in datasets:
        records = load_longmemeval(raw / "longmemeval_s_cleaned.json")
        selected, sel_meta = select_lme_records(records, config.lme_quotas, config.seed)
        lme_queries, lme_build_meta = build_lme_queries(selected, counter, config)
        for query in lme_queries:
            writer.write_query(query)
        deviations.extend(lme_build_meta["deviations"])
        sampling["longmemeval"] = {
            "selection": sel_meta,
            "selected_query_ids": [q["query_id"] for q in lme_queries],
            "chunk_target_tokens": dict(
                Counter(str(v) for v in lme_build_meta["chunk_target_tokens"].values())
            ),
            "excluded_from_primary": {
                "no_has_answer_turn": sel_meta["n_excluded_no_turn_marker"],
                "unmarked_answer_session": sel_meta["n_excluded_unmarked_answer_session"],
                "total": sel_meta["n_excluded_total"],
                "n_eligible": sel_meta["n_eligible"],
                "no_parseable_question_date": sel_meta["n_excluded_no_question_date"],
                "other_question_type": sel_meta["n_excluded_other_question_type"],
                "rule": sel_meta["eligibility_rule"],
            },
        }
        del records, selected, lme_queries
        gc.collect()

    if "locomo" in datasets:
        conversations = load_locomo(raw / "locomo10.json")
        locomo_queries, locomo_meta = build_locomo_queries(conversations, counter, config)
        for query in locomo_queries:
            writer.write_query(query)
        deviations.extend(locomo_meta["deviations"])
        sampling["locomo"] = {
            "per_conversation": locomo_meta["per_conversation"],
            "eligible_qa_counts": locomo_meta["eligible_counts"],
            "selected_qa_indices": locomo_meta["selected_qa_indices"],
            "selected_query_ids": [q["query_id"] for q in locomo_queries],
            "quota": {"per_conversation": config.locomo_per_conversation, "conversations": len(conversations)},
            "excluded": "category 5 (adversarial), QA without resolvable evidence, and QA with empty question",
        }
        del conversations, locomo_queries
        gc.collect()

    prep_meta: dict[str, Any] = {}
    perltqa_sel_meta: dict[str, Any] = {}
    if "perltqa" in datasets:
        memory, qa_records = load_perltqa(
            raw / "perltmem_en_v2.json", raw / "perltqa_en_v2.json"
        )
        char_infos, prep_meta = prepare_perltqa(memory, qa_records, counter, config)
        perltqa_queries, perltqa_build_meta = build_perltqa_queries(
            char_infos, memory, config
        )
        for query in perltqa_queries:
            writer.write_query(query)
        perltqa_sel_meta = perltqa_build_meta["selection"]
        deviations.extend(prep_meta["deviations"])
        empty_speaker_counts = perltqa_empty_speaker_counts(memory)
        sampling["perltqa"] = {
            "raw_empty_speaker_lines": {
                "total": int(sum(empty_speaker_counts.values())),
                "by_character": dict(sorted(empty_speaker_counts.items())),
                "note": "raw dialogue lines beginning with ': ' (empty speaker field); parse_speaker_line maps them to the literal speaker 'unknown'",
            },
            "selection": perltqa_sel_meta,
            "qa_characters": prep_meta["qa_characters"],
            "memory_characters_in_mem": prep_meta["memory_characters_in_mem"],
            "qa_characters_missing_memory": prep_meta["qa_characters_missing_memory"],
            "resolved_qa_by_type": prep_meta["resolved_qa_by_type"],
            "unresolved_qa_by_type": prep_meta["unresolved_qa_by_type"],
            "partial_reference_resolved_count": prep_meta["partial_reference_resolved_count"],
            "excluded_characters": prep_meta["excluded_characters"],
            "character_pool_sizes": prep_meta["character_pool_sizes"],
            "character_time_references": prep_meta["character_time_references"],
            "character_chunk_targets": prep_meta["character_chunk_targets"],
            "character_attempts": prep_meta["character_attempts"],
            "time_null_counts": prep_meta["time_null_counts"],
            "selected_query_ids": [q["query_id"] for q in perltqa_queries],
        }
        del memory, qa_records, char_infos, perltqa_queries
        gc.collect()

    writer.close()
    per_query = writer.stats["per_query"]
    ds_stats = writer.stats["datasets"]

    # ---- aggregate statistics ----
    present = [d for d in dataset_order if d in ds_stats]
    counts_by_dataset = {d: len(ds_stats[d]["pool_sizes"]) for d in present}
    counts_by_type = {
        d: {k: int(v) for k, v in sorted(ds_stats[d]["types"].items())} for d in present
    }
    primary_labels_by_dataset = {
        d: {str(k): int(ds_stats[d]["primary_labels"].get(k, 0)) for k in (0, 1, 2)}
        for d in present
    }
    full_labels_by_dataset = {
        d: {str(k): int(ds_stats[d]["full_labels"].get(k, 0)) for k in (0, 1, 2)}
        for d in present
    }
    primary_reasons_by_dataset = {
        d: {k: int(v) for k, v in sorted(ds_stats[d]["primary_reasons"].items())}
        for d in present
    }
    full_reasons_by_dataset = {
        d: {k: int(v) for k, v in sorted(ds_stats[d]["full_reasons"].items())}
        for d in present
    }

    def _sum_labels(by_ds: dict, present_ds: Sequence[str]) -> dict:
        return {
            str(k): int(sum(by_ds[d].get(str(k), 0) for d in present_ds))
            for k in (0, 1, 2)
        }

    primary_labels_all = _sum_labels(primary_labels_by_dataset, present)
    full_labels_all = _sum_labels(full_labels_by_dataset, present)

    # label distribution by dataset x question_type
    by_type_primary: dict[str, dict[str, dict[str, int]]] = {}
    by_type_full: dict[str, dict[str, dict[str, int]]] = {}
    for d in present:
        types = sorted(ds_stats[d]["types"])
        by_type_primary[d] = {t: {"0": 0, "1": 0, "2": 0} for t in types}
        by_type_full[d] = {t: {"0": 0, "1": 0, "2": 0} for t in types}
        for row in per_query:
            if row["dataset"] != d:
                continue
            t = row["question_type"]
            for label in (0, 1, 2):
                by_type_primary[d][t][str(label)] += row[f"primary_rel{label}"]
                by_type_full[d][t][str(label)] += row[f"full_rel{label}"]

    pool_per_dataset = {
        d: _summary(ds_stats[d]["pool_sizes"]) for d in present
    }
    all_pool_sizes = [s for d in present for s in ds_stats[d]["pool_sizes"]]
    pool_overall = _summary(all_pool_sizes)
    violations = [
        {"query_id": row["query_id"], "dataset": row["dataset"], "pool_size": row["candidate_pool_size"]}
        for row in per_query
        if row["candidate_pool_size"] < config.min_pool_size
    ]
    pool_validation = {
        "min_pool_size_required": config.min_pool_size,
        "all_queries_meet_min": len(violations) == 0,
        "n_violations": len(violations),
        "violations": violations,
        "min_observed": pool_overall["min"],
        "per_dataset": {
            d: {
                "min": pool_per_dataset[d]["min"],
                "mean": pool_per_dataset[d]["mean"],
                "median": pool_per_dataset[d]["median"],
                "max": pool_per_dataset[d]["max"],
                "queries_below_min": sum(
                    1 for s in ds_stats[d]["pool_sizes"] if s < config.min_pool_size
                ),
            }
            for d in present
        },
    }

    selected_query_ids = {
        d: [row["query_id"] for row in per_query if row["dataset"] == d] for d in present
    }

    rel2_truncated_queries = [q for d in present for q in ds_stats[d]["rel2_truncated_queries"]]
    bm25_zero_score_queries = [q for d in present for q in ds_stats[d]["bm25_zero_score_queries"]]
    all_rel2_queries = [q for d in present for q in ds_stats[d]["all_rel2_queries"]]
    fallback_queries = [q for d in present for q in ds_stats[d]["fallback_queries"]]
    bm25_lt5_queries = [
        row["query_id"] for row in per_query if row["bm25_selected"] < config.bm25_top_k
    ]
    unknown_primary_candidates = int(
        sum(ds_stats[d]["unknown_speaker_primary_candidates"] for d in present)
    )
    unknown_primary_queries = [
        q for d in present for q in ds_stats[d]["unknown_speaker_primary_queries"]
    ]
    unknown_full_candidates = int(
        sum(ds_stats[d]["unknown_speaker_full_candidates"] for d in present)
    )
    unknown_full_queries = [
        q for d in present for q in ds_stats[d]["unknown_speaker_full_queries"]
    ]
    unknown_prefix_primary_candidates = int(
        sum(ds_stats[d]["unknown_prefix_primary_candidates"] for d in present)
    )
    unknown_prefix_full_candidates = int(
        sum(ds_stats[d]["unknown_prefix_full_candidates"] for d in present)
    )
    raw_empty_speaker = sampling.get("perltqa", {}).get("raw_empty_speaker_lines", {})
    primary_fallback_candidates = int(
        sum(
            primary_reasons_by_dataset[d].get("answer_session_fallback", 0) for d in present
        )
    )
    full_fallback_candidates = int(
        sum(
            full_reasons_by_dataset[d].get("answer_session_fallback", 0) for d in present
        )
    )

    def _sum_int(key: str) -> int:
        return int(sum(sum(ds_stats[d][key]) for d in present))

    rel2_selected_total = _sum_int("rel2_selected")
    rel1_selected_total = _sum_int("rel1_selected")
    bm25_selected_total = _sum_int("bm25_selected")
    random_fill_total = _sum_int("random_fill_selected")
    fallback_fill_total = _sum_int("fallback_fill_selected")

    primary = {
        "candidate_count_per_query": config.max_primary,
        "n_queries": len(per_query),
        "n_pairs": sum(primary_labels_all.values()),
        "label_distribution": primary_labels_all,
        "label_distribution_by_dataset": primary_labels_by_dataset,
        "label_distribution_by_question_type": by_type_primary,
        "label_reason_distribution": {
            k: int(sum(primary_reasons_by_dataset[d].get(k, 0) for d in present))
            for k in sorted({k for d in present for k in primary_reasons_by_dataset[d]})
        },
        "label_reason_distribution_by_dataset": primary_reasons_by_dataset,
        "queries_with_at_least_one_label2": sum(
            1 for row in per_query if row["primary_rel2"] >= 1
        ),
        "queries_all_rel2": all_rel2_queries,
        "n_queries_all_rel2": len(all_rel2_queries),
        "n_queries_with_rel2_truncation": len(rel2_truncated_queries),
        "rel2_truncated_queries": rel2_truncated_queries,
        "answer_session_fallback": {
            "primary_candidates": primary_fallback_candidates,
            "full_candidates": full_fallback_candidates,
            "primary_queries": fallback_queries,
            "n_primary_queries": len(fallback_queries),
            "note": (
                "The fallback rule is retained for full-pool robustness/testing; due to the primary "
                "eligibility rule (every answer session must contain a has_answer=true turn) it does "
                "not occur in the 200 selected queries."
            ),
        },
        "selection_recipe": {
            "order": [
                "1) all label=2 candidates, memory_id ascending, capped at 20 (truncation recorded)",
                "2) up to 3 label=1 candidates, memory_id ascending, equidistant positions",
                "3) BM25 top-5 label=0 hard negatives (k1=1.5, b=0.75; query_keywords(question) vs tokenize(text))",
                "4) seeded random label=0 fill to 20 (at least 4 when step 3 fills 5)",
                "5) deterministic memory_id-ascending fallback from any remaining candidates (safety only)",
            ],
            "rel2_cap": config.max_primary,
            "max_rel1": config.max_rel1,
            "rel1_pick": "equidistant over memory_id-sorted label=1 list",
            "bm25_top_k": config.bm25_top_k,
            "bm25_k1": config.bm25_k1,
            "bm25_b": config.bm25_b,
            "bm25_document_set": "label=0 candidates of the query's full pool",
            "bm25_tie_break": "memory_id ascending",
            "random_fill_rng": "random.Random('mia-lite:<seed>:primary:<query_id>')",
            "candidate_order_in_file": "memory_id ascending",
        },
        "observed": {
            "rel2_selected_total": rel2_selected_total,
            "rel1_selected_total": rel1_selected_total,
            "bm25_selected_total": bm25_selected_total,
            "random_fill_selected_total": random_fill_total,
            "fallback_fill_selected_total": fallback_fill_total,
            "component_total_check": (
                rel2_selected_total
                + rel1_selected_total
                + bm25_selected_total
                + random_fill_total
                + fallback_fill_total
            ),
            "rel2_total_per_query": {d: _summary(ds_stats[d]["rel2_total"]) for d in present},
            "rel2_selected_per_query": {d: _summary(ds_stats[d]["rel2_selected"]) for d in present},
            "rel1_total_per_query": {d: _summary(ds_stats[d]["rel1_total"]) for d in present},
            "rel1_selected_per_query": {d: _summary(ds_stats[d]["rel1_selected"]) for d in present},
            "bm25_selected_per_query": {d: _summary(ds_stats[d]["bm25_selected"]) for d in present},
            "random_fill_per_query": {d: _summary(ds_stats[d]["random_fill_selected"]) for d in present},
            "queries_with_bm25_zero_score_selected": bm25_zero_score_queries,
            "n_queries_with_bm25_zero_score_selected": len(bm25_zero_score_queries),
            "queries_with_bm25_lt_k": bm25_lt5_queries,
            "n_queries_with_bm25_lt_k": len(bm25_lt5_queries),
            "bm25_lt_k_reason": (
                "For these queries all label=2 candidates plus up to 3 label=1 candidates already fill "
                "the 20 primary slots, so no label=0 (BM25/random) candidate is included."
            ),
        },
    }

    full = {
        "n_queries": len(per_query),
        "n_pairs": sum(full_labels_all.values()),
        "label_distribution": full_labels_all,
        "label_distribution_by_dataset": full_labels_by_dataset,
        "label_distribution_by_question_type": by_type_full,
        "label_reason_distribution": {
            k: int(sum(full_reasons_by_dataset[d].get(k, 0) for d in present))
            for k in sorted({k for d in present for k in full_reasons_by_dataset[d]})
        },
        "label_reason_distribution_by_dataset": full_reasons_by_dataset,
    }

    # ---- caveats / deviations ----
    perltqa_excluded = prep_meta.get("excluded_characters", []) if prep_meta else []
    perltqa_usable = perltqa_sel_meta.get("usable_characters", 0) if perltqa_sel_meta else 0
    perltqa_covered = perltqa_sel_meta.get("covered_characters", 0) if perltqa_sel_meta else 0
    perltqa_unresolved = prep_meta.get("unresolved_qa_by_type", {}) if prep_meta else {}
    lme_sel = sampling.get("longmemeval", {}).get("selection", {})
    n_no_marker = lme_sel.get("n_excluded_no_turn_marker", 0)
    n_unmarked = lme_sel.get("n_excluded_unmarked_answer_session", 0)
    n_lme_excluded = lme_sel.get("n_excluded_total", 0)
    n_lme_eligible = lme_sel.get("n_eligible", 0)
    caveats = [
        "All relevance labels are evidence-grounded silver labels (label_policy=evidence_grounded_silver_v1), not human annotations. No human Cohen's kappa is reported or implied; docs/03_标注手册.md defines the double-annotation and adjudication protocol required before any human-kappa claim.",
        f"Primary candidate selection uses BM25 hard negatives (up to 5 of 20 candidates), which may favour lexical methods. benchmark_full.jsonl keeps the unselected full pool as a bias-free robustness check; report both where feasible. Observed primary components: rel=2 {rel2_selected_total}, rel=1 {rel1_selected_total}, BM25 {bm25_selected_total}, random fill {random_fill_total}, fallback {fallback_fill_total}. {len(bm25_lt5_queries)} queries ({bm25_lt5_queries}) have fewer than 5 BM25 hard negatives because rel=2 + up to 3 rel=1 already fill all 20 slots (17 rel=2 + 3 rel=1); this is a consequence of the recipe, not missing data. {len(bm25_zero_score_queries)} queries ({bm25_zero_score_queries}) selected at least one zero-score BM25 candidate because fewer than five rel=0 candidates had positive BM25 scores; {len(all_rel2_queries)} queries filled all 20 slots with rel=2 (0 expected under the final eligibility rule).",
        f"LongMemEval-S primary eligibility: every session in answer_session_ids must contain at least one has_answer=true turn. Excluded from primary sampling: {n_no_marker} questions with no marker anywhere + {n_unmarked} questions with at least one unmarked answer session = {n_lme_excluded} excluded; {n_lme_eligible} eligible of 500. The answer_session_fallback rule remains implemented in the label policy (for full-pool robustness and unit tests) and is therefore not exercised by the 200 selected queries.",
        f"LongMemEval-S answer_session_fallback occurrences in the selected data: primary candidates={primary_fallback_candidates}, full-pool candidates={full_fallback_candidates}, primary queries={fallback_queries}.",
        "LoCoMo evidence fields in the raw file contain malformed strings (e.g. 'D8:6; D9:17', 'D:11:26', 'D 4'); evidence tokens were normalised and unresolved ids dropped. A question is eligible only if at least one evidence dia_id resolves to an existing turn; two category-3 questions in conv-26 and two in conv-50 have no evidence at all and were ineligible.",
        "PerLTQA: 1 of 32 QA characters ('dragon beautiful') has no record in perltmem_en_v2.json and cannot be sampled; three characters (Xu Hui, Xia Tong, Qin Meng) store social_relationship as a Python-repr string and were parsed with ast.literal_eval (9 relations each). QA items whose Reference Memory does not map to an existing memory unit were excluded from sampling: 7 events questions for Cao Lili (ref 25_0_2) and 4 social_relationship questions for Yang Wei (ref 8_2).",
        f"PerLTQA coverage: {perltqa_usable} usable characters (pool >= {config.min_pool_size} after fallbacks and resolvable QA) and {perltqa_covered} characters covered by the 50 selected queries; excluded characters: {[{'character': e['character'], 'reason': e['reason'], 'pool_size': e['pool_size']} for e in perltqa_excluded]}. Unresolvable QA counts by type: {perltqa_unresolved}.",
        f"PerLTQA dialogue text quality: {raw_empty_speaker.get('total', 0)} raw dialogue turn lines have an empty speaker field (they start with ': '); parse_speaker_line maps these to the literal speaker 'unknown', so candidate text shows 'unknown: : <text>' (or 'unknown: <text>' when a chunk starts mid-turn after sentence splitting). In this build: primary has {unknown_primary_candidates} affected candidates in {len(unknown_primary_queries)} queries ({unknown_primary_queries}); full pool has {unknown_full_candidates} candidates with the 'unknown: : ' form plus {max(0, unknown_prefix_full_candidates - unknown_full_candidates)} with the single-colon form = {unknown_prefix_full_candidates} affected candidates across {len(unknown_full_queries)} queries ({unknown_full_queries}). The content is retained unchanged and no speaker name is invented; labels are unaffected (label policy uses parent keys, not speaker names). Unrelated: the literal string 'unknown:' also occurs once in full-pool lme_0084 inside turn content ('explore the unknown:') and is not a parsing artefact.",
        "PerLTQA dates: event Creation Time values with month or year precision are normalised to the first day of that period (precision recorded in candidate metadata); narrative or unparseable values yield created_at=null. Four dialogue timestamps are malformed ('20XX-04-15 10:00', 'YYYY-MM-DD 10:00', '20xx-...') and yield created_at=null. No dates are fabricated for unparseable values.",
        "Time references: LoCoMo = last session date_time in the conversation (including date-only sessions with no released turns) + 1 day; LongMemEval = question_date; PerLTQA = latest parseable event Creation Time or dialogue timestamp for that character + 1 day. All emitted timestamps are UTC ISO-8601 with +00:00.",
        "Candidate memory_id values encode session/chunk structure (and for PerLTQA the parent key). Blind annotation queue order is shuffled with a fixed seed, but IDs are retained for joining with the adjudication sheet; annotators must not infer relevance from IDs. A fully opaque re-keying can be added in the human annotation phase (docs/03).",
        "Labels are assigned at chunk granularity: every chunk containing part of an evidence/answer turn is label=2, and other chunks in the same evidence/answer session are label=1 (LoCoMo/LongMemEval). Long answers split across several chunks therefore give several label=2 candidates.",
        "PerLTQA event summaries are separate candidates (unit_type=event_summary) and inherit the parent event label; profile_description is not a candidate unit because no QA item references it.",
        "Recall/precision metrics must use the silver labels as a proxy only; human adjudication is required before treating the benchmark as ground truth.",
    ]
    # Record exclusions from the PerLTQA sampling frame as explicit deviations.
    for excluded in perltqa_excluded:
        deviations.append(
            {
                "dataset": "perltqa",
                "scope": "character",
                "id": excluded["character"],
                "issue": excluded["reason"],
                "detail": {
                    "pool_size": excluded.get("pool_size"),
                    "attempts": excluded.get("attempts"),
                },
                "action": "excluded_from_sampling",
            }
        )
    deviations_summary = {
        "n_deviations": len(deviations),
        "items": deviations,
        "note": (
            "Chunking fallback was not triggered for any selected query/character (target 64 already yields "
            "pools >= 200 for all selected queries and usable characters). Deviations listed here are the two "
            "PerLTQA characters excluded from the sampling frame (Chen Zhi: pool 45 even at target 32; "
            "'dragon beautiful': no memory record). 'Target 0 deviations' is met for chunking/pool size of the "
            "200 selected queries; PerLTQA character coverage is 30 of 32 QA characters."
        ),
    }

    output_rows = {
        "benchmark_primary.jsonl": {"queries": len(per_query), "pairs": sum(primary_labels_all.values())},
        "benchmark_full.jsonl": {"queries": len(per_query), "pairs": sum(full_labels_all.values())},
        "annotation_queue.jsonl": {"queries": len(per_query), "candidates": sum(primary_labels_all.values())},
        "annotation_template.csv": {"rows": sum(primary_labels_all.values())},
        "silver_labels.csv": {"rows": sum(primary_labels_all.values())},
    }

    stats = {
        "schema": "mia_lite_benchmark_stats_v1",
        "builder": "src/mia_lite/data/benchmark.py",
        "build_command": "python scripts/build_benchmark.py",
        "seed": config.seed,
        "label_policy": LABEL_POLICY,
        "annotation_status": "silver",
        "chunking": {
            "tokenizer": tokenizer_desc,
            "target_tokens": config.target_tokens,
            "fallback_targets": list(config.fallback_targets),
            "min_pool_size": config.min_pool_size,
            "conversation_chunk_format": "'Speaker: text' lines joined by newline",
            "plain_text_chunk_format": "sentences joined by a single space",
            "sentence_split": "split after [.!?] followed by whitespace; a single sentence over budget is split on word boundaries; chunks may only exceed target for an indivisible piece",
            "turn_index_convention": "0-based inclusive positions in the source session / dialogue timestamp group",
            "perltqa_units": "profile fields, social relations, event content chunks, event summaries, dialogue chunks",
            "perltqa_summary_included": True,
        },
        "raw_files": raw_info,
        "unused_raw_files": _unused_raw_info(raw),
        "counts": {
            "queries_total": len(per_query),
            "queries_by_dataset": counts_by_dataset,
            "queries_by_question_type": counts_by_type,
            "primary_pairs": sum(primary_labels_all.values()),
            "full_pairs": sum(full_labels_all.values()),
            "primary_pairs_per_query": config.max_primary,
        },
        "candidate_pool": {
            "overall": pool_overall,
            "per_dataset": pool_per_dataset,
            "validation": pool_validation,
            "perltqa_pool_sizes": (prep_meta.get("character_pool_sizes", {}) if prep_meta else {}),
            "perltqa_pool_sizes_selected_characters": (
                {
                    info["character"]: info["pool_size"]
                    for info in prep_meta.get("char_infos", {}).values()
                    if info.get("usable")
                }
                if prep_meta
                else {}
            ),
            "locomo_pool_sizes": {
                item["sample_id"]: item["pool_size"]
                for item in sampling.get("locomo", {}).get("per_conversation", [])
            },
        },
        "primary": primary,
        "full": full,
        "data_quality": {
            "perltqa_empty_speaker_lines": raw_empty_speaker,
            "unknown_speaker_artifacts": {
                "double_colon_pattern": "unknown: : ",
                "primary_double_colon_candidates": unknown_primary_candidates,
                "primary_double_colon_queries": unknown_primary_queries,
                "full_double_colon_candidates": unknown_full_candidates,
                "full_double_colon_queries": unknown_full_queries,
                "line_prefix_pattern": "(^|\\n)unknown: ",
                "primary_line_prefix_candidates": unknown_prefix_primary_candidates,
                "full_line_prefix_candidates": unknown_prefix_full_candidates,
                "full_single_colon_candidates": max(
                    0, unknown_prefix_full_candidates - unknown_full_candidates
                ),
                "note": (
                    "Empty speaker field in raw PerLTQA dialogue lines; retained as literal 'unknown'. "
                    "Double-colon candidates start at the raw line; single-colon candidates start mid-turn "
                    "after sentence splitting. One unrelated 'explore the unknown:' occurs in full-pool lme_0084."
                ),
            },
            "longmemeval_answer_session_fallback": {
                "primary_candidates": primary_fallback_candidates,
                "full_candidates": full_fallback_candidates,
                "primary_queries": fallback_queries,
                "note": "0 in selected data by the per-answer-session eligibility rule; rule retained in code/tests",
            },
            "perltqa_excluded_characters": perltqa_excluded,
            "longmemeval_excluded_from_primary": {
                "no_turn_marker": n_no_marker,
                "unmarked_answer_session": n_unmarked,
                "total": n_lme_excluded,
                "eligible": n_lme_eligible,
            },
            "locomo_qa_without_resolvable_evidence_or_empty": {
                "conv-26": 2,
                "conv-50": 2,
                "note": "category 1-4 questions with no resolvable evidence (two category-3 items in conv-26 and two in conv-50) are ineligible for sampling",
            },
        },
        "sampling": sampling,
        "deviations": deviations_summary,
        "caveats": caveats,
        "label_reason_definitions": LABEL_REASON_DEFINITIONS,
        "outputs": output_rows,
        "per_query": per_query,
        "selected_query_ids": selected_query_ids,
    }

    # ---- write stats, composition, manifests ----
    _write_json(processed / "benchmark_stats.json", stats)
    _write_composition(stats, processed)
    manifest = _build_datasets_manifest(raw_info, sampling, config)
    _write_json(manifests / "datasets.json", manifest)
    build_manifest = {
        "schema": "mia_lite_build_manifest_v1",
        "builder": "scripts/build_benchmark.py",
        "build_command": "python scripts/build_benchmark.py",
        "seed": config.seed,
        "raw_files": {
            name: {"sha256": info["sha256"], "size_bytes": info["size_bytes"]}
            for name, info in raw_info.items()
        },
        "outputs": {},
        "source_outputs": {},
        "key_counts": {
            "queries": len(per_query),
            "primary_pairs": sum(primary_labels_all.values()),
            "full_pairs": sum(full_labels_all.values()),
            "primary_label_distribution": primary_labels_all,
            "full_label_distribution": full_labels_all,
            "all_queries_pool_ge_min": pool_validation["all_queries_meet_min"],
            "n_deviations": len(deviations),
        },
        "notes": [
            "No wall-clock timestamp is embedded in data artefacts; rebuilding on the same raw files is byte-identical.",
            "run `python scripts/build_benchmark.py` from the workspace root with the project venv.",
        ],
    }
    for rel in OUTPUT_FILES:
        if rel.endswith("build_manifest.json"):
            continue
        path = root / rel
        if path.exists():
            info = file_info(path)
            build_manifest["outputs"][rel] = {
                "sha256": info["sha256"],
                "size_bytes": info["size_bytes"],
                "modified_utc": info["modified_utc"],
            }
    for rel in raw_info:
        pass
    _write_json(manifests / "build_manifest.json", build_manifest)
    return stats


# ---------------------------------------------------------------------------
# Composition CSV / Markdown
# ---------------------------------------------------------------------------
def _write_composition(stats: dict, processed: Path) -> None:
    per_query = stats["per_query"]
    dataset_order = ["longmemeval", "locomo", "perltqa"]
    present = [d for d in dataset_order if any(r["dataset"] == d for r in per_query)]
    ds_names = {"longmemeval": "LongMemEval-S", "locomo": "LoCoMo", "perltqa": "PerLTQA v2"}

    rows: list[dict] = []
    for dataset in present:
        qrows = [r for r in per_query if r["dataset"] == dataset]
        for question_type in sorted({r["question_type"] for r in qrows}):
            trows = [r for r in qrows if r["question_type"] == question_type]
            pools = [r["candidate_pool_size"] for r in trows]
            rows.append(
                {
                    "dataset": dataset,
                    "question_type": question_type,
                    "n_queries": len(trows),
                    "pool_min": min(pools),
                    "pool_mean": round(statistics.mean(pools), 2),
                    "pool_max": max(pools),
                    "primary_rel0": sum(r["primary_rel0"] for r in trows),
                    "primary_rel1": sum(r["primary_rel1"] for r in trows),
                    "primary_rel2": sum(r["primary_rel2"] for r in trows),
                    "full_rel0": sum(r["full_rel0"] for r in trows),
                    "full_rel1": sum(r["full_rel1"] for r in trows),
                    "full_rel2": sum(r["full_rel2"] for r in trows),
                }
            )
        pools = [r["candidate_pool_size"] for r in qrows]
        rows.append(
            {
                "dataset": dataset,
                "question_type": "ALL",
                "n_queries": len(qrows),
                "pool_min": min(pools),
                "pool_mean": round(statistics.mean(pools), 2),
                "pool_max": max(pools),
                "primary_rel0": sum(r["primary_rel0"] for r in qrows),
                "primary_rel1": sum(r["primary_rel1"] for r in qrows),
                "primary_rel2": sum(r["primary_rel2"] for r in qrows),
                "full_rel0": sum(r["full_rel0"] for r in qrows),
                "full_rel1": sum(r["full_rel1"] for r in qrows),
                "full_rel2": sum(r["full_rel2"] for r in qrows),
            }
        )
    csv_path = processed / "composition.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ---- Markdown ----
    lines: list[str] = []
    lines.append("# 基准数据组成（自动生成）\n")
    lines.append(
        "> 由 `scripts/build_benchmark.py` 生成；数字来自 `data/processed/benchmark_stats.json`。"
        " 标签为**证据可追溯银标准**（evidence_grounded_silver_v1），非人工标注。\n"
    )
    lines.append("## 1. 数据集总览\n")
    lines.append(
        "| 数据集 | 查询数 | 候选池 min / mean / median / max | 主集 20 候选 label 0/1/2 | 全池 label 0/1/2 |"
    )
    lines.append("|---|---:|---|---|---|")
    for dataset in present:
        qrows = [r for r in per_query if r["dataset"] == dataset]
        pools = [r["candidate_pool_size"] for r in qrows]
        p = stats["primary"]["label_distribution_by_dataset"][dataset]
        f = stats["full"]["label_distribution_by_dataset"][dataset]
        lines.append(
            f"| {ds_names.get(dataset, dataset)} (`{dataset}`) | {len(qrows)} | "
            f"{min(pools)} / {round(statistics.mean(pools), 1)} / {statistics.median(pools):g} / {max(pools)} | "
            f"{p['0']} / {p['1']} / {p['2']} | {f['0']} / {f['1']} / {f['2']} |"
        )
    pools_all = [r["candidate_pool_size"] for r in per_query]
    p_all = stats["primary"]["label_distribution"]
    f_all = stats["full"]["label_distribution"]
    lines.append(
        f"| **合计** | **{len(per_query)}** | {min(pools_all)} / {round(statistics.mean(pools_all), 1)} / {statistics.median(pools_all):g} / {max(pools_all)} | "
        f"**{p_all['0']} / {p_all['1']} / {p_all['2']}** | **{f_all['0']} / {f_all['1']} / {f_all['2']}** |"
    )
    lines.append("")
    lines.append("## 2. 按数据集 × 题型\n")
    for dataset in present:
        lines.append(f"### {ds_names.get(dataset, dataset)}\n")
        lines.append("| 题型 | 查询数 | 候选池 min / mean / max | 主集 0/1/2 | 全池 0/1/2 |")
        lines.append("|---|---:|---|---|---|")
        for row in [r for r in rows if r["dataset"] == dataset and r["question_type"] != "ALL"]:
            lines.append(
                f"| {row['question_type']} | {row['n_queries']} | {row['pool_min']} / {row['pool_mean']} / {row['pool_max']} | "
                f"{row['primary_rel0']} / {row['primary_rel1']} / {row['primary_rel2']} | "
                f"{row['full_rel0']} / {row['full_rel1']} / {row['full_rel2']} |"
            )
        lines.append("")

    sampling = stats["sampling"]
    lines.append("## 3. 抽样配额与覆盖\n")
    if "longmemeval" in sampling:
        sel = sampling["longmemeval"]["selection"]
        lines.append("### LongMemEval-S（按 question_type 精确配额）\n")
        lines.append("| question_type | 配额 | 可用（全部 answer session 均有 has_answer 标记） | 实际选中 |")
        lines.append("|---|---:|---:|---:|")
        for qt, quota in sel["quotas"].items():
            lines.append(
                f"| {qt} | {quota} | {sel['available_after_exclusions'].get(qt, 0)} | {sel['selected_by_type'].get(qt, 0)} |"
            )
        lines.append(
            f"\n- 主集准入规则：`answer_session_ids` 中**每个**会话都必须含至少一个 `has_answer=true` 的 turn。"
            f"排除无任何标记的题 {sel['n_excluded_no_turn_marker']} 个 + 存在未标记 answer session 的题 {sel['n_excluded_unmarked_answer_session']} 个 = 共排除 {sel['n_excluded_total']} 个；"
            f"合格 {sel['n_eligible']} 题；排除无合法 `question_date`：{sel['n_excluded_no_question_date']}；"
            f"排除其他题型：{sel['n_excluded_other_question_type']}；总题数 {sel['n_total_questions']}。\n"
        )
        lines.append(
            "  - `answer_session_fallback` 规则仍保留在标签策略中（供全池稳健性与单元测试使用），但不会出现在 200 道入选题中。\n"
        )
    if "locomo" in sampling:
        lines.append("### LoCoMo（每段对话 5 题，category 1–4 且有可解析证据）\n")
        lines.append("| 对话 | 可选题数 | 选中题数 | 候选池 | 时间基准（最后会话 + 1 天） |")
        lines.append("|---|---:|---:|---:|---|")
        selected_idx = sampling["locomo"]["selected_qa_indices"]
        eligible = sampling["locomo"]["eligible_qa_counts"]
        conv_rows = sampling["locomo"]["per_conversation"]
        conv_map = {c["sample_id"]: c for c in conv_rows}
        for sample_id in conv_map:
            c = conv_map[sample_id]
            lines.append(
                f"| {sample_id} | {eligible.get(sample_id, 0)} | {len(selected_idx.get(sample_id, []))} | {c['pool_size']} | {c['time_reference']} |"
            )
        lines.append("")
    if "perltqa" in sampling:
        sel = sampling["perltqa"]["selection"]
        lines.append("### PerLTQA v2（memory type 配额 + 每角色最多 2 题）\n")
        lines.append("| memory_type | 配额 | 实际选中 |")
        lines.append("|---|---:|---:|")
        for mt, quota in sel["quotas"].items():
            lines.append(f"| {mt} | {quota} | {sel['selected_by_type'].get(mt, 0)} |")
        lines.append(
            f"\n- 可抽样角色（候选池 ≥200 且有可解析 QA）：{sel['usable_characters']}；覆盖角色：{sel['covered_characters']}；"
            f"未覆盖：{sel['uncovered_characters']}；每角色最多 {sel['max_per_character']} 题。\n"
        )
        excluded = sampling["perltqa"]["excluded_characters"]
        if excluded:
            lines.append("排除角色：\n")
            lines.append("| 角色 | 原因 | 候选池 | 回退尝试 |")
            lines.append("|---|---|---:|---|")
            for e in excluded:
                attempts = e.get("attempts")
                attempts_txt = (
                    "; ".join(f"{a['target_tokens']}→{a['pool_size']}" for a in attempts)
                    if attempts
                    else "-"
                )
                lines.append(f"| {e['character']} | {e['reason']} | {e['pool_size']} | {attempts_txt} |")
            lines.append("")
        lines.append("角色候选池（仅列入选中题目的角色）：\n")
        lines.append("| 角色 | 候选池 | 选中题数 | 时间基准 |")
        lines.append("|---|---:|---:|---|")
        pools = sampling["perltqa"]["character_pool_sizes"]
        trefs = sampling["perltqa"]["character_time_references"]
        counts = sel["selected_per_character"]
        for ch in sorted(counts, key=lambda c: (-counts[c], c)):
            if counts[ch] <= 0:
                continue
            lines.append(f"| {ch} | {pools.get(ch, 0)} | {counts[ch]} | {trefs.get(ch)} |")
        lines.append("")

    lines.append("## 4. 主集 20 候选构造（实测）\n")
    obs = stats["primary"]["observed"]
    lines.append(
        f"- 总计：rel=2 选中 {obs['rel2_selected_total']}，rel=1 选中 {obs['rel1_selected_total']}，"
        f"BM25 硬负例 {obs['bm25_selected_total']}，随机补充 {obs['random_fill_selected_total']}，"
        f"回退补充 {obs['fallback_fill_selected_total']}；合计 {obs['component_total_check']}（应等于主集配对数）。\n"
    )
    primary_meta = stats["primary"]
    lines.append(
        f"- rel=2 截断查询：{primary_meta['n_queries_with_rel2_truncation']} 个 "
        f"({primary_meta['rel2_truncated_queries']})；"
        f"全 rel=2 查询：{primary_meta['n_queries_all_rel2']} 个 ({primary_meta['queries_all_rel2']})。\n"
    )
    fb = primary_meta.get("answer_session_fallback", {})
    lines.append(
        f"- `answer_session_fallback`：主集候选 {fb.get('primary_candidates', 0)}，全池候选 {fb.get('full_candidates', 0)}，"
        f"主集查询 {fb.get('primary_queries', [])}。\n"
    )
    lines.append(
        f"- BM25 选入零分负例的查询：{obs['n_queries_with_bm25_zero_score_selected']} 个 "
        f"({obs['queries_with_bm25_zero_score_selected']})。\n"
    )
    lines.append("")
    lines.append("## 5. 偏差与提示\n")
    lines.append(f"- 偏差条数：{stats['deviations']['n_deviations']}\n")
    for item in stats["deviations"]["items"]:
        lines.append(
            f"  - {item['dataset']} / {item['scope']} `{item['id']}`：{item['issue']} → {item['action']}（{item['detail']}）\n"
        )
    lines.append("")
    lines.append("## 6. 主要提示（caveats）\n")
    for caveat in stats["caveats"]:
        lines.append(f"- {caveat}\n")
    lines.append("")
    lines.append("## 7. 标签原因定义\n")
    for key, value in stats["label_reason_definitions"].items():
        lines.append(f"- `{key}`：{value}")
    lines.append("")
    with (processed / "composition.md").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Dataset manifest
# ---------------------------------------------------------------------------
def _build_datasets_manifest(
    raw_info: dict, sampling: dict, config: BuildConfig
) -> dict:
    datasets: dict[str, Any] = {}
    for dataset, meta in DATASET_META.items():
        files = []
        for filename in RAW_FILES[dataset]:
            info = raw_info.get(filename)
            if not info:
                continue
            files.append(
                {
                    "path": info["path"],
                    "sha256": info["sha256"],
                    "size_bytes": info["size_bytes"],
                    "modified_utc": info["modified_utc"],
                    "download_date_utc": info["download_date_utc"],
                    "source_url": info["source_url"],
                }
            )
        datasets[dataset] = {
            **meta,
            "raw_files": files,
            "subset_used": meta["subset_used"],
            "selected_query_ids": sampling.get(dataset, {}).get("selected_query_ids", []),
        }
    evidence_dir = Path("data/manifests/license_evidence")
    root = Path(__file__).resolve().parents[3]
    evidence = []
    for path in sorted((root / evidence_dir).glob("*")):
        if path.is_file():
            evidence.append(
                {
                    "path": str(evidence_dir / path.name),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return {
        "schema": "mia_lite_datasets_manifest_v1",
        "created_by": "scripts/build_benchmark.py",
        "seed": config.seed,
        "retrieval_date": LICENSE_RETRIEVAL_DATE,
        "license_verification_note": (
            "Licenses were checked on 2026-12-29 from the upstream repositories / Hugging Face metadata "
            "(GitHub API contents, raw LICENSE files, Hugging Face API via hf-mirror). Evidence copies are "
            "stored under data/manifests/license_evidence/. Licenses apply to the upstream data; this "
            "project's derived benchmark inherits the most restrictive upstream terms (CC BY-NC 4.0 for "
            "LoCoMo and PerLTQA; MIT for LongMemEval). Non-commercial research use only where CC BY-NC applies; "
            "cite the original papers and retain attribution."
        ),
        "datasets": datasets,
        "license_evidence": evidence,
        "unused_raw_files": _unused_raw_info(root / "data" / "raw"),
        "attribution": {
            "locomo": "Maharana et al. (2024), ACL 2024; snap-research/locomo",
            "longmemeval": "Wu et al. (2025), ICLR 2025; xiaowu0162/LongMemEval; HF xiaowu0162/longmemeval-cleaned",
            "perltqa": "Du et al. (2024), SIGHAN-10; Elvin-Yiming-Du/PerLTQA",
        },
    }

