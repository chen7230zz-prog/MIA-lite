"""Evidence-grounded silver label policy and primary-subset selection.

Label policy ``evidence_grounded_silver_v1`` (docs/02 Section 4.3/4.5):

* ``2`` = directly supports the answer: the chunk contains an evidence turn or
  is the evidence unit itself (profile field / social relation / event blocks
  and summary / dialogue blocks).
* ``1`` = context at the same granularity: same session as evidence (LoCoMo),
  answer session without the answer turn (LongMemEval), same event's dialogue
  or sibling dialogue / event blocks (PerLTQA).
* ``0`` = everything else.

These labels are *silver*: they are traceable to source annotations but are not
human judgements.  Human double annotation is a separate protocol (docs/03).

Primary subset recipe (docs/02 Section 4.4): all rel=2 (cap 20, truncation
recorded), up to 3 rel=1 picked equidistantly after sorting by ``memory_id``,
BM25 top-5 rel=0 hard negatives (k1=1.5, b=0.75), then seeded random rel=0
fill to 20.  Candidate order in the output is ``memory_id`` ascending; the
selection components are recorded in the selection metadata.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from ..bm25 import BM25Index
from ..text import query_keywords, tokenize

LABEL_POLICY = "evidence_grounded_silver_v1"
MAX_PRIMARY = 20
MAX_REL1 = 3
BM25_TOP_K = 5
BM25_K1 = 1.5
BM25_B = 0.75

LABEL_REASON_DEFINITIONS = {
    # LoCoMo
    "evidence_turn": "chunk contains a LoCoMo evidence turn (label=2)",
    "same_session_context": "chunk is in an evidence session but contains no evidence turn (label=1)",
    # LongMemEval
    "answer_turn": "chunk contains a turn with has_answer=true (label=2)",
    "answer_session_fallback": (
        "chunk is in an answer session that has no has_answer=true turn; the whole session "
        "is treated as evidence (label=2); excluded from primary sampling"
    ),
    "answer_session_context": (
        "chunk is in an answer session that has has_answer turns, but contains none of them (label=1)"
    ),
    # PerLTQA
    "evidence_profile": "candidate is the referenced profile field (label=2)",
    "evidence_social": "candidate is the referenced social relationship (label=2)",
    "evidence_event": "candidate is a content chunk or summary of the referenced event (label=2)",
    "evidence_dialogue": "candidate is a chunk of the referenced dialogue (label=2)",
    "same_event_dialogue_context": (
        "event query: candidate is a dialogue chunk of the same event (label=1)"
    ),
    "same_event_context": (
        "dialogue query: candidate is an event content chunk or summary of the same event (label=1)"
    ),
    "sibling_dialogue_context": (
        "dialogue query: candidate is a different dialogue chunk of the same event (label=1)"
    ),
    # shared
    "not_relevant": "candidate is not evidence and not same-session/same-event context (label=0)",
}


def _with_label(candidate: dict, label: int, reason: str) -> dict:
    updated = dict(candidate)
    updated["label"] = int(label)
    updated["label_reason"] = reason
    return updated


# ---------------------------------------------------------------------------
# Label assignment
# ---------------------------------------------------------------------------
def label_locomo(candidates: Sequence[dict], evidence_dia_ids: Sequence[str]) -> list[dict]:
    evidence = set(evidence_dia_ids)
    evidence_sessions = {dia.split(":", 1)[0] for dia in evidence if ":" in dia}
    labelled: list[dict] = []
    for candidate in candidates:
        dia_ids = set(candidate.get("metadata", {}).get("dia_ids") or [])
        session_id = candidate.get("metadata", {}).get("session_id")
        if evidence and dia_ids & evidence:
            labelled.append(_with_label(candidate, 2, "evidence_turn"))
        elif session_id in evidence_sessions:
            labelled.append(_with_label(candidate, 1, "same_session_context"))
        else:
            labelled.append(_with_label(candidate, 0, "not_relevant"))
    return labelled


def label_longmemeval(
    candidates: Sequence[dict],
    answer_session_ids: Sequence[str],
    answer_turn_ids: Sequence[str],
) -> list[dict]:
    """Label LongMemEval candidates.

    ``answer_turn_ids`` are chunk turn ids of the form ``"<session_id>#t<idx>"``
    for turns with ``has_answer=true``.
    """
    answer_sessions = set(answer_session_ids)
    answer_turns = set(answer_turn_ids)
    sessions_with_answers = {tid.split("#", 1)[0] for tid in answer_turns}
    labelled: list[dict] = []
    for candidate in candidates:
        meta = candidate.get("metadata", {})
        session_id = meta.get("session_id")
        turn_ids = set(meta.get("turn_ids") or [])
        if turn_ids & answer_turns:
            labelled.append(_with_label(candidate, 2, "answer_turn"))
        elif session_id in answer_sessions:
            if session_id in sessions_with_answers:
                labelled.append(_with_label(candidate, 1, "answer_session_context"))
            else:
                labelled.append(_with_label(candidate, 2, "answer_session_fallback"))
        else:
            labelled.append(_with_label(candidate, 0, "not_relevant"))
    return labelled


def label_perltqa(candidates: Sequence[dict], evidence: dict) -> list[dict]:
    """Label PerLTQA candidates for one query.

    ``evidence`` keys: ``memory_type`` plus ``profile_fields``, ``social_keys``,
    ``event_ids``, ``dialogue_ids`` (only the relevant ones are populated).
    ``same_event_ids`` is derived from the evidence dialogues' parent events.
    """
    memory_type = evidence.get("memory_type")
    profile_fields = set(evidence.get("profile_fields") or [])
    social_keys = set(evidence.get("social_keys") or [])
    event_ids = set(evidence.get("event_ids") or [])
    dialogue_ids = set(evidence.get("dialogue_ids") or [])
    same_event_ids = set(evidence.get("same_event_ids") or [])

    labelled: list[dict] = []
    for candidate in candidates:
        meta = candidate.get("metadata", {})
        unit_type = meta.get("unit_type")
        event_id = meta.get("event_id")
        dialogue_id = meta.get("dialogue_id")
        label = 0
        reason = "not_relevant"

        if memory_type == "profile":
            if unit_type == "profile" and meta.get("field") in profile_fields:
                label, reason = 2, "evidence_profile"
        elif memory_type == "social_relationship":
            if unit_type == "social" and meta.get("social_key") in social_keys:
                label, reason = 2, "evidence_social"
        elif memory_type == "events":
            if unit_type in {"event_content", "event_summary"} and event_id in event_ids:
                label, reason = 2, "evidence_event"
            elif unit_type == "dialogue" and event_id in event_ids:
                label, reason = 1, "same_event_dialogue_context"
        elif memory_type == "dialogues":
            if unit_type == "dialogue" and dialogue_id in dialogue_ids:
                label, reason = 2, "evidence_dialogue"
            elif unit_type in {"event_content", "event_summary"} and event_id in same_event_ids:
                label, reason = 1, "same_event_context"
            elif unit_type == "dialogue" and event_id in same_event_ids:
                label, reason = 1, "sibling_dialogue_context"
        labelled.append(_with_label(candidate, label, reason))
    return labelled


# ---------------------------------------------------------------------------
# Primary subset selection
# ---------------------------------------------------------------------------
def equidistant_pick(items: Sequence[Any], k: int) -> list[Any]:
    """Pick up to ``k`` items at equidistant positions (deterministic)."""
    n = len(items)
    if k <= 0 or n == 0:
        return []
    if n <= k:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    positions: list[int] = []
    for i in range(k):
        pos = int(round(i * (n - 1) / (k - 1)))
        pos = min(max(pos, 0), n - 1)
        while pos in positions:
            pos = (pos + 1) % n
        positions.append(pos)
    return [items[pos] for pos in sorted(positions)]


def primary_rng(seed: int, query_id: str) -> random.Random:
    """Domain-separated deterministic RNG for one query's primary fill."""
    return random.Random(f"mia-lite:{seed}:primary:{query_id}")


def build_primary(
    candidates: Sequence[dict],
    question: str,
    query_id: str,
    seed: int,
    *,
    max_primary: int = MAX_PRIMARY,
    max_rel1: int = MAX_REL1,
    bm25_top_k: int = BM25_TOP_K,
    bm25_k1: float = BM25_K1,
    bm25_b: float = BM25_B,
) -> tuple[list[dict], dict]:
    """Select the 20-candidate primary subset for one query.

    Returns ``(primary_candidates_sorted_by_memory_id, selection_metadata)``.
    """
    if max_primary <= 0:
        raise ValueError("max_primary must be positive")

    rel2 = sorted((c for c in candidates if c["label"] == 2), key=lambda c: c["memory_id"])
    rel1 = sorted((c for c in candidates if c["label"] == 1), key=lambda c: c["memory_id"])
    rel0 = sorted((c for c in candidates if c["label"] == 0), key=lambda c: c["memory_id"])
    remaining = max_primary

    selected: list[dict] = []
    selected_ids: set[str] = set()

    def add(items: Sequence[dict], limit: int) -> list[dict]:
        nonlocal remaining
        added: list[dict] = []
        for candidate in items:
            if remaining <= 0 or len(added) >= limit:
                break
            if candidate["memory_id"] in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate["memory_id"])
            added.append(candidate)
            remaining -= 1
        return added

    # 1. all rel=2 (cap at max_primary; truncation recorded)
    rel2_total = len(rel2)
    rel2_added = add(rel2, max_primary)

    # 2. up to max_rel1 rel=1, equidistant after sorting by memory_id
    rel1_total = len(rel1)
    rel1_pick = equidistant_pick(rel1, max_rel1)
    rel1_added = add(rel1_pick, max_rel1)

    # 3. BM25 top-k hard negatives among rel=0
    bm25_scores: list[tuple[str, float]] = []
    bm25_added: list[dict] = []
    bm25_positive_added = 0
    if remaining > 0 and rel0:
        q_tokens = query_keywords(question)
        docs = [tokenize(c["text"]) for c in rel0]
        index = BM25Index(docs, k1=bm25_k1, b=bm25_b)
        scores = index.score(q_tokens)
        ranked = sorted(
            zip(rel0, scores), key=lambda pair: (-pair[1], pair[0]["memory_id"])
        )
        bm25_scores = [(c["memory_id"], float(s)) for c, s in ranked[:bm25_top_k]]
        for candidate, score in ranked:
            if len(bm25_added) >= bm25_top_k or remaining <= 0:
                break
            if candidate["memory_id"] in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate["memory_id"])
            bm25_added.append(candidate)
            remaining -= 1
            if score > 0:
                bm25_positive_added += 1

    # 4. seeded random rel=0 fill
    random_added: list[dict] = []
    if remaining > 0:
        pool = [c for c in rel0 if c["memory_id"] not in selected_ids]
        rng = primary_rng(seed, query_id)
        take = min(remaining, len(pool))
        chosen = rng.sample(pool, take) if take > 0 else []
        chosen.sort(key=lambda c: c["memory_id"])
        for candidate in chosen:
            selected.append(candidate)
            selected_ids.add(candidate["memory_id"])
            random_added.append(candidate)
            remaining -= 1

    # 5. safety fallback from any remaining candidate (should not trigger)
    fallback_added: list[dict] = []
    if remaining > 0:
        pool = sorted(
            (c for c in candidates if c["memory_id"] not in selected_ids),
            key=lambda c: c["memory_id"],
        )
        for candidate in pool[:remaining]:
            selected.append(candidate)
            selected_ids.add(candidate["memory_id"])
            fallback_added.append(candidate)
            remaining -= 1

    selected.sort(key=lambda c: c["memory_id"])

    meta = {
        "recipe": "evidence_silver_v1",
        "rel2_total": rel2_total,
        "rel2_selected": len(rel2_added),
        "rel2_truncated": rel2_total - len(rel2_added),
        "rel1_total": rel1_total,
        "rel1_selected": len(rel1_added),
        "rel1_picked_ids": [c["memory_id"] for c in rel1_added],
        "bm25_top_k": bm25_top_k,
        "bm25_k1": bm25_k1,
        "bm25_b": bm25_b,
        "bm25_candidates": [{"memory_id": mid, "score": round(score, 6)} for mid, score in bm25_scores],
        "bm25_selected": [c["memory_id"] for c in bm25_added],
        "bm25_positive_score_selected": bm25_positive_added,
        "random_fill_selected": len(random_added),
        "fallback_fill_selected": len(fallback_added),
        "final_num_candidates": len(selected),
        "final_order": "memory_id_asc",
        "seed": seed,
    }
    return selected, meta
