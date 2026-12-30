"""Method registry and scoring adapters for the comparison experiment.

Every method returns a list of :class:`ScoredCandidate` objects; the same
greedy budget/K packer and the same Token counter are then applied.  This keeps
the comparison focused on the ranking signal rather than implementation
details.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

import numpy as np

from .bm25 import BM25Index
from .config import AuditConfig
from .schema import Memory, ScoredCandidate
from .scoring import score_mia
from .text import keyword_score, query_keywords, tokenize
from .timeutil import parse_datetime, recency_score
from .token_count import TokenCounter

METHODS: dict[str, dict[str, Any]] = {
    "random": {"label": "Random", "short": "Rand", "color": "#94a3b8", "family": "baseline"},
    "recency": {"label": "Recency", "short": "Rec", "color": "#c08457", "family": "baseline"},
    "keyword": {"label": "Keyword", "short": "Key", "color": "#4f8fc0", "family": "baseline"},
    "bm25": {"label": "BM25", "short": "BM25", "color": "#7c6bb0", "family": "lexical"},
    "dense_contriever": {
        "label": "Contriever",
        "short": "Contriever",
        "color": "#d97706",
        "family": "dense",
    },
    "dense_bge_m3": {
        "label": "BGE-M3",
        "short": "BGE-M3",
        "color": "#b91c1c",
        "family": "dense",
    },
    "mia_lite": {"label": "MemAudit-Lite", "short": "MIA", "color": "#166b4e", "family": "proposed"},
}

METHOD_ORDER = [
    "random",
    "recency",
    "keyword",
    "bm25",
    "dense_contriever",
    "dense_bge_m3",
    "mia_lite",
]

RANDOM_SEEDS = list(range(20))


def method_label(method: str) -> str:
    return METHODS.get(method, {}).get("label", method)


def _memory_from_candidate(c: dict[str, Any]) -> Memory:
    created = c.get("created_at")
    if isinstance(created, datetime):
        created_dt = created
    else:
        created_dt = parse_datetime(created) if created else None
    metadata = dict(c.get("metadata") or {})
    if created is not None and created_dt is None:
        metadata["_time_anomaly"] = "invalid_created_at"
    return Memory(
        memory_id=str(c["memory_id"]),
        text=str(c["text"]),
        created_at=created_dt,
        source_ids=list(c.get("source_ids") or []),
        metadata=metadata,
    )


def _base_item(c: dict[str, Any], *, score: float, secondary: float = 0.0,
               components: dict[str, Any] | None = None,
               token_count: int | None = None) -> ScoredCandidate:
    created = c.get("created_at")
    created_dt = created if isinstance(created, datetime) else (
        parse_datetime(created) if created else None
    )
    return ScoredCandidate(
        memory_id=str(c["memory_id"]),
        text=str(c["text"]),
        token_count=int(c.get("token_count", 0) if token_count is None else token_count),
        score=round(float(score), 12),
        secondary=round(float(secondary), 12),
        components=components or {},
        created_at=created_dt,
        source_ids=list(c.get("source_ids") or []),
        metadata=dict(c.get("metadata") or {}),
    )


def _query_reference(query: dict[str, Any]) -> datetime:
    ref = query.get("time_reference")
    dt = parse_datetime(ref)
    if dt is None:
        raise ValueError(f"query {query.get('query_id')} has invalid time_reference: {ref!r}")
    return dt


def score_random(
    query: dict[str, Any],
    *,
    seed: int = 0,
) -> list[ScoredCandidate]:
    """Uniform random ranking; one RNG stream per (query_id, seed)."""
    qid = str(query.get("query_id", ""))
    digest = hashlib.sha256(f"{qid}|{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    scores = rng.random(len(query["candidates"]))
    return [
        _base_item(
            c,
            score=float(s),
            components={"random_uniform": round(float(s), 12), "seed": seed},
        )
        for c, s in zip(query["candidates"], scores)
    ]


def score_recency(query: dict[str, Any], *, half_life_days: float = 30.0) -> list[ScoredCandidate]:
    ref = _query_reference(query)
    out: list[ScoredCandidate] = []
    for c in query["candidates"]:
        created = c.get("created_at")
        created_dt = created if isinstance(created, datetime) else (
            parse_datetime(created) if created else None
        )
        anomaly = None
        if created is not None and created_dt is None:
            anomaly = "invalid_created_at"
        score, age, anomaly = recency_score(
            created_dt, ref, half_life_days, anomaly=anomaly
        )
        out.append(
            _base_item(
                c,
                score=score,
                components={
                    "time": round(score, 12),
                    "age_days": None if age is None else round(age, 6),
                    "time_anomaly": anomaly,
                    "half_life_days": half_life_days,
                },
            )
        )
    return out


def score_keyword(query: dict[str, Any], *, keyword_mode: str = "overlap") -> list[ScoredCandidate]:
    q_tokens = query_keywords(str(query["question"]))
    docs = [tokenize(str(c["text"])) for c in query["candidates"]]
    idf = None
    if keyword_mode in {"idf", "idf_len"}:
        from .text import idf_table

        idf = idf_table(docs)
    out: list[ScoredCandidate] = []
    for c, doc in zip(query["candidates"], docs):
        score, matched = keyword_score(q_tokens, doc, mode=keyword_mode, idf=idf)
        out.append(
            _base_item(
                c,
                score=score,
                components={
                    "keyword": round(score, 12),
                    "keyword_mode": keyword_mode,
                    "matched_keywords": matched,
                },
            )
        )
    return out


def score_bm25(
    query: dict[str, Any],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[ScoredCandidate]:
    q_tokens = query_keywords(str(query["question"]))
    docs = [tokenize(str(c["text"])) for c in query["candidates"]]
    index = BM25Index(docs, k1=k1, b=b)
    scores = index.score(q_tokens)
    return [
        _base_item(
            c,
            score=float(s),
            components={"bm25": round(float(s), 12), "k1": k1, "b": b},
        )
        for c, s in zip(query["candidates"], scores)
    ]


def score_dense(
    query: dict[str, Any],
    scores_by_id: dict[str, float],
    *,
    model: str,
) -> list[ScoredCandidate]:
    qid = str(query.get("query_id", ""))
    out: list[ScoredCandidate] = []
    for c in query["candidates"]:
        mid = str(c["memory_id"])
        if mid not in scores_by_id:
            raise KeyError(
                f"dense score missing for query={qid} memory={mid} model={model}"
            )
        s = float(scores_by_id[mid])
        out.append(
            _base_item(
                c,
                score=s,
                components={"dense_score": round(s, 8), "model": model},
            )
        )
    return out


def score_method(
    method: str,
    query: dict[str, Any],
    config: AuditConfig,
    *,
    counter: TokenCounter,
    seed: int = 0,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    dense_scores: dict[str, float] | None = None,
) -> list[ScoredCandidate]:
    """Score one query with the requested method."""
    if method == "mia_lite":
        memories = [_memory_from_candidate(c) for c in query["candidates"]]
        ref = _query_reference(query)
        scored, _, _ = score_mia(memories, str(query["question"]), ref, config, counter)
        # Preserve candidate token counts as computed by the shared counter.
        for item in scored:
            item.token_count = counter.count(item.text)
        return scored
    if method == "random":
        return score_random(query, seed=seed)
    if method == "recency":
        return score_recency(query, half_life_days=config.scoring.half_life_days)
    if method == "keyword":
        return score_keyword(query, keyword_mode="overlap")
    if method == "bm25":
        return score_bm25(query, k1=bm25_k1, b=bm25_b)
    if method in {"dense_bge_m3", "dense_contriever"}:
        if dense_scores is None:
            raise ValueError(f"dense_scores are required for {method}")
        return score_dense(query, dense_scores, model=method.replace("dense_", ""))
    raise ValueError(f"unknown method: {method}")
