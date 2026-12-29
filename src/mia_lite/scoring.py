"""Equation (1)-(3): keyword overlap, exponential recency and composite score."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .config import AuditConfig
from .schema import Memory, ScoredCandidate
from .text import (
    idf_table,
    keyword_score,
    query_keywords,
    tokenize,
)
from .timeutil import recency_score
from .token_count import TokenCounter


@dataclass
class QueryContext:
    question: str
    query_tokens: list[str]
    idf: dict[str, float] | None = None
    avgdl: float = 0.0
    n_docs: int = 0


def build_query_context(
    question: str,
    memories: list[Memory],
    *,
    keyword_mode: str = "overlap",
) -> tuple[QueryContext, list[list[str]]]:
    """Tokenise the query and, when needed, compute pool-level IDF statistics."""
    query_tokens = query_keywords(question)
    corpus_tokens = [tokenize(m.text) for m in memories]
    idf = None
    avgdl = 0.0
    if corpus_tokens:
        avgdl = sum(len(t) for t in corpus_tokens) / len(corpus_tokens)
    if keyword_mode in {"idf", "idf_len"}:
        idf = idf_table(corpus_tokens)
    return (
        QueryContext(
            question=question,
            query_tokens=query_tokens,
            idf=idf,
            avgdl=avgdl,
            n_docs=len(memories),
        ),
        corpus_tokens,
    )


def score_mia(
    memories: list[Memory],
    question: str,
    reference: datetime,
    config: AuditConfig,
    counter: TokenCounter,
) -> tuple[list[ScoredCandidate], list[str], QueryContext]:
    """Score every memory with Eq. (3) and return ranked candidates.

    S_i = alpha * K_i + beta * T_i, beta = 1 - alpha.
    Ties are broken deterministically by K_i descending, then memory_id.
    """
    scoring = config.scoring
    ctx, corpus_tokens = build_query_context(
        question, memories, keyword_mode=scoring.keyword_mode
    )
    warnings: list[str] = []
    if not ctx.query_tokens:
        warnings.append("empty_query_keywords: question has no content tokens; K_i=0 for all candidates")

    items: list[ScoredCandidate] = []
    for memory, mem_tokens in zip(memories, corpus_tokens):
        k_score, matched = keyword_score(
            ctx.query_tokens,
            mem_tokens,
            mode=scoring.keyword_mode,
            idf=ctx.idf,
        )
        anomaly_hint = memory.metadata.get("_time_anomaly")
        t_score, age, anomaly = recency_score(
            memory.created_at,
            reference,
            scoring.half_life_days,
            anomaly=anomaly_hint,
        )
        composite = scoring.alpha * k_score + scoring.beta * t_score
        token_count = counter.count(memory.text)
        items.append(
            ScoredCandidate(
                memory_id=memory.memory_id,
                text=memory.text,
                token_count=token_count,
                score=round(composite, 12),
                secondary=round(k_score, 12),
                components={
                    "keyword": round(k_score, 12),
                    "time": round(t_score, 12),
                    "matched_keywords": matched,
                    "age_days": None if age is None else round(age, 6),
                    "time_anomaly": anomaly,
                    "keyword_mode": scoring.keyword_mode,
                    "formula": f"{scoring.alpha:g}*K + {scoring.beta:g}*T",
                },
                created_at=memory.created_at,
                source_ids=list(memory.source_ids),
                metadata=dict(memory.metadata),
            )
        )
    items.sort(key=lambda c: (-c.score, -c.secondary, c.memory_id))
    for rank, item in enumerate(items, start=1):
        item.rank = rank
    return items, warnings, ctx
