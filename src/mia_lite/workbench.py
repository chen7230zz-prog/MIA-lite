"""Local service layer for the MemAudit-Lite desktop workbench.

No HTTP server is involved: the PySide6 application calls these functions
directly in-process.  The data loading, live audit and custom-audit logic are
shared with the historical web preview, so both interfaces produced the same
numbers.  ``results/dashboard.json`` is the pre-computed overview.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .audit import environment_info, run_audit
from .config import AuditConfig, config_from_dict
from .methods import METHODS, method_label, score_method
from .report import render_audit_html, render_audit_markdown
from .schema import AuditInputMeta, AuditResult, Dialog, Memory
from .selection import compare_greedy_dp, select_greedy, summarize_selection
from .text import query_keywords
from .timeutil import parse_datetime
from .token_count import TokenCounter

def default_root() -> Path:
    """Project root in source runs, or PyInstaller bundle root in a frozen app."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


ROOT = default_root()
RESULTS = ROOT / "results"
PRIMARY_BENCHMARK = ROOT / "data" / "processed" / "benchmark_primary.jsonl"
DENSE_DIR = RESULTS / "dense"
DASHBOARD = RESULTS / "dashboard.json"
UI_DATA = DASHBOARD


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@lru_cache(maxsize=2)
def _load_benchmark_cached(mtime: float) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    if not PRIMARY_BENCHMARK.exists():
        return queries
    with open(PRIMARY_BENCHMARK, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def load_benchmark() -> list[dict[str, Any]]:
    if not PRIMARY_BENCHMARK.exists():
        return []
    return _load_benchmark_cached(PRIMARY_BENCHMARK.stat().st_mtime)


@lru_cache(maxsize=2)
def _load_dense_cached(mtime: float) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for method, filename in {
        "dense_contriever": "scores_contriever.json",
        "dense_bge_m3": "scores_bge_m3.json",
    }.items():
        data = _read_json(DENSE_DIR / filename)
        if data and isinstance(data.get("scores"), dict):
            out[method] = data["scores"]
    return out


def load_dense_scores() -> dict[str, dict[str, dict[str, float]]]:
    if not DENSE_DIR.exists():
        return {}
    mtimes = [
        (DENSE_DIR / f).stat().st_mtime
        for f in ("scores_contriever.json", "scores_bge_m3.json")
        if (DENSE_DIR / f).exists()
    ]
    if not mtimes:
        return {}
    return _load_dense_cached(max(mtimes))


def get_overview() -> dict[str, Any]:
    data = _read_json(UI_DATA)
    if not isinstance(data, dict):
        return {
            "data_ready": False,
            "meta": {
                "title": "MemAudit-Lite",
                "subtitle": "面向对话记忆筛选过程的轻量级可观测工具",
                "generated_at": None,
                "message": "实验数据尚未生成。请先运行 scripts/run_all.py。",
            },
            "queries": [],
        }
    data["data_ready"] = True
    return data


def list_queries() -> list[dict[str, Any]]:
    queries = load_benchmark()
    return [
        {
            "query_id": q["query_id"],
            "dataset": q["dataset"],
            "question_type": q.get("question_type", ""),
            "question": q["question"],
            "time_reference": q.get("time_reference"),
            "pool_size": q.get("candidate_pool_size", len(q.get("candidates", []))),
            "num_candidates": q.get("num_candidates", len(q.get("candidates", []))),
        }
        for q in queries
    ]


def get_query(query_id: str) -> dict[str, Any] | None:
    for q in load_benchmark():
        if q["query_id"] == query_id:
            return q
    return None


def _config_from_request(
    *,
    budget: int,
    top_k: int,
    alpha: float,
    half_life: float,
    keyword_mode: str,
) -> AuditConfig:
    return config_from_dict(
        {
            "scoring": {
                "alpha": float(alpha),
                "half_life_days": float(half_life),
                "keyword_mode": keyword_mode or "overlap",
            },
            "selection": {"budget": int(budget), "top_k": int(top_k)},
            "tokenizer": {"mode": "tiktoken", "encoding": "cl100k_base"},
        }
    )


def _build_baseline_result(
    query: dict[str, Any],
    method: str,
    cfg: AuditConfig,
    counter: TokenCounter,
    *,
    seed: int = 0,
) -> AuditResult:
    """Build an AuditResult-shaped object for a comparison baseline."""
    t0 = time.perf_counter()
    dense = load_dense_scores()
    dense_scores = dense.get(method, {}).get(query["query_id"])
    if method in {"dense_contriever", "dense_bge_m3"} and dense_scores is None:
        raise ValueError(f"{method} scores are not available; run scripts/run_dense.py first")
    scored = score_method(
        method,
        query,
        cfg,
        counter=counter,
        seed=seed,
        dense_scores=dense_scores,
    )
    greedy = select_greedy(
        scored, cfg.selection.budget, cfg.selection.top_k, min_score=cfg.scoring.min_score
    )
    overview = summarize_selection(
        scored, cfg.selection.budget, cfg.selection.top_k, min_score=cfg.scoring.min_score
    )
    q_tokens = query_keywords(str(query["question"]))
    overview.update(
        {
            "question": query["question"],
            "query_keywords": q_tokens,
            "query_keyword_count": len(q_tokens),
            "alpha": cfg.scoring.alpha,
            "beta": round(cfg.scoring.beta, 12),
            "half_life_days": cfg.scoring.half_life_days,
            "keyword_mode": cfg.scoring.keyword_mode,
            "min_score": cfg.scoring.min_score,
            "token_min": min((c.token_count for c in scored), default=0),
            "token_max": max((c.token_count for c in scored), default=0),
            "token_mean": round(sum(c.token_count for c in scored) / len(scored), 3)
            if scored
            else 0.0,
            "warning_counts": {},
            "method": method,
            "method_label": method_label(method),
        }
    )
    same = compare_greedy_dp(scored, cfg.selection.budget, cfg.selection.top_k, enforce_k=True)
    bonly = compare_greedy_dp(scored, cfg.selection.budget, cfg.selection.top_k, enforce_k=False)
    dp_reference = {
        "note": (
            "DP objective maximises the sum of the selected method's scores under "
            "the budget (and K for the primary reference); it is not a relevance optimum."
        ),
        "same_constraints": same,
        "budget_only": bonly,
    }
    qid = str(query["query_id"])
    digest = hashlib.sha256(
        json.dumps(
            {
                "query_id": qid,
                "method": method,
                "config": cfg.to_dict(),
                "seed": seed,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return AuditResult(
        audit_id=f"mia-{digest}",
        generated_at=datetime.now(UTC),
        config=cfg.to_dict(),
        input_meta=AuditInputMeta(memory_count=len(query["candidates"])),
        dialog={
            "conversation_id": query.get("conversation_id", ""),
            "query_id": qid,
            "question": query["question"],
            "time_reference": query.get("time_reference"),
            "n_turns": 0,
            "first_turn_time": None,
            "last_turn_time": None,
            "query_keywords": q_tokens,
        },
        tokenizer=counter.describe(),
        environment=environment_info(),
        candidates=scored,
        overview=overview,
        warnings=[],
        dp_reference=dp_reference,
        runtime_ms=round((time.perf_counter() - t0) * 1000, 3),
    )


def _query_to_dialog_memory(query: dict[str, Any]) -> tuple[Dialog, list[Memory]]:
    ref = parse_datetime(query.get("time_reference"))
    if ref is None:
        raise ValueError("benchmark query has invalid time_reference")
    dialog = Dialog(
        conversation_id=str(query.get("conversation_id", "")),
        query_id=str(query["query_id"]),
        question=str(query["question"]),
        time_reference=ref,
    )
    memories: list[Memory] = []
    for c in query["candidates"]:
        created = parse_datetime(c.get("created_at")) if c.get("created_at") else None
        metadata = dict(c.get("metadata") or {})
        if c.get("created_at") and created is None:
            metadata["_time_anomaly"] = "invalid_created_at"
        memories.append(
            Memory(
                memory_id=str(c["memory_id"]),
                text=str(c["text"]),
                created_at=created,
                source_ids=list(c.get("source_ids") or []),
                metadata=metadata,
            )
        )
    return dialog, memories


def run_query_audit(
    query_id: str,
    *,
    method: str = "mia_lite",
    budget: int = 200,
    top_k: int = 10,
    alpha: float = 0.8,
    half_life: float = 30.0,
    keyword_mode: str = "overlap",
    seed: int = 0,
) -> dict[str, Any]:
    query = get_query(query_id)
    if query is None:
        raise KeyError(f"unknown query_id: {query_id}")
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    cfg = _config_from_request(
        budget=budget,
        top_k=top_k,
        alpha=alpha,
        half_life=half_life,
        keyword_mode=keyword_mode,
    )
    counter = TokenCounter("tiktoken", "cl100k_base")
    labels = {str(c["memory_id"]): int(c.get("label", 0)) for c in query["candidates"]}
    if method == "mia_lite":
        dialog, memories = _query_to_dialog_memory(query)
        result = run_audit(
            dialog,
            memories,
            cfg,
            counter=counter,
            input_meta=AuditInputMeta(memory_count=len(memories)),
        )
    else:
        result = _build_baseline_result(query, method, cfg, counter, seed=seed)
    payload = result.to_dict()
    for c in payload["candidates"]:
        c["silver_label"] = labels.get(c["memory_id"], 0)
    payload["method"] = method
    payload["method_label"] = method_label(method)
    payload["report_markdown"] = render_audit_markdown(result)
    payload["report_html"] = render_audit_html(result)
    payload["query"] = {
        "query_id": query["query_id"],
        "dataset": query["dataset"],
        "question_type": query.get("question_type", ""),
        "question": query["question"],
        "answer": query.get("answer", ""),
        "time_reference": query.get("time_reference"),
    }
    return payload


def run_custom_audit(
    dialog_obj: Any,
    memory_obj: Any,
    *,
    budget: int = 200,
    top_k: int = 10,
    alpha: float = 0.8,
    half_life: float = 30.0,
    keyword_mode: str = "overlap",
) -> dict[str, Any]:
    from .audit import audit_dicts

    cfg = _config_from_request(
        budget=budget,
        top_k=top_k,
        alpha=alpha,
        half_life=half_life,
        keyword_mode=keyword_mode,
    )
    result = audit_dicts(dialog_obj, memory_obj, config=cfg)
    payload = result.to_dict()
    payload["method"] = "mia_lite"
    payload["method_label"] = method_label("mia_lite")
    payload["report_markdown"] = render_audit_markdown(result)
    payload["report_html"] = render_audit_html(result)
    return payload
