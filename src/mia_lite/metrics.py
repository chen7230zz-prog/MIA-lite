"""Evaluation metrics for budget-constrained memory selection (Eq. 4-9).

All metrics are computed per query and then aggregated by macro-averaging over
queries.  Confidence intervals use a percentile bootstrap over queries.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

METRIC_NAMES = [
    "precision",
    "recall",
    "ndcg",
    "utilization",
    "e_rel",
    "i_irr",
    "selected_count",
    "tokens_used",
]

METRIC_LABELS = {
    "precision": "Precision@K",
    "recall": "Recall@K",
    "ndcg": "nDCG@K",
    "utilization": "预算利用率 U",
    "e_rel": "相关记忆淘汰率 E_rel",
    "i_irr": "不相关入选比例 I_irr",
    "selected_count": "入选条数",
    "tokens_used": "Token 使用量",
}


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    """DCG@K with graded gain (2^rel - 1) / log2(j + 1), j starting at 1."""
    if k <= 0:
        return 0.0
    return float(
        sum((2.0 ** float(g) - 1.0) / math.log2(j + 2) for j, g in enumerate(gains[:k]))
    )


def ndcg_at_k(selected_labels: Sequence[int], all_labels: Sequence[int], k: int) -> float:
    """nDCG@K with IDCG computed from all candidate labels sorted descending.

    Selected labels are in selection (score) order.  If fewer than K items were
    selected, missing positions contribute 0 gain; IDCG@K is still computed
    from the top-K labels of the full candidate set.
    """
    if k <= 0:
        return 0.0
    dcg = dcg_at_k([float(x) for x in selected_labels[:k]], k)
    ideal = sorted((int(x) for x in all_labels), reverse=True)[:k]
    idcg = dcg_at_k([float(x) for x in ideal], k)
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def evaluate_query(
    candidates: Sequence[dict[str, Any]],
    selected_ids: Sequence[str],
    budget: int,
    k: int,
    *,
    tokens_by_id: dict[str, int] | None = None,
) -> dict[str, float]:
    """Compute Eq. (4)-(9) and auxiliary counts for one query.

    ``candidates`` are dicts with at least ``memory_id``, ``label`` and
    ``token_count``.  ``selected_ids`` is ordered by selection rank.
    """
    labels = {str(c["memory_id"]): int(c.get("label", 0)) for c in candidates}
    tokens = {
        str(c["memory_id"]): int(c.get("token_count", 0)) for c in candidates
    }
    if tokens_by_id:
        tokens.update(tokens_by_id)
    selected = [str(x) for x in selected_ids if str(x) in labels][: max(0, int(k))]
    all_labels = list(labels.values())
    relevant = {mid for mid, lab in labels.items() if lab >= 1}
    hit = [mid for mid in selected if mid in relevant]
    n_sel = len(selected)
    n_hit = len(hit)
    n_rel = len(relevant)
    tokens_used = sum(tokens.get(mid, 0) for mid in selected)
    precision = n_hit / n_sel if n_sel else 0.0
    recall = n_hit / n_rel if n_rel else 0.0
    selected_labels = [labels[mid] for mid in selected]
    ndcg = ndcg_at_k(selected_labels, all_labels, int(k))
    utilization = tokens_used / budget if budget > 0 else 0.0
    e_rel = (n_rel - n_hit) / n_rel if n_rel else 0.0
    i_irr = (n_sel - n_hit) / n_sel if n_sel else 0.0
    return {
        "precision": round(precision, 8),
        "recall": round(recall, 8),
        "ndcg": round(ndcg, 8),
        "utilization": round(utilization, 8),
        "e_rel": round(e_rel, 8),
        "i_irr": round(i_irr, 8),
        "selected_count": float(n_sel),
        "tokens_used": float(tokens_used),
        "n_relevant": float(n_rel),
        "n_hit": float(n_hit),
        "n_selected": float(n_sel),
    }


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    n_boot: int = 1000,
    seed: int = 20260101,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of query-level values."""
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def bootstrap_paired_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 20260101,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for mean(a - b) using paired resampling."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if x.size == 0:
        return (float("nan"), float("nan"))
    diff = x - y
    if diff.size == 1:
        return (float(diff[0]), float(diff[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def summarize_values(values: Iterable[float], *, n_boot: int = 1000, seed: int = 20260101) -> dict[str, float]:
    """Mean, SD, median, quartiles, range and bootstrap 95% CI."""
    arr = np.asarray(
        [v for v in values if v is not None and not np.isnan(v)], dtype=float
    )
    if arr.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    lo, hi = bootstrap_mean_ci(arr, n_boot=n_boot, seed=seed)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "q1": float(np.quantile(arr, 0.25)),
        "q3": float(np.quantile(arr, 0.75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "ci_low": lo,
        "ci_high": hi,
    }


def aggregate_metrics(
    rows: Sequence[dict[str, Any]],
    metrics: Sequence[str] = METRIC_NAMES,
    *,
    n_boot: int = 1000,
    seed: int = 20260101,
) -> list[dict[str, Any]]:
    """Aggregate rows into mean/SD/median/CI records for each metric."""
    out: list[dict[str, Any]] = []
    for metric in metrics:
        values = [r.get(metric) for r in rows if r.get(metric) is not None]
        summary = summarize_values(values, n_boot=n_boot, seed=seed)
        out.append({"metric": metric, **summary})
    return out
