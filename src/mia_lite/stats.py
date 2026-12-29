"""Paired statistical testing, effect sizes, bootstrap CIs and Holm correction."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy import stats as scipy_stats

from .metrics import bootstrap_paired_diff_ci


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta with the standard cross-pair definition.

    delta = P(X > Y) - P(X < Y), computed over all n_a * n_b pairs.  Values in
    [-1, 1]; positive means method A tends to score higher than method B.
    """
    x = np.asarray([v for v in a if v is not None and not np.isnan(v)], dtype=float)
    y = np.asarray([v for v in b if v is not None and not np.isnan(v)], dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    gt = int(np.sum(diff > 0))
    lt = int(np.sum(diff < 0))
    return float((gt - lt) / (x.size * y.size))


def paired_rank_biserial(diff: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation from paired differences.

    Positive means the first method tends to be larger.  Zero differences are
    discarded following the Wilcoxon convention.
    """
    d = np.asarray([v for v in diff if v is not None and not np.isnan(v)], dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = scipy_stats.rankdata(np.abs(d))
    r_pos = float(ranks[d > 0].sum())
    r_neg = float(ranks[d < 0].sum())
    denom = r_pos + r_neg
    return float((r_pos - r_neg) / denom) if denom > 0 else 0.0


def effect_size_label(delta: float) -> str:
    """Conventional thresholds for Cliff's delta (Romano et al., 2006)."""
    if delta is None or math.isnan(delta):
        return "NA"
    ad = abs(delta)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def paired_tests(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 20260101,
) -> dict[str, object]:
    """Two-sided Wilcoxon signed-rank test plus effect sizes and bootstrap CI."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = int(x.size)
    if n == 0:
        return {
            "n": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "wilcoxon_stat": float("nan"),
            "p_value": float("nan"),
            "cliff_delta": float("nan"),
            "rank_biserial": float("nan"),
            "effect_label": "NA",
            "diff_ci_low": float("nan"),
            "diff_ci_high": float("nan"),
        }
    diff = x - y
    if np.allclose(diff, 0.0):
        stat, p = 0.0, 1.0
    else:
        try:
            res = scipy_stats.wilcoxon(
                diff, alternative="two-sided", zero_method="wilcox", correction=False
            )
            stat, p = float(res.statistic), float(res.pvalue)
        except ValueError:
            stat, p = float("nan"), 1.0
    lo, hi = bootstrap_paired_diff_ci(x, y, n_boot=n_boot, seed=seed)
    delta = cliffs_delta(x, y)
    rb = paired_rank_biserial(diff)
    return {
        "n": n,
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": stat,
        "p_value": p,
        "cliff_delta": delta,
        "rank_biserial": rb,
        "effect_label": effect_size_label(delta),
        "diff_ci_low": lo,
        "diff_ci_high": hi,
    }


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    p = list(p_values)
    m = len(p)
    order = sorted(range(m), key=lambda i: (math.inf if p[i] is None or math.isnan(p[i]) else p[i]))
    adjusted = [float("nan")] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = p[idx]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            adjusted[idx] = float("nan")
            continue
        adj = min(1.0, (m - rank) * float(val))
        running = max(running, adj)
        adjusted[idx] = running
    return adjusted


def format_p(p: float) -> str:
    """Compact p-value formatting for tables."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"
