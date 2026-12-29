"""Paired inference for the main comparison: Wilcoxon, effect sizes, Holm."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import summarize_values
from .stats import holm_adjust, paired_tests

BASELINES = [
    "random",
    "recency",
    "keyword",
    "bm25",
    "dense_contriever",
    "dense_bge_m3",
]
PRIMARY_METRICS = ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]
DATASETS = ["ALL", "locomo", "longmemeval", "perltqa"]


def load_per_query(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def _present_methods(df: pd.DataFrame) -> list[str]:
    present = set(df["method"].unique())
    return [m for m in BASELINES if m in present] + (["mia_lite"] if "mia_lite" in present else [])


def _paired_block(
    sub: pd.DataFrame,
    *,
    group_label: str,
    metric: str,
    methods: Sequence[str],
    seed: int = 20260101,
) -> list[dict[str, Any]]:
    if "mia_lite" not in methods:
        return []
    pivot = sub.pivot_table(index="query_id", columns="method", values=metric, aggfunc="mean")
    if "mia_lite" not in pivot.columns:
        return []
    rows: list[dict[str, Any]] = []
    for baseline in BASELINES:
        if baseline not in pivot.columns:
            continue
        a = pivot["mia_lite"].to_numpy(dtype=float)
        b = pivot[baseline].to_numpy(dtype=float)
        mask = ~(np.isnan(a) | np.isnan(b))
        a, b = a[mask], b[mask]
        if a.size == 0:
            continue
        res = paired_tests(a, b, n_boot=1000, seed=seed)
        rows.append(
            {
                "dataset": group_label,
                "metric": metric,
                "method_a": "mia_lite",
                "method_b": baseline,
                "n": res["n"],
                "mean_a": res["mean_a"],
                "mean_b": res["mean_b"],
                "mean_diff": res["mean_diff"],
                "median_diff": res["median_diff"],
                "diff_ci_low": res["diff_ci_low"],
                "diff_ci_high": res["diff_ci_high"],
                "wilcoxon_stat": res["wilcoxon_stat"],
                "p_raw": res["p_value"],
                "cliff_delta": res["cliff_delta"],
                "effect_label": res["effect_label"],
                "rank_biserial": res["rank_biserial"],
            }
        )
    # Holm within this block
    if rows:
        pvals = [r["p_raw"] for r in rows]
        adjusted = holm_adjust(pvals)
        for r, p_adj in zip(rows, adjusted):
            r["p_holm"] = p_adj
            r["significant_holm_005"] = bool(p_adj < 0.05)
            r["direction"] = (
                "mia_better" if r["mean_diff"] > 0 else ("mia_worse" if r["mean_diff"] < 0 else "tie")
            )
    return rows


def compute_stats(
    per_query_path: str | Path,
    out_dir: str | Path,
    *,
    primary_budget: int = 200,
    primary_k: int = 10,
    seed: int = 20260101,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_per_query(per_query_path)
    methods = _present_methods(df)

    # Primary condition: B=200, K=10, panel main
    primary = df[
        (df["budget"] == primary_budget)
        & (df["top_k"] == primary_k)
        & (df.get("panel", "main") == "main")
    ].copy()
    if primary.empty:
        primary = df[(df["budget"] == primary_budget) & (df["top_k"] == primary_k)].copy()

    wilcoxon_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        sub = primary if dataset == "ALL" else primary[primary["dataset"] == dataset]
        if sub.empty:
            continue
        for metric in PRIMARY_METRICS:
            wilcoxon_rows.extend(
                _paired_block(sub, group_label=dataset, metric=metric, methods=methods, seed=seed)
            )
    wilcoxon = pd.DataFrame(wilcoxon_rows)
    if not wilcoxon.empty:
        # Round for stable CSV presentation
        for col in [
            "mean_a", "mean_b", "mean_diff", "median_diff", "diff_ci_low", "diff_ci_high",
            "p_raw", "p_holm", "cliff_delta", "rank_biserial",
        ]:
            wilcoxon[col] = wilcoxon[col].astype(float).round(10)
    wilcoxon.to_csv(out / "wilcoxon_primary.csv", index=False, encoding="utf-8-sig")

    # Bootstrap CI for each method x dataset x metric at primary condition
    ci_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        sub = primary if dataset == "ALL" else primary[primary["dataset"] == dataset]
        if sub.empty:
            continue
        for method in methods:
            g = sub[sub["method"] == method]
            if g.empty:
                continue
            for metric in PRIMARY_METRICS:
                vals = g[metric].dropna().tolist()
                if not vals:
                    continue
                s = summarize_values(vals, n_boot=1000, seed=seed)
                ci_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "metric": metric,
                        "n": s["n"],
                        "mean": s["mean"],
                        "std": s["std"],
                        "ci_low": s["ci_low"],
                        "ci_high": s["ci_high"],
                    }
                )
    pd.DataFrame(ci_rows).to_csv(out / "bootstrap_ci_primary.csv", index=False, encoding="utf-8-sig")

    # Budget-wise nDCG/Recall comparisons (overall, K=10)
    budget_rows: list[dict[str, Any]] = []
    for budget, g in df[df["top_k"] == primary_k].groupby("budget"):
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            budget_rows.extend(
                _paired_block(g, group_label=f"B={int(budget)}", metric=metric, methods=methods, seed=seed)
            )
    budget_df = pd.DataFrame(budget_rows)
    if not budget_df.empty:
        budget_df["budget"] = budget_df["dataset"].str.replace("B=", "", regex=False).astype(int)
        budget_df = budget_df.rename(columns={"dataset": "budget_label"})
        budget_df.to_csv(out / "wilcoxon_budget.csv", index=False, encoding="utf-8-sig")

    # K sensitivity at B=200 (overall)
    k_rows: list[dict[str, Any]] = []
    for k, g in df[df["budget"] == primary_budget].groupby("top_k"):
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            k_rows.extend(
                _paired_block(g, group_label=f"K={int(k)}", metric=metric, methods=methods, seed=seed)
            )
    k_df = pd.DataFrame(k_rows)
    if not k_df.empty:
        k_df["top_k"] = k_df["dataset"].str.replace("K=", "", regex=False).astype(int)
        k_df = k_df.rename(columns={"dataset": "k_label"})
        k_df.to_csv(out / "wilcoxon_k.csv", index=False, encoding="utf-8-sig")

    summary: dict[str, Any] = {
        "n_queries": int(primary["query_id"].nunique()),
        "primary_condition": {"budget": primary_budget, "top_k": primary_k},
        "methods": methods,
        "baselines": [m for m in methods if m != "mia_lite"],
        "n_comparisons_primary": len(wilcoxon),
        "n_significant_holm_005": int((wilcoxon["p_holm"] < 0.05).sum()) if not wilcoxon.empty else 0,
        "n_mia_better": int((wilcoxon["direction"] == "mia_better").sum()) if not wilcoxon.empty else 0,
        "n_mia_worse": int((wilcoxon["direction"] == "mia_worse").sum()) if not wilcoxon.empty else 0,
        "tests": {
            "paired_test": "two-sided Wilcoxon signed-rank (zero_method=wilcox, correction=False)",
            "effect_sizes": {
                "cliff_delta": "cross-pair Cliff's delta: P(X>Y)-P(X<Y) over all n_a*n_b pairs",
                "rank_biserial": "matched-pairs rank-biserial correlation on paired differences",
            },
            "bootstrap": "1000 query-level percentile bootstrap resamples, seed=20260101",
            "multiplicity": "Holm-Bonferroni within each (dataset, metric) block across baselines",
            "alpha": 0.05,
        },
        "caveats": [
            "Labels are evidence-grounded silver labels, not human annotations; p-values are conditional on this benchmark.",
            "Random uses the per-query mean over 20 seeds; seed variability is reported separately.",
            "Cliff's delta uses the standard cross-pair definition and is not a paired effect size; rank-biserial is reported for paired inference.",
        ],
        "files": {
            "primary": "wilcoxon_primary.csv",
            "bootstrap": "bootstrap_ci_primary.csv",
            "budget": "wilcoxon_budget.csv",
            "k": "wilcoxon_k.csv",
        },
    }
    (out / "stats_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
