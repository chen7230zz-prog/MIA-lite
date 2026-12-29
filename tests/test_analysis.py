from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mia_lite.analysis import compute_stats


def make_per_query(path: Path, n: int = 20) -> None:
    rows = []
    for i in range(n):
        base = {
            "query_id": f"q{i:02d}",
            "dataset": "locomo" if i % 2 == 0 else "longmemeval",
            "question_type": "temporal",
            "budget": 200,
            "top_k": 10,
            "panel": "main",
        }
        for method, shift in [
            ("mia_lite", 0.10),
            ("random", 0.0),
            ("recency", 0.02),
            ("keyword", 0.05),
            ("bm25", 0.07),
        ]:
            ndcg = min(1.0, 0.5 + shift + (i % 5) * 0.01)
            rows.append(
                {
                    **base,
                    "method": method,
                    "seed": "mean20" if method == "random" else 0,
                    "ndcg": ndcg,
                    "recall": ndcg,
                    "precision": ndcg,
                    "utilization": 0.8,
                    "e_rel": 1 - ndcg,
                    "i_irr": 1 - ndcg,
                    "selected_count": 5,
                    "tokens_used": 100,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_compute_stats_outputs_and_significance(tmp_path):
    path = tmp_path / "per_query.csv"
    make_per_query(path, n=30)
    out = tmp_path / "stats"
    summary = compute_stats(path, out, primary_budget=200, primary_k=10)
    for name in [
        "wilcoxon_primary.csv",
        "bootstrap_ci_primary.csv",
        "wilcoxon_budget.csv",
        "wilcoxon_k.csv",
        "stats_summary.json",
    ]:
        assert (out / name).exists(), name
    w = pd.read_csv(out / "wilcoxon_primary.csv")
    assert set(w["dataset"]) == {"ALL", "locomo", "longmemeval"}
    assert "p_holm" in w and "cliff_delta" in w and "rank_biserial" in w
    all_ndcg = w[(w["dataset"] == "ALL") & (w["metric"] == "ndcg")]
    assert set(all_ndcg["method_b"]) == {"random", "recency", "keyword", "bm25"}
    # MIA is shifted upward by construction
    assert (all_ndcg["mean_diff"] > 0).all()
    assert (all_ndcg["p_holm"] < 0.05).any()
    assert summary["n_queries"] == 30
    assert summary["n_comparisons_primary"] == len(w)
    ci = pd.read_csv(out / "bootstrap_ci_primary.csv")
    assert set(ci["method"]) == {"random", "recency", "keyword", "bm25", "mia_lite"}
    assert (ci["ci_low"] <= ci["mean"]).all()
    assert (ci["mean"] <= ci["ci_high"]).all()
    budget = pd.read_csv(out / "wilcoxon_budget.csv")
    assert set(budget["budget"]) == {200}
    assert json.loads((out / "stats_summary.json").read_text(encoding="utf-8"))["n_significant_holm_005"] >= 1
