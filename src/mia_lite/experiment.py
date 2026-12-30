"""Main comparison, ablation, and full-pool experiments for MemAudit-Lite.

The module is deliberately explicit: every score comes from the same public
functions used by the CLI, and every metric comes from ``evaluate_query``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .audit import environment_info
from .config import AuditConfig, config_from_dict
from .methods import (
    RANDOM_SEEDS,
    score_method,
)
from .metrics import METRIC_NAMES, evaluate_query
from .selection import (
    compare_greedy_dp,
    select_greedy,
)
from .token_count import TokenCounter

DEFAULT_SEED = 20260101
MAIN_BUDGETS = [80, 200, 300, 500, 1000]
MAIN_K = 10
K_SENSITIVITY = [5, 10, 20]
PRIMARY_BUDGET = 200
PRIMARY_K = 10
MIA_ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]
MIA_HALF_LIVES = [7, 14, 30, 60, 90]
BM25_K1_GRID = [1.2, 1.5, 2.0]
BM25_B_GRID = [0.5, 0.75, 0.9]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    queries: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def assign_folds(
    queries: Sequence[dict[str, Any]],
    *,
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, int]:
    """Stratified fold assignment by (dataset, question_type), deterministic."""
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for q in queries:
        strata[(str(q.get("dataset", "")), str(q.get("question_type", "unknown")))].append(
            str(q["query_id"])
        )
    rng = random.Random(seed)
    folds: dict[str, int] = {}
    offset = 0
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        for i, qid in enumerate(ids):
            folds[qid] = (offset + i) % n_folds
        offset = (offset + len(ids)) % n_folds
    return folds


def _base_config(budget: int, top_k: int) -> AuditConfig:
    return config_from_dict(
        {
            "scoring": {"alpha": 0.8, "half_life_days": 30.0, "keyword_mode": "overlap"},
            "selection": {"budget": budget, "top_k": top_k},
        }
    )


def evaluate_method(
    method: str,
    query: dict[str, Any],
    config: AuditConfig,
    counter: TokenCounter,
    *,
    seed: int = 0,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    dense_scores: dict[str, float] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Score -> greedy select -> metrics for one query and one method."""
    if method == "mia_lite":
        scored = score_method("mia_lite", query, config, counter=counter)
    elif method == "random":
        scored = score_method("random", query, config, counter=counter, seed=seed)
    elif method == "recency":
        scored = score_method("recency", query, config, counter=counter)
    elif method == "keyword":
        scored = score_method("keyword", query, config, counter=counter)
    elif method == "bm25":
        scored = score_method(
            "bm25", query, config, counter=counter, bm25_k1=bm25_k1, bm25_b=bm25_b
        )
    elif method in {"dense_contriever", "dense_bge_m3"}:
        scored = score_method(
            method, query, config, counter=counter, dense_scores=dense_scores
        )
    else:
        raise ValueError(f"unknown method {method}")
    greedy = select_greedy(
        scored,
        config.selection.budget,
        config.selection.top_k,
        min_score=config.scoring.min_score,
    )
    metrics = evaluate_query(
        query["candidates"],
        greedy.selected_ids,
        config.selection.budget,
        config.selection.top_k,
    )
    # Rejection-reason composition (useful for RQ2/RQ3 and error accounting).
    counts: dict[str, int] = {}
    for item in scored:
        counts[item.reason] = counts.get(item.reason, 0) + 1
    metrics.update(
        {
            "n_relevance_insufficient": float(counts.get("relevance_insufficient", 0)),
            "n_single_item_over_budget": float(counts.get("single_item_over_budget", 0)),
            "n_k_cap": float(counts.get("k_cap", 0)),
            "n_budget_exceeded": float(counts.get("budget_exceeded", 0)),
        }
    )
    return metrics, greedy.selected_ids


def tune_mia(
    train_queries: Sequence[dict[str, Any]],
    counter: TokenCounter,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Grid-search MIA alpha and half-life on a training fold (B=200, K=10)."""
    rows: list[dict[str, Any]] = []
    for alpha in MIA_ALPHAS:
        for h in MIA_HALF_LIVES:
            cfg = _base_config(PRIMARY_BUDGET, PRIMARY_K).with_overrides(
                alpha=alpha, half_life_days=h, keyword_mode="overlap"
            )
            ndcgs: list[float] = []
            recalls: list[float] = []
            for q in train_queries:
                m, _ = evaluate_method("mia_lite", q, cfg, counter)
                ndcgs.append(float(m["ndcg"]))
                recalls.append(float(m["recall"]))
            rows.append(
                {
                    "alpha": alpha,
                    "half_life_days": h,
                    "train_ndcg": float(np.mean(ndcgs)),
                    "train_recall": float(np.mean(recalls)),
                }
            )
    # deterministic tie-break: closer to the proposal defaults, then lower alpha/H
    rows.sort(
        key=lambda r: (
            -round(r["train_ndcg"], 10),
            -round(r["train_recall"], 10),
            abs(r["alpha"] - 0.8),
            abs(r["half_life_days"] - 30.0),
            r["alpha"],
            r["half_life_days"],
        )
    )
    best = rows[0]
    return {
        "alpha": best["alpha"],
        "half_life_days": best["half_life_days"],
        "train_ndcg": best["train_ndcg"],
        "train_recall": best["train_recall"],
        "grid": rows,
    }


def tune_bm25(
    train_queries: Sequence[dict[str, Any]],
    config: AuditConfig,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Grid-search BM25 k1/b on a training fold (B=200, K=10)."""
    rows: list[dict[str, Any]] = []
    for k1 in BM25_K1_GRID:
        for b in BM25_B_GRID:
            ndcgs: list[float] = []
            recalls: list[float] = []
            for q in train_queries:
                m, _ = evaluate_method(
                    "bm25", q, config, counter, bm25_k1=k1, bm25_b=b
                )
                ndcgs.append(float(m["ndcg"]))
                recalls.append(float(m["recall"]))
            rows.append(
                {
                    "k1": k1,
                    "b": b,
                    "train_ndcg": float(np.mean(ndcgs)),
                    "train_recall": float(np.mean(recalls)),
                }
            )
    rows.sort(
        key=lambda r: (
            -round(r["train_ndcg"], 10),
            -round(r["train_recall"], 10),
            abs(r["k1"] - 1.5),
            abs(r["b"] - 0.75),
            r["k1"],
            r["b"],
        )
    )
    best = rows[0]
    return {
        "k1": best["k1"],
        "b": best["b"],
        "train_ndcg": best["train_ndcg"],
        "train_recall": best["train_recall"],
        "grid": rows,
    }


def load_dense_scores(dense_dir: str | Path) -> dict[str, dict[str, dict[str, float]]]:
    """Load available dense score files; returns method -> query -> memory -> score."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    mapping = {
        "dense_contriever": "scores_contriever.json",
        "dense_bge_m3": "scores_bge_m3.json",
    }
    base = Path(dense_dir)
    for method, filename in mapping.items():
        p = base / filename
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out[method] = data.get("scores", {})
        except Exception:  # pragma: no cover - corrupt optional artefact
            continue
    return out


def _aggregate_dataframe(
    rows: Sequence[dict[str, Any]],
    *,
    group_cols: Sequence[str],
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out: list[dict[str, Any]] = []
    for key, g in df.groupby(list(group_cols), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(group_cols, key))
        for metric in METRIC_NAMES:
            if metric not in g:
                continue
            values = g[metric].dropna().tolist()
            if not values:
                continue
            from .metrics import summarize_values

            s = summarize_values(values, n_boot=n_boot, seed=seed)
            out.append(
                {
                    **base,
                    "metric": metric,
                    "n": s["n"],
                    "mean": s["mean"],
                    "std": s["std"],
                    "median": s["median"],
                    "q1": s["q1"],
                    "q3": s["q3"],
                    "min": s["min"],
                    "max": s["max"],
                    "ci_low": s["ci_low"],
                    "ci_high": s["ci_high"],
                }
            )
    return pd.DataFrame(out)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_main_experiment(
    benchmark_path: str | Path,
    out_dir: str | Path,
    *,
    dense_dir: str | Path = "results/dense",
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
    limit: int | None = None,
    tuner: str = "cv",
) -> dict[str, Any]:
    """Run the 5-fold main comparison and write per-query/summary artefacts."""
    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queries = load_benchmark(benchmark_path)
    if limit:
        queries = queries[: int(limit)]
    folds = assign_folds(queries, n_folds=n_folds, seed=seed)
    _write_json(out / "folds.json", folds)

    dense_all = load_dense_scores(dense_dir)
    available_dense = [m for m in ["dense_contriever", "dense_bge_m3"] if m in dense_all]
    dense_coverage: dict[str, int] = {}
    for m in available_dense:
        dense_coverage[m] = sum(1 for q in queries if q["query_id"] in dense_all[m])
    dense_methods = [m for m in available_dense if dense_coverage[m] == len(queries)]

    counter = TokenCounter("tiktoken", "cl100k_base")
    conditions: list[tuple[int, int, str]] = [
        (b, MAIN_K, "main") for b in MAIN_BUDGETS
    ] + [(PRIMARY_BUDGET, k, "k_sensitivity") for k in K_SENSITIVITY if k != MAIN_K]

    per_query_rows: list[dict[str, Any]] = []
    random_seed_rows: list[dict[str, Any]] = []
    fold_param_rows: list[dict[str, Any]] = []
    dp_rows: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []

    for fold in range(n_folds):
        fold_t0 = time.perf_counter()
        train_q = [q for q in queries if folds[q["query_id"]] != fold]
        val_q = [q for q in queries if folds[q["query_id"]] == fold]
        if tuner == "cv":
            mia_tuned = tune_mia(train_q, counter, seed=seed + fold)
            bm25_tuned = tune_bm25(train_q, _base_config(PRIMARY_BUDGET, PRIMARY_K), counter)
        else:
            mia_tuned = {
                "alpha": 0.8,
                "half_life_days": 30.0,
                "train_ndcg": float("nan"),
                "train_recall": float("nan"),
                "grid": [],
            }
            bm25_tuned = {
                "k1": 1.5,
                "b": 0.75,
                "train_ndcg": float("nan"),
                "train_recall": float("nan"),
                "grid": [],
            }
        fold_param_rows.append(
            {
                "fold": fold,
                "train_n": len(train_q),
                "val_n": len(val_q),
                "mia_alpha": mia_tuned["alpha"],
                "mia_half_life": mia_tuned["half_life_days"],
                "mia_train_ndcg": round(mia_tuned["train_ndcg"], 8),
                "mia_train_recall": round(mia_tuned["train_recall"], 8),
                "bm25_k1": bm25_tuned["k1"],
                "bm25_b": bm25_tuned["b"],
                "bm25_train_ndcg": round(bm25_tuned["train_ndcg"], 8),
                "bm25_train_recall": round(bm25_tuned["train_recall"], 8),
            }
        )
        # Save full tuning grids for auditability
        _write_json(
            out / "tuning" / f"fold_{fold}_mia_grid.json",
            {"fold": fold, "grid": mia_tuned["grid"]},
        )
        _write_json(
            out / "tuning" / f"fold_{fold}_bm25_grid.json",
            {"fold": fold, "grid": bm25_tuned["grid"]},
        )

        for q in val_q:
            qid = q["query_id"]
            base_meta = {
                "query_id": qid,
                "dataset": q["dataset"],
                "question_type": q.get("question_type", ""),
                "fold": fold,
            }
            for budget, top_k, panel in conditions:
                cfg = _base_config(budget, top_k)
                mia_cfg = cfg.with_overrides(
                    alpha=mia_tuned["alpha"],
                    half_life_days=mia_tuned["half_life_days"],
                    keyword_mode="overlap",
                )
                # Random: 20 seeds, per-query mean used for paired tests
                seed_metrics: list[dict[str, Any]] = []
                for s in RANDOM_SEEDS:
                    m, _ = evaluate_method("random", q, cfg, counter, seed=s)
                    seed_metrics.append(m)
                    random_seed_rows.append(
                        {
                            **base_meta,
                            "budget": budget,
                            "top_k": top_k,
                            "seed": s,
                            **m,
                        }
                    )
                mean_m = {
                    k: float(np.mean([m[k] for m in seed_metrics])) for k in METRIC_NAMES
                }
                row = {
                    **base_meta,
                    "method": "random",
                    "budget": budget,
                    "top_k": top_k,
                    "panel": panel,
                    "seed": "mean20",
                    "seed_count": len(RANDOM_SEEDS),
                    **mean_m,
                    "seed_sd_ndcg": float(np.std([m["ndcg"] for m in seed_metrics], ddof=1)),
                    "seed_sd_recall": float(np.std([m["recall"] for m in seed_metrics], ddof=1)),
                    "seed_sd_precision": float(np.std([m["precision"] for m in seed_metrics], ddof=1)),
                    "selected_ids": "",
                }
                per_query_rows.append(row)

                for method in ["recency", "keyword", "bm25"] + dense_methods + ["mia_lite"]:
                    if method == "bm25":
                        m, sel = evaluate_method(
                            "bm25",
                            q,
                            cfg,
                            counter,
                            bm25_k1=bm25_tuned["k1"],
                            bm25_b=bm25_tuned["b"],
                        )
                    elif method == "mia_lite":
                        m, sel = evaluate_method("mia_lite", q, mia_cfg, counter)
                    elif method in {"dense_contriever", "dense_bge_m3"}:
                        m, sel = evaluate_method(
                            method,
                            q,
                            cfg,
                            counter,
                            dense_scores=dense_all[method][qid],
                        )
                    else:
                        m, sel = evaluate_method(method, q, cfg, counter)
                    per_query_rows.append(
                        {
                            **base_meta,
                            "method": method,
                            "budget": budget,
                            "top_k": top_k,
                            "panel": panel,
                            "seed": 0,
                            "seed_count": 1,
                            **m,
                            "selected_ids": ";".join(sel),
                        }
                    )
            # DP reference at primary condition (B=200, K=10) for MIA
            cfg_primary = _base_config(PRIMARY_BUDGET, PRIMARY_K)
            mia_primary = cfg_primary.with_overrides(
                alpha=mia_tuned["alpha"],
                half_life_days=mia_tuned["half_life_days"],
                keyword_mode="overlap",
            )
            scored = score_method("mia_lite", q, mia_primary, counter=counter)
            for enforce_k in [True, False]:
                cmp = compare_greedy_dp(
                    scored, PRIMARY_BUDGET, PRIMARY_K, enforce_k=enforce_k
                )
                dp_rows.append(
                    {
                        "query_id": qid,
                        "dataset": q["dataset"],
                        "question_type": q.get("question_type", ""),
                        "fold": fold,
                        "enforce_k": enforce_k,
                        **{k: v for k, v in cmp.items() if k not in {"greedy_ids", "dp_ids"}},
                    }
                )
        timing.append(
            {
                "fold": fold,
                "seconds": round(time.perf_counter() - fold_t0, 3),
                "train_n": len(train_q),
                "val_n": len(val_q),
            }
        )
        print(
            f"[fold {fold}] train={len(train_q)} val={len(val_q)} "
            f"MIA(a={mia_tuned['alpha']},H={mia_tuned['half_life_days']}) "
            f"BM25(k1={bm25_tuned['k1']},b={bm25_tuned['b']}) "
            f"{timing[-1]['seconds']}s",
            flush=True,
        )

    # Persist raw rows
    _write_csv(out / "per_query.csv", per_query_rows)
    _write_csv(out / "random_per_seed.csv", random_seed_rows)
    _write_csv(out / "fold_params.csv", fold_param_rows)
    _write_csv(out / "dp_reference_per_query.csv", dp_rows)

    # Summaries
    summary_df = _aggregate_dataframe(
        per_query_rows,
        group_cols=["method", "dataset", "budget", "top_k", "panel"],
        n_boot=1000,
        seed=seed,
    )
    # Add ALL-dataset rows
    all_df = _aggregate_dataframe(
        per_query_rows,
        group_cols=["method", "budget", "top_k", "panel"],
        n_boot=1000,
        seed=seed,
    )
    if not all_df.empty:
        all_df.insert(1, "dataset", "ALL")
    summary_df = pd.concat([all_df, summary_df], ignore_index=True)
    summary_df.to_csv(out / "main_summary.csv", index=False, encoding="utf-8-sig")

    # Budget and K sensitivity tables (overall)
    budget_df = summary_df[
        (summary_df["dataset"] == "ALL")
        & (summary_df["panel"] == "main")
        & (summary_df["top_k"] == MAIN_K)
    ].copy()
    budget_df.to_csv(out / "budget_summary.csv", index=False, encoding="utf-8-sig")
    k_df = summary_df[
        (summary_df["dataset"] == "ALL") & (summary_df["budget"] == PRIMARY_BUDGET)
    ].copy()
    k_df.to_csv(out / "k_sensitivity.csv", index=False, encoding="utf-8-sig")

    # Random seed variability (overall per seed)
    if random_seed_rows:
        rdf = pd.DataFrame(random_seed_rows)
        per_seed = (
            rdf.groupby(["seed", "budget", "top_k"])[METRIC_NAMES]
            .mean()
            .reset_index()
        )
        per_seed.to_csv(out / "random_seed_overall.csv", index=False, encoding="utf-8-sig")
        seed_agg = (
            per_seed.groupby(["budget", "top_k"])[METRIC_NAMES]
            .agg(["mean", "std"])
            .reset_index()
        )
        seed_agg.columns = [
            "_".join([str(c) for c in col if str(c) != ""]) if isinstance(col, tuple) else col
            for col in seed_agg.columns
        ]
        seed_agg.to_csv(out / "random_seed_variability.csv", index=False, encoding="utf-8-sig")

    # DP summary
    dp_summary: dict[str, Any] = {}
    if dp_rows:
        ddf = pd.DataFrame(dp_rows)
        for enforce_k, g in ddf.groupby("enforce_k"):
            name = "same_constraints" if enforce_k else "budget_only"
            dp_summary[name] = {
                "n": len(g),
                "mean_greedy_score": float(g["greedy_score"].mean()),
                "mean_dp_score": float(g["dp_score"].mean()),
                "mean_gap_abs": float(g["gap_abs"].mean()),
                "mean_gap_rel": float(g["gap_rel"].mean()),
                "median_gap_rel": float(g["gap_rel"].median()),
                "p95_gap_rel": float(np.quantile(g["gap_rel"], 0.95)),
                "max_gap_rel": float(g["gap_rel"].max()),
                "frac_positive_gap": float((g["gap_rel"] > 1e-12).mean()),
                "mean_jaccard": float(g["jaccard"].mean()),
                "mean_greedy_tokens": float(g["greedy_tokens"].mean()),
                "mean_dp_tokens": float(g["dp_tokens"].mean()),
                "mean_greedy_n": float(g["greedy_n"].mean()),
                "mean_dp_n": float(g["dp_n"].mean()),
                "all_greedy_feasible": bool(g["greedy_feasible"].all()),
                "all_dp_feasible": bool(g["dp_feasible"].all()),
            }
        _write_json(out / "dp_summary.json", dp_summary)

    manifest = {
        "schema": "mia-lite.experiment.v1",
        "experiment": "main_comparison",
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "mia_lite": __version__,
        "seed": seed,
        "n_queries": len(queries),
        "n_folds": n_folds,
        "tuner": tuner,
        "benchmark": {
            "path": str(benchmark_path),
            "sha256": sha256_file(benchmark_path),
        },
        "conditions": [
            {"budget": b, "top_k": k, "panel": p} for b, k, p in conditions
        ],
        "methods": ["random", "recency", "keyword", "bm25"] + dense_methods + ["mia_lite"],
        "dense_available": available_dense,
        "dense_coverage": dense_coverage,
        "tokenizer": counter.describe(),
        "environment": environment_info(),
        "timing": timing,
        "outputs": {},
    }
    _write_json(out / "run_manifest.json", manifest)

    # Quick console summary
    if not budget_df.empty:
        piv = budget_df.pivot_table(
            index="method", columns=["budget", "metric"], values="mean"
        )
        print("\nOverall mean nDCG@10 by budget:")
        if ("ndcg") in piv.columns.get_level_values(1):
            print(piv.xs("ndcg", axis=1, level=1).round(4).to_string())
    return {
        "out_dir": str(out),
        "n_queries": len(queries),
        "methods": manifest["methods"],
        "elapsed_seconds": manifest["elapsed_seconds"],
        "dp_summary": dp_summary,
    }


def run_ablation(
    benchmark_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    budgets: Sequence[int] = tuple(MAIN_BUDGETS),
    limit: int | None = None,
) -> dict[str, Any]:
    """Alpha x half-life grid, single-factor controls, and keyword variants."""
    t0 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queries = load_benchmark(benchmark_path)
    if limit:
        queries = queries[: int(limit)]
    counter = TokenCounter("tiktoken", "cl100k_base")

    grid_rows: list[dict[str, Any]] = []
    grid_per_query: list[dict[str, Any]] = []
    for alpha in MIA_ALPHAS:
        for h in MIA_HALF_LIVES:
            for budget in budgets:
                cfg = _base_config(budget, MAIN_K).with_overrides(
                    alpha=alpha, half_life_days=h, keyword_mode="overlap"
                )
                metric_rows: list[dict[str, Any]] = []
                for q in queries:
                    m, _ = evaluate_method("mia_lite", q, cfg, counter)
                    metric_rows.append(m)
                    grid_per_query.append(
                        {
                            "query_id": q["query_id"],
                            "dataset": q["dataset"],
                            "alpha": alpha,
                            "half_life_days": h,
                            "budget": budget,
                            "top_k": MAIN_K,
                            "ndcg": m["ndcg"],
                            "recall": m["recall"],
                            "precision": m["precision"],
                            "utilization": m["utilization"],
                            "e_rel": m["e_rel"],
                            "i_irr": m["i_irr"],
                            "selected_count": m["selected_count"],
                            "tokens_used": m["tokens_used"],
                        }
                    )
                agg = {
                    metric: float(np.mean([r[metric] for r in metric_rows]))
                    for metric in METRIC_NAMES
                }
                grid_rows.append(
                    {
                        "alpha": alpha,
                        "beta": round(1.0 - alpha, 12),
                        "half_life_days": h,
                        "budget": budget,
                        "top_k": MAIN_K,
                        **agg,
                    }
                )
            print(f"[ablation] alpha={alpha} H={h} done", flush=True)
    _write_csv(out / "grid_summary.csv", grid_rows)
    _write_csv(out / "grid_per_query.csv", grid_per_query)

    # Single-factor controls at the primary condition
    controls: list[dict[str, Any]] = []
    control_specs = [
        ("default (alpha=0.8, H=30)", 0.8, 30.0, "overlap"),
        ("keyword only (alpha=1.0)", 1.0, 30.0, "overlap"),
        ("recency only (alpha=0.0)", 0.0, 30.0, "overlap"),
        ("no time decay (H=1e9)", 0.8, 1e9, "overlap"),
    ]
    for name, alpha, h, mode in control_specs:
        cfg = _base_config(PRIMARY_BUDGET, PRIMARY_K).with_overrides(
            alpha=alpha, half_life_days=h, keyword_mode=mode, budget=PRIMARY_BUDGET, top_k=PRIMARY_K
        )
        rows: list[dict[str, Any]] = []
        for q in queries:
            m, _ = evaluate_method("mia_lite", q, cfg, counter)
            rows.append(m)
        controls.append(
            {
                "control": name,
                "alpha": alpha,
                "half_life_days": h,
                "budget": PRIMARY_BUDGET,
                "top_k": PRIMARY_K,
                **{metric: float(np.mean([r[metric] for r in rows])) for metric in METRIC_NAMES},
            }
        )
    _write_csv(out / "controls.csv", controls)

    # Keyword scoring variants (same alpha/H/B/K)
    variants: list[dict[str, Any]] = []
    for mode in ["overlap", "idf", "idf_len"]:
        cfg = _base_config(PRIMARY_BUDGET, PRIMARY_K).with_overrides(
            alpha=0.8, half_life_days=30.0, keyword_mode=mode
        )
        rows = []
        for q in queries:
            m, _ = evaluate_method("mia_lite", q, cfg, counter)
            rows.append(m)
        variants.append(
            {
                "keyword_mode": mode,
                "alpha": 0.8,
                "half_life_days": 30.0,
                "budget": PRIMARY_BUDGET,
                "top_k": PRIMARY_K,
                **{metric: float(np.mean([r[metric] for r in rows])) for metric in METRIC_NAMES},
            }
        )
    _write_csv(out / "keyword_variants.csv", variants)

    # Grid diagnostics at B=200: range, variance, best config
    grid_df = pd.DataFrame(grid_rows)
    b200 = grid_df[grid_df["budget"] == PRIMARY_BUDGET].copy()
    diagnostics: dict[str, Any] = {}
    for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
        vals = b200[metric].astype(float)
        diagnostics[metric] = {
            "min": float(vals.min()),
            "max": float(vals.max()),
            "range": float(vals.max() - vals.min()),
            "variance": float(vals.var(ddof=1)),
            "std": float(vals.std(ddof=1)),
        }
    best_row = b200.sort_values(
        ["ndcg", "recall", "alpha", "half_life_days"], ascending=[False, False, True, True]
    ).iloc[0]
    best = {
        "alpha": float(best_row["alpha"]),
        "half_life_days": float(best_row["half_life_days"]),
        "ndcg": float(best_row["ndcg"]),
        "recall": float(best_row["recall"]),
    }
    _write_json(
        out / "ablation_summary.json",
        {
            "n_queries": len(queries),
            "budgets": list(budgets),
            "top_k": MAIN_K,
            "grid_n": len(grid_rows),
            "diagnostics_at_200": diagnostics,
            "best_at_200": best,
            "controls": controls,
            "keyword_variants": variants,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    )
    return {
        "out_dir": str(out),
        "best_at_200": best,
        "diagnostics_at_200": diagnostics,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_fullpool(
    benchmark_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    budgets: Sequence[int] = tuple(MAIN_BUDGETS),
    limit: int | None = None,
) -> dict[str, Any]:
    """Lexical methods on the full candidate pool (>=200 candidates/query)."""
    t0 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queries = load_benchmark(benchmark_path)
    if limit:
        queries = queries[: int(limit)]
    counter = TokenCounter("tiktoken", "cl100k_base")
    rows: list[dict[str, Any]] = []
    base_cfg = _base_config(PRIMARY_BUDGET, MAIN_K)
    for qi, q in enumerate(queries):
        # Scores do not depend on the budget; score each method once per query,
        # then run the greedy packer for each budget. This is a large speed-up
        # for the >=200-candidate full pool and keeps exactly the same output.
        for method in ["random", "recency", "keyword", "bm25", "mia_lite"]:
            if method == "random":
                by_budget: dict[int, list[dict[str, Any]]] = {b: [] for b in budgets}
                for s in RANDOM_SEEDS:
                    scored = score_method("random", q, base_cfg, counter=counter, seed=s)
                    for budget in budgets:
                        greedy = select_greedy(
                            scored,
                            budget,
                            MAIN_K,
                            min_score=base_cfg.scoring.min_score,
                        )
                        m = evaluate_query(
                            q["candidates"], greedy.selected_ids, budget, MAIN_K
                        )
                        by_budget[budget].append(m)
                for budget in budgets:
                    ms = by_budget[budget]
                    m = {
                        k: float(np.mean([r[k] for r in ms])) for k in METRIC_NAMES
                    }
                    rows.append(
                        {
                            "query_id": q["query_id"],
                            "dataset": q["dataset"],
                            "method": method,
                            "budget": budget,
                            "top_k": MAIN_K,
                            "seed": "mean20",
                            **m,
                        }
                    )
            else:
                if method == "bm25":
                    scored = score_method("bm25", q, base_cfg, counter=counter)
                elif method == "mia_lite":
                    scored = score_method("mia_lite", q, base_cfg, counter=counter)
                elif method == "recency":
                    scored = score_method("recency", q, base_cfg, counter=counter)
                else:
                    scored = score_method("keyword", q, base_cfg, counter=counter)
                for budget in budgets:
                    greedy = select_greedy(
                        scored,
                        budget,
                        MAIN_K,
                        min_score=base_cfg.scoring.min_score,
                    )
                    m = evaluate_query(
                        q["candidates"], greedy.selected_ids, budget, MAIN_K
                    )
                    rows.append(
                        {
                            "query_id": q["query_id"],
                            "dataset": q["dataset"],
                            "method": method,
                            "budget": budget,
                            "top_k": MAIN_K,
                            **m,
                        }
                    )
        if (qi + 1) % 10 == 0:
            print(f"[fullpool] {qi + 1}/{len(queries)}", flush=True)
    _write_csv(out / "per_query.csv", rows)
    summary = _aggregate_dataframe(
        rows, group_cols=["method", "dataset", "budget", "top_k"], n_boot=1000, seed=seed
    )
    all_df = _aggregate_dataframe(
        rows, group_cols=["method", "budget", "top_k"], n_boot=1000, seed=seed
    )
    if not all_df.empty:
        all_df.insert(1, "dataset", "ALL")
    summary = pd.concat([all_df, summary], ignore_index=True)
    summary.to_csv(out / "fullpool_summary.csv", index=False, encoding="utf-8-sig")
    pool_sizes = [int(q.get("num_candidates", len(q["candidates"]))) for q in queries]
    manifest = {
        "experiment": "fullpool_stress",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_queries": len(queries),
        "pool_size_min": min(pool_sizes) if pool_sizes else 0,
        "pool_size_mean": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
        "pool_size_max": max(pool_sizes) if pool_sizes else 0,
        "benchmark": {"path": str(benchmark_path), "sha256": sha256_file(benchmark_path)},
        "conditions": [{"budget": b, "top_k": MAIN_K} for b in budgets],
        "methods": ["random", "recency", "keyword", "bm25", "mia_lite"],
        "note": "Full candidate pool; fixed default parameters; no dense methods/DP.",
    }
    _write_json(out / "run_manifest.json", manifest)
    return manifest
