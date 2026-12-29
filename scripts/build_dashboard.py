#!/usr/bin/env python
"""Assemble ``results/dashboard.json`` consumed by the MIA-lite desktop workbench.

Only numbers that exist in result artefacts are exported.  Missing optional
artefacts (e.g. dense baselines, full-pool run) are reported as missing and the
UI degrades gracefully; no placeholder numbers are invented.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite import __version__
from mia_lite.methods import METHOD_ORDER, METHODS, method_label

DATASET_LABELS = {
    "locomo": "LoCoMo",
    "longmemeval": "LongMemEval-S",
    "perltqa": "PerLTQA v2",
}
METRICS = ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]
KINDS = {"priority": "P0", "main": "main"}


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 8)
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _method_meta(method: str) -> dict[str, Any]:
    meta = METHODS.get(method, {})
    return {
        "method": method,
        "label": method_label(method),
        "short": meta.get("short", method_label(method)),
        "color": meta.get("color", "#64748b"),
        "family": meta.get("family", "other"),
    }


def _filter(df: pd.DataFrame | None, **eq: Any) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    out = df
    for col, val in eq.items():
        if col in out.columns:
            out = out[out[col] == val]
    return out


def _leaderboard(main: pd.DataFrame | None, budget: int, k: int) -> list[dict[str, Any]]:
    if main is None or main.empty:
        return []
    sub = _filter(main, dataset="ALL", budget=budget, top_k=k)
    if "panel" in sub.columns:
        sub = sub[sub["panel"] == "main"]
    rows = []
    for method in METHOD_ORDER:
        g = sub[sub["method"] == method]
        if g.empty:
            continue
        rec: dict[str, Any] = {
            **_method_meta(method),
            "n": int(g["n"].iloc[0]) if "n" in g.columns else None,
            "is_proposed": method == "mia_lite",
        }
        for metric in METRICS:
            r = g[g["metric"] == metric]
            if r.empty:
                rec[metric] = None
                rec[f"{metric}_std"] = None
                rec[f"{metric}_ci"] = None
            else:
                row = r.iloc[0]
                rec[metric] = _clean(row.get("mean"))
                rec[f"{metric}_std"] = _clean(row.get("std"))
                rec[f"{metric}_ci"] = [
                    _clean(row.get("ci_low")),
                    _clean(row.get("ci_high")),
                ]
        rows.append(rec)
    rows.sort(key=lambda r: (-(r["ndcg"] or -1), r["method"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def _budget_series(main: pd.DataFrame | None, primary_budget: int, primary_k: int) -> dict[str, Any]:
    if main is None or main.empty:
        return {"budgets": [], "series": []}
    sub = _filter(main, dataset="ALL", top_k=primary_k)
    if "panel" in sub.columns:
        sub = sub[sub["panel"] == "main"]
    budgets = sorted(int(x) for x in sub["budget"].unique())
    series = []
    for method in METHOD_ORDER:
        g = sub[sub["method"] == method]
        if g.empty:
            continue
        values: dict[str, list[dict[str, Any]]] = {}
        for metric in METRICS:
            pts = []
            for b in budgets:
                r = g[(g["budget"] == b) & (g["metric"] == metric)]
                if r.empty:
                    pts.append(None)
                else:
                    row = r.iloc[0]
                    pts.append(
                        {
                            "mean": _clean(row.get("mean")),
                            "std": _clean(row.get("std")),
                            "ci_low": _clean(row.get("ci_low")),
                            "ci_high": _clean(row.get("ci_high")),
                        }
                    )
            values[metric] = pts
        series.append({**_method_meta(method), "values": values})
    return {"budgets": budgets, "series": series}


def _k_sensitivity(k_df: pd.DataFrame | None, primary_budget: int) -> dict[str, Any]:
    if k_df is None or k_df.empty:
        return {"ks": [], "series": []}
    sub = _filter(k_df, dataset="ALL", budget=primary_budget)
    if "top_k" in sub.columns:
        sub = sub[sub["top_k"].isin([5, 10, 20])]
    ks = sorted(int(x) for x in sub["top_k"].unique())
    series = []
    for method in METHOD_ORDER:
        g = sub[sub["method"] == method]
        if g.empty:
            continue
        values: dict[str, list[dict[str, Any]]] = {}
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            pts = []
            for k in ks:
                r = g[(g["top_k"] == k) & (g["metric"] == metric)]
                if r.empty:
                    pts.append(None)
                else:
                    row = r.iloc[0]
                    pts.append(
                        {
                            "mean": _clean(row.get("mean")),
                            "std": _clean(row.get("std")),
                            "n": int(row.get("n")) if pd.notna(row.get("n")) else None,
                        }
                    )
            values[metric] = pts
        series.append({**_method_meta(method), "values": values})
    return {"ks": ks, "series": series}


def _dataset_breakdown(
    main: pd.DataFrame | None, primary_budget: int, primary_k: int, queries: list[dict[str, Any]]
) -> dict[str, Any]:
    datasets = []
    for key in ["locomo", "longmemeval", "perltqa"]:
        qs = [q for q in queries if q.get("dataset") == key]
        if not qs:
            continue
        pools = [int(q.get("candidate_pool_size", len(q.get("candidates", [])))) for q in qs]
        pairs = sum(len(q.get("candidates", [])) for q in qs)
        label_dist = {"0": 0, "1": 0, "2": 0}
        for q in qs:
            for c in q.get("candidates", []):
                label_dist[str(int(c.get("label", 0)))] = label_dist.get(str(int(c.get("label", 0))), 0) + 1
        qtypes: dict[str, int] = {}
        for q in qs:
            qt = str(q.get("question_type", ""))
            qtypes[qt] = qtypes.get(qt, 0) + 1
        datasets.append(
            {
                "key": key,
                "label": DATASET_LABELS.get(key, key),
                "n_queries": len(qs),
                "n_pairs": pairs,
                "pool_min": min(pools) if pools else None,
                "pool_mean": round(sum(pools) / len(pools), 2) if pools else None,
                "pool_max": max(pools) if pools else None,
                "label_distribution": label_dist,
                "question_types": qtypes,
                "source": qs[0].get("dataset_version", key),
            }
        )
    series = []
    if main is not None and not main.empty:
        sub = _filter(main, budget=primary_budget, top_k=primary_k)
        if "panel" in sub.columns:
            sub = sub[sub["panel"] == "main"]
        for method in METHOD_ORDER:
            g = sub[sub["method"] == method]
            if g.empty:
                continue
            by: dict[str, Any] = {}
            for key in ["locomo", "longmemeval", "perltqa"]:
                h = g[g["dataset"] == key]
                if h.empty:
                    continue
                rec: dict[str, Any] = {"n": int(h["n"].iloc[0]) if "n" in h.columns else None}
                for metric in METRICS:
                    r = h[h["metric"] == metric]
                    rec[metric] = _clean(r.iloc[0].get("mean")) if not r.empty else None
                by[key] = rec
            series.append({**_method_meta(method), "by_dataset": by})
    return {"datasets": datasets, "series": series}


def _ablation(ablation_dir: Path) -> dict[str, Any]:
    grid = _read_csv(ablation_dir / "grid_summary.csv")
    summary = _read_json(ablation_dir / "ablation_summary.json", {}) or {}
    controls_df = _read_csv(ablation_dir / "controls.csv")
    variants_df = _read_csv(ablation_dir / "keyword_variants.csv")
    out: dict[str, Any] = {
        "alphas": [],
        "half_lives": [],
        "metric": "ndcg",
        "budget": int(summary.get("budget", 200)) if summary else 200,
        "top_k": int(summary.get("top_k", 10)) if summary else 10,
        "values": [],
        "matrices": {},
        "best": summary.get("best_at_200"),
        "diagnostics": summary.get("diagnostics_at_200", {}),
        "controls": [],
        "keyword_variants": [],
    }
    if grid is not None and not grid.empty:
        b = int(out["budget"])
        sub = grid[grid["budget"] == b]
        alphas = sorted(float(x) for x in sub["alpha"].unique())
        hs = sorted(float(x) for x in sub["half_life_days"].unique())
        out["alphas"] = alphas
        out["half_lives"] = hs
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            matrix = []
            for a in alphas:
                row = []
                for h in hs:
                    r = sub[(sub["alpha"] == a) & (sub["half_life_days"] == h)]
                    row.append(_clean(r.iloc[0].get(metric)) if not r.empty else None)
                matrix.append(row)
            out["matrices"][metric] = matrix
        out["values"] = out["matrices"].get("ndcg", [])
    if controls_df is not None and not controls_df.empty:
        for _, row in controls_df.iterrows():
            out["controls"].append(
                {
                    "control": str(row.get("control", "")),
                    "alpha": _clean(row.get("alpha")),
                    "half_life_days": _clean(row.get("half_life_days")),
                    **{m: _clean(row.get(m)) for m in METRICS},
                }
            )
    if variants_df is not None and not variants_df.empty:
        for _, row in variants_df.iterrows():
            out["keyword_variants"].append(
                {
                    "keyword_mode": str(row.get("keyword_mode", "")),
                    **{m: _clean(row.get(m)) for m in METRICS},
                }
            )
    return out


def _cost(cost_dir: Path, dense_dir: Path, leaderboard: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _read_csv(cost_dir / "cost_summary.csv")
    env = _read_json(cost_dir / "environment.json", {}) or {}
    dense_summary = _read_json(dense_dir / "dense_summary.json", {}) or {}
    token_comp = _read_json(cost_dir / "token_count_comparison.json", {}) or _read_json(
        cost_dir / "token_comparison.json", {}
    ) or {}
    methods: list[dict[str, Any]] = []
    if summary is not None and not summary.empty:
        for _, row in summary.iterrows():
            rec = {str(k): _clean(v) for k, v in row.items() if k != "notes"}
            rec["notes"] = str(row.get("notes", "")) if "notes" in row.index else ""
            methods.append(rec)
    ndcg_by_method = {r["method"]: r.get("ndcg") for r in leaderboard}
    points = []
    point_map = {
        "mia_score_select": "mia_lite",
        "mia_full_audit": "mia_lite",
        "bm25": "bm25",
        "keyword": "keyword",
        "recency": "recency",
        "random": "random",
        "dense_contriever_online": "dense_contriever",
        "dense_bge_m3_online": "dense_bge_m3",
        "dense_contriever_online_cached": "dense_contriever",
        "dense_bge_m3_online_cached": "dense_bge_m3",
    }
    for rec in methods:
        cm = rec.get("method")
        if not isinstance(cm, str):
            continue
        target = point_map.get(cm)
        if target is None:
            continue
        x = rec.get("p50_ms")
        if x is None:
            x = rec.get("mean_ms")
        y = ndcg_by_method.get(target)
        if x is None or y is None:
            continue
        point = {
            "cost_method": cm,
            **_method_meta(target),
            "x_ms": x,
            "y_ndcg": y,
            "note": rec.get("notes", ""),
        }
        # prefer online cached cost for the primary scatter; keep full audit as separate point
        if cm == "mia_full_audit":
            point["label"] = "MIA-lite（含报告）"
            point["family"] = "proposed_overhead"
        points.append(point)
    # Token comparison: accept either a dedicated file or summary rows
    tokens = token_comp or {}
    if not tokens and methods:
        by = {m.get("method"): m for m in methods}
        tt = by.get("token_count_tiktoken")
        cc = by.get("token_count_char")
        if tt and cc:
            tokens = {
                "tiktoken_total": tt.get("total_tokens"),
                "char_total": cc.get("total_tokens"),
                "ratio": None,
            }
    return {
        "methods": methods,
        "points": points,
        "environment": env,
        "dense": dense_summary,
        "tokens": tokens,
    }


def _fullpool(fullpool_dir: Path) -> dict[str, Any]:
    manifest = _read_json(fullpool_dir / "run_manifest.json", {}) or {}
    summary = _read_csv(fullpool_dir / "fullpool_summary.csv")
    rows: list[dict[str, Any]] = []
    series: list[dict[str, Any]] = []
    budgets: list[int] = []
    if summary is not None and not summary.empty:
        sub = summary[(summary["dataset"] == "ALL") & (summary["top_k"] == 10)]
        budgets = sorted(int(x) for x in sub["budget"].unique())
        for method in ["random", "recency", "keyword", "bm25", "mia_lite"]:
            g = sub[sub["method"] == method]
            if g.empty:
                continue
            values: dict[str, list[dict[str, Any] | None]] = {}
            for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
                pts: list[dict[str, Any] | None] = []
                for b in budgets:
                    r = g[(g["budget"] == b) & (g["metric"] == metric)]
                    if r.empty:
                        pts.append(None)
                    else:
                        row = r.iloc[0]
                        pts.append(
                            {
                                "mean": _clean(row.get("mean")),
                                "std": _clean(row.get("std")),
                                "ci_low": _clean(row.get("ci_low")),
                                "ci_high": _clean(row.get("ci_high")),
                                "n": int(row["n"]) if pd.notna(row.get("n")) else None,
                            }
                        )
                values[metric] = pts
            series.append({**_method_meta(method), "values": values})
            # Convenience rows at B=200 for tables
            h = g[g["budget"] == 200]
            rec: dict[str, Any] = {**_method_meta(method)}
            for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
                r = h[h["metric"] == metric]
                rec[metric] = _clean(r.iloc[0].get("mean")) if not r.empty else None
            rows.append(rec)
    return {
        "n_queries": manifest.get("n_queries"),
        "pool_min": manifest.get("pool_size_min"),
        "pool_mean": manifest.get("pool_size_mean"),
        "pool_max": manifest.get("pool_size_max"),
        "budgets": budgets,
        "rows": rows,
        "series": series,
        "note": manifest.get("note", ""),
    }


def _stats(stats_dir: Path) -> dict[str, Any]:
    summary = _read_json(stats_dir / "stats_summary.json", {}) or {}
    w = _read_csv(stats_dir / "wilcoxon_primary.csv")
    rows: list[dict[str, Any]] = []
    if w is not None and not w.empty:
        for _, r in w.iterrows():
            rows.append(
                {
                    "dataset": r.get("dataset"),
                    "metric": r.get("metric"),
                    "method_a": r.get("method_a"),
                    "method_b": r.get("method_b"),
                    "n": int(r["n"]) if pd.notna(r.get("n")) else None,
                    "mean_a": _clean(r.get("mean_a")),
                    "mean_b": _clean(r.get("mean_b")),
                    "mean_diff": _clean(r.get("mean_diff")),
                    "diff_ci_low": _clean(r.get("diff_ci_low")),
                    "diff_ci_high": _clean(r.get("diff_ci_high")),
                    "p_raw": _clean(r.get("p_raw")),
                    "p_holm": _clean(r.get("p_holm")),
                    "cliff_delta": _clean(r.get("cliff_delta")),
                    "rank_biserial": _clean(r.get("rank_biserial")),
                    "effect_label": r.get("effect_label"),
                    "direction": r.get("direction"),
                    "significant": bool(r.get("significant_holm_005")) if pd.notna(r.get("significant_holm_005")) else None,
                }
            )
    return {
        "primary": {
            "n_queries": summary.get("n_queries"),
            "n_comparisons": summary.get("n_comparisons_primary"),
            "n_significant": summary.get("n_significant_holm_005"),
            "n_mia_better": summary.get("n_mia_better"),
            "n_mia_worse": summary.get("n_mia_worse"),
            "tests": summary.get("tests", {}),
            "caveats": summary.get("caveats", []),
        },
        "rows": rows,
    }


def build_dashboard(root: Path) -> dict[str, Any]:
    processed = root / "data" / "processed"
    results = root / "results"
    queries: list[dict[str, Any]] = []
    p = processed / "benchmark_primary.jsonl"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    queries.append(json.loads(line))
    full_queries: list[dict[str, Any]] = []
    fp = processed / "benchmark_full.jsonl"
    if fp.exists():
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    full_queries.append(json.loads(line))
    main = _read_csv(results / "main" / "main_summary.csv")
    budget_df = _read_csv(results / "main" / "budget_summary.csv")
    k_df = _read_csv(results / "main" / "k_sensitivity.csv")
    dp = _read_json(results / "main" / "dp_summary.json", {}) or {}
    ablation = _ablation(results / "ablation")
    cost = _cost(results / "cost", results / "dense", _leaderboard(main, 200, 10))
    stats = _stats(results / "stats")
    fullpool = _fullpool(results / "fullpool")
    leaderboard = _leaderboard(main, 200, 10)
    budget = _budget_series(main, 200, 10)
    k_sens = _k_sensitivity(k_df, 200)
    dataset_breakdown = _dataset_breakdown(main, 200, 10, queries)

    # Label distribution overall
    dist = {"0": 0, "1": 0, "2": 0}
    for q in queries:
        for c in q.get("candidates", []):
            key = str(int(c.get("label", 0)))
            dist[key] = dist.get(key, 0) + 1
    labels = {
        "policy": "evidence_grounded_silver_v1",
        "distribution": dist,
        "by_dataset": {d["key"]: d["label_distribution"] for d in dataset_breakdown["datasets"]},
        "annotation_status": "silver",
        "human_double_annotation": False,
        "weighted_kappa": None,
        "note": (
            "主实验使用证据可追溯的银标准标签，未招募真实标注员，因此不报告人工加权 κ。"
            "标注手册、盲标队列、双人录入与 κ 计算工具已随附，论文阶段需完成真实双标与仲裁。"
        ),
    }

    docs_spec = [
        ("delivery_notes", "交付说明（先看这个）", "reports/交付说明.md", "md"),
        ("process_report_pdf", "研究对照与过程报告（PDF）", "reports/过程报告.pdf", "pdf"),
        ("process_report_docx", "研究对照与过程报告（DOCX）", "reports/过程报告.docx", "docx"),
        ("audit_sample_html", "审计报告样例（HTML）", "reports/审计报告样例.html", "html"),
        ("audit_sample_pdf", "审计报告样例（PDF）", "reports/审计报告样例.pdf", "pdf"),
        ("experiment_workbook", "实验数据汇总（XLSX）", "reports/实验数据汇总.xlsx", "xlsx"),
        ("project_checklist", "项目清单与验收台账", "reports/项目清单.md", "md"),
        ("annotation_manual", "标注手册与双标流程", "reports/标注手册.md", "md"),
        ("quality_checklist", "质量、复现与 SCI 二区对标清单", "reports/质量与复现清单.md", "md"),
        ("readme", "README 与复现指南", "README.md", "md"),
        ("usability_protocol", "可用性研究方案", "docs/05_可用性研究方案.md", "md"),
        ("experiment_protocol", "实验方案", "docs/04_实验方案.md", "md"),
        ("system_design", "系统设计与数据契约", "docs/02_系统设计与契约.md", "md"),
        ("cost_notes", "成本测评说明", "docs/09_成本测评说明.md", "md"),
        ("process_log", "过程日志与偏差登记", "docs/08_过程日志.md", "md"),
        ("desktop_design", "桌面应用设计说明", "docs/10_桌面应用设计.md", "md"),
        ("data_ethics", "数据许可与伦理说明", "docs/07_数据许可与伦理.md", "md"),
        ("annotation_queue", "盲标队列（JSONL）", "data/labels/annotation_queue.jsonl", "jsonl"),
        ("annotation_template", "双人标注录入模板（CSV）", "data/labels/annotation_template.csv", "csv"),
        ("benchmark_stats", "基准数据统计", "data/processed/benchmark_stats.json", "json"),
    ]
    documents = []
    for did, label, rel, kind in docs_spec:
        path = root / rel
        documents.append(
            {
                "id": did,
                "label": label,
                "path": "/" + rel,
                "kind": kind,
                "exists": path.exists(),
                "size": path.stat().st_size if path.exists() else None,
            }
        )

    figures = []
    fig_dir = results / "figures"
    if fig_dir.exists():
        labels_map = {
            "fig_architecture": "系统架构与审计数据流",
            "fig_budget_ndcg": "预算敏感性：nDCG@10",
            "fig_budget_multi": "预算敏感性：排序、利用率与错误构成",
            "fig_dataset_composition": "数据集与标签构成",
            "fig_ablation_heatmap": "α × H 消融热力图",
            "fig_cost_accuracy": "成本—精度边界",
            "fig_dp_gap": "贪心与 DP 参考差距",
            "fig_error_composition": "淘汰原因构成",
            "fig_stats_effect": "MIA 相对基线效应量",
            "fig_k_sensitivity": "条数上限 K 敏感性",
            "fig_rq_summary": "研究问题与证据总览",
        }
        for img in sorted(fig_dir.glob("*.png")):
            figures.append(
                {
                    "id": img.stem,
                    "label": labels_map.get(img.stem, img.stem),
                    "path": f"/results/figures/{img.name}",
                    "exists": True,
                }
            )

    env = cost.get("environment", {})
    dense = cost.get("dense", {})
    cuda_available = bool(env.get("cuda_available", False))
    device = env.get("device") or ("CUDA" if cuda_available else "CPU")
    n_methods = len(leaderboard)
    meta = {
        "title": "MIA-lite",
        "subtitle": "面向对话记忆筛选过程的轻量级可观测工具",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": __version__,
        "n_queries": len(queries),
        "n_pairs": sum(len(q.get("candidates", [])) for q in queries),
        "n_datasets": len(dataset_breakdown["datasets"]),
        "n_methods": n_methods,
        "n_folds": 5,
        "primary_budget": 200,
        "primary_k": 10,
        "annotation_status": "evidence_grounded_silver_v1",
        "human_annotation_completed": False,
        "human_usability_completed": False,
        "device": device,
        "cuda_available": cuda_available,
        "report_pdf": "/reports/过程报告.pdf" if (root / "reports" / "过程报告.pdf").exists() else None,
        "audit_sample": "/reports/审计报告样例.html"
        if (root / "reports" / "审计报告样例.html").exists()
        else None,
        "limitations": [
            "主实验使用证据可追溯的银标准标签，不是人工双人标注；未报告人工加权 κ。",
            "可用性研究仅交付方案、任务界面与量表导出，未招募真实被试，不报告被试结果。",
            f"稠密检索在 {device} 上运行；未虚构 GPU 显存数据。",
            "离线审计结果不等同于真实系统在线注入日志；DP 最优仅针对给定评分目标。",
        ],
    }

    return _clean(
        {
            "schema": "mia-lite.ui.v1",
            "meta": meta,
            "leaderboard": leaderboard,
            "budget": budget,
            "k_sensitivity": k_sens,
            "dataset_breakdown": dataset_breakdown,
            "ablation": ablation,
            "cost": cost,
            "dp": dp,
            "stats": stats,
            "labels": labels,
            "datasets": dataset_breakdown["datasets"],
            "queries": [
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
            ],
            "documents": documents,
            "figures": figures,
            "fullpool": fullpool,
            "study": {
                "status": "not_conducted",
                "protocol_path": "docs/05_可用性研究方案.md",
                "note": "仅交付方案、任务界面与量表导出；不报告未实施的人员数据。",
            },
            "benchmark": {
                "primary": "data/processed/benchmark_primary.jsonl",
                "full": "data/processed/benchmark_full.jsonl",
                "full_queries": len(full_queries),
            },
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--out", default=str(ROOT / "results" / "dashboard.json"))
    args = parser.parse_args()
    data = build_dashboard(Path(args.root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = data["meta"]
    print(
        f"dashboard written: {out} | queries={meta['n_queries']} pairs={meta['n_pairs']} "
        f"methods={meta['n_methods']} leaderboard={len(data['leaderboard'])}"
    )
    missing = [d["label"] for d in data["documents"] if not d["exists"]]
    if missing:
        print("missing documents: " + ", ".join(missing))
    if not data["leaderboard"]:
        print("WARNING: main results missing; run scripts/run_main_experiments.py first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
