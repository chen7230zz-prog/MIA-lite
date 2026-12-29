#!/usr/bin/env python
"""Generate Markdown result tables and a compact report digest from artefacts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.methods import method_label

MAIN_METHODS = ["random", "recency", "keyword", "bm25", "dense_contriever", "dense_bge_m3", "mia_lite"]


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def _fmt(v, nd=3, pct=False, signed=False):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    if pct:
        s = f"{v*100:.1f}%"
    else:
        s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
    return s


def _ms(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{nd}f} ± {v:.{nd}f}"[:0] or f"{v:.{nd}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]], align: Sequence[str] | None = None) -> str:
    align = align or ["left"] * len(headers)
    sep = {"left": ":---", "right": "---:", "center": ":---:"}
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep[a] for a in align) + " |"]
    for row in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(out) + "\n"


def _get(summary: pd.DataFrame, method: str, dataset: str, budget: int, k: int, metric: str):
    if summary is None or summary.empty:
        return None
    sub = summary[
        (summary["method"] == method)
        & (summary["dataset"] == dataset)
        & (summary["budget"] == budget)
        & (summary["top_k"] == k)
        & (summary["metric"] == metric)
    ]
    return sub.iloc[0] if not sub.empty else None


def _present(df: pd.DataFrame | None, order: Sequence[str]) -> list[str]:
    if df is None or df.empty:
        return []
    have = set(df["method"].unique())
    return [m for m in order if m in have]


def build(root: Path) -> dict[str, Any]:
    results = root / "results"
    data = root / "data"
    processed = data / "processed"
    tables_dir = results / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    queries = []
    if (processed / "benchmark_primary.jsonl").exists():
        with open(processed / "benchmark_primary.jsonl", encoding="utf-8") as fh:
            queries = [json.loads(line) for line in fh if line.strip()]
    full_queries = []
    if (processed / "benchmark_full.jsonl").exists():
        with open(processed / "benchmark_full.jsonl", encoding="utf-8") as fh:
            full_queries = [json.loads(line) for line in fh if line.strip()]
    stats_json = _read_json(processed / "benchmark_stats.json", {}) or {}

    # T01 dataset composition
    ds_order = ["locomo", "longmemeval", "perltqa"]
    ds_label = {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}
    t_rows = []
    for d in ds_order:
        qs = [q for q in queries if q["dataset"] == d]
        if not qs:
            continue
        pools = [q.get("candidate_pool_size", len(q["candidates"])) for q in qs]
        labels = Counter(int(c["label"]) for q in qs for c in q["candidates"])
        full_pools = [q.get("candidate_pool_size", len(q["candidates"])) for q in full_queries if q["dataset"] == d]
        t_rows.append(
            [
                ds_label[d],
                len(qs),
                sum(len(q["candidates"]) for q in qs),
                f"{min(pools)} / {sum(pools)/len(pools):.1f} / {max(pools)}",
                f"{labels.get(0,0)} / {labels.get(1,0)} / {labels.get(2,0)}",
                f"{min(full_pools)} / {sum(full_pools)/len(full_pools):.1f} / {max(full_pools)}" if full_pools else "—",
            ]
        )
    t01 = _table(
        ["数据集", "题数", "主集候选对", "主集候选池 min/mean/max", "标签 0/1/2", "全池 min/mean/max"],
        t_rows,
        ["left", "right", "right", "center", "center", "center"],
    )
    (tables_dir / "t01_dataset_composition.md").write_text(t01, encoding="utf-8")

    main = _read_csv(results / "main" / "main_summary.csv")
    per_query = _read_csv(results / "main" / "per_query.csv")
    budget_df = _read_csv(results / "main" / "budget_summary.csv")
    k_df = _read_csv(results / "main" / "k_sensitivity.csv")
    dp = _read_json(results / "main" / "dp_summary.json", {}) or {}
    abl = _read_csv(results / "ablation" / "grid_summary.csv")
    controls = _read_csv(results / "ablation" / "controls.csv")
    variants = _read_csv(results / "ablation" / "keyword_variants.csv")
    cost = _read_csv(results / "cost" / "cost_summary.csv")
    stats = _read_csv(results / "stats" / "wilcoxon_primary.csv")
    stats_summary = _read_json(results / "stats" / "stats_summary.json", {}) or {}
    full = _read_csv(results / "fullpool" / "fullpool_summary.csv")
    full_manifest = _read_json(results / "fullpool" / "run_manifest.json", {}) or {}
    env = _read_json(results / "cost" / "environment.json", {}) or {}
    dense = _read_json(results / "dense" / "dense_summary.json", {}) or {}
    token_cmp = _read_json(results / "cost" / "token_count_comparison.json", {}) or {}

    methods = _present(main, MAIN_METHODS)
    digest: dict[str, Any] = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds")}

    # T02 main leaderboard B=200 K=10
    rows = []
    for m in methods:
        rec = [method_label(m)]
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            r = _get(main, m, "ALL", 200, 10, metric)
            if r is None:
                rec.append("—")
            else:
                ci = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]" if "ci_low" in r else ""
                rec.append(f"{_fmt(r['mean'])} ± {_fmt(r['std'])} {ci}".strip())
        rows.append(rec)
    t02 = _table(
        ["方法", "nDCG@10", "Recall@10", "Precision@10", "预算利用率 U", "相关淘汰率 E_rel", "不相关入选 I_irr"],
        rows,
    )
    (tables_dir / "t02_main_b200.md").write_text(t02, encoding="utf-8")

    # T03 nDCG by budget
    budgets = [80, 200, 300, 500, 1000]
    rows = []
    for m in methods:
        rec = [method_label(m)]
        for b in budgets:
            r = _get(main, m, "ALL", b, 10, "ndcg")
            rec.append(f"{_fmt(r['mean'])} ± {_fmt(r['std'])}" if r is not None else "—")
        rows.append(rec)
    t03 = _table(["方法"] + [f"B={b}" for b in budgets], rows, ["left"] + ["right"] * len(budgets))
    (tables_dir / "t03_ndcg_by_budget.md").write_text(t03, encoding="utf-8")

    # T04 recall by budget and T05 U/E_rel
    rows = []
    for m in methods:
        rec = [method_label(m)]
        for b in budgets:
            r = _get(main, m, "ALL", b, 10, "recall")
            rec.append(f"{_fmt(r['mean'])} ± {_fmt(r['std'])}" if r is not None else "—")
        rows.append(rec)
    t04 = _table(["方法"] + [f"B={b}" for b in budgets], rows, ["left"] + ["right"] * len(budgets))
    (tables_dir / "t04_recall_by_budget.md").write_text(t04, encoding="utf-8")

    rows = []
    for m in methods:
        rec = [method_label(m)]
        for b in [80, 200, 500, 1000]:
            u = _get(main, m, "ALL", b, 10, "utilization")
            e = _get(main, m, "ALL", b, 10, "e_rel")
            rec.append(f"{_fmt(u['mean'], pct=True)} / {_fmt(e['mean'], pct=True)}" if u is not None else "—")
        rows.append(rec)
    t05 = _table(["方法", "B=80 U / E_rel", "B=200 U / E_rel", "B=500 U / E_rel", "B=1000 U / E_rel"], rows)
    (tables_dir / "t05_utilization_erel.md").write_text(t05, encoding="utf-8")

    # T06 per-dataset nDCG/Recall at B=200
    rows = []
    for d in ds_order + ["ALL"]:
        for m in methods:
            rn = _get(main, m, d, 200, 10, "ndcg")
            rr = _get(main, m, d, 200, 10, "recall")
            if rn is None:
                continue
            rows.append(
                [
                    ds_label.get(d, "Overall"),
                    method_label(m),
                    f"{_fmt(rn['mean'])} ± {_fmt(rn['std'])}",
                    f"{_fmt(rr['mean'])} ± {_fmt(rr['std'])}",
                    int(rn.get("n", 0)),
                ]
            )
    t06 = _table(["数据集", "方法", "nDCG@10", "Recall@10", "n"], rows, ["left", "left", "right", "right", "right"])
    (tables_dir / "t06_per_dataset.md").write_text(t06, encoding="utf-8")

    # T07 K sensitivity
    rows = []
    for m in methods:
        rec = [method_label(m)]
        for k in [5, 10, 20]:
            r = _get(main, m, "ALL", 200, k, "ndcg")
            rec.append(f"{_fmt(r['mean'])} ± {_fmt(r['std'])}" if r is not None else "—")
        rows.append(rec)
    t07 = _table(["方法", "K=5", "K=10", "K=20"], rows, ["left", "right", "right", "right"])
    (tables_dir / "t07_k_sensitivity.md").write_text(t07, encoding="utf-8")

    # T08 ablation heatmap table
    if abl is not None and not abl.empty:
        sub = abl[abl["budget"] == 200]
        alphas = sorted(sub["alpha"].unique())
        hs = sorted(sub["half_life_days"].unique())
        rows = []
        for a in alphas:
            rec = [f"{a:.1f}"]
            for h in hs:
                r = sub[(sub["alpha"] == a) & (sub["half_life_days"] == h)]
                rec.append(f"{r.iloc[0]['ndcg']:.3f}" if not r.empty else "—")
            rows.append(rec)
        t08 = _table(["α \\ H"] + [f"{h:g}d" for h in hs], rows, ["left"] + ["right"] * len(hs))
        (tables_dir / "t08_ablation_heatmap.md").write_text(t08, encoding="utf-8")

    # T09 controls + variants
    if controls is not None and not controls.empty:
        rows = [
            [
                str(r["control"]),
                f"{r['alpha']:g}",
                f"{r['half_life_days']:g}",
                _fmt(r["ndcg"]),
                _fmt(r["recall"]),
            ]
            for _, r in controls.iterrows()
        ]
        t09 = _table(["单因素对照", "α", "H", "nDCG@10", "Recall@10"], rows, ["left", "center", "center", "right", "right"])
        (tables_dir / "t09_controls.md").write_text(t09, encoding="utf-8")
    if variants is not None and not variants.empty:
        rows = [
            [str(r["keyword_mode"]), _fmt(r["ndcg"]), _fmt(r["recall"])] for _, r in variants.iterrows()
        ]
        t10 = _table(["关键词模式", "nDCG@10", "Recall@10"], rows, ["left", "right", "right"])
        (tables_dir / "t10_keyword_variants.md").write_text(t10, encoding="utf-8")

    # T11 DP summary
    if dp:
        rows = []
        for key, label in [("same_constraints", "B+K 同约束"), ("budget_only", "仅预算 B")]:
            d = dp.get(key)
            if not d:
                continue
            rows.append(
                [
                    label,
                    d.get("n"),
                    _fmt(d.get("mean_greedy_score")),
                    _fmt(d.get("mean_dp_score")),
                    _fmt(d.get("mean_gap_rel") * 100, 2) + "%",
                    _fmt(d.get("median_gap_rel") * 100, 2) + "%",
                    _fmt(d.get("p95_gap_rel") * 100, 2) + "%",
                    _fmt(d.get("max_gap_rel") * 100, 2) + "%",
                    _fmt(d.get("frac_positive_gap") * 100, 1) + "%",
                    _fmt(d.get("mean_jaccard")),
                ]
            )
        t11 = _table(
            ["参照", "n", "贪心目标", "DP 目标", "均值差距", "中位差距", "P95 差距", "最大差距", "有差距比例", "Jaccard"],
            rows,
            ["left", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
        )
        (tables_dir / "t11_dp_summary.md").write_text(t11, encoding="utf-8")

    # T12 cost table
    if cost is not None and not cost.empty:
        rows = []
        for _, r in cost.iterrows():
            notes = str(r.get("notes", ""))
            rows.append(
                [
                    str(r.get("method")),
                    _fmt(r.get("mean_ms"), 2),
                    _fmt(r.get("p50_ms"), 2),
                    _fmt(r.get("p95_ms"), 2),
                    _fmt(r.get("total_ms"), 1),
                    notes[:70],
                ]
            )
        t12 = _table(["方法/组件", "mean (ms)", "p50 (ms)", "p95 (ms)", "total (ms)", "说明"], rows)
        (tables_dir / "t12_cost.md").write_text(t12, encoding="utf-8")

    # T13 fullpool B=200
    if full is not None and not full.empty:
        sub = full[(full["dataset"] == "ALL") & (full["budget"] == 200) & (full["top_k"] == 10)]
        rows = []
        for m in ["random", "recency", "keyword", "bm25", "mia_lite"]:
            rec = [method_label(m)]
            for metric in ["ndcg", "recall", "precision", "utilization", "e_rel"]:
                r = sub[(sub["method"] == m) & (sub["metric"] == metric)]
                rec.append(_fmt(r.iloc[0]["mean"]) if not r.empty else "—")
            rows.append(rec)
        t13 = _table(["方法", "nDCG@10", "Recall@10", "Precision@10", "U", "E_rel"], rows)
        (tables_dir / "t13_fullpool_b200.md").write_text(t13, encoding="utf-8")

    # T14 stats primary nDCG/Recall
    if stats is not None and not stats.empty:
        sub = stats[(stats["dataset"] == "ALL") & (stats["metric"].isin(["ndcg", "recall"]))]
        rows = []
        for _, r in sub.iterrows():
            rows.append(
                [
                    r["metric"].upper(),
                    method_label(r["method_b"]),
                    _fmt(r["mean_a"]),
                    _fmt(r["mean_b"]),
                    _fmt(r["mean_diff"], signed=True),
                    f"[{_fmt(r['diff_ci_low'], signed=True)}, {_fmt(r['diff_ci_high'], signed=True)}]",
                    _fmt(r["p_raw"], 4),
                    _fmt(r["p_holm"], 4),
                    _fmt(r["cliff_delta"], signed=True),
                    _fmt(r["rank_biserial"], signed=True),
                    r["effect_label"],
                    "是" if r.get("significant_holm_005") else "否",
                ]
            )
        t14 = _table(
            ["指标", "基线", "MIA", "基线均值", "差值", "95% CI", "p", "p_Holm", "Cliff δ", "rank-biserial", "效应", "Holm<.05"],
            rows,
        )
        (tables_dir / "t14_wilcoxon_primary.md").write_text(t14, encoding="utf-8")

    # Digest for prose
    def leader_metrics(m, metric):
        r = _get(main, m, "ALL", 200, 10, metric)
        return None if r is None else {"mean": float(r["mean"]), "std": float(r["std"]), "ci": [float(r["ci_low"]), float(r["ci_high"])]}

    leaderboard = []
    for m in methods:
        entry = {"method": m, "label": method_label(m), "n": int(_get(main, m, "ALL", 200, 10, "ndcg")["n"]) if _get(main, m, "ALL", 200, 10, "ndcg") is not None else None}
        for metric in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
            entry[metric] = leader_metrics(m, metric)
        leaderboard.append(entry)
    leaderboard.sort(key=lambda x: -(x["ndcg"]["mean"] if x["ndcg"] else -1))

    budget_points = {}
    for m in methods:
        budget_points[m] = {}
        for b in budgets:
            r = _get(main, m, "ALL", b, 10, "ndcg")
            budget_points[m][str(b)] = None if r is None else {"mean": float(r["mean"]), "std": float(r["std"]), "ci": [float(r["ci_low"]), float(r["ci_high"])]}

    # reason shares at B=200/K=10 from per_query
    reason_summary = {}
    if per_query is not None and not per_query.empty:
        sub = per_query[(per_query["budget"] == 200) & (per_query["top_k"] == 10)]
        if "panel" in sub.columns:
            sub = sub[sub["panel"] == "main"]
        for m in methods:
            g = sub[sub["method"] == m]
            if g.empty:
                continue
            total = float(g["n_relevance_insufficient"].fillna(0).sum() + g["n_single_item_over_budget"].fillna(0).sum() + g["n_k_cap"].fillna(0).sum() + g["n_budget_exceeded"].fillna(0).sum() + g["selected_count"].fillna(0).sum())
            reason_summary[m] = {
                "selected": float(g["selected_count"].fillna(0).sum()),
                "relevance_insufficient": float(g["n_relevance_insufficient"].fillna(0).sum()),
                "single_item_over_budget": float(g["n_single_item_over_budget"].fillna(0).sum()),
                "k_cap": float(g["n_k_cap"].fillna(0).sum()),
                "budget_exceeded": float(g["n_budget_exceeded"].fillna(0).sum()),
                "total": total,
            }

    digest.update(
        {
            "n_queries": len(queries),
            "n_pairs": sum(len(q["candidates"]) for q in queries),
            "n_full_queries": len(full_queries),
            "datasets": {
                d: {
                    "n_queries": sum(1 for q in queries if q["dataset"] == d),
                    "n_pairs": sum(len(q["candidates"]) for q in queries if q["dataset"] == d),
                    "pool_min": min([q.get("candidate_pool_size", 0) for q in queries if q["dataset"] == d], default=None),
                    "pool_mean": (sum(q.get("candidate_pool_size", 0) for q in queries if q["dataset"] == d) / max(1, sum(1 for q in queries if q["dataset"] == d))) if queries else None,
                    "pool_max": max([q.get("candidate_pool_size", 0) for q in queries if q["dataset"] == d], default=None),
                }
                for d in ds_order
            },
            "leaderboard": leaderboard,
            "budget_ndcg": budget_points,
            "ablation_best": _read_json(results / "ablation" / "ablation_summary.json", {}).get("best_at_200") if (results / "ablation" / "ablation_summary.json").exists() else None,
            "ablation_diag": _read_json(results / "ablation" / "ablation_summary.json", {}).get("diagnostics_at_200") if (results / "ablation" / "ablation_summary.json").exists() else None,
            "dp": dp,
            "stats_summary": stats_summary,
            "cost_env": env,
            "dense": dense,
            "token_comparison": token_cmp,
            "fullpool": full_manifest,
            "reason_summary": reason_summary,
        }
    )
    # Primary stats rows for digest
    if stats is not None and not stats.empty:
        digest["stats_primary"] = stats[(stats["dataset"] == "ALL")].to_dict(orient="records")
    (results / "report_digest.json").write_text(json.dumps(digest, ensure_ascii=False, indent=2), encoding="utf-8")
    (tables_dir / "README.md").write_text(
        "# 结果表\n\n由 `scripts/make_tables.py` 自动生成；所有数字来自 `results/` 下的实验产物。\n",
        encoding="utf-8",
    )
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    digest = build(Path(args.root))
    print(
        f"tables written; queries={digest.get('n_queries')} pairs={digest.get('n_pairs')} "
        f"methods={len(digest.get('leaderboard', []))}"
    )
    for entry in digest.get("leaderboard", []):
        n = entry.get("ndcg")
        print(f"  {entry['label']:<14} nDCG@10={n['mean']:.3f}±{n['std']:.3f}" if n else f"  {entry['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
