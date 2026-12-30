#!/usr/bin/env python
"""Generate publication-style figures for the MemAudit-Lite process report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mia_lite.methods import METHODS, method_label

PALETTE = {m: METHODS[m]["color"] for m in METHODS}
COLORS = {
    "ink": "#16221c",
    "muted": "#5c6b63",
    "grid": "#dfe7e1",
    "accent": "#c08457",
    "green": "#166b4e",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#9aa8a0",
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    }
)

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


def _present_methods(df: pd.DataFrame) -> list[str]:
    present = set(df["method"].unique())
    return [m for m in MAIN_METHODS if m in present]


def _point(summary: pd.DataFrame, method: str, budget: int, metric: str, k: int = 10, dataset: str = "ALL"):
    if summary is None:
        return None
    sub = summary[
        (summary["method"] == method)
        & (summary["budget"] == budget)
        & (summary["metric"] == metric)
        & (summary["dataset"] == dataset)
    ]
    if "top_k" in sub.columns:
        sub = sub[sub["top_k"] == k]
    if sub.empty:
        return None
    return sub.iloc[0]


def _save(fig, path: Path, caption: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")


def fig_architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f7f5ef", ec="#166b4e", tc="#16221c"):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4",
            linewidth=1.1, edgecolor=ec, facecolor=fc, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top",
                fontsize=9.4, fontweight="bold", color=tc, zorder=3)
        if body:
            ax.text(x + w / 2, y + h - 7.4, body, ha="center", va="top",
                    fontsize=7.6, color="#405148", linespacing=1.35, zorder=3)

    def arrow(x1, y1, x2, y2, color="#166b4e", style="-|>"):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
            linewidth=1.1, color=color, zorder=1, shrinkA=2, shrinkB=2,
        )
        ax.add_patch(a)

    ax.text(50, 53, "MemAudit-Lite: offline memory-filtering audit pipeline", ha="center",
            fontsize=14, fontweight="bold", color=COLORS["ink"])
    ax.text(50, 49.2, "inputs -> deterministic scores -> budget/K packing -> item-level audit -> reproducible comparison",
            ha="center", fontsize=8.8, color=COLORS["muted"])

    box(2, 30, 15, 15, "Inputs", "dialog.json\nquestion + time ref\nmemory.json\nid, text, created_at, source", fc="#f2f7f3")
    box(21, 30, 14, 15, "Validation", "schema, ids, time\nfatal error vs warning\nSHA-256 + manifest", fc="#f2f7f3")
    box(39, 30, 15, 15, "Preprocess", "NFKC, stopwords\nCJK jieba / Latin regex\nnumber normalisation\ntiktoken cl100k_base")
    box(58, 30, 16, 15, "Score (Eq. 1-3)", "K_i = |Q & M_i| / |Q|\nT_i = 2^(-d_i / H)\nS_i = a K_i + b T_i\ntie: K_i, memory_id")
    box(78, 30, 20, 15, "Select & audit", "greedy over score order\nB and K caps\n5 reason codes\ncumulative tokens")

    box(40, 6, 18, 15, "0-1 DP reference", "max sum S_i\ns.t. sum c_i <= B\n(+ K cap variant)\ngap, Jaccard, tokens", fc="#fff7ed", ec="#c08457")
    box(62, 6, 15, 15, "Audit artefacts", "Markdown / HTML\nJSON / CSV\nrun manifest", fc="#eef6f0")
    box(81, 6, 17, 15, "Evaluation", "5-fold CV\nRandom(20 seeds), Recency,\nKeyword, BM25, Dense\nWilcoxon, Cliff's d, CI", fc="#f2f7f3")
    box(2, 6, 18, 15, "Web workbench", "audit explorer\ncomparison & ablation\ncost-accuracy\nlabel / study pages", fc="#f2f7f3")

    for x1, x2 in [(17, 21), (35, 39), (54, 58), (74, 78)]:
        arrow(x1, 37.5, x2, 37.5)
    arrow(88, 30, 88, 21.5)
    arrow(35, 21.5, 40, 21.5)
    arrow(58, 21.5, 62, 21.5)
    arrow(77, 21.5, 81, 21.5)
    arrow(88, 13.5, 20, 13.5, color="#7c6bb0")
    ax.text(54, 15.0, "results feed the workbench and report", ha="center", fontsize=7.4,
            color="#7c6bb0", style="italic")
    _save(fig, out / "fig_architecture.png")


def fig_budget_ndcg(summary: pd.DataFrame, out: Path) -> None:
    budgets = sorted(summary["budget"].unique())
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for m in _present_methods(summary):
        color = PALETTE[m]
        means, los, his = [], [], []
        for b in budgets:
            r = _point(summary, m, int(b), "ndcg")
            means.append(float(r["mean"]))
            los.append(float(r["ci_low"]))
            his.append(float(r["ci_high"]))
        ax.plot(budgets, means, marker="o", markersize=4.2, linewidth=2.0, color=color,
                label=method_label(m), zorder=4 if m == "mia_lite" else 3)
        if m in {"mia_lite", "bm25", "dense_bge_m3", "dense_contriever"}:
            ax.fill_between(budgets, los, his, color=color, alpha=0.11, linewidth=0, zorder=1)
    ax.set_xlabel("Token budget B")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Ranking quality vs. token budget (mean, 95% bootstrap CI)")
    ax.set_xticks(budgets)
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    _save(fig, out / "fig_budget_ndcg.png")


def fig_budget_multi(summary: pd.DataFrame, out: Path) -> None:
    budgets = sorted(summary["budget"].unique())
    metrics = [
        ("ndcg", "nDCG@10"),
        ("recall", "Recall@10"),
        ("utilization", "Budget utilisation U"),
        ("e_rel", "Relevant-memory elimination E_rel"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), sharex=True)
    for ax, (metric, label) in zip(axes.ravel(), metrics):
        for m in _present_methods(summary):
            means = []
            for b in budgets:
                r = _point(summary, m, int(b), metric)
                means.append(float(r["mean"]))
            ax.plot(budgets, means, marker="o", markersize=3.4, linewidth=1.8,
                    color=PALETTE[m], label=method_label(m))
        ax.set_title(label, loc="left")
        ax.set_xticks(budgets)
        ax.set_xlabel("Token budget B")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(axis="y")
    axes[0, 0].legend(ncol=2, fontsize=7.2, loc="lower right")
    fig.suptitle("Budget sensitivity: ranking, utilisation, and elimination", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out / "fig_budget_multi.png")


def fig_dataset_composition(queries: list[dict], out: Path) -> None:
    ds_order = ["locomo", "longmemeval", "perltqa"]
    ds_labels = {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}
    present = [d for d in ds_order if any(q["dataset"] == d for q in queries)]
    counts = {d: sum(1 for q in queries if q["dataset"] == d) for d in present}
    dist = {d: {"0": 0, "1": 0, "2": 0} for d in present}
    pools = {d: [] for d in present}
    for q in queries:
        d = q["dataset"]
        pools[d].append(q.get("candidate_pool_size", len(q["candidates"])))
        for c in q["candidates"]:
            dist[d][str(int(c["label"]))] += 1

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), gridspec_kw={"width_ratios": [1, 1.25, 1.1]})
    ax = axes[0]
    vals = [counts[d] for d in present]
    bars = ax.bar([ds_labels[d] for d in present], vals, color=["#4f8fc0", "#c08457", "#166b4e"], width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, str(v), ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Queries per dataset", loc="left")
    ax.set_ylabel("Queries")
    ax.set_ylim(0, max(vals) * 1.22 if vals else 1)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    x = np.arange(len(present))
    bottom = np.zeros(len(present))
    cols = {"0": "#d8dfda", "1": "#c08457", "2": "#166b4e"}
    for lab in ["0", "1", "2"]:
        vals = np.array([dist[d][lab] for d in present], dtype=float)
        ax.bar(x, vals, bottom=bottom, color=cols[lab], width=0.62,
               label={"0": "label 0", "1": "label 1 (context)", "2": "label 2 (evidence)"}[lab])
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(xi, b + v / 2, f"{int(v)}", ha="center", va="center", fontsize=8,
                        color="white" if lab != "0" else "#3c4a42", fontweight="bold")
        bottom += vals
    ax.set_xticks(x, [ds_labels[d] for d in present])
    ax.set_title("Silver label composition (primary 20/query)", loc="left")
    ax.set_ylabel("Candidate-query pairs")
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    data = [pools[d] for d in present]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#4f8fc0", "#c08457", "#166b4e"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
    for med in bp["medians"]:
        med.set_color("#16221c")
        med.set_linewidth(1.4)
    ax.set_xticks([i + 1 for i in range(len(present))], [ds_labels[d] for d in present])
    ax.set_title("Full candidate pool size per query", loc="left")
    ax.set_ylabel("Candidates")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out / "fig_dataset_composition.png")


def fig_ablation_heatmap(ablation: pd.DataFrame, summary: dict, out: Path) -> None:
    sub = ablation[ablation["budget"] == 200]
    alphas = sorted(sub["alpha"].unique())
    hs = sorted(sub["half_life_days"].unique())
    mat = np.full((len(alphas), len(hs)), np.nan)
    for i, a in enumerate(alphas):
        for j, h in enumerate(hs):
            r = sub[(sub["alpha"] == a) & (sub["half_life_days"] == h)]
            if not r.empty:
                mat[i, j] = float(r.iloc[0]["ndcg"])
    best = summary.get("best_at_200", {})
    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=np.nanmin(mat) - 0.005, vmax=np.nanmax(mat) + 0.005)
    ax.set_xticks(range(len(hs)), [f"{h:g}" for h in hs])
    ax.set_yticks(range(len(alphas)), [f"{a:.1f}" for a in alphas])
    ax.set_xlabel("Half-life H (days)")
    ax.set_ylabel("Keyword weight alpha")
    ax.set_title("Alpha x H ablation: nDCG@10 at B=200, K=10")
    for i in range(len(alphas)):
        for j in range(len(hs)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if v > np.nanpercentile(mat, 75) else "#1a2a22")
    if best:
        try:
            bi = alphas.index(float(best["alpha"]))
            bj = hs.index(float(best["half_life_days"]))
            ax.scatter([bj], [bi], marker="*", s=170, color="#c08457", edgecolor="white", linewidth=0.9, zorder=5)
            ax.text(bj, bi - 0.34, "best", ha="center", va="bottom", fontsize=8, color="#c08457", fontweight="bold")
        except Exception:
            pass
    cbar = fig.colorbar(im, ax=ax, fraction=0.043, pad=0.03)
    cbar.set_label("nDCG@10")
    ax.grid(False)
    _save(fig, out / "fig_ablation_heatmap.png")


def fig_ablation_controls(controls: pd.DataFrame, variants: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    if controls is not None and not controls.empty:
        labels = [str(x).replace(" (", "\n(") for x in controls["control"]]
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, controls["ndcg"], width=w, color="#166b4e", label="nDCG@10")
        ax.bar(x + w / 2, controls["recall"], width=w, color="#c08457", label="Recall@10")
        for xi, (a, b) in enumerate(zip(controls["ndcg"], controls["recall"])):
            ax.text(xi - w / 2, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.4)
            ax.text(xi + w / 2, b + 0.015, f"{b:.2f}", ha="center", fontsize=7.4)
        ax.set_xticks(x, labels, fontsize=7.4)
        ax.set_ylim(0, 1.05)
        ax.set_title("Single-factor controls (B=200, K=10)", loc="left")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(axis="x", visible=False)
    ax = axes[1]
    if variants is not None and not variants.empty:
        labels = ["overlap\n(Eq. 1)", "IDF-weighted", "IDF + length\n(cosine)"]
        x = np.arange(len(variants))
        w = 0.36
        ax.bar(x - w / 2, variants["ndcg"], width=w, color="#166b4e", label="nDCG@10")
        ax.bar(x + w / 2, variants["recall"], width=w, color="#c08457", label="Recall@10")
        for xi, (a, b) in enumerate(zip(variants["ndcg"], variants["recall"])):
            ax.text(xi - w / 2, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.4)
            ax.text(xi + w / 2, b + 0.015, f"{b:.2f}", ha="center", fontsize=7.4)
        ax.set_xticks(x, labels[: len(variants)], fontsize=7.6)
        ax.set_ylim(0, 1.05)
        ax.set_title("Keyword scoring variants", loc="left")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out / "fig_ablation_controls.png")


def fig_cost_accuracy(cost: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    if cost is None or cost.empty:
        return
    ndcg = {}
    for m in _present_methods(summary):
        r = _point(summary, m, 200, "ndcg")
        if r is not None:
            ndcg[m] = float(r["mean"])
    mapping = {
        "mia_score_select": "mia_lite",
        "bm25": "bm25",
        "keyword": "keyword",
        "recency": "recency",
        "random": "random",
        "dense_contriever_online": "dense_contriever",
        "dense_bge_m3_online": "dense_bge_m3",
    }
    points = []
    for _, r in cost.iterrows():
        mm = mapping.get(str(r.get("method")))
        if mm and mm in ndcg:
            x = r.get("p50_ms") if pd.notna(r.get("p50_ms")) else r.get("mean_ms")
            if pd.notna(x):
                points.append((mm, float(x), ndcg[mm]))
    if not points:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    seen = set()
    for mm, x, y in points:
        ax.scatter([x], [y], s=95, color=PALETTE[mm], edgecolor="white", linewidth=1.0, zorder=4,
                   label=method_label(mm) if mm not in seen else None)
        seen.add(mm)
        ax.annotate(
            method_label(mm), (x, y), xytext=(6, 6), textcoords="offset points",
            fontsize=8, color="#24342b",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per query (ms, log scale)")
    ax.set_ylabel("nDCG@10 at B=200, K=10")
    ax.set_title("Cost-accuracy frontier (CPU-only, cached corpus)")
    ax.legend(fontsize=7.4, loc="lower right", ncol=1)
    ax.grid(True, which="both", axis="x", alpha=0.35)
    _save(fig, out / "fig_cost_accuracy.png")


def fig_dp_gap(dp: pd.DataFrame, out: Path) -> None:
    if dp is None or dp.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), sharey=False)
    for ax, enforce, title in [
        (axes[0], True, "Same constraints (B and K)"),
        (axes[1], False, "Budget-only reference (B)"),
    ]:
        g = dp[dp["enforce_k"] == enforce]
        if g.empty:
            continue
        vals = g["gap_rel"].astype(float) * 100
        bins = np.linspace(0, max(0.1, vals.max() * 1.05), 18)
        ax.hist(vals, bins=bins, color="#166b4e", alpha=0.78, edgecolor="white")
        ax.axvline(vals.mean(), color="#c08457", linestyle="--", linewidth=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Relative objective gap (%)")
        ax.set_ylabel("Queries")
        ax.text(0.97, 0.92, f"mean={vals.mean():.2f}%\nfrac>0={(vals > 1e-9).mean()*100:.1f}%\nJaccard={g['jaccard'].mean():.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f7f5ef", ec="#dbe4dd"))
    fig.suptitle("Greedy vs. exact 0-1 DP on the audit score objective", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out / "fig_dp_gap.png")


def fig_stats_effect(stats: pd.DataFrame, out: Path) -> None:
    if stats is None or stats.empty:
        return
    sub = stats[(stats["dataset"] == "ALL") & (stats["metric"].isin(["ndcg", "recall"]))]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, metric in zip(axes, ["ndcg", "recall"]):
        g = sub[sub["metric"] == metric]
        g = g.iloc[::-1]
        y = np.arange(len(g))
        ax.errorbar(
            g["mean_diff"], y,
            xerr=[g["mean_diff"] - g["diff_ci_low"], g["diff_ci_high"] - g["mean_diff"]],
            fmt="o", color="#166b4e", ecolor="#166b4e", elinewidth=1.6, capsize=3, markersize=5,
        )
        ax.axvline(0, color="#9aa8a0", linewidth=1, linestyle="--")
        labels = []
        for _, r in g.iterrows():
            star = "*" if r.get("p_holm", 1) < 0.05 else ""
            labels.append(f"{method_label(r['method_b'])}{star}")
        ax.set_yticks(y, labels)
        ax.set_title(f"MemAudit-Lite - baseline: {metric.upper()}", loc="left")
        ax.set_xlabel("Mean paired difference (95% CI)")
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("Baseline")
    fig.suptitle("MemAudit-Lite vs. baselines at B=200, K=10 (* Holm-adjusted p < 0.05)", fontsize=11.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out / "fig_stats_effect.png")


def fig_error_composition(per_query: pd.DataFrame, out: Path) -> None:
    if per_query is None or per_query.empty:
        return
    sub = per_query[(per_query["budget"] == 200) & (per_query["top_k"] == 10)]
    if "panel" in sub.columns:
        sub = sub[sub["panel"] == "main"]
    methods = [m for m in MAIN_METHODS if m in set(sub["method"].unique()) and m != "random"]
    order = ["selected", "relevance_insufficient", "single_item_over_budget", "k_cap", "budget_exceeded"]
    labels = ["Selected", "Relevance insufficient", "Single item > budget", "K cap", "Budget exhausted"]
    colors = ["#166b4e", "#d8dfda", "#b91c1c", "#7c6bb0", "#c08457"]
    counts = {m: {r: 0.0 for r in order} for m in methods}
    for m in methods:
        g = sub[sub["method"] == m]
        for r in order:
            col = f"n_{r}" if r != "selected" else "selected_count"
            if col in g.columns:
                counts[m][r] = float(g[col].fillna(0).sum())
            elif r == "selected":
                counts[m][r] = float(g["selected_count"].fillna(0).sum())
    totals = {m: sum(counts[m].values()) for m in methods}
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    left = np.zeros(len(methods))
    for r, lab, col in zip(order, labels, colors):
        vals = np.array([counts[m][r] / max(totals[m], 1) * 100 for m in methods])
        ax.barh([method_label(m) for m in methods], vals, left=left, color=col, label=lab, height=0.62)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 5.0:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.3,
                        color="white" if r in {"selected", "single_item_over_budget", "budget_exceeded", "k_cap"} else "#2f3d35")
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of candidate decisions (%) at B=200, K=10")
    ax.set_title("Where candidates go: decision composition by method")
    ax.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    _save(fig, out / "fig_error_composition.png")


def fig_k_sensitivity(kdf: pd.DataFrame, out: Path) -> None:
    if kdf is None or kdf.empty:
        return
    sub = kdf[kdf["dataset"] == "ALL"]
    ks = sorted(sub["top_k"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), sharex=True)
    for ax, metric in zip(axes, ["ndcg", "recall"]):
        for m in _present_methods(sub):
            means = []
            for k in ks:
                r = sub[(sub["method"] == m) & (sub["top_k"] == k) & (sub["metric"] == metric)]
                means.append(float(r.iloc[0]["mean"]) if not r.empty else np.nan)
            ax.plot(ks, means, marker="o", markersize=4, linewidth=1.8, color=PALETTE[m], label=method_label(m))
        ax.set_title(f"{metric.upper()} at B=200", loc="left")
        ax.set_xlabel("K (max selected items)")
        ax.set_xticks(ks)
        ax.set_ylim(0, 1.02)
    axes[0].legend(ncol=2, fontsize=7.0, loc="lower right")
    fig.tight_layout()
    _save(fig, out / "fig_k_sensitivity.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--out", default=str(ROOT / "results" / "figures"))
    args = parser.parse_args()
    results = Path(args.results)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = _read_csv(results / "main" / "main_summary.csv")
    per_query = _read_csv(results / "main" / "per_query.csv")
    kdf = _read_csv(results / "main" / "k_sensitivity.csv")
    ablation = _read_csv(results / "ablation" / "grid_summary.csv")
    controls = _read_csv(results / "ablation" / "controls.csv")
    variants = _read_csv(results / "ablation" / "keyword_variants.csv")
    cost = _read_csv(results / "cost" / "cost_summary.csv")
    stats = _read_csv(results / "stats" / "wilcoxon_primary.csv")
    dp = _read_csv(results / "main" / "dp_reference_per_query.csv")

    queries = []
    p = data / "processed" / "benchmark_primary.jsonl"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    queries.append(json.loads(line))

    fig_architecture(out)
    if queries:
        fig_dataset_composition(queries, out)
    if summary is not None and not summary.empty:
        fig_budget_ndcg(summary, out)
        fig_budget_multi(summary, out)
        fig_cost_accuracy(cost, summary, out)
    if ablation is not None and not ablation.empty:
        fig_ablation_heatmap(ablation, _read_json(results / "ablation" / "ablation_summary.json", {}) or {}, out)
    if controls is not None and variants is not None:
        fig_ablation_controls(controls, variants, out)
    if dp is not None:
        fig_dp_gap(dp, out)
    if stats is not None:
        fig_stats_effect(stats, out)
    if per_query is not None:
        fig_error_composition(per_query, out)
    if kdf is not None:
        fig_k_sensitivity(kdf, out)

    captions = """# 图目录与数据来源

| 文件 | 内容 | 数据来源 |
|---|---|---|
| `fig_architecture.png` | 系统架构与审计数据流 | 设计（docs/02） |
| `fig_dataset_composition.png` | 数据集题量、银标准标签构成、全池规模 | `benchmark_primary.jsonl`, `benchmark_full.jsonl` |
| `fig_budget_ndcg.png` | nDCG@10 随预算变化（均值与 95% bootstrap CI） | `results/main/main_summary.csv` |
| `fig_budget_multi.png` | nDCG / Recall / U / E_rel 预算敏感性 | `results/main/main_summary.csv` |
| `fig_ablation_heatmap.png` | α×H 消融（B=200, K=10, nDCG@10） | `results/ablation/grid_summary.csv` |
| `fig_ablation_controls.png` | 单因素对照与关键词变体 | `results/ablation/controls.csv`, `keyword_variants.csv` |
| `fig_cost_accuracy.png` | 成本—精度边界（CPU, 缓存语料） | `results/cost/cost_summary.csv`, `results/main/main_summary.csv` |
| `fig_dp_gap.png` | 贪心相对 DP 的评分目标差距 | `results/main/dp_reference_per_query.csv` |
| `fig_stats_effect.png` | MIA 相对基线的配对差与 95% CI | `results/stats/wilcoxon_primary.csv` |
| `fig_error_composition.png` | 候选决策构成（B=200, K=10） | `results/main/per_query.csv` |
| `fig_k_sensitivity.png` | K=5/10/20 敏感性 | `results/main/k_sensitivity.csv` |

图中文字使用英文以避免字体缺失；中文题注见论文。所有图由 `scripts/make_figures.py` 从结果文件生成，未手工改数。
"""
    (out / "README.md").write_text(captions, encoding="utf-8")
    print(f"figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
