"""Human-readable audit reports (Markdown and standalone HTML)."""
from __future__ import annotations

import html as html_lib
from typing import Any

from .schema import AuditResult, iso
from .selection import REASON_LABELS_ZH
from .text import escape_markdown_cell, truncate_text

_CSS = """
:root { --ink:#16221c; --muted:#5c6b63; --line:#dbe4dd; --bg:#f5f8f5; --card:#ffffff;
        --green:#166b4e; --green2:#e7f4ee; --amber:#9a5b00; --amber2:#fff3d9;
        --red:#9b2c2c; --red2:#fdecec; --blue:#1d4e89; --blue2:#eaf1fb; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:"Segoe UI","Microsoft YaHei","PingFang SC",Arial,sans-serif;
       line-height:1.65; font-size:14px; }
.wrap { max-width:1180px; margin:0 auto; padding:36px 28px 64px; }
header.hero { background:linear-gradient(135deg,#0f3d2e 0%,#166b4e 55%,#2e8b6a 100%);
              color:#fff; border-radius:18px; padding:32px 36px; margin-bottom:22px; }
header.hero .kicker { text-transform:uppercase; letter-spacing:.16em; font-size:11px; opacity:.78; }
header.hero h1 { margin:8px 0 6px; font-size:29px; line-height:1.25; }
header.hero p { margin:0; opacity:.9; max-width:850px; }
.meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
.pill { background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22);
        border-radius:999px; padding:4px 11px; font-size:12px; }
.cards { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:18px 0 22px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:15px 16px; }
.card .v { font-size:24px; font-weight:700; letter-spacing:-.02em; }
.card .l { color:var(--muted); font-size:11px; margin-top:2px; text-transform:uppercase; letter-spacing:.08em; }
.card.good { background:var(--green2); border-color:#c7e5d7; }
.card.warn { background:var(--amber2); border-color:#f0dca8; }
section { background:var(--card); border:1px solid var(--line); border-radius:16px;
          padding:24px 26px; margin:16px 0; }
h2 { font-size:18px; margin:0 0 12px; border-left:4px solid var(--green);
     padding-left:11px; }
h3 { font-size:14px; margin:20px 0 8px; color:#244438; }
p { margin:8px 0; }
code { background:#eef3ef; border-radius:5px; padding:2px 5px; font-size:12px;
       font-family:Consolas,"SFMono-Regular",monospace; }
pre { background:#0f1d18; color:#d9efe5; border-radius:11px; padding:14px 16px;
      overflow:auto; font-size:12px; line-height:1.55; }
table { width:100%; border-collapse:collapse; font-size:12px; margin:10px 0 4px; }
th { text-align:left; background:#eef5f0; color:#234435; font-weight:600;
     padding:8px 9px; border-bottom:1px solid #cfdfd5; white-space:nowrap; }
td { padding:7px 9px; border-bottom:1px solid #edf2ee; vertical-align:top; }
tr:last-child td { border-bottom:none; }
.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.tag { display:inline-block; border-radius:999px; padding:2px 8px; font-size:11px; font-weight:600; }
.tag.sel { background:var(--green2); color:var(--green); }
.tag.rel { background:#eef0ee; color:#526057; }
.tag.bud { background:var(--amber2); color:var(--amber); }
.tag.over { background:var(--red2); color:var(--red); }
.tag.k { background:var(--blue2); color:var(--blue); }
.muted { color:var(--muted); }
.small { font-size:11px; }
.block { background:#f8faf8; border:1px solid #e4ebe6; border-radius:11px; padding:13px 15px; margin:10px 0; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.formula { font-family:Cambria,"Times New Roman",serif; font-size:15px; }
ul,ol { padding-left:22px; margin:8px 0; }
footer { text-align:center; color:var(--muted); font-size:11px; margin-top:26px; }
@media (max-width:820px) { .cards { grid-template-columns:repeat(2,1fr); } .grid2 { grid-template-columns:1fr; } .wrap { padding:18px 12px 40px; } }
@media print { body { background:#fff; } .wrap { max-width:none; padding:0; } section { break-inside:avoid; border-color:#ddd; } header.hero { -webkit-print-color-adjust:exact; print-color-adjust:exact; } }
"""


def _reason_tag(reason: str) -> str:
    cls = {
        "selected": "sel",
        "relevance_insufficient": "rel",
        "single_item_over_budget": "over",
        "k_cap": "k",
        "budget_exceeded": "bud",
    }.get(reason, "rel")
    return f'<span class="tag {cls}">{html_lib.escape(REASON_LABELS_ZH.get(reason, reason))}</span>'


def _md_table(headers: list[str], rows: list[list[Any]], *, align: list[str] | None = None) -> str:
    align = align or ["left"] * len(headers)
    sep = {"left": ":---", "right": "---:", "center": ":---:"}
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep[a] for a in align) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def render_audit_markdown(result: AuditResult) -> str:
    ov = result.overview
    sel = [c for c in result.candidates if c.selected]
    rej = [c for c in result.candidates if not c.selected]
    q = result.dialog
    method = ov.get("method", "mia_lite")
    method_label = ov.get("method_label") or ("MemAudit-Lite" if method == "mia_lite" else method)
    is_mia = method == "mia_lite"
    lines: list[str] = []
    lines.append("# MemAudit-Lite 记忆筛选审计报告")
    lines.append("")
    lines.append(f"> 审计编号：`{result.audit_id}` ｜ 生成时间：{iso(result.generated_at)} ｜ 模式：离线、无模型调用 ｜ 排序方法：{method_label}")
    lines.append("")
    if is_mia:
        lines.append(
            f"本报告对 **{ov['n_candidates']}** 条候选记忆执行了“关键词重叠 + 时间衰减”复合评分，"
            f"在 Token 预算 **{ov['budget']}** 与条数上限 **{ov['top_k']}** 下选入 **{ov['n_selected']}** 条，"
            f"使用 **{ov['tokens_used']}** Token（利用率 **{ov['budget_utilization']*100:.1f}%**）。"
            f"每条候选的评分构成、Token 占用、排序位置和淘汰原因均可在下文与 `audit_result.json` 中逐条核对。"
        )
    else:
        lines.append(
            f"本报告使用对照方法 **{method_label}** 对 **{ov['n_candidates']}** 条候选记忆排序，"
            f"在 Token 预算 **{ov['budget']}** 与条数上限 **{ov['top_k']}** 下选入 **{ov['n_selected']}** 条，"
            f"使用 **{ov['tokens_used']}** Token（利用率 **{ov['budget_utilization']*100:.1f}%**）。"
            f"该报告的 K_i/T_i 列不适用（显示为 0），排序依据为 {method_label} 的方法得分；"
            f"评分与装入规则以 `audit_result.json` 的 `components` 为准。"
        )
    lines.append("")

    lines.append("## 1 运行信息")
    lines.append("")
    rows = [
        ["审计编号", f"`{result.audit_id}`"],
        ["生成时间 (UTC)", iso(result.generated_at) or ""],
        ["对话编号", q.get("conversation_id", "")],
        ["查询编号", q.get("query_id", "")],
        ["当前问题", escape_markdown_cell(q.get("question", ""))],
        ["时间基准 (UTC)", q.get("time_reference", "")],
        ["对话轮数", str(q.get("n_turns", 0))],
        ["候选记忆数", str(ov["n_candidates"])],
        ["输入文件", escape_markdown_cell(
            f"{result.input_meta.dialog_path or '(dict)'} / {result.input_meta.memory_path or '(dict)'}"
        )],
        ["输入 SHA-256", escape_markdown_cell(
            f"dialog={result.input_meta.dialog_sha256 or '-'}; memory={result.input_meta.memory_sha256 or '-'}"
        )],
        ["Token 计数器", f"{result.tokenizer.get('mode')} ({result.tokenizer.get('encoding')}); "
                      f"tiktoken {result.tokenizer.get('library_version') or '-'}"],
        ["评分参数", f"α={ov['alpha']}, β={ov['beta']}, H={ov['half_life_days']} 天, keyword_mode={ov['keyword_mode']}"],
        ["预算 / 条数上限", f"B={ov['budget']}, K={ov['top_k']}"],
        ["运行耗时", f"{result.runtime_ms:.2f} ms"],
        ["运行环境", f"Python {result.environment.get('python')}; {result.environment.get('platform')}"],
    ]
    lines.append(_md_table(["项目", "内容"], rows))
    lines.append("")

    lines.append("## 2 筛选概览")
    lines.append("")
    card_rows = [
        ["候选记忆", str(ov["n_candidates"])],
        ["入选 / 淘汰", f"{ov['n_selected']} / {ov['n_rejected']}"],
        ["Token 使用 / 剩余", f"{ov['tokens_used']} / {ov['tokens_remaining']}"],
        ["预算利用率 U", f"{ov['budget_utilization']*100:.2f}%"],
        ["入选平均 Token", f"{ov['selected_tokens_mean']:.2f}"],
        ["得分和（入选）", f"{ov['selected_score_sum']:.6f}"],
        ["时间异常条目", str(ov["n_time_anomalies"])],
        ["零分条目", str(ov["n_zero_score"])],
    ]
    lines.append(_md_table(["指标", "数值"], card_rows, align=["left", "right"]))
    lines.append("")
    lines.append("**淘汰原因分布**")
    lines.append("")
    reason_rows = []
    for code, n in ov["reason_counts"].items():
        reason_rows.append([code, REASON_LABELS_ZH.get(code, code), str(n)])
    lines.append(_md_table(["原因代码", "中文说明", "条目数"], reason_rows, align=["left", "left", "right"]))
    lines.append("")

    lines.append("## 3 入选记忆")
    lines.append("")
    if sel:
        rows = []
        for c in sel:
            comp = c.components
            rows.append(
                [
                    str(c.rank),
                    f"`{c.memory_id}`",
                    escape_markdown_cell(truncate_text(c.text, 110)),
                    f"{comp.get('keyword', 0):.4f}",
                    f"{comp.get('time', 0):.4f}",
                    f"{c.score:.4f}",
                    str(c.token_count),
                    str(c.cumulative_tokens),
                    escape_markdown_cell(", ".join(c.source_ids) or "-"),
                ]
            )
        if is_mia:
            headers = ["排名", "记忆编号", "文本（节选）", "K_i", "T_i", "S_i", "Token", "累计 Token", "来源"]
            aligns = ["right", "left", "left", "right", "right", "right", "right", "right", "left"]
        else:
            headers = ["排名", "记忆编号", "文本（节选）", "方法得分", "Token", "累计 Token", "来源"]
            aligns = ["right", "left", "left", "right", "right", "right", "left"]
            rows = [
                [r[0], r[1], r[2], f"{float(r[5]):.4f}", r[6], r[7], r[8]] for r in rows
            ]
        lines.append(_md_table(headers, rows, align=aligns))
    else:
        lines.append("本次审计没有记忆入选。请检查预算、条数上限或候选文本是否为空。")
    lines.append("")

    lines.append("## 4 淘汰记忆")
    lines.append("")
    if rej:
        rows = []
        for c in rej:
            rows.append(
                [
                    str(c.rank),
                    f"`{c.memory_id}`",
                    escape_markdown_cell(truncate_text(c.text, 80)),
                    f"{c.score:.4f}",
                    str(c.token_count),
                    REASON_LABELS_ZH.get(c.reason, c.reason),
                    escape_markdown_cell(c.reason_detail),
                ]
            )
        lines.append(
            _md_table(
                ["排序位置", "记忆编号", "文本（节选）", "综合得分", "Token", "淘汰原因", "说明"],
                rows,
                align=["right", "left", "left", "right", "right", "left", "left"],
            )
        )
    else:
        lines.append("本次审计没有淘汰记忆。")
    lines.append("")

    lines.append("## 5 评分与筛选规则")
    lines.append("")
    if is_mia:
        lines.append("查询关键词集合为 $Q$，第 $i$ 条记忆的关键词集合为 $M_i$，$|\\cdot|$ 表示集合基数：")
        lines.append("")
        lines.append("- 关键词分数：$K_i = |Q \\cap M_i| / |Q|$；当 $Q$ 为空时 $K_i=0$ 并在报告中标记。")
        lines.append("- 时间分数：$T_i = 2^{-d_i/H}$，$d_i$ 为时间基准与记忆创建时间之差（天）；缺失、非法或晚于时间基准时 $T_i=0$ 并标记时间异常。")
        lines.append("- 综合分数：$S_i = \\alpha K_i + \\beta T_i$，$\\alpha+\\beta=1$。")
        lines.append("- 平局规则：$S_i$ 相同按 $K_i$ 降序，再按 `memory_id` 升序，保证同一输入输出唯一。")
    else:
        lines.append(f"本报告排序方法为 **{method_label}**；评分公式不适用 MemAudit-Lite 的 αK+βT 复合公式，详见 `audit_result.json` 的 `components`。")
        lines.append("")
    lines.append("- 装入规则：零分条目先记为“相关性不足”；单条 Token 超过总预算记为“单条超预算”；其余按分数降序贪心装入，受剩余预算与条数上限共同约束；到达 $K$ 上限记为“条数上限”，装不下记为“预算不足”。")
    lines.append("")
    lines.append("**参数说明**")
    lines.append("")
    p_rows = [
        ["α (关键词权重)", f"{ov['alpha']}"],
        ["β = 1 - α (时间权重)", f"{ov['beta']}"],
        ["H (半衰期，天)", f"{ov['half_life_days']}"],
        ["关键词模式", str(ov["keyword_mode"])],
        ["预算 B (Token)", str(ov["budget"])],
        ["条数上限 K", str(ov["top_k"])],
        ["最小分数阈值", str(ov["min_score"])],
        ["Token 计数口径", f"{result.tokenizer.get('mode')} / {result.tokenizer.get('encoding')}；仅统计候选记忆文本"],
        ["时间基准", q.get("time_reference", "")],
    ]
    lines.append(_md_table(["参数", "取值"], p_rows))
    lines.append("")
    if result.dp_reference:
        dp = result.dp_reference
        same = dp["same_constraints"]
        bonly = dp["budget_only"]
        lines.append("### 动态规划参照（仅针对给定评分目标）")
        lines.append("")
        lines.append(
            "把预算装入视为 0-1 背包：在 Token 总和不超预算（以及条数上限）的约束下最大化入选条目的评分和。"
            "下表的“最优”是**相对于本报告评分函数**的最优，不代表真实相关性最优。"
        )
        lines.append("")
        dp_rows = [
            ["同约束 (B 与 K)", f"{same['greedy_score']:.6f}", f"{same['dp_score']:.6f}",
             f"{same['gap_rel']*100:.3f}%", f"{same['greedy_tokens']} / {same['dp_tokens']}",
             f"{same['jaccard']:.3f}"],
            ["仅预算 (B)", f"{bonly['greedy_score']:.6f} / {bonly['greedy_tokens']} tok",
             f"{bonly['dp_score']:.6f} / {bonly['dp_tokens']} tok",
             f"{bonly['gap_rel']*100:.3f}%", f"{bonly['greedy_tokens']} / {bonly['dp_tokens']}",
             f"{bonly['jaccard']:.3f}"],
        ]
        lines.append(_md_table(
            ["参照口径", "贪心得分", "DP 得分", "相对差距", "Token 使用（贪心 / DP）", "Jaccard"],
            dp_rows,
            align=["left", "right", "right", "right", "right", "right"],
        ))
        lines.append("")
        lines.append(
            f"同约束下贪心与 DP 的入选集合 Jaccard 为 {same['jaccard']:.3f}；"
            f"贪心相对评分目标的损失为 {same['gap_rel']*100:.3f}%。"
            "差距为 0 说明在给定评分下贪心恰好达到目标最优，并不说明评分本身有效。"
        )
        lines.append("")

    lines.append("## 6 数据质量与时间异常")
    lines.append("")
    lines.append(f"校验与时间异常汇总：{', '.join(result.warnings) if result.warnings else '无'}。")
    lines.append("")
    anomalies = [c for c in result.candidates if c.components.get("time_anomaly")]
    if anomalies:
        rows = []
        for c in anomalies[:20]:
            rows.append([
                f"`{c.memory_id}`",
                str(c.components.get("time_anomaly")),
                iso(c.created_at) or "-",
                "-" if c.components.get("age_days") is None else f"{c.components['age_days']:.2f}",
            ])
        lines.append(_md_table(["记忆编号", "异常代码", "created_at", "年龄（天）"], rows))
        if len(anomalies) > 20:
            lines.append("")
            lines.append(f"仅展示前 20 条，共 {len(anomalies)} 条时间异常；完整列表见 `audit_result.json` 与 `candidates.csv`。")
    else:
        lines.append("未发现时间异常。")
    lines.append("")

    lines.append("## 7 复现方式")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python -m mia_lite audit --dialog "
        + (result.input_meta.dialog_path or "dialog.json")
        + " --memory "
        + (result.input_meta.memory_path or "memory.json")
        + f" --out reports/audit_demo --budget {ov['budget']} --top-k {ov['top_k']}"
        + f" --alpha {ov['alpha']} --half-life {ov['half_life_days']}"
        + f" --keyword-mode {ov['keyword_mode']} --tokenizer {result.tokenizer.get('requested_mode')}"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "同一输入、配置与 Token 计数器会产生相同的候选排序、入选集合与淘汰原因；"
        "`audit_result.json`、`candidates.csv` 与 `run_manifest.json` 保存了逐条结果、配置与环境快照。"
    )
    lines.append("")

    lines.append("## 8 解释边界")
    lines.append("")
    lines.append("- 本工具仅做给定候选集合上的离线筛选审计，不调用在线大模型，不替代真实系统的在线注入日志。")
    lines.append("- 评分只使用关键词集合重叠与指数时间衰减；不包含语义相似度、事实更新或敏感信息判断。")
    lines.append("- DP 的“最优”只针对本报告的评分目标；预算利用率高不等于注入内容更有用。")
    lines.append("- 报告中的 Token 数只统计候选记忆文本，不含系统提示词、当前问题与模板。")
    lines.append("- 若记忆缺少 `created_at` 或时间晚于时间基准，$T_i=0$；此时排序主要由关键词分数决定，不能据此推断记忆本身失效。")
    lines.append("")
    lines.append(f"*MemAudit-Lite {result.environment.get('mia_lite', '')} · 审计编号 {result.audit_id}*")
    lines.append("")
    return "\n".join(lines)


def render_audit_html(result: AuditResult) -> str:
    """Standalone, print-friendly HTML version of the audit report."""
    md = render_audit_markdown(result)
    try:
        import markdown

        body = markdown.markdown(
            md,
            extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
        )
    except Exception:  # pragma: no cover - markdown is a declared dependency
        body = "<pre>" + html_lib.escape(md) + "</pre>"
    # Convert tags for reasons (markdown escapes raw html by default? python-markdown passes raw HTML).
    ov = result.overview
    cards = [
        ("候选记忆", str(ov["n_candidates"]), ""),
        ("入选", str(ov["n_selected"]), "good"),
        ("Token 使用", f"{ov['tokens_used']} / {ov['budget']}", "good" if ov["budget_utilization"] > 0.5 else ""),
        ("预算利用率", f"{ov['budget_utilization']*100:.1f}%", "good" if ov["budget_utilization"] > 0.5 else "warn"),
        ("时间异常", str(ov["n_time_anomalies"]), "warn" if ov["n_time_anomalies"] else ""),
    ]
    cards_html = "".join(
        f'<div class="card {cls}"><div class="v">{html_lib.escape(v)}</div><div class="l">{html_lib.escape(l)}</div></div>'
        for l, v, cls in cards
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MemAudit-Lite 记忆筛选审计报告 · {html_lib.escape(result.audit_id)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
<header class="hero">
  <div class="kicker">Memory Injection Audit Lite · Offline Audit Report</div>
  <h1>对话记忆筛选审计报告</h1>
  <p>逐条记录候选记忆的评分构成、Token 成本、排序位置、入选状态与淘汰原因，使“记忆为什么被选中或淘汰”可复核。</p>
  <div class="meta">
    <span class="pill">审计编号 {html_lib.escape(result.audit_id)}</span>
    <span class="pill">B = {ov['budget']} tokens</span>
    <span class="pill">K = {ov['top_k']}</span>
    <span class="pill">α = {ov['alpha']} · H = {ov['half_life_days']}d</span>
    <span class="pill">离线 · 无模型调用</span>
  </div>
</header>
<div class="cards">{cards_html}</div>
{body}
<footer>Generated by MemAudit-Lite {html_lib.escape(str(result.environment.get('mia_lite', '')))} · {html_lib.escape(iso(result.generated_at) or '')}</footer>
</div>
</body>
</html>
"""
