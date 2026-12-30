"""Parse short Chinese/English commands into MemAudit-Lite UI actions.

The parser is deterministic and works offline.  It is used by the desktop
program's "AI 联动" page and by the ``ask`` command of the CLI, so a user or an
external assistant can request an audit without navigating the interface.
"""
from __future__ import annotations

import re
from typing import Any

TAB_WORDS = [
    ("实时审计", ("实时审计", "实时", "批量", "realtime", "live")),
    ("方法比较", ("方法比较", "方法对比", "对照", "compare")),
    ("参数与成本", ("参数与成本", "参数", "消融", "成本", "ablation")),
    ("数据与标注", ("数据与标注", "数据", "标注", "data")),
    ("文档与结果", ("文档与结果", "文档", "报告", "result")),
    ("审计", ("审计页", "审计", "audit")),
]
METHOD_WORDS = [
    ("dense_bge_m3", ("bge-m3", "bge", "稠密")),
    ("dense_contriever", ("contriever",)),
    ("bm25", ("bm25",)),
    ("keyword", ("keyword", "关键词")),
    ("recency", ("recency", "最近")),
    ("random", ("random", "随机")),
    ("mia_lite", ("memaudit", "mem-audit", "mia-lite", "mia_lite", "默认方法", "本方法")),
]
HELP = """可用指令示例：
  识别当前桌面 AI
  开始实时审计 / 暂停 / 继续 / 停止
  切换到方法比较
  用 BM25，预算 300，审计 lme_0001
  预算 200，K=10，α=0.8，半衰期 30 天
  导出 Markdown / 导出 HTML
  帮助"""


def _split_clauses(text: str) -> list[str]:
    parts = re.split(r"[，,；;。\n]+|然后|并且|并(?=用|把|打开|切换|导出|审计|运行)", text)
    return [p.strip() for p in parts if p.strip()]


def parse_commands(text: str) -> list[dict[str, Any]]:
    """Return an ordered list of action dictionaries."""
    actions: list[dict[str, Any]] = []
    clean = (text or "").strip()
    if not clean:
        return [{"action": "help"}]
    for clause in _split_clauses(clean):
        low = clause.lower()
        matched = False
        if re.search(r"(识别|检测|查看|看看).*(ai|桌面|当前)|当前.*ai|桌面.*ai|desktop ai|detect", low):
            actions.append({"action": "detect"})
            continue
        if re.search(r"帮助|help|指令|怎么用", low):
            actions.append({"action": "help"})
            continue
        if re.search(r"暂停|停一下|pause", low):
            actions.append({"action": "pause"})
            continue
        if re.search(r"^(继续|恢复)|继续.*(审计|实时|运行|批量)|恢复.*(审计|实时|运行|批量)|resume", low):
            actions.append({"action": "resume"})
            continue
        if re.search(r"^(停止|终止|结束)|停止.*(审计|实时|运行|批量)|终止.*(审计|实时|运行|批量)|stop", low):
            actions.append({"action": "stop"})
            continue
        if re.search(
            r"(开始|启动|运行|执行).*(实时|批量)|(实时|批量).*(开始|启动|运行|执行)",
            low,
        ):
            actions.append({"action": "start_realtime"})
            continue
        # query id + audit
        qids = re.findall(r"\b([a-z]+_\d{4})\b", low)
        if qids:
            for qid in qids:
                actions.append({"action": "query", "query_id": qid})
            matched = True
        # method
        for code, words in METHOD_WORDS:
            if any(w in low for w in words):
                actions.append({"action": "method", "method": code})
                matched = True
                break
        # budget
        m = re.search(r"(?:预算|budget|\bb\b)\s*(?:=|为|是|调到|设为|改成|到)?\s*(\d+)", low)
        if m:
            actions.append({"action": "budget", "value": int(m.group(1))})
            matched = True
        # top-k
        m = re.search(r"(?:条数|top[-_ ]?k|\bk\b)\s*(?:=|为|是|调到|设为|改成|到)?\s*(\d+)", low)
        if m:
            actions.append({"action": "topk", "value": int(m.group(1))})
            matched = True
        # alpha
        m = re.search(r"(?:α|alpha)\s*(?:=|为|是|调到|设为|改成|到)?\s*([0-9]*\.?[0-9]+)", low)
        if m:
            actions.append({"action": "alpha", "value": float(m.group(1))})
            matched = True
        # half-life
        m = re.search(r"(?:半衰期|half[-_ ]?life|\bh\b)\s*(?:=|为|是|调到|设为|改成|到)?\s*([0-9]*\.?[0-9]+)", low)
        if m:
            actions.append({"action": "half_life", "value": float(m.group(1))})
            matched = True
        # export
        if "导出" in clause or "export" in low:
            fmt = "html" if "html" in low else "md"
            actions.append({"action": "export", "format": fmt})
            continue
        # tab switching (avoid treating a plain audit command as a tab switch)
        if not qids and not any(w in low for w in ("预算", "budget", "条数", "top", "α", "alpha", "半衰期", "half")):
            switched = False
            for tab, words in TAB_WORDS:
                if any(w == low or w in low for w in words):
                    if tab == "审计" and re.search(r"(运行|重新|计算|执行|开始)", low):
                        actions.append({"action": "audit"})
                    else:
                        actions.append({"action": "switch", "tab": tab})
                    switched = True
                    matched = True
                    break
            if switched:
                continue
        # audit / recompute
        if re.search(r"(审计|重算|重新计算|运行|计算|应用|执行|audit|run)", low):
            if not any(a["action"] == "audit" for a in actions):
                actions.append({"action": "audit"})
            matched = True
        if not matched:
            actions.append({"action": "unknown", "text": clause})
    return actions


def describe_actions(actions: list[dict[str, Any]]) -> str:
    names = {
        "detect": "识别桌面 AI",
        "switch": "切换页签",
        "query": "选择查询",
        "method": "切换方法",
        "budget": "设置预算",
        "topk": "设置条数上限",
        "alpha": "设置 α",
        "half_life": "设置半衰期",
        "export": "导出报告",
        "audit": "重新审计",
        "start_realtime": "开始实时审计",
        "pause": "暂停",
        "resume": "继续",
        "stop": "停止",
        "help": "显示帮助",
        "unknown": "未识别指令",
    }
    parts = []
    for a in actions:
        label = names.get(a["action"], a["action"])
        extra = {k: v for k, v in a.items() if k != "action"}
        parts.append(label + (f" {extra}" if extra else ""))
    return "；".join(parts) if parts else "无动作"
