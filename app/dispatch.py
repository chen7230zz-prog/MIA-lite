"""Execute parsed AI commands against the running desktop window."""
from __future__ import annotations

from typing import Any

from mia_lite import assistant, desktop_ai

TAB_KEYS = {
    "审计": "audit",
    "方法比较": "compare",
    "参数与成本": "ablation",
    "数据与标注": "data",
    "文档与结果": "reports",
    "AI 联动": "ai",
}


def run_ai_command(window: Any, text: str) -> list[str]:
    actions = assistant.parse_commands(text)
    log: list[str] = []
    audit = window._views["audit"]
    ai = window._views["ai"]
    if not actions:
        return ["未识别到指令，输入“帮助”查看示例。"]
    for item in actions:
        action = item.get("action")
        if action == "detect":
            result = desktop_ai.detect_desktop_ai()
            ai.refresh_with(result)
            log.extend(desktop_ai.summary_text(result).splitlines())
        elif action == "help":
            log.append(assistant.HELP)
        elif action == "switch":
            label = item.get("tab", "")
            key = TAB_KEYS.get(label)
            if key:
                window._switch(key)
                log.append(f"已切换到“{label}”页签。")
            else:
                log.append(f"未找到页签：{label}")
        elif action == "query":
            qid = item.get("query_id", "")
            window.open_query(qid)
            ok = audit._current_query and audit._current_query.get("query_id") == qid
            log.append(f"已选择查询 {qid}。" if ok else f"未找到查询 {qid}。")
        elif action == "method":
            idx = audit.method.findData(item.get("method"))
            if idx >= 0:
                audit.method.setCurrentIndex(idx)
                log.append(f"方法已切换为：{audit.method.currentText()}")
            else:
                log.append(f"未找到方法：{item.get('method')}")
        elif action == "budget":
            audit.budget.setValue(int(item["value"]))
            log.append(f"预算 B 已设为 {int(item['value'])}。")
        elif action == "topk":
            audit.topk.setValue(int(item["value"]))
            log.append(f"条数上限 K 已设为 {int(item['value'])}。")
        elif action == "alpha":
            audit.alpha.setValue(float(item["value"]))
            log.append(f"α 已设为 {float(item['value']):.2f}。")
        elif action == "half_life":
            audit.half_life.setValue(float(item["value"]))
            log.append(f"半衰期 H 已设为 {float(item['value']):g} 天。")
        elif action == "audit":
            audit._rerun()
            ov = (audit._payload or {}).get("overview", {})
            log.append(
                f"审计完成：入选 {ov.get('n_selected', 0)}/{ov.get('n_candidates', 0)}，"
                f"Token {ov.get('tokens_used', 0)}/{ov.get('budget', 0)}。"
            )
        elif action == "export":
            fmt = item.get("format", "md")
            path = audit.export_snapshot(fmt)
            log.append(f"已导出：{path}" if path else "当前没有可导出的审计结果。")
        elif action == "unknown":
            log.append(f"未识别：“{item.get('text', '')}”。输入“帮助”查看示例。")
    return log
