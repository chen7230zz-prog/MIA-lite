"""Execute parsed AI commands against the running desktop window."""
from __future__ import annotations

from typing import Any

from mia_lite import assistant, desktop_ai

TAB_KEYS = {
    "审计": "audit",
    "实时审计": "realtime",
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
    realtime = window._views.get("realtime")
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
            if realtime is not None and not realtime.is_active():
                ridx = realtime.method.findData(item.get("method"))
                if ridx >= 0:
                    realtime.method.setCurrentIndex(ridx)
        elif action == "budget":
            audit.budget.setValue(int(item["value"]))
            if realtime is not None and not realtime.is_active():
                realtime.budget.setValue(int(item["value"]))
            log.append(f"预算 B 已设为 {int(item['value'])}。")
        elif action == "topk":
            audit.topk.setValue(int(item["value"]))
            if realtime is not None and not realtime.is_active():
                realtime.topk.setValue(int(item["value"]))
            log.append(f"条数上限 K 已设为 {int(item['value'])}。")
        elif action == "alpha":
            audit.alpha.setValue(float(item["value"]))
            if realtime is not None and not realtime.is_active():
                realtime.alpha.setValue(float(item["value"]))
            log.append(f"α 已设为 {float(item['value']):.2f}。")
        elif action == "half_life":
            audit.half_life.setValue(float(item["value"]))
            if realtime is not None and not realtime.is_active():
                realtime.half_life.setValue(float(item["value"]))
            log.append(f"半衰期 H 已设为 {float(item['value']):g} 天。")
        elif action == "audit":
            if audit._live_paused:
                audit.set_live_paused(False)
            audit._rerun()
            ov = (audit._payload or {}).get("overview", {})
            log.append(
                f"审计完成：入选 {ov.get('n_selected', 0)}/{ov.get('n_candidates', 0)}，"
                f"Token {ov.get('tokens_used', 0)}/{ov.get('budget', 0)}。"
            )
        elif action == "start_realtime":
            if realtime is None:
                log.append("当前程序没有实时审计页。")
            else:
                window._switch("realtime")
                if realtime.is_active():
                    log.append("实时审计已在运行；可输入“暂停”“继续”或“停止”。")
                else:
                    realtime.start()
                    log.append(f"已开始实时审计：共 {realtime._total} 题；可随时输入“暂停”“继续”或“停止”。")
        elif action == "pause":
            if realtime is not None and realtime.is_active() and realtime._state == "running":
                realtime.pause()
                log.append(f"实时审计已暂停：{realtime._done}/{realtime._total}。")
            elif not audit._live_paused:
                audit.set_live_paused(True)
                log.append("已暂停审计页的实时重算；输入“继续”可恢复。")
            else:
                log.append("当前审计已处于暂停状态。")
        elif action == "resume":
            if realtime is not None and realtime._state == "paused":
                realtime.resume()
                log.append(f"实时审计已继续：{realtime._done}/{realtime._total}。")
            elif audit._live_paused:
                audit.set_live_paused(False)
                log.append("审计页实时重算已恢复。")
            else:
                log.append("当前没有暂停中的审计。")
        elif action == "stop":
            if realtime is not None and realtime.is_active():
                realtime.stop()
                log.append(f"正在停止实时审计：{realtime._done}/{realtime._total}。")
            else:
                log.append("当前没有运行中的实时批量审计。")
        elif action == "export":
            fmt = item.get("format", "md")
            path = audit.export_snapshot(fmt)
            log.append(f"已导出：{path}" if path else "当前没有可导出的审计结果。")
        elif action == "unknown":
            log.append(f"未识别：“{item.get('text', '')}”。输入“帮助”查看示例。")
    return log
