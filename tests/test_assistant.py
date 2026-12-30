"""Tests for the desktop AI detector and the live command parser."""
from __future__ import annotations

from mia_lite import assistant, desktop_ai
from mia_lite.audit import audit_dicts


def test_parse_method_budget_query():
    actions = assistant.parse_commands("用 BM25，预算 300，审计 lme_0001")
    assert {"action": "method", "method": "bm25"} in actions
    assert {"action": "budget", "value": 300} in actions
    assert {"action": "query", "query_id": "lme_0001"} in actions
    assert {"action": "audit"} in actions


def test_parse_tab_and_params():
    actions = assistant.parse_commands("切换到方法比较")
    assert actions == [{"action": "switch", "tab": "方法比较"}]
    actions = assistant.parse_commands("预算 200，K=10，α=0.9，半衰期 7 天")
    assert {"action": "budget", "value": 200} in actions
    assert {"action": "topk", "value": 10} in actions
    assert {"action": "alpha", "value": 0.9} in actions
    assert {"action": "half_life", "value": 7.0} in actions


def test_parse_detect_export_help():
    assert assistant.parse_commands("识别当前桌面 AI") == [{"action": "detect"}]
    assert assistant.parse_commands("导出 HTML") == [{"action": "export", "format": "html"}]
    assert assistant.parse_commands("帮助") == [{"action": "help"}]


def test_parse_realtime_controls():
    assert assistant.parse_commands("开始实时审计") == [{"action": "start_realtime"}]
    assert assistant.parse_commands("暂停") == [{"action": "pause"}]
    assert assistant.parse_commands("继续实时审计") == [{"action": "resume"}]
    assert assistant.parse_commands("停止实时审计") == [{"action": "stop"}]
    assert assistant.parse_commands("切换到实时审计") == [{"action": "switch", "tab": "实时审计"}]


def test_detect_desktop_ai_shape():
    result = desktop_ai.detect_desktop_ai()
    assert set(result) >= {"clients", "foreground", "primary", "local_services"}
    assert isinstance(result["clients"], list)
    assert isinstance(result["local_services"], list)
    assert "当前桌面" in desktop_ai.summary_text(result)


def test_strict_anomaly_rejection():
    dialog = {
        "conversation_id": "c1",
        "query_id": "q1",
        "question": "用户喜欢什么编程语言？",
        "time_reference": "2026-12-30",
        "messages": ["用户之前学习过 Python。"],
    }
    memory = {
        "conversation_id": "c1",
        "memories": [
            {"memory_id": "M001", "text": "用户喜欢使用 Python 编程。", "created_at": "2026-12-20"},
            {"memory_id": "M002", "text": "用户计划明年学习 Rust。", "created_at": "2027-01-15"},
        ],
    }
    result = audit_dicts(dialog, memory, reject_anomalies=True)
    by_id = {c.memory_id: c for c in result.candidates}
    assert by_id["M001"].reason == "selected"
    assert by_id["M002"].reason == "data_anomaly"
    assert result.overview["reason_counts"]["data_anomaly"] == 1
