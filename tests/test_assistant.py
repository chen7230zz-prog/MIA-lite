"""Tests for the desktop AI detector and the live command parser."""
from __future__ import annotations

from mia_lite import assistant, desktop_ai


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


def test_detect_desktop_ai_shape():
    result = desktop_ai.detect_desktop_ai()
    assert set(result) >= {"clients", "foreground", "primary", "local_services"}
    assert isinstance(result["clients"], list)
    assert isinstance(result["local_services"], list)
    assert "当前桌面" in desktop_ai.summary_text(result)
