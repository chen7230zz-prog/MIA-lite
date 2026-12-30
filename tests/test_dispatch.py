"""Tests for executing AI commands against the desktop window."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from app.main import MainWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    win = MainWindow()
    win.show()
    qapp.processEvents()
    yield win
    realtime = win._views["realtime"]
    realtime.shutdown()
    win.close()
    qapp.processEvents()


def wait_for(qapp, predicate, timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    qapp.processEvents()
    return bool(predicate())


def test_dispatch_help_switch_and_unknown(window, qapp):
    logs = window.run_ai_command("帮助")
    assert any("可用指令示例" in line for line in logs)
    logs = window.run_ai_command("切换到方法比较")
    assert window.stack.currentWidget() is window._views["compare"]
    assert any("方法比较" in line for line in logs)
    logs = window.run_ai_command("今天天气怎么样")
    assert any("未识别" in line for line in logs)


def test_dispatch_params_query_audit_and_export(window, qapp):
    audit = window._views["audit"]
    logs = window.run_ai_command("用 BM25，预算 300，K=8，α=0.9，半衰期 7 天，审计 lme_0001")
    qapp.processEvents()
    assert audit.method.currentData() == "bm25"
    assert audit.budget.value() == 300
    assert audit.topk.value() == 8
    assert audit.alpha.value() == pytest.approx(0.9)
    assert audit.half_life.value() == pytest.approx(7.0)
    assert audit._current_query["query_id"] == "lme_0001"
    assert any("方法已切换" in line for line in logs)
    assert any("预算 B 已设为 300" in line for line in logs)
    assert any("条数上限 K 已设为 8" in line for line in logs)
    assert any("审计完成" in line for line in logs)
    assert window._views["realtime"].method.currentData() == "bm25"

    logs = window.run_ai_command("导出 HTML")
    path = next((line.split("：", 1)[1] for line in logs if line.startswith("已导出：")), "")
    assert path and Path(path).exists()
    Path(path).unlink()


def test_dispatch_pause_resume_fallback_to_audit_page(window, qapp):
    audit = window._views["audit"]
    logs = window.run_ai_command("暂停")
    assert audit._live_paused is True
    assert any("已暂停" in line for line in logs)
    logs = window.run_ai_command("暂停")
    assert any("已处于暂停状态" in line for line in logs)
    logs = window.run_ai_command("继续")
    assert audit._live_paused is False
    assert any("已恢复" in line for line in logs)
    logs = window.run_ai_command("继续")
    assert any("没有暂停中" in line for line in logs)
    logs = window.run_ai_command("停止")
    assert any("没有运行中" in line for line in logs)


def test_dispatch_realtime_start_pause_resume_stop(window, qapp):
    realtime = window._views["realtime"]
    window._switch("ai")
    realtime.scope.setCurrentIndex(max(0, realtime.scope.findData("preview")))
    realtime.interval.setValue(120)
    try:
        logs = window.run_ai_command("开始实时审计")
        qapp.processEvents()
        assert window.stack.currentWidget() is realtime
        assert realtime._state == "running"
        assert any("已开始实时审计" in line for line in logs)
        assert wait_for(qapp, lambda: realtime._done >= 1, 5.0)
        logs = window.run_ai_command("暂停")
        qapp.processEvents()
        assert realtime._state == "paused"
        assert any("已暂停" in line for line in logs)
        done = realtime._done
        time.sleep(0.25)
        qapp.processEvents()
        assert realtime._done == done
        logs = window.run_ai_command("继续")
        qapp.processEvents()
        assert realtime._state == "running"
        assert any("已继续" in line for line in logs)
        assert wait_for(qapp, lambda: realtime._done >= done + 1, 5.0)
        logs = window.run_ai_command("停止")
        qapp.processEvents()
        assert any("正在停止" in line for line in logs)
        assert wait_for(qapp, lambda: realtime._state in {"stopped", "finished"}, 10.0)
        assert realtime.table.rowCount() >= 1
        realtime.clear_results()
        qapp.processEvents()
        assert realtime._state == "idle"
        logs = window.run_ai_command("开始实时审计")
        qapp.processEvents()
        assert any("已开始实时审计" in line for line in logs)
        realtime.stop()
        assert wait_for(qapp, lambda: realtime._state == "stopped", 10.0)
    finally:
        realtime.shutdown()
        realtime.clear_results()
        qapp.processEvents()
