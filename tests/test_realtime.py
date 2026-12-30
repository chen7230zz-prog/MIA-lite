"""Tests for the real-time batch audit worker and page."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.main import MainWindow
from app.workers import RealtimeAuditWorker


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def wait_until(app, predicate, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _fake_payload(qid: str, **params) -> dict:
    return {
        "overview": {
            "budget": params.get("budget", 200),
            "top_k": params.get("top_k", 10),
            "n_selected": 1,
            "n_candidates": 1,
        },
        "candidates": [
            {
                "memory_id": f"{qid}_m1",
                "selected": True,
                "selection_order": 1,
                "rank": 1,
                "silver_label": 1,
                "token_count": 10,
            }
        ],
        "query": {"query_id": qid, "dataset": "locomo"},
    }


PARAMS = {"method": "mia_lite", "budget": 200, "top_k": 10, "alpha": 0.8, "half_life": 30.0}


def test_worker_pause_freezes_and_resume_continues(qapp):
    calls: list[str] = []
    progresses: list[tuple[int, int, dict]] = []
    states: list[str] = []
    finished: list[tuple[int, int]] = []
    lock = threading.Lock()

    def fake(qid: str, **params):
        with lock:
            calls.append(qid)
        time.sleep(0.01)
        return _fake_payload(qid, **params)

    worker = RealtimeAuditWorker(
        [f"q{i}" for i in range(1, 6)], PARAMS, interval_ms=220, audit_fn=fake
    )
    worker.progress.connect(lambda d, t, p: progresses.append((d, t, p)))
    worker.state_changed.connect(states.append)
    worker.finished_all.connect(lambda d, t: finished.append((d, t)))
    try:
        worker.start()
        assert wait_until(qapp, lambda: len(progresses) >= 1, 3.0)
        worker.pause()
        assert wait_until(qapp, lambda: "paused" in states, 2.0)
        done_at_pause = len(progresses)
        wait_until(qapp, lambda: False, 0.35)
        assert len(calls) == 1
        assert len(progresses) == done_at_pause == 1
        assert worker.is_paused()
        worker.resume()
        assert wait_until(qapp, lambda: len(finished) >= 1, 5.0)
        assert len(calls) == 5
        assert len(progresses) == 5
        assert finished == [(5, 5)]
        assert states[-1] == "finished"
        assert "paused" in states and "running" in states
    finally:
        if worker.isRunning():
            worker.stop()
            worker.wait(2000)


def test_worker_stop_keeps_completed_prefix(qapp):
    calls: list[str] = []
    states: list[str] = []
    finished: list[tuple[int, int]] = []
    lock = threading.Lock()

    def fake(qid: str, **params):
        with lock:
            calls.append(qid)
        time.sleep(0.01)
        return _fake_payload(qid, **params)

    worker = RealtimeAuditWorker(
        [f"q{i}" for i in range(1, 8)], PARAMS, interval_ms=120, audit_fn=fake
    )
    worker.progress.connect(lambda d, t, p: None)
    worker.state_changed.connect(states.append)
    worker.finished_all.connect(lambda d, t: finished.append((d, t)))
    try:
        worker.start()
        assert wait_until(qapp, lambda: len(calls) >= 1, 3.0)
        worker.stop()
        assert wait_until(qapp, lambda: len(finished) >= 1, 4.0)
        assert 1 <= len(calls) < 7
        assert states[-1] == "stopped"
        assert finished[0][0] == len(calls)
    finally:
        if worker.isRunning():
            worker.stop()
            worker.wait(2000)


def test_worker_reports_failed_query_and_continues(qapp):
    calls: list[str] = []
    errors: list[tuple[int, int, str, str]] = []
    progresses: list[tuple[int, int, dict]] = []
    finished: list[tuple[int, int]] = []
    lock = threading.Lock()

    def fake(qid: str, **params):
        with lock:
            calls.append(qid)
        if qid == "q2":
            raise RuntimeError("boom")
        return _fake_payload(qid, **params)

    worker = RealtimeAuditWorker(
        ["q1", "q2", "q3"], PARAMS, interval_ms=0, audit_fn=fake
    )
    worker.failed.connect(lambda d, t, q, m: errors.append((d, t, q, m)))
    worker.progress.connect(lambda d, t, p: progresses.append((d, t, p)))
    worker.finished_all.connect(lambda d, t: finished.append((d, t)))
    try:
        worker.start()
        assert wait_until(qapp, lambda: len(finished) >= 1, 4.0)
        assert calls == ["q1", "q2", "q3"]
        assert len(progresses) == 2
        assert len(errors) == 1
        assert errors[0][2] == "q2"
        assert "RuntimeError: boom" in errors[0][3]
        assert finished == [(3, 3)]
    finally:
        if worker.isRunning():
            worker.stop()
            worker.wait(2000)


def test_worker_direct_execute_and_noop_controls_after_finish(qapp):
    progresses: list[tuple[int, int, dict]] = []
    errors: list[tuple[int, int, str, str]] = []
    states: list[str] = []
    finished: list[tuple[int, int]] = []
    lock = threading.Lock()

    def fake(qid: str, **params):
        with lock:
            if qid == "q2":
                raise ValueError("bad query")
        return _fake_payload(qid, **params)

    worker = RealtimeAuditWorker(
        ["q1", "q2", "q3"], PARAMS, interval_ms=0, audit_fn=fake
    )
    done, total = worker.execute(
        on_progress=lambda d, t, p: progresses.append((d, t, p)),
        on_failed=lambda d, t, q, m: errors.append((d, t, q, m)),
        on_state=states.append,
        on_finished=lambda d, t: finished.append((d, t)),
    )
    assert (done, total) == (3, 3)
    assert len(progresses) == 2 and len(errors) == 1
    assert finished == [(3, 3)]
    assert states[0] == "running" and states[-1] == "finished"
    assert worker.is_paused() is False
    # Controls are intentionally no-ops once a run has finished.
    worker.pause()
    worker.resume()
    worker.stop()
    assert worker.state == "finished"
    assert worker.is_paused() is False


def test_worker_stop_before_execute_reports_zero_done():
    states: list[str] = []
    finished: list[tuple[int, int]] = []
    worker = RealtimeAuditWorker(["q1", "q2"], PARAMS, interval_ms=0, audit_fn=_fake_payload)
    worker.stop()
    done, total = worker.execute(
        on_state=states.append,
        on_finished=lambda d, t: finished.append((d, t)),
    )
    assert (done, total) == (0, 2)
    assert states == ["stopped"]
    assert finished == [(0, 2)]


def test_realtime_view_runs_pauses_resumes_and_exports(qapp, tmp_path: Path):
    window = MainWindow()
    window.show()
    qapp.processEvents()
    realtime = window._views["realtime"]
    audit = window._views["audit"]
    try:
        realtime.scope.setCurrentIndex(max(0, realtime.scope.findData("preview")))
        realtime.interval.setValue(60)
        assert realtime._total == 20
        assert realtime.start_btn.isEnabled()
        realtime.start()
        assert realtime._state == "running"
        assert wait_until(qapp, lambda: realtime.table.rowCount() >= 2, 6.0)
        realtime.pause()
        assert wait_until(qapp, lambda: realtime._state == "paused", 2.0)
        done_at_pause = realtime._done
        wait_until(qapp, lambda: False, 0.35)
        assert realtime._done == done_at_pause
        assert realtime.table.rowCount() == done_at_pause
        assert realtime.pause_btn.isEnabled() is False
        assert realtime.resume_btn.isEnabled() is True
        assert realtime.stop_btn.isEnabled() is True
        assert realtime.start_btn.isEnabled() is False
        realtime.resume()
        assert wait_until(qapp, lambda: realtime._state in {"finished", "stopped"}, 20.0)
        assert realtime._state == "finished"
        assert realtime._done == 20
        assert realtime.table.rowCount() == 20
        assert realtime._errors == 0
        assert realtime.m_ndcg.value.text() != "—"
        assert realtime.metric_chart._x
        assert realtime.latency_chart._series
        assert realtime.start_btn.isEnabled() is True
        assert realtime.pause_btn.isEnabled() is False

        out = tmp_path / "live.csv"
        written = realtime.export_csv(str(out))
        assert written and out.exists()
        text = out.read_text(encoding="utf-8-sig")
        assert "query_id" in text and "ndcg_at_k" in text
        assert text.count("\n") == 21

        realtime.table.selectRow(0)
        qapp.processEvents()
        qid = realtime.table.item(0, 0).data(Qt.ItemDataRole.UserRole)
        assert realtime.view_btn.isEnabled()
        realtime.view_btn.click()
        qapp.processEvents()
        assert window.stack.currentWidget() is audit
        assert audit._current_query["query_id"] == qid
    finally:
        realtime.shutdown()
        window.close()
        qapp.processEvents()


def test_realtime_view_clear_and_stale_state(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()
    realtime = window._views["realtime"]
    try:
        realtime.scope.setCurrentIndex(max(0, realtime.scope.findData("preview")))
        realtime.interval.setValue(0)
        realtime.start()
        assert wait_until(qapp, lambda: realtime._state == "finished", 15.0)
        assert realtime._done == 20
        realtime.budget.setValue(120)
        qapp.processEvents()
        assert "参数已更改" in realtime.detail_label.text()
        realtime.clear_results()
        qapp.processEvents()
        assert realtime._state == "idle"
        assert realtime.table.rowCount() == 0
        assert realtime.detail_label.text().startswith("就绪")
        assert realtime.start_btn.isEnabled()
    finally:
        realtime.shutdown()
        window.close()
        qapp.processEvents()
