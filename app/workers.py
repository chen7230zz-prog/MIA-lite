"""Background worker for real-time batch auditing with pause/resume/stop.

The worker is intentionally independent from the widgets: it receives a list of
query ids and one parameter dictionary, calls the in-process audit backend for
each query, and emits one payload per completed query.  Pausing is cooperative
at query boundaries, so a paused run always leaves a consistent, resumable
checkpoint (the last emitted query is the last audited one).
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from PySide6.QtCore import QThread, Signal

from . import backend


class RealtimeAuditWorker(QThread):
    """Audit a sequence of queries, streaming each completed result."""

    item_started = Signal(int, int, str)       # index, total, query_id
    progress = Signal(int, int, dict)           # done, total, payload
    failed = Signal(int, int, str, str)         # done, total, query_id, message
    state_changed = Signal(str)                 # running / paused / stopping / finished / stopped
    finished_all = Signal(int, int)             # done, total

    def __init__(
        self,
        query_ids: Iterable[str],
        params: dict[str, Any],
        *,
        interval_ms: int = 150,
        audit_fn: Callable[..., dict[str, Any]] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._ids = [str(qid) for qid in query_ids]
        self._params = dict(params)
        self._interval_s = max(0, int(interval_ms)) / 1000.0
        self._audit = audit_fn or backend.run_query_audit
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._state = "idle"
        self._finished = False

    # ------------------------------------------------------------ controls
    def pause(self) -> None:
        """Freeze before the next query; an in-flight query completes first."""
        with self._lock:
            if self._finished or self._stop_event.is_set():
                return
            self._pause_event.clear()
            self._state = "paused"
        self.state_changed.emit("paused")

    def resume(self) -> None:
        with self._lock:
            if self._finished or self._stop_event.is_set():
                return
            self._pause_event.set()
            self._state = "running"
        self.state_changed.emit("running")

    def stop(self) -> None:
        """Request a clean stop after the in-flight query (or immediately)."""
        with self._lock:
            if self._finished:
                return
            self._stop_event.set()
            self._pause_event.set()
            self._state = "stopping"
        self.state_changed.emit("stopping")

    def is_paused(self) -> bool:
        with self._lock:
            return self._state == "paused" and not self._finished

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    # -------------------------------------------------------------- helpers
    def _emit_state(self, state: str) -> None:
        with self._lock:
            self._state = state
            if state in {"finished", "stopped"}:
                self._finished = True
        self.state_changed.emit(state)

    def _wait_if_paused(self) -> bool:
        """Block while paused.  Return False when a stop was requested."""
        while not self._pause_event.is_set():
            if self._stop_event.is_set():
                return False
            self._pause_event.wait(0.05)
        return not self._stop_event.is_set()

    def _pace(self, index: int, total: int) -> bool:
        """Wait the configured interval between queries; return False on stop."""
        if index >= total - 1:
            return not self._stop_event.is_set()
        remaining = self._interval_s
        while remaining > 0:
            if self._stop_event.is_set():
                return False
            if not self._pause_event.is_set() and not self._wait_if_paused():
                return False
            remaining -= min(0.02, remaining)
            time.sleep(min(0.02, max(0.0, remaining + 0.00001)))
        return not self._stop_event.is_set()

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        self.execute(
            on_started=self.item_started.emit,
            on_progress=self.progress.emit,
            on_failed=self.failed.emit,
            on_finished=self.finished_all.emit,
        )

    def execute(
        self,
        *,
        on_started: Callable[[int, int, str], None] | None = None,
        on_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
        on_failed: Callable[[int, int, str, str], None] | None = None,
        on_state: Callable[[str], None] | None = None,
        on_finished: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Run the batch loop with callbacks (also callable synchronously in tests)."""
        started_cb = on_started or (lambda *_: None)
        progress_cb = on_progress or (lambda *_: None)
        failed_cb = on_failed or (lambda *_: None)
        state_cb = on_state or self._emit_state
        finished_cb = on_finished or (lambda *_: None)
        total = len(self._ids)
        done = 0
        stopped = False
        try:
            if self._stop_event.is_set():
                with self._lock:
                    self._state = "stopped"
                state_cb("stopped")
                finished_cb(0, total)
                return 0, total
            state_cb("paused" if not self._pause_event.is_set() else "running")
            for index, qid in enumerate(self._ids):
                if not self._wait_if_paused():
                    stopped = True
                    break
                if self._stop_event.is_set():
                    stopped = True
                    break
                started_cb(index, total, qid)
                started = time.perf_counter()
                try:
                    payload = self._audit(qid, **self._params)
                    if not isinstance(payload, dict):
                        raise TypeError("audit backend returned a non-dict payload")
                except Exception as exc:  # noqa: BLE001 - keep the batch alive and report the failure
                    done += 1
                    failed_cb(done, total, qid, f"{type(exc).__name__}: {exc}")
                    if not self._pace(index, total):
                        stopped = True
                        break
                    continue
                payload = dict(payload)
                payload["_live_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
                query = dict(payload.get("query") or {})
                query.setdefault("query_id", qid)
                payload["query"] = query
                done += 1
                progress_cb(done, total, payload)
                if not self._pace(index, total):
                    stopped = True
                    break
            stopped = stopped or self._stop_event.is_set()
            final_state = "stopped" if stopped else "finished"
            with self._lock:
                self._state = final_state
            state_cb(final_state)
            finished_cb(done, total)
            return done, total
        finally:
            with self._lock:
                self._finished = True
