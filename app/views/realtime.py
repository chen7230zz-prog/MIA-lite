"""Real-time batch audit page: streaming results, live metrics and pause control."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mia_lite.metrics import evaluate_query

from .. import backend
from ..charts import LineChart
from ..theme import ACCENT, DANGER, MUTED, SUCCESS, WARN
from ..widgets import Metric, muted, section_label
from ..workers import RealtimeAuditWorker
from .audit import METHODS

DS_LABEL = {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}
SCOPES = [
    ("all", "全部基准"),
    ("preview", "前 20 题（快速预览）"),
    ("locomo", "LoCoMo"),
    ("longmemeval", "LongMemEval-S"),
    ("perltqa", "PerLTQA v2"),
]
ACTIVE_STATES = {"running", "paused", "stopping"}
STATE_LABEL = {
    "idle": "就绪",
    "running": "运行中",
    "paused": "已暂停",
    "stopping": "正在停止",
    "finished": "已完成",
    "stopped": "已停止",
}
STATE_COLOR = {
    "idle": MUTED,
    "running": ACCENT,
    "paused": WARN,
    "stopping": WARN,
    "finished": SUCCESS,
    "stopped": MUTED,
}


class RealtimeView(QWidget):
    """Continuously audit a list of queries; pause/resume/stop at any time."""

    status_message = Signal(str)
    open_query_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dashboard = backend.dashboard()
        self._all_queries: list[dict[str, Any]] = list(self._dashboard.get("queries", []))
        self._worker: RealtimeAuditWorker | None = None
        self._state = "idle"
        self._ids: list[str] = []
        self._total = 0
        self._done = 0
        self._errors = 0
        self._records: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._sum_ndcg = 0.0
        self._sum_recall = 0.0
        self._sum_precision = 0.0
        self._sum_tokens = 0.0
        self._sum_latency = 0.0
        self._n_metrics = 0
        self._build()
        self._sync_scope()
        self._sync_controls()
        self._update_metric_labels()
        self._apply_state("idle")

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        ctrl_box = QGroupBox("实时审计")
        cl = QVBoxLayout(ctrl_box)
        cl.setContentsMargins(8, 10, 8, 8)
        cl.setSpacing(5)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.scope = QComboBox()
        for key, label in SCOPES:
            n = len(self._ids_for_scope(key))
            self.scope.addItem(f"{label}（{n} 题）", key)
        self.method = QComboBox()
        for code, label in METHODS:
            self.method.addItem(label, code)
        self.budget = QSpinBox()
        self.budget.setRange(0, 5000)
        self.budget.setSingleStep(20)
        self.budget.setValue(200)
        self.budget.setSuffix(" tok")
        self.budget.setMinimumWidth(88)
        self.topk = QSpinBox()
        self.topk.setRange(0, 50)
        self.topk.setValue(10)
        self.topk.setMinimumWidth(56)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.0, 1.0)
        self.alpha.setSingleStep(0.05)
        self.alpha.setDecimals(2)
        self.alpha.setValue(0.8)
        self.alpha.setMinimumWidth(62)
        self.half_life = QDoubleSpinBox()
        self.half_life.setRange(1.0, 3650.0)
        self.half_life.setDecimals(0)
        self.half_life.setSingleStep(1.0)
        self.half_life.setValue(30.0)
        self.half_life.setSuffix(" 天")
        self.half_life.setMinimumWidth(78)
        self.interval = QSpinBox()
        self.interval.setRange(0, 5000)
        self.interval.setSingleStep(50)
        self.interval.setValue(150)
        self.interval.setSuffix(" ms")
        self.interval.setMinimumWidth(78)
        self.interval.setToolTip("每题之间的节流间隔，用于观察实时过程；0 表示连续运行。暂停在当前题完成后生效。")
        for label, widget in (
            ("范围", self.scope),
            ("方法", self.method),
            ("预算 B", self.budget),
            ("条数 K", self.topk),
            ("α", self.alpha),
            ("半衰期 H", self.half_life),
            ("节流间隔", self.interval),
        ):
            lab = QLabel(label)
            lab.setObjectName("Muted")
            row.addWidget(lab)
            row.addWidget(widget)
        row.addStretch(1)
        cl.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.start_btn = QPushButton("开始实时审计")
        self.start_btn.setProperty("primary", True)
        self.pause_btn = QPushButton("暂停")
        self.resume_btn = QPushButton("继续")
        self.stop_btn = QPushButton("停止")
        self.clear_btn = QPushButton("清空")
        for b in (self.start_btn, self.pause_btn, self.resume_btn, self.stop_btn, self.clear_btn):
            row2.addWidget(b)
        self.detail_label = muted("就绪：选择范围与方法后点击“开始实时审计”。", True)
        row2.addWidget(self.detail_label, 1)
        self.state_label = QLabel("就绪")
        self.state_label.setMinimumWidth(56)
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.state_label.setStyleSheet(f"font-weight: 600; color: {MUTED};")
        row2.addWidget(self.state_label)
        cl.addLayout(row2)

        row3 = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        row3.addWidget(self.progress, 1)
        self.progress_text = QLabel("0 / 0")
        self.progress_text.setObjectName("MonoSmall")
        self.progress_text.setMinimumWidth(90)
        self.progress_text.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row3.addWidget(self.progress_text)
        cl.addLayout(row3)
        root.addWidget(ctrl_box)

        summary_box = QGroupBox("实时汇总")
        sl = QHBoxLayout(summary_box)
        sl.setContentsMargins(8, 10, 8, 8)
        sl.setSpacing(18)
        self.m_done = Metric("已审计", "0 / 0")
        self.m_ndcg = Metric("nDCG@K", "—")
        self.m_recall = Metric("Recall@K", "—")
        self.m_precision = Metric("Precision@K", "—")
        self.m_tokens = Metric("平均 Token", "—")
        self.m_latency = Metric("平均耗时", "—")
        self.m_errors = Metric("错误", "0")
        for m in (self.m_done, self.m_ndcg, self.m_recall, self.m_precision, self.m_tokens, self.m_latency, self.m_errors):
            sl.addWidget(m)
        sl.addStretch(1)
        root.addWidget(summary_box)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        lv.setSpacing(5)
        lh = QHBoxLayout()
        lh.setSpacing(6)
        lh.addWidget(section_label("逐题结果（按完成顺序）"))
        lh.addStretch(1)
        self.view_btn = QPushButton("查看所选")
        self.view_btn.setToolTip("在“审计”页查看所选查询的完整候选详情")
        self.export_btn = QPushButton("导出 CSV")
        lh.addWidget(self.view_btn)
        lh.addWidget(self.export_btn)
        lv.addLayout(lh)

        self.table = QTableWidget(0, 11)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(True)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(9, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(10, QHeaderView.ResizeMode.Stretch)
        lv.addWidget(self.table, 1)
        splitter.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        rv.setSpacing(6)
        self.metric_chart = LineChart()
        self.metric_chart.setMinimumHeight(210)
        self.latency_chart = LineChart()
        self.latency_chart.setMinimumHeight(210)
        rv.addWidget(self.metric_chart, 1)
        rv.addWidget(self.latency_chart, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([760, 500])
        root.addWidget(splitter, 1)

        root.addWidget(
            muted(
                "逐题流式更新；暂停在当前题完成后生效，继续从断点恢复，停止保留已完成结果。双击结果行可在审计页查看完整详情。",
                True,
            )
        )

        # signals
        self.scope.currentIndexChanged.connect(self._on_scope_changed)
        self.method.currentIndexChanged.connect(self._on_method_changed)
        for w in (self.budget, self.topk, self.alpha, self.half_life, self.interval):
            w.valueChanged.connect(self._on_param_changed)
        self.start_btn.clicked.connect(self.start)
        self.pause_btn.clicked.connect(self.pause)
        self.resume_btn.clicked.connect(self.resume)
        self.stop_btn.clicked.connect(self.stop)
        self.clear_btn.clicked.connect(self.clear_results)
        self.export_btn.clicked.connect(lambda: self.export_csv())
        self.view_btn.clicked.connect(self._view_selected)
        self.table.itemSelectionChanged.connect(self._sync_view_button)
        self.table.itemDoubleClicked.connect(self._on_double_click)

    # ------------------------------------------------------------- helpers
    def _ids_for_scope(self, scope: str) -> list[str]:
        qs = self._all_queries
        if scope == "preview":
            qs = qs[:20]
        elif scope in DS_LABEL:
            qs = [q for q in qs if q.get("dataset") == scope]
        return [str(q.get("query_id", "")) for q in qs if q.get("query_id")]

    def _selected_ids(self) -> list[str]:
        return self._ids_for_scope(str(self.scope.currentData() or "all"))

    def _sync_scope(self) -> None:
        if self._state in ACTIVE_STATES:
            return
        self._ids = self._selected_ids()
        self._total = len(self._ids)
        if self._done == 0:
            self.progress.setRange(0, max(1, self._total))
            self.progress.setValue(0)
            self.progress_text.setText(f"0 / {self._total}")
        self._apply_state(self._state)

    def _sync_controls(self) -> None:
        active = self._state in ACTIVE_STATES
        code = self.method.currentData()
        self.alpha.setEnabled(not active and code == "mia_lite")
        self.half_life.setEnabled(not active and code in {"mia_lite", "recency"})
        tip = "MemAudit-Lite 使用 α、H" if code == "mia_lite" else ("Recency 使用 H" if code == "recency" else "该方法不使用 α / H")
        self.alpha.setToolTip(tip)
        self.half_life.setToolTip(tip)

    def _update_metric_labels(self) -> None:
        k = int(self.topk.value())
        self.m_ndcg.label.setText(f"nDCG@{k}：")
        self.m_recall.label.setText(f"Recall@{k}：")
        self.m_precision.label.setText(f"Precision@{k}：")
        self.table.setHorizontalHeaderLabels(
            ["序号", "查询 ID", "数据集", "状态", "入选", "Token", "利用率", f"nDCG@{k}", f"Recall@{k}", f"Precision@{k}", "耗时 ms"]
        )
        for col, width in ((0, 40), (1, 128), (2, 92), (3, 48), (4, 44), (5, 50), (6, 52), (7, 58), (8, 58), (9, 68), (10, 60)):
            self.table.setColumnWidth(col, width)

    def _apply_state(self, state: str) -> None:
        self._state = state
        active = state in ACTIVE_STATES
        for w in (self.scope, self.method, self.budget, self.topk, self.interval):
            w.setEnabled(not active)
        self._sync_controls()
        self.start_btn.setEnabled(not active and self._total > 0)
        self.pause_btn.setEnabled(state == "running")
        self.resume_btn.setEnabled(state == "paused")
        self.stop_btn.setEnabled(state in {"running", "paused"})
        self.clear_btn.setEnabled(not active and (bool(self._records) or self._done > 0))
        self.export_btn.setEnabled(bool(self._records) and state != "stopping")
        self._sync_view_button()
        self.state_label.setText(STATE_LABEL.get(state, state))
        self.state_label.setStyleSheet(f"font-weight: 600; color: {STATE_COLOR.get(state, MUTED)};")

    def _sync_view_button(self) -> None:
        self.view_btn.setEnabled(bool(self._selected_query_id()) and self._state not in {"stopping"})

    def _selected_query_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item and item.data(Qt.ItemDataRole.UserRole) else None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._state in ACTIVE_STATES:
            return
        ids = self._selected_ids()
        if not ids:
            self.detail_label.setText("当前范围没有可审计的查询。")
            self.status_message.emit("实时审计：当前范围没有查询")
            return
        if self._worker is not None:
            self._cleanup_worker()
        params = {
            "method": str(self.method.currentData() or "mia_lite"),
            "budget": int(self.budget.value()),
            "top_k": int(self.topk.value()),
            "alpha": float(self.alpha.value()),
            "half_life": float(self.half_life.value()),
        }
        self._ids = ids
        self._total = len(ids)
        self._reset_results()
        self._apply_state("running")
        worker = RealtimeAuditWorker(
            ids,
            params,
            interval_ms=int(self.interval.value()),
        )
        worker.item_started.connect(self._on_item_started)
        worker.progress.connect(self._on_progress)
        worker.failed.connect(self._on_failed)
        worker.state_changed.connect(lambda s, w=worker: self._on_worker_state(w, s))
        self._worker = worker
        self.detail_label.setText(f"正在启动：共 {self._total} 题…")
        worker.start()
        self.status_message.emit(f"实时审计已开始：{self._total} 题，{self.method.currentText()}")

    def pause(self) -> None:
        if self._state != "running" or self._worker is None:
            return
        self._worker.pause()
        self._apply_state("paused")
        self.detail_label.setText(f"已暂停：已完成 {self._done} / {self._total} 题；点击“继续”从断点恢复。")
        self.status_message.emit(f"实时审计已暂停：{self._done}/{self._total}")

    def resume(self) -> None:
        if self._state != "paused" or self._worker is None:
            return
        self._worker.resume()
        self._apply_state("running")
        self.detail_label.setText(f"已继续：从第 {self._done + 1} / {self._total} 题恢复。")
        self.status_message.emit(f"实时审计已继续：{self._done}/{self._total}")

    def stop(self) -> None:
        if self._state not in {"running", "paused"} or self._worker is None:
            return
        self._worker.stop()
        self._apply_state("stopping")
        self.detail_label.setText("正在停止：等待当前题结束，已完成结果保留。")
        self.status_message.emit("正在停止实时审计…")

    def clear_results(self) -> None:
        if self._state in ACTIVE_STATES:
            return
        self._reset_results()
        self._apply_state("idle")
        self.detail_label.setText(f"就绪：共 {self._total} 题；点击“开始实时审计”。")

    def shutdown(self) -> None:
        """Stop the thread cleanly when the main window closes."""
        worker = self._worker
        if worker is None:
            return
        worker.stop()
        if not worker.wait(3000):
            worker.terminate()
            worker.wait(500)
        self._worker = None
        self._apply_state("stopped")

    # ------------------------------------------------------------- worker slots
    def _on_item_started(self, index: int, total: int, qid: str) -> None:
        if self._state == "running":
            self.detail_label.setText(f"正在审计：{qid}（第 {index + 1} / {total} 题）…")

    def _on_progress(self, done: int, total: int, payload: dict[str, Any]) -> None:
        q = payload.get("query") or {}
        qid = str(q.get("query_id", ""))
        dataset = DS_LABEL.get(str(q.get("dataset", "")), str(q.get("dataset", "")))
        ov = payload.get("overview", {}) or {}
        budget = int(ov.get("budget", self.budget.value()))
        k = int(ov.get("top_k", self.topk.value()))
        selected = sorted(
            (c for c in payload.get("candidates", []) if c.get("selected")),
            key=lambda c: (c.get("selection_order") is None, c.get("selection_order") or 0, c.get("rank") or 0),
        )
        candidates = [
            {
                "memory_id": str(c.get("memory_id", "")),
                "label": int(c.get("silver_label") or 0),
                "token_count": int(c.get("token_count") or 0),
            }
            for c in payload.get("candidates", [])
        ]
        metrics = evaluate_query(candidates, [str(c["memory_id"]) for c in selected], budget, k)
        elapsed = float(payload.get("_live_elapsed_ms", payload.get("runtime_ms", 0.0)) or 0.0)
        record = {
            "index": done,
            "query_id": qid,
            "dataset": dataset,
            "status": "完成",
            "n_selected": int(ov.get("n_selected", len(selected))),
            "n_candidates": int(ov.get("n_candidates", len(candidates))),
            "tokens_used": int(metrics.get("tokens_used", 0)),
            "utilization": float(metrics.get("utilization", 0.0)),
            "ndcg": float(metrics.get("ndcg", 0.0)),
            "recall": float(metrics.get("recall", 0.0)),
            "precision": float(metrics.get("precision", 0.0)),
            "elapsed_ms": round(elapsed, 3),
            "error": "",
        }
        self._records.append(record)
        self._history.append(
            {
                "index": done,
                "ndcg": record["ndcg"],
                "recall": record["recall"],
                "precision": record["precision"],
                "utilization": record["utilization"],
            }
        )
        self._n_metrics += 1
        self._sum_ndcg += record["ndcg"]
        self._sum_recall += record["recall"]
        self._sum_precision += record["precision"]
        self._sum_tokens += record["tokens_used"]
        self._sum_latency += record["elapsed_ms"]
        self._done = done
        self._append_row(record)
        self._update_progress(done, total)
        self._update_summary()
        self._update_charts()
        if self._state == "running":
            self.detail_label.setText(f"已完成：{qid}（{done} / {total}）；继续下一题…")
        elif self._state == "paused":
            self.detail_label.setText(f"已暂停：已完成 {done} / {total} 题；点击“继续”从断点恢复。")

    def _on_failed(self, done: int, total: int, qid: str, message: str) -> None:
        record = {
            "index": done,
            "query_id": qid,
            "dataset": "",
            "status": "失败",
            "n_selected": None,
            "n_candidates": None,
            "tokens_used": None,
            "utilization": None,
            "ndcg": None,
            "recall": None,
            "precision": None,
            "elapsed_ms": None,
            "error": message,
        }
        self._records.append(record)
        self._errors += 1
        self._done = done
        self._append_row(record)
        self._update_progress(done, total)
        self._update_summary()
        self._update_charts()
        short = message if len(message) <= 80 else message[:78] + "…"
        self.detail_label.setText(f"第 {done} 题失败：{qid}（{short}）")
        self.status_message.emit(f"实时审计失败：{qid}：{message}")

    def _on_worker_state(self, worker: RealtimeAuditWorker, state: str) -> None:
        if worker is not self._worker:
            return
        if state == "paused":
            if self._state != "stopping":
                self._apply_state("paused")
        elif state == "running":
            if self._state != "stopping":
                self._apply_state("running")
        elif state == "stopping":
            self._apply_state("stopping")
        elif state in {"finished", "stopped"}:
            self._finalize(state)
        elif state == "idle":
            self._apply_state("idle")

    def _finalize(self, state: str) -> None:
        worker = self._worker
        if state == "finished":
            self.detail_label.setText(
                f"实时审计完成：{self._done} / {self._total} 题"
                + (f"，{self._errors} 题失败" if self._errors else "")
                + "；指标与图表见上方。"
            )
            self.status_message.emit(f"实时审计完成：{self._done}/{self._total}")
        else:
            self.detail_label.setText(f"已停止：完成 {self._done} / {self._total} 题，已完成结果与指标已保留。")
            self.status_message.emit(f"实时审计已停止：{self._done}/{self._total}")
        self._apply_state(state)
        if worker is not None:
            worker.wait(3000)
            worker.deleteLater()
        self._worker = None
        self._apply_state(state)
        self._update_charts()

    # ------------------------------------------------------------- controls
    def _on_scope_changed(self) -> None:
        if self._state in ACTIVE_STATES:
            return
        self._ids = self._selected_ids()
        self._total = len(self._ids)
        self.progress.setRange(0, max(1, self._total))
        if self._done == 0:
            self.progress.setValue(0)
            self.progress_text.setText(f"0 / {self._total}")
        self._mark_stale()
        self._apply_state(self._state)

    def _on_method_changed(self) -> None:
        self._sync_controls()
        self._mark_stale()

    def _on_param_changed(self) -> None:
        self._update_metric_labels()
        self._mark_stale()

    def _mark_stale(self) -> None:
        if self._state in ACTIVE_STATES:
            return
        if self._records:
            self.detail_label.setText("范围或参数已更改；当前表格为上一批次结果，点击“开始实时审计”重新运行。")
        elif self._state == "idle":
            self.detail_label.setText(f"就绪：共 {self._total} 题；点击“开始实时审计”。")

    def _reset_results(self) -> None:
        self._done = 0
        self._errors = 0
        self._records.clear()
        self._history.clear()
        self._sum_ndcg = 0.0
        self._sum_recall = 0.0
        self._sum_precision = 0.0
        self._sum_tokens = 0.0
        self._sum_latency = 0.0
        self._n_metrics = 0
        self.table.setRowCount(0)
        self.progress.setRange(0, max(1, self._total))
        self.progress.setValue(0)
        self.progress_text.setText(f"0 / {self._total}")
        self._update_summary()
        self._update_charts()

    def _update_progress(self, done: int, total: int) -> None:
        self._done = done
        self._total = total
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        self.progress_text.setText(f"{done} / {total}")

    def _update_summary(self) -> None:
        self.m_done.set_value(f"{self._done} / {self._total}", "" if not self._errors else f"失败 {self._errors}")
        if self._n_metrics:
            n = self._n_metrics
            self.m_ndcg.set_value(f"{self._sum_ndcg / n:.3f}", "")
            self.m_recall.set_value(f"{self._sum_recall / n:.3f}", "")
            self.m_precision.set_value(f"{self._sum_precision / n:.3f}", "")
            self.m_tokens.set_value(f"{self._sum_tokens / n:.1f}", "")
            self.m_latency.set_value(f"{self._sum_latency / n:.1f} ms", "")
        else:
            for m in (self.m_ndcg, self.m_recall, self.m_precision, self.m_tokens, self.m_latency):
                m.set_value("—", "")
        self.m_errors.set_value(str(self._errors), "")

    def _update_charts(self) -> None:
        k = int(self.topk.value())
        x = [str(h["index"]) for h in self._history]
        metric_series = []
        for key, label, color in (
            ("ndcg", f"nDCG@{k}", ACCENT),
            ("recall", f"Recall@{k}", "#2e7d7b"),
            ("utilization", "预算利用率 U", "#8a5a2b"),
        ):
            vals: list[dict[str, float]] = []
            running = 0.0
            for i, h in enumerate(self._history, start=1):
                running += h[key]
                vals.append({"mean": running / i})
            metric_series.append({"label": label, "color": color, "values": vals})
        self.metric_chart.set_data(
            x,
            metric_series,
            title=f"累计指标（实时均值，K={k}）",
            y_label="指标值",
            y_min=0.0,
            y_max=1.0,
            y_format="{:.2f}",
        )
        lx = [str(r["index"]) for r in self._records]
        lvals: list[dict[str, float] | None] = []
        for r in self._records:
            if r["status"] == "完成":
                lvals.append({"mean": float(r["elapsed_ms"] or 0.0)})
            else:
                lvals.append(None)
        finite = [v["mean"] for v in lvals if v is not None]
        ymax = max(20.0, math.ceil((max(finite) if finite else 20.0) * 1.15 / 10.0) * 10.0)
        self.latency_chart.set_data(
            lx,
            [{"label": "单题耗时", "color": "#555555", "values": lvals}],
            title="逐题审计耗时（ms）",
            y_label="毫秒",
            y_min=0.0,
            y_max=ymax,
            y_format="{:.0f}",
        )

    # ---------------------------------------------------------------- table
    def _append_row(self, record: dict[str, Any]) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        ok = record["status"] == "完成"
        vals = [
            str(record["index"]),
            record["query_id"],
            record["dataset"] or "—",
            record["status"],
            f"{record['n_selected']} / {record['n_candidates']}" if ok else "—",
            str(record["tokens_used"]) if ok else "—",
            f"{record['utilization'] * 100:.1f}%" if ok else "—",
            f"{record['ndcg']:.3f}" if ok else "—",
            f"{record['recall']:.3f}" if ok else "—",
            f"{record['precision']:.3f}" if ok else "—",
            f"{record['elapsed_ms']:.1f}" if ok else "—",
        ]
        for col, val in enumerate(vals):
            item = QTableWidgetItem(val)
            if col == 0:
                item.setData(Qt.ItemDataRole.UserRole, record["query_id"])
            if col in (0, 4, 5, 6, 7, 8, 9, 10):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col == 1:
                item.setFont(QFont("Consolas", 9))
            if col == 3:
                item.setForeground(QColor(SUCCESS if ok else DANGER))
            if not ok and col == 10:
                item.setToolTip(record.get("error", ""))
            item.setToolTip(str(record.get("error") or val) if not ok else val)
            self.table.setItem(row, col, item)
        self.table.scrollToBottom()

    def _view_selected(self) -> None:
        qid = self._selected_query_id()
        if qid:
            self.open_query_requested.emit(qid)

    def _on_double_click(self, item: QTableWidgetItem) -> None:
        first = self.table.item(item.row(), 0)
        qid = first.data(Qt.ItemDataRole.UserRole) if first else None
        if qid:
            self.open_query_requested.emit(str(qid))

    def export_csv(self, path: str | None = None) -> str | None:
        if not self._records:
            return None
        if path is None:
            default = f"realtime_audit_{len(self._records)}queries.csv"
            path, _ = QFileDialog.getSaveFileName(self, "导出实时审计汇总", default, "CSV (*.csv)")
            if not path:
                return None
        out = Path(path)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "index",
                        "query_id",
                        "dataset",
                        "status",
                        "n_selected",
                        "n_candidates",
                        "tokens_used",
                        "budget_utilization",
                        "ndcg_at_k",
                        "recall_at_k",
                        "precision_at_k",
                        "elapsed_ms",
                        "error",
                    ]
                )
                for r in self._records:
                    writer.writerow(
                        [
                            r["index"],
                            r["query_id"],
                            r["dataset"],
                            r["status"],
                            r["n_selected"] if r["n_selected"] is not None else "",
                            r["n_candidates"] if r["n_candidates"] is not None else "",
                            r["tokens_used"] if r["tokens_used"] is not None else "",
                            r["utilization"] if r["utilization"] is not None else "",
                            r["ndcg"] if r["ndcg"] is not None else "",
                            r["recall"] if r["recall"] is not None else "",
                            r["precision"] if r["precision"] is not None else "",
                            r["elapsed_ms"] if r["elapsed_ms"] is not None else "",
                            r["error"],
                        ]
                    )
        except Exception as exc:  # noqa: BLE001 - report CSV write errors in the UI
            QMessageBox.warning(self, "导出失败", str(exc))
            return None
        self.status_message.emit(f"已导出实时审计汇总：{out}")
        return str(out)

    # ------------------------------------------------------------- queries
    def is_active(self) -> bool:
        return self._state in ACTIVE_STATES

    def _cleanup_worker(self) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.stop()
        if not worker.wait(3000):
            worker.terminate()
            worker.wait(500)
        worker.deleteLater()
        self._worker = None
