"""Data and annotation view: dataset cards, label distribution, query browser."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..theme import MUTED
from ..widgets import Metric, muted, section_label

DS_LABEL = {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}


class LabelBar(QWidget):
    """Thin stacked bar for 0/1/2 labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(16)
        self._counts = [0, 0, 0]

    def set_counts(self, counts: list[int]) -> None:
        self._counts = list(counts)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        total = sum(self._counts) or 1
        colors = ["#d5dbe3", "#c58a3a", "#1a7f4b"]
        x = 0
        w = self.width()
        for c, count in zip(colors, self._counts):
            seg = int(w * count / total)
            p.fillRect(x, 0, seg, 10, QColor(c))
            x += seg
        p.end()


class DataView(QWidget):
    open_query_requested = Signal(str)
    open_document_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.d = backend.dashboard()
        self._build()
        self._fill()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        top_box = QGroupBox("数据概览")
        top = QHBoxLayout(top_box)
        top.setContentsMargins(8, 10, 8, 8)
        top.setSpacing(18)
        self.k_q = Metric("查询", "—")
        self.k_pairs = Metric("主集候选—查询对", "—")
        self.k_ds = Metric("数据集", "—")
        self.k_full = Metric("全池候选对", "—")
        self.k_labels = Metric("银标准标签 0 / 1 / 2", "—")
        for m in (self.k_q, self.k_pairs, self.k_ds, self.k_full, self.k_labels):
            top.addWidget(m)
        top.addStretch(1)
        root.addWidget(top_box)

        # notice strip
        notice = QGroupBox("标注说明")
        nl = QHBoxLayout(notice)
        nl.setContentsMargins(8, 10, 8, 8)
        nl.setSpacing(8)
        text = QLabel("主实验使用 evidence_grounded_silver_v1 证据标签；人工双标、仲裁与加权 κ 尚未实施，报告不报告人工一致性。")
        text.setWordWrap(True)
        text.setStyleSheet("color: #333333; font-size: 12px;")
        nl.addWidget(text, 1)
        btn = QPushButton("打开标注手册")
        btn.clicked.connect(lambda: self.open_document_requested.emit("docs/03_标注手册.md"))
        nl.addWidget(btn)
        root.addWidget(notice)

        # dataset table + label distribution
        mid = QHBoxLayout()
        mid.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(6)
        left.addWidget(section_label("数据集与候选池"))
        self.ds_table = QTableWidget(0, 6)
        self.ds_table.setHorizontalHeaderLabels(["数据集", "题数", "主集候选对", "候选池 min/mean/max", "标签 0/1/2", "全池候选对"])
        self.ds_table.verticalHeader().setVisible(False)
        self.ds_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ds_table.setShowGrid(True)
        self.ds_table.setAlternatingRowColors(True)
        self.ds_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.ds_table.verticalHeader().setDefaultSectionSize(26)
        self.ds_table.horizontalHeader().setHighlightSections(False)
        self.ds_table.horizontalHeader().setStretchLastSection(True)
        left.addWidget(self.ds_table)
        mid.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(5)
        right.addWidget(section_label("标签分布（主集 4,000 对）"))
        self.bar_all = LabelBar()
        right.addWidget(self.bar_all)
        self.label_text = QLabel("—")
        self.label_text.setWordWrap(True)
        self.label_text.setStyleSheet("color: #475467; font-size: 12px;")
        right.addWidget(self.label_text)
        legend = QHBoxLayout()
        legend.setSpacing(10)
        for color, text in [("#d5dbe3", "0 不相关"), ("#c58a3a", "1 上下文"), ("#1a7f4b", "2 证据")]:
            dot = QLabel("■")
            dot.setStyleSheet(f"color: {color}; font-size: 11px;")
            lab = muted(text, True)
            legend.addWidget(dot)
            legend.addWidget(lab)
        legend.addStretch(1)
        right.addLayout(legend)
        right.addSpacing(4)
        right.addWidget(section_label("数据边界"))
        self.data_note = QLabel(
            "LongMemEval 100 题按 6 类能力分层；LoCoMo 10 段对话×5 题（排除 adversarial）；"
            "PerLTQA 覆盖 30/32 角色。原始数据与模型不进入版本库，下载脚本与 SHA-256 见 data/manifests。"
        )
        self.data_note.setWordWrap(True)
        self.data_note.setStyleSheet("color: #667085; font-size: 11px;")
        right.addWidget(self.data_note)
        right.addStretch(1)
        mid.addLayout(right, 2)
        root.addLayout(mid)

        # query browser
        qh = QHBoxLayout()
        qh.setSpacing(8)
        qh.addWidget(section_label("查询浏览器"))
        qh.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索 query_id / 问题")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        qh.addWidget(self.search)
        self.ds_filter = QComboBox()
        self.ds_filter.addItem("全部数据集", "")
        for k, lab in DS_LABEL.items():
            self.ds_filter.addItem(lab, k)
        qh.addWidget(self.ds_filter)
        self.open_btn = QPushButton("在审计中打开")
        self.open_btn.clicked.connect(self._open_selected)
        qh.addWidget(self.open_btn)
        root.addLayout(qh)
        self.query_table = QTableWidget(0, 5)
        self.query_table.setHorizontalHeaderLabels(["查询 ID", "数据集", "类型", "问题", "全池候选数"])
        self.query_table.verticalHeader().setVisible(False)
        self.query_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.query_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.query_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.query_table.setShowGrid(True)
        self.query_table.setAlternatingRowColors(True)
        self.query_table.setWordWrap(False)
        self.query_table.verticalHeader().setDefaultSectionSize(26)
        self.query_table.horizontalHeader().setHighlightSections(False)
        hh = self.query_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.query_table.setColumnWidth(0, 100)
        self.query_table.setColumnWidth(1, 100)
        self.query_table.setColumnWidth(2, 140)
        self.query_table.setColumnWidth(4, 100)
        self.query_table.doubleClicked.connect(lambda *_: self._open_selected())
        root.addWidget(self.query_table, 1)

        self.search.textChanged.connect(self._filter_queries)
        self.ds_filter.currentIndexChanged.connect(self._filter_queries)

    def _fill(self) -> None:
        d = self.d
        meta = d.get("meta", {})
        self.k_q.set_value(str(meta.get("n_queries", "—")), "200 题主基准")
        self.k_pairs.set_value(f"{meta.get('n_pairs', 0):,}", "20 候选/题")
        self.k_ds.set_value(str(meta.get("n_datasets", "—")), "LoCoMo / LongMemEval / PerLTQA")
        fp = d.get("fullpool", {})
        self.k_full.set_value(f"{fp.get('n_queries') or 0} 题", "全池 260,690 对")
        labels = d.get("labels", {})
        dist = labels.get("distribution", {})
        self.k_labels.set_value(f"{dist.get('0', 0)} / {dist.get('1', 0)} / {dist.get('2', 0)}", "0 不相关 · 1 上下文 · 2 证据")
        self.bar_all.set_counts([int(dist.get("0", 0)), int(dist.get("1", 0)), int(dist.get("2", 0))])
        self.label_text.setText(
            f"不相关 {dist.get('0', 0):,}（{dist.get('0', 0) / max(1, sum(dist.values())) * 100:.1f}%）；"
            f"上下文 {dist.get('1', 0):,}（{dist.get('1', 0) / max(1, sum(dist.values())) * 100:.1f}%）；"
            f"直接证据 {dist.get('2', 0):,}（{dist.get('2', 0) / max(1, sum(dist.values())) * 100:.1f}%）。"
            "每查询 ≥1 条 label=2；无全 rel=2 题；主集 20 条含 BM25 硬负例，可能有利于词法方法。"
        )
        # dataset rows
        ds_meta = {x.get("key"): x for x in d.get("datasets", [])}
        series = {x.get("method"): x for x in d.get("dataset_breakdown", {}).get("series", [])}
        rows = []
        for key in ["locomo", "longmemeval", "perltqa"]:
            x = ds_meta.get(key, {})
            if not x:
                continue
            dist_d = x.get("label_distribution", {})
            rows.append([DS_LABEL.get(key, key), str(x.get("n_queries", "")), str(x.get("n_pairs", "")),
                         f"{x.get('pool_min', '—')} / {x.get('pool_mean', '—')} / {x.get('pool_max', '—')}",
                         f"{dist_d.get('0', 0)} / {dist_d.get('1', 0)} / {dist_d.get('2', 0)}",
                         f"{sum(dist_d.values()):,}"])
        self.ds_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                it = QTableWidgetItem(v)
                if c in (1, 2, 4, 5):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.ds_table.setItem(r, c, it)
        self.ds_table.resizeColumnsToContents()
        self.ds_table.horizontalHeader().setStretchLastSection(True)
        # queries
        self._all_queries = d.get("queries", [])
        self._filter_queries()

    def _filter_queries(self) -> None:
        text = self.search.text().strip().lower()
        ds = self.ds_filter.currentData()
        rows = []
        for q in self._all_queries:
            if ds and q.get("dataset") != ds:
                continue
            if text and text not in f"{q.get('query_id', '')} {q.get('question', '')}".lower():
                continue
            rows.append(q)
        self.query_table.setRowCount(len(rows))
        for r, q in enumerate(rows):
            vals = [str(q.get("query_id", "")), DS_LABEL.get(q.get("dataset", ""), str(q.get("dataset", ""))),
                    str(q.get("question_type", "")), str(q.get("question", "")), str(q.get("pool_size", ""))]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c == 0:
                    it.setFont(QFont("Consolas", 9))
                if c == 4:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 3:
                    it.setToolTip(v)
                self.query_table.setItem(r, c, it)
        self._filtered_queries = rows

    def _open_selected(self) -> None:
        row = self.query_table.currentRow()
        rows = getattr(self, "_filtered_queries", [])
        if 0 <= row < len(rows):
            self.open_query_requested.emit(str(rows[row].get("query_id", "")))
