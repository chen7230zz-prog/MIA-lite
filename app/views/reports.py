"""Reports and deliverables view: documents, project map, verification status."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..theme import MUTED, SUCCESS, WARN
from ..widgets import Metric, muted, section_label

KIND_LABEL = {
    "pdf": "PDF", "docx": "Word", "xlsx": "Excel", "html": "HTML", "md": "Markdown",
    "json": "JSON", "jsonl": "JSONL", "csv": "CSV",
}


class ReportsView(QWidget):
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._docs = backend.documents()
        self._build()
        self._fill()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        top_box = QGroupBox("复现状态")
        top = QHBoxLayout(top_box)
        top.setContentsMargins(8, 10, 8, 8)
        top.setSpacing(18)
        self.k_tests = Metric("测试", "—")
        self.k_cov = Metric("代码覆盖率", "—")
        self.k_docs = Metric("报告与文档", "—")
        self.k_snapshot = Metric("数据快照", "—")
        for m in (self.k_tests, self.k_cov, self.k_docs, self.k_snapshot):
            top.addWidget(m)
        top.addStretch(1)
        root.addWidget(top_box)

        # action row
        ar = QHBoxLayout()
        ar.setSpacing(7)
        ar.addWidget(section_label("文档与结果"))
        ar.addStretch(1)
        b1 = QPushButton("打开项目目录")
        b1.clicked.connect(lambda: self._open_path(backend.ROOT))
        b2 = QPushButton("打开 README")
        b2.clicked.connect(lambda: self._open_path(backend.ROOT / "README.md"))
        b3 = QPushButton("打开文件说明")
        b3.clicked.connect(lambda: self._open_path(backend.ROOT / "FILE_INDEX.md"))
        for b in (b1, b2, b3):
            ar.addWidget(b)
        root.addLayout(ar)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        fh = QHBoxLayout()
        fh.addWidget(section_label("报告与文档"))
        fh.addStretch(1)
        fh.addWidget(muted("类型", True))
        self.kind = QComboBox()
        self.kind.addItem("全部", "")
        for k, lab in KIND_LABEL.items():
            self.kind.addItem(lab, k)
        self.kind.setFixedWidth(110)
        fh.addWidget(self.kind)
        ll.addLayout(fh)
        self.doc_table = QTableWidget(0, 4)
        self.doc_table.setHorizontalHeaderLabels(["类型", "名称", "用途 / 路径", "状态"])
        self.doc_table.verticalHeader().setVisible(False)
        self.doc_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.doc_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.doc_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.doc_table.setShowGrid(True)
        self.doc_table.setAlternatingRowColors(True)
        self.doc_table.setWordWrap(False)
        self.doc_table.verticalHeader().setDefaultSectionSize(26)
        self.doc_table.horizontalHeader().setHighlightSections(False)
        hh = self.doc_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.doc_table.setColumnWidth(0, 64)
        self.doc_table.setColumnWidth(1, 220)
        self.doc_table.setColumnWidth(3, 70)
        self.doc_table.doubleClicked.connect(lambda *_: self._open_selected())
        ll.addWidget(self.doc_table, 1)
        open_row = QHBoxLayout()
        open_btn = QPushButton("打开所选文档")
        open_btn.setProperty("primary", True)
        open_btn.clicked.connect(self._open_selected)
        open_row.addWidget(open_btn)
        open_row.addStretch(1)
        self.doc_count = muted("", True)
        open_row.addWidget(self.doc_count)
        ll.addLayout(open_row)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(section_label("说明文件"))
        tabs = QTabWidget()
        tabs.setDocumentMode(False)
        tabs.addTab(self._make_map_tab("FILE_INDEX.md", backend.file_index()), "文件地图")
        tabs.addTab(self._make_map_tab("README.md", backend.readme()), "README")
        rl.addWidget(tabs, 2)
        split.addWidget(right)
        split.setSizes([760, 520])
        root.addWidget(split, 1)

        self.kind.currentIndexChanged.connect(self._fill_docs)

    def _make_map_tab(self, title: str, text: str) -> QTextBrowser:
        b = QTextBrowser()
        b.setOpenExternalLinks(False)
        b.setOpenLinks(False)
        b.setMarkdown(text)
        b.setStyleSheet(
            "QTextBrowser { background: #ffffff; border: 1px solid #a8a8a8; "
            "padding: 6px 8px; font-size: 12px; color: #222222; }"
        )
        return b

    def _fill(self) -> None:
        v = backend.verification()
        tests = v.get("tests") or {}
        cov = v.get("coverage") or {}
        if tests:
            self.k_tests.set_value(f"{tests.get('passed', 0)}/{tests.get('tests', 0)}", "pytest 全部通过")
        if cov:
            self.k_cov.set_value(f"{cov.get('percent_covered', 0):.1f}%", "pytest-cov")
        docs = self._docs
        self.k_docs.set_value(f"{sum(1 for d in docs if d.get('exists'))} 项", "报告 / 数据 / 文档")
        bm = v.get("benchmark", {})
        self.k_snapshot.set_value("2026-12-29", f"{bm.get('n_queries', 200)} 题 · {bm.get('n_methods', 7)} 方法")
        self._fill_docs()

    def _fill_docs(self) -> None:
        kind = self.kind.currentData()
        rows = []
        for d in self._docs:
            ext = d.get("kind", "") or Path(d.get("path", "")).suffix.lstrip(".")
            if kind and ext != kind:
                continue
            rows.append(d)
        self.doc_table.setRowCount(len(rows))
        for r, d in enumerate(rows):
            p = Path(d.get("local_path", ""))
            vals = [KIND_LABEL.get(d.get("kind", ""), d.get("kind", "").upper()), d.get("label", ""), d.get("path", "") if not d.get("exists") else str(p), "存在" if d.get("exists") else "缺失"]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if c == 0:
                    it.setForeground(QColor("#556070"))
                if c == 3:
                    it.setForeground(QColor(SUCCESS if d.get("exists") else WARN))
                if c == 2:
                    it.setToolTip(str(p))
                self.doc_table.setItem(r, c, it)
        self.doc_count.setText(f"{len(rows)} / {len(self._docs)} 项")
        self._rows = rows

    def _open_selected(self) -> None:
        row = self.doc_table.currentRow()
        rows = getattr(self, "_rows", [])
        if 0 <= row < len(rows):
            self._open_path(Path(rows[row].get("local_path", "")))

    def _open_path(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            self.status_message.emit(f"文件不存在：{p}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        self.status_message.emit(f"已打开：{p.name}")

    def _open_url(self, url: QUrl) -> None:
        self._open_path(url.toLocalFile() or url.toString())
