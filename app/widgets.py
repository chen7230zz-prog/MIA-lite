"""Small reusable widgets for the desktop program."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QWidget,
)

from .theme import FONT_CN


def section_label(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("SectionLabel")
    return lab


def muted(text: str, small: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("Subtle" if small else "Muted")
    return lab


def divider() -> QFrame:
    f = QFrame()
    f.setObjectName("Divider")
    f.setFixedHeight(1)
    return f


class Metric(QWidget):
    """Labelled value shown inline, in the manner of a summary form field."""

    def __init__(self, label: str, value: str = "—", hint: str = "", parent=None):
        super().__init__(parent)
        lo = QHBoxLayout(self)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.setSpacing(5)
        self.label = QLabel(label + "：")
        self.label.setObjectName("MetricLabel")
        self.value = QLabel(value)
        self.value.setObjectName("MetricValue")
        self.hint = QLabel(hint)
        self.hint.setObjectName("Subtle")
        self.hint.setVisible(bool(hint))
        lo.addWidget(self.label)
        lo.addWidget(self.value)
        lo.addWidget(self.hint)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def set_value(self, value: str, hint: str = "") -> None:
        self.value.setText(value)
        if hint:
            self.hint.setText(hint)
            self.hint.setVisible(True)
        else:
            self.hint.setText("")
            self.hint.setVisible(False)


class QueryList(QListWidget):
    """Plain list of benchmark queries (id, dataset, question)."""

    query_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setFont(FONT_CN)
        self._all: list[dict[str, Any]] = []
        self._filter_text = ""
        self._filter_dataset = ""
        self.currentRowChanged.connect(self._on_row)

    def set_queries(self, queries: Sequence[dict[str, Any]]) -> None:
        self._all = list(queries)
        self._rebuild()

    def set_filter(self, text: str, dataset: str = "") -> None:
        self._filter_text = text.strip().lower()
        self._filter_dataset = dataset
        self._rebuild()

    @staticmethod
    def _dataset_label(key: str) -> str:
        return {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}.get(key, key or "")

    def _rebuild(self) -> None:
        self.blockSignals(True)
        self.clear()
        for q in self._all:
            if self._filter_dataset and q.get("dataset") != self._filter_dataset:
                continue
            hay = f"{q.get('query_id', '')} {q.get('question', '')} {q.get('question_type', '')}".lower()
            if self._filter_text and self._filter_text not in hay:
                continue
            qid = str(q.get("query_id", ""))
            ds = self._dataset_label(str(q.get("dataset", "")))
            question = " ".join(str(q.get("question", "")).split())
            if len(question) > 80:
                question = question[:78] + "…"
            item = QListWidgetItem(f"{qid}  [{ds}]\n{question}")
            item.setData(Qt.ItemDataRole.UserRole, q)
            item.setSizeHint(QSize(240, 44))
            self.addItem(item)
        self.blockSignals(False)
        if self.count():
            self.setCurrentRow(0)

    def _on_row(self, row: int) -> None:
        if 0 <= row < self.count():
            q = self.item(row).data(Qt.ItemDataRole.UserRole)
            if q:
                self.query_changed.emit(q)

    def select_query(self, query_id: str) -> bool:
        for i in range(self.count()):
            q = self.item(i).data(Qt.ItemDataRole.UserRole)
            if q and q.get("query_id") == query_id:
                self.setCurrentRow(i)
                return True
        return False

    def current_query(self) -> dict[str, Any] | None:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None


class KV(QWidget):
    """Key/value row used in the candidate detail pane."""

    def __init__(self, key: str, value: str = "—", mono: bool = False, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 1, 0, 1)
        h.setSpacing(6)
        k = QLabel(key)
        k.setObjectName("Muted")
        k.setFixedWidth(88)
        v = QLabel(value)
        v.setWordWrap(True)
        if mono:
            v.setObjectName("Mono")
        v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        h.addWidget(k, 0, Qt.AlignmentFlag.AlignTop)
        h.addWidget(v, 1)
        self.value = v

    def set_value(self, value: str) -> None:
        self.value.setText(value)
