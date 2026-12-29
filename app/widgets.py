"""Reusable widgets for the desktop workbench."""
from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import QEvent, QModelIndex, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, ACCENT_SOFT, BORDER, INK, MUTED, PANEL, SUBTLE, FONT_CN, FONT_MONO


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


class Pill(QLabel):
    """Compact status pill (one background, no gradient)."""

    def __init__(self, text: str = "", kind: str = "neutral", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_kind(kind)

    def set_kind(self, kind: str) -> None:
        colors = {
            "neutral": ("#eef1f4", "#475467", "#e1e5ea"),
            "success": ("#e8f5ee", "#18794e", "#c7e6d5"),
            "warning": ("#fff4e5", "#b54708", "#f0d9b8"),
            "danger": ("#fdecea", "#b42318", "#f3c7c3"),
            "info": ("#eaf1ff", "#1f5fce", "#c9dafb"),
        }
        bg, fg, bd = colors.get(kind, colors["neutral"])
        self.setStyleSheet(
            f"QLabel {{ background: {bg}; color: {fg}; border: 1px solid {bd}; "
            f"border-radius: 3px; padding: 1px 6px; font-size: 11px; font-weight: 600; }}"
        )


class Metric(QWidget):
    def __init__(self, label: str, value: str = "—", hint: str = "", parent=None):
        super().__init__(parent)
        lo = QVBoxLayout(self)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.setSpacing(1)
        self.value = QLabel(value)
        self.value.setObjectName("MetricValue")
        self.label = QLabel(label)
        self.label.setObjectName("MetricLabel")
        self.hint = QLabel(hint)
        self.hint.setObjectName("Subtle")
        self.hint.setVisible(bool(hint))
        lo.addWidget(self.value)
        lo.addWidget(self.label)
        lo.addWidget(self.hint)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

    def set_value(self, value: str, hint: str = "") -> None:
        self.value.setText(value)
        if hint:
            self.hint.setText(hint)
            self.hint.setVisible(True)


class QueryDelegate(QStyledItemDelegate):
    ROW_H = 58

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(option.rect.width(), self.ROW_H)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        q = index.data(Qt.ItemDataRole.UserRole) or {}
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            painter.fillRect(rect, QColor(ACCENT_SOFT))
        elif hover:
            painter.fillRect(rect, QColor("#f5f8fe"))
        # bottom hairline
        painter.setPen(QPen(QColor("#eef1f4"), 1))
        painter.drawLine(rect.left() + 12, rect.bottom(), rect.right() - 12, rect.bottom())
        # active indicator
        if selected:
            painter.fillRect(rect.left(), rect.top() + 8, 2, rect.height() - 16, QColor(ACCENT))
        x = rect.left() + 14
        y = rect.top() + 10
        # dataset tag
        ds = {"locomo": "LoCoMo", "longmemeval": "LongMemEval", "perltqa": "PerLTQA"}.get(q.get("dataset", ""), str(q.get("dataset", "")))
        painter.setFont(QFont(FONT_CN, 8))
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(ds) + 10
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#eef1f4"))
        painter.drawRoundedRect(QRectF(x, y - 1, tw, 16), 3, 3)
        painter.setPen(QColor("#556070"))
        painter.drawText(QRectF(x, y - 1, tw, 16), Qt.AlignmentFlag.AlignCenter, ds)
        # qid mono
        painter.setFont(QFont(FONT_MONO, 8))
        painter.setPen(QColor(SUBTLE))
        painter.drawText(QRectF(x + tw + 8, y - 1, 110, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(q.get("query_id", "")))
        # question, two lines
        painter.setFont(QFont(FONT_CN, 9))
        painter.setPen(QColor(INK))
        fm2 = painter.fontMetrics()
        txt = str(q.get("question", ""))
        avail = max(60, rect.width() - 28)
        line1 = fm2.elidedText(txt, Qt.TextElideMode.ElideRight, avail)
        painter.drawText(QRectF(rect.left() + 14, rect.top() + 29, avail, 18), Qt.AlignmentFlag.AlignLeft, line1)
        painter.restore()


class QueryList(QListWidget):
    query_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setItemDelegate(QueryDelegate(self))
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setStyleSheet(
            "QListWidget { background: transparent; border: none; }"
            "QListWidget::item { border: none; }"
        )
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

    def _rebuild(self) -> None:
        self.blockSignals(True)
        self.clear()
        for q in self._all:
            if self._filter_dataset and q.get("dataset") != self._filter_dataset:
                continue
            hay = f"{q.get('query_id', '')} {q.get('question', '')} {q.get('question_type', '')}".lower()
            if self._filter_text and self._filter_text not in hay:
                continue
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, q)
            item.setSizeHint(QSize(260, QueryDelegate.ROW_H))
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
    """Key/value row for inspector panels."""

    def __init__(self, key: str, value: str = "—", mono: bool = False, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 2, 0, 2)
        h.setSpacing(8)
        k = QLabel(key)
        k.setObjectName("Muted")
        k.setFixedWidth(86)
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
