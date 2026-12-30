"""Dependency-free QPainter charts for the desktop workbench."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .theme import ACCENT, FONT_CN, FONT_MONO, INK, MUTED, PANEL, SUBTLE

GRID = "#d9d9d9"


def _font(size: int = 9, bold: bool = False, mono: bool = False) -> QFont:
    f = QFont(FONT_MONO if mono else FONT_CN, size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


class LineChart(QWidget):
    """Budget curve or any multi-series line chart with optional CI bands."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self._x: list[str] = []
        self._series: list[dict[str, Any]] = []
        self._title = ""
        self._y_label = ""
        self._y_min = 0.0
        self._y_max = 1.0
        self._y_format = "{:.1f}"
        self._hover: tuple[float, float] | None = None
        self._points: list[tuple[QPointF, str, str, str]] = []

    def set_data(
        self,
        x_labels: Sequence[str],
        series: Sequence[dict[str, Any]],
        title: str = "",
        y_label: str = "",
        *,
        y_min: float = 0.0,
        y_max: float = 1.0,
        y_format: str = "{:.1f}",
    ) -> None:
        self._x = list(x_labels)
        self._series = list(series)
        self._title = title
        self._y_label = y_label
        self._y_min = float(y_min)
        self._y_max = float(y_max) if y_max > y_min else float(y_min) + 1.0
        self._y_format = y_format
        self.update()

    def _y_pos(self, value: float, r: QRectF) -> float:
        span = self._y_max - self._y_min
        t = min(1.0, max(0.0, (float(value) - self._y_min) / span))
        return r.bottom() - r.height() * t

    def _plot_rect(self) -> QRectF:
        return QRectF(58, 34 if self._title else 14, max(40, self.width() - 80), max(40, self.height() - 80))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QPen(QColor("#a8a8a8"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        r = self._plot_rect()
        if self._title:
            p.setPen(QColor(INK))
            p.setFont(_font(10, True))
            p.drawText(14, 20, self._title)
        if not self._series or not self._x:
            p.setPen(QColor(MUTED))
            p.setFont(_font(9))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无数据")
            return
        # y grid in the configured [y_min, y_max] range
        p.setFont(_font(8))
        for i in range(5):
            y = r.bottom() - r.height() * i / 4.0
            p.setPen(QPen(QColor(GRID), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(SUBTLE))
            tick = self._y_min + (self._y_max - self._y_min) * i / 4.0
            p.drawText(
                QRectF(6, y - 7, 44, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._y_format.format(tick),
            )
        # x labels
        n = len(self._x)
        xs = [r.left() + (r.width() * i / (n - 1) if n > 1 else r.width() / 2) for i in range(n)]
        p.setFont(_font(8))
        # Keep long streaming series readable: show at most ~10 tick labels.
        if n <= 11:
            label_indices = list(range(n))
        else:
            step = max(1, math.ceil((n - 1) / 10))
            label_indices = list(range(0, n, step))
            if label_indices[-1] != n - 1:
                label_indices.append(n - 1)
        for i in label_indices:
            label = self._x[i]
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(xs[i] - 36, r.bottom() + 8, 72, 16), Qt.AlignmentFlag.AlignHCenter, str(label))
        if self._y_label:
            p.save()
            p.translate(12, r.center().y())
            p.rotate(-90)
            p.setPen(QColor(MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignCenter, self._y_label)
            p.restore()
        self._points = []
        # CI bands first
        for s in self._series:
            color = QColor(s.get("color", ACCENT))
            vals = s.get("values", [])
            if not vals:
                continue
            band = QPainterPath()
            has_ci = any(v and v.get("ci_low") is not None and v.get("ci_high") is not None for v in vals)
            if has_ci:
                upper, lower = [], []
                for i, v in enumerate(vals):
                    if not v:
                        continue
                    yh = self._y_pos(float(v.get("ci_high", v["mean"])), r)
                    yl = self._y_pos(float(v.get("ci_low", v["mean"])), r)
                    upper.append(QPointF(xs[i], yh))
                    lower.append(QPointF(xs[i], yl))
                if upper and lower:
                    band.moveTo(upper[0])
                    for pt in upper[1:]:
                        band.lineTo(pt)
                    for pt in reversed(lower):
                        band.lineTo(pt)
                    band.closeSubpath()
                    c = QColor(color)
                    c.setAlpha(28)
                    p.fillPath(band, c)
        # lines
        for s in self._series:
            color = QColor(s.get("color", ACCENT))
            vals = s.get("values", [])
            pen = QPen(color, 1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            last: QPointF | None = None
            for i, v in enumerate(vals):
                if not v:
                    last = None
                    continue
                y = self._y_pos(float(v["mean"]), r)
                pt = QPointF(xs[i], y)
                if last is not None:
                    p.drawLine(last, pt)
                last = pt
                p.setBrush(QBrush(QColor(PANEL)))
                p.setPen(QPen(color, 1.6))
                p.drawEllipse(pt, 2.8, 2.8)
                self._points.append((pt, str(s.get("label", "")), f"{v['mean']:.3f}", str(self._x[i])))
        # legend
        p.setFont(_font(8))
        lx = r.left()
        ly = r.top() - 16
        for s in self._series:
            color = QColor(s.get("color", ACCENT))
            p.setPen(QPen(color, 2.4))
            p.drawLine(QPointF(lx, ly), QPointF(lx + 16, ly))
            p.setBrush(QBrush(color))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(lx + 8, ly), 2.4, 2.4)
            p.setPen(QColor(MUTED))
            label = str(s.get("label", ""))
            p.drawText(lx + 22, ly + 4, label)
            lx += 26 + p.fontMetrics().horizontalAdvance(label) + 10
            if lx > r.right() - 60:
                lx = r.left()
                ly += 15
        p.end()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        best = None
        best_d = 18.0
        for pt, label, val, xlab in self._points:
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d < best_d:
                best_d, best = d, (pt, label, val, xlab)
        if best:
            self.setToolTip(f"{best[1]} · {best[3]}: {best[2]}")
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)


class HeatmapChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(250)
        self._alphas: list[float] = []
        self._hs: list[float] = []
        self._values: list[list[float]] = []
        self._title = ""

    def set_data(self, alphas, hs, values, title: str = "") -> None:
        self._alphas, self._hs, self._values, self._title = list(alphas), list(hs), [list(r) for r in values], title
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QPen(QColor("#a8a8a8"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if not self._values:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无数据")
            return
        left, top, right, bottom = 62, 44, 18, 34
        title_h = 22 if self._title else 0
        top += title_h
        w = max(40, self.width() - left - right)
        h = max(40, self.height() - top - bottom)
        nr, nc = len(self._values), len(self._values[0])
        cell_w, cell_h = w / nc, h / nr
        flat = [v for row in self._values for v in row if v is not None]
        lo, hi = (min(flat), max(flat)) if flat else (0, 1)
        if hi - lo < 1e-9:
            hi = lo + 1e-9
        if self._title:
            p.setPen(QColor(INK))
            p.setFont(_font(10, True))
            p.drawText(14, 20, self._title)
        for i in range(nr):
            for j in range(nc):
                v = self._values[i][j]
                t = 0.0 if v is None else (v - lo) / (hi - lo)
                # light -> deep blue
                c = QColor(
                    int(238 - 200 * t),
                    int(244 - 145 * t),
                    int(253 - 120 * t),
                )
                rect = QRectF(left + j * cell_w, top + i * cell_h, cell_w - 2, cell_h - 2)
                p.fillRect(rect, c)
                p.setPen(QColor("#ffffff" if t > 0.72 else INK))
                p.setFont(_font(9, True))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "—" if v is None else f"{v:.3f}")
        p.setFont(_font(8))
        for j, hval in enumerate(self._hs):
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(left + j * cell_w, top + h * 1.0 + 8, cell_w, 16), Qt.AlignmentFlag.AlignHCenter, f"{hval:g}d")
        for i, a in enumerate(self._alphas):
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(8, top + i * cell_h, left - 16, cell_h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{a:.1f}")
        p.setPen(QColor(MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(left, self.height() - 18, w, 16), Qt.AlignmentFlag.AlignHCenter, "半衰期 H（天）")
        p.save()
        p.translate(16, top + h / 2)
        p.rotate(-90)
        p.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignCenter, "关键词权重 α")
        p.restore()
        p.end()


class ScatterChart(QWidget):
    """Cost-accuracy scatter with a log x axis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self._points: list[dict[str, Any]] = []
        self._title = ""
        self._hover_pts: list[tuple[QPointF, dict[str, Any]]] = []

    def set_data(self, points, title: str = "") -> None:
        self._points, self._title = list(points), title
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QPen(QColor("#a8a8a8"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if not self._points:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无数据")
            return
        r = QRectF(60, 40 if self._title else 16, max(40, self.width() - 90), max(40, self.height() - 82))
        xs = [max(1e-3, float(pt.get("x_ms", 1))) for pt in self._points]
        xmin, xmax = 10 ** math.floor(math.log10(min(xs))), 10 ** math.ceil(math.log10(max(xs)))
        if xmax <= xmin:
            xmax = xmin * 10
        ymin, ymax = 0.0, 1.0
        if self._title:
            p.setPen(QColor(INK))
            p.setFont(_font(10, True))
            p.drawText(14, 20, self._title)
        p.setFont(_font(8))
        for i in range(5):
            y = r.bottom() - r.height() * i / 4.0
            p.setPen(QPen(QColor(GRID), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(SUBTLE))
            p.drawText(QRectF(8, y - 7, 44, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{ymin + (ymax-ymin)*i/4:.2f}")
        for exp in range(int(math.log10(xmin)), int(math.log10(xmax)) + 1):
            for mult in (1, 2, 5):
                val = mult * 10 ** exp
                if val < xmin or val > xmax:
                    continue
                x = r.left() + (math.log10(val) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) * r.width()
                p.setPen(QPen(QColor("#eff2f5"), 1, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                p.setPen(QColor(SUBTLE))
                label = f"{val:g}"
                p.drawText(QRectF(x - 24, r.bottom() + 7, 48, 14), Qt.AlignmentFlag.AlignHCenter, label)
        self._hover_pts = []
        for pt in self._points:
            xv = max(1e-3, float(pt.get("x_ms", 1)))
            yv = float(pt.get("y_ndcg", 0))
            x = r.left() + (math.log10(xv) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) * r.width()
            y = r.bottom() - r.height() * (yv - ymin) / (ymax - ymin)
            c = QColor(pt.get("color", ACCENT))
            p.setPen(QPen(QColor(PANEL), 1.2))
            p.setBrush(QBrush(c))
            rad = 6.0 if pt.get("family") == "proposed" else 4.6
            p.drawEllipse(QPointF(x, y), rad, rad)
            self._hover_pts.append((QPointF(x, y), pt))
            p.setPen(QColor(INK))
            p.setFont(_font(8))
            dx, dy = (7, -7)
            if x > r.right() - 80:
                dx, dy = (-72, -7)
            p.drawText(QPointF(x + dx, y + dy), str(pt.get("label", "")))
        p.setPen(QColor(MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(r.left(), self.height() - 22, r.width(), 16), Qt.AlignmentFlag.AlignHCenter, "每查询延迟（ms，对数刻度）")
        p.save()
        p.translate(14, r.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-44, -8, 88, 16), Qt.AlignmentFlag.AlignCenter, "nDCG@10")
        p.restore()
        p.end()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        best = None
        best_d = 14.0
        for pt, meta in self._hover_pts:
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d < best_d:
                best_d, best = d, meta
        if best:
            self.setToolTip(f"{best.get('label')}: {best.get('x_ms'):.2f} ms, nDCG {best.get('y_ndcg'):.3f}")
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)
