"""Ablation and cost view: heatmap, controls, keyword variants, cost table/scatter."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..charts import HeatmapChart, ScatterChart
from ..theme import MUTED, METHOD_COLORS, SUCCESS, WARN
from ..widgets import KV, Pill, divider, muted, section_label

METRICS = [
    ("ndcg", "nDCG@10"),
    ("recall", "Recall@10"),
    ("precision", "Precision@10"),
    ("utilization", "预算利用率 U"),
    ("e_rel", "相关淘汰率 E_rel"),
    ("i_irr", "不相关入选比例 I_irr"),
]


class AblationView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.d = backend.dashboard()
        self._build()
        self._fill()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._build_ablation_tab(), "参数消融")
        self.tabs.addTab(self._build_cost_tab(), "成本与 Token")
        root.addWidget(self.tabs)

    def _table(self, cols: list[str], stretch_last: bool = True) -> QTableWidget:
        t = QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        t.setShowGrid(False)
        t.setAlternatingRowColors(True)
        t.setWordWrap(False)
        t.verticalHeader().setDefaultSectionSize(28)
        t.horizontalHeader().setStretchLastSection(stretch_last)
        return t

    def _build_ablation_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(section_label("α × H 消融 · B=200 · K=10 · 全部 200 题"))
        head.addStretch(1)
        head.addWidget(muted("指标", True))
        self.metric = QComboBox()
        for code, label in METRICS:
            self.metric.addItem(label, code)
        self.metric.setFixedWidth(150)
        head.addWidget(self.metric)
        v.addLayout(head)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.heat = HeatmapChart()
        self.heat.setMinimumHeight(300)
        split.addWidget(self.heat)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 0, 0, 0)
        sl.setSpacing(7)
        self.best = QLabel("—")
        self.best.setStyleSheet("font-size: 15px; font-weight: 700;")
        sl.addWidget(section_label("网格最佳（B=200）"))
        sl.addWidget(self.best)
        self.diag = QLabel("—")
        self.diag.setWordWrap(True)
        self.diag.setStyleSheet("color: #475467; font-size: 12px;")
        sl.addWidget(self.diag)
        sl.addWidget(divider())
        sl.addWidget(section_label("单因素对照"))
        self.controls = self._table(["设置", "α", "H", "nDCG", "Recall"], stretch_last=True)
        self.controls.setMaximumHeight(150)
        sl.addWidget(self.controls)
        sl.addWidget(section_label("关键词变体"))
        self.variants = self._table(["模式", "nDCG", "Recall", "Precision"], stretch_last=True)
        self.variants.setMaximumHeight(120)
        sl.addWidget(self.variants)
        sl.addStretch(1)
        split.addWidget(side)
        split.setSizes([650, 360])
        v.addWidget(split, 1)
        self.metric.currentIndexChanged.connect(self._draw_heat)
        return w

    def _build_cost_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(section_label("成本—精度边界 · CPU-only · 缓存语料在线"))
        head.addStretch(1)
        self.env_pill = Pill("CPU-only", "neutral")
        head.addWidget(self.env_pill)
        v.addLayout(head)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.scatter = ScatterChart()
        self.scatter.setMinimumHeight(250)
        split.addWidget(self.scatter)
        side = QFrame()
        side.setObjectName("PanelAlt")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.setSpacing(5)
        sl.addWidget(section_label("环境与口径"))
        self.kv_cpu = KV("CPU", "—")
        self.kv_ram = KV("内存", "—")
        self.kv_torch = KV("运行时", "—")
        self.kv_cuda = KV("CUDA", "—")
        self.kv_models = KV("模型", "—")
        self.kv_tokens = KV("Token 计数", "—")
        for kv in (self.kv_cpu, self.kv_ram, self.kv_torch, self.kv_cuda, self.kv_models, self.kv_tokens):
            sl.addWidget(kv)
        sl.addStretch(1)
        split.addWidget(side)
        split.setSizes([650, 380])
        v.addWidget(split, 2)
        self.cost_table = self._table(["组件", "mean ms", "p50 ms", "p95 ms", "200 题总计 s", "说明"], stretch_last=True)
        v.addWidget(self.cost_table, 2)
        return w

    # ------------------------------------------------------------- fill
    def _fill(self) -> None:
        ab = self.d.get("ablation", {})
        self._draw_heat()
        best = ab.get("best") or {}
        if best:
            self.best.setText(f"α = {best.get('alpha', '—')} · H = {best.get('half_life_days', best.get('half_life', '—'))} 天 · nDCG {float(best.get('ndcg', 0)):.3f}")
        diag = ab.get("diagnostics", {})
        if diag:
            nd = diag.get("ndcg", {})
            rc = diag.get("recall", {})
            self.diag.setText(
                f"nDCG 极差 {nd.get('range', 0):.4f}，方差 {nd.get('variance', 0):.6f}（SD {nd.get('std', 0):.4f}）\n"
                f"Recall 极差 {rc.get('range', 0):.4f}，方差 {rc.get('variance', 0):.6f}\n"
                "α 是主导因素；H 在 α≥0.7 后影响较小。最佳参数由全数据网格描述，主实验参数仅在训练折选择。"
            )
        controls = ab.get("controls", [])
        self._fill_controls(controls)
        variants = ab.get("keyword_variants", [])
        self._fill_variants(variants)
        self._fill_cost()

    def _draw_heat(self) -> None:
        ab = self.d.get("ablation", {})
        metric = self.metric.currentData() or "ndcg"
        matrix = (ab.get("matrices") or {}).get(metric) or ab.get("values") or []
        title = f"α × H：{dict(METRICS).get(metric, metric)}（B=200, K=10）"
        self.heat.set_data(ab.get("alphas", []), ab.get("half_lives", []), matrix, title)

    def _fill_controls(self, rows: list[dict[str, Any]]) -> None:
        self.controls.setRowCount(len(rows))
        for r, row in enumerate(rows):
            vals = [str(row.get("control", "")), f"{row.get('alpha', 0):g}", f"{row.get('half_life_days', 0):g}",
                    self._f(row.get("ndcg")), self._f(row.get("recall"))]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c >= 3:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.controls.setItem(r, c, it)
        self.controls.resizeColumnsToContents()
        self.controls.horizontalHeader().setStretchLastSection(True)

    def _fill_variants(self, rows: list[dict[str, Any]]) -> None:
        self.variants.setRowCount(len(rows))
        names = {"overlap": "overlap（式 1）", "idf": "IDF 加权", "idf_len": "IDF + 长度（余弦）"}
        for r, row in enumerate(rows):
            vals = [names.get(row.get("keyword_mode", ""), str(row.get("keyword_mode", ""))), self._f(row.get("ndcg")), self._f(row.get("recall")), self._f(row.get("precision"))]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.variants.setItem(r, c, it)
        self.variants.resizeColumnsToContents()
        self.variants.horizontalHeader().setStretchLastSection(True)

    def _fill_cost(self) -> None:
        cost = self.d.get("cost", {})
        points = []
        for pt in cost.get("points", []):
            p = dict(pt)
            p["color"] = METHOD_COLORS.get(pt.get("method"), pt.get("color", "#667085"))
            p["label"] = pt.get("label", pt.get("method", ""))
            points.append(p)
        self.scatter.set_data(points, "成本—精度边界（在线缓存语料；p50 延迟）")
        env = cost.get("environment", {}) or {}
        self.kv_cpu.set_value(str(env.get("cpu_name", "—")))
        ram = env.get("ram", {}) or {}
        self.kv_ram.set_value(f"{ram.get('total_gb', '—')} GB" if ram else "—")
        self.kv_torch.set_value(f"Python {env.get('python', '—')} / torch {env.get('torch', '—')}")
        cuda = env.get("cuda_available", False)
        self.kv_cuda.set_value("不可用（CPU-only；未测显存）" if not cuda else "可用")
        self.env_pill.setText("CPU-only" if not cuda else "CUDA")
        self.env_pill.set_kind("neutral" if not cuda else "info")
        dense = cost.get("dense", {}) or {}
        models = dense.get("models", {}) or {}
        parts = []
        for key, lab in [("contriever", "Contriever"), ("bge_m3", "BGE-M3")]:
            m = models.get(key, {})
            if m:
                parts.append(f"{lab}: {m.get('dim', '—')}d / {m.get('pooling', '—')} pooling / {m.get('texts_per_second', 0):.1f} texts/s")
        self.kv_models.set_value("\n".join(parts) if parts else "—")
        tok = cost.get("tokens", {}) or {}
        if tok:
            self.kv_tokens.set_value(
                f"tiktoken {tok.get('tiktoken_total', '—'):,} vs 字符估算 {tok.get('char_total', '—'):,}"
                f"（比值 {tok.get('ratio_tiktoken_over_char', 0):.3f}）"
            )
        rows = cost.get("methods", [])
        self.cost_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            vals = [str(row.get("method", "")), self._f(row.get("mean_ms"), 2), self._f(row.get("p50_ms"), 2), self._f(row.get("p95_ms"), 2), self._f(row.get("total_ms"), 1), str(row.get("notes", ""))[:120]]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c in (1, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 0:
                    it.setFont(QFont("Consolas", 9))
                self.cost_table.setItem(r, c, it)
        self.cost_table.resizeColumnsToContents()
        self.cost_table.horizontalHeader().setStretchLastSection(True)

    @staticmethod
    def _f(v, nd=3):
        if v is None:
            return "—"
        return f"{float(v):.{nd}f}"
