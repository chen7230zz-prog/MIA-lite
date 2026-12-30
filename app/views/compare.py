"""Method comparison view: leaderboard, budget curve, dataset and paired tests."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..charts import LineChart
from ..theme import MUTED, METHOD_COLORS, SUCCESS
from ..widgets import Metric, muted, section_label

METRICS = [
    ("ndcg", "nDCG@10"),
    ("recall", "Recall@10"),
    ("utilization", "预算利用率 U"),
    ("e_rel", "相关淘汰率 E_rel"),
    ("i_irr", "不相关入选比例 I_irr"),
]
DS_LABEL = {"ALL": "总体", "locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}


class CompareView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.d = backend.dashboard()
        self._build()
        self._fill()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # summary row
        top_box = QGroupBox("主要结果")
        top = QHBoxLayout(top_box)
        top.setContentsMargins(8, 10, 8, 8)
        top.setSpacing(18)
        self.k_best = Metric("最佳 nDCG@10", "—")
        self.k_mia = Metric("MemAudit-Lite nDCG@10", "—")
        self.k_recall = Metric("MemAudit-Lite Recall@10", "—")
        self.k_p = Metric("MIA vs BM25 的 p_Holm", "—")
        self.k_effect = Metric("Cliff's δ（MIA − BM25）", "—")
        for m in (self.k_best, self.k_mia, self.k_recall, self.k_p, self.k_effect):
            top.addWidget(m)
        top.addStretch(1)
        root.addWidget(top_box)

        # main split: leaderboard table + chart
        mid = QHBoxLayout()
        mid.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(6)
        lh = QHBoxLayout()
        lh.addWidget(section_label("主检验（B=200，K=10，5 折交叉验证）"))
        lh.addStretch(1)
        self.note = muted("均值 ± SD；n=200；排序按 nDCG@10", True)
        lh.addWidget(self.note)
        left.addLayout(lh)
        self.leader = QTableWidget(0, 8)
        self.leader.setHorizontalHeaderLabels(["排名", "方法", "nDCG@10", "Recall@10", "Precision@10", "U", "E_rel", "I_irr"])
        self.leader.verticalHeader().setVisible(False)
        self.leader.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.leader.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.leader.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.leader.setShowGrid(True)
        self.leader.setAlternatingRowColors(True)
        self.leader.setWordWrap(False)
        self.leader.verticalHeader().setDefaultSectionSize(26)
        self.leader.horizontalHeader().setHighlightSections(False)
        hh = self.leader.horizontalHeader()
        for col, w in [(0, 40), (1, 100), (2, 112), (3, 100), (4, 110), (5, 58), (6, 58), (7, 58)]:
            self.leader.setColumnWidth(col, w)
        hh.setStretchLastSection(True)
        left.addWidget(self.leader, 1)
        mid.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(6)
        rh = QHBoxLayout()
        rh.addWidget(section_label("预算敏感性"))
        rh.addStretch(1)
        rh.addWidget(muted("指标", True))
        self.metric = QComboBox()
        for code, label in METRICS:
            self.metric.addItem(label, code)
        self.metric.setFixedWidth(150)
        rh.addWidget(self.metric)
        right.addLayout(rh)
        self.chart = LineChart()
        right.addWidget(self.chart, 1)
        self.chart_note = muted("均值与 95% bootstrap CI；x = Token 预算；K=10", True)
        right.addWidget(self.chart_note)
        mid.addLayout(right, 3)
        root.addLayout(mid, 3)

        # bottom tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)
        self.tabs.addTab(self._build_dataset_tab(), "分数据集")
        self.tabs.addTab(self._build_stats_tab(), "配对检验（ Holm 校正）")
        self.tabs.addTab(self._build_budget_tab(), "预算明细")
        root.addWidget(self.tabs, 2)

        self.metric.currentIndexChanged.connect(self._draw_chart)
        self.stat_dataset.currentIndexChanged.connect(self._fill_stats)
        self.stat_metric.currentIndexChanged.connect(self._fill_stats)

    def _table(self, cols: list[str]) -> QTableWidget:
        t = QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        t.setShowGrid(True)
        t.setAlternatingRowColors(True)
        t.setWordWrap(False)
        t.verticalHeader().setDefaultSectionSize(26)
        t.horizontalHeader().setHighlightSections(False)
        t.horizontalHeader().setStretchLastSection(True)
        return t

    def _build_dataset_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(6)
        v.addWidget(muted("各数据集 nDCG@10 / Recall@10（B=200, K=10）；括号内为 Recall。", True))
        self.dataset_table = self._table(["方法", "LoCoMo", "LongMemEval-S", "PerLTQA v2", "总体"])
        v.addWidget(self.dataset_table)
        return w

    def _build_budget_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(6)
        v.addWidget(muted("nDCG@10 随 Token 预算变化（K=10）；括号内为 Recall。", True))
        self.budget_table = self._table(["方法", "B=80", "B=200", "B=300", "B=500", "B=1000"])
        v.addWidget(self.budget_table)
        return w

    def _build_stats_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(muted("数据集", True))
        self.stat_dataset = QComboBox()
        for k, lab in DS_LABEL.items():
            self.stat_dataset.addItem(lab, k)
        row.addWidget(self.stat_dataset)
        row.addSpacing(10)
        row.addWidget(muted("指标", True))
        self.stat_metric = QComboBox()
        for k, lab in METRICS:
            self.stat_metric.addItem(lab, k)
        row.addWidget(self.stat_metric)
        row.addStretch(1)
        row.addWidget(muted("配对双侧 Wilcoxon；Cliff's δ 为跨对效应量；Holm 在校正块内", True))
        v.addLayout(row)
        self.stats_table = self._table(["基线", "MIA", "基线均值", "差值", "95% CI", "p_raw", "p_Holm", "Cliff δ", "rank-biserial", "效应"])
        v.addWidget(self.stats_table)
        return w

    # --------------------------------------------------------------- fill
    def _fill(self) -> None:
        d = self.d
        lb = d.get("leaderboard", [])
        for r, row in enumerate(lb):
            self.leader.insertRow(r)
            vals = [str(row.get("rank", r + 1)), row.get("label", ""), self._ms(row.get("ndcg"), row.get("ndcg_std")),
                    self._ms(row.get("recall"), row.get("recall_std")), self._ms(row.get("precision"), row.get("precision_std")),
                    self._f(row.get("utilization")), self._f(row.get("e_rel")), self._f(row.get("i_irr"))]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if c in (0, 2, 3, 4, 5, 6, 7):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if row.get("method") == "mia_lite":
                    it.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
                self.leader.setItem(r, c, it)
        if lb:
            best = lb[0]
            self.k_best.set_value(f"{best.get('ndcg', 0):.3f}", f"{best.get('label', '')}")
            mia = next((x for x in lb if x.get("method") == "mia_lite"), None)
            if mia:
                self.k_mia.set_value(f"{mia.get('ndcg', 0):.3f} ± {mia.get('ndcg_std', 0):.3f}", "B=200, n=200")
                self.k_recall.set_value(f"{mia.get('recall', 0):.3f} ± {mia.get('recall_std', 0):.3f}", "B=200, n=200")
        # stats KPI
        rows = d.get("stats", {}).get("rows", [])
        bm = next((x for x in rows if x.get("dataset") == "ALL" and x.get("metric") == "ndcg" and x.get("method_b") == "bm25"), None)
        if bm:
            self.k_p.set_value(self._p(bm.get("p_holm")), f"p_raw {self._p(bm.get('p_raw'))}")
            self.k_effect.set_value(f"{bm.get('cliff_delta', 0):+.3f}", "跨对定义")
        self._fill_dataset()
        self._fill_budget()
        self._fill_stats()
        self._draw_chart()

    def _fill_dataset(self) -> None:
        ds = self.d.get("dataset_breakdown", {})
        methods = ds.get("series", [])
        data = ds.get("datasets", [])
        dataset_keys = [x.get("key") for x in data]
        self.dataset_table.setRowCount(len(methods))
        for r, m in enumerate(methods):
            by = m.get("by_dataset", {})
            vals = [m.get("label", "")]
            for k in ["locomo", "longmemeval", "perltqa"]:
                rec = by.get(k) or {}
                vals.append(f"{self._f(rec.get('ndcg'))} / {self._f(rec.get('recall'))}")
            allv = next((x for x in self.d.get("leaderboard", []) if x.get("method") == m.get("method")), {})
            vals.append(f"{self._f(allv.get('ndcg'))} / {self._f(allv.get('recall'))}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if m.get("method") == "mia_lite":
                    it.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
                self.dataset_table.setItem(r, c, it)
        self.dataset_table.resizeColumnsToContents()
        self.dataset_table.horizontalHeader().setStretchLastSection(True)

    def _fill_budget(self) -> None:
        b = self.d.get("budget", {})
        budgets = b.get("budgets", [])
        methods = b.get("series", [])
        self.budget_table.setRowCount(len(methods))
        for r, m in enumerate(methods):
            vals = [m.get("label", "")]
            for i, _budget in enumerate(budgets):
                nd = ((m.get("values", {}).get("ndcg") or [])[i] or {})
                rc = ((m.get("values", {}).get("recall") or [])[i] or {})
                vals.append(f"{self._f(nd.get('mean'))} / {self._f(rc.get('mean'))}")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if m.get("method") == "mia_lite":
                    it.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
                self.budget_table.setItem(r, c, it)
        self.budget_table.resizeColumnsToContents()
        self.budget_table.horizontalHeader().setStretchLastSection(True)

    def _fill_stats(self) -> None:
        dset = self.stat_dataset.currentData()
        metric = self.stat_metric.currentData()
        rows = [x for x in self.d.get("stats", {}).get("rows", []) if x.get("dataset") == dset and x.get("metric") == metric]
        self.stats_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            diff = row.get("mean_diff") or 0
            lo = row.get("diff_ci_low") or 0
            hi = row.get("diff_ci_high") or 0
            vals = [
                self._baseline_label(row.get("method_b")),
                self._f(row.get("mean_a"), 3),
                self._f(row.get("mean_b"), 3),
                f"{diff:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
                self._p(row.get("p_raw")),
                self._p(row.get("p_holm")),
                f"{row.get('cliff_delta', 0):+.3f}",
                f"{row.get('rank_biserial', 0):+.3f}",
                str(row.get("effect_label", "")),
            ]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if c in (1, 2, 3, 4, 5, 6, 7, 8):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c == 6:
                    sig = (row.get("p_holm") or 1) < 0.05
                    it.setForeground(QColor(SUCCESS if sig else MUTED))
                self.stats_table.setItem(r, c, it)
        self.stats_table.resizeColumnsToContents()
        self.stats_table.horizontalHeader().setStretchLastSection(True)

    def _draw_chart(self) -> None:
        metric = self.metric.currentData()
        b = self.d.get("budget", {})
        budgets = b.get("budgets", [])
        series = []
        for s in b.get("series", []):
            method = s.get("method", "")
            vals = (s.get("values") or {}).get(metric) or []
            if not vals:
                continue
            if all(v is None for v in vals):
                continue
            series.append({"label": s.get("label", method), "color": METHOD_COLORS.get(method, "#667085"), "values": vals})
        title = "nDCG@10 随预算变化" if metric == "ndcg" else f"{dict(METRICS).get(metric, metric)} 随预算变化"
        self.chart.set_data([str(x) for x in budgets], series, title=title, y_label=dict(METRICS).get(metric, metric))

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _f(v, nd=3):
        if v is None:
            return "—"
        return f"{float(v):.{nd}f}"

    @staticmethod
    def _ms(mean, sd):
        if mean is None:
            return "—"
        return f"{float(mean):.3f} ± {float(sd or 0):.3f}"

    @staticmethod
    def _p(p):
        if p is None:
            return "—"
        if p < 0.0001:
            return "<.0001"
        return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"

    @staticmethod
    def _baseline_label(m):
        return {"bm25": "BM25", "keyword": "Keyword", "random": "Random", "recency": "Recency", "dense_contriever": "Contriever", "dense_bge_m3": "BGE-M3"}.get(m, m or "—")
