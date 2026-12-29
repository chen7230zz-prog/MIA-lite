"""Audit workbench: query list, candidate table, inspector, live audit."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..theme import ACCENT, BORDER, DANGER, INK, MUTED, PANEL, SUCCESS, WARN, ACCENT_SOFT
from ..widgets import KV, Metric, Pill, QueryList, divider, muted, section_label

REASON_LABEL = {
    "selected": "入选",
    "relevance_insufficient": "相关性不足",
    "single_item_over_budget": "单条超预算",
    "k_cap": "条数上限",
    "budget_exceeded": "预算不足",
}
REASON_COLOR = {
    "selected": SUCCESS,
    "relevance_insufficient": MUTED,
    "single_item_over_budget": DANGER,
    "k_cap": "#175cd3",
    "budget_exceeded": WARN,
}
METHODS = [
    ("mia_lite", "MIA-lite"),
    ("bm25", "BM25"),
    ("keyword", "Keyword"),
    ("recency", "Recency"),
    ("random", "Random"),
    ("dense_bge_m3", "BGE-M3（稠密）"),
    ("dense_contriever", "Contriever（稠密）"),
]
DATASETS = [("", "全部数据集"), ("locomo", "LoCoMo"), ("longmemeval", "LongMemEval-S"), ("perltqa", "PerLTQA v2")]


class AuditView(QWidget):
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dashboard = backend.dashboard()
        self._queries = self._dashboard.get("queries", [])
        self._payload: dict[str, Any] | None = None
        self._custom = False
        self._current_query: dict[str, Any] | None = None
        self._build()
        self._populate_queries()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        # --- left: query browser
        left = QFrame()
        left.setObjectName("Panel")
        left.setMinimumWidth(276)
        left.setMaximumWidth(320)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        lh = QHBoxLayout()
        lh.setContentsMargins(12, 10, 12, 6)
        lh.addWidget(section_label("查询"))
        self.query_count = muted("0", True)
        lh.addStretch(1)
        lh.addWidget(self.query_count)
        ll.addLayout(lh)
        search_row = QHBoxLayout()
        search_row.setContentsMargins(10, 0, 10, 6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索查询（Ctrl+K）")
        self.search.setClearButtonEnabled(True)
        search_row.addWidget(self.search)
        ll.addLayout(search_row)
        ds_row = QHBoxLayout()
        ds_row.setContentsMargins(10, 0, 10, 8)
        self.dataset = QComboBox()
        for key, label in DATASETS:
            self.dataset.addItem(label, key)
        ds_row.addWidget(self.dataset)
        ll.addLayout(ds_row)
        self.query_list = QueryList()
        self.query_list.setMinimumHeight(200)
        ll.addWidget(self.query_list, 1)
        splitter.addWidget(left)

        # --- center: header + controls + table
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(14, 0, 14, 0)
        cl.setSpacing(8)

        qh = QVBoxLayout()
        qh.setSpacing(3)
        self.question = QLabel("选择左侧查询")
        self.question.setObjectName("Question")
        self.question.setWordWrap(True)
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        qh.addWidget(self.question)
        meta = QHBoxLayout()
        meta.setSpacing(6)
        self.ds_pill = Pill("—")
        self.type_label = muted("", True)
        self.qid_label = muted("", True)
        self.qid_label.setObjectName("MonoSmall")
        meta.addWidget(self.ds_pill)
        meta.addWidget(self.type_label)
        meta.addSpacing(4)
        meta.addWidget(self.qid_label)
        meta.addStretch(1)
        self.answer_label = muted("", True)
        self.answer_label.setWordWrap(False)
        self.answer_label.setMaximumWidth(560)
        meta.addWidget(self.answer_label)
        qh.addLayout(meta)
        cl.addLayout(qh)

        # controls bar
        bar = QFrame()
        bar.setObjectName("PanelAlt")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 7, 10, 7)
        bl.setSpacing(7)
        self.method = QComboBox()
        for code, label in METHODS:
            self.method.addItem(label, code)
        self.method.setMinimumWidth(126)
        bl.addWidget(self._ctl_label("方法"))
        bl.addWidget(self.method)
        bl.addSpacing(4)
        self.budget = QSpinBox()
        self.budget.setRange(0, 5000)
        self.budget.setSingleStep(20)
        self.budget.setValue(200)
        self.budget.setSuffix(" tok")
        self.budget.setMinimumWidth(94)
        self.topk = QSpinBox()
        self.topk.setRange(0, 50)
        self.topk.setValue(10)
        self.topk.setMinimumWidth(68)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.0, 1.0)
        self.alpha.setSingleStep(0.05)
        self.alpha.setDecimals(2)
        self.alpha.setValue(0.8)
        self.alpha.setMinimumWidth(70)
        self.half_life = QDoubleSpinBox()
        self.half_life.setRange(1.0, 3650.0)
        self.half_life.setDecimals(0)
        self.half_life.setSingleStep(1.0)
        self.half_life.setValue(30.0)
        self.half_life.setSuffix(" 天")
        self.half_life.setMinimumWidth(84)
        bl.addWidget(self._ctl_label("预算 B"))
        bl.addWidget(self.budget)
        bl.addWidget(self._ctl_label("条数 K"))
        bl.addWidget(self.topk)
        bl.addWidget(self._ctl_label("α"))
        bl.addWidget(self.alpha)
        bl.addWidget(self._ctl_label("半衰期 H"))
        bl.addWidget(self.half_life)
        bl.addStretch(1)
        self.export_md = QPushButton("导出 MD")
        self.export_html = QPushButton("导出 HTML")
        bl.addWidget(self.export_md)
        bl.addWidget(self.export_html)
        cl.addWidget(bar)

        # summary strip
        srow = QHBoxLayout()
        srow.setContentsMargins(0, 2, 0, 0)
        srow.setSpacing(28)
        self.m_selected = Metric("入选 / 候选", "—")
        self.m_tokens = Metric("Token 使用", "—")
        self.m_util = Metric("预算利用率", "—")
        self.m_dp = Metric("DP 评分目标差距", "—")
        for m in (self.m_selected, self.m_tokens, self.m_util, self.m_dp):
            srow.addWidget(m)
        srow.addStretch(1)
        cl.addLayout(srow)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        cl.addWidget(self.progress)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        self.chips: dict[str, Pill] = {}
        for code in ["selected", "relevance_insufficient", "single_item_over_budget", "k_cap", "budget_exceeded"]:
            kind = {"selected": "success", "relevance_insufficient": "neutral", "single_item_over_budget": "danger", "k_cap": "info", "budget_exceeded": "warning"}[code]
            p = Pill(f"{REASON_LABEL[code]} 0", kind)
            self.chips[code] = p
            chip_row.addWidget(p)
        chip_row.addStretch(1)
        cl.addLayout(chip_row)

        # candidate table
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["#", "状态", "记忆 ID", "文本摘要", "综合得分", "K / T", "Token", "淘汰原因"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setSortingEnabled(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for col, w in [(0, 36), (1, 58), (2, 160), (4, 67), (5, 92), (6, 54), (7, 116)]:
            self.table.setColumnWidth(col, w)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        cl.addWidget(self.table, 1)
        self.footer = muted("", True)
        self.footer.setObjectName("MonoSmall")
        cl.addWidget(self.footer)
        splitter.addWidget(center)

        # --- right: inspector
        right = QFrame()
        right.setObjectName("Panel")
        right.setMinimumWidth(330)
        right.setMaximumWidth(430)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rh = QHBoxLayout()
        rh.setContentsMargins(12, 10, 12, 6)
        rh.addWidget(section_label("候选详情"))
        rh.addStretch(1)
        self.inspector_status = Pill("未选择")
        rh.addWidget(self.inspector_status)
        rl.addLayout(rh)
        rl.addWidget(divider())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector = QWidget()
        il = QVBoxLayout(self.inspector)
        il.setContentsMargins(12, 10, 12, 14)
        il.setSpacing(7)
        self.i_id = QLabel("—")
        self.i_id.setObjectName("Mono")
        self.i_id.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        il.addWidget(self.i_id)
        self.i_text = QLabel("点击候选查看评分依据、Token 成本与淘汰理由。")
        self.i_text.setWordWrap(True)
        self.i_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.i_text.setStyleSheet("font-size: 12px; color: #344054;")
        il.addWidget(self.i_text)
        self.i_reason = QLabel("—")
        self.i_reason.setWordWrap(True)
        self.i_reason.setStyleSheet(
            "background: #f8f9fb; border: 1px solid #e1e5ea; border-radius: 4px; padding: 7px 8px; color: #344054; font-size: 12px;"
        )
        il.addWidget(self.i_reason)
        il.addWidget(section_label("评分拆解"))
        self.i_score = QLabel("—")
        self.i_score.setStyleSheet("font-size: 13px; font-weight: 600;")
        il.addWidget(self.i_score)
        self.bar_k = QProgressBar()
        self.bar_t = QProgressBar()
        for b, label in [(self.bar_k, "K"), (self.bar_t, "T")]:
            b.setRange(0, 1000)
            b.setTextVisible(False)
            b.setFixedHeight(4)
        il.addWidget(self.bar_k)
        il.addWidget(self.bar_t)
        self.i_kv = {}
        for key in ["排名", "综合得分", "Token 数", "累计 Token", "关键词匹配", "时间年龄", "创建时间", "银标准标签", "来源 ID", "数据警告"]:
            kv = KV(key, "—", mono=key in {"Token 数", "累计 Token", "银标准标签", "来源 ID"})
            self.i_kv[key] = kv
            il.addWidget(kv)
        il.addWidget(divider())
        il.addWidget(section_label("DP 参照（仅针对评分目标）"))
        self.i_dp = QLabel("—")
        self.i_dp.setWordWrap(True)
        self.i_dp.setObjectName("Subtle")
        il.addWidget(self.i_dp)
        il.addStretch(1)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.copy_btn = QPushButton("复制 ID")
        self.copy_btn.setProperty("flat", True)
        self.copy_btn.clicked.connect(self._copy_id)
        btn_row.addWidget(self.copy_btn)
        btn_row.addStretch(1)
        il.addLayout(btn_row)
        scroll.setWidget(self.inspector)
        rl.addWidget(scroll, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([300, 720, 370])

        # signals
        self.search.textChanged.connect(self._filter)
        self.dataset.currentIndexChanged.connect(self._filter)
        self.query_list.query_changed.connect(self.load_query)
        for w in (self.method, self.budget, self.topk, self.alpha, self.half_life):
            w.currentIndexChanged.connect(self._rerun) if isinstance(w, QComboBox) else w.valueChanged.connect(self._rerun)
        self.method.currentIndexChanged.connect(self._sync_controls)
        self.export_md.clicked.connect(lambda: self._export("md"))
        self.export_html.clicked.connect(lambda: self._export("html"))

    @staticmethod
    def _ctl_label(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("Muted")
        lab.setStyleSheet("font-size: 11px;")
        return lab

    def _populate_queries(self) -> None:
        self.query_list.set_queries(self._queries)
        if self.query_list.count():
            self.query_list.setCurrentRow(0)
            self.load_query(self.query_list.current_query() or {})
        self.query_count.setText(f"{len(self._queries)} 题")

    # -------------------------------------------------------------- actions
    def _filter(self) -> None:
        self.query_list.set_filter(self.search.text(), self.dataset.currentData() or "")

    def _sync_controls(self) -> None:
        code = self.method.currentData()
        self.alpha.setEnabled(code == "mia_lite")
        self.half_life.setEnabled(code in {"mia_lite", "recency"})
        tip = "MIA-lite 使用 α、H" if code == "mia_lite" else ("Recency 使用 H" if code == "recency" else "该方法不使用 α / H")
        self.alpha.setToolTip(tip)
        self.half_life.setToolTip(tip)

    def _rerun(self, *_args) -> None:
        if self._custom:
            return
        if self._current_query:
            self.load_query(self._current_query, keep_selection=False)

    def load_query(self, query: dict[str, Any], *, keep_selection: bool = False) -> None:
        if not query or not query.get("query_id"):
            return
        self._custom = False
        self._current_query = query
        code = self.method.currentData() or "mia_lite"
        try:
            payload = backend.run_query_audit(
                query["query_id"],
                method=code,
                budget=int(self.budget.value()),
                top_k=int(self.topk.value()),
                alpha=float(self.alpha.value()),
                half_life=float(self.half_life.value()),
            )
        except Exception as exc:
            self.question.setText("无法运行审计")
            self.answer_label.setText(str(exc))
            self.status_message.emit(f"审计失败：{exc}")
            return
        self._show_payload(payload)
        if not keep_selection:
            self.table.selectRow(0)

    def show_custom(self, payload: dict[str, Any]) -> None:
        self._custom = True
        self._current_query = None
        try:
            self.query_list.blockSignals(True)
            self.query_list.clearSelection()
            self.query_list.setCurrentRow(-1)
        finally:
            self.query_list.blockSignals(False)
        self._show_payload(payload)
        if self.table.rowCount():
            self.table.selectRow(0)

    def _show_payload(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        ov = payload.get("overview", {})
        q = payload.get("query") or {}
        question = q.get("question") or payload.get("dialog", {}).get("question", "")
        self.question.setText(question)
        ds = q.get("dataset") or payload.get("dialog", {}).get("dataset") or "custom"
        ds_label = {"locomo": "LoCoMo", "longmemeval": "LongMemEval-S", "perltqa": "PerLTQA v2"}.get(ds, "自定义输入")
        self.ds_pill.setText(ds_label)
        self.ds_pill.set_kind("info" if ds not in {"locomo", "longmemeval", "perltqa"} else "neutral")
        self.type_label.setText(str(q.get("question_type") or payload.get("dialog", {}).get("question_type") or ""))
        self.qid_label.setText(str(q.get("query_id") or payload.get("dialog", {}).get("query_id") or "custom"))
        ans = q.get("answer")
        if ans:
            self.answer_label.setText("银标准答案：" + str(ans)[:90])
            self.answer_label.setToolTip(str(ans))
        else:
            self.answer_label.setText("")
        # summary
        self.m_selected.set_value(f"{ov.get('n_selected', 0)} / {ov.get('n_candidates', 0)}", f"K = {ov.get('top_k', 0)}")
        self.m_tokens.set_value(f"{ov.get('tokens_used', 0)} / {ov.get('budget', 0)}", f"剩余 {ov.get('tokens_remaining', 0)}")
        self.m_util.set_value(f"{(ov.get('budget_utilization', 0) or 0) * 100:.1f}%", "预算利用率")
        gap = ov.get("dp_same_constraints_gap_rel")
        self.m_dp.set_value("—" if gap is None else f"{gap * 100:.2f}%", "同约束（B+K）")
        self.progress.setValue(int(min(1000, round((ov.get("budget_utilization", 0) or 0) * 1000))))
        for code, pill in self.chips.items():
            n = ov.get("reason_counts", {}).get(code, 0)
            pill.setText(f"{REASON_LABEL[code]} {n}")
        # table
        cands = payload.get("candidates", [])
        self.table.setRowCount(len(cands))
        for r, c in enumerate(cands):
            self._fill_row(r, c)
        self.table.resizeRowsToContents()
        self.footer.setText(
            f"审计 {payload.get('audit_id', '—')}  ·  运行 {payload.get('runtime_ms', 0):.1f} ms  ·  "
            f"tokenizer {payload.get('tokenizer', {}).get('mode', '—')}/{payload.get('tokenizer', {}).get('encoding', '—')}  ·  "
            f"排序 {payload.get('method_label', payload.get('method', '—'))}"
        )
        self.status_message.emit(
            f"{payload.get('audit_id', '')} · {ov.get('n_selected', 0)}/{ov.get('n_candidates', 0)} 入选 · "
            f"{ov.get('tokens_used', 0)}/{ov.get('budget', 0)} token"
        )

    def _fill_row(self, row: int, c: dict[str, Any]) -> None:
        selected = bool(c.get("selected"))
        reason = c.get("reason", "")
        comp = c.get("components", {}) or {}
        vals = [
            str(c.get("rank", row + 1)),
            "● 入选" if selected else "○ 未入选",
            str(c.get("memory_id", "")),
            " ".join(str(c.get("text", "")).split()),
            f"{float(c.get('score', 0)):.4f}",
            f"{float(comp.get('keyword', 0)):.3f} / {float(comp.get('time', 0)):.3f}",
            str(c.get("token_count", 0)),
            REASON_LABEL.get(reason, reason) if not selected else "—",
        ]
        for col, val in enumerate(vals):
            item = QTableWidgetItem(val)
            if col in (0, 4, 5, 6):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col == 2:
                item.setFont(QFont("Consolas", 9))
            if col == 1:
                item.setForeground(QColor(SUCCESS if selected else MUTED))
            if col == 7 and not selected:
                item.setForeground(QColor(REASON_COLOR.get(reason, MUTED)))
            if col == 3:
                item.setToolTip(str(c.get("text", "")))
            item.setData(Qt.ItemDataRole.UserRole, c)
            self.table.setItem(row, col, item)

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        item = self.table.item(row, 0)
        if item is None:
            return
        c = item.data(Qt.ItemDataRole.UserRole)
        if c:
            self._show_candidate(c)

    def _show_candidate(self, c: dict[str, Any]) -> None:
        comp = c.get("components", {}) or {}
        selected = bool(c.get("selected"))
        reason = c.get("reason", "")
        self.i_id.setText(str(c.get("memory_id", "")))
        self.i_text.setText(str(c.get("text", "")))
        self.inspector_status.setText("入选" if selected else REASON_LABEL.get(reason, reason))
        self.inspector_status.set_kind("success" if selected else {"budget_exceeded": "warning", "single_item_over_budget": "danger", "k_cap": "info", "relevance_insufficient": "neutral"}.get(reason, "neutral"))
        detail = c.get("reason_detail", "")
        if selected:
            detail = f"入选：{detail}" if detail else "入选"
        else:
            detail = f"{REASON_LABEL.get(reason, reason)}：{detail}"
        self.i_reason.setText(detail)
        k = float(comp.get("keyword", 0) or 0)
        t = float(comp.get("time", 0) or 0)
        self.i_score.setText(f"S = {float(c.get('score', 0)):.4f}      K = {k:.4f}      T = {t:.4f}")
        self.bar_k.setValue(int(k * 1000))
        self.bar_t.setValue(int(t * 1000))
        self.i_kv["排名"].set_value(str(c.get("rank", "—")))
        self.i_kv["综合得分"].set_value(f"{float(c.get('score', 0)):.6f}")
        self.i_kv["Token 数"].set_value(str(c.get("token_count", "—")))
        self.i_kv["累计 Token"].set_value(str(c.get("cumulative_tokens", 0) or "—"))
        matched = comp.get("matched_keywords", []) or []
        self.i_kv["关键词匹配"].set_value("、".join(matched) if matched else "—")
        age = comp.get("age_days")
        self.i_kv["时间年龄"].set_value("—" if age is None else f"{float(age):.2f} 天")
        self.i_kv["创建时间"].set_value(str(c.get("created_at") or "—"))
        label = c.get("silver_label")
        self.i_kv["银标准标签"].set_value("—" if label is None else f"{label}（{c.get('label_reason', 'silver')}）" if c.get("label_reason") else str(label))
        self.i_kv["来源 ID"].set_value(", ".join(c.get("source_ids", []) or []) or "—")
        self.i_kv["数据警告"].set_value(str(comp.get("time_anomaly") or "无"))
        dp = self._payload.get("dp_reference") if self._payload else None
        if dp and dp.get("same_constraints"):
            s = dp["same_constraints"]
            self.i_dp.setText(
                f"贪心 {s.get('greedy_score', 0):.4f}  ·  DP {s.get('dp_score', 0):.4f}  ·  "
                f"差距 {s.get('gap_rel', 0) * 100:.2f}%  ·  Jaccard {s.get('jaccard', 0):.2f}\n"
                "DP 只优化当前评分，不代表真实相关性最优。"
            )
        else:
            self.i_dp.setText("本次审计未包含 DP 参照。")

    def _copy_id(self) -> None:
        c = self._current_candidate()
        if c:
            QGuiApplication.clipboard().setText(str(c.get("memory_id", "")))
            self.status_message.emit("已复制记忆 ID")
            self.copy_btn.setText("已复制")
            from PySide6.QtCore import QTimer

            QTimer.singleShot(1200, lambda: self.copy_btn.setText("复制 ID"))

    def _current_candidate(self) -> dict[str, Any] | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _export(self, kind: str) -> None:
        if not self._payload:
            return
        suffix = "md" if kind == "md" else "html"
        filt = "Markdown (*.md)" if kind == "md" else "HTML (*.html)"
        name = f"audit_{self._payload.get('audit_id', 'report')}.{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, "导出审计报告", name, filt)
        if not path:
            return
        text = self._payload.get("report_markdown" if kind == "md" else "report_html", "")
        try:
            from pathlib import Path

            Path(path).write_text(text, encoding="utf-8")
            self.status_message.emit(f"已导出：{path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def open_files(self, dialog_path: str, memory_path: str) -> None:
        """Run a custom audit from two local JSON files."""
        import json
        from pathlib import Path

        try:
            dialog = json.loads(Path(dialog_path).read_text(encoding="utf-8"))
            memory = json.loads(Path(memory_path).read_text(encoding="utf-8"))
            payload = backend.run_custom_audit(
                dialog,
                memory,
                budget=int(self.budget.value()),
                top_k=int(self.topk.value()),
                alpha=float(self.alpha.value()),
                half_life=float(self.half_life.value()),
            )
        except Exception as exc:
            QMessageBox.warning(self, "自定义审计失败", f"{type(exc).__name__}: {exc}")
            return
        self.show_custom(payload)

    def focus_search(self) -> None:
        self.search.setFocus()
        self.search.selectAll()
