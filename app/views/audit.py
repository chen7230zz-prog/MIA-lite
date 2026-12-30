"""Audit view: query list, candidate table, detail pane and live re-computation."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import backend
from ..theme import DANGER, MUTED, SUCCESS, WARN
from ..widgets import KV, Metric, QueryList, divider, muted, section_label

REASON_LABEL = {
    "selected": "入选",
    "relevance_insufficient": "相关性不足",
    "single_item_over_budget": "单条超预算",
    "k_cap": "条数上限",
    "budget_exceeded": "预算不足",
    "data_anomaly": "数据异常",
}
REASON_COLOR = {
    "selected": SUCCESS,
    "relevance_insufficient": MUTED,
    "single_item_over_budget": DANGER,
    "k_cap": "#1f5f9e",
    "budget_exceeded": WARN,
    "data_anomaly": DANGER,
}
METHODS = [
    ("mia_lite", "MemAudit-Lite"),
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
        self._live_paused = False
        self._pending_rerun = False
        self._pending_query: dict[str, Any] | None = None
        self._build()
        self._populate_queries()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        # --- left: query browser
        left = QGroupBox("查询")
        left.setMinimumWidth(256)
        left.setMaximumWidth(310)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 10, 8, 8)
        ll.setSpacing(5)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索 query_id、问题或类型")
        self.search.setClearButtonEnabled(True)
        ll.addWidget(self.search)
        self.dataset = QComboBox()
        for key, label in DATASETS:
            self.dataset.addItem(label, key)
        ll.addWidget(self.dataset)
        self.query_list = QueryList()
        self.query_list.setMinimumHeight(200)
        ll.addWidget(self.query_list, 1)
        self.query_count = muted("0 题", True)
        ll.addWidget(self.query_count)
        splitter.addWidget(left)

        # --- centre: question, controls, summary, table
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(8, 0, 8, 0)
        cl.setSpacing(6)

        self.question = QLabel("选择左侧查询")
        self.question.setObjectName("Question")
        self.question.setWordWrap(True)
        self.question.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cl.addWidget(self.question)

        meta = QHBoxLayout()
        meta.setSpacing(14)
        self.ds_pill = QLabel("数据集：—")
        self.type_label = QLabel("")
        self.qid_label = QLabel("")
        self.qid_label.setObjectName("MonoSmall")
        for w in (self.ds_pill, self.type_label, self.qid_label):
            meta.addWidget(w)
        meta.addStretch(1)
        cl.addLayout(meta)
        self.answer_label = QLabel("")
        self.answer_label.setWordWrap(True)
        self.answer_label.setObjectName("Muted")
        cl.addWidget(self.answer_label)

        params = QGroupBox("审计参数")
        bl = QGridLayout(params)
        bl.setContentsMargins(8, 10, 8, 8)
        bl.setHorizontalSpacing(6)
        bl.setVerticalSpacing(4)
        self.method = QComboBox()
        for code, label in METHODS:
            self.method.addItem(label, code)
        self.method.setMinimumWidth(118)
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
        bl.addWidget(self._ctl_label("方法"), 0, 0)
        bl.addWidget(self.method, 0, 1)
        bl.addWidget(self._ctl_label("预算 B"), 0, 2)
        bl.addWidget(self.budget, 0, 3)
        bl.addWidget(self._ctl_label("条数 K"), 0, 4)
        bl.addWidget(self.topk, 0, 5)
        bl.addWidget(self._ctl_label("α"), 1, 0)
        bl.addWidget(self.alpha, 1, 1)
        bl.addWidget(self._ctl_label("半衰期 H"), 1, 2)
        bl.addWidget(self.half_life, 1, 3)
        self.live_pause_btn = QPushButton("暂停实时重算")
        self.live_pause_btn.setToolTip("暂停后，调整参数或切换查询不会立即重算；点击“继续实时重算”应用挂起的更改。")
        bl.addWidget(self.live_pause_btn, 1, 4, 1, 2)
        bl.setColumnStretch(6, 1)
        cl.addWidget(params)

        summary = QGroupBox("筛选结果")
        sl = QVBoxLayout(summary)
        sl.setContentsMargins(8, 10, 8, 8)
        sl.setSpacing(5)
        srow = QGridLayout()
        srow.setHorizontalSpacing(18)
        srow.setVerticalSpacing(3)
        self.m_selected = Metric("入选/候选", "—")
        self.m_tokens = Metric("Token", "—")
        self.m_util = Metric("预算利用率", "—")
        self.m_dp = Metric("DP 差距", "—")
        srow.addWidget(self.m_selected, 0, 0)
        srow.addWidget(self.m_util, 0, 1)
        srow.addWidget(self.m_tokens, 1, 0)
        srow.addWidget(self.m_dp, 1, 1)
        srow.setColumnStretch(2, 1)
        sl.addLayout(srow)
        self.reason_summary = QLabel("—")
        self.reason_summary.setObjectName("Muted")
        self.reason_summary.setWordWrap(True)
        sl.addWidget(self.reason_summary)
        cl.addWidget(summary)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["序号", "状态", "记忆 ID", "文本摘要", "综合得分", "K / T", "Token", "淘汰原因"])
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
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for col, w in [(0, 44), (1, 56), (2, 150), (4, 68), (5, 88), (6, 52), (7, 96)]:
            self.table.setColumnWidth(col, w)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        cl.addWidget(self.table, 1)
        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        self.footer = muted("", True)
        self.footer.setObjectName("MonoSmall")
        self.footer.setWordWrap(True)
        bottom.addWidget(self.footer, 1)
        self.export_md = QPushButton("导出 Markdown")
        self.export_html = QPushButton("导出 HTML")
        bottom.addWidget(self.export_md, 0, Qt.AlignmentFlag.AlignTop)
        bottom.addWidget(self.export_html, 0, Qt.AlignmentFlag.AlignTop)
        cl.addLayout(bottom)
        splitter.addWidget(center)

        # --- right: candidate detail
        right = QGroupBox("候选详情")
        right.setMinimumWidth(310)
        right.setMaximumWidth(400)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 10, 8, 8)
        rl.setSpacing(5)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector = QWidget()
        il = QVBoxLayout(self.inspector)
        il.setContentsMargins(2, 0, 6, 2)
        il.setSpacing(5)
        header = QHBoxLayout()
        self.inspector_status = QLabel("未选择")
        self.inspector_status.setStyleSheet("font-weight: 600;")
        header.addWidget(self.inspector_status)
        header.addStretch(1)
        self.copy_btn = QPushButton("复制 ID")
        self.copy_btn.setProperty("flat", True)
        self.copy_btn.clicked.connect(self._copy_id)
        header.addWidget(self.copy_btn)
        il.addLayout(header)
        self.i_id = QLabel("—")
        self.i_id.setObjectName("Mono")
        self.i_id.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        il.addWidget(self.i_id)
        self.i_text = QLabel("点击候选查看文本、评分依据与淘汰理由。")
        self.i_text.setWordWrap(True)
        self.i_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.i_text.setStyleSheet("font-size: 12px; color: #333333;")
        il.addWidget(self.i_text)
        self.i_reason = QLabel("—")
        self.i_reason.setWordWrap(True)
        self.i_reason.setStyleSheet("color: #333333; font-size: 12px; padding: 2px 0;")
        il.addWidget(self.i_reason)
        il.addWidget(divider())
        il.addWidget(section_label("评分构成"))
        self.i_score = QLabel("—")
        self.i_score.setObjectName("Mono")
        il.addWidget(self.i_score)
        for attr, lab in ((("bar_k"), "K"), (("bar_t"), "T")):
            row = QHBoxLayout()
            row.setSpacing(6)
            tag = QLabel(lab)
            tag.setFixedWidth(12)
            row.addWidget(tag)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(9)
            row.addWidget(bar, 1)
            setattr(self, attr, bar)
            il.addLayout(row)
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
        scroll.setWidget(self.inspector)
        rl.addWidget(scroll, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([280, 720, 350])

        # signals
        self.search.textChanged.connect(self._filter)
        self.dataset.currentIndexChanged.connect(self._filter)
        self.query_list.query_changed.connect(self._on_query_changed)
        for w in (self.method, self.budget, self.topk, self.alpha, self.half_life):
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._on_control_changed)
            else:
                w.valueChanged.connect(self._on_control_changed)
        self.method.currentIndexChanged.connect(self._sync_controls)
        self.live_pause_btn.clicked.connect(self.toggle_live_pause)
        self.export_md.clicked.connect(lambda: self._export("md"))
        self.export_html.clicked.connect(lambda: self._export("html"))

    @staticmethod
    def _ctl_label(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("Muted")
        return lab

    def _populate_queries(self) -> None:
        self.query_list.set_queries(self._queries)
        if self.query_list.count():
            self.query_list.setCurrentRow(0)
            self.load_query(self.query_list.current_query() or {})
        self.query_count.setText(f"共 {len(self._queries)} 题")

    # -------------------------------------------------------------- actions
    def _filter(self) -> None:
        self.query_list.set_filter(self.search.text(), self.dataset.currentData() or "")

    def _sync_controls(self) -> None:
        code = self.method.currentData()
        self.alpha.setEnabled(code == "mia_lite")
        self.half_life.setEnabled(code in {"mia_lite", "recency"})
        tip = "MemAudit-Lite 使用 α、H" if code == "mia_lite" else ("Recency 使用 H" if code == "recency" else "该方法不使用 α / H")
        self.alpha.setToolTip(tip)
        self.half_life.setToolTip(tip)

    def _on_control_changed(self, *_args) -> None:
        if self._live_paused:
            self._pending_rerun = True
            self.status_message.emit("实时重算已暂停；参数更改已挂起，点击“继续实时重算”后应用。")
            return
        self._rerun()

    def _on_query_changed(self, query: dict[str, Any]) -> None:
        if self._live_paused:
            self._pending_query = dict(query or {})
            self._pending_rerun = True
            qid = (query or {}).get("query_id", "")
            self.status_message.emit(f"实时重算已暂停；已记录查询 {qid}，点击“继续实时重算”后载入。")
            return
        self._pending_query = None
        self.load_query(query)

    def _rerun(self, *_args) -> None:
        if self._live_paused:
            self._pending_rerun = True
            return
        if self._custom:
            return
        if self._current_query:
            self.load_query(self._current_query, keep_selection=False)

    def _update_live_button(self) -> None:
        self.live_pause_btn.setText("继续实时重算" if self._live_paused else "暂停实时重算")

    def toggle_live_pause(self) -> None:
        self.set_live_paused(not self._live_paused)

    def set_live_paused(self, paused: bool, *, apply_pending: bool = True) -> None:
        """Pause or resume the instant re-computation of the audit page."""
        paused = bool(paused)
        if paused == self._live_paused:
            return
        self._live_paused = paused
        self._update_live_button()
        if paused:
            self.status_message.emit("实时重算已暂停；调整参数或切换查询将挂起，点击“继续实时重算”后应用。")
            return
        pending_query = self._pending_query
        pending_rerun = self._pending_rerun
        self._pending_query = None
        self._pending_rerun = False
        if apply_pending and pending_query:
            self._pending_query = None
            self.load_query(pending_query, keep_selection=False)
        elif apply_pending and pending_rerun and self._current_query:
            self.load_query(self._current_query, keep_selection=False)
        self.status_message.emit("实时重算已恢复。")

    def load_query(self, query: dict[str, Any], *, keep_selection: bool = False) -> None:
        if not query or not query.get("query_id"):
            return
        if self._live_paused:
            self._pending_query = dict(query)
            self._pending_rerun = True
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
        except Exception as exc:  # noqa: BLE001 - surface backend errors in the UI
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
        self.ds_pill.setText(f"数据集：{ds_label}")
        qtype = str(q.get("question_type") or payload.get("dialog", {}).get("question_type") or "")
        self.type_label.setText(f"类型：{qtype}" if qtype else "")
        self.qid_label.setText(f"查询 ID：{q.get('query_id') or payload.get('dialog', {}).get('query_id') or 'custom'}")
        ans = q.get("answer")
        if ans:
            self.answer_label.setText("答案（银标准）：" + str(ans)[:80])
            self.answer_label.setToolTip(str(ans))
        else:
            self.answer_label.setText("")
        # summary
        self.m_selected.set_value(f"{ov.get('n_selected', 0)} / {ov.get('n_candidates', 0)}", f"K = {ov.get('top_k', 0)}")
        self.m_tokens.set_value(f"{ov.get('tokens_used', 0)} / {ov.get('budget', 0)}", f"剩余 {ov.get('tokens_remaining', 0)}")
        self.m_util.set_value(f"{(ov.get('budget_utilization', 0) or 0) * 100:.1f}%", "")
        gap = ov.get("dp_same_constraints_gap_rel")
        self.m_dp.set_value("—" if gap is None else f"{gap * 100:.2f}%", "同约束（B+K）")
        counts = ov.get("reason_counts", {})
        self.reason_summary.setText(
            "原因计数："
            + "；".join(f"{REASON_LABEL[c]} {counts.get(c, 0)}" for c in ["selected", "relevance_insufficient", "single_item_over_budget", "k_cap", "budget_exceeded", "data_anomaly"])
        )
        # table
        cands = payload.get("candidates", [])
        self.table.setRowCount(len(cands))
        for r, c in enumerate(cands):
            self._fill_row(r, c)
        self.table.resizeRowsToContents()
        self.footer.setText(
            f"审计编号 {payload.get('audit_id', '—')} ｜ 运行时间 {payload.get('runtime_ms', 0):.1f} ms ｜ "
            f"分词 {payload.get('tokenizer', {}).get('mode', '—')}/{payload.get('tokenizer', {}).get('encoding', '—')} ｜ "
            f"排序 {payload.get('method_label', payload.get('method', '—'))}"
        )
        self.status_message.emit(
            f"{payload.get('audit_id', '')}：{ov.get('n_selected', 0)}/{ov.get('n_candidates', 0)} 入选，"
            f"{ov.get('tokens_used', 0)}/{ov.get('budget', 0)} token"
        )

    def _fill_row(self, row: int, c: dict[str, Any]) -> None:
        selected = bool(c.get("selected"))
        reason = c.get("reason", "")
        comp = c.get("components", {}) or {}
        vals = [
            str(c.get("rank", row + 1)),
            "入选" if selected else "未入选",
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
        color = SUCCESS if selected else REASON_COLOR.get(reason, MUTED)
        self.inspector_status.setStyleSheet(f"font-weight: 600; color: {color};")
        detail = c.get("reason_detail", "")
        if selected:
            detail = f"入选：{detail}" if detail else "入选"
        else:
            detail = f"{REASON_LABEL.get(reason, reason)}：{detail}"
        self.i_reason.setText(detail)
        k = float(comp.get("keyword", 0) or 0)
        t = float(comp.get("time", 0) or 0)
        self.i_score.setText(f"S = {float(c.get('score', 0)):.4f}    K = {k:.4f}    T = {t:.4f}")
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
                f"贪心 {s.get('greedy_score', 0):.4f}；DP {s.get('dp_score', 0):.4f}；"
                f"差距 {s.get('gap_rel', 0) * 100:.2f}%；Jaccard {s.get('jaccard', 0):.2f}。\n"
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
        except Exception as exc:  # noqa: BLE001 - surface backend errors in the UI
            QMessageBox.warning(self, "导出失败", str(exc))

    def export_snapshot(self, kind: str = "md") -> str | None:
        """Write the current audit to reports/ without opening a file dialog."""
        if not self._payload:
            return None
        suffix = "md" if kind == "md" else "html"
        key = "report_markdown" if kind == "md" else "report_html"
        text = self._payload.get(key, "")
        if not text:
            return None

        out_dir = backend.ROOT / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"assistant_audit_{self._payload.get('audit_id', 'report')}.{suffix}"
        path.write_text(text, encoding="utf-8")
        self.status_message.emit(f"已导出：{path}")
        return str(path)

    def open_files(self, dialog_path: str, memory_path: str) -> None:
        """Run a custom audit from two local JSON files."""
        import json
        from pathlib import Path

        self.set_live_paused(False, apply_pending=False)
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
        except Exception as exc:  # noqa: BLE001 - surface backend errors in the UI
            QMessageBox.warning(self, "自定义审计失败", f"{type(exc).__name__}: {exc}")
            return
        self.show_custom(payload)

    def focus_search(self) -> None:
        self.search.setFocus()
        self.search.selectAll()
