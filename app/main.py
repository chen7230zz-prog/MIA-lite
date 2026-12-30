"""MemAudit-Lite desktop application entry point.

The window uses standard Qt chrome (menu bar, toolbar, tab pages, status bar)
in the style of a research prototype rather than a product dashboard.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QFont, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStyle,
    QTabWidget,
    QToolBar,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import backend
    from app.dispatch import run_ai_command
    from app.help import CONTACT_EMAIL, HelpDialog
    from app.theme import apply_theme
    from app.views.ablation import AblationView
    from app.views.ai import AIView
    from app.views.audit import AuditView
    from app.views.compare import CompareView
    from app.views.data import DataView
    from app.views.realtime import RealtimeView
    from app.views.reports import ReportsView
else:
    from . import backend
    from .dispatch import run_ai_command
    from .help import CONTACT_EMAIL, HelpDialog
    from .theme import apply_theme
    from .views.ablation import AblationView
    from .views.ai import AIView
    from .views.audit import AuditView
    from .views.compare import CompareView
    from .views.data import DataView
    from .views.realtime import RealtimeView
    from .views.reports import ReportsView

APP_NAME = "MemAudit-Lite"
APP_VERSION = "1.2.0"

PAGES = [
    ("audit", "审计", "audit", "", "逐条查看候选记忆的评分、Token 与淘汰原因"),
    ("realtime", "实时审计", "realtime", "", "流式批量审计，实时指标与趋势图，可随时暂停/继续/停止"),
    ("compare", "方法比较", "compare", "", "统一基准下的排序、预算与统计检验"),
    ("ablation", "参数与成本", "ablation", "", "参数敏感性、运行成本与 Token 口径"),
    ("data", "数据与标注", "data", "", "数据集构成、银标准标签与查询浏览"),
    ("reports", "文档与结果", "reports", "", "报告、数据文件与复现检查"),
    ("ai", "AI 联动", "ai", "", "识别当前桌面 AI，并用中文指令实时操作程序"),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — 对话记忆筛选审计工具")
        self.resize(1320, 840)
        self.setMinimumSize(1060, 680)
        self.setWindowIcon(self._app_icon())
        self._views: dict[str, object] = {}
        self._actions: dict[str, QAction] = {}
        self._build_menu()
        self._build_toolbar()
        self._build_ui()
        self._build_status()
        self._switch("audit")
        self._restore_state()

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _app_icon() -> QIcon:
        return QApplication.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)

    def _build_menu(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("文件")
        a_open = QAction("打开审计输入（dialog.json 与 memory.json）…", self)
        a_open.setShortcut(QKeySequence("Ctrl+O"))
        a_open.triggered.connect(self.open_custom)
        m_file.addAction(a_open)
        m_file.addSeparator()
        a_export = QAction("导出当前审计报告…", self)
        a_export.setShortcut(QKeySequence("Ctrl+E"))
        a_export.triggered.connect(self.export_current)
        m_file.addAction(a_export)
        m_file.addSeparator()
        a_quit = QAction("退出", self)
        a_quit.setShortcut(QKeySequence("Ctrl+Q"))
        a_quit.triggered.connect(self.close)
        m_file.addAction(a_quit)

        m_view = mb.addMenu("视图")
        for i, (key, label, _icon, _sec, _sub) in enumerate(PAGES):
            act = QAction(label, self)
            act.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            act.triggered.connect(lambda checked=False, k=key: self._switch(k))
            m_view.addAction(act)
            self._actions[key] = act

        m_help = mb.addMenu("帮助")
        a_help = QAction("使用说明与联系方式…", self)
        a_help.setShortcut(QKeySequence("F1"))
        a_help.triggered.connect(self.show_help)
        m_help.addAction(a_help)
        m_help.addSeparator()
        a_readme = QAction("打开 README", self)
        a_readme.triggered.connect(lambda: self._open_path(backend.ROOT / "README.md"))
        m_help.addAction(a_readme)
        a_index = QAction("打开文件说明", self)
        a_index.triggered.connect(lambda: self._open_path(backend.ROOT / "FILE_INDEX.md"))
        m_help.addAction(a_index)
        m_help.addSeparator()
        a_about = QAction("关于 MemAudit-Lite", self)
        a_about.triggered.connect(self.show_about)
        m_help.addAction(a_about)

        self._open_action = a_open
        self._export_action = a_export

    def _build_toolbar(self) -> None:
        tb = QToolBar("主工具栏", self)
        tb.setObjectName("MainToolBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        tb.addAction(self._open_action)
        tb.addAction(self._export_action)
        self.addToolBar(tb)

    def _build_ui(self) -> None:
        tabs = QTabWidget()
        tabs.setDocumentMode(False)
        tabs.setTabPosition(QTabWidget.TabPosition.North)
        tabs.setUsesScrollButtons(False)
        self._views["audit"] = AuditView()
        self._views["realtime"] = RealtimeView()
        self._views["compare"] = CompareView()
        self._views["ablation"] = AblationView()
        self._views["data"] = DataView()
        self._views["reports"] = ReportsView()
        self._views["ai"] = AIView()
        for key, label, _icon, _sec, _sub in PAGES:
            tabs.addTab(self._views[key], label)
        tabs.currentChanged.connect(self._on_tab_changed)
        self.stack = tabs
        self.setCentralWidget(tabs)

        self._views["audit"].status_message.connect(self._status)
        self._views["realtime"].status_message.connect(self._status)
        self._views["realtime"].open_query_requested.connect(self.open_query)
        self._views["reports"].status_message.connect(self._status)
        self._views["data"].open_query_requested.connect(self.open_query)
        self._views["data"].open_document_requested.connect(self._open_path)
        self._views["ai"].command_submitted.connect(self.run_ai_command)
        self._views["ai"].status_message.connect(self._status)

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.status_left = QLabel("就绪")
        sb.addWidget(self.status_left)
        self.status_right = QLabel("主实验：B=200，K=10，5 折交叉验证；数据快照 2026-12-29")
        sb.addPermanentWidget(self.status_right)

    def _status(self, text: str) -> None:
        self.statusBar().showMessage(text, 8000)
        self.status_left.setText(text if text else "就绪")

    def _on_tab_changed(self, index: int) -> None:
        widget = self.stack.widget(index)
        for key, meta in ((p[0], p) for p in PAGES):
            if self._views.get(key) is widget:
                self.status_right.setText(f"{meta[4]} ｜ 主实验：B=200，K=10，5 折交叉验证")
                break
        self.status_left.setText("就绪")

    def _switch(self, key: str) -> None:
        if key not in self._views:
            return
        self.stack.setCurrentWidget(self._views[key])
        self._on_tab_changed(self.stack.currentIndex())

    def open_query(self, query_id: str) -> None:
        self._switch("audit")
        audit = self._views["audit"]
        audit.set_live_paused(False, apply_pending=False)
        audit.search.clear()
        audit.dataset.setCurrentIndex(0)
        if not audit.query_list.select_query(query_id):
            audit.query_list.set_filter("", "")
            audit.query_list.select_query(query_id)

    def open_custom(self) -> None:
        dpath, _ = QFileDialog.getOpenFileName(self, "选择 dialog.json", str(backend.ROOT / "data" / "samples"), "JSON (*.json)")
        if not dpath:
            return
        mpath, _ = QFileDialog.getOpenFileName(self, "选择 memory.json", str(Path(dpath).parent), "JSON (*.json)")
        if not mpath:
            return
        self._switch("audit")
        self._views["audit"].open_files(dpath, mpath)
        self.statusBar().showMessage(f"已载入自定义输入：{Path(dpath).name} 与 {Path(mpath).name}", 8000)

    def export_current(self) -> None:
        self._switch("audit")
        self._views["audit"]._export("md")

    def run_ai_command(self, text: str) -> None:
        ai = self._views["ai"]
        ai.append_log(f"> {text}")
        log = run_ai_command(self, text)
        for line in log:
            ai.append_log(line)
        self.statusBar().showMessage("AI 指令已执行", 6000)
        return log

    def _open_path(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_absolute():
            p = backend.ROOT / p
        if not p.exists():
            QMessageBox.information(self, "文件不存在", f"未找到：\n{p}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def show_about(self) -> None:
        d = backend.dashboard()
        meta = d.get("meta", {})
        QMessageBox.about(
            self,
            "关于 MemAudit-Lite",
            f"<b>MemAudit-Lite {APP_VERSION}</b><br>"
            "面向对话记忆筛选过程的轻量级可观测工具<br><br>"
            f"数据：{meta.get('n_queries', 0)} 题，{meta.get('n_pairs', 0):,} 候选对，{meta.get('n_methods', 0)} 种方法<br>"
            "运行方式：本地离线桌面程序（PySide6），不启动网络服务。<br><br>"
            f"联系方式：{CONTACT_EMAIL}<br>"
            "主实验标签为证据可追溯的银标准标签；人工双标与可用性被试尚未实施。",
        )

    def show_help(self) -> None:
        dlg = HelpDialog(self)
        dlg.exec()

    def _restore_state(self) -> None:
        s = QSettings("MemAudit-Lite", "MemAudit-Lite")
        geo = s.value("geometry")
        if geo:
            self.restoreGeometry(geo)

    def closeEvent(self, event) -> None:
        s = QSettings("MemAudit-Lite", "MemAudit-Lite")
        s.setValue("geometry", self.saveGeometry())
        realtime = self._views.get("realtime")
        if realtime is not None and hasattr(realtime, "shutdown"):
            realtime.shutdown()
        super().closeEvent(event)


def _capture(window: MainWindow, directory: Path) -> None:
    import time

    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    def pump(ms: int) -> None:
        end = time.monotonic() + ms / 1000.0
        while time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)

    directory.mkdir(parents=True, exist_ok=True)
    # Capture the realtime page mid-run while paused so the live counters,
    # partial table and both charts are visible in one screenshot.
    realtime = window._views["realtime"]
    window._switch("realtime")
    realtime.scope.setCurrentIndex(max(0, realtime.scope.findData("preview")))
    realtime.interval.setValue(80)
    realtime.start()
    for _ in range(120):
        pump(50)
        if realtime.table.rowCount() >= 12 or not realtime.is_active():
            break
    if realtime.is_active():
        realtime.pause()
        pump(500)
    window.grab().save(str(directory / "02_realtime.png"))
    realtime.shutdown()
    pump(250)
    realtime.clear_results()

    mapping = [
        ("audit", "01_audit.png"),
        ("compare", "03_compare.png"),
        ("ablation", "04_ablation_cost.png"),
        ("data", "05_data.png"),
        ("reports", "06_reports.png"),
        ("ai", "07_ai.png"),
    ]
    QTest.qWait(700)
    for key, name in mapping:
        window._switch(key)
        QTest.qWait(500)
        window.grab().save(str(directory / name))
    window._switch("audit")
    QTest.qWait(500)
    audit = window._views["audit"]
    if audit.table.rowCount() > 3:
        audit.table.selectRow(3)
        QTest.qWait(400)
        window.grab().save(str(directory / "01b_audit_rejected.png"))
    audit.table.selectRow(0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--screenshot-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--help", action="store_true")
    args, qt_args = parser.parse_known_args(argv)
    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("MemAudit-Lite")
    app.setFont(QFont("Microsoft YaHei UI", 9))
    apply_theme(app)
    win = MainWindow()
    win.show()
    if args.screenshot_dir:
        _capture(win, Path(args.screenshot_dir))
        app.quit()
        return 0
    if args.smoke:
        from PySide6.QtTest import QTest

        QTest.qWait(500)
        app.quit()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
