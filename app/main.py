"""MIA-lite desktop application entry point.

Run from source:
    python app/main.py
Frozen executable:
    MIA-lite.exe
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import backend
    from app.icons import icon
    from app.theme import ACCENT, BG, BORDER, INK, MUTED, PANEL, SIDEBAR, SIDEBAR_ACTIVE, SIDEBAR_HOVER, SUCCESS, apply_theme
    from app.views.ablation import AblationView
    from app.views.audit import AuditView
    from app.views.compare import CompareView
    from app.views.data import DataView
    from app.views.reports import ReportsView
else:
    from . import backend
    from .icons import icon
    from .theme import ACCENT, BG, BORDER, INK, MUTED, PANEL, SIDEBAR, SIDEBAR_ACTIVE, SIDEBAR_HOVER, SUCCESS, apply_theme
    from .views.ablation import AblationView
    from .views.audit import AuditView
    from .views.compare import CompareView
    from .views.data import DataView
    from .views.reports import ReportsView

APP_NAME = "MIA-lite"
APP_VERSION = "1.1.0"

PAGES = [
    ("audit", "审计工作台", "audit", "工作区", "逐条查看候选记忆的评分、Token 与淘汰原因"),
    ("compare", "方法对照", "compare", "工作区", "统一基准下的排序、预算与统计检验"),
    ("ablation", "消融与成本", "ablation", "工作区", "参数敏感性、稠密成本与 Token 口径"),
    ("data", "数据与标注", "data", "资料", "数据集构成、银标准标签与查询浏览"),
    ("reports", "报告与交付", "reports", "资料", "研究文档、数据文件与复现校验"),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} · 对话记忆筛选审计")
        self.resize(1480, 940)
        self.setMinimumSize(1120, 720)
        self.setWindowIcon(self._app_icon())
        self._views: dict[str, QWidget] = {}
        self._buttons: dict[str, QPushButton] = {}
        self._build_menu()
        self._build_ui()
        self._build_status()
        self._switch("audit")
        self._restore_state()

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _app_icon() -> QIcon:
        for name in ("mia-lite.png", "mia-lite.ico"):
            p = Path(__file__).resolve().parent / "assets" / name
            if p.exists():
                return QIcon(str(p))
        return QIcon()

    def _build_menu(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("文件")
        a_open = QAction("打开自定义 JSON（dialog.json + memory.json）…", self)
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

        m_help = mb.addMenu("帮助")
        a_readme = QAction("打开 README", self)
        a_readme.triggered.connect(lambda: self._open_path(backend.ROOT / "README.md"))
        m_help.addAction(a_readme)
        a_report = QAction("打开研究过程报告", self)
        a_report.triggered.connect(lambda: self._open_path(backend.resolve("reports/过程报告.pdf")))
        m_help.addAction(a_report)
        a_index = QAction("打开文件地图", self)
        a_index.triggered.connect(lambda: self._open_path(backend.ROOT / "FILE_INDEX.md"))
        m_help.addAction(a_index)
        m_help.addSeparator()
        a_about = QAction("关于 MIA-lite", self)
        a_about.triggered.connect(self.show_about)
        m_help.addAction(a_about)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # sidebar
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(224)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        brand = QWidget()
        bl = QHBoxLayout(brand)
        bl.setContentsMargins(16, 16, 12, 14)
        bl.setSpacing(9)
        logo = QLabel()
        logo.setFixedSize(28, 28)
        p = Path(__file__).resolve().parent / "assets" / "mia-lite.png"
        if p.exists():
            logo.setPixmap(QPixmap(str(p)).scaled(28, 28, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        else:
            logo.setText("M")
            logo.setStyleSheet("background:#2f6fed; color:#fff; border-radius:5px; font-weight:700;")
            logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bl.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        bn = QLabel("MIA-lite")
        bn.setObjectName("BrandName")
        bs = QLabel("memory audit")
        bs.setObjectName("BrandSub")
        names.addWidget(bn)
        names.addWidget(bs)
        bl.addLayout(names)
        bl.addStretch(1)
        sl.addWidget(brand)
        sl.addSpacing(6)

        group = QButtonGroup(self)
        group.setExclusive(True)
        last_sec = None
        for key, label, ic, sec, _sub in PAGES:
            if sec != last_sec:
                lab = QLabel(sec.upper() if sec == "工作区" else sec)
                lab.setObjectName("NavSection")
                lab.setContentsMargins(18, 14, 10, 5)
                sl.addWidget(lab)
                last_sec = sec
            btn = QPushButton(f"  {label}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setIcon(icon(ic, "#c9d1dc", 18))
            btn.setIconSize(QSize(18, 18))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"{label} · {_sub}")
            btn.clicked.connect(lambda checked=False, k=key: self._switch(k))
            group.addButton(btn)
            self._buttons[key] = btn
            sl.addWidget(btn)
        sl.addStretch(1)
        rule = QFrame()
        rule.setObjectName("SidebarRule")
        rule.setFixedHeight(1)
        sl.addWidget(rule)
        foot = QWidget()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(18, 10, 12, 14)
        fl.setSpacing(3)
        st = QLabel("● 本地离线 · 无模型调用")
        st.setStyleSheet(f"color: #9aa4b2; font-size: 11px;")
        fl.addWidget(st)
        ver = QLabel(f"v{APP_VERSION} · 200 题 / 4,000 对")
        ver.setObjectName("SidebarStatus")
        fl.addWidget(ver)
        sl.addWidget(foot)
        outer.addWidget(side)

        # right column
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("Topbar")
        topbar.setFixedHeight(52)
        tl = QHBoxLayout(topbar)
        tl.setContentsMargins(16, 0, 14, 0)
        tl.setSpacing(8)
        self.crumb = QLabel("工作区 / 审计工作台")
        self.crumb.setObjectName("Breadcrumb")
        tl.addWidget(self.crumb)
        tl.addStretch(1)
        snap = QLabel("B=200 · K=10 · 5 折 CV")
        snap.setObjectName("Subtle")
        tl.addWidget(snap)
        tl.addSpacing(8)
        open_btn = QPushButton(" 打开 JSON")
        open_btn.setIcon(icon("open", "#344054", 15))
        open_btn.setToolTip("打开自定义 dialog.json + memory.json 进行离线审计（Ctrl+O）")
        open_btn.clicked.connect(self.open_custom)
        tl.addWidget(open_btn)
        rl.addWidget(topbar)

        self.stack = QStackedWidget()
        self._views["audit"] = AuditView()
        self._views["compare"] = CompareView()
        self._views["ablation"] = AblationView()
        self._views["data"] = DataView()
        self._views["reports"] = ReportsView()
        for key, *_ in PAGES:
            self.stack.addWidget(self._views[key])
        rl.addWidget(self.stack, 1)
        outer.addWidget(right, 1)

        # signals
        self._views["audit"].status_message.connect(self._status)
        self._views["reports"].status_message.connect(self._status)
        self._views["data"].open_query_requested.connect(self.open_query)
        self._views["data"].open_document_requested.connect(self._open_path)

    def _build_status(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.status_left = QLabel("离线模式 · 本地数据")
        sb.addWidget(self.status_left)
        self.status_right = QLabel("")
        sb.addPermanentWidget(self.status_right)
        self._status("就绪")

    def _status(self, text: str) -> None:
        self.statusBar().showMessage(text, 6000)
        self.status_left.setText(text if text else "离线模式 · 本地数据")

    def _switch(self, key: str) -> None:
        if key not in self._views:
            return
        self.stack.setCurrentWidget(self._views[key])
        for k, btn in self._buttons.items():
            btn.setChecked(k == key)
        meta = next((p for p in PAGES if p[0] == key), None)
        if meta:
            self.crumb.setText(f"{meta[3]} / {meta[1]}")
            self.status_right.setText(meta[4])
        self.status_left.setText("离线模式 · 本地数据")

    def open_query(self, query_id: str) -> None:
        self._switch("audit")
        audit = self._views["audit"]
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
        self.statusBar().showMessage(f"已载入自定义输入：{Path(dpath).name} + {Path(mpath).name}", 8000)

    def export_current(self) -> None:
        self._switch("audit")
        self._views["audit"]._export("md")

    def _open_path(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            QMessageBox.information(self, "文件不存在", f"未找到：\n{p}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def show_about(self) -> None:
        d = backend.dashboard()
        meta = d.get("meta", {})
        QMessageBox.about(
            self,
            "关于 MIA-lite",
            f"<b>MIA-lite {APP_VERSION}</b><br>"
            "面向对话记忆筛选过程的轻量级可观测工具<br><br>"
            f"数据：{meta.get('n_queries', 0)} 题 · {meta.get('n_pairs', 0):,} 候选对 · {meta.get('n_methods', 0)} 种方法<br>"
            "运行方式：本地离线，PySide6 原生桌面应用，无 HTTP 服务、无在线模型调用。<br><br>"
            "标签为证据可追溯的银标准标签；人工双标与可用性被试尚未实施；详见过程报告与质量清单。",
        )

    def _restore_state(self) -> None:
        s = QSettings("MIA-lite", "MIA-lite")
        geo = s.value("geometry")
        if geo:
            self.restoreGeometry(geo)

    def closeEvent(self, event) -> None:
        s = QSettings("MIA-lite", "MIA-lite")
        s.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)


def _capture(window: MainWindow, directory: Path) -> None:
    from PySide6.QtTest import QTest

    directory.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("audit", "01_audit.png"),
        ("compare", "02_compare.png"),
        ("ablation", "03_ablation_cost.png"),
        ("data", "04_data.png"),
        ("reports", "05_reports.png"),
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
    app.setOrganizationName("MIA-lite")
    app.setFont(QFont("Segoe UI", 9))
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
