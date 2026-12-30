"""AI 联动 page: detect desktop AI clients and execute live commands."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..theme import MUTED
from ..widgets import muted, section_label
from mia_lite import assistant, desktop_ai


class AIView(QWidget):
    command_submitted = Signal(str)
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()
        self.refresh_detection()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        det_box = QGroupBox("当前桌面 AI 识别")
        dl = QVBoxLayout(det_box)
        dl.setContentsMargins(8, 10, 8, 8)
        dl.setSpacing(4)
        row = QHBoxLayout()
        self.primary_label = QLabel("检测中…")
        self.primary_label.setStyleSheet("font-weight: 600;")
        row.addWidget(self.primary_label, 1)
        self.detect_btn = QPushButton("重新检测")
        self.detect_btn.clicked.connect(self.refresh_detection)
        row.addWidget(self.detect_btn)
        dl.addLayout(row)
        self.detect_log = QPlainTextEdit()
        self.detect_log.setReadOnly(True)
        self.detect_log.setMaximumHeight(110)
        self.detect_log.setStyleSheet("font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11px;")
        dl.addWidget(self.detect_log)
        note = muted("只读取窗口标题、进程名与本机 localhost 端口；不读取聊天内容、Cookie 或凭据，不调用远程网络。")
        note.setWordWrap(True)
        dl.addWidget(note)
        root.addWidget(det_box)

        cmd_box = QGroupBox("实时指令")
        cl = QVBoxLayout(cmd_box)
        cl.setContentsMargins(8, 10, 8, 8)
        cl.setSpacing(4)
        row2 = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setPlaceholderText("例如：用 BM25，预算 300，审计 lme_0001")
        self.command.returnPressed.connect(self._submit)
        row2.addWidget(self.command, 1)
        self.run_btn = QPushButton("执行")
        self.run_btn.clicked.connect(self._submit)
        row2.addWidget(self.run_btn)
        cl.addLayout(row2)
        hint = muted(
            "支持：识别当前桌面 AI、切换页签、选择查询、切换方法、设置 B/K/α/H、开始/暂停/继续/停止实时审计、重新审计、导出 Markdown/HTML。"
        )
        hint.setWordWrap(True)
        cl.addWidget(hint)
        root.addWidget(cmd_box)

        log_box = QGroupBox("执行记录")
        ll = QVBoxLayout(log_box)
        ll.setContentsMargins(8, 10, 8, 8)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet("font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11px;")
        ll.addWidget(self.log)
        root.addWidget(log_box, 1)

    def refresh_detection(self) -> None:
        try:
            result = desktop_ai.detect_desktop_ai()
        except Exception as exc:
            self.primary_label.setText("检测失败")
            self.detect_log.setPlainText(f"{type(exc).__name__}: {exc}")
            return
        self.refresh_with(result)

    def refresh_with(self, result: dict) -> None:
        primary = result.get("primary")
        if primary:
            self.primary_label.setText(f"当前桌面 AI：{primary['name']}（{primary['process']}，PID {primary['pid']}）")
        else:
            self.primary_label.setText("当前桌面未检测到常见 AI 客户端窗口")
        self.detect_log.setPlainText(desktop_ai.summary_text(result))

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _submit(self) -> None:
        text = self.command.text().strip()
        if not text:
            return
        self.command.clear()
        self.command_submitted.emit(text)
