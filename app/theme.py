"""Appearance settings for the desktop program.

The interface follows the convention of research software built with Qt: a
light grey window, system font, menu bar and toolbar, tabs, group boxes,
gridded tables and a status bar.  There is no custom sidebar, no large
metric card and no decorative branding.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# Neutral palette.  Values are also imported by the chart widgets.
BG = "#efefef"
PANEL = "#ffffff"
PANEL_ALT = "#f7f7f7"
INK = "#1e1e1e"
MUTED = "#555555"
SUBTLE = "#666666"
BORDER = "#c4c4c4"
BORDER_STRONG = "#9e9e9e"
ACCENT = "#1f5f9e"
ACCENT_HOVER = "#174a7a"
ACCENT_SOFT = "#dce9f5"
SUCCESS = "#1a6b3a"
SUCCESS_SOFT = "#e7f2ea"
WARN = "#8a4b00"
WARN_SOFT = "#fbf0e3"
DANGER = "#9b1c1c"
DANGER_SOFT = "#f8e7e7"
INFO = "#1f5f9e"

# Muted, distinguishable series colours for the figures.
METHOD_COLORS = {
    "mia_lite": "#1f5f9e",
    "bm25": "#555555",
    "keyword": "#2e7d7b",
    "recency": "#8a5a2b",
    "random": "#999999",
    "dense_contriever": "#7a5fa0",
    "dense_bge_m3": "#2f6b3f",
}

FONT_UI = "Microsoft YaHei UI"
FONT_CN = "Microsoft YaHei UI"
FONT_MONO = "Consolas"

QSS = f"""
* {{ outline: 0; }}
QMainWindow {{ background: {BG}; }}
QWidget {{ color: {INK}; font-family: "Microsoft YaHei UI", "SimSun"; font-size: 12px; }}
QMenuBar {{ background: #e9e9e9; border-bottom: 1px solid {BORDER}; padding: 1px 4px; }}
QMenuBar::item {{ padding: 4px 9px; background: transparent; }}
QMenuBar::item:selected {{ background: {ACCENT_SOFT}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER_STRONG}; padding: 2px; }}
QMenu::item {{ padding: 5px 26px 5px 12px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 3px 6px; }}

QToolBar {{ background: #e9e9e9; border: none; border-bottom: 1px solid {BORDER}; spacing: 2px; padding: 2px 4px; }}
QToolBar::separator {{ width: 1px; background: {BORDER}; margin: 3px 5px; }}
QToolButton {{ padding: 3px 9px; border: 1px solid transparent; border-radius: 2px; }}
QToolButton:hover {{ background: #dfe8f1; border: 1px solid #a9bdd0; }}
QToolButton:pressed {{ background: #cddceb; }}

QTabWidget::pane {{ border: 1px solid #a8a8a8; top: -1px; background: {BG}; }}
QTabBar::tab {{ background: #e4e4e4; color: {INK}; border: 1px solid #a8a8a8; border-bottom: none;
    padding: 5px 14px; margin-right: 1px; min-width: 58px; }}
QTabBar::tab:selected {{ background: {PANEL}; font-weight: 600; margin-bottom: -1px; padding-bottom: 6px; }}
QTabBar::tab:hover {{ background: #eef3f8; }}

QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 2px;
    margin-top: 9px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 8px;
    padding: 0 4px; color: {INK}; font-weight: 600; }}

#SectionLabel {{ color: #333333; font-size: 12px; font-weight: 600; }}
#Muted {{ color: {MUTED}; }}
#Subtle {{ color: {SUBTLE}; font-size: 11px; }}
#Mono {{ font-family: "Consolas", "Courier New", monospace; font-size: 12px; }}
#MonoSmall {{ font-family: "Consolas", "Courier New", monospace; font-size: 11px; color: {MUTED}; }}
#Question {{ font-size: 13px; font-weight: 600; color: {INK}; }}
#MetricValue {{ font-size: 13px; font-weight: 600; color: {INK}; }}
#MetricLabel {{ color: {MUTED}; font-size: 11px; }}
#Divider {{ background: {BORDER}; max-height: 1px; min-height: 1px; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {PANEL}; border: 1px solid #9e9e9e; border-radius: 2px;
    padding: 3px 5px; min-height: 20px; selection-background-color: {ACCENT}; selection-color: #ffffff;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER_STRONG};
    selection-background-color: {ACCENT_SOFT}; selection-color: {INK}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 14px; border: none; background: transparent; }}
QPushButton {{
    background: #f2f2f2; border: 1px solid #a8a8a8; border-radius: 2px;
    padding: 4px 12px; color: {INK}; min-height: 20px;
}}
QPushButton:hover {{ background: #e8f0f8; border-color: #8aa6bf; }}
QPushButton:pressed {{ background: #d9e5f0; }}
QPushButton:focus {{ border: 1px solid {ACCENT}; }}
QPushButton[primary="true"] {{ font-weight: 600; }}
QPushButton[flat="true"] {{ border: none; background: transparent; padding: 3px 6px; color: {MUTED}; }}
QPushButton[flat="true"]:hover {{ background: #e8f0f8; color: {INK}; }}
QPushButton:disabled {{ color: #999999; background: #f5f5f5; border-color: #cccccc; }}

QTableWidget, QTableView {{
    background: {PANEL}; border: 1px solid #a8a8a8; border-radius: 0;
    gridline-color: #d4d4d4; alternate-background-color: #f7f7f7;
    selection-background-color: #cfe3f5; selection-color: {INK};
    font-size: 12px;
}}
QTableWidget::item, QTableView::item {{ padding: 3px 5px; border: none; }}
QTableWidget::item:selected, QTableView::item:selected {{ background: #cfe3f5; color: {INK}; }}
QHeaderView::section {{
    background: #e6e6e6; color: {INK}; border: none; border-right: 1px solid #c4c4c4;
    border-bottom: 1px solid #a8a8a8; padding: 4px 6px; font-size: 12px; font-weight: 600;
}}
QTableCornerButton::section {{ background: #e6e6e6; border: none; border-bottom: 1px solid #a8a8a8; }}

QListWidget {{ background: {PANEL}; border: 1px solid #a8a8a8; outline: 0; }}
QListWidget::item {{ padding: 3px 4px; border-bottom: 1px solid #e2e2e2; }}
QListWidget::item:selected {{ background: #cfe3f5; color: {INK}; }}
QListWidget::item:hover {{ background: #eef4fa; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: #f0f0f0; width: 13px; margin: 0; border-left: 1px solid #dcdcdc; }}
QScrollBar::handle:vertical {{ background: #c2c2c2; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #9e9e9e; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: #f0f0f0; height: 13px; margin: 0; border-top: 1px solid #dcdcdc; }}
QScrollBar::handle:horizontal {{ background: #c2c2c2; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: #9e9e9e; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QSplitter::handle {{ background: #d6d6d6; }}
QSplitter::handle:horizontal {{ width: 3px; }}
QSplitter::handle:vertical {{ height: 3px; }}

QProgressBar {{ background: #e8e8e8; border: 1px solid #b8b8b8; border-radius: 0;
    height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; }}

QStatusBar {{ background: #e9e9e9; border-top: 1px solid {BORDER}; color: {MUTED}; font-size: 11px; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: #ffffe1; color: #000000; border: 1px solid #767676; padding: 3px 5px; font-size: 11px; }}
QDialog {{ background: {BG}; }}
QMessageBox {{ background: {BG}; }}
QCheckBox {{ spacing: 6px; }}
QTextBrowser {{ background: {PANEL}; border: 1px solid #a8a8a8; }}
"""


def apply_theme(app: QApplication) -> None:
    """Use the Fusion style with a light palette and the plain QSS above."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.Base, QColor(PANEL))
    pal.setColor(QPalette.AlternateBase, QColor(PANEL_ALT))
    pal.setColor(QPalette.Text, QColor(INK))
    pal.setColor(QPalette.WindowText, QColor(INK))
    pal.setColor(QPalette.Button, QColor("#f0f0f0"))
    pal.setColor(QPalette.ButtonText, QColor(INK))
    pal.setColor(QPalette.Highlight, QColor("#cfe3f5"))
    pal.setColor(QPalette.HighlightedText, QColor(INK))
    pal.setColor(QPalette.ToolTipBase, QColor("#ffffe1"))
    pal.setColor(QPalette.ToolTipText, QColor("#000000"))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def mono_font(size: int = 10, bold: bool = False) -> QFont:
    f = QFont(FONT_MONO, size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f
