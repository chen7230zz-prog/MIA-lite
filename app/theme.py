"""Visual system for the MIA-lite desktop app.

Restrained desktop-tool palette: dark sidebar, light canvas, one blue accent,
compact type, 1px borders.  No gradients, no decorative hero, no AI branding.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# Palette (single source of truth for widgets/charts)
BG = "#f3f5f7"
PANEL = "#ffffff"
PANEL_ALT = "#f8f9fb"
SIDEBAR = "#1f2328"
SIDEBAR_HOVER = "#2b3037"
SIDEBAR_ACTIVE = "#313741"
INK = "#1b1f24"
MUTED = "#667085"
SUBTLE = "#98a2b3"
BORDER = "#dfe4ea"
BORDER_STRONG = "#c9d1da"
ACCENT = "#2f6fed"
ACCENT_HOVER = "#245bcc"
ACCENT_SOFT = "#eaf1ff"
SUCCESS = "#18794e"
SUCCESS_SOFT = "#e8f5ee"
WARN = "#b54708"
WARN_SOFT = "#fff4e5"
DANGER = "#b42318"
DANGER_SOFT = "#fdecea"
INFO = "#175cd3"

# Chart colours: distinguishable, slightly muted, no neon.
METHOD_COLORS = {
    "mia_lite": "#2f6fed",
    "bm25": "#667085",
    "keyword": "#0891b2",
    "recency": "#b54708",
    "random": "#98a2b3",
    "dense_contriever": "#b45309",
    "dense_bge_m3": "#0f766e",
}

FONT_UI = "Segoe UI"
FONT_CN = "Microsoft YaHei UI"
FONT_MONO = "Consolas"

QSS = f"""
* {{ outline: 0; }}
QMainWindow {{ background: {BG}; }}
QWidget {{ color: {INK}; font-family: "Segoe UI", "Microsoft YaHei UI"; font-size: 13px; }}
QMenuBar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: #eef2f7; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER_STRONG}; padding: 4px; }}
QMenu::item {{ padding: 6px 26px 6px 12px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}

#Sidebar {{ background: {SIDEBAR}; border: none; }}
#BrandName {{ color: #ffffff; font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }}
#BrandSub {{ color: #9aa4b2; font-size: 10px; }}
#NavSection {{ color: #7d8795; font-size: 10px; font-weight: 700; letter-spacing: 1.1px; }}
QPushButton#NavButton {{
    background: transparent; color: #c9d1dc; border: none; text-align: left;
    padding: 8px 12px 8px 14px; margin: 1px 8px; border-radius: 5px; font-size: 13px;
}}
QPushButton#NavButton:hover {{ background: {SIDEBAR_HOVER}; color: #ffffff; }}
QPushButton#NavButton:checked {{ background: {SIDEBAR_ACTIVE}; color: #ffffff; font-weight: 600; }}
QPushButton#NavButton:focus {{ border: 1px solid #4c5663; }}
#SidebarStatus {{ color: #9aa4b2; font-size: 11px; }}
#SidebarRule {{ background: #343a42; max-height: 1px; min-height: 1px; }}

#Topbar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
#Breadcrumb {{ color: {MUTED}; font-size: 12px; }}
#PageTitle {{ color: {INK}; font-size: 16px; font-weight: 700; }}
#Panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
#PanelAlt {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 6px; }}
#SectionLabel {{ color: {MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.9px; }}
#Muted {{ color: {MUTED}; }}
#Subtle {{ color: {SUBTLE}; font-size: 11px; }}
#Mono {{ font-family: "Consolas", "Cascadia Mono", monospace; font-size: 12px; }}
#MonoSmall {{ font-family: "Consolas", "Cascadia Mono", monospace; font-size: 11px; color: {MUTED}; }}
#Question {{ font-size: 16px; font-weight: 650; color: {INK}; }}
#MetricValue {{ font-size: 20px; font-weight: 700; color: {INK}; }}
#MetricLabel {{ color: {MUTED}; font-size: 10px; }}
#Divider {{ background: {BORDER}; max-height: 1px; min-height: 1px; }}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {PANEL}; border: 1px solid {BORDER_STRONG}; border-radius: 4px;
    padding: 4px 7px; min-height: 22px; selection-background-color: {ACCENT}; selection-color: #fff;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER_STRONG}; selection-background-color: {ACCENT_SOFT}; selection-color: {INK}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{ width: 14px; border: none; background: transparent; }}
QPushButton {{
    background: {PANEL}; border: 1px solid {BORDER_STRONG}; border-radius: 4px;
    padding: 5px 12px; color: {INK};
}}
QPushButton:hover {{ background: #f3f6fa; border-color: #b8c2ce; }}
QPushButton:pressed {{ background: #e8edf4; }}
QPushButton[primary="true"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #ffffff; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[flat="true"] {{ border: none; background: transparent; padding: 4px 6px; color: {MUTED}; }}
QPushButton[flat="true"]:hover {{ background: #eef2f7; color: {INK}; }}
QPushButton:disabled {{ color: {SUBTLE}; background: #f5f6f8; border-color: {BORDER}; }}

QTableWidget, QTableView {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 4px;
    gridline-color: #eef1f4; alternate-background-color: #fafbfc;
    selection-background-color: {ACCENT_SOFT}; selection-color: {INK};
    font-size: 12px;
}}
QTableWidget::item, QTableView::item {{ padding: 4px 6px; border: none; }}
QHeaderView::section {{
    background: #f7f8fa; color: #556070; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; font-size: 11px; font-weight: 650;
}}
QTableCornerButton::section {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER}; }}

QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ border-bottom: 1px solid #eef1f4; padding: 0; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; }}
QListWidget::item:hover {{ background: #f5f8fe; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #cfd6df; min-height: 26px; border-radius: 4px; }}
QScrollBar::handle:vertical:hover {{ background: #aeb8c5; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #cfd6df; min-width: 26px; border-radius: 4px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QSplitter::handle {{ background: #e4e8ee; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}

QTabWidget::pane {{ border: none; top: -1px; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; border: none; border-bottom: 2px solid transparent;
    padding: 8px 14px; margin-right: 2px; font-weight: 500;
}}
QTabBar::tab:selected {{ color: {INK}; border-bottom: 2px solid {ACCENT}; font-weight: 650; }}
QTabBar::tab:hover {{ color: {INK}; }}

QProgressBar {{ background: #edf0f4; border: none; border-radius: 3px; height: 5px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; font-size: 11px; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: #1f2328; color: #ffffff; border: none; padding: 5px 8px; font-size: 11px; }}

QDialog {{ background: {BG}; }}
QMessageBox {{ background: {PANEL}; }}
QCheckBox {{ spacing: 6px; }}
"""


def apply_theme(app: QApplication) -> None:
    """Apply Fusion + palette + QSS."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.Base, QColor(PANEL))
    pal.setColor(QPalette.AlternateBase, QColor(PANEL_ALT))
    pal.setColor(QPalette.Text, QColor(INK))
    pal.setColor(QPalette.WindowText, QColor(INK))
    pal.setColor(QPalette.Button, QColor(PANEL))
    pal.setColor(QPalette.ButtonText, QColor(INK))
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor("#1f2328"))
    pal.setColor(QPalette.ToolTipText, QColor("#ffffff"))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def mono_font(size: int = 10, bold: bool = False) -> QFont:
    f = QFont(FONT_MONO, size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f
