"""JARVIS (Blue) and Ultron (Red) futuristic desktop themes for ASTER AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ThemePalette:
    key: str
    display_name: str
    bg_root: str
    bg_panel: str
    bg_panel_alt: str
    bg_card: str
    bg_input: str
    bg_user_msg: str
    bg_assistant_msg: str
    border: str
    border_strong: str
    accent: str
    accent_bright: str
    accent_dim: str
    accent_soft: str
    accent_rgb: tuple[int, int, int]
    accent2_rgb: tuple[int, int, int]
    text_primary: str
    text_secondary: str
    text_muted: str
    ok: str
    warn: str
    danger: str
    code_bg: str


THEMES: Dict[str, ThemePalette] = {
    "jarvis": ThemePalette(
        key="jarvis",
        display_name="JARVIS",
        bg_root="#050A12",
        bg_panel="#08111E",
        bg_panel_alt="#0A1626",
        bg_card="#0D1C30",
        bg_input="#091524",
        bg_user_msg="#0F2944",
        bg_assistant_msg="#0A1829",
        border="#173554",
        border_strong="#00B4D8",
        accent="#00D4FF",
        accent_bright="#7AEBFF",
        accent_dim="#0077B6",
        accent_soft="rgba(0, 212, 255, 0.14)",
        accent_rgb=(0, 212, 255),
        accent2_rgb=(0, 119, 255),
        text_primary="#E6F4FF",
        text_secondary="#9EC5E0",
        text_muted="#5C7F9C",
        ok="#2EF2A5",
        warn="#FFB703",
        danger="#FF4D6D",
        code_bg="#03070D",
    ),
    "ultron": ThemePalette(
        key="ultron",
        display_name="ULTRON",
        bg_root="#0E0507",
        bg_panel="#17090D",
        bg_panel_alt="#1E0C12",
        bg_card="#250F16",
        bg_input="#16080C",
        bg_user_msg="#36111B",
        bg_assistant_msg="#1C0A10",
        border="#4D1A28",
        border_strong="#FF2E4D",
        accent="#FF2E4D",
        accent_bright="#FF758F",
        accent_dim="#A4133C",
        accent_soft="rgba(255, 46, 77, 0.16)",
        accent_rgb=(255, 46, 77),
        accent2_rgb=(255, 115, 64),
        text_primary="#FFF0F3",
        text_secondary="#E0B0BA",
        text_muted="#96616E",
        ok="#43E9A5",
        warn="#FFAD33",
        danger="#FF1E42",
        code_bg="#090305",
    ),
}


def get_theme(name: str) -> ThemePalette:
    return THEMES.get((name or "jarvis").lower(), THEMES["jarvis"])


def build_stylesheet(t: ThemePalette) -> str:
    """Return full Qt Style Sheet for the selected theme."""
    return f"""
    QMainWindow, QDialog {{
        background-color: {t.bg_root};
        color: {t.text_primary};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}
    QWidget {{
        color: {t.text_primary};
        font-family: "Segoe UI", "Inter", sans-serif;
    }}
    QFrame#HeaderBar {{
        background-color: {t.bg_panel};
        border-bottom: 1px solid {t.border};
    }}
    QFrame#SidePanel {{
        background-color: {t.bg_panel};
        border-right: 1px solid {t.border};
    }}
    QFrame#InspectorPanel {{
        background-color: {t.bg_panel};
        border-left: 1px solid {t.border};
    }}
    QFrame#Card {{
        background-color: {t.bg_card};
        border: 1px solid {t.border};
        border-radius: 10px;
    }}
    QFrame#InputDock {{
        background-color: {t.bg_panel_alt};
        border: 1px solid {t.border};
        border-radius: 12px;
    }}
    QFrame#UserBubble {{
        background-color: {t.bg_user_msg};
        border: 1px solid {t.accent_dim};
        border-radius: 12px;
    }}
    QFrame#AssistantBubble {{
        background-color: {t.bg_assistant_msg};
        border: 1px solid {t.border};
        border-radius: 12px;
    }}
    QFrame#ToolBubble {{
        background-color: {t.bg_card};
        border: 1px dashed {t.accent_dim};
        border-radius: 10px;
    }}
    QLabel#LogoTitle {{
        color: {t.accent_bright};
        font-size: 17px;
        font-weight: 700;
        letter-spacing: 3px;
    }}
    QLabel#SectionTitle {{
        color: {t.accent};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.6px;
    }}
    QLabel#Muted {{
        color: {t.text_muted};
        font-size: 11px;
    }}
    QLabel#Badge {{
        background-color: {t.bg_card};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 3px 9px;
        font-size: 11px;
        color: {t.text_secondary};
    }}
    QLabel#ActiveModelBadge {{
        background-color: {t.bg_card};
        border: 1px solid {t.accent_dim};
        border-radius: 11px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 600;
        color: {t.accent_bright};
    }}
    QPushButton {{
        background-color: {t.bg_card};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 8px;
        padding: 6px 12px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        border-color: {t.accent};
        background-color: {t.bg_panel_alt};
    }}
    QPushButton:pressed {{
        background-color: {t.accent_dim};
        color: #FFFFFF;
    }}
    QPushButton:disabled {{
        color: {t.text_muted};
        border-color: {t.border};
        background-color: {t.bg_panel};
    }}
    QPushButton#PrimaryBtn {{
        background-color: {t.accent_dim};
        border: 1px solid {t.accent};
        color: #FFFFFF;
        font-weight: 600;
        padding: 7px 16px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {t.accent};
        color: {t.bg_root};
    }}
    QPushButton#DangerBtn {{
        background-color: #3A0D18;
        border: 1px solid {t.danger};
        color: #FFD6DE;
        font-weight: 600;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {t.danger};
        color: #FFFFFF;
    }}
    QPushButton#IconBtn {{
        padding: 5px 9px;
        font-size: 12px;
        border-radius: 8px;
    }}
    QPushButton#ThemeBtn {{
        background-color: {t.bg_card};
        border: 1px solid {t.accent};
        color: {t.accent_bright};
        font-weight: 700;
        letter-spacing: 1px;
        padding: 5px 12px;
    }}
    QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {t.bg_input};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 7px;
        padding: 6px 8px;
        selection-background-color: {t.accent_dim};
    }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
        border-color: {t.accent};
    }}
    QPlainTextEdit#ChatInput {{
        background-color: transparent;
        border: none;
        padding: 4px;
        font-size: 13px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t.bg_panel_alt};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        selection-background-color: {t.accent_dim};
    }}
    QListWidget {{
        background-color: transparent;
        border: none;
        outline: none;
    }}
    QListWidget::item {{
        padding: 8px 10px;
        margin: 2px 0;
        border-radius: 8px;
        color: {t.text_secondary};
        border: 1px solid transparent;
    }}
    QListWidget::item:hover {{
        background-color: {t.bg_panel_alt};
        color: {t.text_primary};
    }}
    QListWidget::item:selected {{
        background-color: {t.bg_card};
        color: {t.accent_bright};
        border: 1px solid {t.accent_dim};
    }}
    QProgressBar {{
        background-color: {t.bg_input};
        border: 1px solid {t.border};
        border-radius: 4px;
        height: 8px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {t.accent};
        border-radius: 3px;
    }}
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: {t.border};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t.accent_dim};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 6px;
        margin: 0;
    }}
    QScrollBar::handle:horizontal {{
        background: {t.border};
        border-radius: 3px;
        min-width: 24px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QTabWidget::pane {{
        border: 1px solid {t.border};
        border-radius: 8px;
        background-color: {t.bg_panel};
    }}
    QTabBar::tab {{
        background-color: {t.bg_panel_alt};
        color: {t.text_secondary};
        padding: 7px 14px;
        border: 1px solid {t.border};
        border-bottom: none;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
        margin-right: 4px;
    }}
    QTabBar::tab:selected {{
        background-color: {t.bg_card};
        color: {t.accent_bright};
        border-color: {t.accent_dim};
    }}
    QCheckBox {{
        spacing: 7px;
        color: {t.text_secondary};
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 4px;
        border: 1px solid {t.border_strong};
        background-color: {t.bg_input};
    }}
    QCheckBox::indicator:checked {{
        background-color: {t.accent};
        border-color: {t.accent_bright};
    }}
    QTableWidget {{
        background-color: {t.bg_input};
        border: 1px solid {t.border};
        gridline-color: {t.border};
        border-radius: 6px;
    }}
    QHeaderView::section {{
        background-color: {t.bg_card};
        color: {t.accent};
        padding: 5px;
        border: none;
        border-bottom: 1px solid {t.border};
        font-weight: 600;
    }}
    """
