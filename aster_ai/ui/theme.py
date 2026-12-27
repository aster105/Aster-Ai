"""Central semantic palettes and shared Qt styling for ASTER AI."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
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
    warn_bg: str
    warn_text: str
    danger_bg: str
    danger_text: str
    text_on_accent: str
    danger_rgb: tuple[int, int, int]
    warn_rgb: tuple[int, int, int]
    code_bg: str


THEMES: Dict[str, ThemePalette] = {
    "aster": ThemePalette(
        key="aster", display_name="ASTER",
        bg_root="#080613", bg_panel="#100D24", bg_panel_alt="#171331",
        bg_card="#1D1940", bg_input="#100E25", bg_user_msg="#29214F",
        bg_assistant_msg="#15122B", border="#332A5B", border_strong="#755BD0",
        accent="#A78BFA", accent_bright="#DCCBFF", accent_dim="#6447B4",
        accent_soft="rgba(167, 139, 250, 0.16)", accent_rgb=(167, 139, 250), accent2_rgb=(66, 190, 255),
        text_primary="#F6F2FF", text_secondary="#C4BCE2", text_muted="#837A9E",
        ok="#63E6AD", warn="#FFD166", danger="#FF6685", warn_bg="#392A0C",
        warn_text="#FFE5A8", danger_bg="#3C1021", danger_text="#FFD8E0",
        text_on_accent="#FFFFFF", danger_rgb=(255, 102, 133), warn_rgb=(255, 209, 102), code_bg="#06040D",
    ),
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
        warn_bg="#352706",
        warn_text="#FFE7A6",
        danger_bg="#3A0D18",
        danger_text="#FFD6DE",
        text_on_accent="#FFFFFF",
        danger_rgb=(255, 77, 109),
        warn_rgb=(255, 183, 3),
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
        warn_bg="#382208",
        warn_text="#FFE0B0",
        danger_bg="#3A0D18",
        danger_text="#FFD6DE",
        text_on_accent="#FFFFFF",
        danger_rgb=(255, 30, 66),
        warn_rgb=(255, 173, 51),
        code_bg="#090305",
    ),
    "matrix": ThemePalette(
        key="matrix", display_name="MATRIX",
        bg_root="#030906", bg_panel="#07120B", bg_panel_alt="#0A1B10",
        bg_card="#0D2415", bg_input="#06150B", bg_user_msg="#10351C",
        bg_assistant_msg="#09190F", border="#174529", border_strong="#23C55E",
        accent="#34E477", accent_bright="#A5FFC2", accent_dim="#168442",
        accent_soft="rgba(52, 228, 119, 0.15)", accent_rgb=(52, 228, 119), accent2_rgb=(129, 245, 79),
        text_primary="#E7FFEF", text_secondary="#A6D7B4", text_muted="#648A6F",
        ok="#61F2A2", warn="#FFD166", danger="#FF5C70", warn_bg="#342806",
        warn_text="#FFE7A8", danger_bg="#38121A", danger_text="#FFD8DD",
        text_on_accent="#FFFFFF", danger_rgb=(255, 92, 112), warn_rgb=(255, 209, 102), code_bg="#020704",
    ),
}


def get_theme(name: str, custom_accent: str | None = None) -> ThemePalette:
    """Return a known semantic palette; invalid keys safely fall back to JARVIS."""
    palette = THEMES.get((name or "jarvis").lower(), THEMES["jarvis"])
    if custom_accent:
        match = re.fullmatch(r"#?([0-9a-fA-F]{6})", custom_accent.strip())
        if match:
            value = match.group(1)
            rgb = tuple(int(value[i:i+2], 16) for i in (0, 2, 4))
            bright = tuple(round(channel + (255-channel)*.34) for channel in rgb)
            dim = tuple(round(channel*.58) for channel in rgb)
            color = lambda values: "#" + "".join(f"{channel:02X}" for channel in values)
            palette = replace(palette, accent=color(rgb), accent_bright=color(bright), accent_dim=color(dim),
                              accent_soft=f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.16)", accent_rgb=rgb,
                              text_on_accent=_contrast_text(dim))
    return palette


def valid_custom_accent(value: str) -> str:
    """Return normalized #RRGGBB text, or an empty value when invalid."""
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", (value or "").strip())
    return f"#{match.group(1).upper()}" if match else ""


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    channels = [value / 255 for value in rgb]
    linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4 for value in channels]
    return .2126 * linear[0] + .7152 * linear[1] + .0722 * linear[2]


def _contrast_text(background: tuple[int, int, int]) -> str:
    """Choose black or white text for the stronger contrast on an accent surface."""
    luminance = _relative_luminance(background)
    white_ratio = 1.05 / (luminance + .05)
    black_ratio = (luminance + .05) / .05
    return "#FFFFFF" if white_ratio >= black_ratio else "#000000"


def build_stylesheet(t: ThemePalette, corner_radius: int = 10) -> str:
    """Return full Qt Style Sheet for the selected theme."""
    radius = max(4, min(24, int(corner_radius)))
    r_tiny, r_small, r_medium, r_large = max(2, round(radius*.3)), max(3, round(radius*.6)), radius, min(30, round(radius*1.2))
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
    QFrame#ImmersivePage {{
        background-color: {t.bg_root};
        border: none;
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
        border-radius: {r_medium}px;
    }}
    QFrame#InputDock {{
        background-color: {t.bg_panel_alt};
        border: 1px solid {t.border};
        border-radius: {r_large}px;
    }}
    QFrame#UserBubble {{
        background-color: {t.bg_user_msg};
        border: 1px solid {t.accent_dim};
        border-radius: {r_large}px;
    }}
    QFrame#AssistantBubble {{
        background-color: {t.bg_assistant_msg};
        border: 1px solid {t.border};
        border-radius: {r_large}px;
    }}
    QFrame#ToolBubble {{
        background-color: {t.bg_card};
        border: 1px dashed {t.accent_dim};
        border-radius: {r_medium}px;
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
        border-radius: {r_medium}px;
        padding: 3px 9px;
        font-size: 11px;
        color: {t.text_secondary};
    }}
    QLabel#ActiveModelBadge {{
        background-color: {t.bg_card};
        border: 1px solid {t.accent_dim};
        border-radius: {r_large}px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 600;
        color: {t.accent_bright};
    }}
    QPushButton {{
        background-color: {t.bg_card};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: {r_small}px;
        padding: 6px 12px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        border-color: {t.accent};
        background-color: {t.bg_panel_alt};
    }}
    QPushButton:pressed {{
        background-color: {t.accent_dim};
        color: {t.text_on_accent};
    }}
    QPushButton:disabled {{
        color: {t.text_muted};
        border-color: {t.border};
        background-color: {t.bg_panel};
    }}
    QPushButton#PrimaryBtn {{
        background-color: {t.accent_dim};
        border: 1px solid {t.accent};
        color: {t.text_on_accent};
        font-weight: 600;
        padding: 7px 16px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {t.accent};
        color: {t.bg_root};
    }}
    QPushButton#DangerBtn {{
        background-color: {t.danger_bg};
        border: 1px solid {t.danger};
        color: {t.danger_text};
        font-weight: 600;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {t.danger};
        color: {t.text_on_accent};
    }}
    QPushButton#IconBtn {{
        padding: 5px 9px;
        font-size: 12px;
        border-radius: {r_small}px;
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
        border-radius: {r_small}px;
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
        border-radius: {r_small}px;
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
        border-radius: {r_tiny}px;
        height: 8px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {t.accent};
        border-radius: {r_tiny}px;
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
        border-radius: {r_tiny}px;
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
        border-radius: {r_tiny}px;
        min-width: 24px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QTabWidget::pane {{
        border: 1px solid {t.border};
        border-radius: {r_small}px;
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
        border-radius: {r_tiny}px;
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
        border-radius: {r_small}px;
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
