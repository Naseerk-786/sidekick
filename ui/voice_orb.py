"""Gemini-inspired audio-reactive Animated Voice Orb and compact Floating Voice Overlay."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFontDatabase,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.icons import render_pixmap

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _animations_enabled() -> bool:
    return os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"


def _ui_font_rule() -> str:
    if QApplication.instance() is None:
        return ""
    fams = set(QFontDatabase.families())
    for name in ("Inter", "Segoe UI Variable", "Segoe UI"):
        if name in fams:
            return f"font-family: '{name}';"
    return ""


def _find_custom_mic_asset() -> Path | None:
    """Auto-load a user-provided mic icon from ui/assets/mic_icon.(png|svg|webp) if present."""
    if not _ASSETS_DIR.is_dir():
        return None
    for name in ("mic_icon.png", "mic_icon.svg", "mic_icon.webp", "mic.png", "mic.svg"):
        cand = _ASSETS_DIR / name
        if cand.is_file():
            return cand
    return None


class AnimatedVoiceOrb(QWidget):
    """Smooth 30fps audio-reactive Gemini-style mic orb that pulses live as you speak.

    States:
      - ``idle``: quiet graphite mic circle
      - ``listening``: calm breathing blue/violet aura (ready for voice)
      - ``hearing_speech``: concentric expanding audio waves + live 5-bar waveform meter
      - ``thinking``: rotating luminous Gemini gradient halo
      - ``speaking``: cyan/emerald smooth reply pulse (tap orb to interrupt <5 ms)
      - ``confirming``: warm amber pulsing ring ("Do you want to allow this?")
    """

    clicked = Signal()

    def __init__(self, *, diameter: int = 74, parent=None) -> None:
        super().__init__(parent)
        self._diameter = max(44, int(diameter))
        self.setFixedSize(self._diameter + 28, self._diameter + 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Sidekick Voice Orb — click to speak, or click while speaking to interrupt")

        self._state: str = "idle"
        self._target_level: float = 0.0
        self._smooth_level: float = 0.0
        self._phase: float = 0.0
        self._custom_pixmap: QPixmap | None = self._load_custom_mic_pixmap()

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 fps lightweight repaint
        self._timer.timeout.connect(self._tick)

    @property
    def state(self) -> str:
        return self._state

    @property
    def audio_level(self) -> float:
        return self._smooth_level

    def _load_custom_mic_pixmap(self) -> QPixmap | None:
        asset = _find_custom_mic_asset()
        if asset is None:
            return None
        try:
            pix = QPixmap(str(asset))
            if not pix.isNull():
                return pix
        except Exception:
            pass
        return None

    def reload_custom_icon(self) -> None:
        """Re-scan ui/assets/ for a newly uploaded custom mic symbol."""
        self._custom_pixmap = self._load_custom_mic_pixmap()
        self.update()

    def set_state(self, state: str) -> None:
        clean = str(state or "idle").strip().lower()
        if clean not in {"idle", "listening", "hearing_speech", "thinking", "speaking", "confirming"}:
            clean = "idle"
        self._state = clean
        if clean == "idle":
            self._target_level = 0.0
            self._smooth_level = 0.0
            self._timer.stop()
        elif _animations_enabled() and not self._timer.isActive():
            self._timer.start()
        self.update()

    def set_audio_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        self._target_level = clamped
        if not _animations_enabled():
            self._smooth_level = clamped
            self.update()

    def stop_animation(self) -> None:
        self._timer.stop()
        self._state = "idle"
        self._target_level = 0.0
        self._smooth_level = 0.0
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.14) % (2.0 * math.pi)
        # Fast attack, smooth decay for natural voice responsiveness
        alpha = 0.45 if self._target_level >= self._smooth_level else 0.18
        self._smooth_level = self._smooth_level + alpha * (self._target_level - self._smooth_level)
        if self._state != "hearing_speech":
            self._target_level *= 0.85
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w = float(self.width())
        h = float(self.height())
        cx, cy = w / 2.0, h / 2.0
        base_r = self._diameter / 2.0
        lvl = self._smooth_level
        breath = 0.5 + 0.5 * math.sin(self._phase)

        # Palette per voice state
        if self._state == "hearing_speech":
            c_primary = QColor("#4C7DFF")
            c_secondary = QColor("#A855F7")
            c_accent = QColor("#38BDF8")
        elif self._state == "thinking":
            c_primary = QColor("#6366F1")
            c_secondary = QColor("#38BDF8")
            c_accent = QColor("#C084FC")
        elif self._state == "speaking":
            c_primary = QColor("#10B981")
            c_secondary = QColor("#38BDF8")
            c_accent = QColor("#34D399")
        elif self._state == "confirming":
            c_primary = QColor("#F59E0B")
            c_secondary = QColor("#F97316")
            c_accent = QColor("#FDE047")
        elif self._state == "listening":
            c_primary = QColor("#4C7DFF")
            c_secondary = QColor("#6366F1")
            c_accent = QColor("#60A5FA")
        else:
            c_primary = QColor("#303135")
            c_secondary = QColor("#242529")
            c_accent = QColor("#52525B")

        # 1. Outer reactive glow + expanding ripples
        if self._state != "idle":
            boost = lvl * 13.0 if self._state == "hearing_speech" else (breath * 5.0)
            glow_r = base_r + 8.0 + boost
            glow = QRadialGradient(QPointF(cx, cy), glow_r)
            c0 = QColor(c_primary)
            c0.setAlpha(int(120 + 90 * min(1.0, lvl + 0.25)))
            c1 = QColor(c_secondary)
            c1.setAlpha(45)
            c2 = QColor(c_secondary)
            c2.setAlpha(0)
            glow.setColorAt(0.45, c0)
            glow.setColorAt(0.75, c1)
            glow.setColorAt(1.0, c2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(cx, cy), glow_r, glow_r)

            # Concentric voice wave rings when hearing speech or confirming
            if self._state in {"hearing_speech", "listening", "confirming", "speaking"}:
                ring_count = 2 if self._state == "hearing_speech" else 1
                for i in range(ring_count):
                    frac = ((self._phase / (2.0 * math.pi)) + (i * 0.5)) % 1.0
                    ring_r = base_r + 2.0 + frac * (11.0 + lvl * 8.0)
                    ring_col = QColor(c_accent if i == 0 else c_secondary)
                    ring_col.setAlpha(int((1.0 - frac) * (175 if self._state == "hearing_speech" else 110)))
                    painter.setPen(QPen(ring_col, 1.8))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(cx, cy), ring_r, ring_r)

        # 2. Core Gemini-style orb sphere
        core_r = base_r - 2.0 + (lvl * 3.0 if self._state == "hearing_speech" else 0.0)
        if self._state == "thinking":
            conical = QConicalGradient(QPointF(cx, cy), math.degrees(self._phase) * 2.5)
            conical.setColorAt(0.0, c_primary)
            conical.setColorAt(0.35, c_secondary)
            conical.setColorAt(0.70, c_accent)
            conical.setColorAt(1.0, c_primary)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
            painter.setBrush(conical)
        elif self._state == "idle":
            painter.setPen(QPen(QColor("#3E4047"), 1.4))
            painter.setBrush(QColor("#1C1D20"))
        else:
            grad = QLinearGradient(cx - core_r, cy - core_r, cx + core_r, cy + core_r)
            grad.setColorAt(0.0, c_primary)
            grad.setColorAt(0.6, c_secondary)
            grad.setColorAt(1.0, c_accent)
            painter.setPen(QPen(QColor(255, 255, 255, 70), 1.2))
            painter.setBrush(grad)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        # 3. Center glyph: live 5-bar voice equalizer when hearing speech/speaking, or mic icon
        if self._state in {"hearing_speech", "speaking"}:
            bar_w = max(3.0, core_r * 0.13)
            gap = bar_w * 0.9
            total_w = 5 * bar_w + 4 * gap
            start_x = cx - total_w / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#FFFFFF"))
            weights = (0.55, 0.85, 1.0, 0.82, 0.58)
            for idx, weight in enumerate(weights):
                wave = 0.5 + 0.5 * math.sin(self._phase * 2.2 + idx * 1.1)
                amp = max(0.22, min(1.0, (0.35 + lvl * 0.9) * weight * (0.55 + 0.45 * wave)))
                bh = max(bar_w, core_r * 0.95 * amp)
                bx = start_x + idx * (bar_w + gap)
                by = cy - bh / 2.0
                painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), bar_w / 2.0, bar_w / 2.0)
        else:
            icon_sz = int(core_r * 0.95)
            if self._custom_pixmap is not None:
                scaled = self._custom_pixmap.scaled(
                    QSize(icon_sz, icon_sz),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                painter.drawPixmap(int(cx - scaled.width() / 2), int(cy - scaled.height() / 2), scaled)
            else:
                ico_color = "#FFFFFF" if self._state != "idle" else "#A1A1AA"
                ico_name = "shield-check" if self._state == "confirming" else "mic"
                pix = render_pixmap(ico_name, color=ico_color, size=icon_sz)
                painter.drawPixmap(int(cx - pix.width() / 2), int(cy - pix.height() / 2), pix)

        painter.end()


class VoiceModeStage(QFrame):
    """Clean, minimal Gemini-style Voice Mode center panel embedded inside the Sidebar Drawer."""

    orb_clicked = Signal()
    switch_to_text_requested = Signal()
    decision_requested = Signal(bool)
    quick_command_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VoiceModeStage")
        ui_font = _ui_font_rule()
        self.setStyleSheet(
            f"""
            #VoiceModeStage {{
                background: #141519;
                border: 1px solid #2A2C35;
                border-radius: 14px;
            }}
            #VoiceModeStage QLabel {{ {ui_font} background: transparent; border: none; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        self.orb = AnimatedVoiceOrb(diameter=56)
        self.orb.clicked.connect(self.orb_clicked.emit)
        top_row.addWidget(self.orb, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        self._status_lbl = QLabel("Voice Mode · Listening...")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color: #F3F3F3; font-size: 13px; font-weight: 600;")
        text_col.addWidget(self._status_lbl)

        self._caption_lbl = QLabel("Speak any coding, file, GitHub, Gmail, or app command hands-free.")
        self._caption_lbl.setWordWrap(True)
        self._caption_lbl.setStyleSheet("color: #A1A1AA; font-size: 11.5px;")
        text_col.addWidget(self._caption_lbl)

        top_row.addLayout(text_col, 1)

        text_btn = QPushButton("Text Mode")
        text_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        text_btn.setFixedHeight(28)
        text_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 8px; padding: 0 10px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        text_btn.clicked.connect(self.switch_to_text_requested.emit)
        top_row.addWidget(text_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top_row)

        # Inline Conversational Permission Bar ("Do you really want to allow this? Allow / Don't Allow")
        self._confirm_bar = QFrame()
        self._confirm_bar.setObjectName("VoiceConfirmBar")
        self._confirm_bar.setStyleSheet(
            "#VoiceConfirmBar { background: #1E1B14; border: 1px solid #78350F; border-radius: 10px; }"
        )
        c_lay = QHBoxLayout(self._confirm_bar)
        c_lay.setContentsMargins(10, 7, 10, 7)
        c_lay.setSpacing(8)

        self._confirm_lbl = QLabel("Do you really want to allow this? Say 'Yes, allow' or 'No, don't allow'.")
        self._confirm_lbl.setWordWrap(True)
        self._confirm_lbl.setStyleSheet("color: #FDE68A; font-size: 11.5px; font-weight: 500;")
        c_lay.addWidget(self._confirm_lbl, 1)

        self._allow_btn = QPushButton("Allow")
        self._allow_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._allow_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #16A34A; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 5px 12px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #15803D; }"
        )
        self._allow_btn.clicked.connect(lambda: self.decision_requested.emit(True))
        c_lay.addWidget(self._allow_btn)

        self._deny_btn = QPushButton("Don't Allow")
        self._deny_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._deny_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #2A191D; color: #FCA5A5; border: 1px solid #7F1D1D; "
            "border-radius: 7px; padding: 5px 10px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3B1E24; border-color: #F87171; }"
        )
        self._deny_btn.clicked.connect(lambda: self.decision_requested.emit(False))
        c_lay.addWidget(self._deny_btn)

        self._confirm_bar.setVisible(False)
        root.addWidget(self._confirm_bar)

    def set_voice_status(self, state: str, title: str, caption: str = "") -> None:
        self.orb.set_state(state)
        self._status_lbl.setText(title)
        if caption:
            self._caption_lbl.setText(caption)

    def set_confirmation_prompt(self, prompt_text: str | None) -> None:
        if prompt_text:
            self._confirm_lbl.setText(prompt_text)
            self._confirm_bar.setVisible(True)
            self.orb.set_state("confirming")
            self._status_lbl.setText("Confirmation Required")
        else:
            self._confirm_bar.setVisible(False)


class FloatingVoiceOverlay(QWidget):
    """Unobtrusive Gemini-style floating Voice Bar shown in Voice Mode when the big Drawer is hidden.

    Keeps your IDE/browser 100% unobstructed while displaying live animated mic feedback,
    spoken transcripts, Sidekick's concise answer, and explicit voice+button Allow/Don't Allow controls.
    """

    orb_clicked = Signal()
    expand_drawer_requested = Signal()
    switch_to_text_requested = Signal()
    decision_requested = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._drag_offset: QPoint | None = None

        ui_font = _ui_font_rule()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame(self)
        card.setObjectName("GeminiVoiceOverlay")
        card.setFixedWidth(380)
        card.setStyleSheet(
            f"""
            #GeminiVoiceOverlay {{
                background: #121317;
                border: 1px solid #30323D;
                border-radius: 18px;
            }}
            #GeminiVoiceOverlay QLabel {{ {ui_font} background: transparent; border: none; }}
            """
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(10)

        self.orb = AnimatedVoiceOrb(diameter=46)
        self.orb.clicked.connect(self.orb_clicked.emit)
        row.addWidget(self.orb, 0, Qt.AlignmentFlag.AlignVCenter)

        col = QVBoxLayout()
        col.setSpacing(2)
        self._title_lbl = QLabel("Sidekick Voice · Listening...")
        self._title_lbl.setStyleSheet("color: #F3F3F3; font-size: 12px; font-weight: 600;")
        col.addWidget(self._title_lbl)

        self._sub_lbl = QLabel("Speak naturally — say any coding or desktop task")
        self._sub_lbl.setWordWrap(True)
        self._sub_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        col.addWidget(self._sub_lbl)
        row.addLayout(col, 1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(4)
        exp_btn = QPushButton("Expand")
        exp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        exp_btn.setFixedHeight(22)
        exp_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
            "border-radius: 7px; padding: 0 8px; font-size: 10px; font-weight: 500; }"
            "QPushButton:hover { border-color: #4C7DFF; background: #292A2D; }"
        )
        exp_btn.clicked.connect(self.expand_drawer_requested.emit)
        btn_col.addWidget(exp_btn)

        txt_btn = QPushButton("Text")
        txt_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        txt_btn.setFixedHeight(22)
        txt_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #151618; color: #A1A1AA; border: 1px solid #2A2B30; "
            "border-radius: 7px; padding: 0 8px; font-size: 10px; }}"
            "QPushButton:hover { color: #F3F3F3; border-color: #4C7DFF; }"
        )
        txt_btn.clicked.connect(self.switch_to_text_requested.emit)
        btn_col.addWidget(txt_btn)
        row.addLayout(btn_col)
        lay.addLayout(row)

        # Compact inline Allow / Don't Allow row for hands-free & manual confirmations
        self._confirm_row_widget = QFrame()
        self._confirm_row_widget.setStyleSheet(
            "QFrame { background: #1E1B14; border: 1px solid #78350F; border-radius: 10px; }"
        )
        c_lay = QHBoxLayout(self._confirm_row_widget)
        c_lay.setContentsMargins(8, 6, 8, 6)
        c_lay.setSpacing(6)

        self._confirm_prompt = QLabel("Allow this action?")
        self._confirm_prompt.setWordWrap(True)
        self._confirm_prompt.setStyleSheet("color: #FDE68A; font-size: 10.5px; border: none;")
        c_lay.addWidget(self._confirm_prompt, 1)

        allow_b = QPushButton("Allow")
        allow_b.setCursor(Qt.CursorShape.PointingHandCursor)
        allow_b.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #16A34A; color: #FFFFFF; border: none; "
            "border-radius: 6px; padding: 4px 10px; font-size: 10.5px; font-weight: 600; }"
        )
        allow_b.clicked.connect(lambda: self.decision_requested.emit(True))
        c_lay.addWidget(allow_b)

        deny_b = QPushButton("Don't Allow")
        deny_b.setCursor(Qt.CursorShape.PointingHandCursor)
        deny_b.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #2A191D; color: #FCA5A5; border: 1px solid #7F1D1D; "
            "border-radius: 6px; padding: 4px 8px; font-size: 10.5px; font-weight: 600; }"
        )
        deny_b.clicked.connect(lambda: self.decision_requested.emit(False))
        c_lay.addWidget(deny_b)

        self._confirm_row_widget.setVisible(False)
        lay.addWidget(self._confirm_row_widget)

        outer.addWidget(card)
        self.adjustSize()

    def set_status(self, state: str, title: str, subtitle: str = "") -> None:
        self.orb.set_state(state)
        self._title_lbl.setText(title)
        if subtitle:
            clean = " ".join(subtitle.split())
            self._sub_lbl.setText(clean if len(clean) <= 130 else clean[:127] + "...")
        self.adjustSize()

    def set_audio_level(self, level: float) -> None:
        self.orb.set_audio_level(level)

    def set_confirmation(self, summary: str | None) -> None:
        if summary:
            self._confirm_prompt.setText(f"Allow: {summary[:75]}?")
            self._confirm_row_widget.setVisible(True)
            self.orb.set_state("confirming")
            self._title_lbl.setText("Do you want to allow this?")
        else:
            self._confirm_row_widget.setVisible(False)
        self.adjustSize()

    def position_bottom_right(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.adjustSize()
        x = geo.x() + geo.width() - self.width() - 22
        y = geo.y() + geo.height() - self.height() - 26
        self.move(max(geo.x(), x), max(geo.y(), y))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)
