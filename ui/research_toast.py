"""Attention-seeking animated edge pop-out notification for stealth Visual RAG research."""

from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.contracts import AgentResponse
from ui.icons import get_icon, render_pixmap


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


def _play_subtle_ready_chime() -> None:
    """Play Windows' native subtle notification sound asynchronously without blocking Qt."""
    if sys.platform != "win32" or not _animations_enabled():
        return

    def _chime() -> None:
        try:
            import winsound

            winsound.PlaySound(
                "Notification.Default",
                winsound.SND_ALIAS | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
            )
        except Exception:
            pass

    threading.Thread(target=_chime, name="SidekickReadyChime", daemon=True).start()


class _LuminousToastFrame(QFrame):
    """Dark graphite card with a smooth breathing Gemini/Raycast gradient accent border."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._phase: float = 0.0
        self._hovered: bool = False
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_phase(self, phase: float) -> None:
        self._phase = phase
        self.update()

    def set_hovered(self, hovered: bool) -> None:
        if self._hovered != hovered:
            self._hovered = hovered
            self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -2.0)
        pulse = 0.5 + 0.5 * math.sin(self._phase)

        # Soft outer aura glow
        glow_col = QColor("#4C7DFF" if not self._hovered else "#8B5CF6")
        glow_col.setAlpha(int(48 + 44 * pulse) if not self._hovered else 110)
        painter.setPen(QPen(glow_col, 3.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(-0.6, -0.6, 0.6, 0.6), 16.5, 16.5)

        # Core graphite fill
        bg_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        bg_grad.setColorAt(0.0, QColor("#171922"))
        bg_grad.setColorAt(0.55, QColor("#131419"))
        bg_grad.setColorAt(1.0, QColor("#161522"))
        painter.setBrush(bg_grad)

        # Animated shifting gradient border (Gemini blue -> violet -> cyan)
        shift = 0.5 + 0.5 * math.sin(self._phase * 0.85)
        border_grad = QLinearGradient(
            rect.left(),
            rect.top() + rect.height() * (0.15 * shift),
            rect.right(),
            rect.bottom() - rect.height() * (0.15 * shift),
        )
        border_grad.setColorAt(0.0, QColor("#4C7DFF"))
        border_grad.setColorAt(0.5, QColor("#8B5CF6"))
        border_grad.setColorAt(1.0, QColor("#38BDF8"))
        painter.setPen(QPen(border_grad, 1.8 if self._hovered else 1.45))
        painter.drawRoundedRect(rect, 15.0, 15.0)

        # Left vertical luminous accent bar
        bar_rect = QRectF(rect.left() + 6.0, rect.top() + 14.0, 3.5, max(24.0, rect.height() - 28.0))
        bar_grad = QLinearGradient(bar_rect.topLeft(), bar_rect.bottomLeft())
        bar_grad.setColorAt(0.0, QColor("#38BDF8"))
        bar_grad.setColorAt(0.5, QColor("#4C7DFF"))
        bar_grad.setColorAt(1.0, QColor("#A855F7"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bar_grad)
        painter.drawRoundedRect(bar_rect, 2.0, 2.0)

        painter.end()


class ResearchReadyToast(QWidget):
    """Attention-seeking right-edge pop-out notifying the user that Visual RAG research is ready.

    Stays unobtrusively on top without stealing keyboard focus from YouTube/browser;
    clicking anywhere on the pop-out opens the full Sidekick Sidebar with the rich summary/notes.
    """

    open_requested = Signal(object)
    dismissed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._pending_response: AgentResponse | None = None
        self._phase: float = 0.0
        self._slide_anim: QPropertyAnimation | None = None
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(40)  # smooth 25fps border breath
        self._pulse_timer.timeout.connect(self._tick_pulse)

        ui_font = _ui_font_rule()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)

        self._card = _LuminousToastFrame(self)
        self._card.setObjectName("ResearchReadyToastCard")
        self._card.setFixedWidth(416)

        card_lay = QVBoxLayout(self._card)
        card_lay.setContentsMargins(18, 13, 14, 13)
        card_lay.setSpacing(10)

        # Row 1: Eyebrow badge + Dismiss X
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self._spark_ico = QLabel()
        self._spark_ico.setFixedSize(14, 14)
        self._spark_ico.setPixmap(render_pixmap("sparkles", color="#60A5FA", size=14))
        self._spark_ico.setStyleSheet("background: transparent; border: none;")
        top_row.addWidget(self._spark_ico)

        self._eyebrow_lbl = QLabel("SIDEKICK RESEARCH · VISUAL RAG")
        self._eyebrow_lbl.setStyleSheet(
            f"{ui_font} color: #93C5FD; font-size: 9.5px; font-weight: 700; "
            "letter-spacing: 0.85px; background: transparent; border: none;"
        )
        top_row.addWidget(self._eyebrow_lbl)

        self._pulse_dot = QLabel("●")
        self._pulse_dot.setStyleSheet(
            "color: #38BDF8; font-size: 8px; background: transparent; border: none;"
        )
        top_row.addWidget(self._pulse_dot)
        top_row.addStretch()

        self._close_btn = QPushButton()
        self._close_btn.setObjectName("ToastDismissBtn")
        self._close_btn.setIcon(get_icon("x", color="#A1A1AA", size=13))
        self._close_btn.setIconSize(QSize(13, 13))
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setToolTip("Dismiss (notes remain saved in Sidekick)")
        self._close_btn.setStyleSheet(
            "QPushButton#ToastDismissBtn { background: rgba(255,255,255,0.04); border: 1px solid #2C2E38; "
            "border-radius: 12px; }"
            "QPushButton#ToastDismissBtn:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._close_btn.clicked.connect(self.dismiss)
        top_row.addWidget(self._close_btn)
        card_lay.addLayout(top_row)

        # Row 2: Thumbnail + Headline & Video/Article Title
        mid_row = QHBoxLayout()
        mid_row.setSpacing(11)

        self._thumb_lbl = QLabel()
        self._thumb_lbl.setFixedSize(92, 58)
        self._thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb_lbl.setStyleSheet(
            "background: #0D0E12; border: 1px solid #2E3140; border-radius: 9px;"
        )
        mid_row.addWidget(self._thumb_lbl, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(4)

        self._headline_lbl = QLabel("Hey, your summary is ready!")
        self._headline_lbl.setWordWrap(True)
        self._headline_lbl.setFixedWidth(278)
        self._headline_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        self._headline_lbl.setStyleSheet(
            f"{ui_font} color: #FFFFFF; font-size: 13px; font-weight: 700; "
            "padding: 1px 0px; background: transparent; border: none;"
        )
        text_col.addWidget(self._headline_lbl)

        self._title_lbl = QLabel("Captured screen research")
        self._title_lbl.setWordWrap(True)
        self._title_lbl.setFixedWidth(278)
        self._title_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        self._title_lbl.setStyleSheet(
            f"{ui_font} color: #D4D4D8; font-size: 11.5px; font-weight: 500; "
            "padding: 1px 0px; background: transparent; border: none;"
        )
        text_col.addWidget(self._title_lbl)

        self._meta_lbl = QLabel("YouTube · Saved to Visual RAG")
        self._meta_lbl.setWordWrap(True)
        self._meta_lbl.setFixedWidth(278)
        self._meta_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        self._meta_lbl.setStyleSheet(
            f"{ui_font} color: #8B93A7; font-size: 10px; padding: 1px 0px; "
            "background: transparent; border: none;"
        )
        text_col.addWidget(self._meta_lbl)

        mid_row.addLayout(text_col, 1)
        card_lay.addLayout(mid_row)

        # Row 3: Action Cue Strip
        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)

        self._hint_lbl = QLabel("Click to open in Sidekick Sidebar")
        self._hint_lbl.setStyleSheet(
            f"{ui_font} color: #A1A1AA; font-size: 10.5px; background: transparent; border: none;"
        )
        cta_row.addWidget(self._hint_lbl, 1)

        self._open_btn = QPushButton("Open Notes →")
        self._open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_btn.setFixedHeight(28)
        self._open_btn.setStyleSheet(
            f"QPushButton {{ {ui_font} background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 0 12px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
            "QPushButton:pressed { background: #345FD6; }"
        )
        self._open_btn.clicked.connect(self._emit_open)
        cta_row.addWidget(self._open_btn)
        card_lay.addLayout(cta_row)

        outer.addWidget(self._card)
        self.adjustSize()

    @property
    def pending_response(self) -> AgentResponse | None:
        return self._pending_response

    @property
    def headline_text(self) -> str:
        return self._headline_lbl.text()

    def show_research_ready(self, response: AgentResponse, *, play_chime: bool = True) -> None:
        """Populate and slide in the attention-seeking pop-out from the right screen edge."""
        self._pending_response = response
        meta = response.metadata if isinstance(response.metadata, dict) else {}
        payload: dict[str, Any] = meta.get("research_result") if isinstance(meta.get("research_result"), dict) else {}

        headline = str(
            payload.get("toast_headline")
            or meta.get("toast_headline")
            or "Hey, your summary is ready!"
        )
        title = str(payload.get("title") or "Research Notes").strip()
        if len(title) > 74:
            title = title[:71] + "..."
        source_type = str(payload.get("source_type") or "screen").lower()
        model_used = str(payload.get("model_used") or response.model_used or "AI")
        kb_id = str(payload.get("kb_entry_id") or "")
        image_path = str(payload.get("image_path") or "")

        source_label = {
            "youtube": "YouTube",
            "webpage": "Web Article",
            "screen": "Screen Visual",
        }.get(source_type, "Research")

        self._headline_lbl.setText(headline)
        self._title_lbl.setText(title)
        meta_parts = [source_label, model_used]
        if kb_id:
            meta_parts.append("Visual KB Saved")
        self._meta_lbl.setText("  ·  ".join(meta_parts))

        # CTA label adapts cleanly to notes vs summary
        self._open_btn.setText("Open Notes →" if "note" in headline.lower() else "View Summary →")

        # Load clean captured thumbnail or crisp vector icon fallback
        loaded_thumb = False
        if image_path and Path(image_path).is_file():
            pix = QPixmap(image_path)
            if not pix.isNull():
                self._thumb_lbl.setPixmap(
                    pix.scaled(
                        88,
                        54,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                loaded_thumb = True
        if not loaded_thumb:
            ico_name = "play-circle" if source_type == "youtube" else ("globe" if source_type == "webpage" else "sparkles")
            ico_col = "#F87171" if source_type == "youtube" else "#60A5FA"
            self._thumb_lbl.setPixmap(render_pixmap(ico_name, color=ico_col, size=26))

        self._headline_lbl.adjustSize()
        self._title_lbl.adjustSize()
        self._meta_lbl.adjustSize()
        self._card.layout().activate()
        self._card.adjustSize()
        self.layout().activate()
        self.adjustSize()
        self._position_and_animate()
        if _animations_enabled():
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
            if play_chime:
                _play_subtle_ready_chime()

    def _position_and_animate(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            self.show()
            return
        geo = screen.availableGeometry()
        target_x = geo.x() + geo.width() - self.width() - 20
        target_y = geo.y() + 86
        target_pos = QPoint(max(geo.x() + 8, target_x), max(geo.y() + 8, target_y))

        if self._slide_anim is not None:
            self._slide_anim.stop()
            self._slide_anim = None

        if not _animations_enabled():
            self.move(target_pos)
            self.show()
            return

        start_pos = QPoint(geo.x() + geo.width() + 24, target_pos.y())
        self.move(start_pos)
        self.show()
        self.raise_()

        anim = QPropertyAnimation(self, b"pos", self)
        anim.setDuration(360)
        anim.setStartValue(start_pos)
        anim.setEndValue(target_pos)
        anim.setEasingCurve(QEasingCurve.Type.OutBack)
        self._slide_anim = anim
        anim.start()

    def _tick_pulse(self) -> None:
        self._phase = (self._phase + 0.12) % (2.0 * math.pi)
        self._card.set_phase(self._phase)
        dot_color = "#38BDF8" if math.sin(self._phase) >= 0 else "#8B5CF6"
        self._pulse_dot.setStyleSheet(
            f"color: {dot_color}; font-size: 8px; background: transparent; border: none;"
        )

    def _emit_open(self) -> None:
        resp = self._pending_response
        self._pending_response = None
        self._pulse_timer.stop()
        self.hide()
        if resp is not None:
            self.open_requested.emit(resp)

    def dismiss(self) -> None:
        self._pulse_timer.stop()
        self.hide()
        self.dismissed.emit()

    def stop_and_close(self) -> None:
        self._pulse_timer.stop()
        if self._slide_anim is not None:
            self._slide_anim.stop()
        self.close()

    def enterEvent(self, event) -> None:
        self._card.set_hovered(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._card.set_hovered(False)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            child = self.childAt(event.pos())
            if child is not self._close_btn:
                self._emit_open()
                event.accept()
                return
        super().mouseReleaseEvent(event)
