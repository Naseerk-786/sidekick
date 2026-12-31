"""Raycast-inspired dark graphite floating pill, rounded sidebar drawer, worker, and tray."""

from __future__ import annotations

import ctypes
import html
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pyperclip
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFontDatabase, QIcon, QImage, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from agents.coordinator import is_shutdown_command
from agents.research_agent import looks_like_research_request
from core.contracts import AgentEvent, AgentResponse, RoutingMode
from core.event_bus import EventBus
from core.ports import BaseCoordinator, active_processes
from core.subprocess_utils import hidden_subprocess_kwargs
from ui.cards import (
    ActionConfirmationCard,
    DigestCard,
    FileExplorerCard,
    TaskProgressCard,
    GitHubDashboardCard,
    GitHubFileBrowserCard,
    GmailEmailDetailCard,
    GmailEmailListCard,
    PromptCopyCard,
    ResearchSummaryCard,
    StorageReportCard,
    VisualKBCard,
    VisualSnipCard,
)
from ui.icons import get_icon, render_pixmap
from ui.research_toast import ResearchReadyToast
from ui.voice_orb import FloatingVoiceOverlay, VoiceModeStage
from watchers.voice_tts import VoiceTTSWatcher


def _animations_enabled() -> bool:
    """Enable subtle Qt animations on live desktop sessions; stay instant in offscreen tests."""
    return os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"


def _ui_font_rule() -> str:
    if QApplication.instance() is None:
        return ""
    fams = set(QFontDatabase.families())
    for name in ("Inter", "Segoe UI Variable", "Segoe UI"):
        if name in fams:
            return f"font-family: '{name}';"
    return ""


def _mono_font_rule() -> str:
    if QApplication.instance() is None:
        return ""
    fams = set(QFontDatabase.families())
    for name in ("Cascadia Mono", "Cascadia Code", "Consolas", "Courier New"):
        if name in fams:
            return f"font-family: '{name}';"
    return ""


def _pre_style() -> str:
    return (
        f"{_mono_font_rule()} font-size: 11px; color: #E4E4E7; "
        "background-color: #101112; border: 1px solid #2A2B30; border-radius: 8px; "
        "padding: 8px 10px; margin: 5px 0; white-space: pre-wrap;"
    ).strip()


def _inline_code_style() -> str:
    return (
        f"{_mono_font_rule()} font-size: 11px; color: #F3F3F3; "
        "background-color: #24262B; padding: 1px 6px; border-radius: 5px;"
    ).strip()


def get_foreground_hwnd() -> int | None:
    """Return the current Windows foreground window handle (HWND), or None."""
    if sys.platform != "win32":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        return hwnd if hwnd else None
    except Exception:
        return None


def _is_preformatted_line(line: str) -> bool:
    """Detect tree, git status/diff/log, or JSONL lines that need monospace alignment."""
    stripped = line.lstrip()
    if not stripped:
        return False
    if stripped.startswith(("├──", "└──", "│", "diff --git", "@@ ", "+++ ", "--- ", "{")):
        return True
    if re.match(r"^[MADRCU?!]{1,2}\s+\S+", stripped):
        return True
    if re.match(r"^[0-9a-f]{7,12}\s+\S+", stripped):
        return True
    if " | " in stripped and ("+" in stripped or "-" in stripped):
        return True
    return False


def _format_inline_html(escaped_line: str) -> str:
    """Convert escaped markdown bold/inline-code markers into safe RichText HTML."""
    inline_style = _inline_code_style()
    formatted = re.sub(
        r"`([^`]+)`",
        lambda m: f'<code style="{inline_style}">{m.group(1)}</code>',
        escaped_line,
    )
    formatted = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", formatted)
    formatted = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", formatted)
    return formatted


def format_message_html(text: str) -> str:
    """Render message text safely as RichText HTML with monospace blocks for /tree and /git."""
    lines = text.splitlines()
    if not lines:
        return ""

    blocks: list[str] = []
    pre_buf: list[str] = []
    in_fence = False

    def flush_pre() -> None:
        if pre_buf:
            body = "\n".join(html.escape(ln) for ln in pre_buf)
            blocks.append(f'<pre style="{_pre_style()}">{body}</pre>')
            pre_buf.clear()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_fence:
                flush_pre()
                in_fence = False
            else:
                in_fence = True
            continue

        is_tree_root = (
            stripped.endswith("/")
            and idx + 1 < len(lines)
            and _is_preformatted_line(lines[idx + 1])
        )
        if in_fence or _is_preformatted_line(line) or is_tree_root:
            pre_buf.append(line)
            continue

        flush_pre()
        if not stripped:
            blocks.append("<div style='height: 5px;'></div>")
        else:
            blocks.append(
                f"<div style='line-height: 1.45; margin-bottom: 2px;'>{_format_inline_html(html.escape(line))}</div>"
            )

    flush_pre()
    return "".join(blocks)


class CoordinatorWorker(QThread):
    """Runs EventBus publication and coordinator calls off the main Qt UI thread."""

    finished_response = Signal(object)

    def __init__(
        self,
        coordinator: BaseCoordinator,
        event: AgentEvent | None = None,
        confirm: tuple[str, bool] | None = None,
        task_action: tuple[str, str] | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__()
        self._coordinator = coordinator
        self._event = event
        self._confirm = confirm
        self._task_action = task_action
        self._event_bus = event_bus

    def run(self) -> None:
        try:
            if self._confirm is not None:
                action_id, approved = self._confirm
                resp = self._coordinator.confirm_action(action_id, approved)
            elif self._task_action is not None:
                plan_id, action = self._task_action
                if action == "approve":
                    handler = getattr(self._coordinator, "approve_task_plan")
                    resp = handler(plan_id, True)
                else:
                    handler = getattr(self._coordinator, "cancel_task_plan")
                    resp = handler(plan_id)
            elif self._event is not None:
                current_event: AgentEvent | None = self._event
                if self._event_bus is not None:
                    current_event = self._event_bus.publish(current_event)
                if current_event is None:
                    resp = AgentResponse(
                        message="Event filtered by EventBus middleware.",
                        trace=["EventBus: Dropped by middleware"],
                        ok=False,
                    )
                else:
                    resp = self._coordinator.handle(current_event)
                    resp.metadata = {**(resp.metadata or {}), "_request_trigger": current_event.trigger}
            else:
                resp = AgentResponse(message="No event provided.", ok=False)
        except Exception as exc:
            resp = AgentResponse(
                message=f"Worker error: {exc}",
                trace=["Worker: Exception caught"],
                ok=False,
            )
        self.finished_response.emit(resp)


class _FlowLayout(QLayout):
    """Lightweight wrapping horizontal flow layout for minimalist suggestion chips."""

    def __init__(self, parent=None, *, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list = []
        self._h_space = h_spacing
        self._v_space = v_spacing

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0

        for item in self._items:
            sz = item.sizeHint()
            next_x = x + sz.width() + self._h_space
            if next_x - self._h_space > eff.right() and line_h > 0:
                x = eff.x()
                y = y + line_h + self._v_space
                next_x = x + sz.width() + self._h_space
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_h = max(line_h, sz.height())

        return y + line_h - rect.y() + m.bottom()


class _CommandLineEdit(QLineEdit):
    """Composer input supporting Up/Down command history recall and direct Ctrl+V screenshot paste."""

    image_pasted = Signal(object)
    image_file_pasted = Signal(str)

    def __init__(self, parent=None, *, max_history: int = 50) -> None:
        super().__init__(parent)
        self._history: list[str] = []
        self._cursor = 0
        self._draft = ""
        self._max_history = max(5, max_history)

    @property
    def command_history(self) -> list[str]:
        return list(self._history)

    def record(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if not self._history or self._history[-1] != cleaned:
            self._history.append(cleaned)
            if len(self._history) > self._max_history:
                del self._history[0]
        self._cursor = len(self._history)
        self._draft = ""

    def try_paste_clipboard_image(self) -> bool:
        """If the clipboard holds a screenshot/image (or image file URL), emit it and return True."""
        cb = QApplication.clipboard()
        if cb is None:
            return False
        mime = cb.mimeData()
        if mime is None:
            return False
        if mime.hasImage():
            img = cb.image()
            if isinstance(img, QImage) and not img.isNull():
                self.image_pasted.emit(img)
                return True
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if Path(local).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"} and Path(local).is_file():
                        self.image_file_pasted.emit(local)
                        return True
        return False

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Paste):
            if self.try_paste_clipboard_image():
                event.accept()
                return
        if event.key() == Qt.Key.Key_Up and self._history:
            if self._cursor == len(self._history):
                self._draft = self.text()
            if self._cursor > 0:
                self._cursor -= 1
                self.setText(self._history[self._cursor])
                self.setCursorPosition(len(self.text()))
            event.accept()
            return
        if event.key() == Qt.Key.Key_Down and self._history:
            if self._cursor < len(self._history) - 1:
                self._cursor += 1
                self.setText(self._history[self._cursor])
                self.setCursorPosition(len(self.text()))
            elif self._cursor == len(self._history) - 1:
                self._cursor = len(self._history)
                self.setText(self._draft)
                self.setCursorPosition(len(self.text()))
            event.accept()
            return
        super().keyPressEvent(event)


class _WorkingBar(QFrame):
    """Subtle animated 3-dot working indicator above the composer (zero feed layout jitter)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkingBar")
        self.setFixedHeight(24)
        self.setStyleSheet("QFrame#WorkingBar { background: transparent; border: none; }")
        self._phase = 0

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(5)

        self._dots: list[QLabel] = []
        for _ in range(3):
            dot = QLabel("●")
            dot.setStyleSheet("color: #303135; font-size: 7px; background: transparent; border: none;")
            self._dots.append(dot)
            row.addWidget(dot)

        self._text = QLabel("Sidekick is working...")
        self._text.setStyleSheet(
            f"{_ui_font_rule()} color: #777982; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none; padding-left: 3px;"
        )
        row.addWidget(self._text)
        row.addStretch()

        self._timer = QTimer(self)
        self._timer.setInterval(240)
        self._timer.timeout.connect(self._tick)
        self.setVisible(False)

    def start_working(self, label: str = "Sidekick is working...") -> None:
        self._text.setText(label)
        self._phase = 0
        self._paint_dots()
        self.setVisible(True)
        if not self._timer.isActive():
            self._timer.start()

    def stop_working(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        self.setVisible(False)

    def _tick(self) -> None:
        self._phase = (self._phase + 1) % 3
        self._paint_dots()

    def _paint_dots(self) -> None:
        palette = ("#4C7DFF", "#3B5799", "#303135")
        for idx, dot in enumerate(self._dots):
            dist = (idx - self._phase) % 3
            dot.setStyleSheet(
                f"color: {palette[dist]}; font-size: 7px; background: transparent; border: none;"
            )


class _SuggestionChipBar(QWidget):
    """Minimalist wrapping row of clickable quick-prompt / disambiguation chips."""

    chip_clicked = Signal(str)

    def __init__(self, chips: list[tuple[str, str]], parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        flow = _FlowLayout(self, h_spacing=6, v_spacing=6)
        flow.setContentsMargins(0, 4, 0, 0)
        self._buttons: list[QPushButton] = []

        for label, command in chips:
            btn = QPushButton(label)
            btn.setIcon(get_icon("arrow-up-right", color="#777982", size=12))
            btn.setIconSize(QSize(12, 12))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Run: {command}")
            btn.setStyleSheet(
                f"QPushButton {{ {_ui_font_rule()} background: #18191C; color: #A1A1AA; "
                "border: 1px solid #303135; border-radius: 12px; padding: 4px 10px; "
                "font-size: 11px; font-weight: 500; }}"
                "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
                "QPushButton:pressed { background: #20222A; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _checked=False, cmd=command: self.chip_clicked.emit(cmd))
            flow.addWidget(btn)
            self._buttons.append(btn)

    @property
    def chip_buttons(self) -> list[QPushButton]:
        return list(self._buttons)


class NavItemButton(QFrame):
    """Raycast-style sidebar navigation row (40px height, 17px outline icon, muted charcoal active)."""
    """Raycast-style sidebar navigation row (38px height, 3px blue active accent, 17px outline icon)."""

    clicked = Signal(str)

    def __init__(
        self,
        item_id: str,
        label: str,
        icon_name: str,
        badge_count: int | None = None,
        tooltip: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.item_id = item_id
        self.label_text = label
        self._icon_name = icon_name
        self._active = False
        self._hovered = False
        self.setFixedHeight(38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)

        row = QHBoxLayout(self)
        row.setContentsMargins(11, 0, 10, 0)
        row.setSpacing(11)
        row.setContentsMargins(6, 0, 10, 0)
        row.setSpacing(9)

        self._accent_bar = QFrame()
        self._accent_bar.setFixedSize(3, 16)
        self._accent_bar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self._accent_bar)

        self._icon_lbl = QLabel()
        self._icon_lbl.setFixedSize(17, 17)
        self._icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self._icon_lbl)

        self._text_lbl = QLabel(label)
        self._text_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self._text_lbl, 1)

        self._badge_lbl = QLabel()
        self._badge_lbl.setFixedHeight(19)
        self._badge_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._badge_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._badge_lbl.setStyleSheet(
            f"{_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; "
            "border-radius: 9px; padding: 1px 6px; font-size: 10px; font-weight: 700; min-width: 18px;"
        )
        row.addWidget(self._badge_lbl)

        self.set_badge(badge_count)
        self._apply_style()

    def set_badge(self, count: int | None) -> None:
        if count is not None and count > 0:
            self._badge_lbl.setText(str(count if count < 100 else "99+"))
            self._badge_lbl.setVisible(True)
        else:
            self._badge_lbl.setVisible(False)

    def set_active(self, active: bool) -> None:
        if self._active == active:
            return
        self._active = active
        self._apply_style()

    def _apply_style(self) -> None:
        if self._active:
            bg = "#292A2D"
            border = "1px solid #383A40"
            fg = "#F3F3F3"
            icon_color = "#F3F3F3"
            weight = "600"
            accent = "#4C7DFF"
        elif self._hovered:
            bg = "#1F2024"
            border = "1px solid transparent"
            fg = "#F3F3F3"
            icon_color = "#E4E4E7"
            weight = "500"
            accent = "transparent"
        else:
            bg = "transparent"
            border = "1px solid transparent"
            fg = "#A1A1AA"
            icon_color = "#777982"
            weight = "500"
            accent = "transparent"

        self.setStyleSheet(
            f"NavItemButton {{ background-color: {bg}; border-radius: 9px; border: {border}; }}"
        )
        self._accent_bar.setStyleSheet(
            f"background-color: {accent}; border-radius: 1px; border: none;"
        )
        self._text_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 13px; font-weight: {weight}; "
            f"color: {fg}; background: transparent; border: none;"
        )
        self._icon_lbl.setPixmap(render_pixmap(self._icon_name, color=icon_color, size=17))

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._apply_style()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._apply_style()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self.item_id)
        super().mouseReleaseEvent(event)


class FloatingPill(QWidget):
    """Compact draggable Raycast-graphite pill with Eye, Mic, Snap, and Sidekick controls."""

    toggle_drawer_requested = Signal()
    snap_requested = Signal()
    eye_toggled = Signal(bool)
    mic_toggled = Signal(bool)
    quit_requested = Signal()
    moved = Signal(QPoint)
    interaction_started = Signal()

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
        self._eye_on = False
        self._mic_on = False
        self._mic_listening = False

        container = QFrame(self)
        container.setObjectName("PillFrame")
        container.setStyleSheet(
            """
            #PillFrame {
                background-color: #151618;
                border: 1px solid #303135;
                border-radius: 19px;
            }
            """
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(container)
        self._container = container

        row = QHBoxLayout(container)
        row.setContentsMargins(10, 5, 10, 5)
        row.setSpacing(6)

        self._dot = QLabel("●")
        self._dot.setStyleSheet("color: #777982; font-size: 9px; background: transparent;")
        self._dot.setToolTip("Sidekick Standby (Drag to move)")
        row.addWidget(self._dot)

        self._eye_btn = QPushButton("Eye")
        self._eye_btn.setCheckable(True)
        self._eye_btn.setIconSize(QSize(14, 14))
        self._eye_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._eye_btn.setToolTip("Screen Awareness Permission (2-4 Frame Buffer in Part 3)")
        self._eye_btn.clicked.connect(self._on_eye_clicked)
        row.addWidget(self._eye_btn)

        self._mic_btn = QPushButton("Mic")
        self._mic_btn.setCheckable(True)
        self._mic_btn.setIconSize(QSize(14, 14))
        self._mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_btn.setToolTip("Voice Trigger Permission (Alt+Space Push-to-Talk in Part 4)")
        self._mic_btn.clicked.connect(self._on_mic_clicked)
        row.addWidget(self._mic_btn)

        self._snap_btn = QPushButton("Snap")
        self._snap_btn.setIcon(get_icon("camera", color="#A1A1AA", size=14))
        self._snap_btn.setIconSize(QSize(14, 14))
        self._snap_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._snap_btn.setToolTip("Snap & Help (Ctrl+Shift+E)")
        self._snap_btn.setStyleSheet(self._pill_btn_style("#1C1D20", "#A1A1AA", "#303135"))
        self._snap_btn.clicked.connect(self._on_snap_clicked)
        row.addWidget(self._snap_btn)

        self._open_btn = QPushButton("Sidekick")
        self._open_btn.setIcon(get_icon("brand", color="#F3F3F3", size=14))
        self._open_btn.setIconSize(QSize(14, 14))
        self._open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_btn.setToolTip("Open / Collapse Sidekick (Ctrl+Shift+Space)")
        self._open_btn.setStyleSheet(self._pill_btn_style("#292A2D", "#F3F3F3", "#3A3C42"))
        self._open_btn.clicked.connect(self._on_open_clicked)
        row.addWidget(self._open_btn)

        self._quit_btn = QPushButton()
        self._quit_btn.setIcon(get_icon("power", color="#A1A1AA", size=13))
        self._quit_btn.setIconSize(QSize(13, 13))
        self._quit_btn.setFixedSize(26, 26)
        self._quit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._quit_btn.setToolTip("Terminate Sidekick completely")
        self._quit_btn.setStyleSheet(
            "QPushButton { background: #1C1D20; border: 1px solid #303135; border-radius: 13px; }"
            "QPushButton:hover { background: #2D181B; border-color: #EF4444; }"
        )
        self._quit_btn.clicked.connect(self.quit_requested.emit)
        row.addWidget(self._quit_btn)

        self._refresh_toggle_styles()
        self.adjustSize()

    @staticmethod
    def _pill_btn_style(bg: str, fg: str, border: str) -> str:
        return (
            f"QPushButton {{ {_ui_font_rule()} background: {bg}; color: {fg}; "
            f"border: 1px solid {border}; border-radius: 12px; padding: 4px 10px; "
            "font-size: 11.5px; font-weight: 500; }}"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #3E4047; }"
        )

    def _refresh_toggle_styles(self) -> None:
        if self._eye_on:
            self._eye_btn.setText("Eye ON")
            self._eye_btn.setIcon(get_icon("eye", color="#4C7DFF", size=14))
            self._eye_btn.setStyleSheet(self._pill_btn_style("#292A2D", "#F3F3F3", "#4C7DFF"))
        else:
            self._eye_btn.setText("Eye")
            self._eye_btn.setIcon(get_icon("eye", color="#A1A1AA", size=14))
            self._eye_btn.setStyleSheet(self._pill_btn_style("#1C1D20", "#A1A1AA", "#303135"))

        if self._mic_on:
            mic_color = "#F59E0B" if self._mic_listening else "#4C7DFF"
            self._mic_btn.setText("Listening" if self._mic_listening else "Mic ON")
            self._mic_btn.setIcon(get_icon("mic", color=mic_color, size=14))
            self._mic_btn.setStyleSheet(self._pill_btn_style("#292A2D", "#F3F3F3", mic_color))
        else:
            self._mic_btn.setText("Mic")
            self._mic_btn.setIcon(get_icon("mic", color="#A1A1AA", size=14))
            self._mic_btn.setStyleSheet(self._pill_btn_style("#1C1D20", "#A1A1AA", "#303135"))

        if self._eye_on or self._mic_on:
            self._dot.setStyleSheet("color: #4C7DFF; font-size: 9px; background: transparent;")
            active = " + ".join(
                p for p, on in [("Eye", self._eye_on), ("Mic", self._mic_on)] if on
            )
            self._dot.setToolTip(f"Capture Active: {active} (Drag to move)")
        else:
            self._dot.setStyleSheet("color: #777982; font-size: 9px; background: transparent;")
            self._dot.setToolTip("Sidekick Standby (Drag to move)")

        for btn in (self._eye_btn, self._mic_btn, self._snap_btn, self._open_btn):
            btn.setMinimumWidth(0)
            btn.updateGeometry()
            btn.setMinimumWidth(btn.sizeHint().width() + 4)
        self._container.adjustSize()
        self.setFixedSize(self._container.sizeHint())

    def _on_eye_clicked(self, checked: bool) -> None:
        self.interaction_started.emit()
        self._eye_on = checked
        self._eye_btn.setChecked(checked)
        self._refresh_toggle_styles()
        self.ensure_on_screen()
        self.eye_toggled.emit(checked)

    def set_mic_listening(self, listening: bool) -> None:
        self._mic_listening = bool(listening and self._mic_on)
        self._refresh_toggle_styles()

    def _on_mic_clicked(self, checked: bool) -> None:
        self._mic_listening = False
        self.interaction_started.emit()
        self._mic_on = checked
        self._mic_btn.setChecked(checked)
        self._refresh_toggle_styles()
        self.ensure_on_screen()
        self.mic_toggled.emit(checked)

    def _on_snap_clicked(self) -> None:
        self.interaction_started.emit()
        self.snap_requested.emit()

    def _on_open_clicked(self) -> None:
        self.interaction_started.emit()
        self.toggle_drawer_requested.emit()

    def _clamp_to_screen(self, pos: QPoint) -> QPoint:
        """Clamp pill position inside the target or primary screen's available geometry."""
        center = pos + QPoint(max(1, self.width() // 2), max(1, self.height() // 2))
        screen = (
            QApplication.screenAt(center)
            or QApplication.screenAt(pos)
            or self.screen()
            or QApplication.primaryScreen()
        )
        if screen is None:
            return pos
        geo = screen.availableGeometry()
        max_x = max(geo.x(), geo.x() + geo.width() - self.width())
        max_y = max(geo.y(), geo.y() + geo.height() - self.height())
        clamped_x = max(geo.x(), min(pos.x(), max_x))
        clamped_y = max(geo.y(), min(pos.y(), max_y))
        return QPoint(clamped_x, clamped_y)

    def ensure_on_screen(self) -> None:
        """Snap the pill back inside visible screen bounds if needed."""
        clamped = self._clamp_to_screen(self.pos())
        if clamped != self.pos():
            self.move(clamped)
            self.moved.emit(clamped)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.interaction_started.emit()
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            clamped = self._clamp_to_screen(new_pos)
            self.move(clamped)
            self.moved.emit(clamped)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class _PillComboBox(QComboBox):
    """Pill-shaped QComboBox with a crisp Lucide outline chevron-down indicator."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pix = render_pixmap("chevron-down", color="#A1A1AA", size=12)
        x = self.width() - pix.width() - 8
        y = (self.height() - pix.height()) // 2
        painter.drawPixmap(x, y, pix)
        painter.end()


class SidekickDrawer(QWidget):
    """Raycast macOS Settings-inspired rounded navigation sidebar + assistant workspace."""

    collapse_requested = Signal()
    open_audit_requested = Signal()
    open_config_requested = Signal()
    quit_requested = Signal()
    interaction_mode_changed = Signal(str)
    response_received = Signal(object)
    stealth_research_started = Signal()
    research_ready = Signal(object)

    def __init__(
        self,
        coordinator: BaseCoordinator,
        width_px: int = 760,
        height_px: int = 650,
        default_mode: str = "auto",
        default_interaction_mode: str = "text",
        auto_collapse: bool = True,
        auto_hide_after_action: bool = True,
        compact_toolbars: bool = False,
        show_status_strip: bool = False,
        show_bubble_debug_badges: bool = False,
        snip_dir: str | Path | None = None,
        event_bus: EventBus | None = None,
        voice_reply_enabled: bool = False,
        voice_tts: VoiceTTSWatcher | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._coordinator = coordinator
        self._event_bus = event_bus
        self._voice_reply_enabled = bool(voice_reply_enabled)
        self._voice_tts = voice_tts
        self._interaction_mode = "voice" if str(default_interaction_mode).lower() == "voice" else "text"
        self._auto_hide_after_action = bool(auto_hide_after_action)
        self._compact_toolbars = bool(compact_toolbars)
        self._show_status_strip = bool(show_status_strip)
        self._show_bubble_debug_badges = bool(show_bubble_debug_badges)
        self._snip_dir = Path(snip_dir) if snip_dir else (Path(__file__).resolve().parents[1] / "data" / "visual_kb" / "snips")
        self._pending_image_path: str | None = None
        self._live_voice_interrupt_cb: Any = None
        self._shared_mic_apps: list[str] = []
        self._auto_readout = False
        self._task_cards: dict[str, TaskProgressCard] = {}
        self._proposal_cards: dict[str, ActionConfirmationCard] = {}
        self._active_proposal_id: str | None = None
        self._hold_voice_active = False
        self._voice_listening = False
        self._auto_collapse = auto_collapse
        self._pinned = False
        self._target_hwnd: int | None = None
        self._workers: list[CoordinatorWorker] = []
        self._nav_items: dict[str, NavItemButton] = {}
        self._section_labels: list[tuple[QLabel, list[NavItemButton]]] = []
        self._active_nav_id = "assistant"
        self._nav_expanded = width_px >= 520
        self._trace_expanded = False
        self._tools_expanded = False
        self._collapse_guard_until: float = 0.0
        self._latest_research_card: QWidget | None = None
        self._turn_anchor_widget: QWidget | None = None
        self._drag_offset: QPoint | None = None
        self._nav_anim: QPropertyAnimation | None = None
        self._trace_anim: QPropertyAnimation | None = None
        self._fade_anim: QPropertyAnimation | None = None
        self._scroll_anim: QPropertyAnimation | None = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAcceptDrops(True)
        self.setMinimumSize(360, 440)
        self.resize(width_px, height_px)

        outer_frame = QFrame(self)
        outer_frame.setObjectName("DrawerFrame")
        outer_frame.setStyleSheet(
            f"""
            #DrawerFrame {{
                background-color: #101112;
                border: 1px solid #303135;
                border-radius: 15px;
            }}
            QLabel {{
                {_ui_font_rule()}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 6px;
                margin: 3px 1px;
            }}
            QScrollBar::handle:vertical {{
                background: #2C2D32;
                border-radius: 3px;
                min-height: 26px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: #3D3F46;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(outer_frame)

        split = QHBoxLayout(outer_frame)
        split.setContentsMargins(10, 10, 10, 10)
        split.setSpacing(10)

        # ==================== LEFT NAVIGATION SIDEBAR (#151618 rounded inset panel) ====================
        self._nav_panel = QFrame()
        self._nav_panel.setObjectName("LeftNavSidebar")
        self._nav_panel.setFixedWidth(270 if width_px >= 710 else 244)
        self._nav_target_width = 270 if width_px >= 710 else 244
        self._nav_panel.setMinimumWidth(0)
        self._nav_panel.setMaximumWidth(self._nav_target_width)
        self._nav_panel.setFixedWidth(self._nav_target_width)
        self._nav_panel.setStyleSheet(
            """
            #LeftNavSidebar {
                background-color: #151618;
                border: 1px solid #303135;
                border-radius: 12px;
            }
            """
        )
        nav_layout = QVBoxLayout(self._nav_panel)
        nav_layout.setContentsMargins(12, 13, 12, 11)
        nav_layout.setSpacing(0)

        # 1. Branding Section
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)

        brand_badge = QFrame()
        brand_badge.setFixedSize(28, 28)
        brand_badge.setStyleSheet(
            "QFrame { background-color: #1C1D20; border: 1px solid #303135; border-radius: 8px; }"
        )
        badge_lay = QHBoxLayout(brand_badge)
        badge_lay.setContentsMargins(0, 0, 0, 0)
        brand_icon = QLabel()
        brand_icon.setFixedSize(16, 16)
        brand_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_icon.setPixmap(render_pixmap("brand", color="#F3F3F3", size=16))
        badge_lay.addWidget(brand_icon)
        brand_row.addWidget(brand_badge)

        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(0)
        brand_name = QLabel("Sidekick")
        brand_name.setStyleSheet(
            f"{_ui_font_rule()} font-size: 14.5px; font-weight: 600; color: #F3F3F3;"
        )
        brand_sub = QLabel("Desktop Assistant")
        brand_sub.setStyleSheet(
            f"{_ui_font_rule()} font-size: 10.5px; font-weight: 500; color: #777982;"
        )
        brand_text_col.addWidget(brand_name)
        brand_text_col.addWidget(brand_sub)
        brand_row.addLayout(brand_text_col, 1)

        self._nav_collapse_btn = QPushButton()
        self._nav_collapse_btn.setIcon(get_icon("panel-left", color="#A1A1AA", size=16))
        self._nav_collapse_btn.setIconSize(QSize(16, 16))
        self._nav_collapse_btn.setFixedSize(28, 28)
        self._nav_collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._nav_collapse_btn.setToolTip("Collapse navigation sidebar")
        self._nav_collapse_btn.clicked.connect(lambda: self.set_nav_expanded(False))
        self._nav_collapse_btn.clicked.connect(lambda: self.set_nav_expanded(False, animate=True))
        self._nav_collapse_btn.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid transparent; border-radius: 7px; }"
            "QPushButton:hover { background: #1F2024; border-color: #303135; }"
        )
        brand_row.addWidget(self._nav_collapse_btn)
        nav_layout.addLayout(brand_row)
        nav_layout.addSpacing(12)

        # 2. Compact Search Field (#1C1D20)
        search_box = QFrame()
        search_box.setObjectName("SearchBox")
        search_box.setFixedHeight(34)
        search_box.setStyleSheet(
            """
            #SearchBox {
                background-color: #1C1D20;
                border: 1px solid #303135;
                border-radius: 9px;
            }
            #SearchBox:focus-within {
                border-color: #4C7DFF;
            }
            """
        )
        search_row = QHBoxLayout(search_box)
        search_row.setContentsMargins(10, 0, 8, 0)
        search_row.setSpacing(8)

        search_icon = QLabel()
        search_icon.setFixedSize(16, 16)
        search_icon.setPixmap(render_pixmap("search", color="#777982", size=16))
        search_row.addWidget(search_icon)

        self._nav_search = QLineEdit()
        self._nav_search.setPlaceholderText("Search commands...")
        self._nav_search.setStyleSheet(
            f"QLineEdit {{ {_ui_font_rule()} background: transparent; border: none; "
            "color: #F3F3F3; font-size: 12.5px; }}"
        )
        self._nav_search.textChanged.connect(self._filter_nav_items)
        self._nav_search.returnPressed.connect(self._on_search_submitted)
        search_row.addWidget(self._nav_search, 1)

        kbd_hint = QLabel("Ctrl+K")
        kbd_hint.setFixedHeight(20)
        kbd_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        kbd_hint.setStyleSheet(
            f"{_mono_font_rule()} background: #242529; color: #777982; "
            "border: 1px solid #303135; border-radius: 5px; padding: 0 6px; font-size: 9px;"
        )
        search_row.addWidget(kbd_hint)

        nav_layout.addWidget(search_box)
        nav_layout.addSpacing(10)

        # 3. Scrollable Navigation Sections (MAIN MENU & SYSTEM)
        nav_scroll = QScrollArea()
        nav_scroll.setWidgetResizable(True)
        nav_scroll.setFrameShape(QFrame.Shape.NoFrame)
        nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nav_scroll.setStyleSheet("background: transparent;")

        nav_inner = QWidget()
        nav_inner.setStyleSheet("background: transparent;")
        nav_items_col = QVBoxLayout(nav_inner)
        nav_items_col.setContentsMargins(0, 0, 0, 0)
        nav_items_col.setSpacing(2)

        main_specs = [
            ("assistant", "Assistant", "message-square", None, "Return to main conversation"),
            ("workspace", "Workspace", "folder-tree", None, "Inspect directory tree (/tree)"),
            ("git", "Git Inspector", "git-branch", None, "Read-only Git status & diff (/git)"),
            ("scaffold", "Scaffold", "layers", None, "Get folder layout advice (/advise)"),
        ]
        account_specs = [
            ("notifications", "Notifications", "bell", 0, "AFK notification digest (Part 4)"),
            ("status", "Status", "activity", 3, "Runtime status & active agents (/status)"),
        ]

        self._add_nav_section(nav_items_col, "MAIN MENU", main_specs)
        nav_items_col.addSpacing(10)
        self._add_nav_section(nav_items_col, "SYSTEM", account_specs)
        nav_items_col.addStretch()

        nav_scroll.setWidget(nav_inner)
        nav_layout.addWidget(nav_scroll, 1)

        # 4. Bottom User Profile & Workspace Anchor
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: #303135; border: none;")
        nav_layout.addSpacing(8)
        nav_layout.addWidget(divider)
        nav_layout.addSpacing(10)

        profile_card = QFrame()
        profile_card.setObjectName("ProfileCard")
        profile_card.setStyleSheet(
            """
            #ProfileCard {
                background-color: #1C1D20;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        profile_row = QHBoxLayout(profile_card)
        profile_row.setContentsMargins(9, 7, 7, 7)
        profile_row.setSpacing(9)

        username = os.environ.get("USERNAME") or "Developer"
        initials = "".join(p[0].upper() for p in re.split(r"[\s._-]+", username) if p)[:2] or "DK"
        avatar = QLabel(initials)
        avatar.setFixedSize(32, 32)
        avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        avatar.setStyleSheet(
            f"{_ui_font_rule()} background: #292A2D; color: #F3F3F3; "
            "border: 1px solid #3A3C42; border-radius: 16px; font-size: 11px; font-weight: 600;"
        )
        profile_row.addWidget(avatar)

        user_col = QVBoxLayout()
        user_col.setSpacing(1)
        user_name_lbl = QLabel(username)
        user_name_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 12.5px; font-weight: 600; color: #F3F3F3;"
        )
        default_ws = getattr(coordinator, "_default_root", None) or "D:\\winterintern"
        self._user_sub_lbl = QLabel(f"Local · {default_ws}")
        self._user_sub_lbl.setToolTip(f"Active workspace: {default_ws}")
        self._user_sub_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 10.5px; color: #777982;"
        )
        user_col.addWidget(user_name_lbl)
        user_col.addWidget(self._user_sub_lbl)
        profile_row.addLayout(user_col, 1)

        self._profile_menu_btn = QPushButton()
        self._profile_menu_btn.setIcon(get_icon("chevron-down", color="#A1A1AA", size=15))
        self._profile_menu_btn.setIconSize(QSize(15, 15))
        self._profile_menu_btn.setFixedSize(26, 26)
        self._profile_menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._profile_menu_btn.setToolTip("Account & Workspace Options")
        self._profile_menu_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; border-radius: 6px; }"
            "QPushButton:hover { background: #292A2D; }"
        )
        self._profile_menu_btn.clicked.connect(self._show_profile_menu)
        profile_row.addWidget(self._profile_menu_btn)
        nav_layout.addWidget(profile_card)

        split.addWidget(self._nav_panel)

        # ==================== RIGHT MAIN ASSISTANT WORKSPACE (#101112) ====================
        right_pane = QFrame()
        right_pane.setObjectName("AssistantPane")
        right_pane.setStyleSheet(
            """
            #AssistantPane {
                background-color: #101112;
                border: none;
            }
            """
        )
        main = QVBoxLayout(right_pane)
        main.setContentsMargins(6, 4, 6, 4)
        main.setSpacing(6)

        # Top Control Bar (Row 1: Title + Pill Controls)
        # Top Control Bar (Row 1: Title + Mode Selector + Window Controls — never crowds even at 360px)
        header = QHBoxLayout()
        header.setSpacing(7)
        header.setSpacing(6)

        self._nav_expand_btn = QPushButton()
        self._nav_expand_btn.setIcon(get_icon("panel-left", color="#A1A1AA", size=16))
        self._nav_expand_btn.setIconSize(QSize(16, 16))
        self._nav_expand_btn.setFixedSize(28, 28)
        self._nav_expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._nav_expand_btn.setToolTip("Expand navigation sidebar")
        self._nav_expand_btn.clicked.connect(lambda: self.set_nav_expanded(True))
        self._nav_expand_btn.clicked.connect(lambda: self.set_nav_expanded(True, animate=True))
        self._nav_expand_btn.setStyleSheet(
            "QPushButton { background: #1C1D20; border: 1px solid #303135; border-radius: 8px; }"
            "QPushButton:hover { background: #292A2D; border-color: #3E4047; }"
        )
        header.addWidget(self._nav_expand_btn)

        self._view_title = QLabel("Assistant")
        self._view_title.setStyleSheet(
            f"{_ui_font_rule()} font-size: 15px; font-weight: 600; color: #F3F3F3; padding-right: 4px;"
        )
        header.addWidget(self._view_title)

        header.addStretch()

        # Two-Mode Switcher: Text Mode | Voice Mode
        self._imode_frame = QFrame()
        self._imode_frame.setObjectName("InteractionModeBar")
        self._imode_frame.setFixedHeight(28)
        self._imode_frame.setStyleSheet(
            "#InteractionModeBar { background: #151618; border: 1px solid #303135; border-radius: 13px; }"
        )
        imode_lay = QHBoxLayout(self._imode_frame)
        imode_lay.setContentsMargins(2, 2, 2, 2)
        imode_lay.setSpacing(2)

        self._text_mode_btn = QPushButton("Text")
        self._text_mode_btn.setCheckable(True)
        self._text_mode_btn.setFixedHeight(22)
        self._text_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._text_mode_btn.setToolTip("Text Mode: silent keyboard chat with microphone off (/mode text)")
        self._text_mode_btn.clicked.connect(lambda: self.set_interaction_mode("text", emit_signal=True))
        imode_lay.addWidget(self._text_mode_btn)

        self._voice_mode_btn = QPushButton("Voice")
        self._voice_mode_btn.setCheckable(True)
        self._voice_mode_btn.setFixedHeight(22)
        self._voice_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._voice_mode_btn.setToolTip(
            "Voice Mode: hands-free WASAPI Shared Mic + AI STT + spoken replies + full command parity (/mode voice)"
        )
        self._voice_mode_btn.clicked.connect(lambda: self.set_interaction_mode("voice", emit_signal=True))
        imode_lay.addWidget(self._voice_mode_btn)
        header.addWidget(self._imode_frame)

        self._mode_combo = _PillComboBox()
        self._mode_combo.addItems(["auto", "local", "cloud"])
        idx = self._mode_combo.findText(default_mode)
        if idx >= 0:
            self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.setFixedHeight(27)
        self._mode_combo.setFixedWidth(84)
        self._mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_combo.setToolTip("Routing mode (auto / local / cloud)")
        self._mode_combo.currentTextChanged.connect(self._on_routing_mode_changed)
        self._mode_combo.setStyleSheet(
            f"QComboBox {{ {_ui_font_rule()} background: #1C1D20; color: #F3F3F3; "
            "border: 1px solid #303135; border-radius: 13px; padding: 2px 24px 2px 12px; "
            "font-size: 11px; font-weight: 500; }}"
            "QComboBox:hover { background: #25262B; border-color: #3E4047; }"
            "QComboBox::drop-down { width: 20px; border: none; }"
            "QComboBox::down-arrow { image: none; width: 0px; height: 0px; }"
            "QComboBox QAbstractItemView { background: #1C1D20; color: #F3F3F3; "
            "border: 1px solid #303135; border-radius: 8px; selection-background-color: #292A2D; padding: 3px; }"
        )
        header.addWidget(self._mode_combo)

        self._clear_btn = QPushButton()
        self._clear_btn.setIcon(get_icon("rotate-ccw", color="#A1A1AA", size=14))
        self._clear_btn.setIconSize(QSize(14, 14))
        self._clear_btn.setFixedSize(28, 28)
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.setToolTip("Clear conversation (Ctrl+L)")
        self._clear_btn.clicked.connect(self.clear_conversation)
        self._clear_btn.setStyleSheet(
            "QPushButton { background: #1C1D20; border: 1px solid #303135; border-radius: 14px; }"
            "QPushButton:hover { background: #292A2D; border-color: #3E4047; }"
        )
        header.addWidget(self._clear_btn)

        self._pin_btn = QPushButton()
        self._pin_btn.setIcon(get_icon("pin", color="#A1A1AA", size=14))
        self._pin_btn.setIconSize(QSize(14, 14))
        self._pin_btn.setCheckable(True)
        self._pin_btn.setFixedSize(28, 28)
        self._pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pin_btn.setToolTip("Pin sidebar open")
        self._pin_btn.clicked.connect(self._on_pin_toggled)
        self._pin_btn.setStyleSheet(
            "QPushButton { background: #1C1D20; border: 1px solid #303135; border-radius: 14px; }"
            "QPushButton:hover { background: #292A2D; border-color: #3E4047; }"
            "QPushButton:checked { background: #292A2D; border-color: #4C7DFF; }"
        )
        header.addWidget(self._pin_btn)

        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setFixedHeight(28)
        self._stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stop_btn.setToolTip("Emergency Stop: terminate active tasks/subprocesses and stop speech (Esc)")
        self._stop_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #211719; color: #FCA5A5; "
            "border: 1px solid #4B282E; border-radius: 9px; padding: 0 8px; font-size: 10px; font-weight: 600; }"
            "QPushButton:hover { background: #2A191D; border-color: #F87171; }"
        )
        self._stop_btn.clicked.connect(self.emergency_stop)
        header.addWidget(self._stop_btn)

        close_btn = QPushButton()
        close_btn.setIcon(get_icon("x", color="#A1A1AA", size=14))
        close_btn.setIconSize(QSize(14, 14))
        close_btn.setFixedSize(28, 28)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setToolTip("Collapse sidebar (Esc)")
        close_btn.clicked.connect(self.collapse_requested.emit)
        close_btn.setStyleSheet(
            "QPushButton { background: #1C1D20; border: 1px solid #303135; border-radius: 14px; }"
            "QPushButton:hover { background: #292A2D; border-color: #3E4047; }"
        )
        header.addWidget(close_btn)

        self._quit_btn = QPushButton()
        self._quit_btn.setIcon(get_icon("power", color="#FCA5A5", size=14))
        self._quit_btn.setIconSize(QSize(14, 14))
        self._quit_btn.setFixedSize(28, 28)
        self._quit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._quit_btn.setToolTip("Terminate Sidekick completely (or say 'Hey Sidekick switch off')")
        self._quit_btn.clicked.connect(self.quit_requested.emit)
        self._quit_btn.setStyleSheet(
            "QPushButton { background: #211719; border: 1px solid #4B282E; border-radius: 14px; }"
            "QPushButton:hover { background: #3B181E; border-color: #EF4444; }"
        )
        header.addWidget(self._quit_btn)
        main.addLayout(header)

        # Top Control Bar (Row 2: Telemetry/Status Strip — hidden by default for a clean, clutter-free UI)
        self._stats_bar = QWidget()
        self._stats_bar.setStyleSheet("background: transparent;")
        capture_bar = QHBoxLayout(self._stats_bar)
        capture_bar.setContentsMargins(0, 0, 0, 0)
        capture_bar.setSpacing(4)

        self._model_badge = QLabel("Local · local-rules")
        mr = getattr(coordinator, "model_router", None)
        if mr is not None:
            default_m = getattr(mr, "default_local_model", "local-llm")
            self._model_badge.setText(f"Local · {default_m}")
        self._model_badge.setStyleSheet(self._header_pill_style("#A1A1AA", "#303135"))
        capture_bar.addWidget(self._model_badge)

        self._vram_badge = QLabel("VRAM: —")
        self._vram_badge.setStyleSheet(self._header_pill_style("#777982", "#303135"))
        capture_bar.addWidget(self._vram_badge)

        self._eye_indicator = QLabel("EYE: OFF")
        self._mic_indicator = QLabel("MIC: OFF")
        self._target_indicator = QLabel("Target: Auto")
        self._target_indicator.setStyleSheet(
            f"{_mono_font_rule()} background: #151618; color: #777982; "
            "border: 1px solid #2A2B30; border-radius: 10px; padding: 2px 5px; font-size: 9px;"
        )
        capture_bar.addWidget(self._eye_indicator)
        capture_bar.addWidget(self._mic_indicator)
        capture_bar.addStretch()
        capture_bar.addWidget(self._target_indicator)
        self._stats_bar.setVisible(self._show_status_strip)
        main.addWidget(self._stats_bar)

        header_sep = QFrame()
        header_sep.setFixedHeight(1)
        header_sep.setStyleSheet("background-color: #26272B; border: none;")
        main.addWidget(header_sep)

        # Collapsible Trace / Debug Panel
        trace_wrapper = QFrame()
        trace_wrapper.setObjectName("TracePanel")
        trace_wrapper.setStyleSheet(
            """
            #TracePanel {
                background-color: #151618;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        trace_vbox = QVBoxLayout(trace_wrapper)
        trace_vbox.setContentsMargins(0, 0, 0, 0)
        trace_vbox.setSpacing(0)

        self._trace_toggle_btn = QPushButton()
        self._trace_toggle_btn.setObjectName("TraceToggleBtn")
        self._trace_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._trace_toggle_btn.setToolTip("Expand or collapse execution trace")
        self._trace_toggle_btn.setFixedHeight(30)
        self._trace_toggle_btn.setStyleSheet(
            "QPushButton#TraceToggleBtn { background: transparent; border: none; border-radius: 10px; text-align: left; }"
            "QPushButton#TraceToggleBtn:hover { background: #1C1D20; }"
        )
        self._trace_toggle_btn.clicked.connect(self._toggle_trace_panel)

        trace_hdr_lay = QHBoxLayout(self._trace_toggle_btn)
        trace_hdr_lay.setContentsMargins(10, 0, 10, 0)
        trace_hdr_lay.setSpacing(7)

        trace_ico = QLabel()
        trace_ico.setFixedSize(13, 13)
        trace_ico.setPixmap(render_pixmap("terminal", color="#777982", size=13))
        trace_ico.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        trace_hdr_lay.addWidget(trace_ico)

        self._trace_summary_lbl = QLabel("Trace: Ready · Eye: Off · Mic: Off")
        self._trace_summary_lbl.setMinimumWidth(0)
        self._trace_summary_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._trace_summary_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._trace_summary_lbl.setStyleSheet(
            f"{_mono_font_rule()} color: #777982; font-size: 10px; background: transparent; border: none;"
        )
        trace_hdr_lay.addWidget(self._trace_summary_lbl, 1)

        self._trace_chevron = QLabel()
        self._trace_chevron.setFixedSize(14, 14)
        self._trace_chevron.setPixmap(render_pixmap("chevron-right", color="#777982", size=14))
        self._trace_chevron.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        trace_hdr_lay.addWidget(self._trace_chevron)

        trace_vbox.addWidget(self._trace_toggle_btn)

        self._trace_container = QFrame()
        self._trace_container.setVisible(False)
        self._trace_container.setStyleSheet(
            "QFrame { background: transparent; border: none; border-top: 1px solid #26272B; }"
        )
        trace_body_lay = QVBoxLayout(self._trace_container)
        trace_body_lay.setContentsMargins(10, 7, 10, 8)
        trace_body_lay.setSpacing(0)

        self._trace_label = QLabel("Trace: Ready · Eye: Off · Mic: Off")
        self._trace_label.setWordWrap(True)
        self._trace_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._trace_label.setStyleSheet(
            f"{_mono_font_rule()} color: #A1A1AA; font-size: 10.5px; background: transparent; border: none;"
        )
        trace_body_lay.addWidget(self._trace_label)
        trace_vbox.addWidget(self._trace_container)
        main.addWidget(trace_wrapper)

        # Collapsible Quick Tools Row (keeps Gmail / GitHub / Files bars out of the way so chat stays spacious)
        self._tools_toggle_bar = QFrame()
        self._tools_toggle_bar.setObjectName("QuickToolsToggleBar")
        self._tools_toggle_bar.setFixedHeight(28)
        self._tools_toggle_bar.setStyleSheet(
            "#QuickToolsToggleBar { background: #141518; border: 1px solid #26272D; border-radius: 9px; }"
        )
        tt_row = QHBoxLayout(self._tools_toggle_bar)
        tt_row.setContentsMargins(9, 0, 7, 0)
        tt_row.setSpacing(6)

        tt_lbl = QLabel("Quick Tools · Gmail · Drive · GitHub · Files")
        tt_lbl.setStyleSheet(f"{_ui_font_rule()} color: #8E9099; font-size: 10.5px; font-weight: 500;")
        tt_row.addWidget(tt_lbl)
        tt_row.addStretch()

        self._tools_toggle_btn = QPushButton("Show ▾")
        self._tools_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tools_toggle_btn.setFixedHeight(20)
        self._tools_toggle_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 6px; padding: 0 8px; font-size: 10px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._tools_toggle_btn.clicked.connect(self._toggle_quick_tools)
        tt_row.addWidget(self._tools_toggle_btn)
        self._tools_toggle_bar.setVisible(False)
        main.addWidget(self._tools_toggle_bar)

        # Compact Gmail Integration Strip (Connect Gmail / Test Connection / Inbox / Disconnect)
        self._gmail_bar = QFrame()
        self._gmail_bar.setObjectName("GmailBar")
        self._gmail_bar.setStyleSheet(
            """
            #GmailBar {
                background-color: #151618;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        gm_flow = _FlowLayout(self._gmail_bar, h_spacing=6, v_spacing=4)
        gm_flow.setContentsMargins(10, 5, 10, 5)

        gm_status_wrap = QWidget()
        gm_status_wrap.setStyleSheet("background: transparent;")
        gm_st_row = QHBoxLayout(gm_status_wrap)
        gm_st_row.setContentsMargins(0, 2, 4, 2)
        gm_st_row.setSpacing(6)
        self._gmail_icon_lbl = QLabel()
        self._gmail_icon_lbl.setFixedSize(13, 13)
        self._gmail_icon_lbl.setPixmap(render_pixmap("mail", color="#777982", size=13))
        gm_st_row.addWidget(self._gmail_icon_lbl)
        self._gmail_status_lbl = QLabel("Gmail · Not connected")
        self._gmail_status_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
        )
        gm_st_row.addWidget(self._gmail_status_lbl)
        gm_flow.addWidget(gm_status_wrap)

        self._gmail_connect_btn = QPushButton("Connect Gmail")
        self._gmail_connect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gmail_connect_btn.setToolTip("Authorize Gmail read-only via Google Desktop OAuth")
        self._gmail_connect_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._gmail_connect_btn.clicked.connect(lambda: self.submit_text("/gmail connect"))
        gm_flow.addWidget(self._gmail_connect_btn)

        self._gmail_test_btn = QPushButton("Test Connection")
        self._gmail_test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gmail_test_btn.setToolTip("Verify Gmail token by retrieving Gmail labels")
        self._gmail_test_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #E4E4E7; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._gmail_test_btn.clicked.connect(lambda: self.submit_text("/gmail test"))
        gm_flow.addWidget(self._gmail_test_btn)

        self._gmail_inbox_btn = QPushButton("Emails")
        self._gmail_inbox_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gmail_inbox_btn.setToolTip("List recent emails (/gmail list)")
        self._gmail_inbox_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._gmail_inbox_btn.clicked.connect(lambda: self.submit_text("/gmail list"))
        gm_flow.addWidget(self._gmail_inbox_btn)

        self._gmail_disconnect_btn = QPushButton("Disconnect")
        self._gmail_disconnect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gmail_disconnect_btn.setToolTip("Remove Gmail OAuth tokens from Windows Credential Manager")
        self._gmail_disconnect_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #FCA5A5; "
            "border: 1px solid #4B282E; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #2A191D; border-color: #F87171; }"
        )
        self._gmail_disconnect_btn.clicked.connect(lambda: self.submit_text("/gmail disconnect"))
        self._gmail_disconnect_btn.setVisible(False)
        gm_flow.addWidget(self._gmail_disconnect_btn)

        reg = getattr(coordinator, "_registry", None)
        gm_agent = reg.get_agent("gmail") if reg is not None else None
        self._gmail_bar.setVisible(gm_agent is not None)
        main.addWidget(self._gmail_bar)
        if gm_agent is not None and hasattr(gm_agent, "gmail_service") and _animations_enabled():
            try:
                self.set_gmail_connected(bool(gm_agent.gmail_service.has_stored_token()))
            except Exception:
                pass

        # Compact Google Drive Strip (Connect Drive / Test / Files / Disconnect)
        self._gdrive_bar = QFrame()
        self._gdrive_bar.setObjectName("GDriveBar")
        self._gdrive_bar.setStyleSheet(
            """
            #GDriveBar {
                background-color: #151618;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        gd_flow = _FlowLayout(self._gdrive_bar, h_spacing=6, v_spacing=4)
        gd_flow.setContentsMargins(10, 5, 10, 5)

        gd_st_wrap = QWidget()
        gd_st_wrap.setStyleSheet("background: transparent;")
        gd_st_row = QHBoxLayout(gd_st_wrap)
        gd_st_row.setContentsMargins(0, 2, 4, 2)
        gd_st_row.setSpacing(6)
        self._gdrive_icon_lbl = QLabel()
        self._gdrive_icon_lbl.setFixedSize(13, 13)
        self._gdrive_icon_lbl.setPixmap(render_pixmap("folder-tree", color="#777982", size=13))
        gd_st_row.addWidget(self._gdrive_icon_lbl)
        self._gdrive_status_lbl = QLabel("Drive · Not connected")
        self._gdrive_status_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
        )
        gd_st_row.addWidget(self._gdrive_status_lbl)
        gd_flow.addWidget(gd_st_wrap)

        self._gdrive_connect_btn = QPushButton("Connect Drive")
        self._gdrive_connect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gdrive_connect_btn.setToolTip("Authorize Google Drive (read, edit, share) via Google Desktop OAuth")
        self._gdrive_connect_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._gdrive_connect_btn.clicked.connect(lambda: self.submit_text("/drive connect"))
        gd_flow.addWidget(self._gdrive_connect_btn)

        self._gdrive_test_btn = QPushButton("Test Drive")
        self._gdrive_test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gdrive_test_btn.setToolTip("Verify Google Drive API quota & token (/drive test)")
        self._gdrive_test_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #E4E4E7; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._gdrive_test_btn.clicked.connect(lambda: self.submit_text("/drive test"))
        gd_flow.addWidget(self._gdrive_test_btn)

        self._gdrive_files_btn = QPushButton("Files")
        self._gdrive_files_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gdrive_files_btn.setToolTip("List Google Drive files (/drive ls)")
        self._gdrive_files_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._gdrive_files_btn.clicked.connect(lambda: self.submit_text("/drive ls"))
        gd_flow.addWidget(self._gdrive_files_btn)

        self._gdrive_disconnect_btn = QPushButton("Disconnect")
        self._gdrive_disconnect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gdrive_disconnect_btn.setToolTip("Remove Google Drive OAuth tokens from Windows Credential Manager")
        self._gdrive_disconnect_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #FCA5A5; "
            "border: 1px solid #4B282E; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #2A191D; border-color: #F87171; }"
        )
        self._gdrive_disconnect_btn.clicked.connect(lambda: self.submit_text("/drive disconnect"))
        self._gdrive_disconnect_btn.setVisible(False)
        gd_flow.addWidget(self._gdrive_disconnect_btn)

        gd_agent = reg.get_agent("gdrive") if reg is not None else None
        self._gdrive_bar.setVisible(gd_agent is not None)
        main.addWidget(self._gdrive_bar)
        if gd_agent is not None and hasattr(gd_agent, "gdrive_service") and _animations_enabled():
            try:
                self.set_gdrive_connected(bool(gd_agent.gdrive_service.has_stored_token()))
            except Exception:
                pass

        # Compact GitHub CLI Dashboard Strip (Dashboard / Repos / Issues / PRs / Status)
        self._github_bar = QFrame()
        self._github_bar.setObjectName("GitHubBar")
        self._github_bar.setStyleSheet(
            """
            #GitHubBar {
                background-color: #151618;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        gh_flow = _FlowLayout(self._github_bar, h_spacing=6, v_spacing=4)
        gh_flow.setContentsMargins(10, 5, 10, 5)

        gh_st_wrap = QWidget()
        gh_st_wrap.setStyleSheet("background: transparent;")
        gh_st_row = QHBoxLayout(gh_st_wrap)
        gh_st_row.setContentsMargins(0, 2, 4, 2)
        gh_st_row.setSpacing(6)
        self._github_icon_lbl = QLabel()
        self._github_icon_lbl.setFixedSize(13, 13)
        self._github_icon_lbl.setPixmap(render_pixmap("github", color="#A1A1AA", size=13))
        gh_st_row.addWidget(self._github_icon_lbl)
        self._github_status_lbl = QLabel("GitHub · gh CLI")
        self._github_status_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
        )
        gh_st_row.addWidget(self._github_status_lbl)
        gh_flow.addWidget(gh_st_wrap)

        self._github_dash_btn = QPushButton("Dashboard")
        self._github_dash_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_dash_btn.setToolTip("Open interactive GitHub Dashboard (/gh dashboard)")
        self._github_dash_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._github_dash_btn.clicked.connect(lambda: self.submit_text("/gh dashboard"))
        gh_flow.addWidget(self._github_dash_btn)

        self._github_repos_btn = QPushButton("Repos")
        self._github_repos_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_repos_btn.setToolTip("List personal & private GitHub repositories (/gh repos)")
        self._github_repos_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #E4E4E7; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._github_repos_btn.clicked.connect(lambda: self.submit_text("/gh repos"))
        gh_flow.addWidget(self._github_repos_btn)

        self._github_issues_btn = QPushButton("Issues")
        self._github_issues_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_issues_btn.setToolTip("List open issues (/gh issues)")
        self._github_issues_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._github_issues_btn.clicked.connect(lambda: self.submit_text("/gh issues"))
        gh_flow.addWidget(self._github_issues_btn)

        self._github_prs_btn = QPushButton("PRs")
        self._github_prs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_prs_btn.setToolTip("List open pull requests (/gh prs)")
        self._github_prs_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._github_prs_btn.clicked.connect(lambda: self.submit_text("/gh prs"))
        gh_flow.addWidget(self._github_prs_btn)

        self._github_status_btn = QPushButton("Status")
        self._github_status_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_status_btn.setToolTip("Verify gh CLI version & auth status (/gh status)")
        self._github_status_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._github_status_btn.clicked.connect(lambda: self.submit_text("/gh status"))
        gh_flow.addWidget(self._github_status_btn)

        self._github_publish_btn = QPushButton("Publish Folder")
        self._github_publish_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_publish_btn.setToolTip("Pick any D:\\ folder and publish it directly to GitHub (/gh publish)")
        self._github_publish_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1E293B; color: #93C5FD; "
            "border: 1px solid #3B82F6; border-radius: 7px; padding: 3px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #263856; color: #FFFFFF; border-color: #4C7DFF; }"
        )
        self._github_publish_btn.clicked.connect(self._on_github_publish_folder_clicked)
        gh_flow.addWidget(self._github_publish_btn)

        gh_agent = reg.get_agent("github") if reg is not None else None
        self._github_bar.setVisible(gh_agent is not None)
        main.addWidget(self._github_bar)

        # Compact 3-Access-Level File Explorer Strip (Drives / Browse / Downloads / Storage / Undo / Policy)
        self._fs_bar = QFrame()
        self._fs_bar.setObjectName("FileSystemBar")
        self._fs_bar.setStyleSheet(
            """
            #FileSystemBar {
                background-color: #151618;
                border: 1px solid #2A2B30;
                border-radius: 10px;
            }
            """
        )
        fs_flow = _FlowLayout(self._fs_bar, h_spacing=6, v_spacing=4)
        fs_flow.setContentsMargins(10, 5, 10, 5)

        fs_st_wrap = QWidget()
        fs_st_wrap.setStyleSheet("background: transparent;")
        fs_st_row = QHBoxLayout(fs_st_wrap)
        fs_st_row.setContentsMargins(0, 2, 4, 2)
        fs_st_row.setSpacing(6)
        fs_ico = QLabel()
        fs_ico.setFixedSize(13, 13)
        fs_ico.setPixmap(render_pixmap("folder-tree", color="#22C55E", size=13))
        fs_st_row.addWidget(fs_ico)
        self._fs_status_lbl = QLabel("Files · 3-Level Guard")
        self._fs_status_lbl.setStyleSheet(
            f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
        )
        fs_st_row.addWidget(self._fs_status_lbl)
        fs_flow.addWidget(fs_st_wrap)

        self._fs_browse_btn = QPushButton("Browse")
        self._fs_browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_browse_btn.setToolTip("Browse active directory (/fs ls)")
        self._fs_browse_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #E4E4E7; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._fs_browse_btn.clicked.connect(lambda: self.submit_text("/fs ls"))
        fs_flow.addWidget(self._fs_browse_btn)

        self._fs_drives_btn = QPushButton("Drives")
        self._fs_drives_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_drives_btn.setToolTip("Show all drives & free storage (/fs storage)")
        self._fs_drives_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._fs_drives_btn.clicked.connect(lambda: self.submit_text("/fs storage"))
        fs_flow.addWidget(self._fs_drives_btn)

        self._fs_downloads_btn = QPushButton("Downloads")
        self._fs_downloads_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_downloads_btn.setToolTip("Browse Downloads folder (/fs ls Downloads)")
        self._fs_downloads_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._fs_downloads_btn.clicked.connect(lambda: self.submit_text("/fs ls Downloads"))
        fs_flow.addWidget(self._fs_downloads_btn)

        self._fs_undo_btn = QPushButton("Undo")
        self._fs_undo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_undo_btn.setToolTip("Undo last Sidekick file operation (/fs undo)")
        self._fs_undo_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._fs_undo_btn.clicked.connect(lambda: self.submit_text("/fs undo"))
        fs_flow.addWidget(self._fs_undo_btn)

        self._fs_policy_btn = QPushButton("Access Levels")
        self._fs_policy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_policy_btn.setToolTip("Inspect 3-Level Filesystem Access Policy (/fs policy)")
        self._fs_policy_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #86EFAC; "
            "border: 1px solid #166534; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #14532D; color: #FFFFFF; border-color: #22C55E; }"
        )
        self._fs_policy_btn.clicked.connect(lambda: self.submit_text("/fs policy"))
        fs_flow.addWidget(self._fs_policy_btn)

        fs_agent = reg.get_agent("filesystem") if reg is not None else None
        self._fs_bar.setVisible(fs_agent is not None)
        main.addWidget(self._fs_bar)

        # Clean Gemini-style Animated Voice Stage (shown only in Voice Mode — zero clutter!)
        self._voice_stage = VoiceModeStage()
        self._voice_stage.orb_clicked.connect(self._on_voice_orb_clicked)
        self._voice_stage.switch_to_text_requested.connect(
            lambda: self.set_interaction_mode("text", emit_signal=True)
        )
        self._voice_stage.decision_requested.connect(self._on_voice_stage_decision)
        self._voice_stage.setVisible(self._interaction_mode == "voice")
        main.addWidget(self._voice_stage)

        # Scrollable Chat & Cards Feed
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet("background: transparent;")

        self._feed_widget = QWidget()
        self._feed_widget.setStyleSheet("background: transparent;")
        self._feed_layout = QVBoxLayout(self._feed_widget)
        self._feed_layout.setContentsMargins(2, 2, 6, 4)
        self._feed_layout.setSpacing(8)
        self._feed_layout.addStretch()

        self._scroll.setWidget(self._feed_widget)
        main.addWidget(self._scroll, 1)

        # Animated 3-dot working indicator (outside feed layout so bubble counts stay exact)
        self._working_bar = _WorkingBar()
        main.addWidget(self._working_bar)

        # Attached Screenshot Preview Bar (appears ONLY when the user pastes Ctrl+V or drops an image!)
        self._attach_bar = QFrame()
        self._attach_bar.setObjectName("AttachPreviewBar")
        self._attach_bar.setStyleSheet(
            "#AttachPreviewBar { background: #171920; border: 1px solid #354160; border-radius: 10px; }"
        )
        att_row = QHBoxLayout(self._attach_bar)
        att_row.setContentsMargins(8, 5, 8, 5)
        att_row.setSpacing(8)

        self._attach_thumb = QLabel()
        self._attach_thumb.setFixedSize(44, 30)
        self._attach_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._attach_thumb.setStyleSheet(
            "background: #101112; border: 1px solid #303135; border-radius: 5px;"
        )
        att_row.addWidget(self._attach_thumb)

        self._attach_label = QLabel("Screenshot attached — press Enter or type a question")
        self._attach_label.setStyleSheet(
            f"{_ui_font_rule()} color: #E4E4E7; font-size: 11px; font-weight: 500;"
        )
        att_row.addWidget(self._attach_label, 1)

        self._attach_clear_btn = QPushButton()
        self._attach_clear_btn.setIcon(get_icon("x", color="#A1A1AA", size=12))
        self._attach_clear_btn.setIconSize(QSize(12, 12))
        self._attach_clear_btn.setFixedSize(22, 22)
        self._attach_clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._attach_clear_btn.setToolTip("Remove attached screenshot")
        self._attach_clear_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; border-radius: 6px; }"
            "QPushButton:hover { background: #292A2D; }"
        )
        self._attach_clear_btn.clicked.connect(self.clear_attached_image)
        att_row.addWidget(self._attach_clear_btn)
        self._attach_bar.setVisible(False)
        main.addWidget(self._attach_bar)

        # Refined Rounded Premium Composer (#1C1D20)
        composer_frame = QFrame()
        composer_frame.setObjectName("ComposerFrame")
        composer_frame.setFixedHeight(48)
        composer_frame.setStyleSheet(
            """
            #ComposerFrame {
                background-color: #1C1D20;
                border: 1px solid #303135;
                border-radius: 13px;
            }
            #ComposerFrame:focus-within {
                border-color: #4C7DFF;
            }
            """
        )
        input_row = QHBoxLayout(composer_frame)
        input_row.setContentsMargins(10, 6, 7, 6)
        input_row.setSpacing(7)

        self._attach_img_btn = QPushButton()
        self._attach_img_btn.setIcon(get_icon("image", color="#A1A1AA", size=15))
        self._attach_img_btn.setIconSize(QSize(15, 15))
        self._attach_img_btn.setFixedSize(30, 30)
        self._attach_img_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._attach_img_btn.setToolTip("Paste screenshot from clipboard (Ctrl+V) or attach an image file")
        self._attach_img_btn.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid transparent; border-radius: 8px; }"
            "QPushButton:hover { background: #292A2D; border-color: #3E4047; }"
        )
        self._attach_img_btn.clicked.connect(self._on_attach_image_clicked)
        input_row.addWidget(self._attach_img_btn)

        self._input = _CommandLineEdit()
        self._input.setPlaceholderText("Ask Sidekick anything, or paste a screenshot (Ctrl+V)...")
        self._input.setStyleSheet(
            f"QLineEdit {{ {_ui_font_rule()} background: transparent; color: #F3F3F3; "
            "border: none; padding: 0; font-size: 13px; }}"
        )
        self._input.returnPressed.connect(self._on_send_clicked)
        self._input.image_pasted.connect(self.attach_pasted_image)
        self._input.image_file_pasted.connect(self.attach_image_file)
        input_row.addWidget(self._input, 1)

        self._talk_btn = QPushButton("Talk")
        self._talk_btn.setCheckable(True)
        self._talk_btn.setFixedHeight(34)
        self._talk_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._talk_btn.setToolTip("Click to speak a voice command (auto-stops on silence, or click again to stop)")
        self._talk_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 9px; padding: 0 9px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { color: #F3F3F3; border-color: #4C7DFF; }"
            "QPushButton:checked { color: #FFFFFF; border-color: #4C7DFF; background: #1E293B; font-weight: 600; }"
        )
        self._talk_btn.clicked.connect(self._on_talk_toggled)
        input_row.addWidget(self._talk_btn)

        self._read_btn = QPushButton("Read")
        self._read_btn.setCheckable(True)
        self._read_btn.setFixedHeight(34)
        self._read_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._read_btn.setToolTip("Read typed replies aloud")
        self._read_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #1C1D20; color: #A1A1AA; "
            "border: 1px solid #303135; border-radius: 9px; padding: 0 8px; font-size: 11px; }"
            "QPushButton:checked { color: #FFFFFF; border-color: #4C7DFF; background: #292A2D; }"
        )
        self._read_btn.toggled.connect(self._on_readout_toggled)
        input_row.addWidget(self._read_btn)

        send_btn = QPushButton("Send")
        send_btn.setIcon(get_icon("send", color="#FFFFFF", size=14))
        send_btn.setIconSize(QSize(14, 14))
        send_btn.setFixedHeight(34)
        send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        send_btn.setStyleSheet(
            f"QPushButton {{ {_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; "
            "border: none; border-radius: 9px; padding: 0 14px; font-size: 12px; font-weight: 600; }}"
            "QPushButton:hover { background: #3D6CEB; }"
            "QPushButton:pressed { background: #345FD6; }"
        )
        send_btn.clicked.connect(self._on_send_clicked)
        input_row.addWidget(send_btn)
        main.addWidget(composer_frame)

        # Quiet Footer Shortcuts + Subtle Resize Grip
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(4, 0, 0, 0)
        footer_hint = QLabel("Enter send  ·  ↑↓ history  ·  Ctrl+K search  ·  Ctrl+L clear  ·  Esc stop/close")
        footer_hint.setStyleSheet(f"{_ui_font_rule()} font-size: 10px; color: #777982;")
        footer_row.addWidget(footer_hint)
        footer_row.addStretch()
        grip = QSizeGrip(self)
        grip.setFixedSize(12, 12)
        grip.setStyleSheet("background: transparent;")
        footer_row.addWidget(grip)
        main.addLayout(footer_row)

        split.addWidget(right_pane, 1)

        self._eye_state = False
        self._mic_state = False
        self.set_nav_expanded(self._nav_expanded)
        self._set_active_nav("assistant")
        self._refresh_interaction_mode_styles()
        self._refresh_capture_badges()
        self._append_welcome_message()

    @staticmethod
    def _header_pill_style(fg: str, border: str, *, bg: str = "#1C1D20", weight: str = "500") -> str:
        return (
            f"{_ui_font_rule()} background: {bg}; color: {fg}; "
            f"border: 1px solid {border}; border-radius: 10px; padding: 2px 7px; "
            f"font-size: 9.5px; font-weight: {weight};"
        )

    def _set_trace_text(self, text: str) -> None:
        self._trace_label.setText(text)
        flat = " ".join(text.split())
        preview = flat if len(flat) <= 58 else (flat[:55] + "...")
        self._trace_summary_lbl.setText(preview)

    _STARTER_CHIPS: list[tuple[str, str]] = [
        ("YouTube in Brave", "open youtube in brave"),
        ("Check Git", "check my git changes"),
        ("Inspect D:\\", "what's on D drive?"),
        ("Find a file", "find plan"),
        ("What can you do?", "what can you do?"),
    ]

    def _append_welcome_message(self) -> None:
        self._append_bubble(
            "Sidekick",
            "Hey! I'm Sidekick. Tell me in plain English what you'd like to do — like `open youtube in brave`, `play blinding lights on spotify`, `find plan`, or `check my git changes`.",
            is_user=False,
            quick_chips=self._STARTER_CHIPS,
        )

    def clear_conversation(self) -> None:
        """Clear the chat feed, reset coordinator turn memory if supported, and restore starter chips."""
        self._turn_anchor_widget = None
        self._latest_research_card = None
        while self._feed_layout.count() > 1:
            item = self._feed_layout.takeAt(0)
            if item is not None:
                w = item.widget()
                if w is not None:
                    w.setParent(None)
                    w.deleteLater()
        if hasattr(self._coordinator, "clear_history"):
            try:
                self._coordinator.clear_history()
            except Exception:
                pass
        self._working_bar.stop_working()
        self._set_trace_text("Trace: Ready · Eye: Off · Mic: Off")
        self._set_active_nav("assistant")
        self._append_welcome_message()
        self._input.setFocus()

    def play_open_animation(self) -> None:
        """Play a crisp 135ms fade-in animation when the drawer opens on a live display."""
        if not _animations_enabled():
            self.setWindowOpacity(1.0)
            return
        if self._fade_anim is not None:
            self._fade_anim.stop()
        self.setWindowOpacity(0.0)
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(135)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim = anim
        anim.start()

    def _toggle_trace_panel(self) -> None:
        self.set_trace_expanded(not self._trace_expanded, animate=True)

    def set_trace_expanded(self, expanded: bool, *, animate: bool = False) -> None:
        """Expand or collapse the trace/debug panel with optional smooth slide animation."""
        self._trace_expanded = expanded
        icon_name = "chevron-down" if expanded else "chevron-right"
        self._trace_chevron.setPixmap(render_pixmap(icon_name, color="#A1A1AA" if expanded else "#777982", size=14))

        if self._trace_anim is not None:
            self._trace_anim.stop()
            self._trace_anim = None

        if not animate or not _animations_enabled() or not self.isVisible():
            self._trace_container.setMaximumHeight(16777215 if expanded else 0)
            self._trace_container.setVisible(expanded)
            return

        if expanded:
            self._trace_container.setMaximumHeight(16777215)
            self._trace_container.setVisible(True)
            target_h = max(32, self._trace_container.sizeHint().height())
            self._trace_container.setMaximumHeight(0)
            anim = QPropertyAnimation(self._trace_container, b"maximumHeight", self)
            anim.setDuration(130)
            anim.setStartValue(0)
            anim.setEndValue(target_h)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.finished.connect(lambda: self._trace_container.setMaximumHeight(16777215))
            self._trace_anim = anim
            anim.start()
        else:
            start_h = max(0, self._trace_container.height())
            anim = QPropertyAnimation(self._trace_container, b"maximumHeight", self)
            anim.setDuration(120)
            anim.setStartValue(start_h)
            anim.setEndValue(0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.finished.connect(lambda: self._trace_container.setVisible(False))
            self._trace_anim = anim
            anim.start()

    def _add_nav_section(
        self,
        parent_layout: QVBoxLayout,
        heading: str,
        specs: list[tuple[str, str, str, int | None, str]],
    ) -> None:
        hdr = QLabel(heading)
        hdr.setStyleSheet(
            f"{_ui_font_rule()} font-size: 10.5px; font-weight: 700; "
            "color: #777982; letter-spacing: 0.9px; padding: 4px 11px;"
        )
        parent_layout.addWidget(hdr)

        section_buttons: list[NavItemButton] = []
        for item_id, label, icon_name, badge, tip in specs:
            btn = NavItemButton(item_id, label, icon_name, badge_count=badge, tooltip=tip)
            btn.clicked.connect(self._on_nav_clicked)
            self._nav_items[item_id] = btn
            section_buttons.append(btn)
            parent_layout.addWidget(btn)

        self._section_labels.append((hdr, section_buttons))

    def set_nav_expanded(self, expanded: bool, *, animate: bool = False) -> None:
        """Show or collapse the left rounded navigation sidebar with optional smooth slide."""
        self._nav_expanded = expanded
        self._nav_target_width = 270 if self.width() >= 710 else 244

        if self._nav_anim is not None:
            self._nav_anim.stop()
            self._nav_anim = None

        if not animate or not _animations_enabled() or not self.isVisible():
            self._nav_panel.setMinimumWidth(self._nav_target_width if expanded else 0)
            self._nav_panel.setMaximumWidth(self._nav_target_width if expanded else 0)
            self._nav_panel.setVisible(expanded)
            self._nav_expand_btn.setVisible(not expanded)
            return

        if expanded:
            self._nav_expand_btn.setVisible(False)
            self._nav_panel.setMinimumWidth(0)
            self._nav_panel.setMaximumWidth(0)
            self._nav_panel.setVisible(True)
            anim = QPropertyAnimation(self._nav_panel, b"maximumWidth", self)
            anim.setDuration(150)
            anim.setStartValue(0)
            anim.setEndValue(self._nav_target_width)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            def _finish_expand() -> None:
                self._nav_panel.setMinimumWidth(self._nav_target_width)
                self._nav_panel.setMaximumWidth(self._nav_target_width)

            anim.finished.connect(_finish_expand)
            self._nav_anim = anim
            anim.start()
        else:
            start_w = max(0, self._nav_panel.width())
            self._nav_panel.setMinimumWidth(0)
            anim = QPropertyAnimation(self._nav_panel, b"maximumWidth", self)
            anim.setDuration(140)
            anim.setStartValue(start_w)
            anim.setEndValue(0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            def _finish_collapse() -> None:
                self._nav_panel.setVisible(False)
                self._nav_expand_btn.setVisible(True)

            anim.finished.connect(_finish_collapse)
            self._nav_anim = anim
            anim.start()

    def _set_active_nav(self, item_id: str) -> None:
        self._active_nav_id = item_id
        for key, btn in self._nav_items.items():
            btn.set_active(key == item_id)
        active_btn = self._nav_items.get(item_id)
        if active_btn is not None:
            self._view_title.setText(active_btn.label_text)

    def _filter_nav_items(self, query: str) -> None:
        needle = query.strip().lower()
        for hdr, buttons in self._section_labels:
            any_visible = False
            for btn in buttons:
                matches = (not needle) or (needle in btn.label_text.lower()) or (needle in btn.item_id)
                btn.setVisible(matches)
                if matches:
                    any_visible = True
            hdr.setVisible(any_visible)

    def _on_search_submitted(self) -> None:
        query = self._nav_search.text().strip()
        if not query:
            return
        self._nav_search.clear()
        self.submit_text(query)

    def _on_nav_clicked(self, item_id: str) -> None:
        self._set_active_nav(item_id)
        command_map = {
            "workspace": "/tree",
            "git": "/git",
            "scaffold": "/advise",
            "status": "/status",
            "plugins": "/plugins",
            "logs": "/logs 10",
            "help": "/help",
        }
        if item_id == "assistant":
            self._input.setFocus()
            return
        if item_id == "paste":
            self._input.setText("/paste ")
            self._input.setFocus()
            return
        if item_id == "notifications":
            reg = getattr(self._coordinator, "_registry", None)
            if reg is not None and reg.get_agent("afk_digest") is not None:
                self.submit_text("/digest")
            else:
                self._append_bubble(
                    "Sidekick",
                    "AFK Notification Digest activates in **Part 4** (`discord.py` + `POST /api/notifications` + idle detection).",
                    is_user=False,
                )
            return
        cmd = command_map.get(item_id)
        if cmd:
            self.submit_text(cmd)

    def _show_profile_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu {{ {_ui_font_rule()} background: #1C1D20; color: #F3F3F3; "
            "border: 1px solid #303135; border-radius: 9px; padding: 5px; }}"
            "QMenu::item { padding: 6px 14px; border-radius: 6px; }"
            "QMenu::item:selected { background: #292A2D; }"
            "QMenu::separator { height: 1px; background: #303135; margin: 4px 8px; }"
        )
        act_snap = QAction("Snap && Help (Ctrl+Shift+E)", menu)
        act_snap.triggered.connect(lambda: self.trigger_snap())
        act_kb = QAction("Visual Knowledge Base (/kb)", menu)
        act_kb.triggered.connect(lambda: self.submit_text("/kb"))
        act_digest = QAction("AFK Digest (/digest)", menu)
        act_digest.triggered.connect(lambda: self.submit_text("/digest"))
        act_gmail_list = QAction("Recent Gmail (/gmail list)", menu)
        act_gmail_list.triggered.connect(lambda: self.submit_text("/gmail list"))
        act_gmail_conn = QAction("Connect Gmail (OAuth)", menu)
        act_gmail_conn.triggered.connect(lambda: self.submit_text("/gmail connect"))
        act_gmail_test = QAction("Test Gmail Connection", menu)
        act_gmail_test.triggered.connect(lambda: self.submit_text("/gmail test"))
        act_gdrive_conn = QAction("Connect Google Drive (OAuth)", menu)
        act_gdrive_conn.triggered.connect(lambda: self.submit_text("/drive connect"))
        act_gdrive_list = QAction("Google Drive Files (/drive ls)", menu)
        act_gdrive_list.triggered.connect(lambda: self.submit_text("/drive ls"))
        act_github_dash = QAction("GitHub Dashboard (/gh)", menu)
        act_github_dash.triggered.connect(lambda: self.submit_text("/gh dashboard"))
        act_voice = QAction("Voice Push-to-Talk (Alt+Space)", menu)
        act_voice.triggered.connect(lambda: self.trigger_voice_ptt())
        act_plugins = QAction("Plugins", menu)
        act_plugins.triggered.connect(lambda: self.submit_text("/plugins"))
        act_logs_view = QAction("Recent Audit Logs", menu)
        act_logs_view.triggered.connect(lambda: self.submit_text("/logs 10"))
        act_help = QAction("Commands & Help", menu)
        act_help.triggered.connect(lambda: self.submit_text("/help"))
        act_audit = QAction("Open Audit Log File", menu)
        act_audit.triggered.connect(self.open_audit_requested.emit)
        act_cfg = QAction("Open config.json", menu)
        act_cfg.triggered.connect(self.open_config_requested.emit)
        act_clear = QAction("Clear Conversation", menu)
        act_clear.triggered.connect(self.clear_conversation)
        act_pin = QAction("Unpin Sidebar" if self._pinned else "Pin Sidebar", menu)
        act_pin.triggered.connect(self._pin_btn.click)
        act_quit = QAction("Quit Sidekick", menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(act_snap)
        menu.addAction(act_kb)
        menu.addAction(act_digest)
        menu.addAction(act_gmail_list)
        menu.addAction(act_gmail_conn)
        menu.addAction(act_gmail_test)
        menu.addAction(act_gdrive_conn)
        menu.addAction(act_gdrive_list)
        menu.addAction(act_github_dash)
        menu.addAction(act_voice)
        menu.addSeparator()
        menu.addAction(act_plugins)
        menu.addAction(act_logs_view)
        menu.addAction(act_help)
        menu.addSeparator()
        menu.addAction(act_audit)
        menu.addAction(act_cfg)
        menu.addSeparator()
        menu.addAction(act_clear)
        menu.addAction(act_pin)
        menu.addAction(act_quit)
        pos = self._profile_menu_btn.mapToGlobal(QPoint(0, -menu.sizeHint().height()))
        menu.exec(pos)

    @property
    def target_hwnd(self) -> int | None:
        return self._target_hwnd

    def set_target_hwnd(self, hwnd: int | None) -> None:
        """Record the last non-Sidekick Windows HWND for paste focus restoration."""
        self._target_hwnd = hwnd
        if hwnd:
            self._target_indicator.setText(f"Target: 0x{hwnd:X}")
            self._target_indicator.setToolTip(f"Last external Windows HWND: {hwnd}")
        else:
            self._target_indicator.setText("Target: Auto")
            self._target_indicator.setToolTip("No external foreground HWND recorded yet")

    def _on_pin_toggled(self, checked: bool) -> None:
        self._pinned = checked
        icon_color = "#4C7DFF" if checked else "#A1A1AA"
        self._pin_btn.setIcon(get_icon("pin", color=icon_color, size=14))

    def _refresh_capture_badges(self) -> None:
        if self._eye_state:
            self._eye_indicator.setText("● EYE ACTIVE · Screen Buffer")
            self._eye_indicator.setText("● EYE ACTIVE")
            self._eye_indicator.setToolTip("Screen Awareness Buffer Active")
            self._eye_indicator.setStyleSheet(
                f"{_ui_font_rule()} background: #292A2D; color: #F3F3F3; "
                "border: 1px solid #4C7DFF; border-radius: 10px; padding: 3px 9px; "
                "font-size: 10px; font-weight: 600;"
                "border: 1px solid #4C7DFF; border-radius: 10px; padding: 2px 6px; "
                "font-size: 9.5px; font-weight: 600;"
            )
        else:
            self._eye_indicator.setText("EYE: OFF")
            self._eye_indicator.setToolTip("Screen Awareness Off")
            self._eye_indicator.setStyleSheet(
                f"{_ui_font_rule()} background: #151618; color: #777982; "
                "border: 1px solid #2A2B30; border-radius: 10px; padding: 3px 9px; "
                "font-size: 10px; font-weight: 600;"
                "border: 1px solid #2A2B30; border-radius: 10px; padding: 2px 6px; "
                "font-size: 9.5px; font-weight: 600;"
            )

        if self._mic_state:
            mic_color = "#F59E0B" if self._voice_listening else "#4C7DFF"
            shared_tag = f" +{len(self._shared_mic_apps)}" if self._shared_mic_apps else ""
            self._mic_indicator.setText(
                f"● MIC LISTENING{shared_tag}" if self._voice_listening else f"● MIC ACTIVE{shared_tag}"
            )
            tip = (
                f"Voice Mode active (sharing mic simultaneously with {', '.join(self._shared_mic_apps)})"
                if self._shared_mic_apps
                else "Voice Mode active — hands-free WASAPI Shared Mic"
            )
            self._mic_indicator.setToolTip(tip)
            self._mic_indicator.setStyleSheet(
                f"{_ui_font_rule()} background: #292A2D; color: #F3F3F3; "
                f"border: 1px solid {mic_color}; border-radius: 10px; padding: 2px 6px; "
                "font-size: 9.5px; font-weight: 600;"
            )
        else:
            self._mic_indicator.setText("MIC: OFF")
            self._mic_indicator.setToolTip("Text Mode (Microphone off — click Voice or Mic to enable)")
            self._mic_indicator.setStyleSheet(
                f"{_ui_font_rule()} background: #151618; color: #777982; "
                "border: 1px solid #2A2B30; border-radius: 10px; padding: 2px 6px; "
                "font-size: 9.5px; font-weight: 600;"
            )

    @property
    def interaction_mode(self) -> str:
        return self._interaction_mode

    def _on_routing_mode_changed(self, text: str) -> None:
        reg = getattr(self._coordinator, "_registry", None)
        vt = reg.get_trigger("voice_ptt") if (reg is not None and hasattr(reg, "get_trigger")) else None
        setter = getattr(vt, "set_routing_mode", None)
        if callable(setter):
            try:
                setter(RoutingMode(text))
            except Exception:
                pass
        if self._interaction_mode == "voice":
            self.interaction_mode_changed.emit("voice")

    def _refresh_interaction_mode_styles(self) -> None:
        is_voice = self._interaction_mode == "voice"
        self._text_mode_btn.blockSignals(True)
        self._voice_mode_btn.blockSignals(True)
        self._text_mode_btn.setChecked(not is_voice)
        self._voice_mode_btn.setChecked(is_voice)
        self._text_mode_btn.blockSignals(False)
        self._voice_mode_btn.blockSignals(False)

        active_text_qss = (
            f"QPushButton {{ {_ui_font_rule()} background: #292A2D; color: #F3F3F3; "
            "border: none; border-radius: 10px; padding: 0 9px; font-size: 10.5px; font-weight: 600; }"
        )
        active_voice_qss = (
            f"QPushButton {{ {_ui_font_rule()} background: #4C7DFF; color: #FFFFFF; "
            "border: none; border-radius: 10px; padding: 0 10px; font-size: 10.5px; font-weight: 600; }"
        )
        idle_qss = (
            f"QPushButton {{ {_ui_font_rule()} background: transparent; color: #8E9099; "
            "border: none; border-radius: 10px; padding: 0 9px; font-size: 10.5px; font-weight: 500; }"
            "QPushButton:hover { color: #F3F3F3; }"
        )
        self._text_mode_btn.setStyleSheet(active_text_qss if not is_voice else idle_qss)
        self._voice_mode_btn.setStyleSheet(active_voice_qss if is_voice else idle_qss)
        if hasattr(self, "_input"):
            self._input.setPlaceholderText(
                "Voice Mode ON — talk naturally, or type / paste (Ctrl+V)..."
                if is_voice
                else "Ask Sidekick anything, or paste a screenshot (Ctrl+V)..."
            )
        # Keep Voice Mode ultra-clean and uncluttered (hide dense toolbar strips in Voice Mode)
        if hasattr(self, "_voice_stage"):
            self._voice_stage.setVisible(is_voice)
            if is_voice:
                self._voice_stage.set_voice_status(
                    "listening",
                    "Voice Mode · Listening...",
                    "Speak any coding, file, GitHub, Gmail, or app command hands-free.",
                )
            else:
                self._voice_stage.orb.stop_animation()
                self._voice_stage.set_confirmation_prompt(None)
        self._refresh_tool_strips_visibility()

    def _toggle_quick_tools(self) -> None:
        self._tools_expanded = not self._tools_expanded
        self._refresh_tool_strips_visibility()

    def _refresh_tool_strips_visibility(self) -> None:
        """Keep single-plugin strips visible while collapsing multi-plugin stacks behind Quick Tools for spacious chat."""
        is_voice = self._interaction_mode == "voice"
        reg = getattr(self._coordinator, "_registry", None)
        has_gm = bool(reg is not None and reg.get_agent("gmail") is not None)
        has_gd = bool(reg is not None and reg.get_agent("gdrive") is not None)
        has_gh = bool(reg is not None and reg.get_agent("github") is not None)
        has_fs = bool(reg is not None and reg.get_agent("filesystem") is not None)
        active_count = int(has_gm) + int(has_gd) + int(has_gh) + int(has_fs)

        if is_voice or active_count == 0:
            if hasattr(self, "_tools_toggle_bar"):
                self._tools_toggle_bar.setVisible(False)
            if hasattr(self, "_gmail_bar"):
                self._gmail_bar.setVisible(False)
            if hasattr(self, "_gdrive_bar"):
                self._gdrive_bar.setVisible(False)
            if hasattr(self, "_github_bar"):
                self._github_bar.setVisible(False)
            if hasattr(self, "_fs_bar"):
                self._fs_bar.setVisible(False)
            return

        if not self._compact_toolbars or active_count == 1:
            if hasattr(self, "_tools_toggle_bar"):
                self._tools_toggle_bar.setVisible(False)
            if hasattr(self, "_gmail_bar"):
                self._gmail_bar.setVisible(has_gm)
            if hasattr(self, "_gdrive_bar"):
                self._gdrive_bar.setVisible(has_gd)
            if hasattr(self, "_github_bar"):
                self._github_bar.setVisible(has_gh)
            if hasattr(self, "_fs_bar"):
                self._fs_bar.setVisible(has_fs)
            return

        # 2+ tool strips enabled (live desktop): keep behind sleek single-line toggle by default for eye-level chat
        if hasattr(self, "_tools_toggle_bar"):
            self._tools_toggle_bar.setVisible(True)
            self._tools_toggle_btn.setText("Hide ▴" if self._tools_expanded else "Show ▾")
        if hasattr(self, "_gmail_bar"):
            self._gmail_bar.setVisible(has_gm and self._tools_expanded)
        if hasattr(self, "_gdrive_bar"):
            self._gdrive_bar.setVisible(has_gd and self._tools_expanded)
        if hasattr(self, "_github_bar"):
            self._github_bar.setVisible(has_gh and self._tools_expanded)
        if hasattr(self, "_fs_bar"):
            self._fs_bar.setVisible(has_fs and self._tools_expanded)

    def _on_voice_orb_clicked(self) -> None:
        if callable(self._live_voice_interrupt_cb):
            try:
                if self._live_voice_interrupt_cb():
                    self._voice_stage.set_voice_status("listening", "Live Voice · Listening...", "Speech interrupted.")
                    return
            except Exception:
                pass
        if self._voice_tts is not None and self._voice_tts.is_speaking:
            self._voice_tts.stop_speaking()
            self._voice_stage.set_voice_status("listening", "Voice Mode · Listening...", "Speech interrupted.")
            return
        if self._interaction_mode != "voice":
            self.set_interaction_mode("voice", emit_signal=True)
        else:
            self._talk_btn.click()

    def _on_voice_stage_decision(self, approved: bool) -> None:
        if self._active_proposal_id:
            aid = self._active_proposal_id
            card = self._proposal_cards.get(aid)
            if card is not None:
                card.set_resolved(approved)
            self._active_proposal_id = None
            self._voice_stage.set_confirmation_prompt(None)
            self._on_proposal_decided(aid, approved)
        else:
            self.submit_text("yes allow" if approved else "no don't allow")

    def update_live_audio_level(self, level: float, state: str) -> None:
        """Drive the Animated Voice Orb smoothly from real-time microphone RMS telemetry."""
        if not hasattr(self, "_voice_stage"):
            return
        self._voice_stage.orb.set_audio_level(level)
        if self._active_proposal_id:
            return
        if state == "hearing_speech":
            self._voice_stage.set_voice_status("hearing_speech", "Hearing you...", "")
        elif state == "thinking":
            self._voice_stage.set_voice_status("thinking", "Understanding & running...", "")
        elif state == "speaking":
            self._voice_stage.set_voice_status("speaking", "Speaking... (tap orb to stop)", "")
        elif state == "listening" and self._interaction_mode == "voice":
            self._voice_stage.set_voice_status("listening", "Voice Mode · Listening...", "")

    def set_interaction_mode(self, mode: str, *, emit_signal: bool = False) -> None:
        normalized = "voice" if str(mode).strip().lower() == "voice" else "text"
        changed = normalized != self._interaction_mode
        self._interaction_mode = normalized
        self._refresh_interaction_mode_styles()
        if emit_signal and changed:
            self.interaction_mode_changed.emit(normalized)

    def set_shared_mic_apps(self, app_names: list[str]) -> None:
        self._shared_mic_apps = list(app_names)
        self._refresh_capture_badges()

    def set_permission_indicators(self, eye_on: bool | None = None, mic_on: bool | None = None) -> None:
        if eye_on is not None:
            self._eye_state = eye_on
        if mic_on is not None:
            self._mic_state = mic_on
        self._refresh_capture_badges()
        eye_txt = "ON (2-4 frame buffer ready)" if self._eye_state else "Off"
        mic_txt = "ON" if self._mic_state else "Off"
        self._set_trace_text(f"Permissions · Eye: {eye_txt} · Mic: {mic_txt}")

    def set_voice_listening(self, listening: bool) -> None:
        self._voice_listening = bool(listening)
        self._refresh_capture_badges()

    def update_vram_badge(self, text: str) -> None:
        """Hook point for Part 2 pynvml VRAM telemetry updates."""
        self._vram_badge.setText(text)

    def _build_metadata(self, extra: dict | None = None) -> dict:
        meta = {
            "eye_enabled": self._eye_state,
            "mic_enabled": self._mic_state,
            "interaction_mode": self._interaction_mode,
        }
        if self._target_hwnd is not None:
            meta["target_hwnd"] = self._target_hwnd
        if extra:
            meta.update(extra)
        return meta

    def _on_readout_toggled(self, enabled: bool) -> None:
        self._auto_readout = bool(enabled)
        self._read_btn.setToolTip("Typed replies will be read aloud" if enabled else "Read typed replies aloud")

    def _pause_wake_word(self, paused: bool) -> None:
        registry = getattr(self._coordinator, "_registry", None)
        wake = registry.get_trigger("wake_word") if (registry is not None and hasattr(registry, "get_trigger")) else None
        fn = getattr(wake, "pause" if paused else "resume", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _reset_talk_button(self) -> None:
        self._hold_voice_active = False
        self._talk_btn.blockSignals(True)
        self._talk_btn.setChecked(False)
        self._talk_btn.setText("Talk")
        self._talk_btn.blockSignals(False)
        self.set_voice_listening(False)
        self._pause_wake_word(False)

    def _on_talk_toggled(self, checked: bool) -> None:
        if checked:
            self._hold_voice_active = True
            if self._voice_tts is not None:
                self._voice_tts.stop_speaking()
            self._pause_wake_word(True)
            self._talk_btn.setText("Listening...")
            self.set_voice_listening(True)
            self._set_trace_text("Listening... speak now (auto-stops when you pause, or click again)")
            self.trigger_voice_ptt(self._target_hwnd)
        else:
            self._hold_voice_active = False
            self._talk_btn.setText("Working...")
            self._stop_voice_capture()

    def _stop_voice_capture(self) -> None:
        registry = getattr(self._coordinator, "_registry", None)
        watcher = registry.get_trigger("voice_ptt") if registry is not None else None
        stop = getattr(watcher, "stop_recording", None)
        if callable(stop):
            stop()

    def emergency_stop(self) -> None:
        """Hard Emergency Stop: terminate supervised subprocesses, cancel active task, stop speech & capture."""
        if callable(self._live_voice_interrupt_cb):
            try:
                self._live_voice_interrupt_cb()
            except Exception:
                pass
        if self._voice_tts is not None:
            self._voice_tts.stop_speaking()
        self._stop_voice_capture()
        self._reset_talk_button()
        killed_procs = active_processes.terminate_all()
        cancel = getattr(self._coordinator, "cancel_active_task", None)
        cancelled = False
        if callable(cancel):
            try:
                cancelled = bool(cancel())
            except Exception:
                cancelled = False
        self._working_bar.stop_working()
        if cancelled and killed_procs:
            self._set_trace_text(f"Emergency Stop: task cancelled & {killed_procs} subprocess(es) terminated")
        elif killed_procs:
            self._set_trace_text(f"Emergency Stop: {killed_procs} active subprocess(es) terminated")
        elif cancelled:
            self._set_trace_text("Emergency Stop: active task cancelled")
        else:
            self._set_trace_text("Speech and capture stopped")

    def update_task_progress(self, progress: dict[str, Any]) -> None:
        """Insert or replace a task card from a sanitized EventBus progress payload."""
        plan_id = str(progress.get("plan_id") or "")
        if not plan_id:
            return
        prior = self._task_cards.pop(plan_id, None)
        if prior is not None:
            index = self._feed_layout.indexOf(prior)
            if index >= 0:
                self._feed_layout.takeAt(index)
            prior.setParent(None)
            prior.deleteLater()
        card = TaskProgressCard(progress)
        card.task_action_requested.connect(self._on_task_action)
        card.command_requested.connect(self.submit_text)
        self._task_cards[plan_id] = card
        self._insert_widget(card)

    def _on_task_action(self, plan_id: str, action: str) -> None:
        self._run_worker(task_action=(plan_id, action))

    def attach_pasted_image(self, image: QImage) -> str | None:
        """Persist a pasted clipboard QImage into the snips folder and stage it in the composer preview bar."""
        if not isinstance(image, QImage) or image.isNull():
            return None
        try:
            self._snip_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
            out_path = self._snip_dir / f"pasted_{stamp}.png"
            if not image.save(str(out_path), "PNG"):
                return None
            return self.attach_image_file(str(out_path), width=image.width(), height=image.height())
        except Exception as exc:
            self._set_trace_text(f"Could not attach pasted screenshot: {exc}")
            return None

    def attach_image_file(self, image_path: str, *, width: int = 0, height: int = 0) -> str | None:
        """Attach an existing local image file into the composer preview bar until sent or cleared."""
        p = Path(image_path)
        if not p.is_file():
            return None
        self._pending_image_path = str(p)
        pix = QPixmap(str(p))
        if not pix.isNull():
            if not width or not height:
                width, height = pix.width(), pix.height()
            thumb = pix.scaled(44, 30, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._attach_thumb.setPixmap(thumb)
        dims = f" ({width}×{height})" if width and height else ""
        self._attach_label.setText(f"Screenshot attached{dims} — press Enter or ask a question")
        self._attach_bar.setVisible(True)
        self._input.setFocus()
        return str(p)

    def clear_attached_image(self) -> None:
        self._pending_image_path = None
        self._attach_thumb.clear()
        self._attach_bar.setVisible(False)

    def _on_attach_image_clicked(self) -> None:
        """Paste a screenshot directly from clipboard if present, otherwise let the user pick an image file."""
        if self._input.try_paste_clipboard_image():
            return
        self.suppress_auto_collapse_for(4.0)
        start_dir = str(Path.home() / "Pictures") if (Path.home() / "Pictures").is_dir() else str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Attach Screenshot or Image",
            start_dir,
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if chosen and chosen.strip():
            self.attach_image_file(chosen.strip())

    def _on_send_clicked(self) -> None:
        text = self._input.text().strip()
        attached = self._pending_image_path
        if not text and not attached:
            return
        if text:
            self._input.record(text)
        self._input.clear()
        if attached:
            self.clear_attached_image()
            self.submit_pasted_screenshot(attached, text)
            return
        self.submit_text(text)

    def submit_pasted_screenshot(self, image_path: str, question: str = "") -> None:
        """Analyze ONLY a screenshot the user explicitly pasted or dropped into Sidekick."""
        if self._voice_tts is not None:
            self._voice_tts.stop_speaking()
        self._turn_anchor_widget = None
        display_q = question.strip() or "Analyze this screenshot"
        self._append_bubble("You", display_q, is_user=True, image_path=image_path)
        mode = RoutingMode(self._mode_combo.currentText())
        event = AgentEvent(
            trigger="chat",
            text=question.strip() or "Analyze this screenshot, explain what is shown, and help fix any errors.",
            mode=mode,
            frames=[image_path],
            target_hwnd=self._target_hwnd,
            metadata=self._build_metadata({"pasted_screenshot": True}),
        )
        self._run_worker(event=event)

    def suppress_auto_collapse_for(self, seconds: float = 2.0) -> None:
        """Prevent transient Windows focus/activation jitter from hiding the drawer immediately on reveal."""
        self._collapse_guard_until = max(
            self._collapse_guard_until,
            time.monotonic() + max(0.1, float(seconds)),
        )

    def _has_research_agent(self) -> bool:
        reg = getattr(self._coordinator, "_registry", None)
        if reg is None or not hasattr(reg, "resolve_intent"):
            return False
        return reg.resolve_intent("research_summarize") is not None

    def _ensure_research_note_file(self, note_path: str, title: str, markdown_text: str) -> Path:
        if note_path:
            existing = Path(note_path)
            if existing.is_file():
                return existing
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (title or "research_notes")).strip("_")[:48] or "research_notes"
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        notes_dir = Path("D:\\Sidekick Notes") if Path("D:\\").is_dir() else (Path.home() / "Documents" / "Sidekick Notes")
        notes_dir.mkdir(parents=True, exist_ok=True)
        out = notes_dir / f"{stamp}_{slug}.md"
        out.write_text(markdown_text, encoding="utf-8")
        return out

    def _on_open_research_in_notes(self, note_path: str, title: str, markdown_text: str) -> None:
        """Open the auto-saved full research summary directly in the user's Notes / Markdown app (Notepad fallback)."""
        try:
            dest = self._ensure_research_note_file(note_path, title, markdown_text)
            if sys.platform == "win32":
                try:
                    os.startfile(str(dest))  # noqa: S606
                except OSError:
                    subprocess.Popen(["notepad.exe", str(dest)])  # noqa: S603, S607
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(dest)))
            self._set_trace_text(f"Opened full notes: {dest}")
        except Exception as exc:
            self._set_trace_text(f"Could not open notes: {exc}")

    def _on_open_research_in_platform(
        self,
        platform: str,
        note_path: str,
        source_url: str,
        title: str,
        markdown_text: str,
    ) -> None:
        """Hand off full research notes seamlessly to NotebookLM, Google Docs, Notion, Notepad, or VS Code."""
        plat = (platform or "").strip().lower()
        try:
            if plat == "notebooklm":
                clip_parts = [f"Title: {title}"]
                if source_url:
                    clip_parts.append(f"Source URL: {source_url}")
                clip_parts.append("")
                clip_parts.append(markdown_text)
                pyperclip.copy("\n".join(clip_parts))
                QDesktopServices.openUrl(QUrl("https://notebooklm.google.com/"))
                self._set_trace_text("Copied full notes & URL — opening Google NotebookLM (paste as source)")
                return
            if plat == "google_docs":
                pyperclip.copy(markdown_text)
                QDesktopServices.openUrl(QUrl("https://docs.new"))
                self._set_trace_text("Copied full notes — opening Google Docs (Ctrl+V to paste)")
                return
            if plat == "notion":
                pyperclip.copy(markdown_text)
                QDesktopServices.openUrl(QUrl("https://www.notion.so/"))
                self._set_trace_text("Copied full notes — opening Notion (Ctrl+V to paste)")
                return
            dest = self._ensure_research_note_file(note_path, title, markdown_text)
            if plat == "notepad":
                subprocess.Popen(["notepad.exe", str(dest)])  # noqa: S603, S607
                self._set_trace_text(f"Opened in Notepad: {dest.name}")
            elif plat == "vscode":
                subprocess.Popen(["cmd", "/c", "code", str(dest)], **hidden_subprocess_kwargs())  # noqa: S603, S607
                self._set_trace_text(f"Opened in VS Code: {dest.name}")
            elif plat == "reveal":
                subprocess.Popen(["explorer.exe", f"/select,{dest}"])  # noqa: S603, S607
                self._set_trace_text(f"Revealed in Explorer: {dest}")
            else:
                self._on_open_research_in_notes(str(dest), title, markdown_text)
        except Exception as exc:
            self._set_trace_text(f"Could not export to {plat}: {exc}")

    def _on_research_followup(self, prefill: str) -> None:
        self._input.setText(prefill)
        self._input.setFocus()
        self._input.setCursorPosition(len(prefill))

    def _on_save_research_notes(self, title: str, markdown_text: str) -> None:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (title or "research_notes")).strip("_")[:48] or "research_notes"
        default_dir = "D:\\winterintern" if Path("D:\\winterintern").is_dir() else ("D:\\" if Path("D:\\").is_dir() else str(Path.home()))
        default_file = str(Path(default_dir) / f"{slug}_notes.md")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save Research Notes",
            default_file,
            "Markdown Files (*.md);;Text Files (*.txt)",
        )
        if not chosen or not chosen.strip():
            return
        dest = Path(chosen.strip()).resolve()
        blocked_prefixes = ("c:\\windows", "c:\\program files", "c:\\programdata")
        if str(dest).lower().startswith(blocked_prefixes):
            self._append_bubble(
                "Sidekick",
                f"Blocked saving to protected Windows system path `{dest}`. Please choose a folder on `D:\\` or your user folder.",
                is_user=False,
                is_error=True,
            )
            return
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(markdown_text, encoding="utf-8")
            self._append_bubble(
                "Sidekick",
                f"Saved Visual RAG research notes to `{dest}`.",
                is_user=False,
            )
        except OSError as exc:
            self._append_bubble(
                "Sidekick",
                f"Could not save notes to `{dest}`: {exc}",
                is_user=False,
                is_error=True,
            )

    def submit_text(self, text: str, trigger: str = "chat") -> None:
        """Submit user text or command to the coordinator on a worker thread."""
        if self._voice_tts is not None:
            self._voice_tts.stop_speaking()
        self._turn_anchor_widget = None
        self._append_bubble("You", text, is_user=True)
        mode = RoutingMode(self._mode_combo.currentText())
        is_stealth = self._has_research_agent() and looks_like_research_request(text)
        event = AgentEvent(
            trigger=trigger,  # type: ignore[arg-type]
            text=text,
            mode=mode,
            target_hwnd=self._target_hwnd,
            metadata=self._build_metadata({"stealth_research": True} if is_stealth else None),
        )
        if is_stealth:
            self.stealth_research_started.emit()
            if _animations_enabled():
                QTimer.singleShot(220, lambda ev=event: self._run_worker(event=ev))
            else:
                self._run_worker(event=event)
            return
        self._run_worker(event=event)

    def trigger_snap(self, target_hwnd: int | None = None) -> None:
        """Submit a snap trigger event (Part 3 visual capture hook)."""
        if target_hwnd is not None:
            self.set_target_hwnd(target_hwnd)
        mode = RoutingMode(self._mode_combo.currentText())
        event = AgentEvent(
            trigger="snap",
            text="",
            mode=mode,
            target_hwnd=self._target_hwnd,
            metadata=self._build_metadata(),
        )
        self._run_worker(event=event)

    def trigger_voice_ptt(self, target_hwnd: int | None = None) -> None:
        """Submit a Push-to-Talk voice capture event (CPU faster-whisper, 0 GPU VRAM)."""
        if target_hwnd is not None:
            self.set_target_hwnd(target_hwnd)
        self._pause_wake_word(True)
        self.set_voice_listening(True)
        self._talk_btn.blockSignals(True)
        self._talk_btn.setChecked(True)
        self._talk_btn.setText("Listening...")
        self._talk_btn.blockSignals(False)
        mode = RoutingMode(self._mode_combo.currentText())
        event = AgentEvent(
            trigger="voice",
            text="",
            mode=mode,
            target_hwnd=self._target_hwnd,
            metadata=self._build_metadata({"hotkey": "voice_ptt"}),
        )
        self._run_worker(event=event)

    def dispatch_bus_event(self, event: AgentEvent) -> None:
        """Route an EventBus event (clipboard snip or Watch Mode snap) without re-publishing."""
        mode = RoutingMode(self._mode_combo.currentText())
        enriched = event.model_copy(
            update={
                "mode": mode,
                "target_hwnd": event.target_hwnd or self._target_hwnd,
            }
        )
        self._set_trace_text("Trace: Processing visual event...")
        self._working_bar.start_working("Analyzing visual context...")
        worker = CoordinatorWorker(
            self._coordinator,
            event=enriched,
            confirm=None,
            event_bus=None,
        )
        worker.finished_response.connect(self._on_response)
        worker.finished.connect(lambda: self._cleanup_worker(worker))
        self._workers.append(worker)
        worker.start()

    def _run_worker(
        self,
        event: AgentEvent | None = None,
        confirm: tuple[str, bool] | None = None,
        task_action: tuple[str, str] | None = None,
    ) -> None:
        self._set_trace_text("Trace: Working...")
        self._working_bar.start_working(
            "Listening for your voice..."
            if (event is not None and event.trigger == "voice" and not event.text.strip())
            else "Executing confirmed action..."
            if confirm is not None
            else "Sidekick is working..."
        )
        worker = CoordinatorWorker(
            self._coordinator,
            event=event,
            confirm=confirm,
            task_action=task_action,
            event_bus=self._event_bus,
        )
        worker.finished_response.connect(self._on_response)
        worker.finished.connect(lambda: self._cleanup_worker(worker))
        self._workers.append(worker)
        worker.start()

    def _cleanup_worker(self, worker: CoordinatorWorker) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        if not self._workers:
            self._working_bar.stop_working()
        worker.deleteLater()

    def shutdown(self) -> None:
        """Wait briefly for active coordinator worker threads and stop Watch Mode cleanly."""
        self._working_bar.stop_working()
        reg = getattr(self._coordinator, "_registry", None)
        cb = reg.get_agent("code_buddy") if reg is not None else None
        sw = getattr(cb, "screen_watcher", None) if cb is not None else None
        if sw is not None and hasattr(sw, "set_watching"):
            try:
                sw.set_watching(False)
            except Exception:
                pass
        fs_ag = reg.get_agent("filesystem") if reg is not None else None
        if fs_ag is not None and hasattr(fs_ag, "shutdown"):
            try:
                fs_ag.shutdown()
            except Exception:
                pass
        for worker in list(self._workers):
            if worker.isRunning():
                worker.wait(1000)

    def _on_github_publish_folder_clicked(self) -> None:
        """Let the user pick any folder on D:\\ and propose direct 1-click GitHub publishing."""
        start_dir = "D:\\" if Path("D:\\").is_dir() else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose Folder to Publish to GitHub",
            start_dir,
        )
        if chosen and chosen.strip():
            norm = str(Path(chosen.strip()))
            self.submit_text(f'/gh publish "{norm}"')

    def set_gmail_connected(self, connected: bool) -> None:
        """Update the Gmail integration bar buttons cleanly without touching tokens."""
        if connected:
            self._gmail_status_lbl.setText("Gmail · Connected")
            self._gmail_status_lbl.setStyleSheet(
                f"{_ui_font_rule()} font-size: 11px; font-weight: 600; color: #F3F3F3;"
            )
            self._gmail_icon_lbl.setPixmap(render_pixmap("mail", color="#4C7DFF", size=13))
            self._gmail_connect_btn.setVisible(False)
            self._gmail_disconnect_btn.setVisible(True)
        else:
            self._gmail_status_lbl.setText("Gmail · Not connected")
            self._gmail_status_lbl.setStyleSheet(
                f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
            )
            self._gmail_icon_lbl.setPixmap(render_pixmap("mail", color="#777982", size=13))
            self._gmail_connect_btn.setVisible(True)
            self._gmail_disconnect_btn.setVisible(False)

    def set_gdrive_connected(self, connected: bool) -> None:
        """Update the Google Drive bar buttons cleanly without touching tokens."""
        if connected:
            self._gdrive_status_lbl.setText("Drive · Connected")
            self._gdrive_status_lbl.setStyleSheet(
                f"{_ui_font_rule()} font-size: 11px; font-weight: 600; color: #F3F3F3;"
            )
            self._gdrive_icon_lbl.setPixmap(render_pixmap("folder-tree", color="#22C55E", size=13))
            self._gdrive_connect_btn.setVisible(False)
            self._gdrive_disconnect_btn.setVisible(True)
        else:
            self._gdrive_status_lbl.setText("Drive · Not connected")
            self._gdrive_status_lbl.setStyleSheet(
                f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #A1A1AA;"
            )
            self._gdrive_icon_lbl.setPixmap(render_pixmap("folder-tree", color="#777982", size=13))
            self._gdrive_connect_btn.setVisible(True)
            self._gdrive_disconnect_btn.setVisible(False)

    def _on_response(self, resp: AgentResponse) -> None:
        self._working_bar.stop_working()
        if self._talk_btn.isChecked() or self._voice_listening:
            self._reset_talk_button()

        # Silent immediate app termination (e.g. "Hey Sidekick switch off") — zero spoken reply!
        if isinstance(resp.metadata, dict) and resp.metadata.get("terminate_app"):
            if self._voice_tts is not None:
                self._voice_tts.stop_speaking()
            if callable(self._live_voice_interrupt_cb):
                try:
                    self._live_voice_interrupt_cb()
                except Exception:
                    pass
            self.quit_requested.emit()
            return

        loc_tag = "Local" if resp.is_local else "Cloud"
        self._model_badge.setText(f"{loc_tag} · {resp.model_used}")
        if resp.is_local:
            self._model_badge.setStyleSheet(self._header_pill_style("#A1A1AA", "#303135"))
        else:
            self._model_badge.setStyleSheet(
                self._header_pill_style("#F3F3F3", "#4C7DFF", bg="#292A2D", weight="600")
            )

        trace_str = " → ".join(resp.trace) if resp.trace else "Done"
        self._set_trace_text(f"Trace: {trace_str}")

        ws_path = resp.metadata.get("workspace_path") if isinstance(resp.metadata, dict) else None
        if ws_path:
            short_ws = str(ws_path)
            if len(short_ws) > 26:
                short_ws = "…" + short_ws[-25:]
            self._user_sub_lbl.setText(f"Local · {short_ws}")
            self._user_sub_lbl.setToolTip(f"Active workspace: {ws_path}")

        if "notifications" in self._nav_items:
            if isinstance(resp.metadata, dict) and "unread_notifications" in resp.metadata:
                try:
                    self._nav_items["notifications"].set_badge(int(resp.metadata["unread_notifications"]))
                except (TypeError, ValueError):
                    pass
            elif resp.digest_items:
                self._nav_items["notifications"].set_badge(len(resp.digest_items))

        if isinstance(resp.metadata, dict) and resp.metadata.get("voice_transcript"):
            self._append_bubble("You (Voice)", str(resp.metadata["voice_transcript"]), is_user=True)

        raw_chips = resp.metadata.get("quick_chips") if isinstance(resp.metadata, dict) else None
        chip_pairs: list[tuple[str, str]] | None = None
        if isinstance(raw_chips, list) and raw_chips:
            chip_pairs = [
                (str(c) if len(str(c)) <= 36 else str(c)[:33] + "...", str(c))
                for c in raw_chips[:4]
                if str(c).strip()
            ]

        research_res = resp.metadata.get("research_result") if isinstance(resp.metadata, dict) else None
        is_stealth_ready = bool(
            isinstance(resp.metadata, dict)
            and resp.metadata.get("stealth_notify_ready")
            and isinstance(research_res, dict)
        )

        self._turn_anchor_widget = None
        if isinstance(research_res, dict):
            rcard = ResearchSummaryCard(research_res)
            rcard.command_requested.connect(self.submit_text)
            rcard.followup_requested.connect(self._on_research_followup)
            rcard.save_notes_requested.connect(self._on_save_research_notes)
            rcard.open_notes_requested.connect(self._on_open_research_in_notes)
            rcard.open_platform_requested.connect(self._on_open_research_in_platform)
            self._latest_research_card = rcard
            self._turn_anchor_widget = rcard
            self._insert_widget(rcard, auto_scroll=False)
        else:
            anchor = self._append_bubble(
                "Sidekick",
                resp.message,
                is_user=False,
                is_error=not resp.ok,
                response=resp,
                quick_chips=chip_pairs,
                auto_scroll=False,
            )
            self._turn_anchor_widget = anchor

        if resp.proposal is not None:
            card = ActionConfirmationCard(resp.proposal)
            card.decided.connect(self._on_proposal_decided)
            self._proposal_cards[resp.proposal.action_id] = card
            self._active_proposal_id = resp.proposal.action_id
            self._insert_widget(card)
            self._voice_stage.set_confirmation_prompt(
                f"Do you really want to allow: {resp.proposal.summary}? Say 'Yes, allow' or 'No'."
            )
        else:
            resolved_aid = resp.metadata.get("resolved_action_id") if isinstance(resp.metadata, dict) else None
            if resolved_aid:
                card = self._proposal_cards.pop(str(resolved_aid), None)
                if card is not None:
                    card.set_resolved(bool(resp.metadata.get("resolved_approved", False)))
                if self._active_proposal_id == str(resolved_aid):
                    self._active_proposal_id = None
                    self._voice_stage.set_confirmation_prompt(None)

        kb_matches = resp.metadata.get("kb_matches") if isinstance(resp.metadata, dict) else None
        if isinstance(kb_matches, list) and kb_matches:
            kb_card = VisualKBCard(kb_matches)
            kb_card.command_requested.connect(self.submit_text)
            self._insert_widget(kb_card)

        if resp.prompt_card_text:
            kb_cand = resp.metadata.get("visual_kb_candidate") if isinstance(resp.metadata, dict) else None
            pcard = PromptCopyCard(resp.prompt_card_text, kb_candidate=kb_cand)
            pcard.insert_requested.connect(lambda txt: self.submit_text(f"/paste {txt}"))
            pcard.save_to_kb_requested.connect(lambda _cand: self.submit_text("/kb save"))
            self._insert_widget(pcard)

        snip_info = resp.metadata.get("clipboard_snip") if isinstance(resp.metadata, dict) else None
        if isinstance(snip_info, dict) and snip_info.get("image_path"):
            scard = VisualSnipCard(snip_info)
            scard.explain_requested.connect(lambda p: self.submit_text(f'/explain "{p}"'))
            scard.save_requested.connect(lambda _c: self.submit_text("/kb save"))
            self._insert_widget(scard)

        if isinstance(resp.metadata, dict) and "gmail_connected" in resp.metadata:
            self.set_gmail_connected(bool(resp.metadata["gmail_connected"]))
        if isinstance(resp.metadata, dict) and "gdrive_connected" in resp.metadata:
            self.set_gdrive_connected(bool(resp.metadata["gdrive_connected"]))

        if isinstance(resp.metadata, dict) and isinstance(resp.metadata.get("github_status"), dict):
            gh_st = resp.metadata["github_status"]
            if gh_st.get("authenticated"):
                acct = str(gh_st.get("account") or "Connected")
                self._github_status_lbl.setText(f"GitHub · {acct}")
                self._github_status_lbl.setStyleSheet(
                    f"{_ui_font_rule()} font-size: 11px; font-weight: 600; color: #F3F3F3;"
                )
                self._github_icon_lbl.setPixmap(render_pixmap("github", color="#4C7DFF", size=13))
            else:
                self._github_status_lbl.setText("GitHub · Auth needed")
                self._github_status_lbl.setStyleSheet(
                    f"{_ui_font_rule()} font-size: 11px; font-weight: 500; color: #FCA5A5;"
                )
                self._github_icon_lbl.setPixmap(render_pixmap("github", color="#F87171", size=13))

        if resp.digest_items:
            self._insert_widget(DigestCard(resp.digest_items))

        gh_dash = resp.metadata.get("github_dashboard") if isinstance(resp.metadata, dict) else None
        if isinstance(gh_dash, dict) and (gh_dash.get("repos") or gh_dash.get("issues") or gh_dash.get("prs")):
            d_card = GitHubDashboardCard(gh_dash)
            d_card.command_requested.connect(self.submit_text)
            self._insert_widget(d_card)
        else:
            gh_repos = resp.metadata.get("github_repos") if isinstance(resp.metadata, dict) else None
            if isinstance(gh_repos, list) and gh_repos:
                r_card = GitHubDashboardCard(
                    {
                        "status": {"account": "Repositories"},
                        "repos": gh_repos,
                        "active_repo": str(gh_repos[0].get("full_name") or ""),
                        "issues": [],
                        "prs": [],
                    }
                )
                r_card.command_requested.connect(self.submit_text)
                self._insert_widget(r_card)

            gh_issues = resp.metadata.get("github_issues") if isinstance(resp.metadata, dict) else None
            if isinstance(gh_issues, dict) and gh_issues.get("items"):
                i_card = GitHubDashboardCard(
                    {
                        "status": {"account": str(gh_issues.get("repo") or "Issues")},
                        "repos": [],
                        "active_repo": str(gh_issues.get("repo") or ""),
                        "issues": gh_issues["items"],
                        "prs": [],
                    }
                )
                i_card.select_tab(1)
                i_card.command_requested.connect(self.submit_text)
                self._insert_widget(i_card)

            gh_prs = resp.metadata.get("github_prs") if isinstance(resp.metadata, dict) else None
            if isinstance(gh_prs, dict) and gh_prs.get("items"):
                p_card = GitHubDashboardCard(
                    {
                        "status": {"account": str(gh_prs.get("repo") or "PRs")},
                        "repos": [],
                        "active_repo": str(gh_prs.get("repo") or ""),
                        "issues": [],
                        "prs": gh_prs["items"],
                    }
                )
                p_card.select_tab(2)
                p_card.command_requested.connect(self.submit_text)
                self._insert_widget(p_card)

        gh_files = resp.metadata.get("github_files") if isinstance(resp.metadata, dict) else None
        if isinstance(gh_files, dict) and gh_files.get("entries"):
            f_card = GitHubFileBrowserCard(
                str(gh_files.get("repo") or ""),
                str(gh_files.get("path") or ""),
                list(gh_files.get("entries") or []),
            )
            f_card.command_requested.connect(self.submit_text)
            self._insert_widget(f_card)

        fs_listing = resp.metadata.get("fs_listing") if isinstance(resp.metadata, dict) else None
        if isinstance(fs_listing, dict) and fs_listing.get("path"):
            fe_card = FileExplorerCard(fs_listing)
            fe_card.command_requested.connect(self.submit_text)
            self._insert_widget(fe_card)

        fs_storage = resp.metadata.get("fs_storage") if isinstance(resp.metadata, dict) else None
        if isinstance(fs_storage, dict) and fs_storage.get("drives"):
            st_card = StorageReportCard(fs_storage)
            st_card.command_requested.connect(self.submit_text)
            self._insert_widget(st_card)

        gm_list = resp.metadata.get("gmail_messages") if isinstance(resp.metadata, dict) else None
        if isinstance(gm_list, list) and gm_list:
            g_query = str(resp.metadata.get("gmail_query") or "")
            gcard = GmailEmailListCard(gm_list, query=g_query)
            gcard.read_requested.connect(lambda mid: self.submit_text(f"/gmail read {mid}"))
            gcard.summarize_requested.connect(lambda mid: self.submit_text(f"/gmail summarize {mid}"))
            gcard.summarize_all_requested.connect(lambda: self.submit_text("/gmail summarize"))
            self._insert_widget(gcard)

        gm_detail = resp.metadata.get("gmail_message") if isinstance(resp.metadata, dict) else None
        if isinstance(gm_detail, dict) and gm_detail.get("message_id"):
            dcard = GmailEmailDetailCard(gm_detail)
            dcard.summarize_requested.connect(lambda mid: self.submit_text(f"/gmail summarize {mid}"))
            self._insert_widget(dcard)

        progress = resp.metadata.get("task_progress") if isinstance(resp.metadata, dict) else None
        if isinstance(progress, dict):
            self.update_task_progress(progress)

        if isinstance(resp.metadata, dict) and resp.metadata.get("set_routing_mode") in {"auto", "local", "cloud"}:
            target_rm = str(resp.metadata["set_routing_mode"])
            r_idx = self._mode_combo.findText(target_rm)
            if r_idx >= 0 and self._mode_combo.currentIndex() != r_idx:
                self._mode_combo.setCurrentIndex(r_idx)

        if isinstance(resp.metadata, dict) and resp.metadata.get("set_interaction_mode") in {"voice", "text"}:
            target_imode = str(resp.metadata["set_interaction_mode"])
            self.set_interaction_mode(target_imode, emit_signal=True)

        if isinstance(resp.metadata, dict) and resp.metadata.get("stop_speaking"):
            if self._voice_tts is not None:
                self._voice_tts.stop_speaking()
            return

        if self._interaction_mode == "voice":
            if resp.proposal is not None:
                self._voice_stage.set_confirmation_prompt(
                    f"Do you really want to allow: {resp.proposal.summary}? Say 'Yes, allow' or 'No'."
                )
            else:
                short_reply = " ".join((resp.message or "").split())
                self._voice_stage.set_voice_status(
                    "listening",
                    "Voice Mode · Ready",
                    short_reply if len(short_reply) <= 135 else short_reply[:132] + "...",
                )

        request_trigger = str(resp.metadata.get("_request_trigger") or "") if isinstance(resp.metadata, dict) else ""
        suppress_tts = bool(
            isinstance(resp.metadata, dict)
            and (resp.metadata.get("suppress_local_tts") or resp.metadata.get("silent"))
        )
        should_speak = (
            not suppress_tts
            and (
                self._interaction_mode == "voice"
                or (request_trigger == "voice" and self._voice_reply_enabled)
                or self._auto_readout
            )
        )
        if should_speak and self._voice_tts is not None:
            if is_stealth_ready:
                t_head = str(
                    resp.metadata.get("toast_headline")
                    or "Hey, your research summary is ready!"
                )
                self._voice_tts.speak(f"{t_head} Click the pop-out whenever you want to open it.")
            else:
                spoken_override = (
                    str(resp.metadata.get("spoken_confirm_prompt") or "")
                    if isinstance(resp.metadata, dict)
                    else ""
                )
                self._voice_tts.speak(spoken_override or resp.message)

        if is_stealth_ready:
            self.research_ready.emit(resp)

        # Position the viewport at human eye level (top of new reply / ResearchSummaryCard, never past it!)
        if self._turn_anchor_widget is not None:
            self.scroll_widget_to_eye_level(self._turn_anchor_widget)

        self.response_received.emit(resp)

        # Smart Auto-Collapse after external launch/open actions so Sidekick never blocks your browser/IDE
        if (
            self._auto_hide_after_action
            and not self._pinned
            and resp.ok
            and resp.proposal is None
            and isinstance(resp.metadata, dict)
            and resp.metadata.get("auto_collapse_hint")
            and self.isVisible()
        ):
            QTimer.singleShot(850, self._auto_collapse_if_unpinned)

    def _auto_collapse_if_unpinned(self) -> None:
        if not self._pinned and self.isVisible() and not self._active_proposal_id:
            self.collapse_requested.emit()

    def _on_proposal_decided(self, action_id: str, approved: bool) -> None:
        self._run_worker(confirm=(action_id, approved))

    def _append_bubble(
        self,
        sender: str,
        text: str,
        *,
        is_user: bool,
        is_error: bool = False,
        response: AgentResponse | None = None,
        quick_chips: list[tuple[str, str]] | None = None,
        image_path: str | None = None,
        auto_scroll: bool = True,
    ) -> QWidget:
        wrapper = QWidget()
        wrapper.setStyleSheet("background: transparent;")
        wrap_lay = QHBoxLayout(wrapper)
        if is_user:
            wrap_lay.setContentsMargins(42, 0, 0, 0)
        else:
            wrap_lay.setContentsMargins(0, 0, 8, 0)
        wrap_lay.setSpacing(0)

        bubble = QFrame()
        bubble.setObjectName("ChatBubble")
        if is_user:
            bg = "#20222A"
            border = "#343744"
            sender_color = "#F3F3F3"
            body_color = "#F3F3F3"
        elif is_error:
            bg = "#1E1417"
            border = "#59262D"
            sender_color = "#FCA5A5"
            body_color = "#F3F3F3"
        else:
            bg = "#151618"
            border = "#2A2B30"
            sender_color = "#A1A1AA"
            body_color = "#E4E4E7"

        bubble.setStyleSheet(
            f"#ChatBubble {{ background: {bg}; border: 1px solid {border}; border-radius: 12px; }}"
            f"QLabel {{ {_ui_font_rule()} background: transparent; color: {body_color}; border: none; }}"
        )
        vbox = QVBoxLayout(bubble)
        vbox.setContentsMargins(13, 10, 13, 10)
        vbox.setSpacing(6)

        head_row = QHBoxLayout()
        head_row.setSpacing(6)
        if not is_user:
            mini_icon = QLabel()
            mini_icon.setFixedSize(13, 13)
            mini_icon.setPixmap(render_pixmap("brand", color="#777982" if not is_error else "#F87171", size=13))
            head_row.addWidget(mini_icon)

        head = QLabel(sender)
        head.setStyleSheet(f"font-size: 11px; font-weight: 600; color: {sender_color};")
        head_row.addWidget(head)
        head_row.addStretch()

        if not is_user:
            copy_btn = QPushButton()
            copy_btn.setObjectName("BubbleCopyBtn")
            copy_btn.setIcon(get_icon("copy", color="#777982", size=12))
            copy_btn.setIconSize(QSize(12, 12))
            copy_btn.setFixedSize(22, 20)
            copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            copy_btn.setToolTip("Copy response")
            copy_btn.setStyleSheet(
                "QPushButton#BubbleCopyBtn { background: transparent; border: none; border-radius: 5px; }"
                "QPushButton#BubbleCopyBtn:hover { background: #292A2D; }"
            )

            def _copy_bubble(_checked=False, btn=copy_btn, payload=text) -> None:
                try:
                    pyperclip.copy(payload)
                    btn.setIcon(get_icon("check", color="#4C7DFF", size=12))
                    btn.setToolTip("Copied")
                    QTimer.singleShot(
                        1400,
                        lambda b=btn: (
                            b.setIcon(get_icon("copy", color="#777982", size=12)),
                            b.setToolTip("Copy response"),
                        ),
                    )
                except Exception:
                    pass

            copy_btn.clicked.connect(_copy_bubble)
            head_row.addWidget(copy_btn)

        ts_label = QLabel(datetime.now().strftime("%H:%M:%S"))
        ts_label.setStyleSheet(f"{_mono_font_rule()} font-size: 9.5px; color: #777982;")
        head_row.addWidget(ts_label)
        vbox.addLayout(head_row)

        if image_path and Path(image_path).is_file():
            pix = QPixmap(image_path)
            if not pix.isNull():
                img_lbl = QLabel()
                img_lbl.setPixmap(
                    pix.scaled(
                        240,
                        135,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                img_lbl.setStyleSheet(
                    "background: #101112; border: 1px solid #303135; border-radius: 7px; padding: 2px;"
                )
                vbox.addWidget(img_lbl)

        body = QLabel()
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setText(format_message_html(text))
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(f"font-size: 12.5px; color: {body_color};")
        vbox.addWidget(body)

        if quick_chips:
            chip_bar = _SuggestionChipBar(quick_chips)
            chip_bar.chip_clicked.connect(self.submit_text)
            vbox.addWidget(chip_bar)

        if response is not None and (self._show_bubble_debug_badges or response.redactions_applied > 0):
            meta_row = QHBoxLayout()
            meta_row.setSpacing(6)

            if self._show_bubble_debug_badges:
                route_badge = QLabel(
                    f"{'LOCAL' if response.is_local else 'CLOUD'} · {response.routing_reason}"
                )
                route_badge.setStyleSheet(
                    f"{_mono_font_rule()} background: #101112; color: #777982; "
                    "border: 1px solid #26272B; border-radius: 7px; padding: 2px 7px; font-size: 9.5px;"
                )
                meta_row.addWidget(route_badge)

            if response.redactions_applied > 0:
                redact_badge = QLabel(f"REDACTED: {response.redactions_applied}")
                redact_badge.setStyleSheet(
                    f"{_mono_font_rule()} background: #292A2D; color: #F3F3F3; "
                    "border: 1px solid #4C7DFF; border-radius: 7px; padding: 2px 7px; "
                    "font-size: 9.5px; font-weight: 600;"
                )
                meta_row.addWidget(redact_badge)
            elif self._show_bubble_debug_badges and not response.is_local:
                redact_badge = QLabel("REDACTED: 0 secrets")
                redact_badge.setStyleSheet(
                    f"{_mono_font_rule()} background: #101112; color: #777982; "
                    "border: 1px solid #26272B; border-radius: 7px; padding: 2px 7px; font-size: 9.5px;"
                )
                meta_row.addWidget(redact_badge)

            meta_row.addStretch()
            vbox.addLayout(meta_row)

        wrap_lay.addWidget(bubble, 1)
        self._insert_widget(wrapper, auto_scroll=auto_scroll)
        return wrapper

    def _animate_scroll_to(self, target: int, *, animate: bool = True) -> None:
        sb = self._scroll.verticalScrollBar()
        clamped = max(0, min(int(target), sb.maximum()))
        if self._scroll_anim is not None:
            self._scroll_anim.stop()
            self._scroll_anim = None
        if not animate or not _animations_enabled() or not self.isVisible() or abs(clamped - sb.value()) <= 6:
            sb.setValue(clamped)
            return
        anim = QPropertyAnimation(sb, b"value", self)
        anim.setDuration(140)
        anim.setStartValue(sb.value())
        anim.setEndValue(clamped)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_anim = anim
        anim.start()

    def _scroll_to_bottom(self) -> None:
        sb = self._scroll.verticalScrollBar()
        self._animate_scroll_to(sb.maximum(), animate=True)

    def scroll_widget_to_eye_level(self, widget: QWidget | None, *, animate: bool = True) -> None:
        """Keep the TOP of Sidekick's newest reply or summary card at human eye level (zero upward scrolling)."""
        if widget is None:
            self._scroll_to_bottom()
            return

        def _apply() -> None:
            try:
                if widget.parent() is None:
                    return
                self._feed_layout.activate()
                self._feed_widget.adjustSize()
                sb = self._scroll.verticalScrollBar()
                wy = widget.y()
                # Place the top of the new card/bubble near the top of the viewport if scrolling to bottom would clip it
                if sb.maximum() > max(0, wy - 10):
                    target = max(0, wy - 10)
                else:
                    target = sb.maximum()
                self._animate_scroll_to(target, animate=animate)
            except RuntimeError:
                pass

        if not _animations_enabled() or not animate:
            _apply()
        if _animations_enabled():
            QTimer.singleShot(25, _apply)

    def _insert_widget(self, widget: QWidget, *, auto_scroll: bool = True) -> None:
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        idx = max(0, self._feed_layout.count() - 1)
        self._feed_layout.insertWidget(idx, widget)
        if not auto_scroll:
            return
        if self._turn_anchor_widget is not None:
            self.scroll_widget_to_eye_level(self._turn_anchor_widget)
            return
        if not _animations_enabled():
            sb = self._scroll.verticalScrollBar()
            sb.setValue(sb.maximum())
            QTimer.singleShot(0, lambda: sb.setValue(sb.maximum()))
        else:
            QTimer.singleShot(16, self._scroll_to_bottom)

    def _clamp_to_screen(self, pos: QPoint) -> QPoint:
        center = pos + QPoint(max(1, self.width() // 2), max(1, self.height() // 2))
        screen = (
            QApplication.screenAt(center)
            or QApplication.screenAt(pos)
            or self.screen()
            or QApplication.primaryScreen()
        )
        if screen is None:
            return pos
        geo = screen.availableGeometry()
        max_x = max(geo.x(), geo.x() + geo.width() - self.width())
        max_y = max(geo.y(), geo.y() + geo.height() - self.height())
        return QPoint(max(geo.x(), min(pos.x(), max_x)), max(geo.y(), min(pos.y(), max_y)))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 56:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(self._clamp_to_screen(new_pos))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        target_nav_w = 270 if self.width() >= 710 else 244
        if self._nav_panel.width() != target_nav_w:
            self._nav_panel.setFixedWidth(target_nav_w)
        self._nav_target_width = target_nav_w
        if self._nav_expanded and self._nav_anim is None and self._nav_panel.width() != target_nav_w:
            self._nav_panel.setMinimumWidth(target_nav_w)
            self._nav_panel.setMaximumWidth(target_nav_w)

    def keyPressEvent(self, event) -> None:
        if (
            event.key() == Qt.Key.Key_K
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            if not self._nav_expanded:
                self.set_nav_expanded(True)
                self.set_nav_expanded(True, animate=True)
            self._nav_search.setFocus()
            self._nav_search.selectAll()
            return
        if (
            event.key() == Qt.Key.Key_L
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self.clear_conversation()
            return
        if event.key() == Qt.Key.Key_Escape:
            if (
                self._workers
                or active_processes.active_count > 0
                or (self._voice_tts is not None and self._voice_tts.is_speaking)
            ):
                self.emergency_stop()
                return
            if not self._pinned:
                self.collapse_requested.emit()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event) -> None:
        mime = event.mimeData()
        if mime is not None and (mime.hasImage() or mime.hasUrls()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if mime is not None:
            if mime.hasImage():
                img = mime.imageData()
                if isinstance(img, QImage) and not img.isNull():
                    self.attach_pasted_image(img)
                    event.acceptProposedAction()
                    return
            if mime.hasUrls():
                for url in mime.urls():
                    if url.isLocalFile():
                        local = url.toLocalFile()
                        if Path(local).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                            self.attach_image_file(local)
                            event.acceptProposedAction()
                            return
        super().dropEvent(event)

    def changeEvent(self, event) -> None:
        if (
            event.type() == QEvent.Type.ActivationChange
            and self._auto_collapse
            and not self._pinned
            and not self._workers
            and not self._active_proposal_id
            and not self._pending_image_path
            and time.monotonic() >= self._collapse_guard_until
            and not self.isActiveWindow()
            and QApplication.activePopupWidget() is None
        ):
            self.collapse_requested.emit()
        super().changeEvent(event)


class _MicHealthBridge(QObject):
    """Thread-safe Qt signal relay for background mic verification, TTS state, and Gemini Live voice."""

    checked = Signal(object, list)
    audio_level = Signal(float, str)
    tts_state = Signal(bool)
    live_user_tx = Signal(str)
    live_model_tx = Signal(str)
    live_tool_resp = Signal(object)
    live_status = Signal(str, str)
    live_terminate = Signal()
    live_fallback = Signal(str)


class SidekickShell:
    """Coordinates FloatingPill, FloatingVoiceOverlay, SidekickDrawer, HWND tracking, and System Tray."""

    def __init__(
        self,
        coordinator: BaseCoordinator,
        ui_cfg: dict,
        on_quit_callback,
        event_bus: EventBus | None = None,
        audit_log_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._config_path = Path(config_path) if config_path else None
        self._voice_reply_enabled = bool(ui_cfg.get("voice_reply_enabled", False))
        self._mic_health_bridge = _MicHealthBridge()
        self._voice_tts = VoiceTTSWatcher(
            on_state_change=lambda speaking: self._mic_health_bridge.tts_state.emit(speaking)
        )

        self._pill = FloatingPill()
        self._voice_overlay = FloatingVoiceOverlay()
        self._research_toast = ResearchReadyToast()
        self._stealth_research_active = False
        self._mic_health_bridge.checked.connect(self._apply_mic_health_to_ui)
        self._mic_health_bridge.audio_level.connect(self._on_live_audio_level)
        self._mic_health_bridge.tts_state.connect(self._on_tts_state_changed)
        self._mic_health_bridge.live_user_tx.connect(self._on_live_user_transcript)
        self._mic_health_bridge.live_model_tx.connect(self._on_live_model_transcript)
        self._mic_health_bridge.live_tool_resp.connect(self._on_live_tool_response)
        self._mic_health_bridge.live_status.connect(self._on_live_status_changed)
        self._mic_health_bridge.live_terminate.connect(self.quit)
        self._mic_health_bridge.live_fallback.connect(self._on_live_fallback_to_local)
        self._ensure_mic_on_launch = bool(ui_cfg.get("ensure_mic_on_launch", True))
        self._auto_start_ollama = bool(ui_cfg.get("auto_start_ollama", False))
        self._clipboard_auto_trigger = bool(ui_cfg.get("clipboard_auto_trigger", False))
        self._show_status_strip = bool(ui_cfg.get("show_status_strip", False))
        self._gemini_live_enabled = bool(ui_cfg.get("gemini_live_enabled", True))
        self._gemini_live_model = str(ui_cfg.get("gemini_live_model", "models/gemini-live-1"))
        self._gemini_live_voice = str(ui_cfg.get("gemini_live_voice", "Fola"))
        self._default_interaction_mode = str(ui_cfg.get("default_interaction_mode", "text")).lower()
        self._drawer = SidekickDrawer(
            coordinator=coordinator,
            width_px=int(ui_cfg.get("drawer_width", 760)),
            height_px=int(ui_cfg.get("drawer_height", 650)),
            default_mode=str(ui_cfg.get("default_mode", "auto")),
            default_interaction_mode=self._default_interaction_mode,
            auto_collapse=bool(ui_cfg.get("auto_collapse", True)),
            auto_hide_after_action=bool(ui_cfg.get("auto_hide_after_action", True)),
            compact_toolbars=bool(ui_cfg.get("compact_toolbars", False)),
            show_status_strip=self._show_status_strip,
            show_bubble_debug_badges=bool(ui_cfg.get("show_bubble_debug_badges", False)),
            event_bus=event_bus,
            voice_reply_enabled=self._voice_reply_enabled,
            voice_tts=self._voice_tts,
        )
        # Real-time Gemini Live bidirectional voice session (lazy-created on first Voice Mode activation to keep idle RAM < 100 MB)
        self._live_voice: Any = None
        self._drawer._live_voice_interrupt_cb = self._interrupt_live_voice_if_speaking
        # Attach TTS speaker-echo guard + live audio-level orb telemetry onto Voice triggers
        reg = getattr(coordinator, "_registry", None)
        wake_trig = reg.get_trigger("wake_word") if (reg is not None and hasattr(reg, "get_trigger")) else None
        if wake_trig is not None:
            if hasattr(wake_trig, "_is_speaking_fn"):
                wake_trig._is_speaking_fn = lambda: self._voice_tts.is_speaking
            if hasattr(wake_trig, "set_audio_level_callback"):
                wake_trig.set_audio_level_callback(
                    lambda lvl, st: self._mic_health_bridge.audio_level.emit(lvl, st)
                )
        ptt_trig = reg.get_trigger("voice_ptt") if (reg is not None and hasattr(reg, "get_trigger")) else None
        if ptt_trig is not None and hasattr(ptt_trig, "set_audio_level_callback"):
            ptt_trig.set_audio_level_callback(
                lambda lvl, st: self._mic_health_bridge.audio_level.emit(lvl, st)
            )

        self._voice_overlay.orb_clicked.connect(self._drawer._on_voice_orb_clicked)
        self._voice_overlay.expand_drawer_requested.connect(self.toggle_drawer)
        self._voice_overlay.switch_to_text_requested.connect(lambda: self.set_interaction_mode("text"))
        self._voice_overlay.decision_requested.connect(self._drawer._on_voice_stage_decision)
        self._drawer.response_received.connect(self._on_drawer_response_for_overlay)
        self._drawer.stealth_research_started.connect(self.hide_all_for_research)
        self._drawer.research_ready.connect(self._on_research_ready)
        self._research_toast.open_requested.connect(self._on_research_toast_opened)
        self._research_toast.dismissed.connect(self._on_research_toast_dismissed)

        self._on_quit = on_quit_callback
        self._tray: QSystemTrayIcon | None = None
        self._last_external_hwnd: int | None = None

        self._pill.interaction_started.connect(self.capture_external_hwnd)
        self._pill.toggle_drawer_requested.connect(self.toggle_drawer)
        self._pill.snap_requested.connect(self._on_snap)
        self._pill.eye_toggled.connect(self._on_eye_toggled)
        self._pill.mic_toggled.connect(self._on_mic_toggled)
        self._pill.quit_requested.connect(self.quit)
        self._pill.moved.connect(lambda _pos: self._reposition_drawer())
        self._drawer.interaction_mode_changed.connect(self._on_drawer_interaction_mode_changed)
        self._drawer.collapse_requested.connect(self.hide_drawer)
        self._drawer.open_audit_requested.connect(
            lambda: self._open_local_file(self._audit_log_path, "Audit Log")
        )
        self._drawer.open_config_requested.connect(
            lambda: self._open_local_file(self._config_path, "config.json")
        )
        self._drawer.quit_requested.connect(self.quit)

        self._focus_timer = QTimer(self._pill)
        self._focus_timer.setInterval(450)
        self._focus_timer.timeout.connect(self.capture_external_hwnd)
        self._focus_timer.start()

        self._vram_timer: QTimer | None = None
        if _animations_enabled() and self._show_status_strip:
            mr = getattr(coordinator, "model_router", None)
            if mr is not None and getattr(mr, "vram_monitor", None) is not None:
                self._refresh_vram()
                self._vram_timer = QTimer(self._pill)
                self._vram_timer.setInterval(5000)
                self._vram_timer.timeout.connect(self._refresh_vram)
                self._vram_timer.start()

        self._position_initial_pill()
        self._init_tray()

    def _refresh_vram(self) -> None:
        mr = getattr(self._drawer._coordinator, "model_router", None)
        mon = getattr(mr, "vram_monitor", None) if mr is not None else None
        if mon is None:
            return
        try:
            snap = mon.snapshot()
            self._drawer.update_vram_badge(snap.badge_text)
        except Exception:
            pass

    @property
    def pill(self) -> FloatingPill:
        return self._pill

    @property
    def drawer(self) -> SidekickDrawer:
        return self._drawer

    @property
    def research_toast(self) -> ResearchReadyToast:
        return self._research_toast

    @property
    def last_external_hwnd(self) -> int | None:
        return self._last_external_hwnd

    def _own_hwnds(self) -> set[int]:
        hwnds: set[int] = set()
        for widget in (self._pill, self._drawer, self._voice_overlay, self._research_toast):
            try:
                if widget.internalWinId():
                    hwnds.add(int(widget.winId()))
            except Exception:
                pass
        return hwnds

    def _on_live_audio_level(self, level: float, state: str) -> None:
        self._drawer.update_live_audio_level(level, state)
        if self._voice_overlay.isVisible():
            self._voice_overlay.set_audio_level(level)
            if not self._drawer._active_proposal_id:
                if state == "hearing_speech":
                    self._voice_overlay.set_status("hearing_speech", "Hearing you...")
                elif state == "thinking":
                    self._voice_overlay.set_status("thinking", "Understanding & running...")
                elif state == "listening":
                    self._voice_overlay.set_status("listening", "Sidekick Voice · Listening...")

    def _on_tts_state_changed(self, speaking: bool) -> None:
        if speaking:
            self._drawer.update_live_audio_level(0.55, "speaking")
            if self._voice_overlay.isVisible():
                self._voice_overlay.set_status("speaking", "Speaking... (tap orb to stop)")
        elif self._drawer.interaction_mode == "voice":
            if self._drawer._active_proposal_id:
                self._drawer._voice_stage.orb.set_state("confirming")
                if self._voice_overlay.isVisible():
                    self._voice_overlay.orb.set_state("confirming")
            else:
                self._drawer.update_live_audio_level(0.0, "listening")
                if self._voice_overlay.isVisible():
                    self._voice_overlay.set_status("listening", "Sidekick Voice · Listening...")

    def hide_all_for_research(self) -> None:
        """Stealth mode: remove every Sidekick surface from screen while background Visual RAG runs."""
        self._stealth_research_active = True
        self._drawer.hide()
        self._pill.hide()
        self._voice_overlay.hide()
        self._voice_overlay.orb.stop_animation()
        self._research_toast.hide()

    def _on_research_ready(self, resp: AgentResponse) -> None:
        """Pop out the attention-seeking ResearchReadyToast instead of abruptly blocking the screen."""
        self._stealth_research_active = False
        if self._drawer._pinned and self._drawer.isVisible():
            self._pill.show()
            self._pill.ensure_on_screen()
            QTimer.singleShot(30, self._drawer._scroll_to_bottom)
            return
        self._drawer.hide()
        self._pill.hide()
        self._voice_overlay.hide()
        self._voice_overlay.orb.stop_animation()
        self._research_toast.show_research_ready(resp, play_chime=True)

    def _on_research_toast_opened(self, _resp: AgentResponse) -> None:
        """Gracefully restore Sidekick Sidebar focused on the newly generated ResearchSummaryCard at eye level."""
        self._stealth_research_active = False
        self._drawer.suppress_auto_collapse_for(2.5)
        self._pill.show()
        self._pill.ensure_on_screen()
        self._drawer.setWindowOpacity(1.0)
        self._drawer.show()
        self._reposition_drawer()
        self._drawer.raise_()
        self._drawer.activateWindow()
        self._sync_voice_overlay_visibility()
        anchor = self._drawer._latest_research_card or self._drawer._turn_anchor_widget
        self._drawer.scroll_widget_to_eye_level(anchor, animate=False)
        if _animations_enabled():
            QTimer.singleShot(50, lambda a=anchor: self._drawer.scroll_widget_to_eye_level(a, animate=False))

    def _on_research_toast_dismissed(self) -> None:
        """Restore the unobtrusive floating pill when the user dismisses the research pop-out."""
        self._stealth_research_active = False
        self._pill.show()
        self._pill.ensure_on_screen()
        self._sync_voice_overlay_visibility()

    def _on_drawer_response_for_overlay(self, resp: AgentResponse) -> None:
        if isinstance(resp.metadata, dict) and resp.metadata.get("stealth_notify_ready"):
            return
        if self._stealth_research_active:
            # Fail-safe recovery if a stealth research call returned an error without stealth_notify_ready
            self._stealth_research_active = False
            self._pill.show()
            self._pill.ensure_on_screen()
            if not self._drawer.isVisible():
                self._drawer.show()
                self._reposition_drawer()
        if resp.proposal is not None:
            self._voice_overlay.set_confirmation(resp.proposal.summary)
            if self._drawer.interaction_mode == "voice" and not self._drawer.isVisible():
                self._voice_overlay.position_bottom_right()
                self._voice_overlay.show()
        else:
            self._voice_overlay.set_confirmation(None)
            if self._voice_overlay.isVisible():
                self._voice_overlay.set_status("listening", "Sidekick Voice · Ready", resp.message)

    def _sync_voice_overlay_visibility(self) -> None:
        in_voice = self._drawer.interaction_mode == "voice"
        if in_voice and not self._drawer.isVisible():
            self._voice_overlay.position_bottom_right()
            self._voice_overlay.show()
            self._voice_overlay.orb.set_state(
                "confirming" if self._drawer._active_proposal_id else "listening"
            )
        else:
            self._voice_overlay.hide()
            self._voice_overlay.orb.stop_animation()

    def capture_external_hwnd(self, hwnd: int | None = None) -> int | None:
        """Record the foreground Windows HWND if it belongs to a non-Sidekick application."""
        candidate = hwnd if hwnd is not None else get_foreground_hwnd()
        if candidate and candidate not in self._own_hwnds():
            self._last_external_hwnd = int(candidate)
            self._drawer.set_target_hwnd(self._last_external_hwnd)
        return self._last_external_hwnd

    def _position_initial_pill(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            self._pill.move(900, 120)
            return
        geo = screen.availableGeometry()
        x = geo.x() + geo.width() - self._pill.width() - 18
        y = geo.y() + 80
        self._pill.move(self._pill._clamp_to_screen(QPoint(x, y)))

    def _reposition_drawer(self) -> None:
        if not self._drawer.isVisible():
            return
        pill_geo = self._pill.geometry()
        screen = (
            QApplication.screenAt(pill_geo.center())
            or self._pill.screen()
            or QApplication.primaryScreen()
        )
        geo = screen.availableGeometry() if screen else None
        x = pill_geo.right() - self._drawer.width()
        y = pill_geo.bottom() + 8
        if geo:
            max_x = max(geo.x() + 8, geo.x() + geo.width() - self._drawer.width() - 8)
            x = max(geo.x() + 8, min(x, max_x))
            if y + self._drawer.height() > geo.y() + geo.height() - 8:
                y = max(geo.y() + 8, pill_geo.top() - self._drawer.height() - 8)
        self._drawer.move(x, y)

    def show(self) -> None:
        self._pill.show()
        self._pill.ensure_on_screen()
        if _animations_enabled() and self._ensure_mic_on_launch:
            QTimer.singleShot(200, self._verify_startup_mic_access)
        if _animations_enabled() and self._auto_start_ollama:
            QTimer.singleShot(400, self._ensure_startup_ollama_daemon)
        if self._default_interaction_mode == "voice":
            QTimer.singleShot(350, lambda: self.set_interaction_mode("voice"))

    def _ensure_startup_ollama_daemon(self) -> None:
        """Headlessly auto-start local Ollama daemon in the background if port 11434 isn't running yet."""
        mr = getattr(self._drawer._coordinator, "model_router", None)
        local_p = getattr(mr, "local_provider", None) if mr is not None else None
        ensure_fn = getattr(local_p, "ensure_running", None)
        if not callable(ensure_fn):
            return
        cur_mode = self._drawer._mode_combo.currentText()
        if cur_mode not in {"auto", "local"}:
            return
        threading.Thread(
            target=lambda: ensure_fn(),
            name="SidekickOllamaWarmup",
            daemon=True,
        ).start()

    def _verify_startup_mic_access(self) -> None:
        """Verify Windows mic permission & detect concurrent mic apps safely on a worker thread."""
        mic_mgr = getattr(self._drawer._coordinator, "_mic_manager", None)
        if mic_mgr is None:
            return

        def _probe() -> None:
            try:
                st = mic_mgr.ensure_mic_access(auto_unmute=False)
                other_names = [a.app_name for a in st.other_active_apps]
                self._mic_health_bridge.checked.emit(st, other_names)
            except Exception:
                pass

        threading.Thread(target=_probe, name="SidekickStartupMicCheck", daemon=True).start()

    def _apply_mic_health_to_ui(self, st: Any, other_names: list[str]) -> None:
        self._drawer.set_shared_mic_apps(other_names)
        if not st.privacy_allowed or not st.desktop_apps_allowed:
            self._drawer._set_trace_text("Mic blocked by Windows Privacy · Run /mic settings to allow")
            self._notify_user("Windows Microphone Privacy is off for desktop apps. Run /mic settings in Sidekick.")
        elif not st.ready:
            self._drawer._set_trace_text(st.summary)
        elif other_names:
            self._drawer._set_trace_text(
                f"Mic Ready (WASAPI Shared alongside {', '.join(other_names[:2])}) · Click Voice Mode anytime"
            )
        else:
            self._drawer._set_trace_text(f"{st.summary} · Ready for Voice Mode")

    def set_interaction_mode(self, mode: str) -> None:
        """Programmatically switch Sidekick between 'voice' and 'text' modes."""
        is_voice = str(mode).strip().lower() == "voice"
        if self._pill._mic_on != is_voice:
            self._pill._on_mic_clicked(is_voice)
        else:
            self._on_mic_toggled(is_voice)

    def _on_drawer_interaction_mode_changed(self, mode: str) -> None:
        is_voice = mode == "voice"
        if self._pill._mic_on != is_voice:
            self._pill._mic_on = is_voice
            self._pill._mic_btn.setChecked(is_voice)
            self._pill._refresh_toggle_styles()
            self._pill.ensure_on_screen()
        self._apply_voice_mode_state(is_voice)

    def show_pill(self) -> None:
        """Ensure the floating pill is visible, on-screen, and raised."""
        self._pill.show()
        self._pill.ensure_on_screen()
        self._pill.raise_()

    def toggle_drawer(self, target_hwnd: int | None = None) -> None:
        self.capture_external_hwnd(target_hwnd)
        if self._drawer.isVisible():
            self.hide_drawer()
        else:
            self._drawer.suppress_auto_collapse_for(0.6)
            self._drawer.show()
            self._reposition_drawer()
            self._drawer.play_open_animation()
            self._drawer.raise_()
            self._drawer.activateWindow()
            self._drawer._input.setFocus()
            self._sync_voice_overlay_visibility()

    def hide_drawer(self) -> None:
        self._drawer.hide()
        self._sync_voice_overlay_visibility()

    def _on_eye_toggled(self, on: bool) -> None:
        self._drawer.set_permission_indicators(eye_on=on)
        reg = getattr(self._drawer._coordinator, "_registry", None)
        cb = reg.get_agent("code_buddy") if reg is not None else None
        sw = getattr(cb, "screen_watcher", None) if cb is not None else None
        if sw is not None and hasattr(sw, "set_watching"):
            sw.set_watching(on)

    def _on_mic_toggled(self, on: bool) -> None:
        self._drawer.set_interaction_mode("voice" if on else "text", emit_signal=False)
        self._apply_voice_mode_state(on)

    def _get_live_voice(self) -> Any:
        if self._live_voice is None:
            from watchers.gemini_live_voice import GeminiLiveVoiceSession

            self._live_voice = GeminiLiveVoiceSession(
                coordinator=self._drawer._coordinator,
                mic_manager=getattr(self._drawer._coordinator, "_mic_manager", None),
                model=self._gemini_live_model,
                voice_name=self._gemini_live_voice,
                on_audio_level=lambda lvl, st: self._mic_health_bridge.audio_level.emit(lvl, st),
                on_user_transcript=lambda txt: self._mic_health_bridge.live_user_tx.emit(txt),
                on_model_transcript=lambda txt: self._mic_health_bridge.live_model_tx.emit(txt),
                on_tool_response=lambda resp: self._mic_health_bridge.live_tool_resp.emit(resp),
                on_status_changed=lambda st, msg: self._mic_health_bridge.live_status.emit(st, msg),
                on_terminate_requested=lambda: self._mic_health_bridge.live_terminate.emit(),
                on_fallback_to_local=lambda reason: self._mic_health_bridge.live_fallback.emit(reason),
                foreground_provider=lambda: self._last_external_hwnd or get_foreground_hwnd(),
            )
        return self._live_voice

    def _interrupt_live_voice_if_speaking(self) -> bool:
        if self._live_voice is not None and self._live_voice.is_running and self._live_voice.is_speaking:
            self._live_voice.interrupt_playback()
            return True
        return False

    def _on_live_user_transcript(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._drawer._append_bubble("You (Voice)", clean, is_user=True)
        if self._voice_overlay.isVisible():
            self._voice_overlay.set_status("thinking", "Sidekick Live", f'"{clean}"')

    def _on_live_model_transcript(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._drawer._append_bubble("Sidekick", clean, is_user=False)
        short = clean if len(clean) <= 135 else (clean[:132] + "...")
        self._drawer._voice_stage.set_voice_status("listening", "Live Voice · Ready", short)
        if self._voice_overlay.isVisible():
            self._voice_overlay.set_status("listening", "Live Voice · Ready", short)

    def _on_live_tool_response(self, resp: AgentResponse) -> None:
        """Render real workspace cards / confirmation proposals produced by Gemini Live tool calls."""
        self._drawer._on_response(resp)

    def _on_live_status_changed(self, state: str, message: str) -> None:
        self._drawer._voice_stage.set_voice_status(state, message, "")
        if self._voice_overlay.isVisible():
            self._voice_overlay.set_status(state, message)
        self._drawer._set_trace_text(message)

    def _on_live_fallback_to_local(self, reason: str) -> None:
        """Gracefully switch to offline/local WakeWord + warm TTS if Gemini Live is unavailable."""
        if self._drawer.interaction_mode != "voice":
            return
        self._drawer._set_trace_text(f"Live Voice offline ({reason[:48]}) — switched to local voice")
        self._arm_local_wake_watcher(True)

    def _arm_local_wake_watcher(self, on: bool) -> bool:
        reg = getattr(self._drawer._coordinator, "_registry", None)
        vt = reg.get_trigger("voice_ptt") if (reg is not None and hasattr(reg, "get_trigger")) else None
        if vt is not None:
            if hasattr(vt, "set_routing_mode"):
                try:
                    vt.set_routing_mode(RoutingMode(self._drawer._mode_combo.currentText()))
                except Exception:
                    pass
            if hasattr(vt, "set_mic_armed"):
                vt.set_mic_armed(on)
        wake = reg.get_trigger("wake_word") if (reg is not None and hasattr(reg, "get_trigger")) else None
        if wake is not None and hasattr(wake, "set_direct_voice_mode"):
            wake.set_direct_voice_mode(on)
        arm = getattr(wake, "set_armed", None)
        if callable(arm):
            try:
                arm(on)
                return True
            except Exception as exc:
                self._notify_user(f"Voice Mode could not be started: {exc}")
        return False

    def _apply_voice_mode_state(self, on: bool) -> None:
        self._drawer.set_permission_indicators(mic_on=on)
        self._drawer.set_voice_listening(False)
        self._pill.set_mic_listening(False)
        if not on:
            if self._live_voice is not None:
                self._live_voice.stop()
            if self._voice_tts is not None:
                self._voice_tts.stop_speaking()
            if self._arm_local_wake_watcher(False):
                self._drawer._set_trace_text("Text Mode · Microphone off (click Voice or press Alt+Space)")
            self._sync_voice_overlay_visibility()
            return

        mic_mgr = getattr(self._drawer._coordinator, "_mic_manager", None)
        if mic_mgr is not None and _animations_enabled():
            try:
                st = mic_mgr.ensure_mic_access(auto_unmute=True)
                self._drawer.set_shared_mic_apps([a.app_name for a in st.other_active_apps])
                if not st.privacy_allowed or not st.desktop_apps_allowed:
                    self._drawer._set_trace_text("Windows Mic Privacy is OFF — run /mic settings to enable")
                    self._notify_user("Enable desktop microphone access in Windows Privacy Settings (/mic settings).")
            except Exception:
                pass

        cur_route = self._drawer._mode_combo.currentText()
        use_gemini_live = (
            _animations_enabled()
            and self._gemini_live_enabled
            and cur_route != "local"
        )
        if use_gemini_live:
            live = self._get_live_voice()
            if live.is_configured:
                self._arm_local_wake_watcher(False)
                if live.start():
                    self._drawer._voice_stage.set_voice_status(
                        "listening",
                        "Live Voice · Talk naturally",
                        "Real-time conversation with full workspace control. Say 'Hey Sidekick switch off' to quit.",
                    )
                    self._drawer._set_trace_text("Gemini Live Voice ON (Fola) · Talk naturally hands-free")
                    self._sync_voice_overlay_visibility()
                    return

        # Local / offline / headless fallback: warm persistent Windows TTS + snappy WakeWordWatcher
        if _animations_enabled() and self._voice_tts is not None:
            self._voice_tts.prewarm()
        if self._arm_local_wake_watcher(True):
            shared = self._drawer._shared_mic_apps
            share_msg = f" (sharing mic with {', '.join(shared[:2])})" if shared else ""
            self._drawer._set_trace_text(f"Voice Mode ON{share_msg} · Speak any task hands-free")
        self._sync_voice_overlay_visibility()

    def handle_wake_detected(self, event: AgentEvent) -> None:
        """Surface wake-word listening state without taking focus from the active app."""
        hwnd = event.target_hwnd
        self.capture_external_hwnd(hwnd)
        if not self._drawer.isVisible():
            self._drawer.show()
            self._reposition_drawer()
            self._drawer.play_open_animation()
        self._drawer.set_voice_listening(True)
        self._pill.set_mic_listening(True)
        self._drawer._working_bar.start_working("Listening for your command...")
        QTimer.singleShot(15000, lambda: self._clear_wake_listening())

    def _clear_wake_listening(self) -> None:
        if self._drawer._voice_listening:
            self._drawer.set_voice_listening(False)
            self._pill.set_mic_listening(False)
            self._drawer._working_bar.stop_working()

    def handle_voice_event(self, event: AgentEvent) -> None:
        """Simple Voice-to-Text handoff: run transcribed speech through the exact text command pipeline."""
        self.capture_external_hwnd(event.target_hwnd)
        self._drawer.set_voice_listening(False)
        self._pill.set_mic_listening(False)
        spoken = (event.text or "").strip()
        if not spoken:
            return
        if is_shutdown_command(spoken):
            self.quit()
            return
        if self._drawer._has_research_agent() and looks_like_research_request(spoken):
            self.hide_all_for_research()
            stealth_ev = event.model_copy(
                update={"metadata": {**(event.metadata or {}), "stealth_research": True}}
            )
            if _animations_enabled():
                QTimer.singleShot(220, lambda ev=stealth_ev: self._drawer.dispatch_bus_event(ev))
            else:
                self._drawer.dispatch_bus_event(stealth_ev)
            return
        if self._voice_overlay.isVisible():
            self._voice_overlay.set_status("thinking", "Running command...", f'"{spoken}"')
        elif not self._drawer.isVisible():
            self._drawer.show()
            self._reposition_drawer()
        self._drawer._voice_stage.set_voice_status("thinking", "Running command...", f'"{spoken}"')
        self._drawer.dispatch_bus_event(event)

    def handle_task_progress_event(self, event: AgentEvent) -> None:
        progress = event.metadata.get("task_progress")
        if not isinstance(progress, dict):
            return
        if not self._drawer.isVisible():
            self._drawer.show()
            self._reposition_drawer()
        self._drawer.update_task_progress(progress)

    def update_notifications_badge(self, count: int) -> None:
        """Update the Notifications nav badge live when webhooks or Discord alerts arrive."""
        if "notifications" in self._drawer._nav_items:
            self._drawer._nav_items["notifications"].set_badge(max(0, int(count)))

    def handle_afk_event(self, event: AgentEvent) -> None:
        """Surface the 'While You Were Away' DigestCard when user returns with unread alerts."""
        reg = getattr(self._drawer._coordinator, "_registry", None)
        afk = reg.get_agent("afk_digest") if reg is not None else None
        pending = afk.pending_count() if (afk is not None and hasattr(afk, "pending_count")) else 0
        if pending <= 0 and not event.metadata.get("simulated"):
            return
        if not self._drawer.isVisible():
            self.toggle_drawer(event.target_hwnd)
        self._drawer.dispatch_bus_event(event)

    def handle_clipboard_event(self, event: AgentEvent) -> None:
        """Surface a background clipboard snip ONLY when auto-triggering is explicitly enabled."""
        if not self._clipboard_auto_trigger:
            return
        if not self._drawer.isVisible():
            self.toggle_drawer(event.target_hwnd)
        self._drawer.dispatch_bus_event(event)

    def handle_watch_snap_event(self, event: AgentEvent) -> None:
        """Surface a Watch Mode error detection in the drawer."""
        if not self._drawer.isVisible():
            self.toggle_drawer(event.target_hwnd)
        self._drawer.dispatch_bus_event(event)

    def _on_snap(self, target_hwnd: int | None = None) -> None:
        hwnd = self.capture_external_hwnd(target_hwnd)
        if not self._drawer.isVisible():
            self.toggle_drawer(hwnd)
        self._drawer.trigger_snap(hwnd)

    def _on_voice_ptt(self, target_hwnd: int | None = None) -> None:
        if self._voice_tts is not None:
            self._voice_tts.stop_speaking()
        hwnd = self.capture_external_hwnd(target_hwnd)
        if not self._drawer.isVisible():
            self.toggle_drawer(hwnd)
        self._drawer.trigger_voice_ptt(hwnd)

    def _open_local_file(self, path: Path | None, label: str) -> None:
        if path is None:
            self._notify_user(f"{label} path is not configured.")
            return
        try:
            resolved = path.resolve()
            if not resolved.exists():
                if label == "Audit Log":
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    resolved.touch(exist_ok=True)
                else:
                    self._notify_user(f"{label} not found: {resolved}")
                    return
            if sys.platform == "win32" and hasattr(os, "startfile"):
                os.startfile(str(resolved))  # noqa: S606
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(resolved)))
        except Exception as exc:
            self._notify_user(f"Could not open {label}: {exc}")

    def _notify_user(self, message: str) -> None:
        if self._tray is not None:
            self._tray.showMessage("Sidekick", message, QSystemTrayIcon.MessageIcon.Information, 3000)

    def _init_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        pix = QPixmap(32, 32)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor("#4C7DFF"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(2, 2, 28, 28)
        painter.end()

        tray = QSystemTrayIcon(QIcon(pix), self._pill)
        menu = QMenu()

        act_toggle = QAction("Toggle Sidekick", menu)
        act_toggle.triggered.connect(lambda: self.toggle_drawer())
        menu.addAction(act_toggle)

        act_show_pill = QAction("Show Pill", menu)
        act_show_pill.triggered.connect(self.show_pill)
        menu.addAction(act_show_pill)

        menu.addSeparator()

        act_audit = QAction("Open Audit Log", menu)
        act_audit.triggered.connect(lambda: self._open_local_file(self._audit_log_path, "Audit Log"))
        menu.addAction(act_audit)

        act_config = QAction("Open config.json", menu)
        act_config.triggered.connect(lambda: self._open_local_file(self._config_path, "config.json"))
        menu.addAction(act_config)

        menu.addSeparator()

        act_quit = QAction("Quit", menu)
        act_quit.triggered.connect(self.quit)
        menu.addAction(act_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(
            lambda reason: self.toggle_drawer()
            if reason == QSystemTrayIcon.ActivationReason.Trigger
            else None
        )
        tray.setToolTip("Sidekick — Local Sidebar Buddy")
        tray.show()
        self._tray = tray

    def quit(self) -> None:
        if self._live_voice is not None:
            self._live_voice.stop()
        self._voice_tts.stop()
        active_processes.terminate_all()
        self._voice_overlay.orb.stop_animation()
        self._voice_overlay.close()
        self._research_toast.stop_and_close()
        self._focus_timer.stop()
        if self._vram_timer is not None:
            self._vram_timer.stop()
        self._drawer.shutdown()
        self._drawer.close()
        self._pill.close()
        if self._tray:
            self._tray.hide()
        self._on_quit()
        QApplication.quit()
