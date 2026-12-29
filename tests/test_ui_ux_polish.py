"""Tests for Raycast sidebar animations, active accent bar, command history, chips, copy & clear UX."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QPushButton

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentResponse
from core.event_bus import EventBus
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.sidebar import SidekickShell, _SuggestionChipBar


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_until(app: QApplication, predicate, timeout_ms: int = 3000) -> None:
    import time

    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Timed out waiting for Qt UI condition"


def _make_shell(tmp_path: Path) -> tuple[SidekickShell, RuleCoordinator]:
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "ux_actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path)))
    reg.register_agent(UIActionAgent(policy, audit))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 760, "drawer_height": 620, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    return shell, coord


def test_nav_active_accent_command_history_and_working_bar(tmp_path: Path) -> None:
    app = _qapp()
    shell, _coord = _make_shell(tmp_path)
    shell.toggle_drawer()
    app.processEvents()

    # 1. Active blue accent bar on active nav item only
    assert "#4C7DFF" in shell.drawer._nav_items["assistant"]._accent_bar.styleSheet()
    assert "transparent" in shell.drawer._nav_items["git"]._accent_bar.styleSheet()
    shell.drawer._set_active_nav("git")
    assert "#4C7DFF" in shell.drawer._nav_items["git"]._accent_bar.styleSheet()
    assert "transparent" in shell.drawer._nav_items["assistant"]._accent_bar.styleSheet()

    # 2. Composer Up/Down command history with draft preservation
    inp = shell.drawer._input
    inp.record("open brave")
    inp.record("check my git changes")
    inp.record("check my git changes")  # duplicate consecutive ignored
    assert inp.command_history == ["open brave", "check my git changes"]

    inp.setText("in progress draft")
    up_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
    down_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
    inp.keyPressEvent(up_ev)
    assert inp.text() == "check my git changes"
    inp.keyPressEvent(up_ev)
    assert inp.text() == "open brave"
    inp.keyPressEvent(down_ev)
    assert inp.text() == "check my git changes"
    inp.keyPressEvent(down_ev)
    assert inp.text() == "in progress draft"

    # 3. Working bar pulses cleanly and hides when stopped
    wb = shell.drawer._working_bar
    assert wb.isHidden()
    wb.start_working("Checking...")
    assert not wb.isHidden()
    wb._tick()
    assert wb._phase == 1
    wb.stop_working()
    assert wb.isHidden()

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()


def test_chips_bubble_copy_clear_chat_and_header_drag_clamping(
    tmp_path: Path, monkeypatch
) -> None:
    app = _qapp()
    shell, coord = _make_shell(tmp_path)
    shell.toggle_drawer()
    app.processEvents()

    # 1. Starter chips exist inside initial welcome bubble and clicking submits command
    chip_bars = shell.drawer._feed_widget.findChildren(_SuggestionChipBar)
    assert len(chip_bars) == 1
    assert len(chip_bars[0].chip_buttons) == 5

    # 2. Contextual quick_chips render when response provides metadata["quick_chips"]
    before_count = shell.drawer._feed_layout.count()
    shell.drawer._on_response(
        AgentResponse(
            message="Did you mean one of these?",
            ok=False,
            metadata={"quick_chips": ["open notepad", "find plan"]},
        )
    )
    app.processEvents()
    assert shell.drawer._feed_layout.count() == before_count + 1
    all_chip_bars = shell.drawer._feed_widget.findChildren(_SuggestionChipBar)
    assert len(all_chip_bars) == 2
    assert [b.text() for b in all_chip_bars[-1].chip_buttons] == ["open notepad", "find plan"]

    # Clicking a contextual chip triggers submit_text
    submitted: list[str] = []
    monkeypatch.setattr(shell.drawer, "submit_text", lambda txt, trigger="chat": submitted.append(txt))
    all_chip_bars[-1].chip_buttons[0].click()
    assert submitted == ["open notepad"]

    # 3. Assistant bubble Copy button copies plain response text
    copied: list[str] = []
    monkeypatch.setattr("ui.sidebar.pyperclip.copy", lambda txt: copied.append(txt))
    copy_btns = shell.drawer._feed_widget.findChildren(QPushButton, "BubbleCopyBtn")
    assert len(copy_btns) >= 2
    copy_btns[-1].click()
    assert copied == ["Did you mean one of these?"]

    # 4. Clear conversation (Ctrl+L) resets feed back to single welcome bubble + clears history
    coord._history.append({"user_text": "dummy"})
    ctrl_l = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    shell.drawer.keyPressEvent(ctrl_l)
    app.processEvents()
    # Feed contains exactly 1 welcome widget + 1 bottom stretch spacer = 2 items
    assert shell.drawer._feed_layout.count() == 2
    assert len(coord.get_history()) == 0

    # 5. Frameless drawer header drag clamps cleanly inside screen geometry
    screen = QApplication.primaryScreen()
    assert screen is not None
    avail = screen.availableGeometry()
    press_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPoint(200, 18),
        QPoint(shell.drawer.x() + 200, shell.drawer.y() + 18),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    shell.drawer.mousePressEvent(press_ev)
    drag_ev = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(200, 18),
        QPoint(-9999, -9999),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    shell.drawer.mouseMoveEvent(drag_ev)
    assert shell.drawer.x() >= avail.x()
    assert shell.drawer.y() >= avail.y()

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()
