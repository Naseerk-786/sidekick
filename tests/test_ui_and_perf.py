"""Headless PySide6 UI interaction tests and real process RAM / toggle latency verification."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import ActionProposal, AgentEvent, AgentResponse
from core.event_bus import EventBus
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.cards import ActionConfirmationCard, DigestCard, PromptCopyCard
from ui.sidebar import SidekickShell, format_message_html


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


def test_format_message_html_monospace_and_xss_escape() -> None:
    raw = (
        "Directory structure:\n"
        "project/\n"
        "├── src/\n"
        "│   └── main.py\n"
        "└── <script>alert(1)</script>\n"
        "M  src/main.py\n"
        "`inline` **bold**"
    )
    rendered = format_message_html(raw)
    assert "<pre style=" in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<b>bold</b>" in rendered


def test_pill_drag_clamping_and_capture_indicators(tmp_path: Path) -> None:
    app = _qapp()
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path)))
    reg.register_agent(UIActionAgent(policy, audit))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 390, "drawer_height": 560, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.show()
    app.processEvents()

    # WindowDoesNotAcceptFocus flag must be set so pill clicks do not steal target HWND
    assert bool(shell.pill.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)

    # Simulate dragging far off-screen to top-left and bottom-right
    screen = QApplication.primaryScreen()
    assert screen is not None
    avail = screen.availableGeometry()

    press_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPoint(10, 10),
        QPoint(shell.pill.x() + 10, shell.pill.y() + 10),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    shell.pill.mousePressEvent(press_ev)

    far_nw = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(10, 10),
        QPoint(-9999, -9999),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    shell.pill.mouseMoveEvent(far_nw)
    assert shell.pill.x() >= avail.x()
    assert shell.pill.y() >= avail.y()

    far_se = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPoint(10, 10),
        QPoint(99999, 99999),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    shell.pill.mouseMoveEvent(far_se)
    assert shell.pill.x() + shell.pill.width() <= avail.x() + avail.width() + 1
    assert shell.pill.y() + shell.pill.height() <= avail.y() + avail.height() + 1

    # Toggle Eye and Mic; verify persistent indicators remain even after command updates trace label
    shell.pill._on_eye_clicked(True)
    shell.pill._on_mic_clicked(True)
    assert "EYE ACTIVE" in shell.drawer._eye_indicator.text()
    assert "MIC ACTIVE" in shell.drawer._mic_indicator.text()
    assert "Eye ON" in shell.pill._eye_btn.text()
    assert "Mic ON" in shell.pill._mic_btn.text()

    # Submit /help through drawer worker -> trace updates, persistent EYE/MIC badges stay active
    initial_count = shell.drawer._feed_layout.count()
    shell.drawer.submit_text("/help")
    _wait_until(app, lambda: shell.drawer._feed_layout.count() >= initial_count + 2)
    assert "EYE ACTIVE" in shell.drawer._eye_indicator.text()
    assert "MIC ACTIVE" in shell.drawer._mic_indicator.text()
    assert len(bus.recent_events()) >= 1

    shell.drawer.shutdown()
    shell.pill.close()
    app.processEvents()


def test_drawer_hwnd_propagation_popup_guard_and_cards(tmp_path: Path, monkeypatch) -> None:
    app = _qapp()
    (tmp_path / "hello.txt").write_text("world", encoding="utf-8")
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path)))
    reg.register_agent(UIActionAgent(policy, audit))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 390, "drawer_height": 560, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
        audit_log_path=tmp_path / "actions.jsonl",
        config_path=ROOT_DIR / "config.json",
    )
    shell.show()
    shell.toggle_drawer(target_hwnd=77777)
    app.processEvents()
    assert shell.drawer.isVisible()
    assert shell.last_external_hwnd == 77777
    assert "77777" in shell.drawer._target_indicator.toolTip()

    # Popup guard: ActivationChange must NOT collapse drawer while a combo popup is active
    from PySide6.QtCore import QEvent

    collapse_signals: list[bool] = []
    shell.drawer.collapse_requested.connect(lambda: collapse_signals.append(True))
    monkeypatch.setattr(QApplication, "activePopupWidget", staticmethod(lambda: shell.drawer._mode_combo))
    monkeypatch.setattr(shell.drawer, "isActiveWindow", lambda: False)
    shell.drawer.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert collapse_signals == []

    # Cloud + Redaction badges + PromptCopyCard + DigestCard rendering
    cloud_resp = AgentResponse(
        message="Cloud response",
        is_local=False,
        model_used="gemini-pro",
        routing_reason="manual_cloud",
        redactions_applied=2,
        prompt_card_text="Fix main.py",
        digest_items=[{"source": "discord", "priority": "high", "summary": "Epoch 10 done"}],
    )
    shell.drawer._on_response(cloud_resp)
    assert "Cloud" in shell.drawer._model_badge.text()

    # Test card interactions
    p = ActionProposal(kind="create_dir", target_path=str(tmp_path / "cdir"), summary="Create cdir")
    c_action = ActionConfirmationCard(p)
    decisions: list[tuple[str, bool]] = []
    c_action.decided.connect(lambda aid, ok: decisions.append((aid, ok)))
    c_action._confirm_btn.click()
    assert decisions == [(p.action_id, True)]
    assert not c_action._confirm_btn.isEnabled()

    monkeypatch.setattr("ui.cards.pyperclip.copy", lambda _txt: None)
    c_prompt = PromptCopyCard("Test prompt")
    inserted: list[str] = []
    c_prompt.insert_requested.connect(inserted.append)
    c_prompt._copy_text()
    assert c_prompt._copied_label.text() == "Copied"
    c_prompt.findChildren(type(c_action._confirm_btn))[1].click()
    assert inserted == ["Test prompt"]

    c_digest_empty = DigestCard([])
    assert c_digest_empty is not None

    # Verify Stage Paste via drawer preserves target_hwnd=77777 in EventBus
    before_events = len(bus.recent_events())
    shell.drawer.submit_text("/paste snippet")
    _wait_until(app, lambda: len(bus.recent_events()) > before_events)
    last_ev = bus.recent_events()[-1]
    assert last_ev.target_hwnd == 77777
    assert last_ev.metadata.get("target_hwnd") == 77777

    # Tray menu has expanded actions if tray is available
    if shell._tray is not None:
        menu_texts = [a.text() for a in shell._tray.contextMenu().actions() if a.text()]
        for expected in ("Toggle Sidekick", "Show Pill", "Open Audit Log", "Open config.json", "Quit"):
            assert expected in menu_texts

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()


def test_real_process_memory_and_toggle_latency_within_plan_thresholds() -> None:
    """Spawn a clean headless Sidekick process and assert <= 100 MB RSS and < 150 ms toggle."""
    probe_script = r"""
import ctypes, json, sys, time
from ctypes import wintypes
sys.path.insert(0, r'd:\winterintern\sidekick')

class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD),
        ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
    ]

def get_rss_mb():
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    assert ok
    return pmc.WorkingSetSize / (1024 * 1024)

from PySide6.QtWidgets import QApplication
from core.config import load_config
from core.event_bus import EventBus
from app import build_application
from ui.sidebar import SidekickShell

cfg = load_config(r'd:\winterintern\sidekick\config.json')
qapp = QApplication([])
bus = EventBus(frame_buffer_size=cfg.frame_buffer_size)
_reg, coord, _pol, _aud = build_application(cfg, event_bus=bus)
shell = SidekickShell(coordinator=coord, ui_cfg=cfg.ui.model_dump(), on_quit_callback=lambda: None, event_bus=bus)
shell.show()
qapp.processEvents()
idle_rss_mb = get_rss_mb()

latencies = []
for _ in range(10):
    t0 = time.perf_counter()
    shell.toggle_drawer()
    qapp.processEvents()
    latencies.append((time.perf_counter() - t0) * 1000.0)
    shell.toggle_drawer()
    qapp.processEvents()

shell.drawer.shutdown()
shell.pill.close()
qapp.processEvents()
print(json.dumps({
    "idle_rss_mb": round(idle_rss_mb, 2),
    "avg_toggle_ms": round(sum(latencies) / len(latencies), 2),
    "max_toggle_ms": round(max(latencies), 2),
}))
"""
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    assert metrics["idle_rss_mb"] <= 100.0, f"RSS exceeded 100 MB budget: {metrics}"
    assert metrics["avg_toggle_ms"] < 150.0, f"Average toggle exceeded 150 ms: {metrics}"
    assert metrics["max_toggle_ms"] < 150.0, f"Max toggle exceeded 150 ms: {metrics}"


def test_navigation_sidebar_search_active_state_and_collapse(tmp_path: Path) -> None:
    app = _qapp()
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path)))
    reg.register_agent(UIActionAgent(policy, audit))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 660, "drawer_height": 620, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.toggle_drawer()
    app.processEvents()

    assert shell.drawer._nav_expanded is True
    assert not shell.drawer._nav_panel.isHidden()
    assert shell.drawer._active_nav_id == "assistant"
    assert shell.drawer._view_title.text() == "Assistant"
    assert set(shell.drawer._nav_items.keys()) == {
        "assistant",
        "workspace",
        "git",
        "scaffold",
        "notifications",
        "status",
    }

    # Search filtering hides non-matching items and shows matching ones
    shell.drawer._nav_search.setText("git")
    app.processEvents()
    assert not shell.drawer._nav_items["git"].isHidden()
    assert shell.drawer._nav_items["workspace"].isHidden()

    shell.drawer._nav_search.clear()
    app.processEvents()
    assert not shell.drawer._nav_items["workspace"].isHidden()

    # Clicking a navigation item updates active state and dispatches command
    before_count = shell.drawer._feed_layout.count()
    shell.drawer._on_nav_clicked("workspace")
    _wait_until(app, lambda: shell.drawer._feed_layout.count() >= before_count + 2)
    assert shell.drawer._active_nav_id == "workspace"
    assert shell.drawer._view_title.text() == "Workspace"
    assert shell.drawer._nav_items["workspace"]._active is True
    assert shell.drawer._nav_items["assistant"]._active is False

    # Collapsing left nav sidebar hides left panel and reveals expand button
    shell.drawer.set_nav_expanded(False)
    app.processEvents()
    assert shell.drawer._nav_panel.isHidden()
    assert not shell.drawer._nav_expand_btn.isHidden()

    # Collapsible trace panel starts collapsed and toggles cleanly
    assert shell.drawer._trace_expanded is False
    assert shell.drawer._trace_container.isHidden()
    shell.drawer._trace_toggle_btn.click()
    app.processEvents()
    assert shell.drawer._trace_expanded is True
    assert not shell.drawer._trace_container.isHidden()
    shell.drawer.set_trace_expanded(False)
    app.processEvents()
    assert shell.drawer._trace_container.isHidden()

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()
