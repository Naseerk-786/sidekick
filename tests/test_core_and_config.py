"""Tests for SidekickConfig validation, EventBus middleware/errors, PluginRegistry, and app wiring."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from app import HotkeySignalBridge, HotkeyTrigger, _wire_hotkey_bus, build_application
from core.config import (
    DEFAULT_CONFIG_PATH,
    ConfigValidationError,
    SidekickConfig,
    load_config,
    load_config_with_warnings,
)
from core.contracts import AgentEvent, AgentManifest, AgentResponse, ModelRequest, ModelResponse
from core.event_bus import EventBus, FrameRingBuffer, make_frame_enricher
from core.ports import BaseAgent, BaseModelProvider, BaseTrigger
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def test_real_config_json_strict_validation() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert isinstance(cfg, SidekickConfig)
    assert cfg.allowed_roots == ["D:\\"]
    assert cfg.blocked_write_roots == ["C:\\"]
    assert cfg.ui.drawer_width >= 280
    assert cfg.enabled_plugins.agents["workspace"] is True


def test_sidekick_config_validation_and_recovery(tmp_path: Path) -> None:
    # Missing file
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigValidationError):
        load_config(missing)
    cfg_def, warns = load_config_with_warnings(missing)
    assert isinstance(cfg_def, SidekickConfig)
    assert warns

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(bad_json)
    cfg_bad, warns_bad = load_config_with_warnings(bad_json)
    assert cfg_bad.allowed_roots == ["D:\\"]
    assert any("Malformed JSON" in w for w in warns_bad)

    # Non-dict JSON root
    arr_json = tmp_path / "array.json"
    arr_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(arr_json)
    _, warns_arr = load_config_with_warnings(arr_json)
    assert warns_arr

    # Partial invalid fields -> strict fails, warning loader recovers valid fields
    partial_cfg = tmp_path / "partial.json"
    partial_cfg.write_text(
        json.dumps(
            {
                "allowed_roots": [],  # invalid (must be non-empty)
                "vram_min_free_gb": -5.0,  # invalid (< 0.5)
                "ui": {"drawer_width": 450, "drawer_height": 620, "default_mode": "LOCAL"},
                "audit_log_path": "custom_logs/actions.jsonl",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError):
        load_config(partial_cfg)

    recovered, rec_warnings = load_config_with_warnings(partial_cfg)
    assert recovered.allowed_roots == ["D:\\"]
    assert recovered.vram_min_free_gb == 2.5
    assert recovered.ui.drawer_width == 450
    assert recovered.ui.default_mode.value == "local"
    assert recovered.audit_log_path == "custom_logs/actions.jsonl"
    assert len(rec_warnings) >= 2


def test_event_bus_middleware_frame_buffer_and_error_isolation() -> None:
    with pytest.raises(ValueError):
        FrameRingBuffer(maxlen=0)

    ring = FrameRingBuffer(maxlen=2)
    ring.push("")
    ring.push("f1.png")
    ring.push("f2.png")
    ring.push("f3.png")
    assert ring.latest() == ["f2.png", "f3.png"]
    assert ring.latest(1) == ["f3.png"]
    assert ring.latest(0) == []

    errors_seen: list[str] = []
    bus = EventBus(
        history_size=10,
        frame_buffer_size=2,
        on_error=lambda stage, exc, ev: errors_seen.append(f"{stage}:{type(exc).__name__}"),
    )
    bus.frame_buffer.push("frame_a.png")
    bus.frame_buffer.push("frame_b.png")

    def broken_mw(ev: AgentEvent) -> AgentEvent:
        raise RuntimeError("mw boom")

    bus.add_middleware(broken_mw)
    bus.add_middleware(make_frame_enricher(bus.frame_buffer))

    received_chat: list[AgentEvent] = []
    received_all: list[AgentEvent] = []

    def broken_sub(ev: AgentEvent) -> None:
        raise ValueError("sub boom")

    bus.subscribe("chat", broken_sub)
    bus.subscribe("chat", received_chat.append)
    bus.subscribe("*", received_all.append)

    assert bus.subscriber_count("chat") == 2
    assert bus.subscriber_count() == 3

    # Chat without eye_enabled -> frames NOT attached
    ev1 = bus.publish(AgentEvent(trigger="chat", text="hi"))
    assert ev1 is not None
    assert ev1.frames == []
    assert len(received_chat) == 1
    assert len(received_all) == 1
    assert len(bus.recent_errors()) == 2
    assert len(errors_seen) == 2

    # Snap -> frames ARE attached
    ev2 = bus.publish(AgentEvent(trigger="snap", text=""))
    assert ev2 is not None
    assert ev2.frames == ["frame_a.png", "frame_b.png"]

    # Middleware drop (returns None) prevents subscribers from running
    def drop_all(ev: AgentEvent) -> None:
        return None

    bus.remove_middleware(broken_mw)
    bus.add_middleware(drop_all)
    dropped = bus.publish(AgentEvent(trigger="chat", text="drop me"))
    assert dropped is None
    assert len(received_chat) == 1

    bus.unsubscribe("chat", received_chat.append)
    assert bus.subscriber_count("chat") == 1
    bus.clear()
    assert bus.subscriber_count() == 0
    assert len(bus.frame_buffer) == 0


class _BrokenTrigger(BaseTrigger):
    trigger_id = "broken_trig"

    def start(self) -> None:
        raise OSError("hook failed")

    def stop(self) -> None:
        raise RuntimeError("stop failed")


class _HealthyTrigger(BaseTrigger):
    trigger_id = "healthy_trig"

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class _DummyProvider(BaseModelProvider):
    provider_id = "mock_local"

    def generate(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(text="ok", model_used="mock")


class _MutableAgent(BaseAgent):
    def __init__(self, intents: list[str]) -> None:
        self._intents = intents

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="mutable",
            name="Mutable",
            description="Test re-registration",
            intents=self._intents,
        )

    def execute(self, event: AgentEvent, context=None) -> AgentResponse:
        return AgentResponse(message="ok")


def test_plugin_registry_disable_all_and_isolation(tmp_path: Path) -> None:
    # Disable EVERY agent and trigger cleanly
    flags = {
        "agents": {"workspace": False, "git_tools": False, "ui_action": False},
        "triggers": {"hotkey": False, "broken_trig": False, "healthy_trig": False},
    }
    registry = PluginRegistry(flags)
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")

    assert registry.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path))) is False
    assert registry.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path))) is False
    assert registry.register_agent(UIActionAgent(policy, audit)) is False
    assert registry.register_trigger(_HealthyTrigger()) is False
    assert registry.list_manifests() == []
    assert registry.list_triggers() == []

    # Coordinator still responds cleanly with zero crashes when every plugin is disabled
    coord = RuleCoordinator(registry, audit, default_root=str(tmp_path))
    for cmd in ("/tree", "/advise", "/git", "/open", "/mkdir demo", "/scaffold demo", "/paste hi"):
        resp = coord.handle(AgentEvent(trigger="chat", text=cmd))
        assert resp.ok is False
        assert "disabled" in resp.message.lower()

    assert coord.handle(AgentEvent(trigger="chat", text="/help")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="/status")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="/plugins")).ok is True

    # Trigger isolation & stale-intent cleanup on re-registration
    reg2 = PluginRegistry({"triggers": {"broken_trig": True, "healthy_trig": True}})
    healthy = _HealthyTrigger()
    assert reg2.register_trigger(_BrokenTrigger()) is True
    assert reg2.register_trigger(healthy) is True
    errs = reg2.start_triggers()
    assert "broken_trig" in errs
    assert healthy.started is True
    reg2.stop_triggers()
    assert healthy.stopped is True

    reg2.register_provider(_DummyProvider())
    assert reg2.list_providers() == ["mock_local"]
    assert reg2.get_provider("mock_local") is not None

    reg2.register_agent(_MutableAgent(["intent_a", "intent_b"]))
    assert reg2.resolve_intent("intent_a") is not None
    reg2.register_agent(_MutableAgent(["intent_b"]))
    assert reg2.resolve_intent("intent_a") is None
    assert reg2.resolve_intent("intent_b") is not None
    snap = reg2.status()
    assert "broken_trig" in snap["trigger_errors"]


def test_build_application_root_isolation_and_hotkey_bus(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    _qapp = QApplication.instance() or QApplication([])

    custom_root = tmp_path / "isolated_root"
    custom_root.mkdir()
    cfg = SidekickConfig(
        allowed_roots=[str(custom_root)],
        audit_log_path=str(tmp_path / "actions.jsonl"),
    )
    bus = EventBus()
    reg, coord, policy, audit = build_application(cfg, event_bus=bus)
    assert reg.get_agent("workspace") is not None
    assert reg.get_agent("git_tools") is not None
    assert reg.get_agent("ui_action") is not None
    # default_root must NOT escape allowed_roots[0] even when D:\winterintern exists on host
    assert coord._default_root == str(custom_root)
    assert policy.evaluate_action("scan_tree", str(custom_root)).allowed is True

    # Wire HotkeyTrigger -> EventBus -> HotkeySignalBridge
    bridge = HotkeySignalBridge()
    _wire_hotkey_bus(bus, bridge)
    seen_toggle: list[object] = []
    seen_snap: list[object] = []
    seen_voice: list[object] = []
    bridge.toggle_drawer.connect(seen_toggle.append)
    bridge.snap_help.connect(seen_snap.append)
    bridge.voice_ptt.connect(seen_voice.append)

    monkeypatch.setattr("app.get_foreground_hwnd", lambda: 424242)
    trig = HotkeyTrigger(
        {
            "toggle_drawer": "<ctrl>+<shift>+<space>",
            "snap_help": "<ctrl>+<shift>+e",
            "voice_ptt": "<alt>+<space>",
            "bad_combo": "<<<not-a-hotkey>>>",
        },
        bridge=bridge,
        event_bus=bus,
    )
    mapping = trig._build_mapping(include_voice=True)
    assert "<ctrl>+<shift>+<space>" in mapping
    assert "<<<not-a-hotkey>>>" not in mapping

    mapping["<ctrl>+<shift>+<space>"]()
    mapping["<ctrl>+<shift>+e"]()
    mapping["<alt>+<space>"]()
    assert seen_toggle == [424242]
    assert seen_snap == [424242]
    assert seen_voice == [424242]

    # HotkeyTrigger fallback when first GlobalHotKeys(all) raises
    attempts: list[dict] = []

    class _FakeGlobalHotKeys:
        def __init__(self, hotkeys):
            attempts.append(hotkeys)
            if "<alt>+<space>" in hotkeys:
                raise RuntimeError("Alt+Space conflict")

        def start(self):
            return None

        def stop(self):
            return None

    monkeypatch.setattr("app.keyboard.GlobalHotKeys", _FakeGlobalHotKeys)
    trig.start()
    assert len(attempts) == 2
    assert "<alt>+<space>" not in attempts[1]
    assert trig.start_error is None
    trig.stop()
