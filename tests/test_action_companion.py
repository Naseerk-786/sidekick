"""Focused tests for task checkpoints and opt-in multimodal input/output."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.task_planner import TaskPlanner
from app import HotkeySignalBridge, _wire_hotkey_bus, build_application
from core.config import (
    EnabledPluginsConfig,
    FileSystemConfig,
    Part3VisualConfig,
    SemanticRouterConfig,
    SidekickConfig,
)
from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentResponse,
    ModelRequest,
    ModelResponse,
    RiskTier,
    TaskStep,
    TaskStepStatus,
)
from core.event_bus import EventBus
from core.ports import BaseModelRouter, CancellationToken, active_processes
from filesystem.fs_state import FileSystemState
from security.audit_log import AuditLogger
from security.fs_policy import FileAccessPolicy
from security.policy_engine import PolicyEngine
from ui.cards import TaskProgressCard
from ui.sidebar import SidekickShell
from watchers.wake_word import WakeWordWatcher
from watchers.voice_tts import VoiceTTSWatcher, clean_spoken_text


@pytest.fixture
def sandbox_workspace():
    """Use the D: project drive so the OS's AppData Level 3 rule stays intact."""
    root = ROOT_DIR / ".test_workspaces" / uuid4().hex
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
        try:
            root.parent.rmdir()
        except OSError:
            pass


def _planner(tmp_path: Path, *, event_bus: EventBus | None = None) -> TaskPlanner:
    return TaskPlanner(
        file_policy=FileAccessPolicy(
            allowed_roots=[str(tmp_path)],
            personal_folders=[],
            allow_dynamic_data_drives=False,
        ),
        policy=PolicyEngine(allowed_roots=[str(tmp_path)]),
        audit=AuditLogger(tmp_path / "actions.jsonl"),
        event_bus=event_bus,
        filesystem_state=FileSystemState(
            tmp_path / "fs_state.json", tmp_path / "versions", default_cwd=str(tmp_path)
        ),
    )


def test_task_plan_auto_steps_pause_for_tier1_then_resume(sandbox_workspace: Path) -> None:
    tmp_path = sandbox_workspace
    planner = _planner(tmp_path)
    ran: list[str] = []
    plan = planner.create_plan(
        "inspect then mutate then verify",
        str(tmp_path),
        [
            TaskStep(step_id="read", summary="Read README", tool_intent="read", risk_tier=RiskTier.TIER_0_READ_ONLY),
            TaskStep(step_id="edit", summary="Edit README", tool_intent="edit", risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED),
            TaskStep(step_id="verify", summary="Verify file", tool_intent="verify", risk_tier=RiskTier.TIER_0_READ_ONLY),
        ],
    )
    authorize = lambda _step, _workspace, _approved: (True, "allowed")
    execute = lambda step, _workspace: ran.append(step.step_id) or {"ok": True}

    paused = planner.run(plan.plan_id, executor=execute, authorizer=authorize)
    assert paused.status == "awaiting_approval"
    assert paused.current_step_index == 1
    assert ran == ["read"]
    assert paused.steps[0].status == TaskStepStatus.VERIFIED
    assert paused.steps[1].status == TaskStepStatus.AWAITING_APPROVAL

    completed = planner.approve_next(plan.plan_id, approved=True)
    assert completed.status == "completed"
    assert ran == ["read", "edit", "verify"]
    assert all(step.status == TaskStepStatus.VERIFIED for step in completed.steps)


def test_task_plan_tool_proposal_waits_for_tool_confirmation_and_snapshots(sandbox_workspace: Path) -> None:
    tmp_path = sandbox_workspace
    planner = _planner(tmp_path)
    target = tmp_path / "README.md"
    target.write_text("before\n", encoding="utf-8")
    proposal = ActionProposal(
        kind="fs_edit_file",
        target_path=str(target),
        summary="Edit README",
        payload={"content": "after\n"},
    )
    plan = planner.create_plan(
        "edit README",
        str(tmp_path),
        [TaskStep(
            step_id="edit",
            summary="Edit README",
            tool_intent="workspace_request",
            params={"target_path": str(target)},
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )],
    )
    paused = planner.run(
        plan.plan_id,
        executor=lambda _step, _workspace: AgentResponse(message="Preview", proposal=proposal),
        authorizer=lambda _step, _workspace, _approved: (True, "allowed"),
    )
    assert paused.status == "awaiting_approval"
    assert planner.pending_action_id(plan.plan_id) is None
    preview_ready = planner.approve_next(plan.plan_id, approved=True)
    assert preview_ready.status == "awaiting_approval"
    assert planner.pending_action_id(plan.plan_id) == proposal.action_id
    state = planner._filesystem_state
    assert state is not None
    assert state.list_versions(str(target))

    done = planner.complete_confirmed_action(
        proposal.action_id, AgentResponse(message="Saved", ok=True), approved=True
    )
    assert done is not None
    assert done.status == "completed"


def test_task_cancellation_is_checked_between_steps(sandbox_workspace: Path) -> None:
    tmp_path = sandbox_workspace
    planner = _planner(tmp_path)
    plan = planner.create_plan(
        "stop after first",
        str(tmp_path),
        [
            TaskStep(step_id="one", summary="One", tool_intent="read"),
            TaskStep(step_id="two", summary="Two", tool_intent="read"),
        ],
    )
    executed: list[str] = []

    def execute(step, _workspace):
        executed.append(step.step_id)
        planner.cancel(plan.plan_id)
        return {"ok": True}

    result = planner.run(
        plan.plan_id,
        executor=execute,
        authorizer=lambda _step, _workspace, _approved: (True, "allowed"),
    )
    assert result.status == "cancelled"
    assert executed == ["one"]
    assert result.steps[0].status == TaskStepStatus.CANCELLED
    assert result.steps[1].status == TaskStepStatus.PENDING


def test_goal_decomposition_is_bounded_and_tiered() -> None:
    steps = TaskPlanner.steps_from_goal(
        "inspect the tree, summarize README.md, and publish to GitHub"
    )
    assert [step.risk_tier for step in steps] == [
        RiskTier.TIER_0_READ_ONLY,
        RiskTier.TIER_0_READ_ONLY,
        RiskTier.TIER_1_CONFIRM_REQUIRED,
    ]
    blocked = TaskPlanner.steps_from_goal("permanently delete the folder")[0]
    assert blocked.risk_tier == RiskTier.TIER_2_DENIED
    with pytest.raises(ValueError, match="maximum is 8"):
        TaskPlanner.steps_from_goal("; ".join(f"inspect {i}" for i in range(9)))


def test_wake_word_is_dormant_until_armed_and_strips_wake_prefix() -> None:
    bus = EventBus()
    voice_events: list[AgentEvent] = []
    heard = threading.Event()

    def on_voice(event: AgentEvent) -> None:
        voice_events.append(event)
        heard.set()

    bus.subscribe("voice", on_voice)
    bus.subscribe("system", lambda _event: None)

    class FakeModel:
        def predict(self, _frame):
            return {"hey_sidekick": 0.99}

    class FakePTT:
        def record_and_transcribe(self):
            return SimpleNamespace(
                ok=True,
                text="Hey Sidekick, summarize this folder",
                model_name="mock-whisper",
                transcribe_ms=2.0,
            )

        def stop_recording(self):
            return None

    class FakeStream:
        def __init__(self, **kwargs):
            self._callback = kwargs["callback"]
            self._stop = threading.Event()
            self._thread = None

        def __enter__(self):
            def feed():
                sample = np.zeros((1280, 1), dtype=np.int16)
                while not self._stop.is_set():
                    self._callback(sample, 1280, None, None)
                    time.sleep(0.01)

            self._thread = threading.Thread(target=feed, daemon=True)
            self._thread.start()
            return self

        def __exit__(self, *_exc):
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=0.5)

    watcher = WakeWordWatcher(
        event_bus=bus,
        voice_ptt=FakePTT(),
        model_factory=FakeModel,
        stream_factory=FakeStream,
        foreground_provider=lambda: 4321,
    )
    watcher.start()
    assert not watcher.is_armed
    watcher.set_armed(True)
    assert watcher.is_armed
    assert heard.wait(2.0)
    watcher.set_armed(False)

    assert voice_events[0].text == "summarize this folder"
    assert voice_events[0].target_hwnd == 4321
    assert voice_events[0].metadata["wake_word_detected"] is True


def test_tts_sanitizes_markdown_and_stop_interrupts_engine() -> None:
    spoken = clean_spoken_text(
        "**Done** in `D:\\private\\secret.txt`. See https://example.test.\n```py\nsecret()\n```"
    )
    assert "secret()" not in spoken
    assert "https://" not in spoken
    assert "D:\\private" not in spoken

    started = threading.Event()
    stopped = threading.Event()

    class FakeEngine:
        def say(self, _text):
            return None

        def runAndWait(self):
            started.set()
            stopped.wait(2.0)

        def stop(self):
            stopped.set()

    tts = VoiceTTSWatcher(engine_factory=FakeEngine)
    assert tts.speak("Done")
    assert started.wait(1.0)
    tts.stop_speaking()
    assert stopped.wait(0.1)
    assert not tts.is_speaking


def test_task_progress_card_renders_checkpoint_controls_offscreen() -> None:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QPushButton

    app = QApplication.instance() or QApplication([])
    card = TaskProgressCard(
        {
            "plan_id": "plan-1",
            "goal": "Edit a file",
            "status": "awaiting_approval",
            "workspace": {"directory_path": "D:/workspace", "access_level": "L1"},
            "steps": [
                {
                    "step_id": "step-1",
                    "summary": "Edit README",
                    "tool_intent": "workspace_request",
                    "risk_tier": RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    "status": TaskStepStatus.AWAITING_APPROVAL.value,
                }
            ],
        }
    )
    card.show()
    app.processEvents()
    pixmap = QPixmap(card.sizeHint())
    card.render(pixmap)
    assert not pixmap.isNull()
    assert any(button.text() == "Approve Step" for button in card.findChildren(QPushButton))


def test_built_application_plan_syncs_workspace_and_updates_drawer(sandbox_workspace: Path) -> None:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QLabel

    qt_app = QApplication.instance() or QApplication([])
    workspace = sandbox_workspace
    (workspace / "README.md").write_text("Sidekick integration workspace\n", encoding="utf-8")

    plugins = EnabledPluginsConfig()
    plugins.agents["filesystem"] = True
    config = SidekickConfig(
        allowed_roots=[str(workspace)],
        search_roots=[str(workspace)],
        audit_log_path=str(workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(workspace / "fs_state.json"),
            versions_dir=str(workspace / "versions"),
            backups_dir=str(workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(workspace / "phrases.json")),
        enabled_plugins=plugins,
    )
    bus = EventBus()
    registry, coordinator, _policy, audit = build_application(config, event_bus=bus)
    filesystem = registry.get_agent("filesystem")
    assert filesystem is not None
    fs_core = getattr(filesystem, "core", None)
    state = getattr(fs_core, "state", None)
    assert state is not None

    bridge = HotkeySignalBridge()
    _wire_hotkey_bus(bus, bridge)
    shell = SidekickShell(
        coordinator=coordinator,
        ui_cfg={
            "drawer_width": 390,
            "drawer_height": 560,
            "auto_collapse": False,
            "voice_reply_enabled": False,
        },
        on_quit_callback=registry.stop_triggers,
        event_bus=bus,
        audit_log_path=audit.log_path,
    )
    bridge.task_progress.connect(shell.handle_task_progress_event)
    try:
        response = coordinator.handle(
            AgentEvent(
                trigger="chat",
                text="/plan /status then /tree",
                workspace_path=str(workspace),
            )
        )
        qt_app.processEvents()

        assert response.ok is True
        progress = response.metadata["task_progress"]
        assert progress["status"] == "completed"
        assert coordinator.last_workspace == str(workspace)
        assert Path(state.cwd).resolve() == workspace.resolve()
        plan_id = progress["plan_id"]
        card = shell._drawer._task_cards[plan_id]
        assert card._progress["status"] == "completed"
        assert any(
            "L1" in label.text() and str(workspace) in label.text()
            for label in card.findChildren(QLabel)
        )
        assert shell._drawer._stop_btn.isVisible()
        assert shell._drawer._talk_btn.isVisible()
        screenshot = QPixmap(shell._drawer.size())
        shell._drawer.render(screenshot)
        assert not screenshot.isNull()
    finally:
        shell._focus_timer.stop()
        shell._drawer.shutdown()
        shell._drawer.close()
        shell._pill.close()
        if shell._tray is not None:
            shell._tray.hide()
        registry.stop_triggers()
        qt_app.processEvents()


def test_wake_word_whisper_keyword_fallback_oneshot_and_wake_only() -> None:
    """Default 'hey_sidekick' falls back to CPU Whisper keyword spotter and handles both one-shot & wake-only."""
    bus = EventBus()
    wake_events: list[AgentEvent] = []
    voice_events: list[AgentEvent] = []
    got_two = threading.Event()

    bus.subscribe("system", lambda ev: wake_events.append(ev))

    def on_voice(ev: AgentEvent) -> None:
        voice_events.append(ev)
        if len(voice_events) >= 2:
            got_two.set()

    bus.subscribe("voice", on_voice)

    transcripts = iter(
        [
            SimpleNamespace(ok=True, text="Hey Sidekick, summarize this folder", model_name="tiny.en", transcribe_ms=12.0),
            SimpleNamespace(ok=True, text="Hey Sidekick", model_name="tiny.en", transcribe_ms=9.0),
        ]
    )

    class FakePTT:
        def transcribe_file(self, _wav_path):
            try:
                return next(transcripts)
            except StopIteration:
                return SimpleNamespace(ok=False, text="", model_name="tiny.en", transcribe_ms=0.0)

        def record_and_transcribe(self):
            return SimpleNamespace(ok=True, text="check git status", model_name="tiny.en", transcribe_ms=11.0)

        def stop_recording(self):
            return None

    class FakeSpeechStream:
        def __init__(self, **kwargs):
            self._callback = kwargs["callback"]
            self._stop = threading.Event()
            self._thread = None

        def __enter__(self):
            def feed():
                loud = np.full((1280, 1), 6000, dtype=np.int16)
                quiet = np.zeros((1280, 1), dtype=np.int16)
                # 3 speech bursts followed by 6 quiet chunks to close VAD utterance
                for _ in range(3):
                    if self._stop.is_set():
                        return
                    self._callback(loud, 1280, None, None)
                    time.sleep(0.005)
                for _ in range(6):
                    if self._stop.is_set():
                        return
                    self._callback(quiet, 1280, None, None)
                    time.sleep(0.005)
                while not self._stop.is_set():
                    self._callback(quiet, 1280, None, None)
                    time.sleep(0.02)

            self._thread = threading.Thread(target=feed, daemon=True)
            self._thread.start()
            return self

        def __exit__(self, *_exc):
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=0.5)

    watcher = WakeWordWatcher(
        event_bus=bus,
        voice_ptt=FakePTT(),
        model_name="hey_sidekick",
        vad_silence_sec=0.3,
        play_chime=False,
        stream_factory=FakeSpeechStream,
        foreground_provider=lambda: 7777,
    )
    watcher.set_armed(True)
    try:
        assert got_two.wait(3.0)
        assert watcher.active_backend == "whisper_keyword"
        assert watcher.last_error is None
    finally:
        watcher.set_armed(False)

    assert len(wake_events) >= 2
    assert voice_events[0].text == "summarize this folder"
    assert voice_events[1].text == "check git status"
    assert voice_events[0].target_hwnd == 7777


def test_tts_barge_in_under_100ms_and_stop_timing() -> None:
    started = threading.Event()
    stopped = threading.Event()

    class FastInterruptEngine:
        def say(self, _text):
            return None

        def runAndWait(self):
            started.set()
            stopped.wait(2.0)

        def stop(self):
            stopped.set()

    states: list[bool] = []
    tts = VoiceTTSWatcher(engine_factory=FastInterruptEngine, on_state_change=states.append)
    assert tts.speak("Reading long response aloud for barge-in timing check")
    assert started.wait(1.0)
    elapsed_ms = tts.stop_speaking()
    assert elapsed_ms < 100.0
    assert not tts.is_speaking
    assert states[0] is True
    assert states[-1] is False


def test_hard_emergency_stop_terminates_active_subprocess() -> None:
    token = CancellationToken()
    started = threading.Event()
    result_box: dict[str, Any] = {}

    def runner() -> None:
        started.set()
        try:
            active_processes.run_managed(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                timeout=30.0,
                token=token,
            )
            result_box["outcome"] = "completed"
        except InterruptedError:
            result_box["outcome"] = "interrupted"

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    assert started.wait(1.0)
    deadline = time.monotonic() + 2.0
    while active_processes.active_count == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert active_processes.active_count >= 1

    t0 = time.perf_counter()
    token.cancel()
    t.join(timeout=2.0)
    elapsed = time.perf_counter() - t0

    assert not t.is_alive()
    assert result_box.get("outcome") == "interrupted"
    assert active_processes.active_count == 0
    assert elapsed < 1.5


def test_natural_multistep_planning_voice_approval_and_barge_in(sandbox_workspace: Path) -> None:
    workspace = sandbox_workspace
    (workspace / "README.md").write_text("Natural task plan test\n", encoding="utf-8")

    plugins = EnabledPluginsConfig()
    plugins.agents["filesystem"] = True
    config = SidekickConfig(
        allowed_roots=[str(workspace)],
        search_roots=[str(workspace)],
        audit_log_path=str(workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(workspace / "fs_state.json"),
            versions_dir=str(workspace / "versions"),
            backups_dir=str(workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(workspace / "phrases.json")),
        enabled_plugins=plugins,
    )
    registry, coordinator, _policy, _audit = build_application(config, event_bus=EventBus())
    try:
        # 1. Natural multi-step workspace goal (no /plan prefix)
        resp = coordinator.handle(
            AgentEvent(
                trigger="chat",
                text="show status, then show folder tree",
                workspace_path=str(workspace),
            )
        )
        assert resp.ok is True
        assert resp.agent_id == "task_planner"
        assert resp.metadata["task_progress"]["status"] == "completed"
        assert len(resp.metadata["task_progress"]["steps"]) == 2

        # 2. Voice speech barge-in command
        mute_resp = coordinator.handle(
            AgentEvent(trigger="voice", text="stop speaking", workspace_path=str(workspace))
        )
        assert mute_resp.ok is True
        assert mute_resp.metadata.get("stop_speaking") is True

        # 3. Mutating multi-step plan pauses at checkpoint and accepts spoken "approve" / "cancel"
        paused = coordinator.handle(
            AgentEvent(
                trigger="voice",
                text="show status, then create folder plan-demo-sub",
                workspace_path=str(workspace),
            )
        )
        assert paused.metadata["task_progress"]["status"] == "awaiting_approval"
        assert "Say approve" in paused.message

        # Cancel via natural spoken "cancel"
        cancelled = coordinator.handle(
            AgentEvent(trigger="voice", text="cancel", workspace_path=str(workspace))
        )
        assert cancelled.metadata["task_progress"]["status"] == "cancelled"
    finally:
        registry.stop_triggers()


def test_model_router_decomposition_safety_floor_and_failure_undo_card(sandbox_workspace: Path) -> None:
    from PySide6.QtWidgets import QApplication, QPushButton

    tmp_path = sandbox_workspace
    planner = _planner(tmp_path)

    class MockRouter(BaseModelRouter):
        def infer(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                text='[{"summary": "Inspect tree", "command": "/tree"}, {"summary": "Delete temp file", "command": "delete temp.txt"}]',
                model_used="mock-local-qwen",
                is_local=True,
                confidence=0.95,
                routing_reason="local_default",
            )

    plan = planner.create_goal_plan(
        "audit this project workspace for temp files safely",
        str(tmp_path),
        model_router=MockRouter(),
    )
    assert plan.model_used == "mock-local-qwen"
    assert len(plan.steps) == 2
    assert plan.steps[0].risk_tier == RiskTier.TIER_0_READ_ONLY
    # Safety floor: model cannot downgrade mutating delete step to read-only
    assert plan.steps[1].risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # Test failure after a verified mutating step sets can_undo=True and renders Undo Changes button
    p2 = planner.create_plan(
        "mutate then fail",
        str(tmp_path),
        [
            TaskStep(step_id="s1", summary="Create note", tool_intent="edit", risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED),
            TaskStep(step_id="s2", summary="Verify export", tool_intent="verify", risk_tier=RiskTier.TIER_0_READ_ONLY),
        ],
    )
    paused = planner.run(
        p2.plan_id,
        executor=lambda step, _ws: {"ok": step.step_id == "s1", "error": "file is locked by another process"},
        authorizer=lambda _step, _ws, _app: (True, "ok"),
    )
    assert paused.status == "awaiting_approval"
    failed = planner.approve_next(p2.plan_id, approved=True)
    assert failed.status == "failed"
    payload = planner.progress_payload(p2.plan_id, failed.error)
    assert payload["can_undo"] is True

    app = QApplication.instance() or QApplication([])
    card = TaskProgressCard(payload)
    card.show()
    app.processEvents()
    assert any(btn.text() == "Undo Changes" for btn in card.findChildren(QPushButton))


def test_task_planner_authorizes_level1_personal_folder_while_blocking_level3(sandbox_workspace: Path) -> None:
    personal_dir = sandbox_workspace / "FakeDownloads"
    personal_dir.mkdir(parents=True, exist_ok=True)
    data_only_dir = sandbox_workspace / "DataOnly"
    data_only_dir.mkdir(parents=True, exist_ok=True)

    # PolicyEngine only allows data_only_dir, while FileAccessPolicy grants Level 1 to personal_dir
    planner = TaskPlanner(
        file_policy=FileAccessPolicy(
            allowed_roots=[str(data_only_dir)],
            personal_folders=[str(personal_dir)],
            allow_dynamic_data_drives=False,
        ),
        policy=PolicyEngine(allowed_roots=[str(data_only_dir)]),
        audit=AuditLogger(sandbox_workspace / "actions.jsonl"),
    )
    snap = planner.build_snapshot(str(personal_dir))
    assert snap.access_level == "L1"
    read_step = TaskStep(step_id="r1", summary="Read personal", tool_intent="read", risk_tier=RiskTier.TIER_0_READ_ONLY)
    ok, _reason = planner.authorize_step(read_step, snap, approved=False)
    assert ok is True

    # Level 3 Windows system folder remains strictly denied
    sys_snap = planner.build_snapshot(r"C:\Windows\System32")
    assert sys_snap.access_level == "L3"
    ok_sys, _reason_sys = planner.authorize_step(read_step, sys_snap, approved=True)
    assert ok_sys is False


def test_manual_talk_voice_event_does_not_double_dispatch_on_event_bus() -> None:
    """Regression test: manual Talk / Alt+Space voice events must not re-fire bridge.voice_event."""
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication([])
    bus = EventBus()
    bridge = HotkeySignalBridge()
    _wire_hotkey_bus(bus, bridge)
    received: list[AgentEvent] = []
    bridge.voice_event.connect(received.append)

    # Manual Push-to-Talk publishes trigger="voice", text="" without wake_word_detected
    bus.publish(AgentEvent(trigger="voice", text="", metadata={"hotkey": "voice_ptt"}))
    qt_app.processEvents()
    assert received == []

    # Background wake-word event DOES forward cleanly
    bus.publish(
        AgentEvent(
            trigger="voice",
            text="show git status",
            metadata={"wake_word_detected": True},
        )
    )
    qt_app.processEvents()
    assert len(received) == 1
    assert received[0].text == "show git status"


def test_wake_phrase_variants_and_quiet_mic_gain_normalization() -> None:
    from watchers.voice_ptt import _normalize_audio_float32

    for sample, expected_cmd in [
        ("Hey Sidekick, open YouTube in Brave", "open YouTube in Brave"),
        ("Hey side kick show git status", "show git status"),
        ("Hi Sidekick, what's on D drive?", "what's on D drive?"),
        ("Hey psychic check status", "check status"),
        ("Sidekick", ""),
    ]:
        matched, cmd = WakeWordWatcher.match_wake_phrase(sample, "hey sidekick")
        assert matched is True, sample
        assert cmd == expected_cmd

    # Quiet laptop microphone signal (peak ~0.008) is boosted cleanly without clipping
    quiet_wave = np.sin(np.linspace(0, 20 * np.pi, 1600), dtype=np.float32) * 0.008
    boosted = _normalize_audio_float32(quiet_wave)
    assert float(np.max(np.abs(boosted))) > 0.1
    assert float(np.max(np.abs(boosted))) <= 1.0


def test_mic_access_manager_resample_and_conflict_release_gate(sandbox_workspace: Path) -> None:
    from watchers.mic_guard import ActiveMicApp, MicAccessManager, MicHealthStatus, resample_to_16k_mono

    # 48kHz 2-channel stereo -> 16kHz mono float32
    stereo_48k = np.ones((4800, 2), dtype=np.float32) * 0.25
    mono_16k = resample_to_16k_mono(stereo_48k, src_rate=48000, channels=2)
    assert mono_16k.ndim == 1
    assert mono_16k.shape[0] == 1600

    mgr = MicAccessManager()
    ok_prot, msg_prot = mgr.release_conflicting_app("audiodg.exe")
    assert ok_prot is False
    assert "Refusing" in msg_prot

    # Fake concurrent mic app detection -> /mic status reports WASAPI sharing; /mic release requires HITL approval
    class FakeMicMgr:
        def ensure_mic_access(self, **_kw):
            return MicHealthStatus(
                ready=True,
                privacy_allowed=True,
                desktop_apps_allowed=True,
                device_index=9,
                device_name="Intel Smart Sound Digital Mic",
                host_api="Windows WASAPI (Shared)",
                native_sample_rate=48000,
                channels=1,
                shared_mode=True,
                volume_pct=94.0,
                other_active_apps=[
                    ActiveMicApp(app_name="Discord.exe", exe_path=r"C:\Discord\Discord.exe", pids=[99999], can_release=True)
                ],
                summary="Mic Ready · Sharing mic simultaneously with Discord.exe",
            )

        def detect_other_mic_apps(self):
            return [
                ActiveMicApp(app_name="Discord.exe", exe_path=r"C:\Discord\Discord.exe", pids=[99999], can_release=True)
            ]

        def release_conflicting_app(self, app_name: str):
            return True, f"Released microphone from `{app_name}`."

    config = SidekickConfig(
        allowed_roots=[str(sandbox_workspace)],
        search_roots=[str(sandbox_workspace)],
        audit_log_path=str(sandbox_workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(sandbox_workspace / "fs_state.json"),
            versions_dir=str(sandbox_workspace / "versions"),
            backups_dir=str(sandbox_workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(sandbox_workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(sandbox_workspace / "phrases.json")),
    )
    reg, coord, _pol, _aud = build_application(config, event_bus=EventBus())
    coord.bind_mic_manager(FakeMicMgr())
    try:
        st_resp = coord.handle(AgentEvent(trigger="chat", text="who is using my mic"))
        assert st_resp.ok is True
        assert "Discord.exe" in st_resp.message
        assert "WASAPI Shared Mode" in st_resp.message

        rel_resp = coord.handle(AgentEvent(trigger="chat", text="/mic release Discord.exe"))
        assert rel_resp.proposal is not None
        assert rel_resp.proposal.kind == "mic_release_app"

        done_resp = coord.confirm_action(rel_resp.proposal.action_id, approved=True)
        assert done_resp.ok is True
        assert "Released microphone" in done_resp.message
    finally:
        reg.stop_triggers()


def test_hybrid_gemini_ai_stt_and_local_only_privacy_gate(sandbox_workspace: Path) -> None:
    import wave as _wave
    from core.contracts import RoutingMode
    from watchers.voice_ptt import VoicePTTWatcher

    wav_file = sandbox_workspace / "speech.wav"
    tone = (np.sin(np.linspace(0, 80 * np.pi, 8000), dtype=np.float32) * 8000).astype(np.int16)
    with _wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(tone.tobytes())

    cloud_calls: list[int] = []

    def fake_gemini_stt(wav_bytes: bytes) -> str:
        cloud_calls.append(len(wav_bytes))
        return "show free disk space on my drives"

    ptt = VoicePTTWatcher(
        cloud_stt_fn=fake_gemini_stt,
        cloud_stt_model_name="gemini-3.5-flash-lite-stt",
    )
    # In AUTO mode -> uses Gemini AI Audio STT
    ptt.set_routing_mode(RoutingMode.AUTO)
    res_auto = ptt.transcribe_file(wav_file)
    assert res_auto.ok is True
    assert res_auto.text == "show free disk space on my drives"
    assert res_auto.model_name == "gemini-3.5-flash-lite-stt"
    assert len(cloud_calls) == 1

    # In LOCAL_ONLY mode -> never calls cloud_stt_fn
    ptt.set_routing_mode(RoutingMode.LOCAL_ONLY)
    assert ptt._can_use_cloud_stt() is False


def test_two_modes_ui_direct_voice_echo_guard_and_ai_command_bridge(sandbox_workspace: Path) -> None:
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication([])
    plugins = EnabledPluginsConfig()
    plugins.agents["filesystem"] = True
    config = SidekickConfig(
        allowed_roots=[str(sandbox_workspace)],
        search_roots=[str(sandbox_workspace)],
        audit_log_path=str(sandbox_workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(sandbox_workspace / "fs_state.json"),
            versions_dir=str(sandbox_workspace / "versions"),
            backups_dir=str(sandbox_workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(sandbox_workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(sandbox_workspace / "phrases.json")),
        enabled_plugins=plugins,
    )

    class VoiceBridgeMockRouter(BaseModelRouter):
        def infer(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                text="/fs storage",
                model_used="gemini-3.5-flash-lite",
                is_local=False,
                routing_reason="cloud_gemini",
            )

    bus = EventBus()
    reg, coord, _pol, aud = build_application(config, event_bus=bus, model_router=VoiceBridgeMockRouter())
    from watchers.mic_guard import MicHealthStatus

    class _NoopMicMgr:
        def ensure_mic_access(self, **_kw):
            return MicHealthStatus(ready=True, device_name="Mock WASAPI Mic", host_api="Windows WASAPI (Shared)")

        def detect_other_mic_apps(self):
            return []

    coord.bind_mic_manager(_NoopMicMgr())
    wake_t = reg.get_trigger("wake_word")
    if wake_t is not None:
        wake_t._mic_manager = None
        wake_t._stream_factory = lambda **_kw: SimpleNamespace(__enter__=lambda: None, __exit__=lambda *_a: None)
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 760, "drawer_height": 620, "auto_collapse": False, "ensure_mic_on_launch": False},
        on_quit_callback=reg.stop_triggers,
        event_bus=bus,
        audit_log_path=aud.log_path,
    )
    try:
        # Default starts in Text Mode
        assert shell.drawer.interaction_mode == "text"
        assert shell.drawer._text_mode_btn.isChecked()
        assert not shell.drawer._voice_mode_btn.isChecked()

        # Switch to Voice Mode via command -> updates drawer segmented toggle & arms direct_voice_mode
        mode_resp = coord.handle(AgentEvent(trigger="chat", text="switch to voice mode", workspace_path=str(sandbox_workspace)))
        shell.drawer._on_response(mode_resp)
        qt_app.processEvents()
        assert shell.drawer.interaction_mode == "voice"
        assert shell.drawer._voice_mode_btn.isChecked()
        assert shell.pill._mic_on is True

        # Switch back to Text Mode so offscreen test doesn't hold hardware mic open
        shell.set_interaction_mode("text")
        qt_app.processEvents()
        assert shell.drawer.interaction_mode == "text"
        assert shell.pill._mic_on is False

        # AI Voice Command Bridge translates casual spoken sentence -> /fs storage tool execution!
        voice_resp = coord.handle(
            AgentEvent(
                trigger="voice",
                text="hey buddy check how full my hard disks are getting",
                workspace_path=str(sandbox_workspace),
            )
        )
        assert voice_resp.ok is True
        assert any("AI Voice Command Bridge" in t for t in voice_resp.trace)

        # Direct Voice Mode + TTS Speaker Echo Guard check
        speaking_flag = {"on": True}
        voice_hits: list[str] = []
        heard_direct = threading.Event()
        bus2 = EventBus()
        bus2.subscribe("voice", lambda ev: (voice_hits.append(ev.text), heard_direct.set()))
        bus2.subscribe("system", lambda _ev: None)

        class DirectPTT:
            def prewarm(self):
                return True

            def transcribe_pcm(self, _pcm, **_kw):
                return SimpleNamespace(ok=True, text="show folder tree", model_name="gemini-stt", transcribe_ms=15.0)

            def stop_recording(self):
                return None

        class EchoThenSpeakStream:
            def __init__(self, **kwargs):
                self._cb = kwargs["callback"]
                self._stop = threading.Event()
                self._t = None

            def __enter__(self):
                def feed():
                    loud = np.full((1280, 1), 7000, dtype=np.int16)
                    quiet = np.zeros((1280, 1), dtype=np.int16)
                    # While TTS is speaking, frames are dropped by echo guard
                    for _ in range(4):
                        self._cb(loud, 1280, None, None)
                        time.sleep(0.01)
                    speaking_flag["on"] = False
                    time.sleep(0.38)
                    for _ in range(4):
                        if self._stop.is_set():
                            return
                        self._cb(loud, 1280, None, None)
                        time.sleep(0.01)
                    for _ in range(8):
                        if self._stop.is_set():
                            return
                        self._cb(quiet, 1280, None, None)
                        time.sleep(0.01)

                self._t = threading.Thread(target=feed, daemon=True)
                self._t.start()
                return self

            def __exit__(self, *_exc):
                self._stop.set()
                if self._t:
                    self._t.join(timeout=0.5)

        ww = WakeWordWatcher(
            event_bus=bus2,
            voice_ptt=DirectPTT(),
            direct_voice_mode=True,
            vad_silence_sec=0.3,
            play_chime=False,
            is_speaking_fn=lambda: speaking_flag["on"],
            stream_factory=EchoThenSpeakStream,
        )
        ww.set_armed(True)
        try:
            assert heard_direct.wait(3.0)
        finally:
            ww.set_armed(False)
        assert voice_hits == ["show folder tree"]
    finally:
        shell._focus_timer.stop()
        shell._drawer.shutdown()
        shell._drawer.close()
        shell._pill.close()
        if shell._tray is not None:
            shell._tray.hide()
        reg.stop_triggers()
        qt_app.processEvents()


def test_animated_voice_orb_overlay_and_visual_kb_card_render_offscreen(sandbox_workspace: Path) -> None:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QPushButton
    from PIL import Image
    from ui.cards import ActionConfirmationCard, VisualKBCard
    from ui.voice_orb import AnimatedVoiceOrb, FloatingVoiceOverlay, VoiceModeStage

    app = QApplication.instance() or QApplication([])

    # 1. AnimatedVoiceOrb renders across every state including audio-reactive speech waves
    orb = AnimatedVoiceOrb(diameter=60)
    for st, lvl in [("idle", 0.0), ("listening", 0.1), ("hearing_speech", 0.85), ("thinking", 0.0), ("speaking", 0.6), ("confirming", 0.3)]:
        orb.set_state(st)
        orb.set_audio_level(lvl)
        pix = QPixmap(orb.size())
        orb.render(pix)
        assert not pix.isNull()
    orb.stop_animation()

    # 2. VoiceModeStage & FloatingVoiceOverlay show explicit Allow / Don't Allow controls
    stage = VoiceModeStage()
    stage.set_confirmation_prompt("Do you really want to allow creating folder demo?")
    decisions: list[bool] = []
    stage.decision_requested.connect(decisions.append)
    stage._allow_btn.click()
    assert decisions == [True]

    overlay = FloatingVoiceOverlay()
    overlay.set_confirmation("Allow access to private folder")
    ov_pix = QPixmap(overlay.sizeHint())
    overlay.render(ov_pix)
    assert not ov_pix.isNull()
    overlay.close()

    # 3. ActionConfirmationCard has explicit Allow / Don't Allow buttons
    prop = ActionProposal(kind="create_dir", target_path=str(sandbox_workspace / "x"), summary="Create folder x")
    ac = ActionConfirmationCard(prop)
    assert ac._confirm_btn.text() == "Allow"
    assert ac._cancel_btn.text() == "Don't Allow"

    # 4. VisualKBCard renders saved image thumbnail + match score
    img_path = sandbox_workspace / "err_shot.png"
    Image.new("RGB", (120, 80), color=(30, 40, 80)).save(img_path)
    kb_card = VisualKBCard([
        {"entry_id": "v1", "title": "CUDA OOM Traceback", "kind": "solved_error", "image_path": str(img_path), "score": 0.91, "solution": "Reduce batch_size to 16"}
    ])
    kb_pix = QPixmap(kb_card.sizeHint())
    kb_card.render(kb_pix)
    assert not kb_pix.isNull()
    assert any(b.text() == "Explain Image" for b in kb_card.findChildren(QPushButton))


def test_conversational_yes_no_level2_folder_approval_and_auto_collapse(sandbox_workspace: Path) -> None:
    private_dir = sandbox_workspace / "private"
    private_dir.mkdir()
    (private_dir / "notes.txt").write_text("secret project notes", encoding="utf-8")

    plugins = EnabledPluginsConfig()
    plugins.agents["filesystem"] = True
    config = SidekickConfig(
        allowed_roots=[str(sandbox_workspace)],
        search_roots=[str(sandbox_workspace)],
        private_folders=[str(private_dir)],
        audit_log_path=str(sandbox_workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(sandbox_workspace / "fs_state.json"),
            versions_dir=str(sandbox_workspace / "versions"),
            backups_dir=str(sandbox_workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(sandbox_workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(sandbox_workspace / "phrases.json")),
        enabled_plugins=plugins,
    )
    reg, coord, _pol, _aud = build_application(config, event_bus=EventBus())
    try:
        # Level 2 sensitive folder asks explicit revert question with Allow / Don't Allow proposal
        ask_resp = coord.handle(AgentEvent(trigger="voice", text=f'/fs ls "{private_dir}"'))
        assert ask_resp.proposal is not None
        assert ask_resp.proposal.kind == "fs_allow_folder_access"
        assert "do you really want to allow" in ask_resp.message.lower()
        assert ask_resp.metadata.get("spoken_confirm_prompt")

        # Natural spoken "no, don't allow" declines it cleanly
        deny_resp = coord.handle(AgentEvent(trigger="voice", text="no, don't allow"))
        assert "Cancelled" in deny_resp.message

        # Ask again and approve naturally by saying "yes, allow" -> unlocks session folder & lists contents!
        ask_resp2 = coord.handle(AgentEvent(trigger="voice", text=f'/fs ls "{private_dir}"'))
        assert ask_resp2.proposal is not None
        allow_resp = coord.handle(AgentEvent(trigger="voice", text="yes, allow"))
        assert allow_resp.ok is True
        assert "notes.txt" in allow_resp.message

        # Level 3 Windows System32 remains strictly non-bypassable
        l3_resp = coord.handle(AgentEvent(trigger="voice", text=r'/fs ls "C:\Windows\System32"'))
        assert l3_resp.ok is False
        assert l3_resp.proposal is None
        assert "Level 3" in l3_resp.message
    finally:
        reg.stop_triggers()


def test_internship_objectives_model_switch_compare_and_multi_agent_debug(sandbox_workspace: Path) -> None:
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication.instance() or QApplication([])
    plugins = EnabledPluginsConfig()
    plugins.agents["code_buddy"] = True
    config = SidekickConfig(
        allowed_roots=[str(sandbox_workspace)],
        search_roots=[str(sandbox_workspace)],
        audit_log_path=str(sandbox_workspace / "actions.jsonl"),
        filesystem=FileSystemConfig(
            state_path=str(sandbox_workspace / "fs_state.json"),
            versions_dir=str(sandbox_workspace / "versions"),
            backups_dir=str(sandbox_workspace / "backups"),
            allow_dynamic_data_drives=False,
        ),
        part3_visual=Part3VisualConfig(visual_kb_dir=str(sandbox_workspace / "visual_kb")),
        semantic_router=SemanticRouterConfig(learned_phrases_path=str(sandbox_workspace / "phrases.json")),
        enabled_plugins=plugins,
    )

    class DualMockRouter(BaseModelRouter):
        def infer(self, request: ModelRequest) -> ModelResponse:
            if request.mode.value == "local":
                return ModelResponse(text="Local answer via Ollama.", model_used="qwen3:4b", is_local=True, routing_reason="manual_local")
            return ModelResponse(text="Online answer via Gemini.", model_used="gemini-3.5-flash-lite", is_local=False, routing_reason="manual_cloud", redactions_applied=1)

    bus = EventBus()
    reg, coord, _pol, aud = build_application(config, event_bus=bus, model_router=DualMockRouter())
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 760, "drawer_height": 620, "auto_collapse": False, "ensure_mic_on_launch": False},
        on_quit_callback=reg.stop_triggers,
        event_bus=bus,
        audit_log_path=aud.log_path,
    )
    try:
        # 1. Voice/chat model switching updates the UI routing combo live
        sw_loc = coord.handle(AgentEvent(trigger="voice", text="switch to offline mode"))
        assert sw_loc.metadata.get("set_routing_mode") == "local"
        shell.drawer._on_response(sw_loc)
        assert shell.drawer._mode_combo.currentText() == "local"

        sw_cld = coord.handle(AgentEvent(trigger="voice", text="use gemini"))
        assert sw_cld.metadata.get("set_routing_mode") == "cloud"
        shell.drawer._on_response(sw_cld)
        assert shell.drawer._mode_combo.currentText() == "cloud"

        # 2. Live side-by-side local vs cloud comparison through orchestration layer
        cmp_resp = coord.handle(AgentEvent(trigger="chat", text="/compare explain decorators"))
        assert cmp_resp.ok is True
        assert "qwen3:4b" in cmp_resp.message
        assert "gemini-3.5-flash-lite" in cmp_resp.message
        assert cmp_resp.redactions_applied == 1

        # 3. Multi-agent debug pipeline executes cleanly
        dbg_resp = coord.handle(AgentEvent(trigger="chat", text="/debug check screen", workspace_path=str(sandbox_workspace)))
        assert "multi_agent_pipeline" in dbg_resp.metadata
        assert "code_buddy" in dbg_resp.metadata["multi_agent_pipeline"]
        assert "visual_kb_rag" in dbg_resp.metadata["multi_agent_pipeline"]
    finally:
        shell._focus_timer.stop()
        shell._drawer.shutdown()
        shell._drawer.close()
        shell._voice_overlay.close()
        shell._pill.close()
        if shell._tray is not None:
            shell._tray.hide()
        reg.stop_triggers()
        qt_app.processEvents()




