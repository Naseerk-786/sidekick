"""Comprehensive Part 4 & full 4-part E2E tests: Voice PTT, Idle AFK, FastAPI Webhook, Discord Intake, Digest & UI."""

from __future__ import annotations

import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fastapi.testclient import TestClient
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.afk_digest import AFKDigestAgent, score_notification_urgency
from agents.coordinator import RuleCoordinator
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import SidekickConfig, load_config
from core.contracts import AgentEvent, ModelRequest, ModelResponse, NotificationEvent
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.cards import DigestCard
from ui.sidebar import SidekickShell
from watchers.discord_listener import DiscordBotTrigger, normalize_discord_message
from watchers.idle_watcher import IdleAFKWatcher, get_system_idle_seconds
from watchers.notification_server import NotificationWebhookServer, create_notification_app
from watchers.voice_ptt import VoicePTTWatcher


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_until(app: QApplication, predicate, timeout_ms: int = 3000) -> None:
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Timed out waiting for Qt UI condition"


def _write_silence_wav(path: Path, duration_sec: float = 0.25, rate: int = 16000) -> Path:
    n_frames = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


class _FakeDigestRouter(BaseModelRouter):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if "Question:" in request.prompt:
            return ModelResponse(
                text="Yes — `train.py` crashed with CUDA out of memory, while `eda_job` finished cleanly.",
                model_used="qwen3:4b",
                is_local=True,
                routing_reason="local_digest_qa",
            )
        return ModelResponse(
            text="• Urgent: `train.py` crashed with CUDA OOM.\n• Mention from @mentor in Discord #winter-intern.",
            model_used="qwen3:4b",
            is_local=True,
            routing_reason="local_digest_summary",
        )


def test_voice_ptt_watcher_transcribe_and_spoken_workspace_command(tmp_path: Path) -> None:
    ws = tmp_path / "lab_root"
    ws.mkdir()
    sample_wav = _write_silence_wav(tmp_path / "cmd.wav")

    policy = PolicyEngine([str(ws)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()

    voice = VoicePTTWatcher(
        event_bus=bus,
        model_name="tiny.en",
        record_fn=lambda: (sample_wav, 1.4),
        transcribe_fn=lambda _p: "create folder vision-lab and open in antigravity",
    )

    # Direct file transcription & missing file error
    res_ok = voice.transcribe_file(sample_wav)
    assert res_ok.ok is True
    assert "vision-lab" in res_ok.text
    assert voice.transcribe_file(tmp_path / "missing.wav").ok is False

    # Demo Scenario 1: Spoken PTT command -> Tier 1 ActionProposal -> Confirm -> folder created
    reg = PluginRegistry({"agents": {"workspace": True}, "triggers": {"voice_ptt": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {"antigravity": "echo"}, default_root=str(ws)))
    assert reg.register_trigger(voice) is True
    coord = RuleCoordinator(reg, audit, default_root=str(ws), event_bus=bus, policy=policy)

    resp = coord.handle(AgentEvent(trigger="voice", text="", workspace_path=str(ws)))
    assert resp.ok is True
    assert resp.proposal is not None
    assert resp.proposal.kind == "create_dir"
    assert resp.proposal.target_path.lower().endswith("vision-lab")
    assert resp.proposal.app_target == "antigravity"
    assert resp.metadata.get("voice_transcript") == "create folder vision-lab and open in antigravity"
    assert any("VoicePTT" in t for t in resp.trace)

    # Direct /voice <spoken> shorthand also works cleanly
    resp_sh = coord.handle(AgentEvent(trigger="chat", text="/voice show files here", workspace_path=str(ws)))
    assert resp_sh.ok is True
    assert any("VoicePTT" in t for t in resp_sh.trace)

    # Disabling voice_ptt reverts cleanly to Part 1 stub
    reg_off = PluginRegistry({"agents": {"workspace": True}, "triggers": {"voice_ptt": False}})
    coord_off = RuleCoordinator(reg_off, audit, default_root=str(ws), event_bus=bus, policy=policy)
    resp_off = coord_off.handle(AgentEvent(trigger="voice", text=""))
    assert "Part 4" in resp_off.message


def test_idle_afk_watcher_state_machine_and_win32_idle() -> None:
    assert get_system_idle_seconds() >= 0.0

    bus = EventBus()
    afk_events: list[AgentEvent] = []
    bus.subscribe("afk", afk_events.append)

    samples = iter([12.0, 120.0, 310.0, 480.0, 1.5, 2.0])
    watcher = IdleAFKWatcher(
        event_bus=bus,
        afk_threshold_sec=300.0,
        return_threshold_sec=10.0,
        idle_fn=lambda: next(samples, 0.0),
    )

    assert watcher.step() is None and watcher.is_afk is False
    assert watcher.step() is None and watcher.is_afk is False
    assert watcher.step() is None and watcher.is_afk is True
    assert watcher.step() is None and watcher.is_afk is True

    # User moves mouse (idle drops to 1.5s) -> AFK return event fires once
    ev = watcher.step()
    assert ev is not None
    assert ev.trigger == "afk"
    assert ev.metadata["away_seconds"] >= 480.0
    assert ev.metadata["idle_trigger"] is True
    assert watcher.is_afk is False
    assert len(afk_events) == 1

    # Staying active does not re-fire
    assert watcher.step() is None
    assert len(afk_events) == 1

    # On-demand simulated AFK return
    sim = watcher.simulate_afk_return(900.0)
    assert sim.metadata["away_seconds"] == 900.0
    assert len(afk_events) == 2


def test_afk_digest_urgency_scoring_persistence_and_qa(tmp_path: Path) -> None:
    store = tmp_path / "notifications.jsonl"
    audit = AuditLogger(tmp_path / "actions.jsonl")
    fake_router = _FakeDigestRouter()

    # Urgency scoring order: critical/crash > error > success/done > info
    s_crit, p_crit = score_notification_urgency(
        NotificationEvent(source="script", title="train.py crashed", body="CUDA out of memory", severity="critical")
    )
    s_info, p_info = score_notification_urgency(
        NotificationEvent(source="system", title="Background sync", body="Completed routine check", severity="info")
    )
    assert s_crit > s_info
    assert p_crit == "urgent"
    assert p_info in {"low", "medium"}

    agent = AFKDigestAgent(audit, store_path=store, model_router=fake_router, default_root=str(tmp_path))
    agent.ingest_notification(
        {"source": "script", "title": "train.py crashed", "body": "RuntimeError: CUDA out of memory", "severity": "error"}
    )
    agent.ingest_notification(
        {"source": "jupyter", "title": "eda_job finished", "body": "Epoch 20 val_acc=94.2%", "severity": "success"}
    )
    agent.ingest_notification(
        {"source": "discord", "sender": "mentor", "channel": "winter-intern", "title": "Mention", "body": "@you Please push Part 4", "severity": "warning", "metadata": {"is_mention": True}}
    )
    assert agent.pending_count() == 3

    # Persistence check across fresh agent reload
    reloaded = AFKDigestAgent(audit, store_path=store, model_router=fake_router, default_root=str(tmp_path))
    pending = reloaded.list_notifications()
    assert len(pending) == 3
    assert pending[0].source == "script"  # CUDA OOM error ranked #1

    # Coordinator integration: /digest, /afk, natural Q&A, /notify, /digest clear
    reg = PluginRegistry({"agents": {"afk_digest": True}})
    reg.register_agent(reloaded)
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), model_router=fake_router)

    r_dig = coord.handle(AgentEvent(trigger="chat", text="what did I miss?"))
    assert r_dig.ok is True
    assert r_dig.agent_id == "afk_digest"
    assert len(r_dig.digest_items) == 3
    assert r_dig.model_used == "qwen3:4b"
    assert fake_router.requests[-1].task_type == "digest"

    r_qa = coord.handle(AgentEvent(trigger="chat", text="did any script fail?"))
    assert r_qa.ok is True
    assert "train.py" in r_qa.message

    r_add = coord.handle(AgentEvent(trigger="chat", text="/notify warning Disk space low | D: below 15 GB"))
    assert r_add.ok is True
    assert reloaded.pending_count() == 4

    r_afk = coord.handle(AgentEvent(trigger="chat", text="/afk 720"))
    assert r_afk.ok is True
    assert "12m" in r_afk.message

    r_clr = coord.handle(AgentEvent(trigger="chat", text="clear my notifications"))
    assert r_clr.ok is True
    assert reloaded.pending_count() == 0
    assert r_clr.metadata["unread_notifications"] == 0


def test_fastapi_notification_webhook_and_discord_intake(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    sys_events: list[AgentEvent] = []
    bus.subscribe("system", sys_events.append)

    agent = AFKDigestAgent(audit, store_path=tmp_path / "notif.jsonl")
    app = create_notification_app(agent, event_bus=bus, auth_token="local-demo-token")
    client = TestClient(app)

    # 1. Health endpoint
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Token guard when configured
    denied = client.post("/api/notifications", json={"title": "Test", "body": "Hi"})
    assert denied.status_code == 401

    # 3. Empty title+body validation
    bad = client.post(
        "/api/notifications",
        headers={"X-Sidekick-Token": "local-demo-token"},
        json={"source": "script", "title": " ", "body": ""},
    )
    assert bad.status_code == 422

    # 4. Valid script crash + completion alerts
    r1 = client.post(
        "/api/notifications",
        headers={"X-Sidekick-Token": "local-demo-token"},
        json={
            "source": "jupyter",
            "title": "ResNet Training Done",
            "body": "Epoch 20 finished with val_acc=94.5%",
            "severity": "success",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["ok"] is True

    r2 = client.post(
        "/api/notifications",
        headers={"X-Sidekick-Token": "local-demo-token"},
        json={
            "source": "script",
            "title": "eval.py crashed",
            "body": "Traceback: CUDA out of memory",
            "severity": "error",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["priority"] == "urgent"
    assert len(sys_events) == 2
    assert sys_events[-1].metadata["unread_notifications"] == 2

    # 5. GET /api/notifications returns highest urgency first
    lst = client.get("/api/notifications", headers={"X-Sidekick-Token": "local-demo-token"})
    assert lst.status_code == 200
    data = lst.json()
    assert data["pending_count"] == 2
    assert data["notifications"][0]["title"] == "eval.py crashed"

    # 6. Localhost-only binding guard on NotificationWebhookServer
    srv = NotificationWebhookServer(agent, host="0.0.0.0", port=18765)
    assert srv.endpoint_url.startswith("http://127.0.0.1:")

    # 7. Official Discord intake normalization -> shared AFKDigestAgent inbox
    disc = DiscordBotTrigger(agent, event_bus=bus, enabled=False)
    assert disc.is_configured is False
    norm = normalize_discord_message(
        author_name="Prof. Rao",
        content="@team Demo slot confirmed for 4 PM",
        channel_name="announcements",
        guild_name="WinterIntern",
        is_mention=True,
    )
    scored_d = disc.ingest_normalized(norm)
    assert scored_d.source == "discord"
    assert scored_d.priority in {"high", "urgent"}
    assert agent.pending_count() == 3

    # 8. Clear endpoint
    clr = client.post("/api/notifications/clear", headers={"X-Sidekick-Token": "local-demo-token"})
    assert clr.status_code == 200
    assert clr.json()["cleared"] == 3


def test_part4_ui_notifications_badge_digest_card_and_mic_wiring(tmp_path: Path) -> None:
    app = _qapp()
    audit = AuditLogger(tmp_path / "ui_actions.jsonl")
    bus = EventBus()
    afk = AFKDigestAgent(audit, store_path=tmp_path / "ui_notif.jsonl")
    voice = VoicePTTWatcher(event_bus=bus)

    reg = PluginRegistry({"agents": {"afk_digest": True}, "triggers": {"voice_ptt": True}})
    reg.register_agent(afk)
    reg.register_trigger(voice)
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 700, "drawer_height": 600, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.show()
    app.processEvents()

    # 1. Floating pill Mic toggle arms/disarms VoicePTTWatcher cleanly
    assert voice.mic_armed is False
    shell.pill._on_mic_clicked(True)
    assert voice.mic_armed is True
    shell.pill._on_mic_clicked(False)
    assert voice.mic_armed is False

    # 2. Live badge update from webhook event
    shell.update_notifications_badge(2)
    assert shell.drawer._nav_items["notifications"]._badge_lbl.text() == "2"

    # 3. Empty AFK return does NOT pop drawer
    assert shell.drawer.isVisible() is False
    shell.handle_afk_event(AgentEvent(trigger="afk", text="Returned", metadata={"away_seconds": 350.0, "idle_trigger": True}))
    assert shell.drawer.isVisible() is False

    # 4. Unread alert + AFK return pops drawer and renders DigestCard
    afk.ingest_notification(
        {"source": "script", "title": "Training Finished", "body": "Epoch 15 complete", "severity": "success"}
    )
    shell.handle_afk_event(AgentEvent(trigger="afk", text="Returned", metadata={"away_seconds": 420.0, "idle_trigger": True}))
    _wait_until(app, lambda: len(shell.drawer.findChildren(DigestCard)) >= 1)
    assert shell.drawer.isVisible() is True

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()


def test_full_system_e2e_all_four_parts_integrated(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / "config.json")
    cfg.audit_log_path = str(tmp_path / "e2e_actions.jsonl")
    cfg.part3_visual.visual_kb_dir = str(tmp_path / "e2e_vkb")
    cfg.part4_voice_afk.notifications_store_path = str(tmp_path / "e2e_notifs.jsonl")

    bus = EventBus(frame_buffer_size=cfg.frame_buffer_size)
    reg, coord, policy, _audit = build_application(cfg, event_bus=bus)

    # All 4 parts registered cleanly behind shared hexagonal contracts
    snap = reg.status_snapshot()
    for expected_agent in ("workspace", "git_tools", "ui_action", "code_buddy", "afk_digest"):
        assert expected_agent in snap["active_agents"]
    for expected_trigger in ("screen_watch", "clipboard", "voice_ptt", "idle_afk", "webhook_server"):
        assert expected_trigger in snap["active_triggers"]
    assert "visual_kb" in snap["memory_stores"]
    assert "ollama" in snap["providers"]
    assert "gemini" in snap["providers"]

    # Security boundary preserved across full integration
    assert policy.evaluate_action("create_dir", "C:\\Windows\\System32\\evil").allowed is False
    assert policy.evaluate_action("create_dir", "D:\\winterintern\\ok_folder").allowed is True

    # /status surfaces Part 1 + Part 2 + Part 3 + Part 4 telemetry cohesively
    st = coord.handle(AgentEvent(trigger="chat", text="/status"))
    assert st.ok is True
    assert "Part 2 ModelRouter" in st.message
    assert "Part 3 Visual Buddy" in st.message
    assert "Part 4 Voice & AFK" in st.message
