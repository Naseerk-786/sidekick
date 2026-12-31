"""Verification suite for UX polish, silent switch-off, zero-terminal flags, paste-only screenshots, and Gemini Live voice."""

from __future__ import annotations

import asyncio
import base64
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.code_buddy import CodeBuddyAgent
from agents.coordinator import RuleCoordinator, is_shutdown_command
from agents.pc_search import PCFileSearch, strip_pc_search_container_words
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent, AgentResponse, ModelRequest, ModelResponse
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from core.subprocess_utils import hidden_subprocess_kwargs
from memory.visual_kb import VisualKnowledgeBase
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.sidebar import SidekickShell
from watchers.clipboard_watcher import ClipboardSnipWatcher
from watchers.gemini_live_voice import (
    GeminiLiveVoiceSession,
    build_live_setup_payload,
    resample_pcm_24k_to_float32,
    strip_leading_zero_pcm,
)
from watchers.ipynb_reader import IpynbReader
from watchers.screen_watcher import ScreenWatcher


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_silent_voice_and_text_switch_off_without_false_positives(tmp_path: Path) -> None:
    # Positive shutdown phrases
    for phrase in (
        "Hey Sidekick switch off",
        "hey sidekick, switch off!",
        "switch off",
        "turn off sidekick",
        "shut down sidekick",
        "quit sidekick",
        "/quit",
        "/shutdown",
        "hey sidekick please turn off now",
    ):
        assert is_shutdown_command(phrase) is True, f"Should trigger shutdown: {phrase}"

    # Negative phrases that must NEVER terminate Sidekick
    for safe_phrase in (
        "turn off mic",
        "turn off voice mode",
        "turn off watch mode",
        "turn off eye",
        "shut down my computer",
        "turn off bluetooth",
        "open dl practical folder",
        "check git status",
    ):
        assert is_shutdown_command(safe_phrase) is False, f"Must NOT trigger shutdown: {safe_phrase}"

    app = _qapp()
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"workspace": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    resp = coord.handle(AgentEvent(trigger="voice", text="Hey Sidekick switch off"))
    assert resp.metadata.get("terminate_app") is True
    assert resp.metadata.get("silent") is True
    assert resp.message == ""

    # Drawer reacts to terminate_app by emitting quit_requested and speaking ZERO words
    spoke: list[str] = []
    quit_fired: list[bool] = []
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 640, "drawer_height": 540, "auto_collapse": False},
        on_quit_callback=lambda: quit_fired.append(True),
        event_bus=bus,
    )
    shell._voice_tts.speak = lambda txt: (spoke.append(txt), True)[1]  # type: ignore[method-assign]
    shell.drawer.quit_requested.disconnect()
    shell.drawer.quit_requested.connect(lambda: quit_fired.append(True))

    shell.drawer._on_response(resp)
    app.processEvents()
    assert quit_fired == [True]
    assert spoke == []

    # Both FloatingPill and SidekickDrawer expose dedicated Terminate (power) buttons
    assert hasattr(shell.pill, "_quit_btn")
    assert hasattr(shell.drawer, "_quit_btn")

    shell.drawer.shutdown()
    shell.pill.close()
    app.processEvents()


def test_hidden_subprocess_flags_prevent_terminal_popups() -> None:
    kw = hidden_subprocess_kwargs(new_process_group=True)
    if sys.platform == "win32":
        flags = int(kw["creationflags"])
        assert flags & subprocess.CREATE_NO_WINDOW
        # Must NEVER combine CREATE_NO_WINDOW with DETACHED_PROCESS
        assert not (flags & getattr(subprocess, "DETACHED_PROCESS", 0))
        si = kw["startupinfo"]
        assert si.dwFlags & subprocess.STARTF_USESHOWWINDOW
        assert si.wShowWindow == 0


def test_stats_strip_hidden_and_paste_only_screenshots(tmp_path: Path) -> None:
    app = _qapp()
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()

    class _MockVision(BaseModelRouter):
        def __init__(self) -> None:
            self.seen_images: list[str] = []

        def infer(self, request: ModelRequest) -> ModelResponse:
            self.seen_images.extend(request.image_paths)
            return ModelResponse(
                text="Analyzed your pasted screenshot cleanly.",
                model_used="gemini-3.5-flash-lite",
                is_local=False,
                routing_reason="cloud_gemini",
            )

    vision = _MockVision()
    sw = ScreenWatcher(event_bus=bus, capture_dir=tmp_path / "caps", ocr_fn=lambda _p: "ValueError: bad shape")
    clip = ClipboardSnipWatcher(event_bus=bus, snip_dir=tmp_path / "snips", auto_poll=False)
    clip.start()
    # Passive background polling must NOT auto-start when auto_poll=False!
    assert clip.is_running is False

    reg = PluginRegistry({"agents": {"workspace": True, "code_buddy": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(
        CodeBuddyAgent(
            policy,
            audit,
            screen_watcher=sw,
            ipynb_reader=IpynbReader(policy=policy),
            visual_kb=VisualKnowledgeBase(tmp_path / "vkb"),
            clipboard_watcher=clip,
            model_router=vision,
            default_root=str(tmp_path),
        )
    )
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus, model_router=vision)
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={
            "drawer_width": 660,
            "drawer_height": 580,
            "auto_collapse": False,
            "show_status_strip": False,
            "clipboard_auto_trigger": False,
        },
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.drawer._snip_dir = tmp_path / "snips"

    # 1. Cluttery stats strip (Local, VRAM, EYE, MIC, Target) is hidden by default!
    assert shell.drawer._stats_bar.isHidden() is True

    # 2. Unsolicited clipboard event does NOT pop open the drawer!
    assert not shell.drawer.isVisible()
    shell.handle_clipboard_event(AgentEvent(trigger="clipboard", text="random screenshot"))
    app.processEvents()
    assert not shell.drawer.isVisible()

    # 3. Explicitly pasting a screenshot into the sidebar attaches preview & routes to CodeBuddyAgent!
    shell.toggle_drawer()
    app.processEvents()
    img = QImage(120, 80, QImage.Format.Format_RGB32)
    img.fill(QColor("#224488"))
    saved_path = shell.drawer.attach_pasted_image(img)
    assert saved_path is not None and Path(saved_path).is_file()
    assert not shell.drawer._attach_bar.isHidden()

    resp = coord.handle(
        AgentEvent(
            trigger="chat",
            text="What error is in this pasted screenshot?",
            frames=[saved_path],
            metadata={"pasted_screenshot": True},
        )
    )
    assert resp.ok is True
    assert resp.agent_id == "code_buddy"
    assert vision.seen_images == [saved_path]

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()


def test_bfs_pc_search_finds_dl_practical_folder_despite_giant_sibling(tmp_path: Path) -> None:
    # Create an alphabetically earlier giant folder that would have starved DFS
    giant = tmp_path / "AAA_GiantRepo"
    nested = giant / "deep"
    nested.mkdir(parents=True)
    for idx in range(220):
        (nested / f"file_{idx:03d}.txt").write_text("x", encoding="utf-8")

    # Create target top-level folder alphabetically AFTER the giant folder
    dl_dir = tmp_path / "dl practical"
    dl_dir.mkdir()

    stripped, kind_hint = strip_pc_search_container_words("dl practical folder")
    assert stripped == "dl practical"
    assert kind_hint == "dir"

    searcher = PCFileSearch(search_roots=[str(tmp_path)], max_depth=3, max_entries_per_root=180)
    hits = searcher.search("dl practical folder", kind_preference="dir")
    assert hits, "BFS PCFileSearch must find top-level 'dl practical' even under tight entry cap"
    assert hits[0].name == "dl practical"
    assert hits[0].kind == "dir"
    assert hits[0].score >= 0.99


def test_gemini_live_voice_protocol_tools_resampling_and_silent_switch_off(tmp_path: Path) -> None:
    # 1. Setup payload uses gemini-live-1, default voice Fola, UPPERCASE MINIMAL thinking, and workspace tools
    setup = build_live_setup_payload(active_workspace=str(tmp_path))
    assert setup["setup"]["model"] == "models/gemini-live-1"
    assert setup["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Fola"
    assert setup["setup"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MINIMAL"
    decl_names = {d["name"] for d in setup["setup"]["tools"][0]["functionDeclarations"]}
    assert {"run_sidekick_command", "confirm_pending_action", "switch_off_sidekick"} <= decl_names

    # 2. Leading zero-byte PCM filtering + 24 kHz -> 48 kHz resampling
    assert strip_leading_zero_pcm(b"\x00\x00\x00\x00") == b""
    tone_24k = (np.sin(np.linspace(0, 10 * np.pi, 240), dtype=np.float32) * 16000).astype(np.int16).tobytes()
    out_48k = resample_pcm_24k_to_float32(tone_24k, target_rate=48000)
    assert out_48k.dtype == np.float32
    assert out_48k.shape[0] == 480

    # 3. Tool calling bridges directly to RuleCoordinator, emits UI response, and supports barge-in + silent switch-off
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"workspace": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=EventBus())

    sent_ws: list[dict[str, Any]] = []
    tool_resps: list[AgentResponse] = []
    terminated: list[bool] = []
    model_tx: list[str] = []

    live = GeminiLiveVoiceSession(
        coordinator=coord,
        api_key="test-key",
        on_tool_response=tool_resps.append,
        on_model_transcript=model_tx.append,
        on_terminate_requested=lambda: terminated.append(True),
    )

    async def _send(payload: dict[str, Any]) -> None:
        sent_ws.append(payload)

    async def _drive() -> None:
        # Tool call -> runs workspace tree via coordinator -> sends toolResponse back to Gemini Live
        keep = await live.handle_server_message(
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c1", "name": "run_sidekick_command", "args": {"command": "/tree"}}
                    ]
                }
            },
            _send,
        )
        assert keep is True
        assert len(sent_ws) == 1
        assert sent_ws[0]["toolResponse"]["functionResponses"][0]["id"] == "c1"
        assert sent_ws[0]["toolResponse"]["functionResponses"][0]["response"]["ok"] is True
        assert len(tool_resps) == 1
        assert tool_resps[0].metadata.get("suppress_local_tts") is True

        # Streaming audio + output transcription -> turnComplete
        chunk_b64 = base64.b64encode(tone_24k).decode("ascii")
        await live.handle_server_message(
            {
                "serverContent": {
                    "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": chunk_b64}}]},
                    "outputTranscription": {"text": "Here is your folder tree."},
                    "turnComplete": True,
                }
            },
            _send,
        )
        assert model_tx == ["Here is your folder tree."]

        # Interruption flushes audio queue immediately
        await live.handle_server_message({"serverContent": {"interrupted": True}}, _send)
        assert live._player._queue.empty()

        # Spoken "Hey Sidekick switch off" terminates silently immediately (returns False to close WS!)
        keep_after_off = await live.handle_server_message(
            {"serverContent": {"inputTranscription": {"text": "Hey Sidekick switch off"}}},
            _send,
        )
        assert keep_after_off is False
        assert terminated == [True]

    asyncio.run(_drive())


def test_global_file_create_ipynb_open_in_vscode_and_folder_open(tmp_path: Path, monkeypatch) -> None:
    dl_dir = tmp_path / "dl practical"
    dl_dir.mkdir()

    policy = PolicyEngine([str(tmp_path), "D:\\"])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    pc_search = PCFileSearch(search_roots=[str(tmp_path)])
    reg = PluginRegistry({"agents": {"workspace": True}})
    ws_agent = WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path), pc_search=pc_search)
    reg.register_agent(ws_agent)
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=EventBus(), policy=policy)

    # Simulate sticky read-only Downloads workspace — must NOT poison D-drive creation!
    coord._last_workspace = r"C:\Users\TestUser\Downloads"

    # 1. Exact user failing phrase: "make a file name python.ipynb and open in vscode in d drive"
    resp = coord.handle(AgentEvent(trigger="chat", text="make a file name python.ipynb and open in vscode in d drive"))
    assert resp.ok is True
    assert resp.proposal is not None
    assert resp.proposal.kind == "create_file"
    assert resp.proposal.target_path.lower() == r"d:\python.ipynb"
    assert resp.proposal.app_target == "vscode"

    # 2. Named folder file creation resolves globally via PCFileSearch
    resp_in_dl = coord.handle(
        AgentEvent(trigger="chat", text="make a file name lab1.ipynb inside dl practical folder and open in vscode")
    )
    assert resp_in_dl.ok is True
    assert resp_in_dl.proposal is not None
    assert Path(resp_in_dl.proposal.target_path).resolve() == (dl_dir / "lab1.ipynb").resolve()
    assert resp_in_dl.proposal.app_target == "vscode"

    # Confirming .ipynb creation writes valid Jupyter JSON and calls launcher cleanly
    launched: list[tuple[str, str | None]] = []
    monkeypatch.setattr(ws_agent, "_spawn_app", lambda app_n, fp=None: (launched.append((app_n, fp)), (True, f"Opened in {app_n}"))[1])
    done = coord.confirm_action(resp_in_dl.proposal.action_id, approved=True)
    assert done.ok is True
    import json as _json

    nb_obj = _json.loads((dl_dir / "lab1.ipynb").read_text(encoding="utf-8"))
    assert nb_obj["nbformat"] == 4
    assert launched and launched[0][0] == "vscode"

    # 3. Global named folder open in specific app ("open dl practical folder in vscode")
    intent_o, ctx_o = coord._classify_open_request("dl practical folder in vscode", coord._last_workspace)
    assert intent_o == "workspace_open"
    assert Path(ctx_o["target_path"]).resolve() == dl_dir.resolve()
    assert ctx_o["app_name"] == "vscode"


def test_natural_mail_routes_to_connected_gmail_not_proton_and_drawer_stays_open_while_working(tmp_path: Path) -> None:
    from agents.gmail_agent import GmailAgent
    from integrations.gmail_service import GmailEmailDetail, GmailEmailSummary

    class _FakeGmailSvc:
        def has_stored_token(self) -> bool:
            return True

        def list_recent_emails(self, *, max_results: int = 10, query: str = ""):
            return (
                [
                    GmailEmailSummary(
                        message_id="msg001",
                        sender="prof@uni.edu",
                        subject="Lab Exam Schedule",
                        date="Thu, 31 Dec 2026",
                        snippet="Your DL practical exam starts at 10 AM.",
                    )
                ],
                False,
            )

        def read_email(self, message_id: str):
            return (
                GmailEmailDetail(
                    message_id=message_id,
                    sender="prof@uni.edu",
                    subject="Lab Exam Schedule",
                    date="Thu, 31 Dec 2026",
                    body_text="Your DL practical exam starts at 10 AM in Lab 3.",
                ),
                False,
            )

    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"workspace": True, "gmail": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GmailAgent(audit, gmail_service=_FakeGmailSvc()))  # type: ignore[arg-type]
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=EventBus(), policy=policy)

    for phrase in (
        "check my latest mail",
        "read my latest mail",
        "tell me my latest messages",
        "any new mail?",
        "check my mail",
    ):
        r = coord.handle(AgentEvent(trigger="chat", text=phrase))
        assert r.ok is True, phrase
        assert r.agent_id == "gmail", f"'{phrase}' misrouted to {r.agent_id}"
        assert "Lab Exam Schedule" in r.message
        assert "Lab 3" in r.message

    # Explicit "open proton mail" must NOT be hijacked by Gmail NL matcher
    assert coord._match_gmail_nl("open proton mail", "open proton mail") is None

    # Drawer must NEVER auto-collapse while a background worker is running!
    from PySide6.QtCore import QEvent

    app = _qapp()
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 640, "drawer_height": 540, "auto_collapse": True},
        on_quit_callback=lambda: None,
        event_bus=EventBus(),
    )
    collapsed: list[bool] = []
    shell.drawer.collapse_requested.connect(lambda: collapsed.append(True))
    shell.drawer._workers.append(object())  # type: ignore[arg-type]
    shell.drawer.changeEvent(QEvent(QEvent.Type.ActivationChange))
    assert collapsed == []
    shell.drawer._workers.clear()
    shell.drawer.shutdown()
    shell.pill.close()
    app.processEvents()


def test_text_and_voice_share_unified_ai_command_bridge(tmp_path: Path) -> None:
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"workspace": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))

    class _BridgeMockRouter(BaseModelRouter):
        def infer(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                text="/tree",
                model_used="gemini-3.5-flash-lite",
                is_local=False,
                routing_reason="cloud_gemini",
            )

    coord = RuleCoordinator(
        reg, audit, default_root=str(tmp_path), event_bus=EventBus(), policy=policy, model_router=_BridgeMockRouter()
    )
    # Identical unusual actionable phrase works identically in BOTH Text Mode and Voice Mode!
    r_text = coord.handle(AgentEvent(trigger="chat", text="kindly inspect all the folders sitting in my workspace directory"))
    r_voice = coord.handle(AgentEvent(trigger="voice", text="kindly inspect all the folders sitting in my workspace directory"))
    assert r_text.ok is True and r_voice.ok is True
    assert "Directory structure:" in r_text.message
    assert "Directory structure:" in r_voice.message

