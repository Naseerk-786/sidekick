"""Comprehensive Part 3 tests: ScreenWatcher, IpynbReader, ClipboardSnipWatcher, LanceDB Visual KB, CodeBuddyAgent, and UI cards."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication, QPushButton

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.code_buddy import CodeBuddyAgent
from agents.coordinator import RuleCoordinator
from app import build_application
from core.config import SidekickConfig
from core.contracts import AgentEvent, ModelRequest, ModelResponse, RoutingMode
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from memory.visual_kb import VisualKnowledgeBase
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.cards import PromptCopyCard, VisualSnipCard
from ui.sidebar import SidekickShell
from watchers.clipboard_watcher import ClipboardSnipWatcher
from watchers.ipynb_reader import IpynbReader, strip_ansi
from watchers.screen_watcher import (
    ScreenWatcher,
    compute_pixel_diff,
    detect_error_cues,
    is_developer_window,
)


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_image(path: Path, bg: tuple[int, int, int], accent: tuple[int, int, int], *, pattern: str = "bars") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 180), bg)
    draw = ImageDraw.Draw(img)
    if pattern == "bars":
        draw.rectangle([20, 20, 300, 52], fill=accent)
        draw.rectangle([20, 75, 220, 105], fill=(240, 240, 240))
        draw.rectangle([20, 120, 280, 155], fill=accent)
    elif pattern == "plot":
        draw.line([(20, 150), (110, 110), (200, 60), (300, 30)], fill=accent, width=6)
        draw.ellipse([275, 18, 305, 48], fill=(255, 220, 60))
    else:
        draw.ellipse([90, 20, 230, 160], fill=accent)
    img.save(path, format="PNG")
    return path


def _write_sample_notebook(path: Path, *, with_error: bool = True, error_name: str = "KeyError", error_val: str = "'user_id'") -> Path:
    cells: list[dict[str, Any]] = [
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "source": ["import pandas as pd\n", "df = pd.DataFrame({'id': [1, 2, 3]})\n"],
            "outputs": [],
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "source": ["print(df['user_id'])\n"],
            "outputs": (
                [
                    {
                        "output_type": "error",
                        "ename": error_name,
                        "evalue": error_val,
                        "traceback": [
                            "\x1b[1;31m---------------------------------------------------------------------------\x1b[0m",
                            f"\x1b[1;31m{error_name}\x1b[0m: {error_val}",
                            "Cell In[2], line 1: print(df['user_id'])",
                        ],
                    }
                ]
                if with_error
                else [{"output_type": "stream", "name": "stdout", "text": ["OK\n"]}]
            ),
        },
    ]
    nb = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb), encoding="utf-8")
    return path


class _FakeVisionRouter(BaseModelRouter):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if request.task_type == "vision":
            img_tag = Path(request.image_paths[0]).name if request.image_paths else "none"
            return ModelResponse(
                text=f"Root cause from `{img_tag}`: column `'user_id'` does not exist in DataFrame; rename or use `df['id']`.",
                model_used="qwen2.5vl:3b",
                is_local=True,
                routing_reason="local_vision_vlm",
            )
        return ModelResponse(
            text="Based on your Visual KB, you previously fixed the KeyError by using `df['id']` instead of `df['user_id']`.",
            model_used="qwen3:4b",
            is_local=True,
            routing_reason="local_chat_rag",
        )


def test_ipynb_reader_parses_tracebacks_window_match_and_policy(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "workspace"
    blocked_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    blocked_dir.mkdir()

    nb_bad = allowed_dir / "corrupt.ipynb"
    nb_bad.write_text("{not valid json", encoding="utf-8")
    time.sleep(0.02)
    nb_old = _write_sample_notebook(allowed_dir / "train_model.ipynb", with_error=True, error_name="RuntimeError", error_val="CUDA out of memory")
    time.sleep(0.02)
    nb_new = _write_sample_notebook(allowed_dir / "eda_analysis.ipynb", with_error=True, error_name="KeyError", error_val="'user_id'")
    nb_outside = _write_sample_notebook(blocked_dir / "secret.ipynb", with_error=True)

    policy = PolicyEngine([str(allowed_dir)])
    reader = IpynbReader(policy=policy)

    # Matching window title selects train_model.ipynb over newer eda_analysis.ipynb
    matched = reader.find_active_notebook([str(allowed_dir)], window_title="train_model.ipynb - JupyterLab")
    assert matched == nb_old

    # Without title match, newest notebook wins
    newest = reader.find_active_notebook([str(allowed_dir)], window_title="Visual Studio Code")
    assert newest == nb_new

    ctx = reader.read_notebook(nb_new)
    assert ctx is not None
    assert ctx.notebook_name == "eda_analysis.ipynb"
    assert ctx.total_cells == 2
    assert ctx.latest_error_summary == "KeyError: 'user_id'"
    assert "\x1b[" not in ctx.latest_traceback
    assert "df['user_id']" in ctx.latest_traceback
    assert "KeyError" in reader.format_for_prompt(ctx)

    # ANSI stripping utility
    assert strip_ansi("\x1b[31mError\x1b[0m") == "Error"

    # Corrupt JSON returns None cleanly
    assert reader.read_notebook(nb_bad) is None

    # PolicyEngine blocks notebook outside allowlisted roots
    assert reader.read_notebook(nb_outside) is None


def test_screen_watcher_cues_diff_and_watch_mode_dedup(tmp_path: Path) -> None:
    assert detect_error_cues("Traceback (most recent call last):\nKeyError: 'x'") == ["Traceback", "KeyError"]
    assert "CUDA OOM" in detect_error_cues("torch.OutOfMemoryError: CUDA out of memory")
    assert is_developer_window("app.py - Visual Studio Code") is True
    assert is_developer_window("train.ipynb - Jupyter") is True
    assert is_developer_window("Sidekick") is False
    assert is_developer_window("Spotify Premium") is False

    img1 = _make_image(tmp_path / "frame1.png", (18, 20, 26), (220, 60, 60), pattern="bars")
    img2 = _make_image(tmp_path / "frame2.png", (18, 20, 26), (220, 60, 60), pattern="bars")
    img3 = _make_image(tmp_path / "frame3.png", (240, 240, 240), (30, 90, 230), pattern="plot")

    assert compute_pixel_diff(img1, img2) == 0.0
    assert compute_pixel_diff(img1, img3) > 0.3

    bus = EventBus(frame_buffer_size=4)
    published: list[AgentEvent] = []
    bus.subscribe("snap", published.append)

    frames_seq = [
        (str(img1), 320, 180, "eda.ipynb - Jupyter"),
        (str(img3), 320, 180, "eda.ipynb - Jupyter"),
        (str(img1), 320, 180, "eda.ipynb - Jupyter"),
    ]
    call_idx = {"n": 0}

    def _fake_capture(_hwnd: int | None) -> tuple[str, int, int, str]:
        idx = min(call_idx["n"], len(frames_seq) - 1)
        call_idx["n"] += 1
        return frames_seq[idx]

    watcher = ScreenWatcher(
        event_bus=bus,
        capture_dir=tmp_path / "caps",
        error_cooldown_sec=30.0,
        capture_fn=_fake_capture,
        ocr_fn=lambda _p: "Traceback (most recent call last):\nKeyError: 'user_id'",
    )

    # First watch_step emits a Watch Mode snap event and pushes frame into ring buffer
    cap1 = watcher.watch_step()
    assert cap1 is not None
    assert "KeyError" in cap1.error_cues
    assert len(bus.frame_buffer) == 1
    assert len(published) == 1
    assert published[0].metadata.get("watch_mode") is True
    assert published[0].frames == [str(img1)]

    # Second watch_step has changed image pixels, but SAME error signature inside cooldown -> deduplicated!
    cap2 = watcher.watch_step()
    assert cap2 is not None
    assert len(published) == 1


def test_clipboard_snip_watcher_dedup_and_event_publish(tmp_path: Path) -> None:
    bus = EventBus()
    events: list[AgentEvent] = []
    bus.subscribe("clipboard", events.append)

    img_a = Image.new("RGB", (180, 90), (24, 28, 36))
    img_b = Image.new("RGB", (180, 90), (40, 120, 240))
    current = {"img": img_a}

    watcher = ClipboardSnipWatcher(
        event_bus=bus,
        snip_dir=tmp_path / "snips",
        grab_fn=lambda: current["img"],
    )

    first = watcher.poll_once(emit=True)
    assert first is not None
    assert Path(first["snip_path"]).is_file()
    assert len(events) == 1
    assert events[0].trigger == "clipboard"

    # Same image on clipboard -> deduplicated by SHA-256
    assert watcher.poll_once(emit=True) is None
    assert len(events) == 1

    # New image on clipboard -> saved & emitted
    current["img"] = img_b
    second = watcher.poll_once(emit=True)
    assert second is not None
    assert Path(second["snip_path"]).is_file()
    assert len(events) == 2


def test_visual_knowledge_base_lancedb_hybrid_image_and_text_retrieval(tmp_path: Path) -> None:
    kb = VisualKnowledgeBase(tmp_path / "vkb")
    img_err = _make_image(tmp_path / "src_err.png", (16, 18, 22), (235, 65, 65), pattern="bars")
    img_plot = _make_image(tmp_path / "src_plot.png", (245, 246, 250), (50, 120, 255), pattern="plot")

    id_err = kb.save(
        {
            "title": "PyTorch CUDA Out Of Memory in ResNet",
            "kind": "solved_error",
            "image_path": str(img_err),
            "ocr_text": "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
            "summary": "Batch size 64 exceeded 6 GB RTX 4050 VRAM during training.",
            "solution": "Reduce batch_size to 16 and enable torch.cuda.amp.autocast().",
            "tags": ["pytorch", "cuda", "oom"],
        }
    )
    id_plot = kb.save(
        {
            "title": "Validation Loss Curve Convergence",
            "kind": "plot_note",
            "image_path": str(img_plot),
            "ocr_text": "Epoch 1..20 train_loss=0.12 val_loss=0.18",
            "summary": "Clean validation convergence with cosine learning rate schedule.",
            "solution": "CosineAnnealingLR stabilized validation loss after epoch 8.",
            "tags": ["plot", "loss", "matplotlib"],
        }
    )

    assert kb.backend_name == "lancedb"
    assert kb.count() == 2

    # Permanent copy stored inside Visual KB images folder
    recent = kb.list_recent(limit=5)
    assert len(recent) == 2
    assert all(Path(r["image_path"]).is_file() for r in recent)
    assert all(str((tmp_path / "vkb" / "images").resolve()) in str(Path(r["image_path"]).resolve()) for r in recent)

    # 1. Text-only conversational query finds the CUDA OOM record first
    text_hits = kb.search("how did I fix CUDA out of memory batch size in PyTorch?", k=2)
    assert text_hits
    assert text_hits[0]["entry_id"] == id_err
    assert text_hits[0]["score"] > text_hits[1]["score"]

    # 2. Image-only visual similarity search matches the plot screenshot first
    img_query = _make_image(tmp_path / "query_plot.png", (242, 244, 248), (52, 118, 250), pattern="plot")
    visual_hits = kb.search("", image_path=str(img_query), k=2)
    assert visual_hits
    assert visual_hits[0]["entry_id"] == id_plot
    assert visual_hits[0]["score"] > 0.90

    # 3. Hybrid image + text query matches error record with high combined confidence
    hybrid_hits = kb.search("CUDA OOM ResNet", image_path=str(img_err), k=2)
    assert hybrid_hits
    assert hybrid_hits[0]["entry_id"] == id_err
    assert hybrid_hits[0]["score"] > 0.60
    assert hybrid_hits[0]["score"] > hybrid_hits[1]["score"]


def test_code_buddy_and_coordinator_end_to_end_snap_kb_ipynb_and_pluggability(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    _write_sample_notebook(ws / "analysis.ipynb", with_error=True, error_name="KeyError", error_val="'user_id'")
    snap_img = _make_image(tmp_path / "ide_snap.png", (20, 22, 28), (220, 70, 70), pattern="bars")

    policy = PolicyEngine([str(ws), str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus(frame_buffer_size=4)
    vkb = VisualKnowledgeBase(tmp_path / "kb")
    sw = ScreenWatcher(
        event_bus=bus,
        capture_dir=tmp_path / "caps",
        capture_fn=lambda _h: (str(snap_img), 320, 180, "analysis.ipynb - JupyterLab"),
        ocr_fn=lambda _p: "Traceback (most recent call last):\nKeyError: 'user_id'",
    )
    nb_reader = IpynbReader(policy=policy)
    snip_img = Image.new("RGB", (200, 100), (40, 80, 160))
    clip = ClipboardSnipWatcher(event_bus=bus, snip_dir=tmp_path / "snips", grab_fn=lambda: snip_img)
    fake_router = _FakeVisionRouter()

    reg = PluginRegistry({"agents": {"code_buddy": True}, "triggers": {"screen_watch": True, "clipboard": True}})
    agent = CodeBuddyAgent(
        policy,
        audit,
        screen_watcher=sw,
        ipynb_reader=nb_reader,
        visual_kb=vkb,
        clipboard_watcher=clip,
        model_router=fake_router,
        default_root=str(ws),
    )
    assert reg.register_agent(agent) is True
    coord = RuleCoordinator(reg, audit, default_root=str(ws), event_bus=bus, policy=policy, model_router=fake_router)

    # 1. Natural-language Snap & Help ("look at my screen and fix this error")
    resp_snap = coord.handle(AgentEvent(trigger="chat", text="look at my screen and fix this error", workspace_path=str(ws)))
    assert resp_snap.ok is True
    assert resp_snap.agent_id == "code_buddy"
    assert resp_snap.model_used == "qwen2.5vl:3b"
    assert resp_snap.prompt_card_text is not None
    assert "KeyError: 'user_id'" in resp_snap.prompt_card_text
    assert "Antigravity IDE" in resp_snap.prompt_card_text
    assert resp_snap.metadata.get("visual_kb_candidate") is not None
    assert fake_router.requests[-1].task_type == "vision"
    assert fake_router.requests[-1].image_paths == [str(snap_img)]

    # 2. Mark Solved -> Save to Visual KB via /kb save
    resp_save = coord.handle(AgentEvent(trigger="chat", text="/kb save Use df['id'] instead of df['user_id']"))
    assert resp_save.ok is True
    assert vkb.count() == 1
    assert resp_save.metadata.get("saved_entry_id")

    # 3. Conversational Visual KB recall (natural question triggers RAG synthesis)
    resp_recall = coord.handle(AgentEvent(trigger="chat", text="remember that KeyError fix we saved?"))
    assert resp_recall.ok is True
    assert resp_recall.agent_id == "code_buddy"
    assert "Visual Knowledge Base Matches" in resp_recall.message
    assert resp_recall.model_used == "qwen3:4b"

    # 4. Direct /ipynb inspection
    resp_nb = coord.handle(AgentEvent(trigger="chat", text="/ipynb", workspace_path=str(ws)))
    assert resp_nb.ok is True
    assert "analysis.ipynb" in resp_nb.message
    assert "KeyError: 'user_id'" in resp_nb.message

    # 5. Clipboard snip (/snip) + /explain
    resp_snip = coord.handle(AgentEvent(trigger="chat", text="/snip", workspace_path=str(ws)))
    assert resp_snip.ok is True
    assert isinstance(resp_snip.metadata.get("clipboard_snip"), dict)
    resp_exp = coord.handle(AgentEvent(trigger="chat", text="/explain", workspace_path=str(ws)))
    assert resp_exp.ok is True
    assert resp_exp.model_used == "qwen2.5vl:3b"

    # 6. Watch mode toggle (/watch on -> /watch off) + /status shows Visual KB count
    resp_w_on = coord.handle(AgentEvent(trigger="chat", text="/watch on"))
    assert resp_w_on.ok is True and sw.is_watching is True
    resp_status = coord.handle(AgentEvent(trigger="chat", text="/status"))
    assert "Part 3 Visual Buddy" in resp_status.message
    assert resp_status.metadata["status"]["visual_kb_count"] == 1
    resp_w_off = coord.handle(AgentEvent(trigger="chat", text="/watch off"))
    assert resp_w_off.ok is True and sw.is_watching is False

    # 7. Pluggable toggle via build_application: enabled vs disabled
    cfg_on = SidekickConfig(
        allowed_roots=[str(ws)],
        audit_log_path=str(tmp_path / "a1.jsonl"),
        part2_orchestrator={"enabled": False},
        part3_visual={"visual_kb_dir": str(tmp_path / "kb_app")},
        enabled_plugins={"agents": {"workspace": True, "git_tools": True, "ui_action": True, "code_buddy": True}},
    )
    reg_on, _c_on, _p_on, _a_on = build_application(cfg_on)
    assert reg_on.get_agent("code_buddy") is not None
    assert reg_on.get_memory_store("visual_kb") is not None

    cfg_off = SidekickConfig(
        allowed_roots=[str(ws)],
        audit_log_path=str(tmp_path / "a2.jsonl"),
        part2_orchestrator={"enabled": False},
        part3_visual={"visual_kb_dir": str(tmp_path / "kb_app2")},
        enabled_plugins={"agents": {"workspace": True, "git_tools": True, "ui_action": True, "code_buddy": False}},
    )
    reg_off, c_off, _p_off, _a_off = build_application(cfg_off)
    assert reg_off.get_agent("code_buddy") is None
    fallback_resp = c_off.handle(AgentEvent(trigger="chat", text="look at my screen and fix this error"))
    assert fallback_resp.ok is False
    assert "Part 3" in fallback_resp.message


def test_part3_ui_cards_and_shell_eye_watch_wiring(tmp_path: Path) -> None:
    app = _qapp()
    snip_png = _make_image(tmp_path / "card_snip.png", (24, 26, 32), (76, 125, 255), pattern="plot")

    # 1. PromptCopyCard with kb_candidate exposes 3rd button and emits save_to_kb_requested
    cand = {"title": "Fix KeyError", "image_path": str(snip_png), "solution": "Use df['id']"}
    pcard = PromptCopyCard("Fix KeyError in analysis.ipynb", kb_candidate=cand)
    saved_payloads: list[dict[str, Any]] = []
    pcard.save_to_kb_requested.connect(saved_payloads.append)
    btns = pcard.findChildren(QPushButton)
    assert len(btns) == 3
    assert "Save to KB" in btns[2].text()
    btns[2].click()
    assert saved_payloads == [cand]
    assert not btns[2].isEnabled()

    # 2. VisualSnipCard displays thumbnail and emits explain_requested & save_requested
    scard = VisualSnipCard(
        {
            "image_path": str(snip_png),
            "width": 320,
            "height": 180,
            "ocr_text": "val_loss curve",
            "candidate": cand,
        }
    )
    explained: list[str] = []
    saved_snips: list[dict[str, Any]] = []
    scard.explain_requested.connect(explained.append)
    scard.save_requested.connect(saved_snips.append)
    scard._explain_btn.click()
    scard._save_btn.click()
    assert explained == [str(snip_png)]
    assert saved_snips == [cand]

    # 3. SidekickShell Eye toggle arms/disarms ScreenWatcher cleanly
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "ui_audit.jsonl")
    bus = EventBus()
    sw = ScreenWatcher(
        event_bus=bus,
        capture_dir=tmp_path / "ui_caps",
        watch_interval_sec=5.0,
        capture_fn=lambda _h: (str(snip_png), 320, 180, "Notepad"),
    )
    reg = PluginRegistry({"agents": {"code_buddy": True}})
    reg.register_agent(
        CodeBuddyAgent(
            policy,
            audit,
            screen_watcher=sw,
            ipynb_reader=IpynbReader(policy=policy),
            visual_kb=VisualKnowledgeBase(tmp_path / "ui_kb"),
            default_root=str(tmp_path),
        )
    )
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 660, "drawer_height": 580, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.show()
    app.processEvents()

    assert sw.is_watching is False
    shell.pill._on_eye_clicked(True)
    assert sw.is_watching is True
    shell.pill._on_eye_clicked(False)
    assert sw.is_watching is False

    shell.drawer.shutdown()
    shell.pill.close()
    app.processEvents()
