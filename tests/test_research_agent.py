"""Tests for stealth Visual RAG ResearchAgent, browser extraction, AI routing, and ResearchReadyToast UI."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.research_agent import (
    ResearchAgent,
    _split_short_and_full_notes,
    looks_like_research_request,
)
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import SidekickConfig
from core.contracts import AgentEvent, ModelRequest, ModelResponse
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from memory.visual_kb import VisualKnowledgeBase
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.cards import ResearchSummaryCard
from ui.sidebar import SidekickShell
from watchers.browser_context import (
    ActiveBrowserTab,
    extract_url_from_text,
    extract_youtube_video_id,
    normalize_url,
)
from watchers.screen_watcher import CaptureResult


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_until(app: QApplication, predicate, timeout_ms: int = 3500) -> None:
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Timed out waiting for Qt UI condition"


class _FakeScreenWatcher:
    def __init__(self, img_path: Path, ocr_text: str = "Attention Is All You Need", title: str = "YouTube - Brave") -> None:
        self._img_path = img_path
        self._ocr = ocr_text
        self._title = title
        self.captures = 0

    def capture_frame(self, *, target_hwnd=None, run_ocr: bool = True, push_to_bus: bool = True) -> CaptureResult:
        self.captures += 1
        return CaptureResult(
            image_path=str(self._img_path),
            width=640,
            height=360,
            ocr_text=self._ocr if run_ocr else "",
            window_title=self._title,
        )


class _SpyResearchRouter(BaseModelRouter):
    def __init__(self, *, bridge_to_research: bool = False) -> None:
        self.requests: list[ModelRequest] = []
        self._bridge_to_research = bridge_to_research

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if request.task_type == "routing" and self._bridge_to_research:
            # Extract verbatim spoken/typed request from prompt
            for line in request.prompt.splitlines():
                if line.startswith("Spoken user request:"):
                    raw = line.split(":", 1)[1].strip()
                    return ModelResponse(
                        text=f"/research {raw}",
                        model_used="gemini-3.5-flash-lite",
                        is_local=False,
                        routing_reason="cloud_gemini",
                    )
        first_line = (request.prompt.splitlines()[0] if request.prompt else "").lower()
        if "detailed" in first_line or "study notes" in first_line:
            text = (
                "===SHORT_SUMMARY===\n"
                "- Self-attention scales dot products by `1/sqrt(d_k)` to keep gradients stable.\n"
                "- Multi-head attention projects Q, K, V in parallel to track syntax and meaning.\n"
                "===FULL_NOTES===\n"
                "## Detailed Study Notes\n"
                "- [00:00] Introduces self-attention scaling factor `1/sqrt(d_k)`.\n"
                "- [01:30] Multi-head attention projects Q, K, V in parallel.\n\n"
                "### Key Formulas\n"
                "- `Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V`"
            )
        else:
            text = (
                "===SHORT_SUMMARY===\n"
                "- Transformers replace RNN recurrence with parallel attention across tokens.\n"
                "- Multi-head self-attention captures long-range context cleanly.\n"
                "===FULL_NOTES===\n"
                "## Quick Video Summary\n"
                "- [00:00] Explains why Transformers replace RNN recurrence with parallel attention.\n"
                "- [01:30] Demonstrates multi-head self-attention for long-range context."
            )
        return ModelResponse(
            text=text,
            model_used="gemini-3.5-flash-lite",
            is_local=False,
            routing_reason="cloud_gemini",
        )


def test_url_and_youtube_video_id_helpers() -> None:
    assert normalize_url("youtube.com/watch?v=dQw4w9WgXcQ") == "https://youtube.com/watch?v=dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=abcDEF_1234&t=42s") == "abcDEF_1234"
    assert extract_youtube_video_id("https://youtu.be/abcDEF_1234?si=xyz") == "abcDEF_1234"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/abcDEF_1234") == "abcDEF_1234"
    assert extract_youtube_video_id("https://example.com/article") is None
    assert extract_url_from_text("summarize https://youtu.be/abcDEF_1234 please") == "https://youtu.be/abcDEF_1234"


def test_natural_research_classifier_precision_and_non_hijacking() -> None:
    # Positive natural requests (various word orders & styles)
    assert looks_like_research_request(
        "Hey Sidekick, please summarize me the video which is currently being played on YouTube"
    ) is True
    assert looks_like_research_request("give me detailed study notes from this youtube lecture") is True
    assert looks_like_research_request("make flashcards from the tutorial I'm watching") is True
    assert looks_like_research_request("summarize this article on my screen") is True
    assert looks_like_research_request("what is this video about?") is True
    assert looks_like_research_request("/research key takeaways with timestamps") is True
    assert looks_like_research_request("summarize https://www.youtube.com/watch?v=abcDEF_1234") is True

    # Negative cases: MUST NOT hijack launchers, Gmail, Git, FileSystem, or pure coding Q&A
    assert looks_like_research_request("open youtube in brave") is False
    assert looks_like_research_request("open youtube in brave, then play blinding lights on spotify") is False
    assert looks_like_research_request("play blinding lights on spotify") is False
    assert looks_like_research_request("summarize my emails") is False
    assert looks_like_research_request("summarize git diff") is False
    assert looks_like_research_request("summarize all pdfs in this folder") is False
    assert looks_like_research_request("fix this syntax error on my screen") is False
    assert looks_like_research_request("explain python decorators") is False


def test_research_agent_youtube_visual_rag_recall_and_persistence(tmp_path: Path) -> None:
    img_path = tmp_path / "yt_frame.png"
    Image.new("RGB", (640, 360), color=(24, 30, 48)).save(img_path)

    kb = VisualKnowledgeBase(tmp_path / "vkb")
    # Seed a prior visual memory so Visual RAG recall finds a match
    prior_id = kb.save(
        {
            "title": "Transformer Self-Attention Diagram",
            "kind": "research_note",
            "image_path": str(img_path),
            "ocr_text": "Attention Is All You Need multi-head scaled dot product",
            "summary": "Prior Transformer architecture visual notes",
            "solution": "Scaled dot-product divides by sqrt(d_k).",
            "tags": ["research", "youtube"],
        }
    )
    assert prior_id

    audit = AuditLogger(tmp_path / "actions.jsonl")
    watcher = _FakeScreenWatcher(img_path)
    router = _SpyResearchRouter()

    agent = ResearchAgent(
        audit,
        screen_watcher=watcher,
        visual_kb=kb,
        model_router=router,
        browser_detector=lambda **_kw: ActiveBrowserTab(
            browser="brave",
            title="Transformers Explained Visually - YouTube - Brave",
            url="https://www.youtube.com/watch?v=abcDEF_1234",
            hwnd=12345,
        ),
        oembed_fetcher=lambda _vid: {"title": "Transformers Explained Visually", "author": "3Blue1Brown"},
        transcript_fetcher=lambda _vid: {
            "ok": True,
            "language": "en",
            "segment_count": 2,
            "text": "[00:00] Today we visualize how attention weights connect tokens.\n[01:30] Multi-head attention tracks syntax and meaning.",
        },
        notes_dir=tmp_path / "saved_notes",
    )

    resp = agent.execute(
        AgentEvent(
            trigger="chat",
            text="Hey Sidekick, give me detailed study notes of the video currently being played on YouTube",
        ),
        {"target_path": str(tmp_path)},
    )

    assert resp.ok is True
    assert watcher.captures == 1
    assert resp.model_used == "gemini-3.5-flash-lite"
    assert resp.is_local is False
    assert resp.metadata["stealth_notify_ready"] is True
    assert "detailed notes" in resp.metadata["toast_headline"].lower()

    payload = resp.metadata["research_result"]
    assert payload["source_type"] == "youtube"
    assert payload["video_id"] == "abcDEF_1234"
    assert payload["title"] == "Transformers Explained Visually"
    assert payload["author"] == "3Blue1Brown"
    assert payload["transcript_available"] is True
    assert payload["kb_entry_id"]
    assert "1/sqrt(d_k)" in payload["short_summary"]
    assert "Detailed Study Notes" in payload["content_markdown"]
    assert payload["note_file_path"] and Path(payload["note_file_path"]).is_file()
    saved_md = Path(payload["note_file_path"]).read_text(encoding="utf-8")
    assert "Transformers Explained Visually" in saved_md
    assert "Detailed Study Notes" in saved_md
    assert len(payload["related_kb_matches"]) >= 1
    assert kb.count() == 2  # prior memory + newly auto-saved visual research note

    # Also verify fallback splitter works when a local model omits explicit markers
    fb_short, fb_full = _split_short_and_full_notes("- Point A\n- Point B\n- Point C\n- Point D\n- Point E")
    assert "Point A" in fb_short and "Point E" not in fb_short
    assert "Point E" in fb_full

    # Verify exact user request + screenshot + transcript were passed to ModelRouter
    assert len(router.requests) == 1
    req = router.requests[0]
    assert req.image_paths == [str(img_path)]
    assert "detailed study notes" in req.prompt.lower()
    assert "[00:00]" in req.prompt


def test_research_agent_webpage_and_ai_bridge_out_of_box_phrasing(tmp_path: Path) -> None:
    img_path = tmp_path / "article.png"
    Image.new("RGB", (480, 300), color=(20, 24, 30)).save(img_path)

    ws = tmp_path / "ws"
    ws.mkdir()
    policy = PolicyEngine([str(ws)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    router = _SpyResearchRouter(bridge_to_research=True)

    reg = PluginRegistry({"agents": {"workspace": True, "research": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(ws)))
    reg.register_agent(
        ResearchAgent(
            audit,
            screen_watcher=_FakeScreenWatcher(img_path, ocr_text="Web article text", title="Blog - Brave"),
            visual_kb=VisualKnowledgeBase(tmp_path / "vkb"),
            model_router=router,
            browser_detector=lambda **_kw: ActiveBrowserTab(
                browser="brave",
                title="Understanding FlashAttention - Blog - Brave",
                url="https://example.org/flash-attention",
            ),
            article_fetcher=lambda _url: {
                "ok": True,
                "title": "Understanding FlashAttention",
                "text": "FlashAttention tiles Q, K, V blocks in fast GPU SRAM to avoid HBM bottlenecks.",
            },
        )
    )
    coord = RuleCoordinator(reg, audit, default_root=str(ws), policy=policy, model_router=router)

    # Creative out-of-the-box phrasing that doesn't match fixed keywords -> understood dynamically via Gemini bridge!
    resp = coord.handle(
        AgentEvent(
            trigger="chat",
            text="pull the 3 biggest ideas from whatever I am reading in this browser tab",
            workspace_path=str(ws),
        )
    )
    assert resp.ok is True
    assert resp.agent_id == "research"
    assert resp.metadata["stealth_notify_ready"] is True
    assert resp.metadata["research_result"]["source_type"] == "webpage"
    assert resp.metadata["research_result"]["title"] == "Understanding FlashAttention"
    assert any("AI Voice Command Bridge" in t for t in resp.trace)


def test_stealth_hide_all_then_attention_toast_then_sidebar_summary_card(tmp_path: Path) -> None:
    app = _qapp()
    img_path = tmp_path / "yt_thumb.png"
    Image.new("RGB", (640, 360), color=(42, 68, 128)).save(img_path)

    ws = tmp_path / "ws"
    ws.mkdir()
    policy = PolicyEngine([str(ws)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    router = _SpyResearchRouter()

    reg = PluginRegistry({"agents": {"workspace": True, "research": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(ws)))
    reg.register_agent(
        ResearchAgent(
            audit,
            screen_watcher=_FakeScreenWatcher(img_path),
            visual_kb=VisualKnowledgeBase(tmp_path / "vkb"),
            model_router=router,
            browser_detector=lambda **_kw: ActiveBrowserTab(
                browser="brave",
                title="Deep Dive into Transformers - YouTube - Brave",
                url="https://www.youtube.com/watch?v=abcDEF_1234",
            ),
            oembed_fetcher=lambda _vid: {"title": "Deep Dive into Transformers", "author": "AI Lab"},
            transcript_fetcher=lambda _vid: {
                "ok": True,
                "language": "en",
                "segment_count": 2,
                "text": "[00:00] Transformers scale across GPUs.\n[01:30] Attention links distant tokens.",
            },
            notes_dir=tmp_path / "notes_out",
        )
    )
    coord = RuleCoordinator(reg, audit, default_root=str(ws), event_bus=bus, policy=policy, model_router=router)
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 780, "drawer_height": 680, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )

    try:
        shell.show()
        shell.toggle_drawer()
        app.processEvents()
        assert shell.pill.isVisible() is True
        assert shell.drawer.isVisible() is True

        # Track whether everything of Sidekick got hidden the moment stealth research started
        hidden_at_start: list[tuple[bool, bool, bool]] = []
        shell.drawer.stealth_research_started.connect(
            lambda: hidden_at_start.append(
                (shell.drawer.isVisible(), shell.pill.isVisible(), shell._voice_overlay.isVisible())
            )
        )

        # Submit natural YouTube research request
        shell.drawer.submit_text(
            "Hey Sidekick, please summarize me the video which is currently being played on YouTube"
        )

        # Wait until ResearchReadyToast pops out!
        _wait_until(app, lambda: shell.research_toast.isVisible())

        # Verify stealth hide-all happened at start
        assert hidden_at_start and hidden_at_start[0] == (False, False, False)
        # Drawer & Pill remain completely off-screen while the attention-seeking pop-out is shown
        assert shell.drawer.isVisible() is False
        assert shell.pill.isVisible() is False
        assert "youtube summary is ready" in shell.research_toast.headline_text.lower()

        # User clicks the attention-seeking pop-out -> Sidekick Sidebar gracefully opens with ResearchSummaryCard!
        shell.research_toast._open_btn.click()
        _wait_until(app, lambda: shell.drawer.isVisible() and not shell.research_toast.isVisible())

        # Simulate transient Windows ActivationChange right after clicking toast: drawer MUST stay open!
        shell.drawer.changeEvent(QEvent(QEvent.Type.ActivationChange))
        app.processEvents()
        assert shell.drawer.isVisible() is True

        assert shell.pill.isVisible() is True
        cards = shell.drawer.findChildren(ResearchSummaryCard)
        assert len(cards) == 1
        card = cards[0]
        assert card._title == "Deep Dive into Transformers"
        assert "parallel attention" in card._short_summary.lower()
        assert "Quick Video Summary" in card._content_md
        assert card._note_file_path and Path(card._note_file_path).is_file()

        # Verify Open in Notes & NotebookLM export signals emit cleanly
        opened_notes: list[tuple[str, str]] = []
        opened_platforms: list[str] = []
        card.open_notes_requested.connect(lambda p, t, _m: opened_notes.append((p, t)))
        card.open_platform_requested.connect(lambda plat, *_rest: opened_platforms.append(plat))
        card._open_notes_btn.click()
        card._notebooklm_btn.click()
        assert len(opened_notes) == 1
        assert opened_platforms == ["notebooklm"]

        # Verify eye-level scrolling keeps the top of ResearchSummaryCard visible (not scrolled past!)
        sb = shell.drawer._scroll.verticalScrollBar()
        assert sb.value() <= card.y()
    finally:
        shell.quit()


def test_build_application_registers_research_agent_when_enabled(tmp_path: Path) -> None:
    ws = tmp_path / "root"
    ws.mkdir()
    cfg = SidekickConfig(
        allowed_roots=[str(ws)],
        audit_log_path=str(tmp_path / "actions.jsonl"),
        part3_visual={"visual_kb_dir": str(tmp_path / "vkb")},
        enabled_plugins={"agents": {"workspace": True, "research": True}},
    )
    reg, coord, _policy, _audit = build_application(cfg)
    assert reg.get_agent("research") is not None
    assert reg.resolve_intent("research_summarize") is not None
    # Verify bind_model_router propagates to research agent too
    spy = _SpyResearchRouter()
    coord.bind_model_router(spy)
    assert reg.get_agent("research")._model_router is spy
