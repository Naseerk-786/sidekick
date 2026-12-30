"""Visual RAG Research Agent: stealth screen capture + YouTube/Web extraction + adaptive AI synthesis."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from core.contracts import (
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    RiskTier,
)
from core.ports import BaseAgent, BaseMemoryStore, BaseModelRouter
from security.audit_log import AuditLogger
from watchers.browser_context import (
    ActiveBrowserTab,
    detect_active_browser_context,
    extract_url_from_text,
    extract_youtube_video_id,
    fetch_webpage_article,
    fetch_youtube_oembed,
    fetch_youtube_transcript,
)
from watchers.screen_watcher import ScreenWatcher

logger = logging.getLogger(__name__)

_RESEARCH_ACTION_RE = re.compile(
    r"\b(?:summari[sz]e|summary|detailed\s+notes?|study\s+notes?|lecture\s+notes?|take\s+notes?|"
    r"make\s+(?:me\s+)?(?:some\s+)?notes?|write\s+(?:me\s+)?notes?|notes?\s+(?:on|of|for|from)|"
    r"flash\s*cards?|quiz\s+me|key\s+(?:points?|takeaways?)|takeaways?|tl;?dr|"
    r"break\s*down|breakdown|recap|outline|cheat\s*sheet|cheatsheet|research|"
    r"what(?:'s|\s+is)\s+this\s+(?:video|lecture|tutorial|article|page|tab)\s+about|"
    r"main\s+(?:points?|ideas?|takeaways?)|explain\s+(?:this|the)\s+(?:youtube|video|lecture|tutorial|article|webpage|web\s+page|page|tab))\b",
    flags=re.IGNORECASE,
)

_RESEARCH_SOURCE_RE = re.compile(
    r"(?:https?://\S+|youtu\.be/\S+|youtube\.com/\S+|"
    r"\b(?:youtube|video|lecture|tutorial|podcast|webinar|watch(?:ing)?|being\s+played|currently\s+playing|"
    r"playing\s+(?:on|right\s+now|in)|webpage|web\s+page|website|article|blog(?:\s+post)?|documentation|docs?\s+page|"
    r"this\s+(?:tab|page|site|url|link)|active\s+tab|open\s+tab|browser\s+tab|on\s+(?:my\s+)?screen|"
    r"current(?:ly)?\s+(?:open|watching|reading|viewing))\b)",
    flags=re.IGNORECASE,
)

_RESEARCH_EXCLUDE_RE = re.compile(
    r"\b(?:emails?|gmail|inbox|git\s+diff|git\s+status|git\s+changes|commit|"
    r"all\s+pdfs?\s+in|pdfs?\s+in\s+this\s+folder|traceback|syntax\s*error|stack\s*trace)\b",
    flags=re.IGNORECASE,
)


def looks_like_research_request(text: str) -> bool:
    """Detect natural-language or slash Visual RAG research prompts without hijacking launchers/email/git."""
    raw = (text or "").strip()
    if not raw:
        return False
    low = raw.lower()
    if low == "/research" or low.startswith("/research "):
        return True
    if low.startswith("/"):
        return False
    if _RESEARCH_EXCLUDE_RE.search(raw):
        return False
    # Never hijack pure launcher commands like "open youtube in brave" or "play song on spotify"
    if re.match(r"^(?:open|launch|start|play|in\s+\w+\s*,?\s*(?:open|play|search))\b", low) and not _RESEARCH_ACTION_RE.search(raw):
        return False
    return bool(_RESEARCH_ACTION_RE.search(raw) and _RESEARCH_SOURCE_RE.search(raw))


def _infer_toast_headline(user_request: str, source_type: str) -> str:
    """Craft a warm, human attention-seeking headline tailored to what the user asked."""
    low = (user_request or "").lower()
    if any(k in low for k in ("detailed note", "study note", "lecture note", "deep note", "notes")):
        return "Hey, your detailed notes are ready!"
    if any(k in low for k in ("flashcard", "quiz", "question", "mcq", "test me")):
        return "Hey, your study quiz & cards are ready!"
    if any(k in low for k in ("cheat sheet", "cheatsheet", "formula", "code snippet", "extract code")):
        return "Hey, your cheat sheet is ready!"
    if any(k in low for k in ("key point", "bullet", "takeaway", "tl;dr", "tldr")):
        return "Hey, your key takeaways are ready!"
    if source_type == "youtube":
        return "Hey, your YouTube summary is ready!"
    if source_type == "webpage":
        return "Hey, your article research is ready!"
    return "Hey, your research summary is ready!"


def _split_short_and_full_notes(raw_text: str) -> tuple[str, str]:
    """Extract a crisp eye-level short summary and full detailed notes from AI output."""
    text = (raw_text or "").strip()
    if not text:
        return "", ""

    m = re.search(
        r"===\s*SHORT_SUMMARY\s*===\s*(.*?)\s*===\s*FULL_NOTES\s*===\s*(.+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        short_part = m.group(1).strip()
        full_part = m.group(2).strip()
        if short_part and full_part:
            return short_part, full_part

    # Graceful fallback if a local model ignored markers: derive 3-4 crisp bullets for Sidekick preview
    cleaned = re.sub(r"===\s*(?:SHORT_SUMMARY|FULL_NOTES)\s*===", "", text, flags=re.IGNORECASE).strip()
    bullet_lines = [
        ln.strip()
        for ln in cleaned.splitlines()
        if re.match(r"^(?:[-*•]|\d+[.)])\s+\S+", ln.strip())
    ]
    if bullet_lines:
        picked: list[str] = []
        total_chars = 0
        for ln in bullet_lines[:4]:
            clipped = ln if len(ln) <= 135 else (ln[:132].rstrip() + "...")
            if total_chars + len(clipped) > 420 and picked:
                break
            picked.append(clipped)
            total_chars += len(clipped)
        return "\n".join(picked), cleaned

    # Paragraph fallback
    paras = [p.strip() for p in cleaned.splitlines() if p.strip() and not p.strip().startswith("#")]
    preview = " ".join(paras[:2])
    if len(preview) > 360:
        preview = preview[:357].rstrip() + "..."
    return preview or cleaned[:320], cleaned


def _save_research_note_file(
    *,
    notes_dir: Path,
    title: str,
    author: str,
    source_url: str,
    source_type: str,
    user_request: str,
    short_summary: str,
    full_notes: str,
    model_used: str,
) -> str:
    """Persist full research notes immediately as a clean .md file ready for Notes / Obsidian / NotebookLM."""
    try:
        notes_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (title or "research_notes")).strip("_")[:48] or "research_notes"
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_path = notes_dir / f"{stamp}_{slug}.md"

        meta_lines = [
            f"# {title}",
            "",
            f"- **Source Type:** {source_type.title()}",
        ]
        if author:
            meta_lines.append(f"- **Creator / Author:** {author}")
        if source_url:
            meta_lines.append(f"- **URL:** {source_url}")
        meta_lines.extend(
            [
                f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"- **Model:** `{model_used}`",
                f"- **Request:** {user_request}",
                "",
                "## Quick Summary",
                short_summary or "(See detailed notes below)",
                "",
                "## Detailed Research Notes",
                full_notes or short_summary,
                "",
            ]
        )
        out_path.write_text("\n".join(meta_lines), encoding="utf-8")
        return str(out_path)
    except OSError as exc:
        logger.debug("Auto-saving research markdown skipped: %s", exc)
        return ""


class ResearchAgent(BaseAgent):
    """Performs multimodal Visual RAG research over active YouTube videos, webpages, or screen content.

    Never hardcodes one fixed output style: passes the user's exact request + clean captured visual
    frame + extracted transcript/article + related Visual KB memories through ModelRouter (Gemini
    or local Ollama), then auto-saves the visual frame & notes into LanceDB Visual Knowledge Base.
    """

    def __init__(
        self,
        audit: AuditLogger,
        *,
        screen_watcher: ScreenWatcher | None = None,
        visual_kb: BaseMemoryStore | None = None,
        model_router: BaseModelRouter | None = None,
        browser_detector: Callable[..., ActiveBrowserTab | None] | None = None,
        transcript_fetcher: Callable[[str], dict[str, Any]] | None = None,
        oembed_fetcher: Callable[[str], dict[str, str]] | None = None,
        article_fetcher: Callable[[str], dict[str, Any]] | None = None,
        notes_dir: str | Path | None = None,
    ) -> None:
        self._audit = audit
        self._screen_watcher = screen_watcher
        self._visual_kb = visual_kb
        self._model_router = model_router
        self._browser_detector = browser_detector or detect_active_browser_context
        self._transcript_fetcher = transcript_fetcher or fetch_youtube_transcript
        self._oembed_fetcher = oembed_fetcher or fetch_youtube_oembed
        self._article_fetcher = article_fetcher or fetch_webpage_article
        self._notes_dir = Path(notes_dir) if notes_dir else None
        self._last_research: dict[str, Any] | None = None

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        self._model_router = model_router

    @property
    def last_research(self) -> dict[str, Any] | None:
        return dict(self._last_research) if self._last_research else None

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="research",
            name="Visual RAG Research Companion",
            description=(
                "Silently captures the active YouTube video, webpage, or visual screen, retrieves related "
                "Visual KB memories, adapts notes/summaries to the user's exact request via AI, and persists to LanceDB."
            ),
            intents=[
                "research_summarize",
                "research_youtube",
                "research_webpage",
                "research_notes",
            ],
            required_permissions=["screen_capture_opt_in", "visual_kb_rw", "read_active_browser_url"],
            max_risk_tier=RiskTier.TIER_0_READ_ONLY,
        )

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        user_request = str(ctx.get("user_request") or event.text or "Summarize what is on my screen").strip()
        active_ws = str(ctx.get("target_path") or event.workspace_path or "D:\\")
        target_hwnd = event.target_hwnd or ctx.get("target_hwnd")
        low_req = user_request.lower()
        wants_youtube = any(k in low_req for k in ("youtube", "video", "lecture", "tutorial", "playing", "watch"))

        trace: list[str] = ["ResearchAgent: Starting stealth Visual RAG research"]

        # 1. Capture clean visual frame of the active screen (Sidekick UI is already hidden!)
        image_path = ""
        ocr_text = ""
        window_title = ""
        if self._screen_watcher is not None and not ctx.get("skip_screen_capture"):
            try:
                cap_fn = getattr(self._screen_watcher, "capture_frame", None) or getattr(
                    self._screen_watcher, "capture_now", None
                )
                cap = (
                    cap_fn(target_hwnd=target_hwnd, run_ocr=True)
                    if callable(cap_fn)
                    else None
                )
                if cap is not None:
                    image_path = str(getattr(cap, "image_path", "") or "")
                    ocr_text = str(getattr(cap, "ocr_text", "") or "")
                    window_title = str(getattr(cap, "window_title", "") or "")
                    if image_path:
                        trace.append(f"ScreenWatcher: Captured clean visual frame ({Path(image_path).name})")
            except Exception as exc:
                logger.debug("Research screen capture skipped: %s", exc)

        # 2. Resolve source URL / YouTube video ID (explicit URL first -> live browser UIA -> OCR)
        explicit_url = str(ctx.get("url") or "").strip() or (extract_url_from_text(user_request) or "")
        browser_tab: ActiveBrowserTab | None = None
        if not explicit_url:
            try:
                browser_tab = self._browser_detector(
                    target_hwnd=target_hwnd,
                    prefer_youtube=wants_youtube,
                )
            except TypeError:
                browser_tab = self._browser_detector()
            except Exception as exc:
                logger.debug("Browser context detection failed: %s", exc)

        source_url = explicit_url or (browser_tab.url if browser_tab else "")
        if not window_title and browser_tab and browser_tab.title:
            window_title = browser_tab.title
        video_id = extract_youtube_video_id(source_url) or (browser_tab.video_id if browser_tab else None)
        if not video_id and ocr_text:
            video_id = extract_youtube_video_id(ocr_text)

        source_type = "screen"
        title = window_title or "Current Screen Research"
        author = ""
        extracted_text = ""
        transcript_available = False
        extraction_note = ""

        # 3. Extract rich textual content depending on detected source
        if video_id:
            source_type = "youtube"
            source_url = f"https://www.youtube.com/watch?v={video_id}"
            meta = self._oembed_fetcher(video_id)
            if meta.get("title"):
                title = meta["title"]
            elif window_title:
                title = re.sub(r"\s*-\s*YouTube.*$", "", window_title, flags=re.IGNORECASE).strip() or title
            author = str(meta.get("author") or "")
            tr = self._transcript_fetcher(video_id)
            if tr.get("ok") and tr.get("text"):
                extracted_text = str(tr["text"])
                transcript_available = True
                trace.append(
                    f"YouTube Transcript: Fetched {tr.get('segment_count', 0)} segments ({tr.get('language', 'en')})"
                )
            else:
                extraction_note = str(tr.get("error") or "No captions available; using visual frame + OCR.")
                trace.append(f"YouTube Transcript: Unavailable ({extraction_note[:60]}) — using multimodal vision")
        elif source_url and source_url.lower().startswith(("http://", "https://")) and "youtube.com" not in source_url.lower():
            source_type = "webpage"
            art = self._article_fetcher(source_url)
            if art.get("title"):
                title = str(art["title"])
            if art.get("ok") and art.get("text"):
                extracted_text = str(art["text"])
                trace.append(f"Web Extractor (trafilatura): Extracted {len(extracted_text)} chars")
            else:
                extraction_note = str(art.get("error") or "Could not extract webpage text; using visual frame.")
                trace.append("Web Extractor: Falling back to visual frame + OCR")
        else:
            if browser_tab and browser_tab.is_youtube and not video_id:
                source_type = "youtube"
                extraction_note = (
                    "YouTube is open, but no specific video watch URL was detected in the address bar; "
                    "analyzing the visible YouTube screen frame via Visual RAG."
                )
                trace.append("ResearchAgent: YouTube window open without watch?v= URL — analyzing visual frame")
            else:
                trace.append("ResearchAgent: Analyzing active visual screen frame + OCR")

        # 4. Visual RAG Recall — query LanceDB hybrid visual+text memory for related past research!
        related_kb: list[dict[str, Any]] = []
        if self._visual_kb is not None:
            try:
                raw_hits = self._visual_kb.search(
                    query=f"{title} {user_request}",
                    image_path=image_path or None,
                    k=3,
                )
                related_kb = [h for h in raw_hits if float(h.get("score") or 0.0) >= 0.22][:3]
                if related_kb:
                    trace.append(f"VisualKB RAG: Recalled {len(related_kb)} related visual memory/memories")
            except Exception as exc:
                logger.debug("VisualKB recall skipped: %s", exc)

        # 5. Adaptive AI Synthesis via ModelRouter (Gemini online OR Ollama local — zero hardcoded format!)
        model_used = "local-extractive"
        is_local = True
        routing_reason = "research_fallback"
        redactions = 0
        synthesized_md = ""

        if self._model_router is not None:
            context_blocks: list[str] = [
                f"Source Type: {source_type.upper()}",
                f"Title: {title}",
            ]
            if author:
                context_blocks.append(f"Creator / Channel: {author}")
            if source_url:
                context_blocks.append(f"Source URL: {source_url}")
            if extraction_note:
                context_blocks.append(f"Note: {extraction_note}")
            if extracted_text:
                context_blocks.append(f"Extracted Content / Timestamped Transcript:\n{extracted_text}")
            if ocr_text:
                context_blocks.append(f"Visible Screen Text (OCR):\n{ocr_text[:2500]}")
            if related_kb:
                kb_lines = [
                    f"- [{h.get('entry_id')}] {h.get('title')} ({int(round(float(h.get('score', 0)) * 100))}% match): "
                    f"{str(h.get('summary') or h.get('solution') or '')[:220]}"
                    for h in related_kb
                ]
                context_blocks.append("Related Past Visual RAG Memories:\n" + "\n".join(kb_lines))

            prompt = (
                f"User's exact request: {user_request}\n\n"
                + "\n\n".join(context_blocks)
                + "\n\nRespond directly to the user's exact request above using EXACTLY these two sections:\n"
                "===SHORT_SUMMARY===\n"
                "(3 to 4 crisp, ultra-scannable bullet points totaling <= 85 words for quick eye-level reading in a compact sidebar)\n"
                "===FULL_NOTES===\n"
                "(Your complete tailored response matching the user's exact request — full summary, detailed study notes with timestamps, formulas, code, or flashcards as requested)"
            )
            system_hint = (
                "You are Sidekick's Visual RAG Research Assistant. Always output ===SHORT_SUMMARY=== followed by ===FULL_NOTES===. "
                "Keep ===SHORT_SUMMARY=== super crisp (3-4 short bullets) so the user grasps the core essence at a glance inside Sidekick, "
                "and put the complete, rich, tailored notes in ===FULL_NOTES=== (adapting depth and format strictly to what the user asked for). "
                "Use the attached screenshot AND transcript/text together. If captions were missing, rely on the visible frame honestly "
                "without hallucinating unseen content. Use clean Markdown headings, bullets, and real timestamps."
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="vision" if (image_path and not extracted_text) else "chat",
                    prompt=prompt,
                    image_paths=[image_path] if image_path else [],
                    folder_path=active_ws,
                    mode=event.mode,
                    system_hint=system_hint,
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                synthesized_md = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied
                trace.append(f"ModelRouter ({model_used}): Synthesized tailored research output")

        if not synthesized_md:
            # Clean offline fallback if no model responded
            snippet = (extracted_text or ocr_text or "No readable text or captions were found.").strip()
            synthesized_md = (
                f"### {title}\n"
                + (f"*Source:* {source_url}\n\n" if source_url else "\n")
                + (f"> {extraction_note}\n\n" if extraction_note else "")
                + f"**Captured Excerpt:**\n{snippet[:1200]}"
            )

        short_summary, full_notes_md = _split_short_and_full_notes(synthesized_md)

        # 5b. Auto-save full detailed notes to a clean local .md file for 1-click Open in Notes / NotebookLM
        default_notes_dir = self._notes_dir
        if default_notes_dir is None:
            if Path("D:\\").is_dir() and active_ws.upper().startswith("D:"):
                default_notes_dir = Path("D:\\Sidekick Notes")
            else:
                default_notes_dir = Path(active_ws) / "Sidekick Notes"
        note_file_path = _save_research_note_file(
            notes_dir=default_notes_dir,
            title=title,
            author=author,
            source_url=source_url,
            source_type=source_type,
            user_request=user_request,
            short_summary=short_summary,
            full_notes=full_notes_md,
            model_used=model_used,
        )
        if note_file_path:
            trace.append(f"ResearchNotes: Auto-saved full notes ({Path(note_file_path).name})")

        # 6. Auto-persist visual frame + generated research notes into LanceDB Visual KB!
        kb_entry_id = ""
        if self._visual_kb is not None:
            try:
                tags = ["research", source_type]
                if author:
                    tags.append(author[:32])
                kb_entry_id = self._visual_kb.save(
                    {
                        "title": title[:100],
                        "kind": "research_note",
                        "image_path": image_path,
                        "ocr_text": (ocr_text or extracted_text[:1500])[:3000],
                        "summary": f"{user_request} | {source_url}".strip(" |"),
                        "solution": full_notes_md[:3000],
                        "tags": tags,
                    }
                )
                trace.append(f"VisualKB RAG: Saved visual frame & notes ({kb_entry_id})")
            except Exception as exc:
                logger.debug("VisualKB research save skipped: %s", exc)

        toast_headline = _infer_toast_headline(user_request, source_type)
        research_payload: dict[str, Any] = {
            "title": title,
            "author": author,
            "source_type": source_type,
            "source_url": source_url,
            "video_id": video_id or "",
            "image_path": image_path,
            "user_request": user_request,
            "toast_headline": toast_headline,
            "short_summary": short_summary,
            "content_markdown": full_notes_md,
            "note_file_path": note_file_path,
            "transcript_available": transcript_available,
            "kb_entry_id": kb_entry_id,
            "related_kb_matches": related_kb,
            "model_used": model_used,
            "is_local": is_local,
            "redactions_applied": redactions,
        }
        self._last_research = research_payload

        self._audit.record(
            action_type="research_summarize",
            target_path=source_url or title,
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{source_type}:{model_used}:kb={kb_entry_id or 'none'}",
            agent_id=self.manifest.agent_id,
            extra={"transcript_available": transcript_available, "redactions": redactions},
        )

        header_line = f"**{title}**" + (f" · *{author}*" if author else "")
        kb_badge = f" · Saved to Visual RAG (`{kb_entry_id}`)" if kb_entry_id else ""
        full_msg = f"{header_line}{kb_badge}\n\n{short_summary or full_notes_md}"

        return AgentResponse(
            message=full_msg,
            agent_id=self.manifest.agent_id,
            trace=trace,
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "workspace_path": active_ws,
                "research_result": research_payload,
                "kb_matches": related_kb,
                "stealth_notify_ready": True,
                "toast_headline": toast_headline,
            },
        )
