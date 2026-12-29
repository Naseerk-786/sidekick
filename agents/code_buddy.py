"""Part 3 Visual Code & Clipboard Buddy Agent implementing BaseAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.contracts import (
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    RiskTier,
)
from core.ports import BaseAgent, BaseMemoryStore, BaseModelRouter
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from watchers.clipboard_watcher import ClipboardSnipWatcher
from watchers.ipynb_reader import IpynbReader, NotebookContext
from watchers.screen_watcher import ScreenWatcher, detect_error_cues


class CodeBuddyAgent(BaseAgent):
    """Handles Snap & Help, Watch Mode diagnoses, .ipynb context, clipboard snips, and Visual KB RAG."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: AuditLogger,
        *,
        screen_watcher: ScreenWatcher,
        ipynb_reader: IpynbReader,
        visual_kb: BaseMemoryStore,
        clipboard_watcher: ClipboardSnipWatcher | None = None,
        model_router: BaseModelRouter | None = None,
        default_root: str = "D:\\",
    ) -> None:
        self._policy = policy
        self._audit = audit
        self._screen_watcher = screen_watcher
        self._ipynb_reader = ipynb_reader
        self._visual_kb = visual_kb
        self._clipboard_watcher = clipboard_watcher
        self._model_router = model_router
        self._default_root = default_root
        self._last_diagnosis: dict[str, Any] | None = None

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        """Attach or swap the Part 2 ModelRouter used for vision & Visual KB synthesis."""
        self._model_router = model_router

    @property
    def visual_kb(self) -> BaseMemoryStore:
        return self._visual_kb

    @property
    def screen_watcher(self) -> ScreenWatcher:
        return self._screen_watcher

    @property
    def clipboard_watcher(self) -> ClipboardSnipWatcher | None:
        return self._clipboard_watcher

    @property
    def last_diagnosis(self) -> dict[str, Any] | None:
        return dict(self._last_diagnosis) if self._last_diagnosis else None

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="code_buddy",
            name="Visual Code & Clipboard Buddy",
            description="Captures screen/IDE errors, parses active .ipynb notebooks, retrieves Visual KB history, and drafts Antigravity prompts.",
            intents=[
                "snap_help",
                "visual_kb_search",
                "visual_kb_save",
                "visual_explain_image",
                "ipynb_inspect",
                "clipboard_snip",
                "watch_mode_toggle",
            ],
            required_permissions=["screen_capture_opt_in", "ipynb_read_allowlisted", "visual_kb_rw"],
            max_risk_tier=RiskTier.TIER_0_READ_ONLY,
        )

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "snap_help")
        active_ws = str(ctx.get("target_path") or event.workspace_path or self._default_root)

        if intent == "snap_help":
            return self._handle_snap_help(event, active_ws)
        if intent == "clipboard_snip":
            return self._handle_clipboard_snip(event, active_ws)
        if intent == "visual_explain_image":
            return self._handle_explain_image(event, active_ws, ctx.get("image_path"))
        if intent == "visual_kb_search":
            return self._handle_kb_search(event, str(ctx.get("query") or event.text), active_ws)
        if intent == "visual_kb_save":
            return self._handle_kb_save(event, ctx)
        if intent == "ipynb_inspect":
            return self._handle_ipynb_inspect(event, active_ws, ctx.get("notebook_path"))
        if intent == "watch_mode_toggle":
            return self._handle_watch_toggle(bool(ctx.get("enabled", True)))

        return AgentResponse(
            message=f"CodeBuddyAgent does not recognize intent `{intent}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"CodeBuddyAgent: Unknown intent {intent}"],
            ok=False,
        )

    def _build_antigravity_prompt(
        self,
        *,
        workspace: str,
        window_title: str,
        diagnosis: str,
        error_cues: list[str],
        ocr_text: str,
        nb_ctx: NotebookContext | None,
        kb_matches: list[dict[str, Any]],
        user_question: str,
    ) -> str:
        sections: list[str] = [
            f"Workspace: {workspace}",
        ]
        if window_title:
            sections.append(f"Active Window: {window_title}")
        if error_cues:
            sections.append(f"Detected Error Cues: {', '.join(error_cues)}")
        if user_question and user_question.strip():
            sections.append(f"User Request: {user_question.strip()}")
        if nb_ctx is not None:
            sections.append(f"Notebook: {nb_ctx.notebook_path}")
            if nb_ctx.latest_error_summary:
                sections.append(f"Notebook Error: {nb_ctx.latest_error_summary}")
            if nb_ctx.latest_traceback:
                sections.append("Traceback:\n" + nb_ctx.latest_traceback[:1000])
            elif nb_ctx.recent_cells:
                last_cell = nb_ctx.recent_cells[-1]
                sections.append("Latest Cell:\n" + last_cell.source_preview[:600])
        elif ocr_text:
            sections.append("Screen OCR Excerpt:\n" + ocr_text[:700])

        if kb_matches and kb_matches[0].get("score", 0.0) >= 0.35 and kb_matches[0].get("solution"):
            top_kb = kb_matches[0]
            sections.append(
                f"Previously Verified Fix (Visual KB `{top_kb['entry_id']}`, {int(top_kb['score'] * 100)}% match):\n"
                f"{top_kb['solution'][:500]}"
            )

        sections.append("Sidekick Diagnosis:\n" + diagnosis[:900])
        sections.append(
            "Task for Antigravity IDE: Inspect the relevant file(s) in this workspace, explain the root cause briefly, "
            "apply a minimal clean fix, and run tests to verify."
        )
        return "\n\n".join(sections)

    def _handle_snap_help(self, event: AgentEvent, active_ws: str) -> AgentResponse:
        trace: list[str] = ["CodeBuddyAgent: Snap & Help invoked"]

        # 1. Resolve screenshot frame (existing buffered/attached frame or fresh capture)
        frame_path = ""
        window_title = str(event.metadata.get("window_title") or "")
        ocr_text = str(event.metadata.get("ocr_text") or "")
        error_cues = list(event.metadata.get("error_cues") or [])

        valid_frames = [f for f in event.frames if f and Path(f).is_file()]
        if valid_frames:
            frame_path = valid_frames[-1]
            trace.append(f"ScreenWatcher: Using frame {Path(frame_path).name}")
            if not ocr_text:
                ocr_text = self._screen_watcher.extract_ocr_text(frame_path)
            if not error_cues and ocr_text:
                error_cues = detect_error_cues(ocr_text)
        else:
            try:
                cap = self._screen_watcher.capture_frame(
                    target_hwnd=event.target_hwnd,
                    run_ocr=True,
                    push_to_bus=True,
                )
                frame_path = cap.image_path
                window_title = cap.window_title or window_title
                ocr_text = cap.ocr_text or ocr_text
                error_cues = cap.error_cues or error_cues
                trace.append(
                    f"ScreenWatcher: Captured {cap.width}x{cap.height} ({Path(frame_path).name})"
                )
            except Exception as exc:
                self._audit.record(
                    action_type="snap_help",
                    target_path=active_ws,
                    risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                    decision="auto_allowed",
                    outcome=f"capture_failed:{exc}",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Could not capture screen: {exc}",
                    agent_id=self.manifest.agent_id,
                    trace=[*trace, f"ScreenWatcher: Failed ({exc})"],
                    ok=False,
                )

        if error_cues:
            trace.append(f"RapidOCR: Detected {', '.join(error_cues[:4])}")

        # 2. Direct .ipynb context lookup inside workspace
        nb_ctx: NotebookContext | None = None
        nb_path = self._ipynb_reader.find_active_notebook([active_ws], window_title=window_title)
        if nb_path is not None:
            nb_ctx = self._ipynb_reader.read_notebook(nb_path)
            if nb_ctx is not None:
                trace.append(f"IpynbReader: Loaded {nb_ctx.notebook_name} ({nb_ctx.total_cells} cells)")

        # 3. Hybrid Visual KB similarity lookup (image + OCR/traceback/user text)
        kb_query_parts = [
            event.text.strip(),
            nb_ctx.latest_error_summary if nb_ctx else "",
            " ".join(error_cues),
            ocr_text[:400],
        ]
        kb_query = " ".join(p for p in kb_query_parts if p).strip()
        kb_matches = self._visual_kb.search(kb_query, image_path=frame_path, k=3)
        relevant_kb = [m for m in kb_matches if m.get("score", 0.0) >= 0.30]
        if relevant_kb:
            trace.append(
                f"VisualKB: {len(relevant_kb)} similar hit(s) (top {int(relevant_kb[0]['score'] * 100)}%)"
            )

        # 4. Vision LLM diagnosis routed strictly through ModelRouter (qwen2.5vl:3b local / Gemini cloud)
        vlm_context_bits: list[str] = [
            "Analyze the attached screenshot of the developer's workspace/IDE/plot.",
            "Give a concise root-cause diagnosis and 2-3 clear steps to fix it.",
        ]
        if event.text.strip():
            vlm_context_bits.append(f"User question: {event.text.strip()}")
        if window_title:
            vlm_context_bits.append(f"Active window: {window_title}")
        if error_cues:
            vlm_context_bits.append(f"Detected error cues: {', '.join(error_cues)}")
        if ocr_text:
            vlm_context_bits.append("OCR excerpt:\n" + ocr_text[:900])
        if nb_ctx is not None:
            vlm_context_bits.append(self._ipynb_reader.format_for_prompt(nb_ctx)[:1600])
        if relevant_kb:
            top = relevant_kb[0]
            vlm_context_bits.append(
                f"Similar past Visual KB solution ({int(top['score'] * 100)}% match): "
                f"{top.get('title', '')} — {top.get('solution') or top.get('summary', '')}"
            )

        model_used = "local-rules"
        is_local = True
        routing_reason = "part3_ocr_fallback"
        redactions = 0

        if self._model_router is not None:
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="vision",
                    prompt="\n\n".join(vlm_context_bits),
                    image_paths=[frame_path],
                    folder_path=active_ws,
                    mode=event.mode,
                    system_hint=(
                        "You are Sidekick's Visual Code Buddy. Diagnose code errors, tracebacks, "
                        "or ML plots concisely and accurately from the screenshot and notebook context."
                    ),
                )
            )
            diagnosis = m_resp.text.strip()
            model_used = m_resp.model_used
            is_local = m_resp.is_local
            routing_reason = m_resp.routing_reason
            redactions = m_resp.redactions_applied
            trace.append(f"ModelRouter (vision): {model_used} ({routing_reason})")
        else:
            fallback_bits = []
            if nb_ctx and nb_ctx.latest_error_summary:
                fallback_bits.append(f"Detected notebook error: `{nb_ctx.latest_error_summary}`.")
            elif error_cues:
                fallback_bits.append(f"Detected on-screen cues: `{', '.join(error_cues)}`.")
            else:
                fallback_bits.append(f"Captured screenshot `{Path(frame_path).name}`.")
            if relevant_kb:
                fallback_bits.append(
                    f"Similar saved fix: **{relevant_kb[0].get('title', 'Visual KB')}** — {relevant_kb[0].get('solution') or relevant_kb[0].get('summary', '')}"
                )
            diagnosis = " ".join(fallback_bits)

        antigravity_prompt = self._build_antigravity_prompt(
            workspace=active_ws,
            window_title=window_title,
            diagnosis=diagnosis,
            error_cues=error_cues,
            ocr_text=ocr_text,
            nb_ctx=nb_ctx,
            kb_matches=relevant_kb,
            user_question=event.text,
        )

        title_guess = (
            nb_ctx.latest_error_summary[:80]
            if (nb_ctx and nb_ctx.latest_error_summary)
            else (f"{error_cues[0]} in {window_title or 'IDE'}"[:80] if error_cues else f"Snap: {window_title or Path(frame_path).name}"[:80])
        )
        candidate_record = {
            "title": title_guess,
            "kind": "solved_error",
            "image_path": frame_path,
            "ocr_text": ocr_text[:2000],
            "summary": diagnosis[:1200],
            "solution": diagnosis[:1200],
            "notebook_path": nb_ctx.notebook_path if nb_ctx else "",
            "tags": list({*(c.lower() for c in error_cues), "snap", *(["jupyter"] if nb_ctx else [])}),
        }
        self._last_diagnosis = candidate_record

        msg_lines = ["**Visual Code Buddy Diagnosis:**", diagnosis]
        if nb_ctx is not None:
            err_suffix = f" · error: `{nb_ctx.latest_error_summary}`" if nb_ctx.latest_error_summary else ""
            msg_lines.append(f"\n**Notebook Context:** `{nb_ctx.notebook_name}`{err_suffix}")
        if relevant_kb:
            msg_lines.append("\n**Similar Visual KB Entries:**")
            for item in relevant_kb[:3]:
                sol_preview = (item.get("solution") or item.get("summary") or "").strip()[:140]
                msg_lines.append(
                    f"• `{item['entry_id']}` **{item.get('title', 'Entry')}** ({int(item['score'] * 100)}%) — {sol_preview}"
                )

        self._audit.record(
            action_type="snap_help",
            target_path=frame_path,
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{model_used}:{routing_reason}",
            agent_id=self.manifest.agent_id,
            extra={
                "error_cues": error_cues,
                "kb_hits": len(relevant_kb),
                "has_notebook": nb_ctx is not None,
                "redactions_applied": redactions,
            },
        )

        return AgentResponse(
            message="\n".join(msg_lines),
            agent_id=self.manifest.agent_id,
            trace=trace,
            prompt_card_text=antigravity_prompt,
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "frame_path": frame_path,
                "window_title": window_title,
                "error_cues": error_cues,
                "notebook_path": nb_ctx.notebook_path if nb_ctx else None,
                "kb_matches": relevant_kb,
                "visual_kb_candidate": candidate_record,
            },
        )

    def _handle_clipboard_snip(self, event: AgentEvent, active_ws: str) -> AgentResponse:
        snip_path = ""
        width = int(event.metadata.get("width") or 0)
        height = int(event.metadata.get("height") or 0)
        if event.frames and Path(event.frames[-1]).is_file():
            snip_path = event.frames[-1]
        elif self._clipboard_watcher is not None:
            info = self._clipboard_watcher.poll_once(emit=False)
            if info:
                snip_path = str(info["snip_path"])
                width = int(info.get("width", 0))
                height = int(info.get("height", 0))

        if not snip_path:
            return AgentResponse(
                message="No new image found on the clipboard right now. Copy a chart, diagram, or error snip (`Win+Shift+S`) and try again.",
                agent_id=self.manifest.agent_id,
                trace=["CodeBuddyAgent: Clipboard has no image"],
                ok=False,
            )

        ocr_text = self._screen_watcher.extract_ocr_text(snip_path)
        kb_matches = self._visual_kb.search(ocr_text, image_path=snip_path, k=2)
        relevant = [m for m in kb_matches if m.get("score", 0.0) >= 0.40]

        candidate = {
            "title": f"Clipboard Snip ({Path(snip_path).stem})",
            "kind": "clipboard_snip",
            "image_path": snip_path,
            "ocr_text": ocr_text[:2000],
            "summary": ocr_text[:300] or "Visual clipboard snip",
            "solution": "",
            "tags": ["clipboard", "snip"],
        }
        self._last_diagnosis = candidate

        dims_txt = f" ({width}×{height})" if width and height else ""
        msg = (
            f"Captured clipboard image snip `{Path(snip_path).name}`{dims_txt}.\n"
            "Choose **Explain This** to inspect it with your vision model, or **Save to Visual KB** for later conversational recall."
        )
        if relevant:
            msg += f"\n\n*Closest existing Visual KB entry:* **{relevant[0].get('title')}** ({int(relevant[0]['score'] * 100)}%)"

        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"ClipboardSnipWatcher: Saved {Path(snip_path).name}"],
            ok=True,
            metadata={
                "clipboard_snip": {
                    "image_path": snip_path,
                    "width": width,
                    "height": height,
                    "ocr_text": ocr_text[:500],
                    "candidate": candidate,
                },
                "visual_kb_candidate": candidate,
            },
        )

    def _handle_explain_image(
        self, event: AgentEvent, active_ws: str, explicit_image: str | None
    ) -> AgentResponse:
        img_path = str(explicit_image or "")
        if not img_path and event.frames:
            img_path = event.frames[-1]
        if not img_path and self._last_diagnosis:
            img_path = str(self._last_diagnosis.get("image_path") or "")
        if not img_path or not Path(img_path).is_file():
            return AgentResponse(
                message="No image snip is available to explain. Capture a screen snap (`Ctrl+Shift+E`) or copy an image snip first.",
                agent_id=self.manifest.agent_id,
                trace=["CodeBuddyAgent: Missing image for explanation"],
                ok=False,
            )

        ocr_text = self._screen_watcher.extract_ocr_text(img_path)
        kb_matches = self._visual_kb.search(ocr_text or event.text, image_path=img_path, k=2)
        relevant = [m for m in kb_matches if m.get("score", 0.0) >= 0.35]

        model_used = "local-rules"
        is_local = True
        routing_reason = "part3_ocr_fallback"
        redactions = 0

        if self._model_router is not None:
            prompt = (
                f"Explain this image/plot/screenshot clearly and concisely for a developer.\n"
                f"User focus: {event.text or 'Explain key takeaways, anomalies, or errors shown.'}\n"
                + (f"OCR text:\n{ocr_text[:900]}" if ocr_text else "")
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="vision",
                    prompt=prompt,
                    image_paths=[img_path],
                    folder_path=active_ws,
                    mode=event.mode,
                )
            )
            explanation = m_resp.text.strip()
            model_used = m_resp.model_used
            is_local = m_resp.is_local
            routing_reason = m_resp.routing_reason
            redactions = m_resp.redactions_applied
        else:
            explanation = ocr_text[:600] or f"Loaded image `{Path(img_path).name}` (connect ModelRouter for vision explanation)."

        candidate = {
            "title": f"Visual Note: {Path(img_path).stem}",
            "kind": "plot_note",
            "image_path": img_path,
            "ocr_text": ocr_text[:2000],
            "summary": explanation[:1200],
            "solution": explanation[:1200],
            "tags": ["explained", "visual"],
        }
        self._last_diagnosis = candidate

        return AgentResponse(
            message=f"**Visual Explanation (`{Path(img_path).name}`):**\n{explanation}",
            agent_id=self.manifest.agent_id,
            trace=[f"CodeBuddyAgent: Explained {Path(img_path).name} via {model_used}"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "frame_path": img_path,
                "kb_matches": relevant,
                "visual_kb_candidate": candidate,
            },
        )

    def _handle_kb_search(self, event: AgentEvent, query: str, active_ws: str) -> AgentResponse:
        clean_q = query.strip()
        hits = self._visual_kb.search(clean_q, k=5)
        total = self._visual_kb.count() if hasattr(self._visual_kb, "count") else len(hits)
        backend = getattr(self._visual_kb, "backend_name", "visual_kb")

        if not hits:
            return AgentResponse(
                message=(
                    f"Visual Knowledge Base (`{backend}`, `{total}` entries) has no saved entries yet.\n"
                    "Press **Snap** (`Ctrl+Shift+E`) or copy a screenshot snip and click **Save to Visual KB** to start building your visual memory."
                ),
                agent_id=self.manifest.agent_id,
                trace=[f"VisualKB ({backend}): 0 matches"],
                ok=True,
                metadata={"kb_matches": []},
            )

        lines = [
            f"**Visual Knowledge Base Matches ({len(hits)} of {total} saved · `{backend}`):**"
            if clean_q
            else f"**Recent Visual Knowledge Base Entries ({len(hits)} of {total} · `{backend}`):**"
        ]
        for item in hits:
            score_txt = f" ({int(item['score'] * 100)}%)" if clean_q else ""
            tags_txt = f" `{'` `'.join(item['tags'][:4])}`" if item.get("tags") else ""
            detail = (item.get("solution") or item.get("summary") or item.get("ocr_text") or "").strip()[:180]
            lines.append(
                f"• `{item['entry_id']}` **{item.get('title', 'Entry')}**{score_txt}{tags_txt}\n  {detail}"
            )

        model_used = "local-rules"
        is_local = True
        routing_reason = "visual_kb_retrieval"
        redactions = 0

        # Conversational RAG synthesis when user asks a natural question and ModelRouter is active
        if self._model_router is not None and clean_q and ("?" in clean_q or len(clean_q.split()) >= 4):
            kb_ctx = "\n\n".join(
                f"[{h['entry_id']}] {h.get('title', '')} ({h.get('kind', '')})\n"
                f"OCR: {h.get('ocr_text', '')[:300]}\nSummary: {h.get('summary', '')[:300]}\nSolution: {h.get('solution', '')[:400]}"
                for h in hits[:3]
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="chat",
                    prompt=(
                        f"Answer the user's question concisely using ONLY these Visual Knowledge Base records.\n"
                        f"Cite matching entry IDs.\n\nRecords:\n{kb_ctx}\n\nQuestion: {clean_q}"
                    ),
                    folder_path=active_ws,
                    mode=event.mode,
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                lines.insert(0, m_resp.text.strip() + "\n")
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"VisualKB ({backend}): Retrieved {len(hits)} entry/entries"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={"kb_matches": hits},
        )

    def _handle_kb_save(self, event: AgentEvent, ctx: dict[str, Any]) -> AgentResponse:
        base = dict(self._last_diagnosis or {})
        explicit_record = ctx.get("record")
        if isinstance(explicit_record, dict):
            base.update({k: v for k, v in explicit_record.items() if v is not None})

        note = str(ctx.get("solution") or ctx.get("note") or "").strip()
        if note:
            base["solution"] = note
            if not base.get("title"):
                base["title"] = note[:72]
            if not base.get("summary"):
                base["summary"] = note[:300]

        if not base.get("image_path") and not base.get("solution") and not base.get("summary"):
            return AgentResponse(
                message="Nothing to save yet. Run **Snap** (`Ctrl+Shift+E`), copy a visual snip, or provide a note via `/kb save <title or solution>`.",
                agent_id=self.manifest.agent_id,
                trace=["VisualKB: Nothing to save"],
                ok=False,
            )

        entry_id = self._visual_kb.save(base)
        self._audit.record(
            action_type="visual_kb_save",
            target_path=str(base.get("image_path") or entry_id),
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"saved:{entry_id}",
            agent_id=self.manifest.agent_id,
            extra={"kind": base.get("kind", "solved_error")},
        )
        return AgentResponse(
            message=(
                f"Saved to **Visual Knowledge Base** (`{entry_id}` · **{base.get('title', 'Visual Entry')}**).\n"
                f"You can recall it anytime via `/kb search <keywords>` or by asking naturally."
            ),
            agent_id=self.manifest.agent_id,
            trace=[f"VisualKB: Persisted entry {entry_id}"],
            ok=True,
            metadata={"saved_entry_id": entry_id},
        )

    def _handle_ipynb_inspect(
        self, event: AgentEvent, active_ws: str, explicit_nb: str | None
    ) -> AgentResponse:
        nb_path: Path | None
        if explicit_nb:
            nb_path = Path(explicit_nb)
        else:
            nb_path = self._ipynb_reader.find_active_notebook([active_ws])

        if nb_path is None or not nb_path.is_file():
            return AgentResponse(
                message=f"No `.ipynb` Jupyter notebook found inside `{active_ws}` (depth <= 3).",
                agent_id=self.manifest.agent_id,
                trace=["IpynbReader: No notebook found"],
                ok=False,
            )

        nb_ctx = self._ipynb_reader.read_notebook(nb_path)
        if nb_ctx is None:
            return AgentResponse(
                message=f"Could not read or validate notebook `{nb_path}` (check allowlist or JSON format).",
                agent_id=self.manifest.agent_id,
                trace=["IpynbReader: Failed to parse notebook"],
                ok=False,
            )

        lines = [
            f"**Jupyter Notebook:** `{nb_ctx.notebook_path}` ({nb_ctx.total_cells} cells)",
        ]
        if nb_ctx.latest_error_summary:
            lines.append(f"**Latest Error:** `{nb_ctx.latest_error_summary}`")
        if nb_ctx.latest_traceback:
            lines.append("```text\n" + nb_ctx.latest_traceback[:1000] + "\n```")
        if nb_ctx.recent_cells:
            lines.append(f"**Recent Code Cells ({len(nb_ctx.recent_cells)}):**")
            for cell in nb_ctx.recent_cells[-3:]:
                tag = f"In [{cell.execution_count}]" if cell.execution_count is not None else f"Cell #{cell.cell_index}"
                first_line = cell.source_preview.splitlines()[0] if cell.source_preview else "(empty)"
                lines.append(f"• `{tag}` — `{first_line[:90]}`")

        prompt_card = (
            self._build_antigravity_prompt(
                workspace=active_ws,
                window_title=nb_ctx.notebook_name,
                diagnosis=f"Fix `{nb_ctx.latest_error_summary}` in `{nb_ctx.notebook_name}`.",
                error_cues=detect_error_cues(nb_ctx.latest_traceback),
                ocr_text="",
                nb_ctx=nb_ctx,
                kb_matches=[],
                user_question=event.text,
            )
            if nb_ctx.latest_error_summary
            else None
        )

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"IpynbReader: Parsed {nb_ctx.notebook_name}"],
            prompt_card_text=prompt_card,
            ok=True,
            metadata={"notebook_path": nb_ctx.notebook_path},
        )

    def _handle_watch_toggle(self, enabled: bool) -> AgentResponse:
        self._screen_watcher.set_watching(enabled)
        state = "ON" if enabled else "OFF"
        return AgentResponse(
            message=(
                f"**Watch Mode** is now **{state}**."
                + (
                    " Monitoring active IDE/notebook windows on screen changes via CPU OCR."
                    if enabled
                    else " Background screen watching paused (0 CPU)."
                )
            ),
            agent_id=self.manifest.agent_id,
            trace=[f"ScreenWatcher: Watch Mode -> {state}"],
            ok=True,
            metadata={"watch_mode": enabled},
        )
