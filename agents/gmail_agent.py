"""Read-only Gmail specialist agent implementing BaseAgent behind ModelRouter & PolicyEngine."""

from __future__ import annotations

from typing import Any

from core.contracts import (
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    RiskTier,
)
from core.ports import BaseAgent, BaseModelRouter
from integrations.gmail_service import (
    GmailCredentialsError,
    GmailEmailDetail,
    GmailEmailSummary,
    GmailNotConnectedError,
    GmailService,
    GmailServiceError,
)
from security.audit_log import AuditLogger


class GmailAgent(BaseAgent):
    """Handles read-only Gmail OAuth connect/test/disconnect, inbox search/read, and AI summaries."""

    def __init__(
        self,
        audit: AuditLogger,
        *,
        gmail_service: GmailService,
        model_router: BaseModelRouter | None = None,
        max_results_default: int = 10,
    ) -> None:
        self._audit = audit
        self._gmail = gmail_service
        self._model_router = model_router
        self._max_results_default = max(1, min(25, int(max_results_default)))
        self._last_messages: list[GmailEmailSummary] = []

    @property
    def gmail_service(self) -> GmailService:
        return self._gmail

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        """Attach or swap the Part 2 ModelRouter orchestrator used for email summarization."""
        self._model_router = model_router

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="gmail",
            name="Gmail Read-Only Agent",
            description="Authorizes via Desktop OAuth (gmail.readonly), verifies labels, lists/searches/reads emails, and summarizes via ModelRouter.",
            intents=[
                "gmail_status",
                "gmail_connect",
                "gmail_test",
                "gmail_disconnect",
                "gmail_list",
                "gmail_latest",
                "gmail_search",
                "gmail_read",
                "gmail_summarize",
            ],
            required_permissions=["gmail_readonly_oauth", "windows_credential_manager"],
            max_risk_tier=RiskTier.TIER_0_READ_ONLY,
        )

    def _resolve_message_id(self, raw_ref: str) -> str:
        ref = raw_ref.strip()
        if ref.isdigit():
            idx = int(ref) - 1
            if 0 <= idx < len(self._last_messages):
                return self._last_messages[idx].message_id
        return ref

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "gmail_status")

        try:
            if intent == "gmail_status":
                return self._handle_status()
            if intent == "gmail_connect":
                return self._handle_connect()
            if intent == "gmail_test":
                return self._handle_test()
            if intent == "gmail_disconnect":
                return self._handle_disconnect()
            if intent == "gmail_list":
                max_res = int(ctx.get("max_results") or self._max_results_default)
                return self._handle_list(max_results=max_res, query="")
            if intent == "gmail_latest":
                max_res = int(ctx.get("max_results") or 5)
                return self._handle_latest(max_results=max_res)
            if intent == "gmail_search":
                q = str(ctx.get("query") or "").strip()
                if not q:
                    return AgentResponse(
                        message="Specify a search query, e.g. `/gmail search from:prof` or `search emails for invoice`.",
                        agent_id=self.manifest.agent_id,
                        trace=["GmailAgent: Missing search query"],
                        ok=False,
                    )
                max_res = int(ctx.get("max_results") or self._max_results_default)
                return self._handle_list(max_results=max_res, query=q)
            if intent == "gmail_read":
                ref = str(ctx.get("message_id") or "").strip()
                if not ref:
                    if self._last_messages:
                        ref = self._last_messages[0].message_id
                    else:
                        return AgentResponse(
                            message="Specify an email number or message ID (e.g. `/gmail read 1` after listing emails).",
                            agent_id=self.manifest.agent_id,
                            trace=["GmailAgent: Missing message ID"],
                            ok=False,
                        )
                return self._handle_read(self._resolve_message_id(ref))
            if intent == "gmail_summarize":
                return self._handle_summarize(
                    event,
                    target=str(ctx.get("target") or "").strip(),
                )
        except (GmailCredentialsError, GmailNotConnectedError, GmailServiceError) as exc:
            st = self._gmail.get_status()
            self._audit.record(
                action_type=intent,
                target_path="gmail:readonly",
                risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                decision="failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=str(exc),
                agent_id=self.manifest.agent_id,
                trace=[f"GmailAgent: {type(exc).__name__}"],
                ok=False,
                metadata={"gmail_connected": st.connected, "gmail_status": st.model_dump()},
            )
        except Exception as exc:
            safe = self._gmail._sanitize_text(str(exc))
            self._audit.record(
                action_type=intent,
                target_path="gmail:readonly",
                risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                decision="failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Gmail operation `{intent}` failed: {safe}",
                agent_id=self.manifest.agent_id,
                trace=[f"GmailAgent: Unexpected error ({type(exc).__name__})"],
                ok=False,
                metadata={"gmail_connected": self._gmail.has_stored_token()},
            )

        return AgentResponse(
            message=f"GmailAgent does not recognize intent `{intent}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"GmailAgent: Unknown intent {intent}"],
            ok=False,
        )

    def _handle_status(self) -> AgentResponse:
        st = self._gmail.get_status()
        state_lbl = "Connected" if st.connected else "Not connected"
        creds_lbl = "Found" if st.credentials_present else "Missing"
        msg = (
            f"**Gmail Status:** `{state_lbl}` (scope: `{st.scope}`)\n"
            f"• **Desktop Credentials JSON:** `{creds_lbl}` (`{st.credentials_path}`)\n"
            f"• **Windows Credential Manager Token:** `{'Stored' if st.has_refresh_token else 'None'}`\n"
            "• Click **Connect Gmail** to authorize in your browser, **Test Connection** to fetch labels, or run `/gmail list`."
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GmailAgent: Status ({state_lbl})"],
            ok=True,
            metadata={"gmail_connected": st.connected, "gmail_status": st.model_dump()},
        )

    def _handle_connect(self) -> AgentResponse:
        st = self._gmail.connect()
        self._audit.record(
            action_type="gmail_connect",
            target_path="gmail:oauth_readonly",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="user_authorized",
            outcome="connected",
            agent_id=self.manifest.agent_id,
            extra={"scope": st.scope, "has_refresh_token": st.has_refresh_token},
        )
        return AgentResponse(
            message=(
                "**Gmail Connected!** Read-only refresh token stored securely in Windows Credential Manager.\n"
                "Click **Test Connection** to verify labels, or run `/gmail list` / `/gmail summarize`."
            ),
            agent_id=self.manifest.agent_id,
            trace=["GmailAgent: Desktop OAuth authorized", "Windows Credential Manager: Refresh token stored"],
            ok=True,
            metadata={"gmail_connected": True, "gmail_status": st.model_dump()},
        )

    def _handle_test(self) -> AgentResponse:
        res = self._gmail.test_connection()
        labels = res.get("labels") or []
        label_preview = ", ".join(f"`{lbl}`" for lbl in labels[:12]) or "none"
        refresh_note = " *(access token automatically refreshed)*" if res.get("token_refreshed") else ""
        self._audit.record(
            action_type="gmail_test",
            target_path="gmail:labels",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"ok:{res['label_count']}_labels",
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=(
                f"**Gmail Connection Verified!** Retrieved `{res['label_count']}` Gmail label(s){refresh_note}.\n"
                f"• **Sample Labels:** {label_preview}\n"
                f"• **Scope:** `{res['scope']}`"
            ),
            agent_id=self.manifest.agent_id,
            trace=[
                "GmailAgent: Loaded token from Windows Credential Manager",
                f"Gmail API: labels.list OK ({res['label_count']} labels)",
            ],
            ok=True,
            metadata={"gmail_connected": True, "gmail_test": res},
        )

    def _handle_disconnect(self) -> AgentResponse:
        removed = self._gmail.disconnect()
        self._last_messages.clear()
        self._audit.record(
            action_type="gmail_disconnect",
            target_path="gmail:oauth_readonly",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="removed" if removed else "already_disconnected",
            agent_id=self.manifest.agent_id,
        )
        msg = (
            "Disconnected Gmail and removed stored OAuth tokens from Windows Credential Manager."
            if removed
            else "Gmail was already disconnected (no stored tokens found in Windows Credential Manager)."
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=["GmailAgent: Disconnected & cleared Credential Manager token"],
            ok=True,
            metadata={"gmail_connected": False},
        )

    def _handle_list(self, *, max_results: int, query: str) -> AgentResponse:
        emails, refreshed = self._gmail.list_recent_emails(max_results=max_results, query=query)
        self._last_messages = list(emails)
        action_name = "gmail_search" if query else "gmail_list"
        self._audit.record(
            action_type=action_name,
            target_path="gmail:messages",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{len(emails)}_messages",
            agent_id=self.manifest.agent_id,
        )

        if not emails:
            note = f" matching `{query}`" if query else ""
            return AgentResponse(
                message=f"No Gmail messages found{note}.",
                agent_id=self.manifest.agent_id,
                trace=[f"Gmail API: 0 messages{note}"],
                ok=True,
                metadata={"gmail_connected": True, "gmail_messages": []},
            )

        heading = (
            f"**Gmail Search Results (`{query}` · {len(emails)} shown):**"
            if query
            else f"**Recent Gmail Messages ({len(emails)} shown):**"
        )
        lines = [heading]
        for idx, em in enumerate(emails, start=1):
            lines.append(f"{idx}. **{em.subject}** — {em.sender} *({em.date or 'unknown date'})*")
        lines.append("\nUse **Read** / `/gmail read 1` or **Summarize** / `/gmail summarize 1`.")

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[
                f"Gmail API: Fetched {len(emails)} message(s)"
                + (" (token refreshed)" if refreshed else "")
            ],
            ok=True,
            metadata={
                "gmail_connected": True,
                "gmail_query": query,
                "gmail_messages": [m.model_dump() for m in emails],
            },
        )

    def _handle_latest(self, *, max_results: int = 5) -> AgentResponse:
        """Fetch recent Gmail messages AND hydrate the newest email so Sidekick reads it immediately."""
        emails, refreshed = self._gmail.list_recent_emails(max_results=max(1, min(10, max_results)), query="")
        self._last_messages = list(emails)
        self._audit.record(
            action_type="gmail_latest",
            target_path="gmail:messages:latest",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{len(emails)}_messages",
            agent_id=self.manifest.agent_id,
        )
        if not emails:
            return AgentResponse(
                message="Your connected Gmail inbox currently has no recent messages.",
                agent_id=self.manifest.agent_id,
                trace=["Gmail API: 0 recent messages"],
                ok=True,
                metadata={"gmail_connected": True, "gmail_messages": []},
            )

        newest = emails[0]
        detail: GmailEmailDetail | None = None
        try:
            detail, _ = self._gmail.read_email(newest.message_id)
        except Exception:
            detail = None

        raw_preview = ((detail.body_text if detail else newest.snippet) or newest.snippet or "").strip()
        # Strip zero-width invisible HTML email preheader spacer chars (U+034F, U+2007, U+FEFF, U+200B..U+200D)
        import re as _re

        body_preview = _re.sub(r"[\u034f\u200b-\u200f\u2007\ufeff\u00ad]+", " ", raw_preview)
        body_preview = _re.sub(r"[ \t]{2,}", " ", body_preview).strip()
        if len(body_preview) > 700:
            body_preview = body_preview[:697].rsplit(" ", 1)[0] + "..."

        lines = [
            f"**Latest Gmail Message:** **{newest.subject}**",
            f"• **From:** {newest.sender}",
            f"• **Date:** {newest.date or 'recent'}",
        ]
        if body_preview:
            lines.append(f"\n{body_preview}")

        if len(emails) > 1:
            lines.append(f"\n**Also Recent ({len(emails) - 1} more):**")
            for idx, em in enumerate(emails[1:5], start=2):
                lines.append(f"{idx}. **{em.subject}** — {em.sender} *({em.date or 'recent'})*")

        meta: dict[str, Any] = {
            "gmail_connected": True,
            "gmail_query": "",
            "gmail_messages": [m.model_dump() for m in emails],
        }
        if detail is not None:
            meta["gmail_message"] = detail.model_dump()

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[
                f"Gmail API: Loaded latest email + {len(emails)} recent message(s)"
                + (" (token refreshed)" if refreshed else "")
            ],
            ok=True,
            metadata=meta,
        )

    def _handle_read(self, message_id: str) -> AgentResponse:
        detail, refreshed = self._gmail.read_email(message_id)
        self._audit.record(
            action_type="gmail_read",
            target_path=f"gmail:message:{detail.message_id}",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="ok",
            agent_id=self.manifest.agent_id,
        )
        preview = detail.body_text[:1200] + ("..." if len(detail.body_text) > 1200 else "")
        msg = (
            f"**{detail.subject}**\n"
            f"• **From:** {detail.sender}\n"
            f"• **Date:** {detail.date or 'unknown'}\n\n"
            f"{preview}"
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"Gmail API: Read message {detail.message_id}" + (" (token refreshed)" if refreshed else "")],
            ok=True,
            metadata={
                "gmail_connected": True,
                "gmail_message": detail.model_dump(),
            },
        )

    def _handle_summarize(self, event: AgentEvent, *, target: str) -> AgentResponse:
        details: list[GmailEmailDetail] = []
        summaries: list[GmailEmailSummary] = []

        if target:
            if target.isdigit() and not self._last_messages:
                recent, _ = self._gmail.list_recent_emails(max_results=max(self._max_results_default, int(target)))
                self._last_messages = list(recent)
            resolved_id = self._resolve_message_id(target)
            if resolved_id != target or self._looks_like_msg_id(target):
                detail, _ = self._gmail.read_email(resolved_id)
                details.append(detail)
            else:
                summaries, _ = self._gmail.search_emails(target, max_results=5)
                if summaries:
                    self._last_messages = list(summaries)
        else:
            if self._last_messages:
                summaries = list(self._last_messages[:5])
            else:
                summaries, _ = self._gmail.list_recent_emails(max_results=5)
                self._last_messages = list(summaries)

        # Hydrate full body when summarizing a single message or top search results cleanly
        if not details and summaries:
            for item in summaries[:5]:
                try:
                    d, _ = self._gmail.read_email(item.message_id)
                    details.append(d)
                except Exception:
                    details.append(
                        GmailEmailDetail(
                            **item.model_dump(),
                            body_text=item.snippet,
                        )
                    )

        if not details:
            return AgentResponse(
                message="No emails available to summarize yet. Try `/gmail list` or specify an email ID/query.",
                agent_id=self.manifest.agent_id,
                trace=["GmailAgent: 0 emails to summarize"],
                ok=True,
                metadata={"gmail_connected": True},
            )

        context_blocks: list[str] = []
        for idx, d in enumerate(details, start=1):
            context_blocks.append(
                f"[Email {idx}]\nFrom: {d.sender}\nSubject: {d.subject}\nDate: {d.date}\n"
                f"Content:\n{(d.body_text or d.snippet)[:1200]}"
            )
        combined = "\n\n---\n\n".join(context_blocks)

        model_used = "local-rules"
        is_local = True
        routing_reason = "gmail_extractive_fallback"
        redactions = 0

        if self._model_router is not None:
            prompt = (
                f"Summarize {'this email' if len(details) == 1 else f'these {len(details)} emails'} concisely with:\n"
                "1) Key takeaway(s)\n2) Action items or deadlines (if any)\n\n"
                + combined
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=prompt,
                    mode=event.mode,
                    system_hint="You are Sidekick's Gmail Summarizer. Be crisp, structured, and accurate. Do not invent facts.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                summary_text = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied
            else:
                summary_text = self._extractive_fallback(details)
        else:
            summary_text = self._extractive_fallback(details)

        self._audit.record(
            action_type="gmail_summarize",
            target_path=f"gmail:{len(details)}_messages",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{model_used}:{routing_reason}",
            agent_id=self.manifest.agent_id,
            extra={"redactions_applied": redactions},
        )

        header = (
            f"**AI Email Summary ({details[0].subject}):**"
            if len(details) == 1
            else f"**AI Summary of {len(details)} Email(s):**"
        )
        return AgentResponse(
            message=f"{header}\n\n{summary_text}",
            agent_id=self.manifest.agent_id,
            trace=[
                f"GmailAgent: Loaded {len(details)} email(s) (read-only)",
                f"ModelRouter (digest): {model_used} ({routing_reason})",
            ],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "gmail_connected": True,
                "gmail_summarized_ids": [d.message_id for d in details],
            },
        )

    @staticmethod
    def _looks_like_msg_id(token: str) -> bool:
        return bool(len(token) >= 12 and " " not in token and all(c.isalnum() or c in "_-" for c in token))

    @staticmethod
    def _extractive_fallback(details: list[GmailEmailDetail]) -> str:
        lines = []
        for idx, d in enumerate(details, start=1):
            snippet = (d.body_text or d.snippet or "").replace("\n", " ").strip()[:180]
            lines.append(f"{idx}. **{d.subject}** ({d.sender}): {snippet}")
        return "\n".join(lines)
