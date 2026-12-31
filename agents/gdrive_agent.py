"""Google Drive agent implementing BaseAgent behind ModelRouter, PolicyEngine & HITL gates."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any

from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    RiskTier,
)
from core.ports import BaseAgent, BaseModelRouter
from integrations.gdrive_service import (
    GDriveCredentialsError,
    GDriveFileItem,
    GDriveNotConnectedError,
    GDriveService,
    GDriveServiceError,
)
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _human_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "Google Doc/Folder"
    val = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{int(val)} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{size_bytes} B"


class GDriveAgent(BaseAgent):
    """Handles Google Drive Desktop OAuth, read/search/download/summarize, upload/create/edit/organize, and sharing."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: AuditLogger,
        *,
        gdrive_service: GDriveService,
        model_router: BaseModelRouter | None = None,
        pc_search: Any | None = None,
        max_results_default: int = 15,
    ) -> None:
        self._policy = policy
        self._audit = audit
        self._drive = gdrive_service
        self._model_router = model_router
        self._pc_search = pc_search
        self._max_results_default = max(1, min(50, int(max_results_default)))
        self._last_files: list[GDriveFileItem] = []

    @property
    def gdrive_service(self) -> GDriveService:
        return self._drive

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        self._model_router = model_router

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="gdrive",
            name="Google Drive Agent",
            description="Reads, searches, downloads, uploads, creates, edits, organizes, and approval-safely shares Google Drive files.",
            intents=[
                "gdrive_status",
                "gdrive_connect",
                "gdrive_test",
                "gdrive_disconnect",
                "gdrive_list",
                "gdrive_search",
                "gdrive_read",
                "gdrive_summarize",
                "gdrive_download",
                "gdrive_permissions",
                "gdrive_open_web",
                "gdrive_mkdir",
                "gdrive_create_file",
                "gdrive_upload",
                "gdrive_edit_file",
                "gdrive_rename",
                "gdrive_move",
                "gdrive_share",
                "gdrive_unshare",
                "gdrive_trash",
            ],
            required_permissions=["gdrive_oauth", "windows_credential_manager"],
            max_risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )

    def _resolve_item(self, raw_ref: str, *, folders_only: bool = False) -> GDriveFileItem | None:
        ref = (raw_ref or "").strip().strip("\"'")
        if not ref:
            return self._last_files[0] if self._last_files else None
        if ref.lstrip("#").isdigit():
            idx = int(ref.lstrip("#")) - 1
            if 0 <= idx < len(self._last_files):
                cand = self._last_files[idx]
                if not folders_only or cand.is_folder:
                    return cand
        # Check cached list by case-insensitive exact or partial match before API lookup
        low = ref.lower()
        for it in self._last_files:
            if folders_only and not it.is_folder:
                continue
            if it.name.lower() == low:
                return it
        for it in self._last_files:
            if folders_only and not it.is_folder:
                continue
            if low in it.name.lower():
                return it
        return self._drive.resolve_file_or_folder(ref, folders_only=folders_only)

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "gdrive_status")

        try:
            if intent == "gdrive_status":
                return self._handle_status()
            if intent == "gdrive_connect":
                return self._handle_connect()
            if intent == "gdrive_test":
                return self._handle_test()
            if intent == "gdrive_disconnect":
                return self._handle_disconnect()
            if intent in {"gdrive_list", "gdrive_search"}:
                q = str(ctx.get("query") or "").strip()
                folder_ref = str(ctx.get("folder") or "").strip()
                folder_id: str | None = None
                if folder_ref:
                    f_item = self._resolve_item(folder_ref, folders_only=True)
                    if f_item is None:
                        return AgentResponse(
                            message=f"Could not find Google Drive folder `{folder_ref}`.",
                            agent_id=self.manifest.agent_id,
                            trace=["GDriveAgent: Folder not found"],
                            ok=False,
                        )
                    folder_id = f_item.file_id
                max_res = int(ctx.get("max_results") or self._max_results_default)
                return self._handle_list(query=q, folder_id=folder_id, max_results=max_res)
            if intent == "gdrive_read":
                return self._handle_read(str(ctx.get("target") or "").strip())
            if intent == "gdrive_summarize":
                return self._handle_summarize(event, str(ctx.get("target") or "").strip())
            if intent == "gdrive_download":
                return self._handle_download(
                    str(ctx.get("target") or "").strip(),
                    dest_dir=str(ctx.get("dest_dir") or "").strip(),
                )
            if intent == "gdrive_permissions":
                return self._handle_permissions(str(ctx.get("target") or "").strip())
            if intent == "gdrive_open_web":
                return self._handle_open_web(str(ctx.get("target") or "").strip())
            if intent == "gdrive_mkdir":
                return self._propose_mkdir(
                    name=str(ctx.get("name") or "").strip(),
                    parent_ref=str(ctx.get("parent") or "").strip(),
                )
            if intent == "gdrive_create_file":
                return self._propose_create_file(
                    name=str(ctx.get("name") or "").strip(),
                    content=str(ctx.get("content") or ""),
                    parent_ref=str(ctx.get("parent") or "").strip(),
                    as_google_doc=bool(ctx.get("as_google_doc", False)),
                )
            if intent == "gdrive_upload":
                return self._propose_upload(
                    local_path=str(ctx.get("local_path") or "").strip(),
                    parent_ref=str(ctx.get("parent") or "").strip(),
                    raw_query=str(ctx.get("raw_query") or "").strip(),
                )
            if intent == "gdrive_edit_file":
                return self._propose_edit_file(
                    target_ref=str(ctx.get("target") or "").strip(),
                    content=str(ctx.get("content") or ""),
                    append=bool(ctx.get("append", False)),
                )
            if intent == "gdrive_rename":
                return self._propose_rename(
                    target_ref=str(ctx.get("target") or "").strip(),
                    new_name=str(ctx.get("new_name") or "").strip(),
                )
            if intent == "gdrive_move":
                return self._propose_move(
                    target_ref=str(ctx.get("target") or "").strip(),
                    dest_folder=str(ctx.get("dest_folder") or "").strip(),
                )
            if intent == "gdrive_share":
                return self._propose_share(
                    target_ref=str(ctx.get("target") or "").strip(),
                    email=str(ctx.get("email") or "").strip(),
                    role=str(ctx.get("role") or "reader").strip(),
                    anyone_with_link=bool(ctx.get("anyone_with_link", False)),
                )
            if intent == "gdrive_unshare":
                return self._propose_unshare(
                    target_ref=str(ctx.get("target") or "").strip(),
                    who=str(ctx.get("email") or "").strip(),
                )
            if intent == "gdrive_trash":
                return self._propose_trash(str(ctx.get("target") or "").strip())

        except (GDriveCredentialsError, GDriveNotConnectedError, GDriveServiceError) as exc:
            st = self._drive.get_status()
            self._audit.record(
                action_type=intent,
                target_path="gdrive",
                risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                decision="failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=str(exc),
                agent_id=self.manifest.agent_id,
                trace=[f"GDriveAgent: {type(exc).__name__}"],
                ok=False,
                metadata={"gdrive_connected": st.connected, "gdrive_status": st.model_dump()},
            )
        except Exception as exc:
            safe = self._drive._sanitize_text(str(exc))
            self._audit.record(
                action_type=intent,
                target_path="gdrive",
                risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                decision="failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Google Drive `{intent}` failed: {safe}",
                agent_id=self.manifest.agent_id,
                trace=[f"GDriveAgent: Unexpected error ({type(exc).__name__})"],
                ok=False,
                metadata={"gdrive_connected": self._drive.has_stored_token()},
            )

        return AgentResponse(
            message=f"GDriveAgent does not recognize intent `{intent}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"GDriveAgent: Unknown intent {intent}"],
            ok=False,
        )

    def _handle_status(self) -> AgentResponse:
        st = self._drive.get_status()
        state_lbl = "Connected" if st.connected else "Not connected"
        creds_lbl = "Found" if st.credentials_present else "Missing"
        msg = (
            f"**Google Drive Status:** `{state_lbl}` (scope: `{st.scope}`)\n"
            f"• **Desktop Credentials JSON:** `{creds_lbl}` (`{st.credentials_path}`)\n"
            f"• **Windows Credential Manager Token:** `{'Stored' if st.has_refresh_token else 'None'}`\n"
            "• Click **Connect Drive** or run `/drive connect` to authorize in your browser, `/drive test` to verify, or `/drive ls`."
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GDriveAgent: Status ({state_lbl})"],
            ok=True,
            metadata={"gdrive_connected": st.connected, "gdrive_status": st.model_dump()},
        )

    def _handle_connect(self) -> AgentResponse:
        st = self._drive.connect()
        self._audit.record(
            action_type="gdrive_connect",
            target_path="gdrive:oauth",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="user_authorized",
            outcome="connected",
            agent_id=self.manifest.agent_id,
            extra={"scope": st.scope, "has_refresh_token": st.has_refresh_token},
        )
        return AgentResponse(
            message=(
                "**Google Drive Connected!** Refresh token saved securely in Windows Credential Manager.\n"
                "Try `/drive ls`, `list my google drive files`, `upload D:\\notes.md to google drive`, or `/drive test`."
            ),
            agent_id=self.manifest.agent_id,
            trace=["GDriveAgent: Desktop OAuth authorized", "Windows Credential Manager: Token stored"],
            ok=True,
            metadata={"gdrive_connected": True, "gdrive_status": st.model_dump()},
        )

    def _handle_test(self) -> AgentResponse:
        res = self._drive.test_connection()
        refresh_note = " *(access token automatically refreshed)*" if res.get("token_refreshed") else ""
        self._audit.record(
            action_type="gdrive_test",
            target_path="gdrive:about",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="ok",
            agent_id=self.manifest.agent_id,
        )
        quota_txt = (
            f"{res['used_gb']} GB / {res['limit_gb']} GB used"
            if res.get("limit_gb")
            else f"{res.get('used_gb', 0.0)} GB used"
        )
        return AgentResponse(
            message=(
                f"**Google Drive Connection Verified!**{refresh_note}\n"
                f"• **Account:** {res.get('display_name') or 'Authorized'} (`{res.get('user_email') or 'Drive'}`)\n"
                f"• **Storage:** `{quota_txt}` · **Scope:** `{res['scope']}`"
            ),
            agent_id=self.manifest.agent_id,
            trace=["GDriveAgent: Verified Google Drive API v3 access"],
            ok=True,
            metadata={"gdrive_connected": True, "gdrive_test": res},
        )

    def _handle_disconnect(self) -> AgentResponse:
        removed = self._drive.disconnect()
        self._last_files.clear()
        self._audit.record(
            action_type="gdrive_disconnect",
            target_path="gdrive:oauth",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="removed" if removed else "already_disconnected",
            agent_id=self.manifest.agent_id,
        )
        msg = (
            "Disconnected Google Drive and removed stored OAuth tokens from Windows Credential Manager."
            if removed
            else "Google Drive was already disconnected."
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=["GDriveAgent: Disconnected cleanly"],
            ok=True,
            metadata={"gdrive_connected": False},
        )

    def _handle_list(self, *, query: str, folder_id: str | None, max_results: int) -> AgentResponse:
        items, refreshed = self._drive.list_files(query=query, folder_id=folder_id, max_results=max_results)
        self._last_files = list(items)
        self._audit.record(
            action_type="gdrive_search" if query else "gdrive_list",
            target_path="gdrive:files",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{len(items)}_items",
            agent_id=self.manifest.agent_id,
        )
        if not items:
            note = f" matching `{query}`" if query else ""
            return AgentResponse(
                message=f"No Google Drive files found{note}.",
                agent_id=self.manifest.agent_id,
                trace=[f"GDrive API: 0 items{note}"],
                ok=True,
                metadata={"gdrive_connected": True, "gdrive_files": []},
            )

        heading = (
            f"**Google Drive Search (`{query}` · {len(items)} shown):**"
            if query
            else f"**Google Drive Files ({len(items)} shown):**"
        )
        lines = [heading]
        for idx, it in enumerate(items, start=1):
            kind = "Folder" if it.is_folder else _human_size(it.size_bytes)
            sh = " · Shared" if it.shared else ""
            lines.append(f"{idx}. **{it.name}** `[{kind}{sh}]`")
        lines.append("\nTry `/drive read 1`, `/drive summarize 1`, `/drive download 1`, or `share 1 with user@gmail.com`.")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GDrive API: Listed {len(items)} item(s)" + (" (token refreshed)" if refreshed else "")],
            ok=True,
            metadata={
                "gdrive_connected": True,
                "gdrive_query": query,
                "gdrive_files": [i.model_dump() for i in items],
            },
        )

    def _handle_read(self, ref: str) -> AgentResponse:
        item = self._resolve_item(ref)
        if item is None:
            return AgentResponse(
                message=f"Could not find `{ref or 'file'}` in Google Drive. Try `/drive ls` first.",
                agent_id=self.manifest.agent_id,
                trace=["GDriveAgent: Target not found"],
                ok=False,
            )
        meta, text, refreshed = self._drive.read_file_text(item.file_id)
        self._audit.record(
            action_type="gdrive_read",
            target_path=f"gdrive:{meta.file_id}",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="ok",
            agent_id=self.manifest.agent_id,
        )
        preview = text[:2000] + ("..." if len(text) > 2000 else "")
        msg = f"**{meta.name}** *(Google Drive)*\n\n{preview or '(Empty file)'}"
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GDrive API: Read {meta.name}" + (" (token refreshed)" if refreshed else "")],
            ok=True,
            metadata={"gdrive_connected": True, "gdrive_file": meta.model_dump()},
        )

    def _handle_summarize(self, event: AgentEvent, ref: str) -> AgentResponse:
        item = self._resolve_item(ref)
        if item is None:
            return AgentResponse(
                message=f"Could not find `{ref or 'file'}` in Google Drive to summarize.",
                agent_id=self.manifest.agent_id,
                trace=["GDriveAgent: Missing target for summarize"],
                ok=False,
            )
        meta, text, _ = self._drive.read_file_text(item.file_id)
        model_used = "local-rules"
        is_local = True
        routing_reason = "gdrive_extractive_fallback"
        redactions = 0

        if self._model_router is not None and text.strip():
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=f"Summarize this Google Drive file (`{meta.name}`) clearly with key takeaways and action items:\n\n{text[:4500]}",
                    mode=event.mode,
                    system_hint="You are Sidekick's Google Drive Assistant. Summarize accurately without inventing facts.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                summary = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied
            else:
                summary = text[:500]
        else:
            summary = text[:500] or "(Empty file)"

        self._audit.record(
            action_type="gdrive_summarize",
            target_path=f"gdrive:{meta.file_id}",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{model_used}:{routing_reason}",
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=f"**Summary of `{meta.name}` (Google Drive):**\n\n{summary}",
            agent_id=self.manifest.agent_id,
            trace=[f"GDriveAgent: Summarized {meta.name} via {model_used}"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={"gdrive_connected": True, "gdrive_file": meta.model_dump()},
        )

    def _handle_download(self, ref: str, *, dest_dir: str) -> AgentResponse:
        item = self._resolve_item(ref)
        if item is None:
            return AgentResponse(
                message=f"Could not find `{ref or 'file'}` in Google Drive to download.",
                agent_id=self.manifest.agent_id,
                trace=["GDriveAgent: Missing target for download"],
                ok=False,
            )
        target_dir = Path(dest_dir) if dest_dir else self._drive.default_download_dir
        in_scope, resolved_dir, reason = self._policy.validate_path(str(target_dir), allow_read_roots=False)
        if not in_scope or resolved_dir is None:
            return AgentResponse(
                message=f"Blocked download destination by PolicyEngine: {reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({reason})"],
                ok=False,
            )
        meta, out_path, _ = self._drive.download_file(item.file_id, resolved_dir)
        self._audit.record(
            action_type="gdrive_download",
            target_path=str(out_path),
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="downloaded",
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=f"Downloaded **{meta.name}** from Google Drive to `{out_path}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"GDrive API: Downloaded -> {out_path}"],
            ok=True,
            metadata={"gdrive_connected": True, "workspace_path": str(resolved_dir), "downloaded_path": str(out_path)},
        )

    def _handle_permissions(self, ref: str) -> AgentResponse:
        item = self._resolve_item(ref)
        if item is None:
            return AgentResponse(
                message=f"Could not find `{ref or 'file'}` in Google Drive.",
                agent_id=self.manifest.agent_id,
                trace=["GDriveAgent: Target not found"],
                ok=False,
            )
        perms = self._drive.list_permissions(item.file_id)
        lines = [f"**Access & Sharing for `{item.name}`:**"]
        if item.web_view_link:
            lines.append(f"• **Link:** {item.web_view_link}")
        for p in perms:
            who = p.email or ("Anyone with the link" if p.perm_type == "anyone" else p.perm_type)
            name_note = f" ({p.display_name})" if p.display_name else ""
            lines.append(f"• `{p.role}` — **{who}**{name_note}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GDrive API: Listed {len(perms)} permission(s) for {item.name}"],
            ok=True,
            metadata={"gdrive_connected": True},
        )

    def _handle_open_web(self, ref: str) -> AgentResponse:
        url = "https://drive.google.com/drive/my-drive"
        label = "Google Drive"
        if ref:
            item = self._resolve_item(ref)
            if item is not None and item.web_view_link:
                url = item.web_view_link
                label = item.name
        try:
            webbrowser.open(url, new=2)
            ok = True
        except Exception:
            ok = False
        return AgentResponse(
            message=f"Opened **{label}** in browser (`{url}`)." if ok else f"Could not open `{url}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"GDriveAgent: Opened {label}"],
            ok=ok,
            metadata={"auto_collapse_hint": ok},
        )

    # ---------------- Level 2 & Level 3 Approval-Gated Mutations ----------------

    def _propose_mkdir(self, *, name: str, parent_ref: str) -> AgentResponse:
        if not name:
            return AgentResponse(message="Specify a Google Drive folder name to create.", agent_id=self.manifest.agent_id, ok=False)
        parent_id = ""
        parent_label = "My Drive root"
        if parent_ref:
            pf = self._resolve_item(parent_ref, folders_only=True)
            if pf is None:
                return AgentResponse(message=f"Could not find parent Drive folder `{parent_ref}`.", agent_id=self.manifest.agent_id, ok=False)
            parent_id = pf.file_id
            parent_label = pf.name
        prop = ActionProposal(
            kind="gdrive_create_folder",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=f"gdrive://{parent_label}/{name}",
            summary=f"create Google Drive folder `{name}` inside `{parent_label}`",
            payload={"name": name, "parent_id": parent_id},
        )
        return AgentResponse(
            message=f"Ready to create Google Drive folder **{name}** in `{parent_label}`. Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_create_folder proposal"],
        )

    def _propose_create_file(self, *, name: str, content: str, parent_ref: str, as_google_doc: bool) -> AgentResponse:
        if not name:
            return AgentResponse(message="Specify a filename to create in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        parent_id = ""
        parent_label = "My Drive root"
        if parent_ref:
            pf = self._resolve_item(parent_ref, folders_only=True)
            if pf is None:
                return AgentResponse(message=f"Could not find parent Drive folder `{parent_ref}`.", agent_id=self.manifest.agent_id, ok=False)
            parent_id = pf.file_id
            parent_label = pf.name
        prop = ActionProposal(
            kind="gdrive_create_file",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=f"gdrive://{parent_label}/{name}",
            summary=f"create {'Google Doc' if as_google_doc else 'file'} `{name}` in Google Drive (`{parent_label}`)",
            payload={"name": name, "content": content, "parent_id": parent_id, "as_google_doc": as_google_doc},
        )
        return AgentResponse(
            message=f"Ready to create `{name}` in Google Drive (`{parent_label}`). Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_create_file proposal"],
        )

    def _propose_upload(self, *, local_path: str, parent_ref: str, raw_query: str = "") -> AgentResponse:
        if not local_path and not raw_query:
            return AgentResponse(message="Specify a local file path or filename to upload to Google Drive.", agent_id=self.manifest.agent_id, ok=False)

        candidate_path = local_path
        in_scope, resolved, reason = self._policy.validate_path(candidate_path, allow_read_roots=True) if candidate_path else (False, None, "Empty path")

        # Global PC lookup when a bare filename/subpath is not in the active workspace folder!
        # Never bypass PolicyEngine when the caller passed an explicit blocked absolute path (e.g. C:\Windows\...).
        is_explicit_abs = bool(raw_query and (raw_query.startswith(("\\\\", "//", "\\??\\")) or (len(raw_query) >= 2 and raw_query[1] == ":")))
        if (not in_scope or resolved is None or not resolved.is_file()) and not is_explicit_abs and self._pc_search is not None:
            lookup_q = raw_query or (Path(candidate_path).name if candidate_path else "")
            if lookup_q:
                g_res = self._pc_search.resolve_best(
                    lookup_q,
                    kind_hint="file",
                    policy=self._policy,
                )
                if g_res.status == "ambiguous" and g_res.candidates:
                    lines = [f"Found **{len(g_res.candidates)}** files matching `{lookup_q}` across your PC — pick which one to upload to Google Drive:"]
                    chips: list[str] = []
                    suffix_dest = f" -> {parent_ref}" if parent_ref else ""
                    for idx, hit in enumerate(g_res.candidates[:6], start=1):
                        lines.append(f"{idx}. `{hit.path}`")
                        if len(chips) < 4:
                            chips.append(f'/drive upload "{hit.path}"{suffix_dest}')
                    return AgentResponse(
                        message="\n".join(lines),
                        agent_id=self.manifest.agent_id,
                        trace=[f"GDriveAgent: Disambiguating {len(g_res.candidates)} PC match(es) for '{lookup_q}'"],
                        ok=False,
                        metadata={"quick_chips": chips},
                    )
                if g_res.status in {"exact", "unique"} and g_res.path:
                    candidate_path = g_res.path
                    in_scope, resolved, reason = self._policy.validate_path(candidate_path, allow_read_roots=True)

        if not in_scope or resolved is None:
            return AgentResponse(
                message=f"Blocked upload source by PolicyEngine: {reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({reason})"],
                ok=False,
            )
        if not resolved.is_file():
            return AgentResponse(
                message=f"Could not find `{raw_query or resolved.name}` in any authorized drive or personal folder (`{resolved}`).",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        parent_id = ""
        parent_label = "My Drive root"
        if parent_ref:
            pf = self._resolve_item(parent_ref, folders_only=True)
            if pf is None:
                return AgentResponse(message=f"Could not find target Drive folder `{parent_ref}`.", agent_id=self.manifest.agent_id, ok=False)
            parent_id = pf.file_id
            parent_label = pf.name
        prop = ActionProposal(
            kind="gdrive_upload",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=str(resolved),
            summary=f"upload `{resolved.name}` to Google Drive (`{parent_label}`)",
            payload={"local_path": str(resolved), "parent_id": parent_id},
        )
        return AgentResponse(
            message=f"Ready to upload `{resolved}` to Google Drive (`{parent_label}`). Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_upload proposal"],
        )

    def _propose_edit_file(self, *, target_ref: str, content: str, append: bool) -> AgentResponse:
        item = self._resolve_item(target_ref)
        if item is None or item.is_folder:
            return AgentResponse(message=f"Could not find editable Google Drive file `{target_ref}`.", agent_id=self.manifest.agent_id, ok=False)
        if not content:
            return AgentResponse(message="Provide the new or appended text content for the file.", agent_id=self.manifest.agent_id, ok=False)
        final_content = content
        if append:
            _, existing_txt, _ = self._drive.read_file_text(item.file_id)
            final_content = (existing_txt.rstrip() + "\n\n" + content).strip()
        prop = ActionProposal(
            kind="gdrive_edit_file",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"{'append text to' if append else 'update'} Google Drive file `{item.name}`",
            payload={"file_id": item.file_id, "name": item.name, "content": final_content},
        )
        return AgentResponse(
            message=f"Ready to update Google Drive file **{item.name}**. Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_edit_file proposal"],
        )

    def _propose_rename(self, *, target_ref: str, new_name: str) -> AgentResponse:
        item = self._resolve_item(target_ref)
        if item is None:
            return AgentResponse(message=f"Could not find `{target_ref}` in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        if not new_name.strip():
            return AgentResponse(message="Provide a valid new name.", agent_id=self.manifest.agent_id, ok=False)
        prop = ActionProposal(
            kind="gdrive_rename",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"rename Google Drive `{item.name}` → `{new_name.strip()}`",
            payload={"file_id": item.file_id, "new_name": new_name.strip()},
        )
        return AgentResponse(
            message=f"Ready to rename **{item.name}** → **{new_name.strip()}** in Google Drive. Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_rename proposal"],
        )

    def _propose_move(self, *, target_ref: str, dest_folder: str) -> AgentResponse:
        item = self._resolve_item(target_ref)
        dest = self._resolve_item(dest_folder, folders_only=True)
        if item is None:
            return AgentResponse(message=f"Could not find `{target_ref}` in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        if dest is None:
            return AgentResponse(message=f"Could not find destination folder `{dest_folder}` in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        prop = ActionProposal(
            kind="gdrive_move",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"move `{item.name}` into Google Drive folder `{dest.name}`",
            payload={"file_id": item.file_id, "dest_folder_id": dest.file_id, "dest_name": dest.name},
        )
        return AgentResponse(
            message=f"Ready to move **{item.name}** into folder **{dest.name}**. Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_move proposal"],
        )

    def _propose_share(self, *, target_ref: str, email: str, role: str, anyone_with_link: bool) -> AgentResponse:
        item = self._resolve_item(target_ref)
        if item is None:
            return AgentResponse(message=f"Could not find `{target_ref}` in Google Drive to share.", agent_id=self.manifest.agent_id, ok=False)
        clean_email = email.strip()
        is_anyone = anyone_with_link or not clean_email
        role_label = "editor" if role.lower() in {"editor", "writer", "write"} else ("commenter" if "comment" in role.lower() else "viewer")
        target_desc = f"anyone with the link ({role_label})" if is_anyone else f"{clean_email} ({role_label})"
        prop = ActionProposal(
            kind="gdrive_share",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"share Google Drive `{item.name}` with {target_desc}",
            payload={
                "file_id": item.file_id,
                "name": item.name,
                "email": clean_email,
                "role": role_label,
                "anyone_with_link": is_anyone,
            },
        )
        return AgentResponse(
            message=(
                f"**External Share Confirmation Required (Level 3):**\n"
                f"Share **{item.name}** (`{item.file_id}`) with **{target_desc}**."
            ),
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged Level 3 gdrive_share proposal"],
        )

    def _propose_unshare(self, *, target_ref: str, who: str) -> AgentResponse:
        item = self._resolve_item(target_ref)
        if item is None:
            return AgentResponse(message=f"Could not find `{target_ref}` in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        if not who.strip():
            return AgentResponse(message="Specify the email address or `anyone` to revoke access for.", agent_id=self.manifest.agent_id, ok=False)
        prop = ActionProposal(
            kind="gdrive_unshare",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"revoke `{who.strip()}` access on Google Drive `{item.name}`",
            payload={"file_id": item.file_id, "name": item.name, "who": who.strip()},
        )
        return AgentResponse(
            message=f"Ready to remove **{who.strip()}** access from **{item.name}**. Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_unshare proposal"],
        )

    def _propose_trash(self, target_ref: str) -> AgentResponse:
        item = self._resolve_item(target_ref)
        if item is None:
            return AgentResponse(message=f"Could not find `{target_ref}` in Google Drive.", agent_id=self.manifest.agent_id, ok=False)
        prop = ActionProposal(
            kind="gdrive_trash",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=item.file_id,
            summary=f"move Google Drive `{item.name}` to Trash",
            payload={"file_id": item.file_id, "name": item.name},
        )
        return AgentResponse(
            message=f"Ready to move Google Drive item **{item.name}** to Trash (recoverable). Please confirm below.",
            agent_id=self.manifest.agent_id,
            proposal=prop,
            trace=["GDriveAgent: Staged gdrive_trash proposal"],
        )

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Execute an approved Google Drive mutation or share action."""
        pl = proposal.payload or {}
        try:
            if proposal.kind == "gdrive_create_folder":
                item = self._drive.create_folder(str(pl["name"]), parent_id=(pl.get("parent_id") or None))
                msg = f"Created Google Drive folder **{item.name}** (`{item.file_id}`)."
            elif proposal.kind == "gdrive_create_file":
                item = self._drive.create_or_update_text_file(
                    name=str(pl["name"]),
                    content=str(pl.get("content") or ""),
                    parent_id=(pl.get("parent_id") or None),
                    as_google_doc=bool(pl.get("as_google_doc", False)),
                )
                msg = f"Created Google Drive file **{item.name}**" + (f" ({item.web_view_link})" if item.web_view_link else f" (`{item.file_id}`).")
            elif proposal.kind == "gdrive_upload":
                local_p = Path(str(pl["local_path"]))
                in_scope, resolved, reason = self._policy.validate_path(str(local_p), allow_read_roots=True)
                if not in_scope or resolved is None:
                    return AgentResponse(message=f"Upload blocked: {reason}", agent_id=self.manifest.agent_id, ok=False)
                item = self._drive.upload_file(resolved, parent_id=(pl.get("parent_id") or None))
                msg = f"Uploaded **{item.name}** to Google Drive" + (f" ({item.web_view_link})" if item.web_view_link else ".")
            elif proposal.kind == "gdrive_edit_file":
                item = self._drive.create_or_update_text_file(
                    name=str(pl.get("name") or "file.txt"),
                    content=str(pl.get("content") or ""),
                    file_id=str(pl["file_id"]),
                )
                msg = f"Updated Google Drive file **{item.name}**."
            elif proposal.kind == "gdrive_rename":
                item = self._drive.rename_file(str(pl["file_id"]), str(pl["new_name"]))
                msg = f"Renamed Google Drive item to **{item.name}**."
            elif proposal.kind == "gdrive_move":
                item = self._drive.move_file(str(pl["file_id"]), str(pl["dest_folder_id"]))
                msg = f"Moved **{item.name}** into **{pl.get('dest_name', 'folder')}**."
            elif proposal.kind == "gdrive_share":
                res = self._drive.share_file(
                    str(pl["file_id"]),
                    email=str(pl.get("email") or ""),
                    role=str(pl.get("role") or "reader"),
                    anyone_with_link=bool(pl.get("anyone_with_link", False)),
                )
                who = res["email"] or "anyone with the link"
                link_note = f"\n• **Share Link:** {res['web_view_link']}" if res.get("web_view_link") else ""
                msg = f"Shared **{res['name']}** with **{who}** (`{res['role']}`).{link_note}"
            elif proposal.kind == "gdrive_unshare":
                res = self._drive.unshare_file(str(pl["file_id"]), str(pl["who"]))
                msg = f"Removed **{res['email']}** (`{res['role']}`) access from **{pl.get('name', 'file')}**."
            elif proposal.kind == "gdrive_trash":
                item = self._drive.trash_file(str(pl["file_id"]))
                msg = f"Moved **{item.name}** to Google Drive Trash."
            else:
                return AgentResponse(
                    message=f"Unsupported confirmed Drive action `{proposal.kind}`.",
                    agent_id=self.manifest.agent_id,
                    ok=False,
                )

            self._audit.record(
                action_type=proposal.kind,
                target_path=proposal.target_path,
                risk_tier=proposal.risk_tier.value,
                decision="approved",
                outcome="ok",
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=msg,
                agent_id=self.manifest.agent_id,
                trace=[f"Supervisor: Approved -> {proposal.kind}"],
                ok=True,
                metadata={"gdrive_connected": True},
            )
        except Exception as exc:
            safe = self._drive._sanitize_text(str(exc))
            self._audit.record(
                action_type=proposal.kind,
                target_path=proposal.target_path,
                risk_tier=proposal.risk_tier.value,
                decision="approved",
                outcome=f"failed:{type(exc).__name__}",
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Google Drive action failed: {safe}",
                agent_id=self.manifest.agent_id,
                trace=[f"GDriveAgent: Error ({type(exc).__name__})"],
                ok=False,
            )
