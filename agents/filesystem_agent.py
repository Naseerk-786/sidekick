"""Sidekick File Explorer & File System Specialist Agent (3-Access-Level guarded)."""

from __future__ import annotations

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
from filesystem.fs_core import AmbiguousPathError, FileSystemCore, FileSystemError, _human_size
from filesystem.fs_docs_media import FileDocsMediaService
from filesystem.fs_monitor import FileMonitorService
from filesystem.fs_search_org import FileSearchOrganizer
from security.audit_log import AuditLogger
from security.fs_policy import AccessLevel, FileAccessPolicy


class FileSystemAgent(BaseAgent):
    """Complete Windows File Explorer & File System Agent enforced by centralized FileAccessPolicy."""

    def __init__(
        self,
        fs_policy: FileAccessPolicy,
        audit: AuditLogger,
        *,
        core: FileSystemCore,
        search_org: FileSearchOrganizer,
        docs_media: FileDocsMediaService,
        monitor: FileMonitorService,
        model_router: BaseModelRouter | None = None,
    ) -> None:
        self._fs_policy = fs_policy
        self._audit = audit
        self._core = core
        self._search = search_org
        self._docs = docs_media
        self._monitor = monitor
        self._model_router = model_router

    @property
    def fs_policy(self) -> FileAccessPolicy:
        return self._fs_policy

    @property
    def core(self) -> FileSystemCore:
        return self._core

    @property
    def search_org(self) -> FileSearchOrganizer:
        return self._search

    @property
    def docs_media(self) -> FileDocsMediaService:
        return self._docs

    @property
    def monitor(self) -> FileMonitorService:
        return self._monitor

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        self._model_router = model_router

    def shutdown(self) -> None:
        self._monitor.shutdown()

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="filesystem",
            name="File Explorer & File System Agent",
            description=(
                "3-Access-Level Windows file explorer: navigation, search, duplicates, organizer, "
                "rich file creation/editing with diff & undo, OCR/PDF/Office analysis, archives, FFmpeg conversions, verified backups & watchdog monitoring."
            ),
            intents=[
                "fs_policy_status",
                "fs_drives",
                "fs_list",
                "fs_nav_back",
                "fs_nav_forward",
                "fs_nav_parent",
                "fs_bookmarks",
                "fs_bookmark_add",
                "fs_open_explorer",
                "fs_explorer_windows",
                "fs_open_file",
                "fs_open_terminal",
                "fs_close_window",
                "fs_file_locks",
                "fs_create_file",
                "fs_create_dir",
                "fs_read_file",
                "fs_edit_file",
                "fs_undo",
                "fs_versions",
                "fs_restore_version",
                "fs_rename",
                "fs_copy",
                "fs_move",
                "fs_duplicate",
                "fs_delete_recycle",
                "fs_restore_recycle",
                "fs_shortcut",
                "fs_attrib",
                "fs_search",
                "fs_duplicates",
                "fs_organize",
                "fs_bulk_rename",
                "fs_batch_replace",
                "fs_folder_report",
                "fs_metadata",
                "fs_folder_stats",
                "fs_storage",
                "fs_preview",
                "fs_summarize",
                "fs_compare_docs",
                "fs_ask_file",
                "fs_archive_browse",
                "fs_archive_verify",
                "fs_archive_create",
                "fs_archive_extract",
                "fs_convert",
                "fs_backup",
                "fs_verify_backup",
                "fs_watch_start",
                "fs_watch_stop",
                "fs_watch_status",
                "fs_schedule_backup",
            ],
            required_permissions=["fs_3_access_levels", "hitl_level2_approval"],
            max_risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "fs_drives")
        cwd = str(ctx.get("target_path") or event.workspace_path or self._core.state.cwd)

        try:
            # --- Policy & Navigation (Level 1 Read) ---
            if intent == "fs_policy_status":
                return self._handle_policy_status()
            if intent == "fs_drives":
                return self._handle_drives()
            if intent == "fs_list":
                return self._handle_list(
                    str(ctx.get("path") or cwd),
                    show_hidden=bool(ctx.get("show_hidden", False)),
                    sort_by=str(ctx.get("sort_by") or "name"),
                )
            if intent == "fs_nav_back":
                prev = self._core.state.go_back()
                if not prev:
                    return AgentResponse(message="No previous folder in navigation history.", agent_id=self.manifest.agent_id, ok=False)
                return self._handle_list(prev, record_history=False)
            if intent == "fs_nav_forward":
                nxt = self._core.state.go_forward()
                if not nxt:
                    return AgentResponse(message="No forward folder in navigation history.", agent_id=self.manifest.agent_id, ok=False)
                return self._handle_list(nxt, record_history=False)
            if intent == "fs_nav_parent":
                parent = str(Path(self._core.state.cwd).parent)
                return self._handle_list(parent)
            if intent == "fs_bookmarks":
                return self._handle_bookmarks()
            if intent == "fs_bookmark_add":
                name = str(ctx.get("name") or "").strip()
                path = self._core.resolve_path(str(ctx.get("path") or cwd))
                p, _ = self._core._require("navigate", path)
                self._core.state.add_bookmark(name or p.name, str(p))
                return AgentResponse(
                    message=f"Bookmarked `{p}` as `@{name or p.name}`.",
                    agent_id=self.manifest.agent_id,
                    trace=["FileSystem: Bookmark saved"],
                    ok=True,
                )
            if intent == "fs_open_explorer":
                paths = list(ctx.get("paths") or [str(ctx.get("path") or cwd)])
                opened = self._core.open_in_explorer(paths, reveal=bool(ctx.get("reveal", False)))
                verb = "Revealed" if ctx.get("reveal") else "Opened in File Explorer"
                return AgentResponse(
                    message=f"{verb}: " + ", ".join(f"`{p}`" for p in opened),
                    agent_id=self.manifest.agent_id,
                    trace=[f"FileSystem: Explorer ({len(opened)} path(s))"],
                    ok=True,
                )
            if intent == "fs_explorer_windows":
                q = str(ctx.get("query") or "").strip()
                if q:
                    hit = self._core.focus_window_by_title(q)
                    if hit:
                        return AgentResponse(message=f"Focused window: **{hit['title']}**", agent_id=self.manifest.agent_id, ok=True)
                    return AgentResponse(message=f"No open window matching `{q}` found.", agent_id=self.manifest.agent_id, ok=False)
                wins = self._core.list_explorer_windows()
                if not wins:
                    return AgentResponse(message="No open Windows File Explorer windows detected.", agent_id=self.manifest.agent_id, ok=True)
                lines = [f"**Open File Explorer Windows ({len(wins)}):**"] + [f"• {w['title']}" for w in wins]
                return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True)

            # --- Open / Terminal / Close / Lock Detection ---
            if intent == "fs_open_file":
                paths = list(ctx.get("paths") or [str(ctx.get("path") or "")])
                app_name = ctx.get("app")
                results = [self._core.open_file(p, app_name=app_name) for p in paths if p]
                return AgentResponse(
                    message="Opened: " + ", ".join(f"`{r['path']}`" for r in results),
                    agent_id=self.manifest.agent_id,
                    trace=[f"FileSystem: Opened {len(results)} file(s)"],
                    ok=True,
                )
            if intent == "fs_open_terminal":
                res = self._core.open_terminal(str(ctx.get("path") or cwd), shell_kind=str(ctx.get("shell") or "wt"))
                return AgentResponse(
                    message=f"Opened **{res['shell']}** in `{res['directory']}`.",
                    agent_id=self.manifest.agent_id,
                    trace=[f"FileSystem: Terminal ({res['shell']})"],
                    ok=True,
                )
            if intent == "fs_close_window":
                q = str(ctx.get("query") or "").strip()
                return self._propose(
                    kind="fs_close_window",
                    target_path=q,
                    summary=f"Gracefully close open window matching `{q}` (WM_CLOSE)",
                    payload={"query": q},
                )
            if intent == "fs_file_locks":
                info = self._core.identify_locking_processes(str(ctx.get("path") or ""))
                procs = ", ".join(f"`{p['name']}` (PID {p['pid']})" for p in info["processes"]) or "None detected in accessible user processes"
                return AgentResponse(
                    message=(
                        f"**File Lock & Access Check (`{info['path']}`):**\n"
                        f"• **Locked / In Use:** `{'Yes' if info['locked'] else 'No'}` · **Read-Only:** `{'Yes' if info['readonly'] else 'No'}`\n"
                        f"• **Processes:** {procs}"
                    ),
                    agent_id=self.manifest.agent_id,
                    ok=True,
                    metadata={"fs_locks": info},
                )

            # --- Create / Read / Edit / Versions / Undo ---
            if intent == "fs_create_file":
                raw_p = self._core.resolve_path(str(ctx.get("path") or ""), search_existing=False)
                overwrite = bool(ctx.get("overwrite", False))
                target, dec = self._core._require("overwrite" if overwrite else "create_file", raw_p, is_overwrite=overwrite)
                return self._propose(
                    kind="fs_create_file",
                    target_path=str(target),
                    summary=f"Create {'(overwrite) ' if overwrite else ''}file `{target}`"
                    + (f" (template: {ctx['template']})" if ctx.get("template") else ""),
                    payload={
                        "content": str(ctx.get("content") or ""),
                        "template": ctx.get("template"),
                        "overwrite": overwrite,
                        "title": str(ctx.get("title") or ""),
                    },
                    access_note=dec.reason,
                )
            if intent == "fs_create_dir":
                raw_p = self._core.resolve_path(str(ctx.get("path") or ""), search_existing=False)
                target, dec = self._core._require("create_dir", raw_p)
                return self._propose(
                    kind="fs_create_dir",
                    target_path=str(target),
                    summary=f"Create directory `{target}`",
                    payload={},
                    access_note=dec.reason,
                )
            if intent == "fs_read_file":
                data = self._core.read_file_text(str(ctx.get("path") or ""))
                prev = data["content"][:1800] + ("\n... [truncated]" if len(data["content"]) > 1800 or data["truncated"] else "")
                return AgentResponse(
                    message=f"**`{data['path']}`** ({_human_size(data['size'])}):\n```\n{prev}\n```",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )
            if intent == "fs_edit_file":
                raw_p = self._core.resolve_path(str(ctx.get("path") or ""))
                target, dec = self._core._require("edit", raw_p, is_overwrite=True)
                mode = str(ctx.get("mode") or "append")
                diff_txt = ""
                if target.suffix.lower() not in {".docx", ".xlsx", ".pptx"}:
                    pv = self._core.preview_edit(
                        str(target),
                        mode=mode,
                        content=str(ctx.get("content") or ""),
                        find_text=str(ctx.get("find_text") or ""),
                        replace_text=str(ctx.get("replace_text") or ""),
                        start_line=ctx.get("start_line"),
                        end_line=ctx.get("end_line"),
                    )
                    diff_txt = pv["diff"]
                msg = f"Preview changes for `{target.name}` (a version snapshot will be saved automatically before modifying)."
                if diff_txt:
                    msg += f"\n```diff\n{diff_txt[:1200]}\n```"
                return self._propose(
                    kind="fs_edit_file",
                    target_path=str(target),
                    summary=f"Edit `{target}` ({mode}) — pre-edit version snapshot & undo enabled",
                    payload={
                        "mode": mode,
                        "content": str(ctx.get("content") or ""),
                        "find_text": str(ctx.get("find_text") or ""),
                        "replace_text": str(ctx.get("replace_text") or ""),
                        "start_line": ctx.get("start_line"),
                        "end_line": ctx.get("end_line"),
                    },
                    custom_message=msg,
                    access_note=dec.reason,
                )
            if intent == "fs_undo":
                nxt = self._core.state.peek_undo()
                if not nxt:
                    return AgentResponse(message="Nothing to undo in Sidekick's file operation history.", agent_id=self.manifest.agent_id, ok=False)
                return self._propose(
                    kind="fs_undo",
                    target_path=self._core.state.cwd,
                    summary=f"Undo last Sidekick file operation: {nxt.get('summary')}",
                    payload={"op_id": nxt.get("op_id")},
                )
            if intent == "fs_versions":
                fpath = self._core.resolve_path(str(ctx.get("path") or "")) if ctx.get("path") else None
                vers = self._core.state.list_versions(fpath)
                if not vers:
                    return AgentResponse(message="No saved Sidekick file versions yet.", agent_id=self.manifest.agent_id, ok=True)
                lines = [f"**Saved File Versions ({len(vers)}):**"]
                for v in vers[:10]:
                    lines.append(f"• `{v['version_id']}` — `{Path(v['original_path']).name}` ({v['reason']} · {v['timestamp'][:19]})")
                lines.append("Restore any version with `/fs restore-version <version_id>`.")
                return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True)
            if intent == "fs_restore_version":
                vid = str(ctx.get("version_id") or "").strip()
                entry = self._core.state.find_version(vid)
                if not entry:
                    raise FileSystemError(f"Version `{vid}` not found.")
                target, dec = self._core._require("restore_version", str(entry["original_path"]), is_overwrite=True)
                return self._propose(
                    kind="fs_restore_version",
                    target_path=str(target),
                    summary=f"Restore `{target}` to version `{vid}` ({entry.get('timestamp', '')[:19]})",
                    payload={"version_id": vid},
                    access_note=dec.reason,
                )

            # --- File & Folder Ops (Rename, Copy, Move, Duplicate, Recycle Bin Delete/Restore, Shortcut, Attrib) ---
            if intent == "fs_rename":
                src, dec = self._core._require("rename", self._core.resolve_path(str(ctx.get("src") or "")))
                new_name = str(ctx.get("new_name") or "").strip()
                return self._propose(
                    kind="fs_rename",
                    target_path=str(src),
                    summary=f"Rename `{src.name}` → `{new_name}`",
                    payload={"new_name": new_name},
                    access_note=dec.reason,
                )
            if intent == "fs_copy":
                srcs = [str(self._core._require("read", self._core.resolve_path(s))[0]) for s in (ctx.get("sources") or [])]
                dst, dec = self._core._require("copy", self._core.resolve_path(str(ctx.get("dest") or "")), is_bulk=len(srcs) > 1)
                return self._propose(
                    kind="fs_copy",
                    target_path=str(dst),
                    summary=f"Copy {len(srcs)} item(s) to `{dst}` (with SHA-256 verification)",
                    payload={"sources": srcs, "dest": str(dst), "overwrite": bool(ctx.get("overwrite", False))},
                    access_note=dec.reason,
                )
            if intent == "fs_move":
                srcs = [str(self._core._require("move", self._core.resolve_path(s))[0]) for s in (ctx.get("sources") or [])]
                dst, dec = self._core._require("move", self._core.resolve_path(str(ctx.get("dest") or "")), is_bulk=len(srcs) > 1)
                return self._propose(
                    kind="fs_move",
                    target_path=str(dst),
                    summary=f"Move {len(srcs)} item(s) into `{dst}` (undoable)",
                    payload={"sources": srcs, "dest": str(dst), "overwrite": bool(ctx.get("overwrite", False))},
                    access_note=dec.reason,
                )
            if intent == "fs_duplicate":
                src, dec = self._core._require("duplicate", self._core.resolve_path(str(ctx.get("path") or "")))
                return self._propose(
                    kind="fs_duplicate",
                    target_path=str(src),
                    summary=f"Duplicate `{src}` alongside original",
                    payload={},
                    access_note=dec.reason,
                )
            if intent == "fs_delete_recycle":
                raw_list = list(ctx.get("paths") or [str(ctx.get("path") or "")])
                validated: list[str] = []
                has_dir = False
                for rp in raw_list:
                    res_p = self._core.resolve_path(rp)
                    is_d = Path(res_p).is_dir()
                    has_dir = has_dir or is_d
                    p, _ = self._core._require(
                        "delete_recursive_recycle" if is_d else "delete_recycle",
                        res_p,
                        is_bulk=len(raw_list) > 1,
                        is_recursive_delete=is_d,
                    )
                    validated.append(str(p))
                preview_items = "\n".join(f"• `{v}`" for v in validated[:10])
                more = f"\n• ... and {len(validated) - 10} more" if len(validated) > 10 else ""
                return self._propose(
                    kind="fs_delete_recycle",
                    target_path=validated[0],
                    summary=f"Move {len(validated)} item(s){' (incl. folder)' if has_dir else ''} safely to Windows Recycle Bin",
                    payload={"paths": validated},
                    custom_message=(
                        f"**Confirm Recycle Bin Deletion ({len(validated)} item(s)):**\n{preview_items}{more}\n\n"
                        "Files will be moved to the **Windows Recycle Bin** (never permanently deleted silently)."
                    ),
                )
            if intent == "fs_restore_recycle":
                q = str(ctx.get("query") or "").strip()
                return self._propose(
                    kind="fs_restore_recycle",
                    target_path=q,
                    summary=f"Restore `{q}` from Windows Recycle Bin",
                    payload={"query": q},
                )
            if intent == "fs_shortcut":
                tgt, _ = self._core._require("read", self._core.resolve_path(str(ctx.get("target") or "")))
                lnk, dec = self._core._require("shortcut", self._core.resolve_path(str(ctx.get("link_path") or ""), search_existing=False))
                return self._propose(
                    kind="fs_shortcut",
                    target_path=str(lnk),
                    summary=f"Create Windows shortcut `{lnk}` → `{tgt}`",
                    payload={"target": str(tgt)},
                    access_note=dec.reason,
                )
            if intent == "fs_attrib":
                tgt, dec = self._core._require("attrib", self._core.resolve_path(str(ctx.get("path") or "")))
                return self._propose(
                    kind="fs_attrib",
                    target_path=str(tgt),
                    summary=f"Update file attributes on `{tgt}` (hidden={ctx.get('hidden')}, readonly={ctx.get('readonly')})",
                    payload={"hidden": ctx.get("hidden"), "readonly": ctx.get("readonly")},
                    access_note=dec.reason,
                )

            # --- Search, Duplicates, Organize, Bulk Rename & Batch Replace ---
            if intent == "fs_search":
                return self._handle_search(ctx)
            if intent == "fs_duplicates":
                return self._handle_duplicates(ctx, cwd)
            if intent == "fs_organize":
                plan = self._search.plan_organize(
                    str(ctx.get("path") or cwd),
                    strategy=str(ctx.get("strategy") or "by_type"),
                    target_dir=ctx.get("dest_dir"),
                )
                if plan["total_moves"] == 0:
                    return AgentResponse(
                        message=f"No files needed organizing in `{plan['source_dir']}` (strategy: `{plan['strategy']}`).",
                        agent_id=self.manifest.agent_id,
                        ok=True,
                    )
                buckets = ", ".join(f"`{k}` ({v})" for k, v in plan["bucket_counts"].items())
                sample = "\n".join(f"• `{Path(m['src']).name}` → `{m['bucket']}/`" for m in plan["moves"][:8])
                return self._propose(
                    kind="fs_organize",
                    target_path=plan["source_dir"],
                    summary=f"Organize {plan['total_moves']} file(s) in `{plan['source_dir']}` ({plan['strategy']}): {buckets}",
                    payload={"plan": plan},
                    custom_message=(
                        f"**Organization Preview (`{plan['source_dir']}` · {plan['total_moves']} file(s)):**\n"
                        f"• **Categories:** {buckets}\n{sample}\n\n"
                        "Click **Approve** to move files cleanly (reversible via `/fs undo`)."
                    ),
                )
            if intent == "fs_bulk_rename":
                plan = self._search.plan_bulk_rename(
                    str(ctx.get("path") or cwd),
                    mode=str(ctx.get("mode") or "date_prefix"),
                    find_text=str(ctx.get("find_text") or ""),
                    replace_text=str(ctx.get("replace_text") or ""),
                    prefix=str(ctx.get("prefix") or ""),
                    extensions=ctx.get("extensions"),
                )
                if plan["count"] == 0:
                    return AgentResponse(message=f"No files matched bulk rename in `{plan['dir']}`.", agent_id=self.manifest.agent_id, ok=True)
                sample = "\n".join(f"• `{r['old_name']}` → `{r['new_name']}`" for r in plan["renames"][:8])
                return self._propose(
                    kind="fs_bulk_rename",
                    target_path=plan["dir"],
                    summary=f"Bulk rename {plan['count']} file(s) in `{plan['dir']}` ({plan['mode']})",
                    payload={"plan": plan},
                    custom_message=f"**Bulk Rename Preview ({plan['count']} file(s)):**\n{sample}\n\nApprove below (undoable via `/fs undo`).",
                )
            if intent == "fs_batch_replace":
                preview = self._search.batch_text_replace(
                    str(ctx.get("path") or cwd),
                    str(ctx.get("find_text") or ""),
                    str(ctx.get("replace_text") or ""),
                    extensions=ctx.get("extensions"),
                    dry_run=True,
                )
                if preview["files_matched"] == 0:
                    return AgentResponse(message="No files contained the search text.", agent_id=self.manifest.agent_id, ok=True)
                sample = "\n".join(f"• `{Path(a['path']).name}` ({a['occurrences']} hit(s))" for a in preview["affected"][:8])
                return self._propose(
                    kind="fs_batch_replace",
                    target_path=preview["dir"],
                    summary=f"Replace text across {preview['files_matched']} file(s) ({preview['total_occurrences']} hits) in `{preview['dir']}`",
                    payload={
                        "find_text": str(ctx.get("find_text") or ""),
                        "replace_text": str(ctx.get("replace_text") or ""),
                        "extensions": ctx.get("extensions"),
                    },
                    custom_message=f"**Batch Text Replace Preview ({preview['files_matched']} file(s)):**\n{sample}\n\nPre-edit snapshots will be saved automatically.",
                )
            if intent == "fs_folder_report":
                rep = self._search.generate_folder_report(str(ctx.get("path") or cwd))
                return AgentResponse(message=rep, agent_id=self.manifest.agent_id, trace=["FileSystem: Directory report"], ok=True)

            # --- Metadata, Folder Stats & Storage ---
            if intent == "fs_metadata":
                return self._handle_metadata(str(ctx.get("path") or cwd))
            if intent == "fs_folder_stats":
                return self._handle_folder_stats(str(ctx.get("path") or cwd))
            if intent == "fs_storage":
                return self._handle_storage(ctx.get("path"))

            # --- Content Preview, OCR, Summarize, Compare & Ask ---
            if intent == "fs_preview":
                return self._handle_preview(str(ctx.get("path") or ""))
            if intent == "fs_summarize":
                return self._handle_summarize(event, str(ctx.get("path") or cwd), category=str(ctx.get("category") or ""))
            if intent == "fs_compare_docs":
                return self._handle_compare_docs(event, str(ctx.get("path1") or ""), str(ctx.get("path2") or ""))
            if intent == "fs_ask_file":
                return self._handle_ask_file(event, str(ctx.get("path") or ""), str(ctx.get("question") or ""))

            # --- Archives, Conversions & Backups ---
            if intent == "fs_archive_browse":
                info = self._docs.browse_archive(str(ctx.get("path") or ""))
                lines = [
                    f"**Archive Contents (`{Path(info['path']).name}` · {info['entry_count']} entries · {info['compressed_human']} · {info['compression_ratio_pct']}% saved):**"
                ]
                for e in info["entries"][:15]:
                    lines.append(f"• `{'[DIR]' if e['is_dir'] else '[FILE]'}` `{e['name']}` ({_human_size(e['size'])})")
                return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True, metadata={"fs_archive": info})
            if intent == "fs_archive_verify":
                res = self._docs.verify_archive(str(ctx.get("path") or ""))
                status = "Healthy (0 corrupted entries)" if res["ok"] else f"CORRUPTED (`{res['corrupted_member']}`)"
                return AgentResponse(
                    message=f"**Archive Verification (`{res['path']}`):** {status}",
                    agent_id=self.manifest.agent_id,
                    ok=res["ok"],
                )
            if intent == "fs_archive_create":
                srcs = [str(self._core._require("read", self._core.resolve_path(s))[0]) for s in (ctx.get("sources") or [cwd])]
                dest_raw = str(ctx.get("dest") or f"{srcs[0]}.zip")
                dest, dec = self._core._require("archive_create", self._core.resolve_path(dest_raw, search_existing=False), is_bulk=len(srcs) > 1)
                return self._propose(
                    kind="fs_archive_create",
                    target_path=str(dest),
                    summary=f"Compress {len(srcs)} source(s) into `{dest}`",
                    payload={"sources": srcs, "fmt": str(ctx.get("fmt") or "zip")},
                    access_note=dec.reason,
                )
            if intent == "fs_archive_extract":
                src, _ = self._core._require("read", self._core.resolve_path(str(ctx.get("path") or "")))
                dest_raw = str(ctx.get("dest") or str(src.parent / src.stem))
                dest, dec = self._core._require("archive_extract", self._core.resolve_path(dest_raw), is_bulk=True)
                return self._propose(
                    kind="fs_archive_extract",
                    target_path=str(dest),
                    summary=f"Extract archive `{src.name}` into `{dest}` (Zip-Slip guarded)",
                    payload={"archive": str(src), "members": ctx.get("members")},
                    access_note=dec.reason,
                )
            if intent == "fs_convert":
                src, _ = self._core._require("read", self._core.resolve_path(str(ctx.get("path") or "")))
                target_ext = str(ctx.get("target_ext") or "").strip().lower()
                dest_dir = ctx.get("dest_dir")
                out_dir = Path(self._core.resolve_path(dest_dir)) if dest_dir else src.parent
                out_cand = out_dir / f"{src.stem}.{target_ext.lstrip('.')}"
                out_p, dec = self._core._require("convert", str(out_cand))
                return self._propose(
                    kind="fs_convert",
                    target_path=str(out_p),
                    summary=f"Convert `{src.name}` → `{out_p.name}` (original preserved)",
                    payload={"src": str(src), "target_ext": target_ext, "dest_dir": dest_dir},
                    access_note=dec.reason,
                )
            if intent == "fs_backup":
                src, _ = self._core._require("read", self._core.resolve_path(str(ctx.get("path") or cwd)))
                compress = bool(ctx.get("compress", True))
                broot = ctx.get("backup_root")
                return self._propose(
                    kind="fs_backup",
                    target_path=str(src),
                    summary=f"Create {'compressed ZIP' if compress else 'folder'} verified backup of `{src}` (with SHA-256 manifest)",
                    payload={"compress": compress, "backup_root": broot, "label": str(ctx.get("label") or "")},
                )
            if intent == "fs_verify_backup":
                res = self._docs.verify_backup(str(ctx.get("path") or ""))
                msg = (
                    f"**Backup Integrity (`{res['backup_path']}`):** "
                    + (f"VERIFIED (`{res['verified_files']}` file(s) matched SHA-256)" if res["ok"] else f"ISSUES FOUND (missing: {len(res['missing'])}, corrupted: {len(res['corrupted'])})")
                )
                return AgentResponse(message=msg, agent_id=self.manifest.agent_id, ok=res["ok"], metadata={"fs_backup_verify": res})

            # --- Monitoring & Scheduled Backups ---
            if intent == "fs_watch_start":
                tgt, dec = self._core._require("watch_start", self._core.resolve_path(str(ctx.get("path") or cwd)))
                return self._propose(
                    kind="fs_watch_start",
                    target_path=str(tgt),
                    summary=f"Start real-time directory monitoring (`watchdog`) on `{tgt}`",
                    payload={"recursive": bool(ctx.get("recursive", True))},
                    access_note=dec.reason,
                )
            if intent == "fs_watch_stop":
                res = self._monitor.stop_watch(ctx.get("path"))
                return AgentResponse(
                    message="Stopped directory watch(es): " + (", ".join(f"`{p}`" for p in res["stopped"]) or "none active"),
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )
            if intent == "fs_watch_status":
                st = self._monitor.status()
                lines = [
                    f"**File Monitor Status:** `{len(st['watched_dirs'])}` active watch(es) · `{len(st['scheduled_backups'])}` scheduled backup(s)",
                ]
                for wd in st["watched_dirs"]:
                    lines.append(f"• Watching: `{wd}`")
                for ev in st["recent_events"][:6]:
                    lines.append(f"• `[{ev['event_type']}]` `{ev['src_path']}`")
                return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True, metadata={"fs_monitor": st})
            if intent == "fs_schedule_backup":
                tgt, dec = self._core._require("schedule_backup", self._core.resolve_path(str(ctx.get("path") or cwd)))
                mins = int(ctx.get("interval_minutes") or 60)
                return self._propose(
                    kind="fs_schedule_backup",
                    target_path=str(tgt),
                    summary=f"Schedule automatic backup of `{tgt}` every `{mins}` minute(s)",
                    payload={"interval_minutes": mins, "compress": bool(ctx.get("compress", True))},
                    access_note=dec.reason,
                )

        except AmbiguousPathError as exc:
            sub_map = {
                "fs_list": "ls",
                "fs_open_explorer": "explorer",
                "fs_open_file": "open",
                "fs_read_file": "read",
                "fs_preview": "preview",
                "fs_summarize": "summarize",
                "fs_metadata": "info",
                "fs_folder_stats": "stats",
                "fs_delete_recycle": "delete",
                "fs_duplicate": "duplicate",
                "fs_backup": "backup",
                "fs_organize": "organize",
                "fs_watch_start": "watch",
            }
            sub_cmd = sub_map.get(intent, "open")
            lines = [f"Found **{len(exc.candidates)}** matches for `{exc.query}` across your PC — pick one:"]
            chips: list[str] = []
            for idx, c in enumerate(exc.candidates[:6], start=1):
                cpath = str(getattr(c, "path", c))
                lines.append(f"{idx}. `{cpath}`")
                if len(chips) < 4:
                    chips.append(f'/fs {sub_cmd} "{cpath}"')
            return AgentResponse(
                message="\n".join(lines),
                agent_id=self.manifest.agent_id,
                trace=[f"FileSystem: Ambiguous global path '{exc.query}' ({len(exc.candidates)} matches)"],
                ok=False,
                metadata={"quick_chips": chips} if chips else {},
            )

        except FileSystemError as exc:
            is_l3 = "level 3" in str(exc).lower() or "blocked" in str(exc).lower()
            self._audit.record(
                action_type=intent,
                target_path=str(ctx.get("path") or ctx.get("src") or cwd),
                risk_tier=RiskTier.TIER_2_DENIED.value if is_l3 else RiskTier.TIER_0_READ_ONLY.value,
                decision="level3_blocked" if is_l3 else "failed",
                outcome=str(exc)[:200],
                agent_id=self.manifest.agent_id,
            )
            if is_l3:
                return AgentResponse(
                    message=(
                        f"{exc}\n\n"
                        "*Level 3 paths (Windows system folders, Program Files, browser credentials, and `.ssh`) "
                        "stay permanently protected so no AI or voice command can damage your OS or expose secrets.*"
                    ),
                    agent_id=self.manifest.agent_id,
                    trace=["FileAccessPolicy: LEVEL 3 BLOCKED"],
                    ok=False,
                    metadata={"quick_chips": ["/fs ls Downloads", "/fs ls D:\\", "/fs policy"]},
                )
            return AgentResponse(
                message=str(exc),
                agent_id=self.manifest.agent_id,
                trace=["FileAccessPolicy: ERROR"],
                ok=False,
            )

        return AgentResponse(
            message=f"FileSystemAgent does not recognize intent `{intent}`.",
            agent_id=self.manifest.agent_id,
            ok=False,
        )

    def _propose(
        self,
        *,
        kind: str,
        target_path: str,
        summary: str,
        payload: dict[str, Any],
        custom_message: str = "",
        access_note: str = "",
    ) -> AgentResponse:
        proposal = ActionProposal(
            kind=kind,  # type: ignore[arg-type]
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=target_path,
            summary=summary,
            app_target="filesystem",
            payload=payload,
        )
        msg = custom_message or f"**Level 2 Approval Required:** {summary}\nClick **Approve** below to execute."
        trace = [f"FileAccessPolicy: Level 2 Approval Required ({kind})"]
        if access_note:
            trace.append(access_note)
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=trace,
            proposal=proposal,
            ok=True,
        )

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Execute an explicitly approved Level 2 operation after re-verifying FileAccessPolicy."""
        kind = proposal.kind
        payload = proposal.payload or {}
        target = proposal.target_path

        try:
            if kind == "fs_create_file":
                res = self._core.create_file(
                    target,
                    content=str(payload.get("content") or ""),
                    template=payload.get("template"),
                    overwrite=bool(payload.get("overwrite", False)),
                    title=str(payload.get("title") or ""),
                )
                self._log_approved(kind, res["path"], "created")
                return AgentResponse(message=f"Created `{res['path']}` ({_human_size(res['size'])}).", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_create_dir":
                res = self._core.create_directory(target)
                self._log_approved(kind, res["path"], "created")
                return AgentResponse(message=f"Created folder `{res['path']}`.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_edit_file":
                res = self._core.edit_file(
                    target,
                    mode=str(payload.get("mode") or "rewrite"),
                    content=str(payload.get("content") or ""),
                    find_text=str(payload.get("find_text") or ""),
                    replace_text=str(payload.get("replace_text") or ""),
                    start_line=payload.get("start_line"),
                    end_line=payload.get("end_line"),
                )
                self._log_approved(kind, res["path"], f"edited:{res['version_id']}")
                ver_note = f" · saved version `{res['version_id']}`" if res.get("version_id") else ""
                return AgentResponse(
                    message=f"Saved changes to `{res['path']}`{ver_note}.\n" + (f"```diff\n{res['diff'][:1000]}\n```" if res.get("diff") else ""),
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_allow_folder_access":
                ok_grant, msg_grant = self.fs_policy.grant_session_folder_access(target)
                if not ok_grant:
                    return AgentResponse(message=msg_grant, agent_id=self.manifest.agent_id, ok=False)
                self._log_approved(kind, target, "session_access_granted")
                follow = str(payload.get("follow_action") or "list")
                if follow == "preview":
                    resp = self._handle_preview(target)
                    resp.message = f"{msg_grant}\n\n{resp.message}"
                    return resp
                resp = self._handle_list(
                    target,
                    show_hidden=bool(payload.get("show_hidden", False)),
                    sort_by=str(payload.get("sort_by") or "name"),
                    record_history=True,
                )
                resp.message = f"{msg_grant}\n\n{resp.message}"
                return resp

            if kind == "fs_undo":
                res = self._core.undo_last_operation()
                self._log_approved(kind, target, f"reverted:{res['reverted_steps']}")
                return AgentResponse(
                    message=f"Undone: **{res['undone_summary']}** (`{res['reverted_steps']}` step(s) reverted).",
                    agent_id=self.manifest.agent_id,
                    ok=res["ok"],
                )

            if kind == "fs_restore_version":
                res = self._core.restore_version(str(payload.get("version_id") or ""))
                self._log_approved(kind, res["restored_path"], "restored")
                return AgentResponse(
                    message=f"Restored `{res['restored_path']}` to version `{res['version_id']}`.",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_rename":
                res = self._core.rename_path(target, str(payload.get("new_name") or ""))
                self._log_approved(kind, res["new_path"], "renamed")
                return AgentResponse(message=f"Renamed `{res['old_path']}` → `{res['new_path']}`.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_copy":
                res = self._core.copy_paths(list(payload.get("sources") or []), str(payload.get("dest") or target), overwrite=bool(payload.get("overwrite", False)))
                self._log_approved(kind, res["dest_dir"], f"copied:{len(res['copied'])}")
                return AgentResponse(
                    message=f"Copied & verified `{len(res['copied'])}` item(s) into `{res['dest_dir']}`.",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_move":
                res = self._core.move_paths(list(payload.get("sources") or []), str(payload.get("dest") or target), overwrite=bool(payload.get("overwrite", False)))
                self._log_approved(kind, res["dest_dir"], f"moved:{len(res['moved'])}")
                return AgentResponse(
                    message=f"Moved `{len(res['moved'])}` item(s) into `{res['dest_dir']}` (undoable via `/fs undo`).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_duplicate":
                res = self._core.duplicate_path(target)
                self._log_approved(kind, res["dst"], "duplicated")
                return AgentResponse(message=f"Duplicated `{res['src']}` → `{res['dst']}`.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_delete_recycle":
                res = self._core.delete_to_recycle_bin(list(payload.get("paths") or [target]))
                self._log_approved(kind, target, f"recycled:{len(res['recycled'])}")
                err_txt = ("\nErrors: " + "; ".join(res["errors"])) if res["errors"] else ""
                return AgentResponse(
                    message=f"Moved `{len(res['recycled'])}` item(s) safely to the **Windows Recycle Bin**.{err_txt}",
                    agent_id=self.manifest.agent_id,
                    ok=res["ok"],
                )

            if kind == "fs_restore_recycle":
                res = self._core.restore_from_recycle_bin(str(payload.get("query") or target))
                self._log_approved(kind, res["restored"], "restored_recycle")
                return AgentResponse(message=f"Restored `{res['restored']}` from the Recycle Bin.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_organize":
                res = self._search.execute_organize_plan(dict(payload.get("plan") or {}))
                self._log_approved(kind, target, f"organized:{res['moved_count']}")
                return AgentResponse(
                    message=f"Organized `{res['moved_count']}` file(s) cleanly (reversible via `/fs undo`).",
                    agent_id=self.manifest.agent_id,
                    ok=res["ok"],
                )

            if kind == "fs_bulk_rename":
                res = self._search.execute_bulk_rename(dict(payload.get("plan") or {}))
                self._log_approved(kind, target, f"bulk_renamed:{res['renamed_count']}")
                return AgentResponse(
                    message=f"Bulk renamed `{res['renamed_count']}` file(s) (reversible via `/fs undo`).",
                    agent_id=self.manifest.agent_id,
                    ok=res["ok"],
                )

            if kind == "fs_batch_replace":
                res = self._search.batch_text_replace(
                    target,
                    str(payload.get("find_text") or ""),
                    str(payload.get("replace_text") or ""),
                    extensions=payload.get("extensions"),
                    dry_run=False,
                )
                self._log_approved(kind, target, f"batch_replaced:{res['files_matched']}")
                return AgentResponse(
                    message=f"Replaced `{res['total_occurrences']}` occurrence(s) across `{res['files_matched']}` file(s) (snapshots saved).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_archive_create":
                res = self._docs.create_archive(list(payload.get("sources") or []), target, fmt=str(payload.get("fmt") or "zip"))
                self._log_approved(kind, res["archive"], f"archived:{res['files_added']}")
                return AgentResponse(
                    message=f"Created archive `{res['archive']}` ({res['files_added']} file(s) · {res['compressed_human']} · {res['compression_ratio_pct']}% saved).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_archive_extract":
                res = self._docs.extract_archive(str(payload.get("archive") or ""), target, members=payload.get("members"))
                self._log_approved(kind, res["dest_dir"], f"extracted:{res['extracted_count']}")
                return AgentResponse(
                    message=f"Extracted `{res['extracted_count']}` item(s) into `{res['dest_dir']}`.",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_convert":
                res = self._docs.convert_file(
                    str(payload.get("src") or ""),
                    str(payload.get("target_ext") or ""),
                    dest_dir=payload.get("dest_dir"),
                )
                self._log_approved(kind, res["dst"], "converted")
                return AgentResponse(
                    message=f"Converted `{Path(res['src']).name}` → `{res['dst']}` ({res['size_human']}; original preserved).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_backup":
                res = self._docs.create_backup(
                    target,
                    backup_root=payload.get("backup_root"),
                    compress=bool(payload.get("compress", True)),
                    label=str(payload.get("label") or ""),
                )
                self._log_approved(kind, res["backup_path"], f"backup:{res['file_count']}")
                return AgentResponse(
                    message=f"Created verified backup `{res['backup_path']}` ({res['file_count']} file(s) · {res['size_human']} · SHA-256 manifest embedded).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                    metadata={"fs_backup": res},
                )

            if kind == "fs_attrib":
                res = self._core.set_attributes(target, hidden=payload.get("hidden"), readonly=payload.get("readonly"))
                self._log_approved(kind, res["path"], "attrib_updated")
                return AgentResponse(message=f"Updated attributes on `{res['path']}`: {res['flags']}", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_shortcut":
                res = self._core.create_shortcut(str(payload.get("target") or ""), target)
                self._log_approved(kind, res["shortcut"], "shortcut_created")
                return AgentResponse(message=f"Created shortcut `{res['shortcut']}` → `{res['target']}`.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_watch_start":
                res = self._monitor.start_watch(target, recursive=bool(payload.get("recursive", True)))
                self._log_approved(kind, res["watching"], "watch_started")
                return AgentResponse(message=f"Now monitoring `{res['watching']}` for live file changes.", agent_id=self.manifest.agent_id, ok=True)

            if kind == "fs_schedule_backup":
                res = self._monitor.schedule_backup(
                    target,
                    interval_minutes=int(payload.get("interval_minutes") or 60),
                    compress=bool(payload.get("compress", True)),
                )
                self._log_approved(kind, res["source"], f"scheduled:{res['interval_minutes']}m")
                return AgentResponse(
                    message=f"Scheduled recurring backup of `{res['source']}` every `{res['interval_minutes']}` minute(s).",
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )

            if kind == "fs_close_window":
                res = self._core.close_window(str(payload.get("query") or target))
                self._log_approved(kind, target, "window_closed")
                return AgentResponse(
                    message="Closed window(s): " + ", ".join(f"`{w}`" for w in res["closed_windows"]),
                    agent_id=self.manifest.agent_id,
                    ok=True,
                )
        except AmbiguousPathError as exc:
            sub_map = {
                "fs_list": "ls",
                "fs_open_explorer": "explorer",
                "fs_open_file": "open",
                "fs_read_file": "read",
                "fs_preview": "preview",
                "fs_summarize": "summarize",
                "fs_metadata": "info",
                "fs_folder_stats": "stats",
                "fs_delete_recycle": "delete",
                "fs_duplicate": "duplicate",
                "fs_backup": "backup",
                "fs_organize": "organize",
                "fs_watch_start": "watch",
            }
            sub_cmd = sub_map.get(intent, "open")
            lines = [f"Found **{len(exc.candidates)}** matches for `{exc.query}` across your PC — pick one:"]
            chips: list[str] = []
            for idx, c in enumerate(exc.candidates[:6], start=1):
                cpath = str(getattr(c, "path", c))
                lines.append(f"{idx}. `{cpath}`")
                if len(chips) < 4:
                    chips.append(f'/fs {sub_cmd} "{cpath}"')
            return AgentResponse(
                message="\n".join(lines),
                agent_id=self.manifest.agent_id,
                trace=[f"FileSystem: Ambiguous global path '{exc.query}' ({len(exc.candidates)} matches)"],
                ok=False,
                metadata={"quick_chips": chips} if chips else {},
            )

        except FileSystemError as exc:
            self._audit.record(
                action_type=kind,
                target_path=target,
                risk_tier=RiskTier.TIER_2_DENIED.value,
                decision="denied_on_exec",
                outcome=str(exc)[:200],
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(message=f"Blocked or failed: {exc}", agent_id=self.manifest.agent_id, ok=False)

        return AgentResponse(message=f"Unsupported confirmed proposal kind `{kind}`.", agent_id=self.manifest.agent_id, ok=False)

    def _log_approved(self, action_type: str, target_path: str, outcome: str) -> None:
        self._audit.record(
            action_type=action_type,
            target_path=target_path,
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
            decision="approved",
            outcome=outcome,
            agent_id=self.manifest.agent_id,
        )

    # --- Read-Only Handlers ---

    def _handle_policy_status(self) -> AgentResponse:
        s = self._fs_policy.get_policy_summary()
        l1 = ", ".join(f"`{p}`" for p in s["level_1_allowed_roots"][:8])  # type: ignore[index]
        msg = (
            "**File System 3-Level Access Policy (Enforced at Tool Layer):**\n"
            f"• **Level 1 — Allowed (Default):** {l1}\n"
            "• **Level 2 — Approval Required (Restricted):** Sensitive user folders (`.env`, private folders, approved AppData exceptions), "
            "all edits, overwrites, bulk ops, moves/copies/renames, archives, conversions, backups & Recycle Bin deletions.\n"
            "• **Level 3 — Blocked (Never Access):** `C:\\Windows`, `System32`, `SysWOW64`, `WinSxS`, `Program Files`, `ProgramData`, "
            "`Recovery`, `System Volume Information`, `$Recycle.Bin`, default `AppData`, browser credentials, `.ssh`/`.aws`, and symlink/junction escapes."
        )
        return AgentResponse(message=msg, agent_id=self.manifest.agent_id, trace=["FileAccessPolicy: 3-Level Summary"], ok=True, metadata={"fs_policy": s})

    def _handle_drives(self) -> AgentResponse:
        drives = self._core.list_drives()
        lines = [f"**Available Drives ({len(drives)}):**"]
        for d in drives:
            warn = " `[LOW SPACE]`" if d["low_storage"] else ""
            lines.append(
                f"• `{d['drive']}` *({d['drive_type']} · {d['fstype']})* — **{d['free_gb']} GB free** / {d['total_gb']} GB ({d['used_pct']}% used){warn}"
            )
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Listed {len(drives)} drive(s)"],
            ok=True,
            metadata={"fs_drives": drives},
        )

    def _handle_list(self, raw_path: str, *, show_hidden: bool = False, sort_by: str = "name", record_history: bool = True) -> AgentResponse:
        resolved = self._core.resolve_path(raw_path, kind_hint="dir")
        dec = self.fs_policy.classify_path(resolved)
        if dec.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED and dec.canonical_path:
            return self._propose(
                kind="fs_allow_folder_access",
                target_path=dec.canonical_path,
                summary=f"Allow session access to Level 2 folder `{dec.canonical_path}` and list its contents",
                payload={"follow_action": "list", "show_hidden": show_hidden, "sort_by": sort_by},
                custom_message=(
                    f"`{dec.canonical_path}` is protected under **Level 2 (Approval Required)**: {dec.reason}\n\n"
                    "Do you really want to allow Sidekick to open this folder? Say **Yes, allow** or click **Allow** below."
                ),
                access_note=dec.reason,
            )
        listing = self._core.list_directory(raw_path, show_hidden=show_hidden, sort_by=sort_by, record_history=record_history)
        lvl_tag = "L1 Allowed" if listing["access_level"] == AccessLevel.LEVEL_1_ALLOWED.value else "L2 Restricted"
        lines = [f"**Folder (`{listing['path']}` · {listing['total_entries']} items · `{lvl_tag}`):**"]
        for e in listing["entries"][:12]:
            tag = "[DIR]" if e["is_dir"] else "[FILE]"
            lines.append(f"• `{tag}` `{e['name']}` ({e['size_human']})")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Listed {listing['path']}"],
            ok=True,
            metadata={"fs_listing": listing, "workspace_path": listing["path"]},
        )

    def _handle_bookmarks(self) -> AgentResponse:
        bm = self._core.state.get_bookmarks()
        freq = self._core.state.get_frequent_folders(5)
        rec = self._core.state.get_recent_locations(6)
        lines = ["**Bookmarks & Frequent Folders:**"]
        if bm:
            lines.append("• **Bookmarks:** " + ", ".join(f"`@{k}` → `{v}`" for k, v in bm.items()))
        if freq:
            lines.append("• **Frequent:** " + ", ".join(f"`{p}` ({c}×)" for p, c in freq))
        if rec:
            lines.append("• **Recent:** " + ", ".join(f"`{p}`" for p in rec[:4]))
        return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True)

    def _handle_search(self, ctx: dict[str, Any]) -> AgentResponse:
        res = self._search.search_files(
            roots=ctx.get("roots"),
            name_query=str(ctx.get("name_query") or ""),
            wildcard=str(ctx.get("wildcard") or ""),
            regex_pattern=str(ctx.get("regex_pattern") or ""),
            extensions=ctx.get("extensions"),
            category=str(ctx.get("category") or ""),
            content_keyword=str(ctx.get("content_keyword") or ""),
            min_size_bytes=ctx.get("min_size_bytes"),
            max_size_bytes=ctx.get("max_size_bytes"),
            modified_within_days=ctx.get("modified_within_days"),
            created_within_days=ctx.get("created_within_days"),
            empty_files_only=bool(ctx.get("empty_files_only", False)),
            empty_dirs_only=bool(ctx.get("empty_dirs_only", False)),
            broken_links_only=bool(ctx.get("broken_links_only", False)),
            include_dirs=bool(ctx.get("include_dirs", False)),
            similar_to=str(ctx.get("similar_to") or ""),
            limit=int(ctx.get("limit") or 30),
        )
        if res["count"] == 0:
            return AgentResponse(
                message=f"No matching files found across {', '.join(f'`{r}`' for r in res['roots'][:4])} (scanned `{res['scanned_files']}` files).",
                agent_id=self.manifest.agent_id,
                ok=True,
                metadata={"fs_search": res},
            )
        lines = [f"**File Search Results ({res['count']} match(es)):**"]
        for m in res["matches"][:12]:
            snip = f" — *\"{m['snippet'][:80]}\"*" if m.get("snippet") else ""
            lines.append(f"• `{m['path']}` ({m.get('size_human', '—')} · {m.get('modified', '')[:10]}){snip}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Found {res['count']} match(es)"],
            ok=True,
            metadata={"fs_search": res},
        )

    def _handle_duplicates(self, ctx: dict[str, Any], cwd: str) -> AgentResponse:
        roots = list(ctx.get("roots") or [str(ctx.get("path") or cwd)])
        res = self._search.find_duplicates(roots, category=str(ctx.get("category") or ""), extensions=ctx.get("extensions"))
        if res["group_count"] == 0:
            return AgentResponse(
                message=f"No duplicate files found in {', '.join(f'`{r}`' for r in res['roots'])} (scanned `{res['scanned_files']}` files).",
                agent_id=self.manifest.agent_id,
                ok=True,
                metadata={"fs_duplicates": res},
            )
        lines = [f"**Duplicate Files Found (`{res['group_count']}` group(s) · `{res['reclaimable_human']}` reclaimable):**"]
        for g in res["groups"][:8]:
            dups = ", ".join(f"`{Path(d).name}`" for d in g["duplicates"][:3])
            lines.append(f"• Keep `{g['keep']}` ({g['size_human']}) — duplicates: {dups}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Found {res['group_count']} duplicate group(s)"],
            ok=True,
            metadata={"fs_duplicates": res},
        )

    def _handle_metadata(self, raw_path: str) -> AgentResponse:
        m = self._core.get_metadata(raw_path)
        lines = [
            f"**Metadata (`{m['path']}`):**",
            f"• **Type:** `{m['mime_type']}` · **Size:** `{m['size_human']}` · **Access:** `{m['access_level']}`",
            f"• **Created:** `{m['created']}` · **Modified:** `{m['modified']}`",
            f"• **Flags:** Hidden=`{m['hidden']}` · Read-Only=`{m['readonly']}`",
        ]
        if m.get("sha256"):
            lines.append(f"• **SHA-256:** `{m['sha256']}`")
            lines.append(f"• **MD5:** `{m['md5']}`")
        if m.get("corruption_warning"):
            lines.append(f"• **Warning:** {m['corruption_warning']}")
        return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True, metadata={"fs_metadata": m})

    def _handle_folder_stats(self, raw_path: str) -> AgentResponse:
        st = self._core.folder_stats(raw_path)
        exts = ", ".join(f"`{e['ext']}` ({e['count']}, {e['size_human']})" for e in st["top_extensions"][:5])
        lines = [
            f"**Folder Stats (`{st['path']}`):** `{st['total_human']}` across `{st['file_count']}` file(s) & `{st['dir_count']}` subfolder(s)",
            f"• **Top Extensions:** {exts or 'none'}",
        ]
        if st["largest_files"]:
            lines.append("• **Largest:** " + ", ".join(f"`{Path(f['path']).name}` ({f['size_human']})" for f in st["largest_files"][:3]))
        return AgentResponse(message="\n".join(lines), agent_id=self.manifest.agent_id, ok=True, metadata={"fs_folder_stats": st})

    def _handle_storage(self, raw_path: str | None) -> AgentResponse:
        rep = self._core.storage_report(raw_path)
        lines = [f"**Storage & Disk Report (Scope: `{rep['scope']}`):**"]
        for d in rep["drives"]:
            warn = " `[LOW]`" if d["low_storage"] else ""
            lines.append(f"• `{d['drive']}` — **{d['free_gb']} GB free** / {d['total_gb']} GB ({d['used_pct']}% used){warn}")
        if rep["largest_folders"]:
            lines.append("\n**Largest Folders:**")
            for lf in rep["largest_folders"][:5]:
                lines.append(f"• `{lf['path']}` — {lf['size_human']}")
        if rep["temp_files_count"]:
            lines.append(f"\n• **Cleanup hint:** Found `{rep['temp_files_count']}` temp/backup file(s) ({rep['temp_files_human']}).")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=["FileSystem: Storage report generated"],
            ok=True,
            metadata={"fs_storage": rep},
        )

    def _handle_preview(self, raw_path: str) -> AgentResponse:
        ex = self._docs.extract_content(raw_path)
        body = (ex.get("text") or "(No text extracted)").strip()[:1500]
        extra = ""
        if ex["kind"] == "pdf":
            extra = f" · `{ex['pages']}` page(s)"
        elif ex["kind"] == "image":
            extra = f" · `{ex['width']}×{ex['height']} {ex['format']}`"
        elif ex["kind"] == "xlsx":
            extra = f" · sheets: `{', '.join(ex['sheets'])}`"
        elif ex["kind"] == "pptx":
            extra = f" · `{ex['slides']}` slide(s)"
        elif ex["kind"] == "json" and ex.get("schema_summary"):
            extra = f" · {ex['schema_summary']}"
        return AgentResponse(
            message=f"**Preview (`{Path(ex['path']).name}` · {ex['kind'].upper()}{extra} · {ex['size_human']}):**\n```\n{body}\n```",
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Extracted {ex['kind']} content"],
            ok=True,
            metadata={"fs_preview": ex},
        )

    def _handle_summarize(self, event: AgentEvent, raw_path: str, *, category: str = "") -> AgentResponse:
        target = Path(self._core.resolve_path(raw_path))
        self._core._require("preview", str(target))
        chunks: list[str] = []
        label = target.name
        if target.is_dir():
            exts = {".pdf"} if category == "pdf" else {".pdf", ".docx", ".txt", ".md", ".pptx", ".xlsx", ".py"}
            files = [p for p in sorted(target.iterdir()) if p.is_file() and p.suffix.lower() in exts][:6]
            if not files:
                return AgentResponse(message=f"No supported documents found in `{target}` to summarize.", agent_id=self.manifest.agent_id, ok=False)
            for f in files:
                try:
                    ex = self._docs.extract_content(str(f), max_chars=2500, run_ocr=False)
                    chunks.append(f"### {f.name} ({ex['kind']})\n{ex['text'][:2000]}")
                except Exception:
                    continue
            label = f"{target.name} ({len(chunks)} file(s))"
        else:
            ex = self._docs.extract_content(str(target), max_chars=8000)
            chunks.append(f"### {target.name} ({ex['kind']})\n{ex['text']}")

        combined = "\n\n".join(chunks)
        summary = combined[:1200]
        model_used = "local-rules"
        is_local = True
        routing_reason = "extract_fallback"
        if self._model_router is not None:
            m = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=f"Summarize the following local file content (`{label}`) concisely in clear bullet points:\n\n{combined[:8000]}",
                    folder_path=str(target if target.is_dir() else target.parent),
                    mode=event.mode,
                    system_hint="You are Sidekick's Document Summarizer. Ground every bullet strictly in the extracted content.",
                )
            )
            if m.model_used != "unavailable" and m.text.strip():
                summary = m.text.strip()
                model_used = m.model_used
                is_local = m.is_local
                routing_reason = m.routing_reason

        return AgentResponse(
            message=f"**Summary (`{label}`):**\n\n{summary}",
            agent_id=self.manifest.agent_id,
            trace=[f"FileSystem: Summarized {label}", f"ModelRouter: {model_used} ({routing_reason})"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            ok=True,
        )

    def _handle_compare_docs(self, event: AgentEvent, raw_p1: str, raw_p2: str) -> AgentResponse:
        ex1 = self._docs.extract_content(raw_p1, max_chars=4500)
        ex2 = self._docs.extract_content(raw_p2, max_chars=4500)
        summary = f"Document 1 (`{Path(ex1['path']).name}`): {len(ex1['text'])} chars · Document 2 (`{Path(ex2['path']).name}`): {len(ex2['text'])} chars."
        model_used = "local-rules"
        is_local = True
        routing_reason = "compare_fallback"
        if self._model_router is not None:
            m = self._model_router.infer(
                ModelRequest(
                    task_type="chat",
                    prompt=(
                        f"Compare these two local documents concisely (key similarities, differences, and missing sections):\n\n"
                        f"--- Document A: {Path(ex1['path']).name} ---\n{ex1['text'][:3800]}\n\n"
                        f"--- Document B: {Path(ex2['path']).name} ---\n{ex2['text'][:3800]}"
                    ),
                    mode=event.mode,
                    system_hint="You are Sidekick's Document Comparator. Be precise and concise.",
                )
            )
            if m.model_used != "unavailable" and m.text.strip():
                summary = m.text.strip()
                model_used = m.model_used
                is_local = m.is_local
                routing_reason = m.routing_reason
        return AgentResponse(
            message=f"**Document Comparison (`{Path(ex1['path']).name}` vs `{Path(ex2['path']).name}`):**\n\n{summary}",
            agent_id=self.manifest.agent_id,
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            ok=True,
        )

    def _handle_ask_file(self, event: AgentEvent, raw_path: str, question: str) -> AgentResponse:
        ex = self._docs.extract_content(raw_path, max_chars=8000)
        answer = ex["text"][:1000]
        model_used = "local-rules"
        is_local = True
        routing_reason = "extract_fallback"
        if self._model_router is not None:
            is_code = Path(ex["path"]).suffix.lower() in {".py", ".js", ".ts", ".json", ".yaml", ".yml", ".html", ".css"}
            m = self._model_router.infer(
                ModelRequest(
                    task_type="code" if is_code else "chat",
                    prompt=f"Question about local file `{Path(ex['path']).name}`: {question or 'Explain this file clearly.'}\n\nFile Content:\n{ex['text'][:7000]}",
                    folder_path=str(Path(ex["path"]).parent),
                    mode=event.mode,
                )
            )
            if m.model_used != "unavailable" and m.text.strip():
                answer = m.text.strip()
                model_used = m.model_used
                is_local = m.is_local
                routing_reason = m.routing_reason
        return AgentResponse(
            message=f"**Analysis (`{Path(ex['path']).name}`):**\n\n{answer}",
            agent_id=self.manifest.agent_id,
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            ok=True,
        )
