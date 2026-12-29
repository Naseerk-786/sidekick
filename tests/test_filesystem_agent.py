"""Comprehensive tests for Sidekick's 3-Access-Level File Explorer & File System Agent."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.filesystem_agent import FileSystemAgent
from app import build_application
from core.config import DEFAULT_CONFIG_PATH, SidekickConfig, load_config
from core.contracts import ActionProposal, AgentEvent, AgentResponse, ModelRequest, ModelResponse, RiskTier
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from filesystem.fs_core import FileSystemCore, FileSystemError
from filesystem.fs_docs_media import FileDocsMediaService
from filesystem.fs_monitor import FileMonitorService
from filesystem.fs_search_org import FileSearchOrganizer
from filesystem.fs_state import FileSystemState
from security.audit_log import AuditLogger
from security.fs_policy import AccessLevel, FileAccessPolicy
from ui.cards import FileExplorerCard, StorageReportCard
from ui.sidebar import SidekickShell


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


class _FakeFSRouter(BaseModelRouter):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            text="• Key summary grounded in local document content.",
            model_used="qwen3:4b",
            is_local=True,
            routing_reason="local_ollama",
        )


@pytest.fixture
def d_sandbox() -> Path:
    """Provide an isolated temporary directory on D:\\ (outside C:\\Users\\...\\AppData) so AppData stays Level 3 blocked."""
    base = ROOT_DIR / ".pytest_fs_sandbox"
    base.mkdir(exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="fs_", dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)
        try:
            if base.exists() and not any(base.iterdir()):
                base.rmdir()
        except OSError:
            pass


def _make_fs_stack(sandbox: Path):
    work = sandbox / "work"
    work.mkdir()
    private_dir = work / "private_vault"
    private_dir.mkdir()
    approved_ad = Path(os.path.expandvars(r"%LOCALAPPDATA%\Sidekick\approved_test_sandbox"))
    backups_dir = sandbox / "backups"
    backups_dir.mkdir()

    fs_policy = FileAccessPolicy(
        allowed_roots=[str(work), str(backups_dir)],
        personal_folders=[str(work)],
        private_folders=[str(private_dir)],
        approved_appdata_exceptions=[str(approved_ad)],
        allow_dynamic_data_drives=False,
    )
    state = FileSystemState(sandbox / "fs_state.json", sandbox / "fs_versions", default_cwd=str(work))
    core = FileSystemCore(fs_policy, state)
    search_org = FileSearchOrganizer(core)
    docs_media = FileDocsMediaService(core, default_backups_dir=str(backups_dir))
    bus = EventBus()
    monitor = FileMonitorService(core, docs_media, event_bus=bus)
    audit = AuditLogger(sandbox / "fs_audit.jsonl")
    router = _FakeFSRouter()
    agent = FileSystemAgent(
        fs_policy,
        audit,
        core=core,
        search_org=search_org,
        docs_media=docs_media,
        monitor=monitor,
        model_router=router,
    )
    reg = PluginRegistry({"agents": {"filesystem": True}})
    reg.register_agent(agent)
    coord = RuleCoordinator(reg, audit, default_root=str(work), event_bus=bus)
    return work, private_dir, backups_dir, fs_policy, core, search_org, docs_media, monitor, agent, coord, router


def test_three_access_levels_central_enforcement_and_junction_escape(d_sandbox: Path) -> None:
    work, private_dir, _bk, fs_policy, core, _so, _dm, monitor, agent, coord, _rt = _make_fs_stack(d_sandbox)
    try:
        # 1. LEVEL 3 — BLOCKED (all 12 strict Windows system directories + drive system dirs + AppData + secrets)
        level3_targets = [
            r"C:\Windows",
            r"C:\Windows\System32",
            r"C:\Windows\SysWOW64",
            r"C:\Windows\WinSxS",
            r"C:\Windows\SystemApps",
            r"C:\Program Files",
            r"C:\Program Files (x86)",
            r"C:\Program Files\WindowsApps",
            r"C:\ProgramData",
            r"C:\Recovery",
            r"C:\System Volume Information",
            r"C:\$Recycle.Bin",
            r"D:\$Recycle.Bin\secret",
            r"D:\System Volume Information\data",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\User Data\Default\Login Data"),
            os.path.expandvars(r"%APPDATA%\Mozilla\Firefox\Profiles\abc\key4.db"),
            os.path.expandvars(r"%USERPROFILE%\.ssh\id_rsa"),
            os.path.expandvars(r"%USERPROFILE%\AppData\Roaming\SecretApp\cfg.json"),
            r"\\evil-server\share\file.txt",
            r"\\?\C:\Windows\System32",
            str(work / "test.txt:hidden_ads"),
        ]
        for bad in level3_targets:
            for op in ("list", "read", "search", "edit", "delete_recycle"):
                dec = fs_policy.evaluate(op, bad)
                assert dec.allowed is False, f"Expected Level 3 block for {op} on {bad}"
                assert dec.access_level == AccessLevel.LEVEL_3_BLOCKED
                assert dec.risk_tier == RiskTier.TIER_2_DENIED

        # Prohibited permanent-delete / elevation operations always Level 3 blocked
        for bad_op in ("permanent_delete", "format_disk", "take_ownership", "elevate_admin"):
            dec = fs_policy.evaluate(bad_op, str(work / "a.txt"))
            assert dec.allowed is False and dec.access_level == AccessLevel.LEVEL_3_BLOCKED

        # Tool-layer enforcement blocks direct calls & tampered confirmed proposals
        with pytest.raises(FileSystemError):
            core.list_directory(r"C:\Windows\System32")
        tampered = ActionProposal(
            kind="fs_create_file",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=r"C:\Windows\System32\evil.txt",
            summary="Tampered",
            payload={"content": "bad"},
        )
        r_tamp = agent.execute_confirmed(tampered)
        assert r_tamp.ok is False and "blocked" in r_tamp.message.lower()

        # NTFS Junction inside Level 1 folder pointing into C:\Windows MUST be Level 3 blocked!
        if sys.platform == "win32":
            junc = work / "escape_to_windows"
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junc), r"C:\Windows"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0
            dec_j = fs_policy.evaluate("list", str(junc))
            assert dec_j.allowed is False and dec_j.access_level == AccessLevel.LEVEL_3_BLOCKED

        # 2. LEVEL 1 — ALLOWED (Default) for reads on authorized root
        dec_l1 = fs_policy.evaluate("list", str(work))
        assert dec_l1.allowed is True
        assert dec_l1.access_level == AccessLevel.LEVEL_1_ALLOWED
        assert dec_l1.requires_approval is False

        # 3. LEVEL 2 — APPROVAL REQUIRED for sensitive folders (.env, private) & mutations/bulk/overwrite/delete
        dec_priv = fs_policy.evaluate("read", str(private_dir / "notes.txt"))
        assert dec_priv.allowed is True and dec_priv.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED

        env_dir = work / "env_proj"
        env_dir.mkdir()
        (env_dir / ".env").write_text("KEY=123\n", encoding="utf-8")
        dec_env = fs_policy.evaluate("read", str(env_dir / "app.py"))
        assert dec_env.allowed is True and dec_env.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED

        # Approved AppData exception -> Level 2 Approval Required (NOT Level 3 blocked)
        dec_ad_ok = fs_policy.evaluate("read", os.path.expandvars(r"%LOCALAPPDATA%\Sidekick\approved_test_sandbox\cfg.json"))
        assert dec_ad_ok.allowed is True and dec_ad_ok.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED

        for mut_op in ("create_file", "edit", "move", "copy", "rename", "delete_recycle", "bulk_organize"):
            dec_m = fs_policy.evaluate(mut_op, str(work / "file.txt"))
            assert dec_m.allowed is True
            assert dec_m.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED
            assert dec_m.requires_approval is True
    finally:
        monitor.shutdown()


def test_navigation_creation_editing_versions_undo_and_operations(d_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _qapp()
    work, _priv, _bk, _pol, core, _so, _dm, monitor, _ag, _coord, _rt = _make_fs_stack(d_sandbox)
    try:
        sub = work / "projects"
        sub.mkdir()

        # Navigation history (list -> sub -> back -> forward -> bookmark)
        l1 = core.list_directory(str(work))
        assert l1["path"] == str(work)
        l2 = core.list_directory(str(sub))
        assert l2["path"] == str(sub)
        assert core.state.go_back() == str(work)
        assert core.state.go_forward() == str(sub)
        core.state.add_bookmark("proj", str(sub))
        assert core.resolve_path("@proj") == str(sub)
        assert len(core.list_drives()) >= 1

        # Rich file creation: Python template, JSON, DOCX, XLSX, PPTX, PDF
        py_f = work / "hello.py"
        core.create_file(str(py_f), template="python")
        assert "def main" in py_f.read_text(encoding="utf-8")

        docx_f = work / "report.docx"
        core.create_file(str(docx_f), content="Line one\nLine two", title="Internship Report")
        assert docx_f.is_file() and docx_f.stat().st_size > 100

        xlsx_f = work / "sheet.xlsx"
        core.create_file(str(xlsx_f), content="Name,Score\nAlice,98\nBob,95")
        assert xlsx_f.is_file() and xlsx_f.stat().st_size > 100

        pptx_f = work / "deck.pptx"
        core.create_file(str(pptx_f), content="Agenda overview", title="Sidekick Pitch")
        assert pptx_f.is_file() and pptx_f.stat().st_size > 100

        pdf_f = work / "summary.pdf"
        core.create_file(str(pdf_f), content="Machine learning file management report.", title="ML Summary")
        assert pdf_f.is_file() and pdf_f.read_bytes().startswith(b"%PDF-")

        # Diff preview + Edit + Pre-edit Version Snapshot + Restore Version
        pv = core.preview_edit(str(py_f), mode="replace", find_text="Hello from Sidekick", replace_text="Hello World")
        assert pv["changed"] is True and "+    print(\"Hello World\")" in pv["diff"]

        ed = core.edit_file(str(py_f), mode="replace", find_text="Hello from Sidekick", replace_text="Hello World")
        assert ed["ok"] is True and ed["version_id"]
        assert "Hello World" in py_f.read_text(encoding="utf-8")

        # Undo restores original file content cleanly
        u = core.undo_last_operation()
        assert u["ok"] is True
        assert "Hello from Sidekick" in py_f.read_text(encoding="utf-8")

        # Restore explicit version
        core.edit_file(str(py_f), mode="append", content="# appended line")
        vers = core.state.list_versions(str(py_f))
        assert len(vers) >= 1
        core.restore_version(vers[0]["version_id"])
        assert "# appended line" not in py_f.read_text(encoding="utf-8")

        # Rename + Copy (SHA-256 verified) + Move + Duplicate + Metadata (corruption detection)
        ren = core.rename_path(str(py_f), "app_main.py")
        new_py = Path(ren["new_path"])
        assert new_py.is_file()

        cp = core.copy_paths([str(new_py)], str(sub))
        assert cp["copied"][0]["verified"] is True and len(cp["copied"][0]["sha256"]) == 64

        dup = core.duplicate_path(str(new_py))
        assert Path(dup["dst"]).is_file()

        # Fake corrupted PDF triggers magic-byte warning
        bad_pdf = work / "corrupt.pdf"
        bad_pdf.write_text("not a pdf", encoding="utf-8")
        meta = core.get_metadata(str(bad_pdf))
        assert meta["sha256"] and "do not match" in meta["corruption_warning"]

        # Safe Recycle Bin deletion (mocked native call so real Recycle Bin stays clean)
        recycled_targets: list[str] = []
        monkeypatch.setattr(FileSystemCore, "_send_to_recycle_bin_native", staticmethod(lambda p: recycled_targets.append(str(p))))
        res_del = core.delete_to_recycle_bin([str(bad_pdf)])
        assert res_del["ok"] is True and str(bad_pdf) in recycled_targets

        # Folder stats, storage report, and lock check
        st = core.folder_stats(str(work))
        assert st["file_count"] >= 5
        rep = core.storage_report(str(work))
        assert len(rep["drives"]) >= 1
        lk = core.identify_locking_processes(str(new_py))
        assert lk["readonly"] is False
    finally:
        monitor.shutdown()


def test_search_duplicates_organizer_bulk_rename_and_batch_replace(d_sandbox: Path) -> None:
    _qapp()
    work, _priv, _bk, _pol, core, search_org, _dm, monitor, _ag, _coord, _rt = _make_fs_stack(d_sandbox)
    try:
        # Populate mixed files (PDF with keyword, Python files, screenshots, duplicates, empty file/dir)
        core.create_file(str(work / "ml_paper.pdf"), content="Deep machine learning classifier results.", title="ML Paper")
        (work / "waste_classifier.py").write_text("# waste classification model\nMODE = 'old'\n", encoding="utf-8")
        (work / "helper.py").write_text("MODE = 'old'\n", encoding="utf-8")
        (work / "Screenshot_2026_01.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"A" * 120)
        (work / "Screenshot_copy.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"A" * 120)
        (work / "empty.txt").write_text("", encoding="utf-8")
        (work / "empty_folder").mkdir()

        # Content keyword search inside PDF
        r_pdf = search_org.search_files(roots=[str(work)], extensions=[".pdf"], content_keyword="machine learning")
        assert r_pdf["count"] == 1 and r_pdf["matches"][0]["name"] == "ml_paper.pdf"

        # Name + extension + wildcard + empty checks
        r_py = search_org.search_files(roots=[str(work)], extensions=[".py"], name_query="waste")
        assert r_py["count"] == 1
        r_ef = search_org.search_files(roots=[str(work)], empty_files_only=True)
        assert any(m["name"] == "empty.txt" for m in r_ef["matches"])
        r_ed = search_org.search_files(roots=[str(work)], empty_dirs_only=True)
        assert any(m["name"] == "empty_folder" for m in r_ed["matches"])

        # Duplicate detection (SHA-256)
        dups = search_org.find_duplicates([str(work)], category="image")
        assert dups["group_count"] == 1 and dups["reclaimable_bytes"] == 128

        # Batch text replace preview -> apply -> undo
        br_prev = search_org.batch_text_replace(str(work), "MODE = 'old'", "MODE = 'new'", extensions=[".py"], dry_run=True)
        assert br_prev["files_matched"] == 2
        br_run = search_org.batch_text_replace(str(work), "MODE = 'old'", "MODE = 'new'", extensions=[".py"], dry_run=False)
        assert br_run["files_matched"] == 2
        assert "MODE = 'new'" in (work / "helper.py").read_text(encoding="utf-8")
        core.undo_last_operation()
        assert "MODE = 'old'" in (work / "helper.py").read_text(encoding="utf-8")

        # Organize directory (dry-run -> execute -> atomic undo restores original layout!)
        plan = search_org.plan_organize(str(work), strategy="by_type")
        assert plan["total_moves"] >= 5
        exec_res = search_org.execute_organize_plan(plan)
        assert exec_res["ok"] is True and (work / "PDFs" / "ml_paper.pdf").is_file()
        assert (work / "Images" / "Screenshot_2026_01.png").is_file()
        core.undo_last_operation()
        assert (work / "ml_paper.pdf").is_file()

        # Bulk rename (slugify -> execute -> undo)
        ren_plan = search_org.plan_bulk_rename(str(work), mode="slugify", extensions=[".png"])
        assert ren_plan["count"] >= 1
        search_org.execute_bulk_rename(ren_plan)
        assert (work / "screenshot_2026_01.png").is_file()
        core.undo_last_operation()
        assert (work / "Screenshot_2026_01.png").is_file()
    finally:
        monitor.shutdown()


def test_docs_media_archives_zip_slip_conversions_backups_and_monitor(d_sandbox: Path) -> None:
    _qapp()
    work, _priv, backups_dir, _pol, core, _so, docs_media, monitor, _ag, _coord, _rt = _make_fs_stack(d_sandbox)
    try:
        # Create sample PNG, CSV, MD, DOCX, XLSX, PPTX, PDF, WAV
        from PIL import Image

        png_p = work / "sample.png"
        Image.new("RGB", (64, 48), color=(40, 120, 220)).save(png_p)

        csv_p = work / "data.csv"
        csv_p.write_text("item,qty\napple,10\nbanana,20\n", encoding="utf-8")

        md_p = work / "notes.md"
        md_p.write_text("# Notes\n\n- Bullet one\n- Bullet two\n", encoding="utf-8")

        core.create_file(str(work / "doc.docx"), content="Word paragraph content", title="Doc Test")
        core.create_file(str(work / "slides.pptx"), content="Slide body text", title="Deck")

        # Content extraction
        assert docs_media.extract_content(str(work / "doc.docx"))["kind"] == "docx"
        assert docs_media.extract_content(str(work / "slides.pptx"))["slides"] == 1
        assert docs_media.extract_content(str(csv_p))["headers"] == ["item", "qty"]
        img_ex = docs_media.extract_content(str(png_p), run_ocr=False)
        assert img_ex["width"] == 64 and img_ex["height"] == 48

        # Conversions (originals preserved!)
        c_jpg = docs_media.convert_file(str(png_p), "jpg")
        assert Path(c_jpg["dst"]).is_file() and png_p.is_file()
        c_xlsx = docs_media.convert_file(str(csv_p), "xlsx")
        assert Path(c_xlsx["dst"]).is_file()
        c_csv2 = docs_media.convert_file(c_xlsx["dst"], "csv")
        assert Path(c_csv2["dst"]).is_file()
        c_html = docs_media.convert_file(str(md_p), "html")
        assert "<html" in Path(c_html["dst"]).read_text(encoding="utf-8").lower()
        c_pdf = docs_media.convert_file(str(md_p), "pdf")
        assert Path(c_pdf["dst"]).read_bytes().startswith(b"%PDF-")
        c_txt = docs_media.convert_file(c_pdf["dst"], "txt")
        assert "Bullet one" in Path(c_txt["dst"]).read_text(encoding="utf-8")

        # Audio conversion via FFmpeg (if ffmpeg is available)
        if docs_media._find_cli("ffmpeg"):
            wav_p = work / "tone.wav"
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack("<" + "h" * 1600, *([0] * 1600)))
            c_mp3 = docs_media.convert_file(str(wav_p), "mp3")
            assert Path(c_mp3["dst"]).is_file() and Path(c_mp3["dst"]).stat().st_size > 100

        # Archives: create, browse, verify, extract + Zip-Slip protection
        arc = docs_media.create_archive([str(md_p), str(csv_p)], str(work / "bundle.zip"))
        assert arc["files_added"] == 2
        browsed = docs_media.browse_archive(arc["archive"])
        assert browsed["entry_count"] == 2
        assert docs_media.verify_archive(arc["archive"])["ok"] is True
        ex = docs_media.extract_archive(arc["archive"], str(work / "extracted"))
        assert ex["extracted_count"] == 2 and (work / "extracted" / "notes.md").is_file()

        # Malicious Zip-Slip archive MUST be blocked
        evil_zip = work / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../escaped.txt", "pwned")
        with pytest.raises(FileSystemError, match="Zip-Slip"):
            docs_media.extract_archive(str(evil_zip), str(work / "safe_out"))

        # Verified Backup with SHA-256 manifest
        bk = docs_media.create_backup(str(work / "extracted"), backup_root=str(backups_dir), compress=True)
        assert bk["ok"] is True and bk["file_count"] == 2
        vb = docs_media.verify_backup(bk["backup_path"])
        assert vb["ok"] is True and vb["verified_files"] == 2

        # Watchdog monitor detects live file creation & blocks Level 3 paths
        with pytest.raises(FileSystemError):
            monitor.start_watch(r"C:\Windows")
        w_dir = work / "watched"
        w_dir.mkdir()
        assert monitor.start_watch(str(w_dir))["ok"] is True
        (w_dir / "arrived.txt").write_text("hello", encoding="utf-8")
        for _ in range(15):
            if monitor.status()["recent_events"]:
                break
            time.sleep(0.1)
        assert len(monitor.status()["recent_events"]) >= 1
        assert monitor.stop_watch(str(w_dir))["ok"] is True
    finally:
        monitor.shutdown()


def test_filesystem_agent_coordinator_nl_and_ui_cards(d_sandbox: Path) -> None:
    app = _qapp()
    work, _priv, _bk, _pol, core, _so, _dm, monitor, _ag, coord, router = _make_fs_stack(d_sandbox)
    try:
        (work / "a.txt").write_text("Alpha document about neural nets.", encoding="utf-8")
        (work / "b.txt").write_text("Beta document about neural nets and trees.", encoding="utf-8")
        core.create_file(str(work / "ml.pdf"), content="Machine learning overview.", title="ML")

        def _ask(text: str):
            return coord.handle(AgentEvent(trigger="chat", text=text, workspace_path=str(work)))

        # Slash & NL commands
        r_pol = _ask("show file access policy")
        assert r_pol.ok is True and "Level 3" in r_pol.message

        r_drv = _ask("/fs drives")
        assert r_drv.ok is True and len(r_drv.metadata["fs_drives"]) >= 1

        r_ls = _ask(f'/fs ls "{work}"')
        assert r_ls.ok is True and r_ls.metadata["fs_listing"]["access_level"] == "level_1_allowed"

        r_kw = _ask(f"find every PDF containing machine learning in {work}")
        assert r_kw.ok is True and "ml.pdf" in r_kw.message

        r_sum = _ask(f"summarize all PDFs in {work}")
        assert r_sum.ok is True and r_sum.model_used == "qwen3:4b"
        assert router.requests[-1].task_type == "digest"

        r_cmp = _ask(f'compare "{work / "a.txt"}" and "{work / "b.txt"}"')
        assert r_cmp.ok is True and r_cmp.model_used == "qwen3:4b"

        # Level 2 HITL proposal on backup & organize
        r_bk = _ask("create a backup of this entire project")
        assert r_bk.proposal is not None and r_bk.proposal.kind == "fs_backup"
        assert coord.confirm_action(r_bk.proposal.action_id, approved=True).ok is True

        # Production config wires filesystem agent cleanly and UI renders FileExplorerCard + StorageReportCard
        prod_cfg = load_config(DEFAULT_CONFIG_PATH)
        assert prod_cfg.enabled_plugins.agents.get("filesystem") is True

        cfg_test = SidekickConfig(
            allowed_roots=[str(work)],
            audit_log_path=str(d_sandbox / "app_audit.jsonl"),
            part2_orchestrator={"enabled": False},
            part3_visual={"visual_kb_dir": str(d_sandbox / "vkb")},
            part4_voice_afk={"webhook_enabled": False, "notifications_store_path": str(d_sandbox / "n.jsonl")},
            enabled_plugins={"agents": {"workspace": True, "filesystem": True}},
        )
        reg_app, coord_app, _p, _a = build_application(cfg_test)
        assert reg_app.get_agent("filesystem") is not None

        shell = SidekickShell(
            coordinator=coord_app,
            ui_cfg={"drawer_width": 820, "drawer_height": 680, "default_mode": "auto"},
            on_quit_callback=lambda: None,
            event_bus=coord_app._event_bus,
        )
        try:
            shell.toggle_drawer()
            app.processEvents()
            assert set(shell.drawer._nav_items.keys()) == {
                "assistant",
                "workspace",
                "git",
                "scaffold",
                "notifications",
                "status",
            }
            assert shell.drawer._fs_bar.isVisible() is True

            # Render FileExplorerCard & StorageReportCard via _on_response
            emitted: list[str] = []
            fe = FileExplorerCard(r_ls.metadata["fs_listing"])
            fe.command_requested.connect(emitted.append)
            up_btns = [b for b in fe.findChildren(QPushButton) if b.text() == "Up"]
            assert up_btns
            up_btns[0].click()
            assert emitted[-1] == "/fs up"

            rep = core.storage_report(str(work))
            st_card = StorageReportCard(rep)
            assert st_card is not None

            shell.drawer._on_response(
                AgentResponse(
                    message="Listed folder",
                    agent_id="filesystem",
                    ok=True,
                    metadata={"fs_listing": r_ls.metadata["fs_listing"], "fs_storage": rep},
                )
            )
            assert len(shell.drawer.findChildren(FileExplorerCard)) >= 1
            assert len(shell.drawer.findChildren(StorageReportCard)) >= 1
        finally:
            shell.drawer.shutdown()
            shell.hide_drawer()
            shell.pill.close()
            app.processEvents()
    finally:
        monitor.shutdown()
