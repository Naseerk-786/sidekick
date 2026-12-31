"""Tests for Google Drive Desktop OAuth, read/download/summarize, create/upload/edit/organize, and approval-gated sharing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.gdrive_agent import GDriveAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent
from core.event_bus import EventBus
from core.registry import PluginRegistry
from integrations.gdrive_service import (
    GDRIVE_FULL_SCOPE,
    GDriveConnectionStatus,
    GDriveFileItem,
    GDrivePermissionItem,
    GDriveService,
)
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


class _MemoryVault:
    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def load(self, service: str, account: str) -> str | None:
        return self._store.get((service, account))

    def save(self, service: str, account: str, secret_value: str) -> None:
        self._store[(service, account)] = secret_value

    def delete(self, service: str, account: str) -> bool:
        return self._store.pop((service, account), None) is not None


class _FakeDriveAPI:
    """Minimal Drive v3 mock backing list/get/create/update/permissions/about calls."""

    def __init__(self) -> None:
        self.files_db: dict[str, dict[str, Any]] = {
            "f_doc_1": {
                "id": "f_doc_1",
                "name": "ProjectProposal.gdoc",
                "mimeType": "application/vnd.google-apps.document",
                "modifiedTime": "2026-12-31T10:00:00Z",
                "parents": ["root"],
                "webViewLink": "https://docs.google.com/document/d/f_doc_1/edit",
                "shared": False,
                "owners": [{"emailAddress": "owner@example.com"}],
                "_content": b"Project Proposal: Sidekick Desktop Agent with Drive.",
            },
            "f_notes_1": {
                "id": "f_notes_1",
                "name": "notes.md",
                "mimeType": "text/markdown",
                "size": "42",
                "modifiedTime": "2026-12-31T11:00:00Z",
                "parents": ["root"],
                "webViewLink": "https://drive.google.com/file/d/f_notes_1/view",
                "shared": False,
                "owners": [{"emailAddress": "owner@example.com"}],
                "_content": b"# Initial Notes\nHello Drive",
            },
        }
        self.perms_db: dict[str, list[dict[str, Any]]] = {
            "f_doc_1": [{"id": "p_owner", "type": "user", "role": "owner", "emailAddress": "owner@example.com"}],
            "f_notes_1": [{"id": "p_owner", "type": "user", "role": "owner", "emailAddress": "owner@example.com"}],
        }
        self._seq = 10

    def about(self):
        return SimpleNamespace(
            get=lambda **_kw: SimpleNamespace(
                execute=lambda: {
                    "user": {"displayName": "Test User", "emailAddress": "owner@example.com"},
                    "storageQuota": {"usage": str(2 * 1024 ** 3), "limit": str(15 * 1024 ** 3)},
                }
            )
        )

    def files(self):
        api = self

        class _FilesResource:
            def list(self, **kwargs):
                q = str(kwargs.get("q") or "")
                items = [v for v in api.files_db.values() if not v.get("trashed")]
                return SimpleNamespace(execute=lambda: {"files": items})

            def get(self, **kwargs):
                fid = kwargs["fileId"]
                return SimpleNamespace(execute=lambda: dict(api.files_db[fid]))

            def export(self, **kwargs):
                fid = kwargs["fileId"]
                return SimpleNamespace(execute=lambda: api.files_db[fid]["_content"])

            def get_media(self, **kwargs):
                fid = kwargs["fileId"]
                return SimpleNamespace(execute=lambda: api.files_db[fid]["_content"])

            def create(self, **kwargs):
                api._seq += 1
                fid = f"f_new_{api._seq}"
                body = dict(kwargs.get("body") or {})
                rec = {
                    "id": fid,
                    "name": body.get("name", f"item_{fid}"),
                    "mimeType": body.get("mimeType", "text/plain"),
                    "size": "12",
                    "modifiedTime": "2026-12-31T12:00:00Z",
                    "parents": body.get("parents", ["root"]),
                    "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
                    "shared": False,
                    "_content": b"uploaded or created data",
                }
                api.files_db[fid] = rec
                api.perms_db[fid] = [{"id": "p_owner", "type": "user", "role": "owner", "emailAddress": "owner@example.com"}]
                return SimpleNamespace(execute=lambda: dict(rec))

            def update(self, **kwargs):
                fid = kwargs["fileId"]
                rec = api.files_db[fid]
                body = dict(kwargs.get("body") or {})
                for k, v in body.items():
                    rec[k] = v
                if "addParents" in kwargs:
                    rec["parents"] = [kwargs["addParents"]]
                return SimpleNamespace(execute=lambda: dict(rec))

        return _FilesResource()

    def permissions(self):
        api = self

        class _PermsResource:
            def list(self, **kwargs):
                fid = kwargs["fileId"]
                return SimpleNamespace(execute=lambda: {"permissions": list(api.perms_db.get(fid, []))})

            def create(self, **kwargs):
                api._seq += 1
                fid = kwargs["fileId"]
                body = dict(kwargs.get("body") or {})
                perm = {
                    "id": f"perm_{api._seq}",
                    "type": body.get("type", "user"),
                    "role": body.get("role", "reader"),
                    "emailAddress": body.get("emailAddress", ""),
                }
                api.perms_db.setdefault(fid, []).append(perm)
                api.files_db[fid]["shared"] = True
                return SimpleNamespace(execute=lambda: dict(perm))

            def delete(self, **kwargs):
                fid = kwargs["fileId"]
                pid = kwargs["permissionId"]
                api.perms_db[fid] = [p for p in api.perms_db.get(fid, []) if p.get("id") != pid]
                return SimpleNamespace(execute=lambda: {})

        return _PermsResource()


def test_gdrive_oauth_vault_and_service_operations(tmp_path: Path) -> None:
    creds_json = tmp_path / "credentials.json"
    creds_json.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "test-client-id.apps.googleusercontent.com",
                    "client_secret": "test-secret-xyz123",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }
        ),
        encoding="utf-8",
    )
    vault = _MemoryVault()
    fake_api = _FakeDriveAPI()

    svc = GDriveService(
        credentials_path=str(creds_json),
        download_dir=str(tmp_path / "downloads"),
        token_vault=vault,
        oauth_flow_runner=lambda _p, _s: SimpleNamespace(
            token="access-1",
            refresh_token="refresh-1",
            token_uri="https://oauth2.googleapis.com/token",
            scopes=[GDRIVE_FULL_SCOPE],
            expiry=None,
        ),
        credentials_refresher=lambda c: setattr(c, "token", "access-refreshed"),
        service_builder=lambda _c: fake_api,
    )

    assert svc.has_stored_token() is False
    st = svc.connect()
    assert st.connected is True and st.has_refresh_token is True

    test_res = svc.test_connection()
    assert test_res["ok"] is True
    assert test_res["user_email"] == "owner@example.com"

    files, _ = svc.list_files()
    assert len(files) == 2

    item, text, _ = svc.read_file_text("f_doc_1")
    assert item.name == "ProjectProposal.gdoc"
    assert "Sidekick Desktop Agent" in text

    _, dl_path, _ = svc.download_file("f_doc_1", tmp_path / "downloads")
    assert dl_path.is_file() and dl_path.suffix == ".docx"

    sh = svc.share_file("f_notes_1", email="alice@example.com", role="editor")
    assert sh["role"] == "writer" and sh["email"] == "alice@example.com"
    unsh = svc.unshare_file("f_notes_1", "alice@example.com")
    assert unsh["email"] == "alice@example.com"

    assert svc.disconnect() is True
    assert svc.has_stored_token() is False


def test_gdrive_agent_coordinator_nl_and_approval_gates(tmp_path: Path) -> None:
    fake_api = _FakeDriveAPI()
    vault = _MemoryVault()
    creds_json = tmp_path / "credentials.json"
    creds_json.write_text(
        json.dumps({"installed": {"client_id": "cid", "client_secret": "csec-12345"}}),
        encoding="utf-8",
    )
    svc = GDriveService(
        credentials_path=str(creds_json),
        download_dir=str(tmp_path / "dl"),
        token_vault=vault,
        oauth_flow_runner=lambda _p, _s: SimpleNamespace(
            token="tok", refresh_token="rtok", scopes=[GDRIVE_FULL_SCOPE]
        ),
        credentials_refresher=lambda c: setattr(c, "token", "tok2"),
        service_builder=lambda _c: fake_api,
    )
    svc.connect()

    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"workspace": True, "gdrive": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    reg.register_agent(GDriveAgent(policy, audit, gdrive_service=svc))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=EventBus(), policy=policy)

    # 1. List Google Drive files (Text & Voice parity)
    r_ls = coord.handle(AgentEvent(trigger="voice", text="list my google drive files"))
    assert r_ls.ok is True and r_ls.agent_id == "gdrive"
    assert "ProjectProposal.gdoc" in r_ls.message and "notes.md" in r_ls.message

    # 2. Read & Download
    r_read = coord.handle(AgentEvent(trigger="chat", text="read ProjectProposal.gdoc from google drive"))
    assert r_read.ok is True and "Sidekick Desktop Agent" in r_read.message

    # 3. Upload local file requires approval + obeys PolicyEngine
    local_up = tmp_path / "report.txt"
    local_up.write_text("hello cloud", encoding="utf-8")
    r_up = coord.handle(AgentEvent(trigger="chat", text=f"upload {local_up} to google drive"))
    assert r_up.proposal is not None and r_up.proposal.kind == "gdrive_upload"
    done_up = coord.confirm_action(r_up.proposal.action_id, approved=True)
    assert done_up.ok is True and "Uploaded" in done_up.message

    # 4. Create folder & file on Google Drive (never confused with D drive!)
    r_mk = coord.handle(AgentEvent(trigger="chat", text="create a folder called SemesterNotes in google drive"))
    assert r_mk.proposal is not None and r_mk.proposal.kind == "gdrive_mkdir" or r_mk.proposal.kind == "gdrive_create_folder"
    assert r_mk.agent_id == "gdrive"
    done_mk = coord.confirm_action(r_mk.proposal.action_id, approved=True)
    assert done_mk.ok is True and "SemesterNotes" in done_mk.message

    # 5. External Share requires explicit Level 3 confirmation
    r_sh = coord.handle(AgentEvent(trigger="voice", text="share notes.md on google drive with bob@example.com as editor"))
    assert r_sh.proposal is not None and r_sh.proposal.kind == "gdrive_share"
    assert "do you really want to allow" in r_sh.message.lower()
    done_sh = coord.handle(AgentEvent(trigger="voice", text="yes allow"))
    assert done_sh.ok is True and "bob@example.com" in done_sh.message and "writer" in done_sh.message

    # 6. Local D: drive commands remain strictly local (zero collision with Google Drive)
    r_loc = coord.handle(AgentEvent(trigger="chat", text="make a file name local_test.md on d drive"))
    assert r_loc.agent_id != "gdrive"


def test_global_file_folder_locator_across_roots_and_disambiguation(tmp_path: Path) -> None:
    """Bare filenames & folder names resolve globally across all authorized roots regardless of active workspace."""
    from agents.filesystem_agent import FileSystemAgent
    from agents.pc_search import PCFileSearch
    from filesystem.fs_core import FileSystemCore
    from filesystem.fs_docs_media import FileDocsMediaService
    from filesystem.fs_monitor import FileMonitorService
    from filesystem.fs_search_org import FileSearchOrganizer
    from filesystem.fs_state import FileSystemState
    from security.fs_policy import FileAccessPolicy

    root_d = tmp_path / "drive_d"
    root_dl = tmp_path / "downloads"
    (root_d / "eshaan ppts").mkdir(parents=True)
    (root_d / "fe seminar").mkdir(parents=True)
    (root_d / "dl practical").mkdir(parents=True)
    root_dl.mkdir(parents=True)

    f_eshaan = root_d / "eshaan ppts" / "finalfinaldraft.pptx"
    f_fe_dup = root_d / "fe seminar" / "finalfinaldraft.pptx"
    f_fe_uniq = root_d / "fe seminar" / "finaldraft.pptx"
    f_notes = root_d / "dl practical" / "notes.txt"
    f_eshaan.write_bytes(b"PK\x03\x04eshaan")
    f_fe_dup.write_bytes(b"PK\x03\x04fe-dup")
    f_fe_uniq.write_bytes(b"PK\x03\x04fe-uniq")
    f_notes.write_text("Deep learning lab notes", encoding="utf-8")

    fake_api = _FakeDriveAPI()
    vault = _MemoryVault()
    creds_json = tmp_path / "credentials.json"
    creds_json.write_text(
        json.dumps({"installed": {"client_id": "cid", "client_secret": "csec-12345"}}),
        encoding="utf-8",
    )
    svc = GDriveService(
        credentials_path=str(creds_json),
        download_dir=str(root_d / "drive_dl"),
        token_vault=vault,
        oauth_flow_runner=lambda _p, _s: SimpleNamespace(
            token="tok", refresh_token="rtok", scopes=[GDRIVE_FULL_SCOPE]
        ),
        credentials_refresher=lambda c: setattr(c, "token", "tok2"),
        service_builder=lambda _c: fake_api,
    )
    svc.connect()

    policy = PolicyEngine([str(root_d)], read_roots=[str(root_d), str(root_dl)])
    fs_policy = FileAccessPolicy(
        allowed_roots=[str(root_d)],
        personal_folders=[str(root_dl)],
        allow_dynamic_data_drives=False,
    )
    fs_policy._appdata_roots = [tmp_path / "__simulated_appdata__"]
    audit = AuditLogger(tmp_path / "actions.jsonl")
    pc_search = PCFileSearch([str(root_d), str(root_dl)], include_dynamic_drives=False)

    fs_state = FileSystemState(tmp_path / "fs_state.json", tmp_path / "fs_ver", default_cwd=str(root_dl))
    fs_core = FileSystemCore(fs_policy, fs_state, pc_search=pc_search)
    fs_search = FileSearchOrganizer(fs_core)
    fs_docs = FileDocsMediaService(fs_core, default_backups_dir=str(root_d / "backups"))
    fs_mon = FileMonitorService(fs_core, fs_docs)

    reg = PluginRegistry({"agents": {"workspace": True, "gdrive": True, "filesystem": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(root_d), pc_search=pc_search))
    reg.register_agent(GDriveAgent(policy, audit, gdrive_service=svc, pc_search=pc_search))
    reg.register_agent(
        FileSystemAgent(fs_policy, audit, core=fs_core, search_org=fs_search, docs_media=fs_docs, monitor=fs_mon)
    )
    coord = RuleCoordinator(reg, audit, default_root=str(root_d), event_bus=EventBus(), policy=policy)

    # 1. Exact screenshot phrasing: "<file> upload to google drive" while workspace is stuck on Downloads!
    r_dup = coord.handle(
        AgentEvent(trigger="chat", text="finalfinaldraft.pptx upload to google drive", workspace_path=str(root_dl))
    )
    assert "Local file not found" not in r_dup.message
    assert str(f_eshaan) in r_dup.message and str(f_fe_dup) in r_dup.message
    assert len(r_dup.metadata.get("quick_chips", [])) == 2

    # 2. Folder hint resolves duplicate immediately to the exact file
    r_hint = coord.handle(
        AgentEvent(
            trigger="chat",
            text="upload finalfinaldraft.pptx from fe seminar to google drive",
            workspace_path=str(root_dl),
        )
    )
    assert r_hint.proposal is not None and r_hint.proposal.kind == "gdrive_upload"
    assert Path(r_hint.proposal.target_path).resolve() == f_fe_dup.resolve()

    # 3. Unique filename in another root resolves immediately in any word order
    r_uniq = coord.handle(
        AgentEvent(trigger="chat", text="finaldraft.pptx upload to google drive", workspace_path=str(root_dl))
    )
    assert r_uniq.proposal is not None and r_uniq.proposal.kind == "gdrive_upload"
    assert Path(r_uniq.proposal.target_path).resolve() == f_fe_uniq.resolve()

    # 4. FileSystemAgent resolves bare filenames and bare folders globally from Downloads
    r_read = coord.handle(AgentEvent(trigger="chat", text="/fs read notes.txt", workspace_path=str(root_dl)))
    assert r_read.ok is True and "Deep learning lab notes" in r_read.message

    r_ls = coord.handle(AgentEvent(trigger="chat", text="/fs ls eshaan ppts", workspace_path=str(root_dl)))
    assert r_ls.ok is True and "finalfinaldraft.pptx" in r_ls.message

    # 5. Workspace /tree and /open resolve globally too (and disambiguate duplicate bare names)
    r_tree = coord.handle(AgentEvent(trigger="chat", text="/tree fe seminar", workspace_path=str(root_dl)))
    assert r_tree.ok is True and "finaldraft.pptx" in r_tree.message

    r_open_dup = coord.handle(AgentEvent(trigger="chat", text="/open finalfinaldraft.pptx", workspace_path=str(root_dl)))
    assert str(f_eshaan) in r_open_dup.message and str(f_fe_dup) in r_open_dup.message
    assert len(r_open_dup.metadata.get("quick_chips", [])) == 2

    # 6. Level 3 Windows system paths stay 100% hard-blocked!
    r_blk1 = coord.handle(
        AgentEvent(trigger="chat", text=r"upload C:\Windows\System32\cmd.exe to google drive", workspace_path=str(root_dl))
    )
    assert r_blk1.ok is False and r_blk1.proposal is None and "blocked" in r_blk1.message.lower()

    r_blk2 = coord.handle(AgentEvent(trigger="chat", text=r"/fs ls C:\Windows\System32", workspace_path=str(root_dl)))
    assert r_blk2.ok is False and "level 3" in r_blk2.message.lower()


def test_minor_spelling_mistakes_voice_and_text_mode_across_c_and_d(tmp_path: Path, monkeypatch) -> None:
    """Minor typos in Voice Mode & Text Mode still resolve files, folders, subpaths, and explicit paths."""
    from agents.filesystem_agent import FileSystemAgent
    from agents.pc_search import PCFileSearch
    from filesystem.fs_core import FileSystemCore
    from filesystem.fs_docs_media import FileDocsMediaService
    from filesystem.fs_monitor import FileMonitorService
    from filesystem.fs_search_org import FileSearchOrganizer
    from filesystem.fs_state import FileSystemState
    from security.fs_policy import FileAccessPolicy

    root_d = tmp_path / "drive_d"
    root_c_dl = tmp_path / "c_downloads"
    (root_d / "dl practical").mkdir(parents=True)
    (root_d / "eshaan ppts").mkdir(parents=True)
    (root_d / "fe seminar").mkdir(parents=True)
    root_c_dl.mkdir(parents=True)

    f_notes = root_d / "dl practical" / "deep_learning_notes.txt"
    f_ppt = root_d / "fe seminar" / "finaldraft.pptx"
    f_dl_pdf = root_c_dl / "semester_report.pdf"
    f_notes.write_text("Backpropagation notes", encoding="utf-8")
    f_ppt.write_bytes(b"PK\x03\x04ppt")
    f_dl_pdf.write_bytes(b"%PDF-1.4\n")

    fake_api = _FakeDriveAPI()
    vault = _MemoryVault()
    creds_json = tmp_path / "credentials.json"
    creds_json.write_text(
        json.dumps({"installed": {"client_id": "cid", "client_secret": "csec-12345"}}),
        encoding="utf-8",
    )
    svc = GDriveService(
        credentials_path=str(creds_json),
        download_dir=str(root_d / "drive_dl"),
        token_vault=vault,
        oauth_flow_runner=lambda _p, _s: SimpleNamespace(
            token="tok", refresh_token="rtok", scopes=[GDRIVE_FULL_SCOPE]
        ),
        credentials_refresher=lambda c: setattr(c, "token", "tok2"),
        service_builder=lambda _c: fake_api,
    )
    svc.connect()

    policy = PolicyEngine([str(root_d)], read_roots=[str(root_d), str(root_c_dl)])
    fs_policy = FileAccessPolicy(
        allowed_roots=[str(root_d)],
        personal_folders=[str(root_c_dl)],
        allow_dynamic_data_drives=False,
    )
    fs_policy._appdata_roots = [tmp_path / "__simulated_appdata__"]
    audit = AuditLogger(tmp_path / "actions.jsonl")
    pc_search = PCFileSearch([str(root_d), str(root_c_dl)], include_dynamic_drives=False)

    fs_state = FileSystemState(tmp_path / "fs_state.json", tmp_path / "fs_ver", default_cwd=str(root_c_dl))
    fs_core = FileSystemCore(fs_policy, fs_state, pc_search=pc_search)
    fs_search = FileSearchOrganizer(fs_core)
    fs_docs = FileDocsMediaService(fs_core, default_backups_dir=str(root_d / "backups"))
    fs_mon = FileMonitorService(fs_core, fs_docs)

    opened_files: list[str] = []
    spawned_cmds: list[list[str]] = []
    monkeypatch.setattr("agents.workspace_agent.WorkspaceAgent._open_with_os_default", staticmethod(lambda p: (opened_files.append(p) or True, f"Opened `{p}`")))
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: spawned_cmds.append(list(cmd)))

    reg = PluginRegistry({"agents": {"workspace": True, "gdrive": True, "filesystem": True}})
    reg.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(root_d), pc_search=pc_search))
    reg.register_agent(GDriveAgent(policy, audit, gdrive_service=svc, pc_search=pc_search))
    reg.register_agent(
        FileSystemAgent(fs_policy, audit, core=fs_core, search_org=fs_search, docs_media=fs_docs, monitor=fs_mon)
    )
    coord = RuleCoordinator(reg, audit, default_root=str(root_d), event_bus=EventBus(), policy=policy)

    # 1. Text Mode: minor typo in verb + folder name ("opne dl practcal floder")
    r_dir = coord.handle(AgentEvent(trigger="chat", text="opne dl practcal floder", workspace_path=str(root_c_dl)))
    assert r_dir.ok is True
    assert any("dl practical" in str(c).lower() for c in spawned_cmds[-1])

    # 2. Voice Mode: spoken "dot pptx" + typo in filename & folder ("uplaod finaldrft dot pptx from fe semnar to google drive")
    r_voice_up = coord.handle(
        AgentEvent(
            trigger="voice",
            text="uplaod finaldrft dot pptx from fe semnar to google drive",
            workspace_path=str(root_c_dl),
        )
    )
    assert r_voice_up.proposal is not None and r_voice_up.proposal.kind == "gdrive_upload"
    assert Path(r_voice_up.proposal.target_path).resolve() == f_ppt.resolve()

    # 3. Text Mode: minor typo in bare file open across C: Downloads ("open semestr_reprot.pdf")
    r_c_file = coord.handle(AgentEvent(trigger="chat", text="open semestr_reprot.pdf", workspace_path=str(root_d)))
    assert r_c_file.ok is True
    assert opened_files and Path(opened_files[-1]).resolve() == f_dl_pdf.resolve()

    # 4. Text Mode: minor typo in explicit authorized path ("/tree <root_d>\\fe semnar")
    r_exp = coord.handle(AgentEvent(trigger="chat", text=f"/tree {root_d}\\fe semnar", workspace_path=str(root_c_dl)))
    assert r_exp.ok is True and "finaldraft.pptx" in r_exp.message

    # 5. FileSystemAgent: minor typo in folder & filename ("/fs read deep_lerning_notes.txt", "/fs ls eshan ppts")
    r_fs_read = coord.handle(AgentEvent(trigger="chat", text="/fs read deep_lerning_notes.txt", workspace_path=str(root_c_dl)))
    assert r_fs_read.ok is True and "Backpropagation notes" in r_fs_read.message

    r_fs_ls = coord.handle(AgentEvent(trigger="chat", text="/fs ls eshan ppts", workspace_path=str(root_c_dl)))
    assert r_fs_ls.ok is True and "eshaan ppts" in r_fs_ls.message.lower()
