"""Comprehensive & adversarial verification tests for Phase 2 Universal Launcher and Week 1 polish."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator, get_process_rss_mb
from agents.git_tools import GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent, probe_unquoted_windows_path
from app import build_application
from core.config import SidekickConfig
from core.contracts import AgentEvent, RiskTier
from core.event_bus import EventBus
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_stack(
    tmp_path: Path,
    *,
    executables: dict[str, str] | None = None,
    extra_entries: list[AppEntry] | None = None,
) -> tuple[Path, PolicyEngine, AuditLogger, AppCatalog, WorkspaceAgent, RuleCoordinator]:
    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    catalog = AppCatalog(executables=executables or {}, auto_discover=True)
    if extra_entries:
        catalog.refresh()
        for entry in extra_entries:
            catalog._register(entry)

    ws = WorkspaceAgent(policy, audit, executables or {}, default_root=str(root), app_catalog=catalog)
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    reg.register_agent(ws)
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(root)))
    reg.register_agent(UIActionAgent(policy, audit))
    coord = RuleCoordinator(
        reg,
        audit,
        default_root=str(root),
        event_bus=EventBus(),
        policy=policy,
        app_catalog=catalog,
    )
    return root, policy, audit, catalog, ws, coord


# ---------------------------------------------------------------------------
# 1. AppCatalog discovery, fuzzy aliases, blocked admin/LOLBins & CWD bypass
# ---------------------------------------------------------------------------


def test_app_catalog_discovery_fuzzy_aliases_and_blocked_admin_lolbins(tmp_path: Path) -> None:
    policy = PolicyEngine([str(tmp_path)])
    catalog = AppCatalog(auto_discover=True)

    # Built-in Windows apps & aliases
    exp = catalog.resolve("file explorer")
    assert exp is not None and exp.app_id == "explorer"
    calc = catalog.resolve("calc")
    assert calc is not None and calc.app_id == "calculator"
    np_exact = catalog.resolve("notepad")
    assert np_exact is not None and np_exact.app_id == "notepad"
    # Fuzzy match (minor typo)
    np_fuzzy = catalog.resolve("notepd")
    assert np_fuzzy is not None and np_fuzzy.app_id == "notepad"

    # Hard-blocked administrative tools & Windows LOLBins
    blocked_targets = [
        "regedit",
        "regedit.exe",
        "format",
        "format.com",
        "diskpart",
        "bcdedit",
        "cipher",
        "shutdown",
        "del",
        "rmdir",
        "mshta",
        "mshta.exe",
        "wscript",
        "cscript",
        "rundll32",
        "regsvr32",
        "certutil",
        "bitsadmin",
        "msiexec",
        "C:\\Windows\\System32\\regedit.exe",
        "C:\\Windows\\System32\\mshta.exe",
    ]
    for bad in blocked_targets:
        assert catalog.resolve(bad) is None, f"AppCatalog.resolve must block {bad}"
        dec = policy.evaluate_action("launch_app", bad)
        assert dec.allowed is False, f"PolicyEngine launch_app must deny {bad}"
        assert dec.tier == RiskTier.TIER_2_DENIED

    # Script / installer extensions also denied via launch_app
    for ext_target in ("setup.bat", "script.ps1", "run.cmd", "evil.vbs", "app.msi", "drop.scr", "tool.com", "run.pyw", "x.jar"):
        dec = policy.evaluate_action("launch_app", ext_target)
        assert dec.allowed is False, f"launch_app must deny {ext_target}"
        assert dec.tier == RiskTier.TIER_2_DENIED

    # list_apps filtering works
    filtered = catalog.list_apps("notepad")
    assert any(e.app_id == "notepad" for e in filtered)
    assert catalog.count() >= 5


def test_app_catalog_blocks_cwd_exe_bypass_and_untrusted_lnk(tmp_path: Path, monkeypatch) -> None:
    root, policy, audit, catalog, ws, coord = _make_stack(tmp_path)

    # Place a local .exe and .lnk inside workspace & chdir into workspace
    evil_exe = root / "evil_payload.exe"
    evil_exe.write_bytes(b"MZ_FAKE_EXE")
    untrusted_lnk = root / "fake_app.lnk"
    untrusted_lnk.write_bytes(b"LNK_STUB")

    monkeypatch.chdir(root)

    # CWD executable MUST NOT resolve via shutil.which in AppCatalog
    assert catalog.resolve("evil_payload") is None
    assert catalog.resolve("evil_payload.exe") is None

    # Untrusted .lnk outside Start Menu MUST fail is_trusted_shortcut
    assert AppCatalog.is_trusted_shortcut(untrusted_lnk) is False

    popen_called = []
    startfile_called = []
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: popen_called.append(cmd))
    monkeypatch.setattr(os, "startfile", lambda p: startfile_called.append(p), raising=False)

    # /open evil_payload must NOT auto-execute the workspace .exe
    resp_no_ext = coord.handle(AgentEvent(trigger="chat", text="/open evil_payload"))
    assert resp_no_ext.ok is False
    assert popen_called == []
    assert startfile_called == []

    # /open evil_payload.exe MUST require Tier 1 confirmation
    resp_exe = coord.handle(AgentEvent(trigger="chat", text="/open evil_payload.exe"))
    assert resp_exe.ok is True
    assert resp_exe.proposal is not None
    assert resp_exe.proposal.kind == "open_file"
    assert resp_exe.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert popen_called == [] and startfile_called == []

    # /open fake_app.lnk inside workspace MUST require Tier 1 confirmation (never auto-start)
    resp_lnk = coord.handle(AgentEvent(trigger="chat", text="/open fake_app.lnk"))
    assert resp_lnk.ok is True
    assert resp_lnk.proposal is not None
    assert resp_lnk.proposal.kind == "open_file"
    assert startfile_called == []


# ---------------------------------------------------------------------------
# 2. Standalone app launch & folder open in any discovered app
# ---------------------------------------------------------------------------


def test_standalone_app_launch_and_folder_open_in_explorer_cursor(tmp_path: Path, monkeypatch) -> None:
    fake_cursor = AppEntry(
        app_id="cursor",
        display_name="Cursor",
        path=sys.executable,
        kind="exe",
        source="programs",
        aliases=["cursor", "cursor ide"],
        supports_path_arg=True,
    )
    root, policy, audit, catalog, ws, coord = _make_stack(tmp_path, extra_entries=[fake_cursor])
    sub = root / "sidekick_proj"
    sub.mkdir()

    popen_calls: list[dict] = []
    monkeypatch.setattr(
        "agents.workspace_agent.subprocess.Popen",
        lambda cmd, **kw: (popen_calls.append({"cmd": cmd, "kw": kw}), SimpleNamespace(pid=42))[1],
    )

    # Standalone launches
    for phrase in ("open notepad", "launch calculator", "/open explorer"):
        r = coord.handle(AgentEvent(trigger="chat", text=phrase))
        assert r.ok is True, f"Failed for {phrase}: {r.message}"
        assert r.proposal is None

    assert len(popen_calls) == 3
    assert all(call["kw"]["shell"] is False for call in popen_calls)

    # Blocked admin launch via NL / slash
    r_bad = coord.handle(AgentEvent(trigger="chat", text="open regedit"))
    assert r_bad.ok is False
    assert "denied" in r_bad.message.lower() or "blocked" in r_bad.message.lower()
    assert len(popen_calls) == 3

    # Folder open in explorer and cursor
    r_exp = coord.handle(AgentEvent(trigger="chat", text=f"open {sub} in explorer"))
    assert r_exp.ok is True
    assert str(sub.resolve()) in popen_calls[-1]["cmd"]

    r_cur = coord.handle(AgentEvent(trigger="chat", text="/open sidekick_proj cursor"))
    assert r_cur.ok is True
    assert popen_calls[-1]["cmd"][0] == sys.executable
    assert str(sub.resolve()) in popen_calls[-1]["cmd"]

    r_in_fe = coord.handle(AgentEvent(trigger="chat", text="open in file explorer"))
    assert r_in_fe.ok is True


# ---------------------------------------------------------------------------
# 3. File opening: Tier 0 safe docs vs Tier 1 script/binary confirm vs Tier 2
# ---------------------------------------------------------------------------


def test_open_file_tier0_docs_vs_tier1_scripts_and_space_in_filename(tmp_path: Path, monkeypatch) -> None:
    root, policy, audit, catalog, ws, coord = _make_stack(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("nope", encoding="utf-8")

    # Safe Tier 0 files (including spaces & " in " inside filename!)
    md_file = root / "plan.md"
    md_file.write_text("# Plan\n", encoding="utf-8")
    pdf_file = root / "Part1_Execution_Plan.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")
    space_file = root / "Discord Support Bot - Fit Evaluation & Fixes.md"
    space_file.write_text("# Fit Evaluation\n", encoding="utf-8")
    in_name_file = root / "v1.0 in progress.md"
    in_name_file.write_text("# Draft\n", encoding="utf-8")

    # Tier 1 executable/script files
    bat_file = root / "launch_sidekick.bat"
    bat_file.write_text("@echo off\n", encoding="utf-8")
    ps1_file = root / "deploy.ps1"
    ps1_file.write_text("Write-Host hi\n", encoding="utf-8")
    exe_file = root / "tool.exe"
    exe_file.write_bytes(b"MZ")

    startfile_calls: list[str] = []
    popen_calls: list[list[str]] = []
    monkeypatch.setattr(os, "startfile", lambda p: startfile_calls.append(p), raising=False)
    monkeypatch.setattr(
        "agents.workspace_agent.subprocess.Popen",
        lambda cmd, **kw: (popen_calls.append(cmd), SimpleNamespace(pid=99))[1],
    )

    # Tier 0 safe files auto-open cleanly
    for cmd_text, expected_name in [
        ("open plan.md", "plan.md"),
        ("open Part1_Execution_Plan.pdf", "Part1_Execution_Plan.pdf"),
        (f"open {space_file}", "Discord Support Bot - Fit Evaluation & Fixes.md"),
        ("open Discord Support Bot - Fit Evaluation & Fixes.md", "Discord Support Bot - Fit Evaluation & Fixes.md"),
        ("open v1.0 in progress.md", "v1.0 in progress.md"),
    ]:
        r = coord.handle(AgentEvent(trigger="chat", text=cmd_text))
        assert r.ok is True, f"Expected Tier 0 open for {cmd_text!r}, got: {r.message}"
        assert r.proposal is None
        assert Path(startfile_calls[-1]).name == expected_name

    # Open safe file with specific app
    r_in_np = coord.handle(AgentEvent(trigger="chat", text=f"open {space_file} in notepad"))
    assert r_in_np.ok is True
    assert r_in_np.proposal is None
    assert Path(popen_calls[-1][-1]).name == "Discord Support Bot - Fit Evaluation & Fixes.md"

    # Tier 1 scripts/binaries MUST stage confirmation and NOT execute until approved
    start_before = len(startfile_calls)
    for script_cmd in ("open launch_sidekick.bat", "open deploy.ps1", "open tool.exe"):
        r = coord.handle(AgentEvent(trigger="chat", text=script_cmd))
        assert r.ok is True
        assert r.proposal is not None, f"{script_cmd} MUST require Tier 1 confirmation!"
        assert r.proposal.kind == "open_file"
        assert r.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert len(startfile_calls) == start_before

    # Windows trailing-dot bypass check on PolicyEngine
    dec_dot = policy.evaluate_action("open_file", str(bat_file) + ".")
    assert dec_dot.tier in (RiskTier.TIER_1_CONFIRM_REQUIRED, RiskTier.TIER_2_DENIED)
    if dec_dot.allowed:
        assert dec_dot.tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # Cancel one script proposal -> not executed; approve one -> executed
    r_bat = coord.handle(AgentEvent(trigger="chat", text="open launch_sidekick.bat"))
    assert r_bat.proposal is not None
    c_res = coord.confirm_action(r_bat.proposal.action_id, approved=False)
    assert "Cancelled" in c_res.message
    assert len(startfile_calls) == start_before

    r_ps1 = coord.handle(AgentEvent(trigger="chat", text="open deploy.ps1"))
    assert r_ps1.proposal is not None
    a_res = coord.confirm_action(r_ps1.proposal.action_id, approved=True)
    assert a_res.ok is True
    assert len(startfile_calls) == start_before + 1
    assert Path(startfile_calls[-1]).name == "deploy.ps1"

    # Outside allowed_roots -> Tier 2 denied
    r_out = coord.handle(AgentEvent(trigger="chat", text=f"open {outside / 'secret.md'}"))
    assert r_out.ok is False
    assert r_out.proposal is None


# ---------------------------------------------------------------------------
# 4. URL opening: localhost Tier 0, external https Tier 1, unsafe schemes Tier 2
# ---------------------------------------------------------------------------


def test_open_url_tiers_and_injection_denials(tmp_path: Path, monkeypatch) -> None:
    root, policy, audit, catalog, ws, coord = _make_stack(tmp_path)

    opened_urls: list[str] = []
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda url, new=2: (opened_urls.append(url), True)[1])

    # Tier 0 loopback URLs
    r_lh = coord.handle(AgentEvent(trigger="chat", text="open localhost:8888"))
    assert r_lh.ok is True
    assert r_lh.proposal is None
    assert opened_urls[-1] == "http://localhost:8888"

    r_ip = coord.handle(AgentEvent(trigger="chat", text="/open http://127.0.0.1:8000/docs"))
    assert r_ip.ok is True
    assert r_ip.proposal is None
    assert opened_urls[-1] == "http://127.0.0.1:8000/docs"

    # Tier 1 external URL requires confirmation
    count_before = len(opened_urls)
    r_ext = coord.handle(AgentEvent(trigger="chat", text="open https://github.com/example/repo"))
    assert r_ext.ok is True
    assert r_ext.proposal is not None
    assert r_ext.proposal.kind == "open_url"
    assert r_ext.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert len(opened_urls) == count_before

    # Approve opens browser
    r_ext_ok = coord.confirm_action(r_ext.proposal.action_id, approved=True)
    assert r_ext_ok.ok is True
    assert opened_urls[-1] == "https://github.com/example/repo"

    # Tier 2 hard-denied unsafe schemes and authority spoofing
    bad_urls = [
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "cmd:whoami",
        "ms-msdt:/id PCWDiagnostic",
        "http://localhost@evil.com",
        "http://localhost\\evil.com",
        "https://example.com\" --flag",
    ]
    count_after = len(opened_urls)
    for bad in bad_urls:
        dec = policy.evaluate_action("open_url", bad)
        assert dec.allowed is False, f"open_url must deny {bad}"
        assert dec.tier == RiskTier.TIER_2_DENIED
        r_bad = coord.handle(AgentEvent(trigger="chat", text=f"/open {bad}"))
        assert r_bad.ok is False, f"Coordinator /open must reject {bad}"
        assert r_bad.proposal is None
    assert len(opened_urls) == count_after


# ---------------------------------------------------------------------------
# 5. --open <any_app> on /mkdir & /scaffold, /apps, /use, /recent, /status RSS
# ---------------------------------------------------------------------------


def test_mkdir_scaffold_any_app_and_workspace_switcher_and_status_rss(tmp_path: Path, monkeypatch) -> None:
    root, policy, audit, catalog, ws, coord = _make_stack(tmp_path)
    sub_a = root / "alpha"
    sub_b = root / "beta space"
    sub_a.mkdir()
    sub_b.mkdir()

    popen_calls: list[list[str]] = []
    monkeypatch.setattr(
        "agents.workspace_agent.subprocess.Popen",
        lambda cmd, **kw: (popen_calls.append(cmd), SimpleNamespace(pid=55))[1],
    )

    # /mkdir --open explorer & /scaffold --open notepad
    m_prop = coord.handle(AgentEvent(trigger="chat", text="/mkdir new_lab --open explorer"))
    assert m_prop.ok is True and m_prop.proposal is not None
    assert m_prop.proposal.app_target == "explorer"
    m_done = coord.confirm_action(m_prop.proposal.action_id, approved=True)
    assert m_done.ok is True and (root / "new_lab").is_dir()
    assert str((root / "new_lab").resolve()) in popen_calls[-1]

    s_prop = coord.handle(AgentEvent(trigger="chat", text="/scaffold web_app --template web --open notepad"))
    assert s_prop.ok is True and s_prop.proposal is not None
    assert s_prop.proposal.app_target == "notepad"
    s_done = coord.confirm_action(s_prop.proposal.action_id, approved=True)
    assert s_done.ok is True and (root / "web_app" / "styles" / "main.css").is_file()

    # Blocked admin binary via --open denied at proposal stage
    bad_open = coord.handle(AgentEvent(trigger="chat", text="/mkdir blocked_dir --open regedit"))
    assert bad_open.ok is False and bad_open.proposal is None

    # /apps & NL app list
    apps_resp = coord.handle(AgentEvent(trigger="chat", text="/apps"))
    assert apps_resp.ok is True and apps_resp.metadata["total_count"] >= 5
    apps_nl = coord.handle(AgentEvent(trigger="chat", text="what apps can you open"))
    assert apps_nl.ok is True and "Discovered" in apps_nl.message

    # /use & /recent workspace switching + PolicyEngine enforcement
    u1 = coord.handle(AgentEvent(trigger="chat", text=f"/use {sub_a}"))
    assert u1.ok is True and coord.last_workspace == str(sub_a.resolve())

    # Unquoted directory with spaces
    u2 = coord.handle(AgentEvent(trigger="chat", text=f"/use {sub_b}"))
    assert u2.ok is True and coord.last_workspace == str(sub_b.resolve())

    rec = coord.handle(AgentEvent(trigger="chat", text="/recent"))
    assert rec.ok is True and len(rec.metadata["recent_workspaces"]) >= 2

    # Switch by recent index (#2 -> sub_a)
    u_idx = coord.handle(AgentEvent(trigger="chat", text="/use 2"))
    assert u_idx.ok is True and coord.last_workspace == str(sub_a.resolve())

    # Out-of-scope /use denied & keeps current workspace intact
    u_bad = coord.handle(AgentEvent(trigger="chat", text="/use C:\\Windows"))
    assert u_bad.ok is False
    assert coord.last_workspace == str(sub_a.resolve())

    # Out-of-range index fails cleanly
    assert coord.handle(AgentEvent(trigger="chat", text="/use 99")).ok is False

    # Live RSS MB & uptime in /status
    rss = get_process_rss_mb()
    assert rss is not None and rss > 0
    st = coord.handle(AgentEvent(trigger="chat", text="/status"))
    assert st.ok is True
    assert "Process Memory (RSS):" in st.message
    assert "Discovered Apps:" in st.message
    assert st.metadata["status"]["rss_mb"] > 0
    assert st.metadata["status"]["discovered_apps"] >= 5

    # probe_unquoted_windows_path directly on unquoted path with spaces + trailing text
    probed = probe_unquoted_windows_path(f"open {sub_b} in explorer")
    assert probed == str(sub_b)


def test_build_application_shares_app_catalog(tmp_path: Path) -> None:
    root = tmp_path / "app_root"
    root.mkdir()
    cfg = SidekickConfig(
        allowed_roots=[str(root)],
        audit_log_path=str(tmp_path / "actions.jsonl"),
    )
    bus = EventBus()
    reg, coord, policy, audit = build_application(cfg, event_bus=bus)
    ws = reg.get_agent("workspace")
    assert ws is not None
    assert coord._get_catalog() is ws.app_catalog
    assert coord._get_policy() is policy
