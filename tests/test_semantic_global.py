"""Tests for order-independent semantic NLU, multi-clause execution, global D: drive scope, create_file & rename."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.app_actions import AppActionRegistry
from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator
from agents.pc_search import PCFileSearch
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import load_config
from core.contracts import AgentEvent, RiskTier
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_global_stack(tmp_path: Path) -> tuple[Path, Path, PolicyEngine, RuleCoordinator]:
    d_sim = tmp_path / "sim_d"
    d_sim.mkdir()
    (d_sim / "projects").mkdir()
    c_sim = tmp_path / "sim_c"
    c_sim.mkdir()
    c_docs = c_sim / "Documents"
    c_docs.mkdir()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    for app_id, disp, exe_name, aliases in [
        ("brave", "Brave Browser", "brave.exe", ["brave", "brave browser"]),
        ("chrome", "Google Chrome", "chrome.exe", ["chrome", "google chrome"]),
        ("spotify", "Spotify", "Spotify.exe", ["spotify"]),
        ("vscode", "Visual Studio Code", "Code.exe", ["vscode", "vs code", "code"]),
        ("notepad", "Notepad", "notepad.exe", ["notepad"]),
        ("calculator", "Calculator", "calc.exe", ["calculator", "calc"]),
        ("explorer", "File Explorer", "explorer.exe", ["explorer", "file explorer"]),
    ]:
        p = fake_bin / exe_name
        p.write_bytes(b"FAKE")
        catalog._register(
            AppEntry(
                app_id=app_id,
                display_name=disp,
                path=str(p),
                kind="exe",
                source="programs",
                aliases=aliases,
            )
        )

    policy = PolicyEngine(
        allowed_roots=[str(d_sim)],
        read_roots=[str(c_docs)],
        blocked_write_roots=[str(c_sim)],
    )
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(d_sim),
        app_catalog=catalog,
        pc_search=PCFileSearch(search_roots=[str(d_sim), str(c_docs)]),
        action_registry=AppActionRegistry(),
    )
    reg = PluginRegistry({"agents": {"workspace": True}})
    reg.register_agent(ws_agent)
    coord = RuleCoordinator(
        registry=reg,
        audit=audit,
        default_root=str(d_sim),
        policy=policy,
        app_catalog=catalog,
    )
    return d_sim, c_sim, policy, coord


def test_order_independent_spotify_browser_search_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _d_sim, _c_sim, _policy, coord = _make_global_stack(tmp_path)

    started_uris: list[str] = []
    opened_urls: list[str] = []
    spawned: list[list[str]] = []
    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda u, new=2: opened_urls.append(u) or True)
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: spawned.append(list(cmd)))

    # ALL natural word orders for Spotify play (zero hardcoded syntax!)
    for prompt in (
        "play blinding lights in spotify",
        "play blinding lights on spotify",
        "play blinding lights from the spotify app",
        "play blinding lights spotify",
        "spotify play blinding lights",
        "in the spotify app, play blinding lights",
        "play blinding lights",
    ):
        resp = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert resp.ok is True, f"Failed for '{prompt}': {resp.message}"
        assert started_uris[-1] == "spotify:search:blinding%20lights", f"Wrong URI for '{prompt}': {started_uris[-1]}"

    # ALL natural word orders for Brave + YouTube tab
    for prompt in (
        "brave open youtube",
        "youtube in brave",
        "open youtube in the brave browser",
        "in my brave browser, open youtube",
    ):
        resp = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert resp.ok is True, f"Failed for '{prompt}': {resp.message}"
        assert spawned[-1][0].lower().endswith("brave.exe")
        assert spawned[-1][1] == "https://www.youtube.com"

    # Standalone web search with no browser named, plus service-first & tail forms
    r_s1 = coord.handle(AgentEvent(trigger="chat", text="search python decorators"))
    assert r_s1.ok is True
    assert opened_urls[-1] == "https://www.google.com/search?q=python+decorators"

    r_s2 = coord.handle(AgentEvent(trigger="chat", text="github search fastmcp"))
    assert r_s2.ok is True
    assert opened_urls[-1] == "https://github.com/search?q=fastmcp"

    r_s3 = coord.handle(AgentEvent(trigger="chat", text="search fastmcp github"))
    assert r_s3.ok is True
    assert opened_urls[-1] == "https://github.com/search?q=fastmcp"

    # Natural order-independent Windows Settings
    for prompt, expected_uri in [
        ("bluetooth settings", "ms-settings:bluetooth"),
        ("open display settings", "ms-settings:display"),
        ("settings wifi", "ms-settings:network-wifi"),
    ]:
        r = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert r.ok is True, f"Failed for '{prompt}': {r.message}"
        assert started_uris[-1] == expected_uri


def test_reason_context_splitting_and_multi_step_chains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d_sim, _c_sim, _policy, coord = _make_global_stack(tmp_path)

    started_uris: list[str] = []
    spawned: list[list[str]] = []
    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: spawned.append(list(cmd)))

    # 1. Reason + Action ("I want to make a website, so open vscode")
    r_ctx = coord.handle(
        AgentEvent(trigger="chat", text="I want to make a website, so open vscode")
    )
    assert r_ctx.ok is True
    assert spawned[-1][0].lower().endswith("code.exe")

    # 2. Reason + fused folder creation ("I want to make a folder called games, so open it in explorer")
    r_fused = coord.handle(
        AgentEvent(trigger="chat", text="I want to make a folder called games, so open it in explorer")
    )
    assert r_fused.ok is True
    assert r_fused.proposal is not None
    assert r_fused.proposal.kind == "create_dir"
    assert Path(r_fused.proposal.target_path).resolve() == (d_sim / "games").resolve()
    assert r_fused.proposal.app_target == "explorer"
    coord.confirm_action(r_fused.proposal.action_id, approved=False)

    # 3. Multi-step chain ("open youtube in brave, then play blinding lights on spotify")
    r_chain = coord.handle(
        AgentEvent(
            trigger="chat",
            text="open youtube in brave, then play blinding lights on spotify",
        )
    )
    assert r_chain.ok is True
    assert r_chain.metadata.get("multi_step_count") == 2
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com"
    assert started_uris[-1] == "spotify:search:blinding%20lights"

    # 4. Multi-step independent apps ("open notepad and open calculator")
    before = len(spawned)
    r_two = coord.handle(AgentEvent(trigger="chat", text="open notepad and open calculator"))
    assert r_two.ok is True
    assert len(spawned) == before + 2
    assert spawned[-2][0].lower().endswith("notepad.exe")
    assert spawned[-1][0].lower().endswith("calc.exe")


def test_create_file_rename_and_blocked_write_root_guard(tmp_path: Path) -> None:
    d_sim, c_sim, policy, coord = _make_global_stack(tmp_path)

    # 1. Natural create_file with inline content -> Tier 1 confirm -> executes safely
    r_cf = coord.handle(
        AgentEvent(trigger="chat", text='create a file notes.md with content "# Hello Sidekick"')
    )
    assert r_cf.ok is True
    assert r_cf.proposal is not None
    assert r_cf.proposal.kind == "create_file"
    assert r_cf.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    r_cf_ok = coord.confirm_action(r_cf.proposal.action_id, approved=True)
    assert r_cf_ok.ok is True
    created = d_sim / "notes.md"
    assert created.is_file()
    assert created.read_text(encoding="utf-8") == "# Hello Sidekick"

    # Refuses to overwrite existing file
    r_dup = coord.handle(AgentEvent(trigger="chat", text="create a file notes.md"))
    assert r_dup.ok is False
    assert "overwrite" in r_dup.message.lower()

    # Refuses creating script/executable files
    r_bat = coord.handle(AgentEvent(trigger="chat", text="create a file evil.bat"))
    assert r_bat.ok is False
    assert "Blocked by PolicyEngine" in r_bat.message

    # 2. Natural safe rename -> Tier 1 confirm -> renames cleanly without overwrite
    r_ren = coord.handle(AgentEvent(trigger="chat", text="rename notes.md to final_notes.md"))
    assert r_ren.ok is True
    assert r_ren.proposal is not None
    assert r_ren.proposal.kind == "rename_path"
    r_ren_ok = coord.confirm_action(r_ren.proposal.action_id, approved=True)
    assert r_ren_ok.ok is True
    assert not created.exists()
    assert (d_sim / "final_notes.md").is_file()

    # 3. blocked_write_roots denies writes even if a C: subfolder is targeted
    dec_c_write = policy.evaluate_action("create_dir", str(c_sim / "Documents" / "nope"))
    assert dec_c_write.allowed is False
    assert dec_c_write.tier == RiskTier.TIER_2_DENIED


def test_production_config_grants_full_d_drive_and_protects_c_drive() -> None:
    cfg = load_config()
    assert cfg.allowed_roots == ["D:\\"]
    assert cfg.blocked_write_roots == ["C:\\"]

    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    _reg, coord, policy, _aud = build_application(cfg, app_catalog=catalog)

    # Global default root is D:\
    assert coord._default_root == "D:\\"

    # Full D:\ drive write proposals allowed (Tier 1)
    dec_d = policy.evaluate_action("create_dir", "D:\\any_global_test_dir_12345")
    assert dec_d.allowed is True
    assert dec_d.tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # C:\ drive write proposals strictly DENIED (Tier 2)
    for c_target in ("C:\\test_dir", "C:\\Users\\test_dir", "C:\\Windows\\test_dir"):
        dec_c = policy.evaluate_action("create_dir", c_target)
        assert dec_c.allowed is False
        assert dec_c.tier == RiskTier.TIER_2_DENIED

    # Natural "create a folder demo on D drive" -> targets D:\demo
    r_d = coord.handle(AgentEvent(trigger="chat", text="create a folder called demo_global on D drive"))
    assert r_d.ok is True
    assert r_d.proposal is not None
    assert Path(r_d.proposal.target_path) == Path("D:\\demo_global")

    # Natural "create a folder demo on C drive" -> strictly DENIED!
    r_c = coord.handle(AgentEvent(trigger="chat", text="create a folder called demo_c on C drive"))
    assert r_c.ok is False
    assert "Blocked by PolicyEngine" in r_c.message
