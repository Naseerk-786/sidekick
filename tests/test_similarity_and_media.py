"""Tests for multi-signal similarity search, PC-wide read-only discovery, and compound media/browser commands."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.app_discovery import AppCatalog, AppEntry, score_similarity
from agents.coordinator import RuleCoordinator
from agents.pc_search import PCFileSearch
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import SidekickConfig
from core.contracts import AgentEvent, RiskTier
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_similarity_stack(
    tmp_path: Path,
    *,
    include_spotify: bool = True,
) -> tuple[Path, Path, Path, PolicyEngine, AuditLogger, AppCatalog, WorkspaceAgent, RuleCoordinator]:
    ws = tmp_path / "ws"
    ws.mkdir()
    docs = tmp_path / "docs_read_root"
    docs.mkdir()
    priv = docs / "secrets"
    priv.mkdir()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    brave_exe = fake_bin / "brave.exe"
    brave_exe.write_bytes(b"FAKE")
    code_exe = fake_bin / "Code.exe"
    code_exe.write_bytes(b"FAKE")
    explorer_exe = fake_bin / "explorer.exe"
    explorer_exe.write_bytes(b"FAKE")
    spotify_exe = fake_bin / "Spotify.exe"
    spotify_exe.write_bytes(b"FAKE")
    ppt_exe = fake_bin / "POWERPNT.exe"
    ppt_exe.write_bytes(b"FAKE")

    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    entries = [
        AppEntry(
            app_id="brave",
            display_name="Brave Browser",
            path=str(brave_exe),
            kind="exe",
            source="programs",
            aliases=["brave", "brave browser"],
        ),
        AppEntry(
            app_id="vscode",
            display_name="Visual Studio Code",
            path=str(code_exe),
            kind="exe",
            source="programs",
            aliases=["vscode", "vs code", "visual studio code", "code"],
        ),
        AppEntry(
            app_id="explorer",
            display_name="File Explorer",
            path=str(explorer_exe),
            kind="exe",
            source="builtin",
            aliases=["explorer", "file explorer"],
        ),
        AppEntry(
            app_id="powerpoint",
            display_name="Microsoft PowerPoint",
            path=str(ppt_exe),
            kind="exe",
            source="registry",
            aliases=["powerpoint", "ppt", "ms powerpoint", "microsoft powerpoint"],
        ),
    ]
    if include_spotify:
        entries.append(
            AppEntry(
                app_id="spotify",
                display_name="Spotify",
                path=str(spotify_exe),
                kind="exe",
                source="programs",
                aliases=["spotify"],
            )
        )
    for ent in entries:
        catalog._register(ent)

    policy = PolicyEngine(
        allowed_roots=[str(ws)],
        private_folders=[str(priv)],
        read_roots=[str(docs)],
    )
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    pc_search = PCFileSearch(search_roots=[str(ws), str(docs)])
    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(ws),
        app_catalog=catalog,
        pc_search=pc_search,
    )
    registry = PluginRegistry({"agents": {"workspace": True}})
    registry.register_agent(ws_agent)
    coord = RuleCoordinator(
        registry=registry,
        audit=audit,
        default_root=str(ws),
        policy=policy,
        app_catalog=catalog,
    )
    return ws, docs, priv, policy, audit, catalog, ws_agent, coord


def test_score_similarity_multi_signal_matching() -> None:
    assert score_similarity("brave", "Brave Browser") >= 0.90
    assert score_similarity("brav", "Brave Browser") >= 0.80
    assert score_similarity("bravebrowser", "Brave Browser") == 0.97
    assert score_similarity("vsc", "Visual Studio Code") == 0.90
    assert score_similarity("spotfy", "Spotify") >= 0.72
    assert score_similarity("zzzzzz", "Brave Browser") < 0.35


def test_app_catalog_similarity_resolution_and_blocked_typo_guard(tmp_path: Path) -> None:
    _ws, _docs, _priv, _policy, _audit, catalog, _ws_agent, _coord = _make_similarity_stack(tmp_path)

    for query, expected_id in [
        ("brave", "brave"),
        ("brave browser", "brave"),
        ("brav", "brave"),
        ("vsc", "vscode"),
        ("spotfy", "spotify"),
        ("ppt", "powerpoint"),
        ("powerpnt", "powerpoint"),
    ]:
        entry, score, suggestions = catalog.resolve_with_score(query)
        assert entry is not None, f"Expected '{query}' to resolve to '{expected_id}'"
        assert entry.app_id == expected_id
        assert score >= 0.72
        assert suggestions

    # Typo guard must block close typos of admin / LOLBin utilities
    for bad_typo in ("regedt", "msht", "diskprt", "shudown", "certutl"):
        entry, score, suggestions = catalog.resolve_with_score(bad_typo)
        assert entry is None
        assert score == 0.0
        assert suggestions == []

    # Ranked listing puts best similarity hit first
    filtered = catalog.list_apps("brav")
    assert filtered and filtered[0].app_id == "brave"


def test_pc_file_search_similarity_privacy_and_disambiguation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, docs, priv, _policy, _audit, _catalog, _ws_agent, coord = _make_similarity_stack(tmp_path)

    resume_pdf = docs / "Quarterly_Resume_2026.pdf"
    resume_pdf.write_text("pdf stub", encoding="utf-8")
    deploy_bat = docs / "deploy_helper.bat"
    deploy_bat.write_text("@echo off\n", encoding="utf-8")

    # Private folder and .env-guarded folder must NEVER leak via /find or open
    secret_doc = priv / "secret_resume.pdf"
    secret_doc.write_text("secret", encoding="utf-8")
    env_dir = docs / "env_project"
    env_dir.mkdir()
    (env_dir / ".env").write_text("API_KEY=123", encoding="utf-8")
    (env_dir / "env_resume.pdf").write_text("hidden", encoding="utf-8")

    # Ignored .git and .venv directories must be skipped by PCFileSearch
    git_dir = ws / ".git"
    git_dir.mkdir()
    (git_dir / "resume_internal.txt").write_text("skip", encoding="utf-8")
    venv_dir = ws / ".venv"
    venv_dir.mkdir()
    (venv_dir / "resume_venv.txt").write_text("skip", encoding="utf-8")

    # /find returns safe hits and excludes private, .env, .git, and .venv paths
    resp_find = coord.handle(AgentEvent(trigger="chat", text="/find resume"))
    assert resp_find.ok is True
    assert "Quarterly_Resume_2026.pdf" in resp_find.message
    assert "secret_resume.pdf" not in resp_find.message
    assert "env_resume.pdf" not in resp_find.message
    assert "resume_internal.txt" not in resp_find.message
    assert "resume_venv.txt" not in resp_find.message

    # Natural-language find phrasing
    resp_where = coord.handle(AgentEvent(trigger="chat", text="where is quarterly resume?"))
    assert resp_where.ok is True
    assert "Quarterly_Resume_2026.pdf" in resp_where.message

    resp_search_pc = coord.handle(AgentEvent(trigger="chat", text="search my pc for brave"))
    assert resp_search_pc.ok is True
    assert "Brave Browser" in resp_search_pc.message

    opened_files: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda p: opened_files.append(str(p)), raising=False)

    # High-confidence safe PC file opens smoothly via natural language
    resp_open_resume = coord.handle(AgentEvent(trigger="chat", text="open quarterly resume 2026"))
    assert resp_open_resume.ok is True
    assert resp_open_resume.proposal is None
    assert len(opened_files) == 1
    assert Path(opened_files[0]).resolve() == resume_pdf.resolve()

    # Extensionless fallback MUST NOT auto-open or stage a .bat script silently
    resp_bat_stem = coord.handle(AgentEvent(trigger="chat", text="open deploy_helper"))
    assert resp_bat_stem.ok is False
    assert resp_bat_stem.proposal is None
    assert len(opened_files) == 1

    # Explicit path to .bat in read_root stages mandatory Tier 1 confirmation
    resp_bat_explicit = coord.handle(AgentEvent(trigger="chat", text=f'/open "{deploy_bat}"'))
    assert resp_bat_explicit.ok is True
    assert resp_bat_explicit.proposal is not None
    assert resp_bat_explicit.proposal.kind == "open_file"
    assert resp_bat_explicit.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # Unmatched query returns helpful suggestions / /find hint instead of crashing
    resp_miss = coord.handle(AgentEvent(trigger="chat", text="open bravv_xyz"))
    assert resp_miss.ok is False
    assert "Could not confidently match" in resp_miss.message


def test_policy_engine_read_roots_system_hard_block_and_deep_links(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    safe_md = docs / "notes.md"
    safe_md.write_text("# Notes\n", encoding="utf-8")
    script_ps1 = docs / "run.ps1"
    script_ps1.write_text("Write-Host hi\n", encoding="utf-8")

    # Even if C:\Windows is mistakenly listed in read_roots, it MUST stay hard-blocked
    policy = PolicyEngine(
        allowed_roots=[str(ws)],
        read_roots=[str(docs), "C:\\Windows"],
    )

    # Read-only safe file & tree inside read_roots -> Tier 0 allowed
    dec_md = policy.evaluate_action("open_file", str(safe_md))
    assert dec_md.allowed is True
    assert dec_md.tier == RiskTier.TIER_0_READ_ONLY

    dec_tree = policy.evaluate_action("scan_tree", str(docs))
    assert dec_tree.allowed is True
    assert dec_tree.tier == RiskTier.TIER_0_READ_ONLY

    # Script in read_roots -> Tier 1 confirm required
    dec_ps1 = policy.evaluate_action("open_file", str(script_ps1))
    assert dec_ps1.allowed is True
    assert dec_ps1.tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # Writes (create_dir / scaffold) inside read_roots -> Tier 2 DENIED
    dec_mkdir = policy.evaluate_action("create_dir", str(docs / "new_folder"))
    assert dec_mkdir.allowed is False
    assert dec_mkdir.tier == RiskTier.TIER_2_DENIED

    dec_scaf = policy.evaluate_action("scaffold", str(docs / "new_proj"))
    assert dec_scaf.allowed is False
    assert dec_scaf.tier == RiskTier.TIER_2_DENIED

    # Windows SystemRoot hard block
    dec_win = policy.evaluate_action("scan_tree", "C:\\Windows")
    assert dec_win.allowed is False
    assert dec_win.tier == RiskTier.TIER_2_DENIED

    dec_cmd = policy.evaluate_action("open_file", "C:\\Windows\\System32\\notepad.exe")
    assert dec_cmd.allowed is False
    assert dec_cmd.tier == RiskTier.TIER_2_DENIED

    # Deep-link whitelist vs unsafe URIs
    for ok_uri in (
        "spotify:search:blinding%20lights",
        "spotify:track:0VjIjW4GlUZAMYd2vXMi3b",
        "ms-settings:",
        "ms-settings:display",
    ):
        d = policy.evaluate_action("open_deep_link", ok_uri)
        assert d.allowed is True
        assert d.tier == RiskTier.TIER_0_READ_ONLY

    for bad_uri in (
        "",
        "ms-msdt:/id",
        "javascript:alert(1)",
        "file:///C:/Windows/win.ini",
        "spotify:search:hello world",
        "spotify:search:a&calc",
        "spotify:search:a|b",
        "spotify:search:a;b",
        'spotify:search:"quoted"',
    ):
        d = policy.evaluate_action("open_deep_link", bad_uri)
        assert d.allowed is False
        assert d.tier == RiskTier.TIER_2_DENIED


def test_compound_media_browser_and_settings_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ws, _docs, _priv, _policy, _audit, _catalog, _ws_agent, coord = _make_similarity_stack(
        tmp_path, include_spotify=True
    )

    started_uris: list[str] = []
    opened_urls: list[str] = []
    spawned_cmds: list[list[str]] = []

    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda u, new=2: opened_urls.append(u) or True)
    monkeypatch.setattr(
        "agents.workspace_agent.subprocess.Popen",
        lambda cmd, **kw: spawned_cmds.append(list(cmd)),
    )

    # 1. Spotify installed -> opens spotify:search:<encoded> deep link
    r_spot = coord.handle(
        AgentEvent(trigger="chat", text="open spotify and start playing blinding lights")
    )
    assert r_spot.ok is True
    assert started_uris[-1] == "spotify:search:blinding%20lights"

    # 2. Windows Settings -> opens ms-settings:
    r_set = coord.handle(AgentEvent(trigger="chat", text="open windows settings"))
    assert r_set.ok is True
    assert started_uris[-1] == "ms-settings:"

    # 3. Play on YouTube (default browser)
    r_yt = coord.handle(AgentEvent(trigger="chat", text="play lofi hip hop on youtube"))
    assert r_yt.ok is True
    assert opened_urls[-1] == "https://www.youtube.com/results?search_query=lofi+hip+hop"

    # 4. Open Brave and play on YouTube
    r_yt_brave = coord.handle(
        AgentEvent(trigger="chat", text="open brave and play lofi beats on youtube")
    )
    assert r_yt_brave.ok is True
    assert spawned_cmds[-1][0].lower().endswith("brave.exe")
    assert spawned_cmds[-1][1] == "https://www.youtube.com/results?search_query=lofi+beats"

    # 5. Open Brave and search topic
    r_bsearch = coord.handle(AgentEvent(trigger="chat", text="open brave and search python asyncio"))
    assert r_bsearch.ok is True
    assert spawned_cmds[-1][0].lower().endswith("brave.exe")
    assert spawned_cmds[-1][1] == "https://www.google.com/search?q=python+asyncio"

    # 6. Search X on Brave
    r_sin = coord.handle(AgentEvent(trigger="chat", text="search fastapi middleware on brave"))
    assert r_sin.ok is True
    assert spawned_cmds[-1][0].lower().endswith("brave.exe")
    assert spawned_cmds[-1][1] == "https://www.google.com/search?q=fastapi+middleware"

    # 7. Google shorthand
    r_goog = coord.handle(AgentEvent(trigger="chat", text="google pytest fixtures"))
    assert r_goog.ok is True
    assert opened_urls[-1] == "https://www.google.com/search?q=pytest+fixtures"

    # 8. Open Brave and go to domain
    r_goto = coord.handle(AgentEvent(trigger="chat", text="open brave and go to github.com"))
    assert r_goto.ok is True
    assert spawned_cmds[-1][0].lower().endswith("brave.exe")
    assert spawned_cmds[-1][1] == "https://github.com"

    # 9. Standalone web shorthand ("open youtube") -> Tier 1 external URL confirm
    r_web = coord.handle(AgentEvent(trigger="chat", text="open youtube"))
    assert r_web.ok is True
    assert r_web.proposal is not None
    assert r_web.proposal.kind == "open_url"
    assert r_web.proposal.target_path == "https://www.youtube.com"

    # 10. Security: blocked LOLBin as browser MUST be denied without launching anything
    prev_spawn_len = len(spawned_cmds)
    prev_url_len = len(opened_urls)
    r_evil_browser = coord.handle(AgentEvent(trigger="chat", text="open mshta and search evil"))
    assert r_evil_browser.ok is False
    assert "Blocked by PolicyEngine" in r_evil_browser.message
    assert len(spawned_cmds) == prev_spawn_len
    assert len(opened_urls) == prev_url_len

    # 11. Security: unsafe URL scheme in browser_goto MUST be denied
    r_evil_url = coord.handle(AgentEvent(trigger="chat", text="open brave and go to javascript:alert(1)"))
    assert r_evil_url.ok is False
    assert "Blocked by PolicyEngine" in r_evil_url.message
    assert len(spawned_cmds) == prev_spawn_len


def test_spotify_web_fallback_when_desktop_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ws, _docs, _priv, _policy, _audit, _catalog, _ws_agent, coord = _make_similarity_stack(
        tmp_path, include_spotify=False
    )
    opened_urls: list[str] = []
    started_uris: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda u, new=2: opened_urls.append(u) or True)

    resp = coord.handle(AgentEvent(trigger="chat", text="play blinding lights on spotify"))
    assert resp.ok is True
    assert started_uris == []
    assert opened_urls == ["https://open.spotify.com/search/blinding%20lights"]


def test_build_application_wires_read_roots_and_pc_search(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    docs = tmp_path / "user_docs"
    docs.mkdir()
    report = docs / "internship_report.md"
    report.write_text("# Report\n", encoding="utf-8")

    cfg = SidekickConfig(
        allowed_roots=[str(ws)],
        search_roots=[str(docs)],
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    _registry, coord, policy, _audit = build_application(cfg, app_catalog=catalog)

    # default_root stays isolated to allowed_roots[0]
    assert coord._default_root == str(ws)

    # Read-only open_file works on search_root; mkdir is denied on search_root
    assert policy.evaluate_action("open_file", str(report)).allowed is True
    assert policy.evaluate_action("create_dir", str(docs / "blocked_dir")).allowed is False

    # /find discovers file in configured search_roots
    resp = coord.handle(AgentEvent(trigger="chat", text="/find internship report"))
    assert resp.ok is True
    assert "internship_report.md" in resp.message
