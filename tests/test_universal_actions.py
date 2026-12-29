"""Comprehensive tests for Sidekick's universal capability-driven app/service action engine."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agents.app_actions import (
    AppActionRegistry,
    ServiceProfile,
    parse_universal_command,
    strip_media_fillers,
    strip_tab_fillers,
)
from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator
from agents.pc_search import PCFileSearch
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent, RiskTier
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_universal_stack(
    tmp_path: Path,
) -> tuple[Path, Path, Path, WorkspaceAgent, RuleCoordinator]:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sidekick").mkdir()
    docs = tmp_path / "user_docs"
    docs.mkdir()
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    apps_spec = [
        ("brave", "Brave Browser", "brave.exe", ["brave", "brave browser"]),
        ("chrome", "Google Chrome", "chrome.exe", ["chrome", "google chrome"]),
        ("vscode", "Visual Studio Code", "Code.exe", ["vscode", "vs code", "visual studio code", "code"]),
        ("notepad", "Notepad", "notepad.exe", ["notepad"]),
        ("explorer", "File Explorer", "explorer.exe", ["explorer", "file explorer"]),
        ("spotify", "Spotify", "Spotify.exe", ["spotify"]),
        ("vlc", "VLC Media Player", "vlc.exe", ["vlc", "vlc player", "vlc media player"]),
    ]
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    for app_id, disp, exe_name, aliases in apps_spec:
        exe_p = fake_bin / exe_name
        exe_p.write_bytes(b"FAKE")
        catalog._register(
            AppEntry(
                app_id=app_id,
                display_name=disp,
                path=str(exe_p),
                kind="exe",
                source="programs",
                aliases=aliases,
            )
        )

    policy = PolicyEngine(
        allowed_roots=[str(ws)],
        read_roots=[str(docs), str(downloads)],
    )
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    pc_search = PCFileSearch(search_roots=[str(ws), str(docs), str(downloads)])
    action_registry = AppActionRegistry()
    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(ws),
        app_catalog=catalog,
        pc_search=pc_search,
        action_registry=action_registry,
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
    return ws, docs, downloads, ws_agent, coord


def test_filler_stripping_and_parser_forms() -> None:
    assert strip_tab_fillers("this tab like youtube") == "youtube"
    assert strip_tab_fillers("a new tab for github") == "github"
    assert strip_tab_fillers("the website reddit") == "reddit"
    assert strip_media_fillers("the song blinding lights") == "blinding lights"
    assert strip_media_fillers("this track called starboy") == "starboy"

    p1 = parse_universal_command("in spotify, play blinding lights")
    assert p1 is not None and p1.app_query == "spotify" and p1.verb == "play" and p1.target == "blinding lights"

    p2 = parse_universal_command("in brave, open this tab like youtube")
    assert p2 is not None and p2.app_query == "brave" and p2.verb == "open"

    p3 = parse_universal_command("in brave, open youtube and play lofi beats")
    assert p3 is not None and p3.via_app == "brave" and p3.app_query == "youtube" and p3.verb == "play" and p3.target == "lofi beats"

    p4 = parse_universal_command("in chrome, search pydantic v2 on stackoverflow")
    assert p4 is not None and p4.via_app == "chrome" and p4.app_query == "stackoverflow" and p4.verb == "search" and p4.target == "pydantic v2"

    p5 = parse_universal_command("/in brave open youtube")
    assert p5 is not None and p5.app_query == "brave" and p5.verb == "open" and p5.target == "youtube"

    p6 = parse_universal_command("in brave, open a new tab")
    assert p6 is not None and p6.app_query == "brave" and p6.verb == "new_tab"


def test_universal_browser_tabs_services_and_nested_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ws, _docs, _dl, _ws_agent, coord = _make_universal_stack(tmp_path)
    started_uris: list[str] = []
    opened_urls: list[str] = []
    spawned: list[list[str]] = []

    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda u, new=2: opened_urls.append(u) or True)
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: spawned.append(list(cmd)))

    # 1. Exact user example: "in brave, open this tab like youtube"
    r1 = coord.handle(AgentEvent(trigger="chat", text="in brave, open this tab like youtube"))
    assert r1.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com"

    # 2. Similarity + abbreviation: "in brav, open yt"
    r2 = coord.handle(AgentEvent(trigger="chat", text="in brav, open yt"))
    assert r2.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com"

    # 3. Subpage inside browser: "in brave, open github trending"
    r3 = coord.handle(AgentEvent(trigger="chat", text="in brave, open github trending"))
    assert r3.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://github.com/trending"

    # 4. Verb-first & slash variants: "open youtube in brave" & "/open github in chrome"
    r4 = coord.handle(AgentEvent(trigger="chat", text="open youtube in brave"))
    assert r4.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com"

    r5 = coord.handle(AgentEvent(trigger="chat", text="/open github in chrome"))
    assert r5.ok is True
    assert spawned[-1][0].lower().endswith("chrome.exe")
    assert spawned[-1][1] == "https://github.com"

    # 5. Nested browser + service: "in brave, open youtube and play lofi beats"
    r6 = coord.handle(AgentEvent(trigger="chat", text="in brave, open youtube and play lofi beats"))
    assert r6.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com/results?search_query=lofi+beats"

    # 6. Nested browser + dev search: "in chrome, search pydantic v2 on stackoverflow"
    r7 = coord.handle(AgentEvent(trigger="chat", text="in chrome, search pydantic v2 on stackoverflow"))
    assert r7.ok is True
    assert spawned[-1][0].lower().endswith("chrome.exe")
    assert spawned[-1][1] == "https://stackoverflow.com/search?q=pydantic+v2"

    # 7. New tab launches browser standalone
    r8 = coord.handle(AgentEvent(trigger="chat", text="in brave, open a new tab"))
    assert r8.ok is True
    assert spawned[-1] == [spawned[-1][0]] and spawned[-1][0].lower().endswith("brave.exe")

    # 8. Exact user example: "in spotify, play the song blinding lights" & typo "in spotfy, play starboy"
    r9 = coord.handle(AgentEvent(trigger="chat", text="in spotify, play the song blinding lights"))
    assert r9.ok is True
    assert started_uris[-1] == "spotify:search:blinding%20lights"

    r10 = coord.handle(AgentEvent(trigger="chat", text="in spotfy, play starboy"))
    assert r10.ok is True
    assert started_uris[-1] == "spotify:search:starboy"

    # 9. Slash form "/in spotify play kesariya"
    r11 = coord.handle(AgentEvent(trigger="chat", text="/in spotify play kesariya"))
    assert r11.ok is True
    assert started_uris[-1] == "spotify:search:kesariya"


def test_universal_services_settings_and_dynamic_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ws, _docs, _dl, ws_agent, coord = _make_universal_stack(tmp_path)
    started_uris: list[str] = []
    opened_urls: list[str] = []

    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda u, new=2: opened_urls.append(u) or True)

    # Built-in universal service profiles
    service_cases = [
        ("in github, search fastmcp", "https://github.com/search?q=fastmcp"),
        ("in reddit, search local llm", "https://www.reddit.com/search/?q=local+llm"),
        ("in wikipedia, search transformer", "https://en.wikipedia.org/w/index.php?search=transformer"),
        ("in arxiv, search attention is all you need", "https://arxiv.org/search/?query=attention+is+all+you+need&searchtype=all"),
        ("in huggingface, search qwen", "https://huggingface.co/search/full-text?q=qwen"),
        ("in leetcode, search two sum", "https://leetcode.com/problemset/?search=two+sum"),
        ("in gmail, open compose", "https://mail.google.com/mail/u/0/#inbox?compose=new"),
        ("in google maps, search hyderabad", "https://www.google.com/maps/search/hyderabad"),
    ]
    for prompt, expected_url in service_cases:
        resp = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert resp.ok is True, f"Failed for '{prompt}': {resp.message}"
        assert opened_urls[-1] == expected_url

    # Windows Settings subpage resolution
    for prompt, expected_uri in [
        ("in settings, open bluetooth", "ms-settings:bluetooth"),
        ("open windows settings display", "ms-settings:display"),
        ("in windows settings, open wifi", "ms-settings:network-wifi"),
    ]:
        resp = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert resp.ok is True
        assert started_uris[-1] == expected_uri

    # Dynamic plugin extensibility: register a brand-new service at runtime with zero parser edits
    ws_agent.action_registry.register(
        ServiceProfile(
            service_id="jira",
            display_name="Jira",
            aliases=["jira"],
            homepage_url="https://jira.atlassian.com",
            search_url_template="https://jira.atlassian.com/issues/?jql=text~%22{q_pct}%22",
            category="productivity",
        )
    )
    r_jira = coord.handle(AgentEvent(trigger="chat", text="in jira, search auth bug"))
    assert r_jira.ok is True
    assert opened_urls[-1] == "https://jira.atlassian.com/issues/?jql=text~%22auth%20bug%22"


def test_universal_desktop_apps_and_security_guardrails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, docs, downloads, _ws_agent, coord = _make_universal_stack(tmp_path)

    resume = docs / "Quarterly_Resume.md"
    resume.write_text("# Resume\n", encoding="utf-8")
    demo_mp3 = docs / "demo_song.mp3"
    demo_mp3.write_bytes(b"ID3_STUB")
    deploy_bat = docs / "deploy.bat"
    deploy_bat.write_text("@echo off\n", encoding="utf-8")

    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    spawned: list[list[str]] = []
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: spawned.append(list(cmd)))

    # 1. "in vsc, open sidekick" -> similarity resolves vscode + opens workspace folder
    r_vsc = coord.handle(AgentEvent(trigger="chat", text="in vsc, open sidekick"))
    assert r_vsc.ok is True
    assert spawned[-1][0].lower().endswith("code.exe")
    assert Path(spawned[-1][1]).resolve() == (ws / "sidekick").resolve()

    # 2. "in notepad, open quarterly resume" -> PCFileSearch finds file in read_root + opens in Notepad
    r_np = coord.handle(AgentEvent(trigger="chat", text="in notepad, open quarterly resume"))
    assert r_np.ok is True
    assert spawned[-1][0].lower().endswith("notepad.exe")
    assert Path(spawned[-1][1]).resolve() == resume.resolve()

    # 3. "in explorer, open downloads" -> resolves special Windows user folder
    r_dl = coord.handle(AgentEvent(trigger="chat", text="in explorer, open downloads"))
    assert r_dl.ok is True
    assert spawned[-1][0].lower().endswith("explorer.exe")
    assert Path(spawned[-1][1]).resolve() == downloads.resolve()

    # 4. "in vlc, play demo song" -> local safe audio file opened in VLC
    r_vlc = coord.handle(AgentEvent(trigger="chat", text="in vlc, play demo song"))
    assert r_vlc.ok is True
    assert spawned[-1][0].lower().endswith("vlc.exe")
    assert Path(spawned[-1][1]).resolve() == demo_mp3.resolve()

    # 5. Script file via universal phrasing MUST still require Tier 1 confirmation
    prev_len = len(spawned)
    r_bat = coord.handle(AgentEvent(trigger="chat", text=f'in notepad, open "{deploy_bat}"'))
    assert r_bat.ok is True
    assert r_bat.proposal is not None
    assert r_bat.proposal.kind == "open_file"
    assert r_bat.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert len(spawned) == prev_len

    # 6. Security: blocked LOLBins, unsafe URL schemes, and SystemRoot paths MUST be Tier 2 denied
    for evil_prompt in (
        "in mshta, open youtube",
        "in regedit, open plan.md",
        "in brave, open javascript:alert(1)",
        "in brave, open file:///C:/Windows/win.ini",
        "in notepad, open C:\\Windows\\System32\\drivers\\etc\\hosts",
    ):
        r_bad = coord.handle(AgentEvent(trigger="chat", text=evil_prompt))
        assert r_bad.ok is False, f"Expected denial for '{evil_prompt}'"
        assert "Blocked by PolicyEngine" in r_bad.message
    assert len(spawned) == prev_len

    # 7. Honest response when desktop app lacks an in-app search deep-link
    r_np_search = coord.handle(AgentEvent(trigger="chat", text="in notepad, search hello"))
    assert r_np_search.ok is False
    assert "Parts 3–4" in r_np_search.message

    # 8. Unknown app/service gives helpful disambiguation
    r_unk = coord.handle(AgentEvent(trigger="chat", text="in githb_typo, search hello"))
    assert r_unk.ok is False
    assert "Could not match" in r_unk.message
