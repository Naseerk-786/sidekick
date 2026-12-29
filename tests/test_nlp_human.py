"""Tests for human-first NLP understanding, conversational smalltalk, and human limit explanations."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agents.app_actions import AppActionRegistry
from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.nlp_router import explain_out_of_limits, normalize_human_input
from agents.pc_search import PCFileSearch
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _make_nlp_stack(tmp_path: Path) -> tuple[Path, Path, RuleCoordinator]:
    ws = tmp_path / "ws"
    ws.mkdir()
    sub = ws / "sidekick"
    sub.mkdir()
    subprocess.run(["git", "init"], cwd=str(ws), check=True, capture_output=True)
    (ws / "plan.md").write_text("# Plan\n", encoding="utf-8")

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "Quarterly_Resume.pdf").write_text("pdf", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    for app_id, disp, exe_name, aliases in [
        ("brave", "Brave Browser", "brave.exe", ["brave", "brave browser"]),
        ("spotify", "Spotify", "Spotify.exe", ["spotify"]),
        ("vscode", "Visual Studio Code", "Code.exe", ["vscode", "vs code", "code"]),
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

    policy = PolicyEngine(allowed_roots=[str(ws)], read_roots=[str(docs)])
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(ws),
        app_catalog=catalog,
        pc_search=PCFileSearch(search_roots=[str(ws), str(docs)]),
        action_registry=AppActionRegistry(),
    )
    git_agent = GitToolsAgent(policy, audit, default_repo=str(ws))
    registry = PluginRegistry({"agents": {"workspace": True, "git_tools": True}})
    registry.register_agent(ws_agent)
    registry.register_agent(git_agent)
    coord = RuleCoordinator(
        registry=registry,
        audit=audit,
        default_root=str(ws),
        policy=policy,
        app_catalog=catalog,
    )
    return ws, docs, coord


def test_human_speech_normalization() -> None:
    assert (
        normalize_human_input("Hey Sidekick, could you please pull up youtube in brave for me?")
        == "open youtube in brave?"
        or normalize_human_input("Hey Sidekick, could you please pull up youtube in brave for me?")
        == "open youtube in brave"
    )
    assert (
        normalize_human_input("i want to put on blinding lights on spotify please")
        == "play blinding lights on spotify"
    )
    assert (
        normalize_human_input("where did i save my quarterly resume?")
        == "find my quarterly resume?"
    )
    # Slash commands stay untouched
    assert normalize_human_input("/open D:\\winterintern") == "/open D:\\winterintern"


def test_conversational_human_commands_and_smalltalk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, _docs, coord = _make_nlp_stack(tmp_path)

    started_uris: list[str] = []
    spawned: list[list[str]] = []
    real_popen = subprocess.Popen

    def _safe_popen(cmd, **kw):
        if cmd and str(cmd[0]).lower().endswith("git"):
            return real_popen(cmd, **kw)
        spawned.append(list(cmd))
        return None

    monkeypatch.setattr(os, "startfile", lambda p: started_uris.append(str(p)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", _safe_popen)

    # 1. Warm greetings, thanks, and capability questions
    r_hi = coord.handle(AgentEvent(trigger="chat", text="Hey Sidekick"))
    assert r_hi.ok is True and "Sidekick" in r_hi.message

    r_thx = coord.handle(AgentEvent(trigger="chat", text="thank you!"))
    assert r_thx.ok is True

    r_cap = coord.handle(AgentEvent(trigger="chat", text="what can you do?"))
    assert r_cap.ok is True and "Apps, browser tabs" in r_cap.message

    # 2. Casual human speech -> browser tab & Spotify
    r_brave = coord.handle(
        AgentEvent(
            trigger="chat",
            text="Hey Sidekick, could you please pull up youtube in brave for me?",
        )
    )
    assert r_brave.ok is True
    assert spawned[-1][0].lower().endswith("brave.exe")
    assert spawned[-1][1] == "https://www.youtube.com"

    r_spot = coord.handle(
        AgentEvent(
            trigger="chat",
            text="i want to put on blinding lights on spotify please",
        )
    )
    assert r_spot.ok is True
    assert started_uris[-1] == "spotify:search:blinding%20lights"

    # 3. Casual PC file search
    r_find = coord.handle(AgentEvent(trigger="chat", text="where did i save my quarterly resume?"))
    assert r_find.ok is True
    assert "Quarterly_Resume.pdf" in r_find.message

    # 4. Natural developer questions (Git, folder contents, status, workspace switch, scaffold)
    r_git = coord.handle(AgentEvent(trigger="chat", text="what changed in my git repo?"))
    assert r_git.ok is True and "unborn HEAD" in r_git.message

    r_tree = coord.handle(AgentEvent(trigger="chat", text="what's inside this folder?"))
    assert r_tree.ok is True and "plan.md" in r_tree.message

    r_ram = coord.handle(AgentEvent(trigger="chat", text="how much ram are you using?"))
    assert r_ram.ok is True and "Process Memory" in r_ram.message

    r_apps = coord.handle(AgentEvent(trigger="chat", text="what apps do i have installed?"))
    assert r_apps.ok is True and "Brave Browser" in r_apps.message

    r_sw = coord.handle(AgentEvent(trigger="chat", text="let's switch to sidekick"))
    assert r_sw.ok is True and coord.last_workspace == str((ws / "sidekick").resolve())

    r_scaf = coord.handle(
        AgentEvent(trigger="chat", text="can you make a new python project called demo_app?")
    )
    assert r_scaf.ok is True and r_scaf.proposal is not None and r_scaf.proposal.kind == "scaffold"


def test_human_out_of_limits_explanations(tmp_path: Path) -> None:
    _ws, _docs, coord = _make_nlp_stack(tmp_path)

    cases = [
        ("open whatsapp and text Rahul, 'Hello, good morning.'", "limit_messaging", "open whatsapp"),
        ("send a message to mom on whatsapp saying hi", "limit_messaging", "irreversible"),
        ("delete all files in sidekick", "limit_destructive", "sandboxed"),
        ("git push origin main", "limit_destructive", "Git history"),
        ("hey sidekick, look at my screen and fix this error", "limit_vision_part3", "Part 3"),
        ("turn up the volume please", "limit_system_control", "in settings, open sound"),
        ("pause spotify", "limit_in_app_ui", "already-open windows"),
        ("explain how transformers work?", "limit_llm_part2", "Part 2"),
        ("blorp zzz nonsensical input", "limit_unrecognized", "not quite sure"),
    ]
    for prompt, expected_tag, expected_phrase in cases:
        tag, _msg = explain_out_of_limits(prompt)
        assert tag == expected_tag, f"Wrong limit tag for '{prompt}': got {tag}"
        resp = coord.handle(AgentEvent(trigger="chat", text=prompt))
        assert resp.ok is False, f"Expected ok=False for out-of-limits '{prompt}'"
        assert expected_phrase.lower() in resp.message.lower(), f"Missing '{expected_phrase}' in: {resp.message}"
