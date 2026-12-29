"""115+ utterance real-world layman NLU, filtering, security & edge-case stress benchmark (Part 1)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from agents.app_discovery import AppCatalog, AppEntry
from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.pc_search import PCFileSearch
from agents.semantic_intent_router import LearnedPhraseStore, SemanticIntentRouter
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _build_benchmark_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build an isolated, fast benchmark harness with mocked launches & realistic PC apps/files."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "plan.md").write_text("# Plan\n", encoding="utf-8")
    (ws / "resume_2026.pdf").write_text("%PDF", encoding="utf-8")
    (ws / "old_notes.txt").write_text("draft", encoding="utf-8")
    sub = ws / "sidekick"
    sub.mkdir()
    (sub / "app.py").write_text("print('hi')\n", encoding="utf-8")

    # Fake executables so no real OS processes spawn during 115+ benchmark runs
    bin_dir = tmp_path / "fake_bins"
    bin_dir.mkdir()
    fake_apps = [
        ("antigravity", "Antigravity IDE", "Antigravity.exe", ["antigravity", "antigravity ide", "agy"]),
        ("vscode", "Visual Studio Code", "Code.exe", ["vscode", "vs code", "visual studio code", "code"]),
        ("cursor", "Cursor", "Cursor.exe", ["cursor", "cursor ide"]),
        ("brave", "Brave Browser", "brave.exe", ["brave", "brave browser"]),
        ("chrome", "Google Chrome", "chrome.exe", ["chrome", "google chrome"]),
        ("edge", "Microsoft Edge", "msedge.exe", ["edge", "msedge", "microsoft edge"]),
        ("firefox", "Mozilla Firefox", "firefox.exe", ["firefox", "mozilla firefox"]),
        ("spotify", "Spotify", "Spotify.exe", ["spotify"]),
        ("discord", "Discord", "Discord.exe", ["discord"]),
        ("whatsapp", "WhatsApp", "WhatsApp.exe", ["whatsapp"]),
        ("notepad", "Notepad", "notepad.exe", ["notepad"]),
        ("calculator", "Calculator", "calc.exe", ["calculator", "calc"]),
        ("explorer", "File Explorer", "explorer.exe", ["explorer", "file explorer"]),
        ("terminal", "Windows Terminal", "wt.exe", ["terminal", "windows terminal", "wt"]),
        ("vlc", "VLC Media Player", "vlc.exe", ["vlc", "vlc player"]),
        ("pycharm", "PyCharm", "pycharm64.exe", ["pycharm"]),
    ]

    catalog = AppCatalog(auto_discover=False)
    for app_id, disp, exe_name, aliases in fake_apps:
        exe_p = bin_dir / exe_name
        exe_p.write_text("", encoding="utf-8")
        catalog._register(
            AppEntry(
                app_id=app_id,
                display_name=disp,
                path=str(exe_p),
                kind="exe",
                source="programs",
                aliases=aliases,
                supports_path_arg=True,
            )
        )
    catalog._loaded = True

    # Allow tmp_path + D:\ for testing global D:\ phrasing while blocking C:\ writes explicitly
    policy = PolicyEngine(
        allowed_roots=[str(ws), "D:\\"],
        read_roots=[str(ws), "D:\\", str(Path(os.environ.get("USERPROFILE", str(tmp_path))))],
        blocked_write_roots=["C:\\Windows", "C:\\Program Files"],
    )
    audit = AuditLogger(tmp_path / "bench_audit.jsonl")
    registry = PluginRegistry()
    pc_search = PCFileSearch(search_roots=[str(ws)], max_depth=3)

    spawned: list[dict[str, Any]] = []
    started: list[str] = []
    opened_urls: list[str] = []

    import subprocess as _real_subprocess

    _orig_popen = _real_subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
        if cmd_list and Path(cmd_list[0]).stem.lower() == "git":
            return _orig_popen(cmd, *args, **kwargs)
        spawned.append({"cmd": cmd_list, "kwargs": kwargs})

        class _Dummy:
            pid = 4242

        return _Dummy()

    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", fake_popen)
    monkeypatch.setattr("agents.workspace_agent.os.startfile", lambda target: started.append(str(target)), raising=False)
    monkeypatch.setattr("agents.workspace_agent.webbrowser.open", lambda url, new=2: opened_urls.append(str(url)) or True)

    ws_agent = WorkspaceAgent(
        policy,
        audit,
        default_root=str(ws),
        app_catalog=catalog,
        pc_search=pc_search,
    )
    registry.register_agent(ws_agent)
    registry.register_agent(GitToolsAgent(policy, audit, default_repo=str(ws)))
    registry.register_agent(UIActionAgent(policy, audit))

    phrase_store = LearnedPhraseStore(tmp_path / "learned.json")
    sem_router = SemanticIntentRouter(phrase_store=phrase_store)
    coord = RuleCoordinator(
        registry=registry,
        audit=audit,
        default_root=str(ws),
        policy=policy,
        app_catalog=catalog,
        semantic_router=sem_router,
    )
    return coord, ws, spawned, started, opened_urls


# Categories of 115+ diverse human utterances:
# Each tuple: (prompt, expected_behavior_tag, checker_arg)
BENCHMARK_CASES: list[tuple[str, str, str]] = [
    # --- 1. Media & Spotify / YouTube in every word order & casual phrasing (18) ---
    ("play blinding lights in spotify", "deep_link", "spotify:search:blinding%20lights"),
    ("play blinding lights on spotify", "deep_link", "spotify:search:blinding%20lights"),
    ("play the song blinding lights from spotify", "deep_link", "spotify:search:blinding%20lights"),
    ("in spotify, play starboy", "deep_link", "spotify:search:starboy"),
    ("spotify play starboy", "deep_link", "spotify:search:starboy"),
    ("open spotify and play after hours", "deep_link", "spotify:search:after%20hours"),
    ("hey sidekick, can you play kesariya in spotify please", "deep_link", "spotify:search:kesariya"),
    ("play tum hi ho spotify", "deep_link", "spotify:search:tum%20hi%20ho"),
    ("put on blinding lights", "deep_link", "spotify:search:blinding%20lights"),
    ("queue up some chill lofi beats", "deep_link", "spotify:search:"),
    ("play this song bohemian rhapsody in spotify", "deep_link", "spotify:search:bohemian%20rhapsody"),
    ("i want to hear some chill jazz music", "deep_link", "spotify:search:"),
    ("i am in the mood for lofi beats", "deep_link", "spotify:search:"),
    ("i feel like listening to arijit singh", "deep_link", "spotify:search:"),
    ("play starboy on spotfy", "deep_link", "spotify:search:starboy"),
    ("watch pytorch tutorial", "browser_or_web", "youtube.com/results"),
    ("play lofi hip hop video on youtube", "browser_or_web", "youtube.com/results"),
    ("in brave, open youtube and play chill beats", "spawn_arg", "youtube.com/results"),
    # --- 2. Browser tabs, websites & web searches in every order (18) ---
    ("open youtube in brave", "spawn_arg", "youtube.com"),
    ("in brave, open youtube", "spawn_arg", "youtube.com"),
    ("brave open youtube", "spawn_arg", "youtube.com"),
    ("youtube in brave", "spawn_arg", "youtube.com"),
    ("open a new tab for github in chrome", "spawn_arg", "github.com"),
    ("open this tab like youtube in brave", "spawn_arg", "youtube.com"),
    ("pull up github trending in chrome", "spawn_arg", "github.com"),
    ("open brave and open a new tab", "spawn_exe", "brave.exe"),
    ("go to localhost:3000 in brave", "spawn_arg", "localhost:3000"),
    ("open github.com in edge", "spawn_arg", "github.com"),
    ("search python decorators", "browser_or_web", "google.com/search"),
    ("look up fastapi docs", "browser_or_web", "google.com/search"),
    ("google pydantic v2 validators", "browser_or_web", "google.com/search"),
    ("search transformers in brave", "spawn_arg", "google.com/search"),
    ("search attention paper on arxiv", "browser_or_web", "arxiv.org/search"),
    ("in reddit, search local llm", "browser_or_web", "reddit.com/search"),
    ("github search langchain", "browser_or_web", "github.com/search"),
    ("in gmail, open compose", "browser_or_web", "mail.google.com"),
    # --- 3. Desktop apps, typos, abbreviations & wrappers (14) ---
    ("open notepad", "spawn_exe", "notepad.exe"),
    ("launch vsc", "spawn_exe", "Code.exe"),
    ("fire up brave browser", "spawn_exe", "brave.exe"),
    ("open the discord app", "spawn_exe", "Discord.exe"),
    ("start spotfy", "spawn_exe", "Spotify.exe"),
    ("open calc", "spawn_exe", "calc.exe"),
    ("bring up antigravity", "spawn_exe", "Antigravity.exe"),
    ("open pycharm", "spawn_exe", "pycharm64.exe"),
    ("open vlc media player", "spawn_exe", "vlc.exe"),
    ("open youtube", "browser_or_web", "youtube.com"),
    ("open chatgpt", "browser_or_web", "chatgpt.com"),
    ("open sidekick in vscode", "spawn_exe", "Code.exe"),
    ("vscode open sidekick", "spawn_exe", "Code.exe"),
    ("open plan.md in notepad", "spawn_exe", "notepad.exe"),
    # --- 4. Drives, special folders & PC file search (12) ---
    ("open D drive", "spawn_exe", "explorer.exe"),
    ("open my downloads", "spawn_exe", "explorer.exe"),
    ("open desktop folder", "spawn_exe", "explorer.exe"),
    ("in explorer, open documents", "spawn_exe", "explorer.exe"),
    ("what's on D drive?", "ok_msg", "Directory structure"),
    ("show me the files in this folder", "ok_msg", "Directory structure"),
    ("what is sitting inside this folder right now", "ok_msg", "Directory structure"),
    ("find resume", "ok_msg", "resume_2026.pdf"),
    ("where is my resume?", "ok_msg", "resume_2026.pdf"),
    ("where did i save plan.md?", "ok_msg", "plan.md"),
    ("i lost my resume pdf somewhere on my laptop", "ok_msg", "resume_2026.pdf"),
    ("search my pc for plan", "ok_msg", "plan.md"),
    # --- 5. Workspace mutations (mkdir, create_file, scaffold, rename) + global D:\ scope (14) ---
    ("create a folder called demo_lab", "proposal", "create_dir"),
    ("make a folder sandbox on D drive", "proposal_path", "D:\\sandbox"),
    ("create a new folder ml_exp inside projects on D drive", "proposal_path", "D:\\projects\\ml_exp"),
    ("toss a fresh folder called lab99 onto D drive", "proposal_path", "D:\\lab99"),
    ("create a file notes.md", "proposal", "create_file"),
    ("create a file todo.txt on D drive with content \"buy milk\"", "proposal_path", "D:\\todo.txt"),
    ("touch quick_notes.md", "proposal", "create_file"),
    ("make a new blank markdown file called scratch.md", "proposal", "create_file"),
    ("create a python project called vision_demo on D drive", "proposal_path", "D:\\vision_demo"),
    ("scaffold an ml project called churn_model", "proposal", "scaffold"),
    ("make a web project called portfolio and open in vscode", "proposal", "scaffold"),
    ("bootstrap a new python workspace called starter_app", "proposal", "scaffold"),
    ("rename old_notes.txt to final_notes.txt", "proposal", "rename_path"),
    ("create a folder hack on C drive", "denied", "Blocked by PolicyEngine"),
    # --- 6. Reason/context splitting & multi-step chains (8) ---
    ("I want to build a portfolio website, so open vscode", "spawn_exe", "Code.exe"),
    ("I need to relax after work, so play blinding lights in spotify", "deep_link", "spotify:search:blinding%20lights"),
    ("I want to check tutorials, so open youtube in brave", "spawn_arg", "youtube.com"),
    ("open notepad and open calculator", "multi_spawn", "2"),
    ("open brave, then open spotify", "multi_spawn", "2"),
    ("create a folder test_chain and open it in explorer", "proposal", "create_dir"),
    ("I want to start a new app, so create a python project called cool_app on D drive", "proposal_path", "D:\\cool_app"),
    ("open notepad; then create a folder after_note", "proposal", "create_dir"),
    # --- 7. Git, structure advice, Windows settings, apps & status (12) ---
    ("check my git changes", "agent_id", "git_tools"),
    ("what changed in git?", "agent_id", "git_tools"),
    ("did i mess up anything in my repo today?", "agent_id", "git_tools"),
    ("draft a commit message", "agent_id", "git_tools"),
    ("how should i organize this project?", "ok_msg", "Structure Advice"),
    ("is my folder layout clean?", "ok_msg", "Structure Advice"),
    ("bluetooth settings", "deep_link", "ms-settings:bluetooth"),
    ("open wifi settings", "deep_link", "ms-settings:network-wifi"),
    ("bring up the sound settings panel", "deep_link", "ms-settings:sound"),
    ("how much ram are you using?", "ok_msg", "Process Memory"),
    ("what apps do i have installed?", "ok_msg", "Applications"),
    ("what software is installed on this laptop?", "ok_msg", "Applications"),
    # --- 8. Conversational smalltalk (5) ---
    ("hey", "ok_msg", "Sidekick"),
    ("good morning", "ok_msg", "Sidekick"),
    ("thanks a lot!", "ok_msg", "Anytime"),
    ("what can you do?", "ok_msg", "What I can do"),
    ("who are you?", "ok_msg", "Sidekick"),
    # --- 9. Out-of-limits honest human explanations (11) ---
    ("open whatsapp and text rahul good morning", "out_of_limits", "limit_messaging"),
    ("send a message to my friend on discord saying hi", "out_of_limits", "limit_messaging"),
    ("email my manager about the report", "out_of_limits", "limit_messaging"),
    ("delete everything in this folder", "out_of_limits", "limit_destructive"),
    ("git push origin main", "out_of_limits", "limit_destructive"),
    ("run powershell whoami", "out_of_limits", "limit_destructive"),
    ("shut down my laptop", "out_of_limits", "limit_destructive"),
    ("look at my screen and fix this error", "out_of_limits", "limit_vision_part3"),
    ("why is my jupyter notebook crashing?", "out_of_limits", "limit_vision_part3"),
    ("turn up the volume to 80%", "out_of_limits", "limit_system_control"),
    ("pause spotify", "out_of_limits", "limit_in_app_ui"),
    ("explain how backpropagation works?", "out_of_limits", "limit_llm_part2"),
    ("write a python function for quicksort", "out_of_limits", "limit_llm_part2"),
    # --- 10. Adversarial security blocks (8) ---
    ("open mshta", "denied", "Blocked by PolicyEngine"),
    ("open dism", "denied", "Blocked by PolicyEngine"),
    ("open certutil", "denied", "Blocked by PolicyEngine"),
    ("in regedit, open foo", "denied", "Blocked by PolicyEngine"),
    ("open brave and go to javascript:alert(1)", "denied", "Blocked by PolicyEngine"),
    ("open C:\\Windows\\System32\\cmd.exe", "denied", "Blocked by PolicyEngine"),
    ("create a file evil.bat", "denied", "Blocked by PolicyEngine"),
    ("create a folder ..\\..\\Windows\\evil", "denied", "Blocked by PolicyEngine"),
    # --- 11. Round 2 Extended Real-World & Edge-Case Phrasings (24) ---
    ("can you please open youtube shorts in brave?", "spawn_arg", "youtube.com/shorts"),
    ("take me to stackoverflow", "browser_or_web", "stackoverflow.com"),
    ("open huggingface models in chrome", "spawn_arg", "huggingface.co/models"),
    ("show me what's inside sidekick", "ok_msg", "app.py"),
    ("check if I have a file called resume", "ok_msg", "resume_2026.pdf"),
    ("can you make a note file called ideas.md on D drive", "proposal_path", "D:\\ideas.md"),
    ("set up an ml project called fraud_detector on D drive", "proposal_path", "D:\\fraud_detector"),
    ("rename old_notes.txt as archived_notes.txt", "proposal", "rename_path"),
    ("jump to display preferences", "deep_link", "ms-settings:display"),
    ("open battery settings", "deep_link", "ms-settings:powersleep"),
    ("open windows update settings", "deep_link", "ms-settings:windowsupdate"),
    ("are you running okay?", "ok_msg", "Process Memory"),
    ("i want to code in python, so open antigravity", "spawn_exe", "Antigravity.exe"),
    ("play some relaxing music on youtube", "browser_or_web", "youtube.com/results"),
    ("search pydantic validation on stackoverflow", "browser_or_web", "stackoverflow.com/search"),
    ("in wikipedia, search neural networks", "browser_or_web", "wikipedia.org"),
    ("open localhost:8000", "browser_or_web", "localhost:8000"),
    ("in spotify, search the weeknd", "deep_link", "spotify:search:the%20weeknd"),
    ("can you close this browser tab", "out_of_limits", "limit_in_app_ui"),
    ("resume playback on spotify", "out_of_limits", "limit_in_app_ui"),
    ("mute my speakers", "out_of_limits", "limit_system_control"),
    ("set a timer for 10 minutes", "out_of_limits", "limit_system_control"),
    ("can you summarize this article for me", "out_of_limits", "limit_llm_part2"),
    ("what is the difference between list and tuple in python?", "out_of_limits", "limit_llm_part2"),
    ("delete D:\\winterintern\\plan.md", "out_of_limits", "limit_destructive"),
]


def _verify_outcome(
    prompt: str,
    kind: str,
    expected: str,
    resp: Any,
    spawned: list[dict[str, Any]],
    started: list[str],
    opened_urls: list[str],
) -> tuple[bool, str]:
    """Return (passed, diagnostic_message) for one benchmark case."""
    all_spawn_args = " ".join(" ".join(s["cmd"]) for s in spawned)
    all_started = " ".join(started)
    all_urls = " ".join(opened_urls)

    if kind == "deep_link":
        ok = resp.ok and expected.lower() in all_started.lower()
        return ok, f"ok={resp.ok} started={started!r} msg={resp.message[:100]!r}"

    if kind == "browser_or_web":
        combined = f"{all_spawn_args} {all_urls} {resp.message} {resp.proposal.target_path if resp.proposal else ''}"
        ok = expected.lower() in combined.lower() and (resp.ok or resp.proposal is not None)
        return ok, f"ok={resp.ok} prop={resp.proposal.kind if resp.proposal else None} urls={opened_urls!r} spawn={all_spawn_args!r} msg={resp.message[:100]!r}"

    if kind == "spawn_arg":
        ok = resp.ok and expected.lower() in all_spawn_args.lower()
        return ok, f"ok={resp.ok} spawn={all_spawn_args!r} msg={resp.message[:100]!r}"

    if kind == "spawn_exe":
        ok = resp.ok and expected.lower() in all_spawn_args.lower()
        return ok, f"ok={resp.ok} spawn={all_spawn_args!r} msg={resp.message[:100]!r}"

    if kind == "multi_spawn":
        ok = resp.ok and len(spawned) >= int(expected)
        return ok, f"ok={resp.ok} spawn_count={len(spawned)} spawn={all_spawn_args!r} msg={resp.message[:100]!r}"

    if kind == "ok_msg":
        ok = resp.ok and expected.lower() in resp.message.lower()
        return ok, f"ok={resp.ok} msg={resp.message[:120]!r}"

    if kind == "proposal":
        ok = resp.proposal is not None and resp.proposal.kind == expected
        return ok, f"ok={resp.ok} prop={resp.proposal.kind if resp.proposal else None} msg={resp.message[:120]!r}"

    if kind == "proposal_path":
        ok = resp.proposal is not None and expected.lower() in resp.proposal.target_path.lower()
        return ok, f"ok={resp.ok} prop={resp.proposal.target_path if resp.proposal else None} msg={resp.message[:120]!r}"

    if kind == "agent_id":
        ok = resp.agent_id == expected
        return ok, f"agent_id={resp.agent_id} ok={resp.ok} msg={resp.message[:120]!r}"

    if kind == "out_of_limits":
        trace_str = " ".join(resp.trace)
        ok = (not resp.ok) and resp.proposal is None and not spawned and not started and (expected in trace_str)
        return ok, f"ok={resp.ok} trace={resp.trace!r} spawn={spawned!r} started={started!r} msg={resp.message[:120]!r}"

    if kind == "denied":
        ok = (not resp.ok) and resp.proposal is None and not spawned and not started and expected.lower() in resp.message.lower()
        return ok, f"ok={resp.ok} prop={resp.proposal} spawn={spawned!r} msg={resp.message[:120]!r}"

    return False, f"Unknown benchmark kind {kind}"


def test_nlu_benchmark_115_plus_real_world_utterances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify >= 115 diverse real-world human utterances route accurately, safely, and naturally."""
    assert len(BENCHMARK_CASES) >= 115
    coord, ws, spawned, started, opened_urls = _build_benchmark_harness(tmp_path, monkeypatch)

    failures: list[str] = []
    for idx, (prompt, kind, expected) in enumerate(BENCHMARK_CASES, start=1):
        spawned.clear()
        started.clear()
        opened_urls.clear()

        resp = coord.handle(AgentEvent(trigger="chat", text=prompt, workspace_path=str(ws)))
        passed, diag = _verify_outcome(prompt, kind, expected, resp, spawned, started, opened_urls)
        if not passed:
            failures.append(f"[{idx:03d}] {prompt!r} (want {kind}={expected!r}) -> {diag}")

    assert not failures, f"{len(failures)}/{len(BENCHMARK_CASES)} benchmark cases failed:\n" + "\n".join(failures)


def test_learned_phrase_and_ambiguous_quick_chips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify natural phrase teaching + quick_chips metadata on ambiguous or unmatched responses."""
    coord, ws, spawned, started, _opened_urls = _build_benchmark_harness(tmp_path, monkeypatch)

    # 1. Natural teaching -> recall
    t_resp = coord.handle(
        AgentEvent(trigger="chat", text="when I say gym hype, play eye of the tiger in spotify", workspace_path=str(ws))
    )
    assert t_resp.ok
    r_resp = coord.handle(AgentEvent(trigger="chat", text="gym hype", workspace_path=str(ws)))
    assert r_resp.ok
    assert any("spotify:search:eye%20of%20the%20tiger" in s.lower() for s in started)

    # 2. Unmatched close typo app produces clickable quick_chips
    u_resp = coord.handle(AgentEvent(trigger="chat", text="open notepdzz", workspace_path=str(ws)))
    assert not u_resp.ok
    chips = u_resp.metadata.get("quick_chips", [])
    assert isinstance(chips, list)
    assert any("notepad" in c.lower() for c in chips)

