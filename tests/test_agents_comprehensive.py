"""Comprehensive functional and edge-case tests for WorkspaceAgent, GitToolsAgent, UIActionAgent, and RuleCoordinator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.git_tools import MAX_DIFF_BYTES, GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import ActionProposal, AgentEvent, RiskTier
from core.event_bus import EventBus
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# WorkspaceAgent tests
# ---------------------------------------------------------------------------


def test_workspace_tree_depth_truncation_and_junction_skip(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.txt").write_text("secret", encoding="utf-8")

    # Depth 1..4 nesting (depth 4 should be excluded by max_depth=3)
    deep = root / "d1" / "d2" / "d3" / "d4"
    deep.mkdir(parents=True)
    (deep / "hidden_depth4.txt").write_text("x", encoding="utf-8")

    # Ignored dirs
    for ignored in (".git", ".venv", "node_modules", "__pycache__"):
        (root / ignored).mkdir()
        (root / ignored / "noise.txt").write_text("noise", encoding="utf-8")

    # > 40 entries in root to trigger entry cap truncation marker
    many_dir = root / "many"
    many_dir.mkdir()
    for i in range(45):
        (many_dir / f"item_{i:02d}.txt").write_text("x", encoding="utf-8")

    # NTFS junction escaping outside allowlist
    if sys.platform == "win32":
        junc = root / "ext_junc"
        subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside)], capture_output=True, check=True)

    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "audit.jsonl")
    ws = WorkspaceAgent(policy, audit, {}, default_root=str(root))

    resp = ws.scan_tree(str(root), max_depth=3)
    assert resp.ok is True
    assert "d3/" in resp.message
    assert "hidden_depth4.txt" not in resp.message
    assert "noise.txt" not in resp.message
    assert "leak.txt" not in resp.message
    assert "truncated" in resp.message.lower()


def test_workspace_scaffold_proposal_cancel_confirm_and_no_overwrite(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "audit.jsonl")

    popen_calls: list[dict] = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append({"cmd": cmd, "kwargs": kwargs})
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", fake_popen)

    ws = WorkspaceAgent(
        policy,
        audit,
        {"vscode": sys.executable},
        default_root=str(root),
    )

    # Unknown template fails cleanly
    bad_tmpl = ws.propose_scaffold(str(root / "bad_proj"), template="cobol")
    assert bad_tmpl.ok is False
    assert "Unknown scaffold template" in bad_tmpl.message

    # Propose python scaffold -> disk untouched before confirmation
    py_proj = root / "py_proj"
    prop = ws.propose_scaffold(str(py_proj), template="python", open_in="vscode")
    assert prop.ok is True
    assert prop.proposal is not None
    assert prop.proposal.kind == "scaffold"
    assert not py_proj.exists()

    # Confirm creates dirs & files and preserves existing files if re-scaffolded
    res = ws.execute_confirmed(prop.proposal)
    assert res.ok is True
    assert (py_proj / "src" / "main.py").is_file()
    assert (py_proj / "tests" / "test_smoke.py").is_file()
    assert (py_proj / "README.md").is_file()
    assert (py_proj / ".gitignore").is_file()
    assert len(popen_calls) == 1
    assert popen_calls[0]["kwargs"]["shell"] is False

    # Modify README.md and re-run scaffold -> must NOT overwrite README.md
    (py_proj / "README.md").write_text("CUSTOM README\n", encoding="utf-8")
    prop2 = ws.propose_scaffold(str(py_proj), template="python")
    assert prop2.proposal is not None
    res2 = ws.execute_confirmed(prop2.proposal)
    assert res2.ok is True
    assert (py_proj / "README.md").read_text(encoding="utf-8") == "CUSTOM README\n"
    assert "existing skipped" in res2.message

    # Verify ml & web templates work as well
    for tmpl, sentinel in [("ml", "src/train.py"), ("web", "public/index.html")]:
        tdir = root / f"proj_{tmpl}"
        p = ws.propose_scaffold(str(tdir), template=tmpl)
        assert p.proposal is not None
        r = ws.execute_confirmed(p.proposal)
        assert r.ok is True
        assert (tdir / sentinel).is_file()


def test_workspace_advise_and_launch_ide_confirm(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    messy = root / "messy"
    messy.mkdir()
    for i in range(4):
        (messy / f"mod_{i}.py").write_text("pass\n", encoding="utf-8")
    (messy / "analysis.ipynb").write_text("{}", encoding="utf-8")

    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "audit.jsonl")
    ws = WorkspaceAgent(policy, audit, {"antigravity": sys.executable}, default_root=str(root))

    adv_messy = ws.advise_structure(str(messy))
    assert adv_messy.ok is True
    assert "README.md" in adv_messy.message
    assert ".gitignore" in adv_messy.message
    assert "tests/" in adv_messy.message
    assert "src/" in adv_messy.message
    assert "notebooks/" in adv_messy.message

    # Missing dir guidance
    adv_missing = ws.advise_structure(str(root / "not_here"))
    assert adv_missing.ok is False
    assert "/scaffold" in adv_missing.message

    # launch_ide proposal execute_confirmed
    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", lambda cmd, **kw: SimpleNamespace(pid=99))
    launch_prop = ActionProposal(
        kind="launch_ide",
        target_path=str(messy),
        summary="Open messy",
        app_target="antigravity",
    )
    launch_ok = ws.execute_confirmed(launch_prop)
    assert launch_ok.ok is True
    assert "Opened" in launch_ok.message

    launch_missing = ActionProposal(
        kind="launch_ide",
        target_path=str(root / "missing_dir"),
        summary="Open missing",
        app_target="antigravity",
    )
    assert ws.execute_confirmed(launch_missing).ok is False


# ---------------------------------------------------------------------------
# GitToolsAgent tests
# ---------------------------------------------------------------------------


def test_git_tools_unborn_head_0_commits_and_non_git(tmp_path: Path) -> None:
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    unborn = tmp_path / "unborn_repo"
    unborn.mkdir()
    _git(unborn, "init")

    (unborn / "app.py").write_text("print('init')\n", encoding="utf-8")
    _git(unborn, "add", "app.py")
    (unborn / "notes.txt").write_text("untracked\n", encoding="utf-8")

    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "audit.jsonl")
    git_agent = GitToolsAgent(policy, audit, default_repo=str(unborn))

    # Non-git directory
    ng_res = git_agent.inspect_repo(str(non_git))
    assert ng_res["ok"] is False
    assert "Not a Git repository" in ng_res["error"]

    # Unborn HEAD (0 commits)
    info = git_agent.inspect_repo(str(unborn))
    assert info["ok"] is True
    assert info["unborn_head"] is True
    assert "fatal" not in info["branch"].lower()
    assert "fatal" not in info["recent_log"].lower()
    assert "0-commit" in info["recent_log"]
    assert any("app.py" in item for item in info["staged_files"])
    assert "notes.txt" in info["untracked_files"]
    assert "=== STAGED DIFF ===" in info["diff"]
    assert info["commit_draft"].startswith("feat: initialize repository")

    resp = git_agent.execute(AgentEvent(trigger="chat", text="/git", workspace_path=str(unborn)))
    assert resp.ok is True
    assert "Offline Commit Draft" in resp.message
    assert "fatal:" not in resp.message.lower()


def test_git_tools_staged_unstaged_truncation_and_whitelist(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "qa@example.com")
    _git(repo, "config", "user.name", "QA Bot")

    (repo / "src").mkdir()
    staged_file = repo / "src" / "staged.py"
    unstaged_file = repo / "src" / "unstaged.py"
    staged_file.write_text("x = 1\n", encoding="utf-8")
    unstaged_file.write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: seed repo")

    # Modify both: stage one, keep one unstaged (>12 KB), and add untracked doc
    staged_file.write_text("x = 2\n", encoding="utf-8")
    _git(repo, "add", "src/staged.py")
    unstaged_file.write_text(("y = " + ("9" * 90) + "\n") * 220, encoding="utf-8")
    (repo / "README.md").write_text("# Docs\n", encoding="utf-8")

    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "audit.jsonl")
    git_agent = GitToolsAgent(policy, audit, default_repo=str(repo))

    info = git_agent.inspect_repo(str(repo))
    assert info["ok"] is True
    assert info["unborn_head"] is False
    assert any("src/staged.py" in s for s in info["staged_files"])
    assert any("src/unstaged.py" in s for s in info["unstaged_files"])
    assert "README.md" in info["untracked_files"]
    assert info["staged_stat"] != ""
    assert info["unstaged_stat"] != ""
    assert info["truncated"] is True
    assert len(info["diff"].encode("utf-8")) <= MAX_DIFF_BYTES + 64
    assert "=== STAGED DIFF ===" in info["diff"]
    assert info["commit_draft"].startswith("chore(src):")

    # Read-only whitelist blocks mutating commands & unsafe flags
    for bad_args in (
        ["commit", "-m", "hack"],
        ["push"],
        ["reset", "--hard"],
        ["checkout", "--", "."],
        ["clean", "-fdx"],
        ["symbolic-ref", "HEAD", "refs/heads/other"],
        ["branch", "new-branch"],
    ):
        ok, err = git_agent._run_git(repo, bad_args)
        assert ok is False

    # PolicyEngine denial is audit-logged
    denied = git_agent.inspect_repo("C:\\Windows")
    assert denied["ok"] is False
    assert audit.tail(1)[0]["decision"] == "denied"


# ---------------------------------------------------------------------------
# UIActionAgent tests
# ---------------------------------------------------------------------------


def test_ui_action_agent_clipboard_and_hwnd_focus_restore(tmp_path: Path, monkeypatch) -> None:
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "audit.jsonl")
    agent = UIActionAgent(policy, audit)

    # Empty text rejected
    empty_resp = agent.execute(AgentEvent(trigger="chat", text="   "))
    assert empty_resp.ok is False

    # Propose paste with target_hwnd from metadata
    ev = AgentEvent(trigger="chat", text="Explain traceback", metadata={"target_hwnd": 987654})
    prop_resp = agent.execute(ev)
    assert prop_resp.ok is True
    assert prop_resp.proposal is not None
    assert prop_resp.proposal.payload["target_hwnd"] == 987654
    assert "Enter will NOT be pressed" in prop_resp.message

    # Mock clipboard, keyboard Controller, time.sleep, and HWND focus helper
    clipboard_state = {"text": "original clipboard text"}
    copied_history: list[str] = []
    key_events: list[tuple[str, str]] = []
    focus_calls: list[int] = []

    class _FakeController:
        def pressed(self, key):
            class _Ctx:
                def __enter__(self_inner):
                    key_events.append(("down", str(key)))
                    return self_inner

                def __exit__(self_inner, exc_type, exc, tb):
                    key_events.append(("up", str(key)))

            return _Ctx()

        def press(self, key):
            key_events.append(("press", str(key)))

        def release(self, key):
            key_events.append(("release", str(key)))

    monkeypatch.setattr("agents.ui_action_agent.pyperclip.paste", lambda: clipboard_state["text"])
    monkeypatch.setattr(
        "agents.ui_action_agent.pyperclip.copy",
        lambda val: (copied_history.append(val), clipboard_state.__setitem__("text", val)),
    )
    monkeypatch.setattr("agents.ui_action_agent.Controller", _FakeController)
    monkeypatch.setattr("agents.ui_action_agent.time.sleep", lambda _s: None)
    monkeypatch.setattr(
        UIActionAgent,
        "_restore_window_focus",
        staticmethod(lambda hwnd: (focus_calls.append(hwnd), True)[1]),
    )

    exec_resp = agent.execute_confirmed(prop_resp.proposal)
    assert exec_resp.ok is True
    assert focus_calls == [987654]
    assert copied_history == ["Explain traceback", "original clipboard text"]
    assert clipboard_state["text"] == "original clipboard text"
    assert ("press", "v") in key_events
    assert not any("enter" in str(k).lower() for _, k in key_events)

    # Non-text / empty clipboard prior state must NOT be overwritten with ""
    clipboard_state["text"] = ""
    copied_history.clear()
    exec_resp2 = agent.execute_confirmed(prop_resp.proposal)
    assert exec_resp2.ok is True
    assert copied_history == ["Explain traceback"]


def test_ui_action_agent_ctypes_restore_focus_mocked(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, tuple]] = []

    class _FakeUser32:
        def IsWindow(self, hwnd):
            calls.append(("IsWindow", (hwnd,)))
            return 1

        def IsIconic(self, hwnd):
            calls.append(("IsIconic", (hwnd,)))
            return 1

        def ShowWindow(self, hwnd, cmd):
            calls.append(("ShowWindow", (hwnd, cmd)))
            return 1

        def SetForegroundWindow(self, hwnd):
            calls.append(("SetForegroundWindow", (hwnd,)))
            return 1

    fake_windll = SimpleNamespace(user32=_FakeUser32(), kernel32=SimpleNamespace())
    monkeypatch.setattr("agents.ui_action_agent.ctypes.windll", fake_windll, raising=False)
    monkeypatch.setattr("agents.ui_action_agent.sys.platform", "win32")

    assert UIActionAgent._restore_window_focus(13579) is True
    assert ("ShowWindow", (13579, 9)) in calls
    assert ("SetForegroundWindow", (13579,)) in calls


# ---------------------------------------------------------------------------
# RuleCoordinator tests
# ---------------------------------------------------------------------------


def test_rule_coordinator_all_slash_and_nl_commands(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "dev"
    root.mkdir()
    sub = root / "sample_repo"
    sub.mkdir()
    _git(sub, "init")
    (sub / "main.py").write_text("print('hi')\n", encoding="utf-8")

    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    bus = EventBus()
    registry = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    registry.register_agent(WorkspaceAgent(policy, audit, {"vscode": sys.executable, "antigravity": sys.executable}, default_root=str(root)))
    registry.register_agent(GitToolsAgent(policy, audit, default_repo=str(root)))
    registry.register_agent(UIActionAgent(policy, audit))

    real_popen = subprocess.Popen

    def safe_fake_popen(cmd, **kw):
        if cmd and str(cmd[0]).lower().endswith("git"):
            return real_popen(cmd, **kw)
        return SimpleNamespace(pid=77)

    monkeypatch.setattr("agents.workspace_agent.subprocess.Popen", safe_fake_popen)

    coord = RuleCoordinator(registry, audit, default_root=str(root), event_bus=bus)

    # Triggers & empty input
    assert "Part 3" in coord.handle(AgentEvent(trigger="snap", text="")).message
    assert "Part 4" in coord.handle(AgentEvent(trigger="voice", text="")).message
    assert "/tree" in coord.handle(AgentEvent(trigger="chat", text="")).message

    # /help, /status, /plugins, /logs
    assert "/scaffold" in coord.handle(AgentEvent(trigger="chat", text="/help")).message
    status_resp = coord.handle(AgentEvent(trigger="chat", text="/status"))
    assert status_resp.ok is True and "EventBus:" in status_resp.message
    plugins_resp = coord.handle(AgentEvent(trigger="chat", text="/plugins"))
    assert plugins_resp.ok is True and "workspace" in plugins_resp.message
    assert coord.handle(AgentEvent(trigger="chat", text="/logs bad")).ok is False

    # /tree & sticky workspace tracking -> /advise & /git inherit last_workspace
    tree_resp = coord.handle(AgentEvent(trigger="chat", text=f'/tree "{sub}"'))
    assert tree_resp.ok is True and "main.py" in tree_resp.message
    assert coord.last_workspace == str(sub.resolve())

    adv_resp = coord.handle(AgentEvent(trigger="chat", text="/advise"))
    assert adv_resp.ok is True and "Structure Advice" in adv_resp.message

    git_resp = coord.handle(AgentEvent(trigger="chat", text="/git"))
    assert git_resp.ok is True and "unborn HEAD" in git_resp.message

    # /open & NL open
    open_resp = coord.handle(AgentEvent(trigger="chat", text=f'/open "{sub}" vscode'))
    assert open_resp.ok is True and "vscode" in open_resp.message.lower()
    nl_open = coord.handle(AgentEvent(trigger="chat", text=f'open "{sub}" in antigravity'))
    assert nl_open.ok is True

    # /mkdir missing arg vs valid + confirm
    assert coord.handle(AgentEvent(trigger="chat", text="/mkdir")).ok is False
    mkdir_prop = coord.handle(AgentEvent(trigger="chat", text="/mkdir --open vscode lab_dir"))
    assert mkdir_prop.proposal is not None
    mkdir_done = coord.confirm_action(mkdir_prop.proposal.action_id, approved=True)
    assert mkdir_done.ok is True and (sub / "lab_dir").is_dir()

    # /scaffold + cancel, then NL scaffold + approve
    assert coord.handle(AgentEvent(trigger="chat", text="/scaffold")).ok is False
    scaf_cancel = coord.handle(AgentEvent(trigger="chat", text=f'/scaffold "{root / "skip_proj"}" --template web'))
    assert scaf_cancel.proposal is not None
    assert "Cancelled" in coord.confirm_action(scaf_cancel.proposal.action_id, approved=False).message
    assert not (root / "skip_proj").exists()

    nl_scaf = coord.handle(AgentEvent(trigger="chat", text=f'scaffold ml project vision_ml in "{root}"'))
    assert nl_scaf.proposal is not None
    nl_scaf_done = coord.confirm_action(nl_scaf.proposal.action_id, approved=True)
    assert nl_scaf_done.ok is True
    assert (root / "vision_ml" / "src" / "train.py").is_file()

    # /paste with target_hwnd
    paste_prop = coord.handle(AgentEvent(trigger="chat", text="/paste hello", target_hwnd=555))
    assert paste_prop.proposal is not None
    assert paste_prop.proposal.payload["target_hwnd"] == 555
    coord.confirm_action(paste_prop.proposal.action_id, approved=False)

    # Additional NL commands
    assert coord.handle(AgentEvent(trigger="chat", text="show status")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="list plugins")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="show logs")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="advise structure")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="git status")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="list files")).ok is True
    assert coord.handle(AgentEvent(trigger="chat", text="unrecognized gibberish xyz")).ok is False

    # /logs tail & history checks
    logs_resp = coord.handle(AgentEvent(trigger="chat", text="/logs 5"))
    assert logs_resp.ok is True and len(logs_resp.metadata["log_entries"]) >= 1
    assert len(coord.get_history(50)) >= 10
    assert coord.confirm_action("nonexistent_id", approved=True).ok is False
    coord.clear_history()
    assert coord.get_history() == []
    assert coord.last_workspace is None
