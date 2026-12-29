"""Comprehensive verification tests for Sidekick Part 1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.git_tools import MAX_DIFF_BYTES, GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.contracts import AgentEvent, RiskTier
from core.event_bus import EventBus
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def test_policy_engine_allowlist_and_traversal(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    private_dir = allowed / "private"
    private_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    policy = PolicyEngine([str(allowed)], [str(private_dir)])

    # Allowlisted read-only
    dec_tree = policy.evaluate_action("scan_tree", str(allowed))
    assert dec_tree.allowed is True
    assert dec_tree.tier == RiskTier.TIER_0_READ_ONLY

    # Tier 0 existing launch vs Tier 2 missing dir launch
    dec_open = policy.evaluate_action("launch_ide_existing", str(allowed))
    assert dec_open.allowed is True
    assert dec_open.tier == RiskTier.TIER_0_READ_ONLY

    dec_missing = policy.evaluate_action("launch_ide_existing", str(allowed / "nonexistent"))
    assert dec_missing.allowed is False
    assert dec_missing.tier == RiskTier.TIER_2_DENIED

    # Tier 1 creation
    dec_mkdir = policy.evaluate_action("create_dir", str(allowed / "new_proj"))
    assert dec_mkdir.allowed is True
    assert dec_mkdir.tier == RiskTier.TIER_1_CONFIRM_REQUIRED

    # Path traversal and outside root denied
    dec_escape = policy.evaluate_action("scan_tree", str(allowed / ".." / "outside"))
    assert dec_escape.allowed is False
    assert dec_escape.tier == RiskTier.TIER_2_DENIED

    dec_outside = policy.evaluate_action("create_dir", str(outside / "bad"))
    assert dec_outside.allowed is False
    assert dec_outside.tier == RiskTier.TIER_2_DENIED

    # Privacy checks (explicit private folder + .env file)
    assert policy.is_private_path(str(private_dir / "notes")) is True
    env_proj = allowed / "has_env"
    env_proj.mkdir()
    (env_proj / ".env").write_text("SECRET=123", encoding="utf-8")
    assert policy.is_private_path(str(env_proj)) is True


def test_plugin_registry_feature_flags(tmp_path: Path) -> None:
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    registry = PluginRegistry({"agents": {"workspace": True, "git_tools": False}})

    ws = WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path))
    git = GitToolsAgent(policy, audit, default_repo=str(tmp_path))

    assert registry.register_agent(ws) is True
    assert registry.register_agent(git) is False
    assert registry.resolve_intent("workspace_tree") is ws
    assert registry.resolve_intent("git_summary") is None


def test_workspace_agent_confirmation_and_audit(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / ".git").mkdir()
    (root / ".venv").mkdir()
    (root / "src").mkdir()
    (root / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")

    log_file = tmp_path / "logs" / "actions.jsonl"
    policy = PolicyEngine([str(root)])
    audit = AuditLogger(log_file)
    ws = WorkspaceAgent(policy, audit, {}, default_root=str(root))

    # Tree scan ignores .git and .venv
    tree_resp = ws.scan_tree(str(root))
    assert tree_resp.ok is True
    assert "src/" in tree_resp.message
    assert ".git" not in tree_resp.message
    assert ".venv" not in tree_resp.message

    # Propose folder creation does not write to disk yet
    new_dir = root / "vision_lab"
    prop_resp = ws.propose_create_dir(str(new_dir))
    assert prop_resp.proposal is not None
    assert not new_dir.exists()

    # Confirm creates folder and writes audit log
    exec_resp = ws.execute_confirmed(prop_resp.proposal)
    assert exec_resp.ok is True
    assert new_dir.exists()

    lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["action_type"] == "create_dir" and r["decision"] == "approved" for r in lines)


def test_git_tools_readonly_and_truncation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)

    target = repo / "big.txt"
    target.write_text("line\n" * 10, encoding="utf-8")
    subprocess.run(["git", "add", "big.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo, check=True, capture_output=True)

    # Create > 12 KB modification
    target.write_text(("A" * 100 + "\n") * 200, encoding="utf-8")

    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    git_agent = GitToolsAgent(policy, audit, default_repo=str(repo))

    info = git_agent.inspect_repo(str(repo))
    assert info["ok"] is True
    assert info["truncated"] is True
    assert len(info["diff"].encode("utf-8")) <= MAX_DIFF_BYTES + 64

    resp = git_agent.execute(AgentEvent(trigger="chat", text="/git", workspace_path=str(repo)))
    assert resp.ok is True
    assert "big.txt" in resp.message


def test_rule_coordinator_end_to_end(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    root.mkdir()
    policy = PolicyEngine([str(root)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    registry = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    registry.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(root)))
    registry.register_agent(GitToolsAgent(policy, audit, default_repo=str(root)))
    registry.register_agent(UIActionAgent(policy, audit))

    coord = RuleCoordinator(registry, audit, default_root=str(root))

    help_resp = coord.handle(AgentEvent(trigger="chat", text="/help"))
    assert help_resp.ok is True
    assert "/tree" in help_resp.message

    # Natural phrase mkdir proposal -> cancel -> does not create
    cancel_req = coord.handle(AgentEvent(trigger="chat", text="create folder skip_me"))
    assert cancel_req.proposal is not None
    cancel_res = coord.confirm_action(cancel_req.proposal.action_id, approved=False)
    assert "Cancelled" in cancel_res.message
    assert not (root / "skip_me").exists()

    # Natural phrase mkdir proposal -> approve -> creates
    ok_req = coord.handle(AgentEvent(trigger="chat", text="create folder build_me"))
    assert ok_req.proposal is not None
    ok_res = coord.confirm_action(ok_req.proposal.action_id, approved=True)
    assert ok_res.ok is True
    assert (root / "build_me").exists()

    # Stage supervised paste proposal
    paste_req = coord.handle(AgentEvent(trigger="chat", text="/paste hello antigravity"))
    assert paste_req.proposal is not None
    assert paste_req.proposal.kind == "insert_text"
    coord.confirm_action(paste_req.proposal.action_id, approved=False)


def test_event_bus_middleware_and_publish() -> None:
    bus = EventBus()
    received: list[AgentEvent] = []

    def enrich(ev: AgentEvent) -> AgentEvent:
        ev.frames.append("frame_1.png")
        return ev

    bus.add_middleware(enrich)
    bus.subscribe("snap", received.append)
    bus.publish(AgentEvent(trigger="snap", text="check"))
    assert len(received) == 1
    assert received[0].frames == ["frame_1.png"]


def test_pyside6_ui_smoke(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from core.contracts import ActionProposal
    from ui.cards import ActionConfirmationCard, DigestCard, PromptCopyCard
    from ui.sidebar import SidekickShell

    app = QApplication.instance() or QApplication([])
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    registry = PluginRegistry({"agents": {"workspace": True}})
    registry.register_agent(WorkspaceAgent(policy, audit, {}, default_root=str(tmp_path)))
    coord = RuleCoordinator(registry, audit, default_root=str(tmp_path))

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 380, "drawer_height": 540, "default_mode": "auto"},
        on_quit_callback=lambda: None,
    )
    shell.show()
    shell.toggle_drawer()
    assert shell.drawer.isVisible()

    # Toggle eye & mic indicators
    shell.pill._on_eye_clicked(True)
    shell.pill._on_mic_clicked(True)
    assert "Eye: ON" in shell.drawer._trace_label.text()

    # Instantiate all 3 card widgets
    p = ActionProposal(kind="create_dir", target_path=str(tmp_path / "x"), summary="Create x")
    c1 = ActionConfirmationCard(p)
    c2 = PromptCopyCard("Fix the import error in main.py")
    c3 = DigestCard([{"source": "discord", "summary": "Build finished"}])
    assert c1 is not None and c2 is not None and c3 is not None

    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()
