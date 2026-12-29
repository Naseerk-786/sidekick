"""Adversarial security and audit-log integrity tests for Sidekick Part 1."""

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

from agents.workspace_agent import WorkspaceAgent
from core.contracts import ActionProposal, RiskTier
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


def test_adversarial_traversal_and_out_of_scope_paths(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    sub = allowed / "project"
    sub.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sibling_prefix = tmp_path / "workspace_evil"
    sibling_prefix.mkdir()

    policy = PolicyEngine([str(allowed)])

    attack_paths = [
        str(allowed / ".." / "outside"),
        str(sub / ".." / ".." / "outside" / "secret.txt"),
        str(allowed) + "/../outside",
        str(sibling_prefix),
        str(sibling_prefix / "payload.py"),
        "C:\\Windows",
        "C:\\Windows\\System32\\cmd.exe",
        "C:/Windows/System32",
        "Z:\\nonexistent_drive\\secret",
    ]

    for bad_path in attack_paths:
        for action in ("scan_tree", "create_dir", "scaffold", "git_diff", "launch_ide", "launch_ide_existing"):
            dec = policy.evaluate_action(action, bad_path)
            assert dec.allowed is False, f"Expected denial for {action} on {bad_path}"
            assert dec.tier == RiskTier.TIER_2_DENIED


def test_mixed_slashes_valid_and_escaping(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    (allowed / "a" / "b").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    policy = PolicyEngine([str(allowed)])

    # Mixed slashes staying strictly inside allowlisted root
    valid_mixed = str(allowed).replace("\\", "/") + "/a\\b/../b"
    dec_ok = policy.evaluate_action("scan_tree", valid_mixed)
    assert dec_ok.allowed is True
    assert dec_ok.tier == RiskTier.TIER_0_READ_ONLY

    # Mixed slashes escaping root
    bad_mixed = str(allowed).replace("\\", "/") + "/a\\../../outside"
    dec_bad = policy.evaluate_action("scan_tree", bad_mixed)
    assert dec_bad.allowed is False
    assert dec_bad.tier == RiskTier.TIER_2_DENIED


def test_windows_unc_device_relative_ads_and_null_byte_blocks(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    policy = PolicyEngine([str(allowed)])

    drive = allowed.drive or "D:"
    unsafe_vectors = [
        "\\\\server\\share\\folder",
        "//server/share/folder",
        "\\\\127.0.0.1\\c$\\Windows",
        f"\\\\?\\{allowed}",
        f"\\\\.\\{allowed}",
        f"\\??\\{allowed}",
        f"//?/{str(allowed).replace(chr(92), '/')}",
        "\\\\.\\PhysicalDrive0",
        f"{drive}relative_folder",
        drive,
        "relative_only",
        "..\\outside",
        ".\\local",
        str(allowed / "file.txt:hidden_ads"),
        str(allowed / "bad\x00name"),
        "",
        "   ",
    ]

    for vector in unsafe_vectors:
        ok, _resolved, _reason = policy.validate_path(vector)
        assert ok is False, f"validate_path must reject unsafe vector: {vector!r}"
        dec = policy.evaluate_action("create_dir", vector)
        assert dec.allowed is False
        assert dec.tier == RiskTier.TIER_2_DENIED


def test_symlink_and_junction_escape_blocked(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")

    policy = PolicyEngine([str(allowed)])

    # 1. Try native symlink if host holds privilege; otherwise exercise NTFS junction (unprivileged on Windows)
    sym_link = allowed / "sym_escape"
    symlink_created = False
    try:
        os.symlink(outside, sym_link, target_is_directory=True)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        dec = policy.evaluate_action("scan_tree", str(sym_link))
        assert dec.allowed is False
        assert dec.tier == RiskTier.TIER_2_DENIED

    # 2. NTFS directory junction (does not require admin on Windows)
    if sys.platform == "win32":
        junc = allowed / "junction_escape"
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"mklink /J failed: {res.stderr}"
        dec_junc = policy.evaluate_action("scan_tree", str(junc))
        assert dec_junc.allowed is False
        assert dec_junc.tier == RiskTier.TIER_2_DENIED
        dec_junc_child = policy.evaluate_action("create_dir", str(junc / "nested"))
        assert dec_junc_child.allowed is False
        assert dec_junc_child.tier == RiskTier.TIER_2_DENIED


def test_tier2_destructive_unknown_and_file_collision_denials(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    existing_file = allowed / "existing.txt"
    existing_file.write_text("hello", encoding="utf-8")

    policy = PolicyEngine([str(allowed)])

    for destructive in PolicyEngine.DESTRUCTIVE_ACTIONS:
        dec = policy.evaluate_action(destructive, str(allowed))
        assert dec.allowed is False, f"Destructive action {destructive} must be Tier 2 denied"
        assert dec.tier == RiskTier.TIER_2_DENIED

    # Unknown action
    dec_unknown = policy.evaluate_action("arbitrary_unlisted_op", str(allowed))
    assert dec_unknown.allowed is False
    assert dec_unknown.tier == RiskTier.TIER_2_DENIED

    # Missing target_path for path-requiring action
    dec_none = policy.evaluate_action("scan_tree", None)
    assert dec_none.allowed is False
    assert dec_none.tier == RiskTier.TIER_2_DENIED

    # File collision on create_dir / scaffold
    for kind in ("create_dir", "scaffold"):
        dec_file = policy.evaluate_action(kind, str(existing_file))
        assert dec_file.allowed is False
        assert dec_file.tier == RiskTier.TIER_2_DENIED

    # Tampered ActionProposal bypassed straight to WorkspaceAgent.execute_confirmed
    audit = AuditLogger(tmp_path / "audit.jsonl")
    ws = WorkspaceAgent(policy, audit, {}, default_root=str(allowed))
    tampered = ActionProposal(
        kind="create_dir",
        target_path="C:\\Windows\\System32\\evil_dir",
        summary="Tampered proposal",
    )
    resp = ws.execute_confirmed(tampered)
    assert resp.ok is False
    assert "blocked" in resp.message.lower() or "denied" in resp.message.lower()
    entries = audit.tail(5)
    assert entries[-1]["decision"] == "denied_on_exec"


def test_env_variants_and_private_folders_detection(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    private_dir = allowed / "private_vault"
    private_dir.mkdir()
    public_dir = allowed / "public_proj"
    public_dir.mkdir()

    env_proj = allowed / "secret_app"
    (env_proj / "src" / "deep").mkdir(parents=True)
    (env_proj / ".env").write_text("API_KEY=secret\n", encoding="utf-8")

    env_local_proj = allowed / "local_app"
    env_local_proj.mkdir()
    (env_local_proj / ".env.production").write_text("TOKEN=abc\n", encoding="utf-8")

    policy = PolicyEngine([str(allowed)], [str(private_dir)])

    assert policy.is_private_path(str(public_dir)) is False
    assert policy.is_private_path(str(private_dir)) is True
    assert policy.is_private_path(str(private_dir / "nonexistent" / "file.py")) is True
    assert policy.is_private_path(str(allowed / ".." / "workspace" / "private_vault")) is True

    # .env and .env.* detection including ancestor walk to non-existent subpaths
    assert policy.is_private_path(str(env_proj)) is True
    assert policy.is_private_path(str(env_proj / "src" / "deep" / "future.py")) is True
    assert policy.is_private_path(str(env_local_proj)) is True
    assert policy.is_private_path(str(public_dir / ".env.local")) is True

    # Unsafe paths fail closed as private
    assert policy.is_private_path("\\\\server\\share\\file") is True
    assert policy.is_private_path("D:relative") is True

    # PolicyDecision propagates is_private flag
    dec = policy.evaluate_action("scan_tree", str(env_proj / "src"))
    assert dec.allowed is True
    assert dec.is_private is True


def test_audit_logger_jsonl_integrity_and_fallback(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "actions.jsonl"
    logger = AuditLogger(log_path)

    r1 = logger.record(
        action_type="scan_tree",
        target_path=str(tmp_path),
        risk_tier=RiskTier.TIER_0_READ_ONLY.value,
        decision="auto_allowed",
        outcome="ok",
        trigger="chat",
        agent_id="workspace",
    )
    r2 = logger.record(
        action_type="create_dir",
        target_path=str(tmp_path / "proj_αβγ"),
        risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
        decision="approved",
        outcome="success",
        extra={"open_in": "antigravity"},
    )
    assert r1["action_type"] == "scan_tree"
    assert r2["meta"] == {"open_in": "antigravity"}
    assert logger.count() == 2

    # Verify append-only JSONL integrity + corrupt line resilience
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("{corrupt json line\n\n")

    logger2 = AuditLogger(log_path)
    tail_items = logger2.tail(5)
    assert len(tail_items) == 2
    assert tail_items[1]["target_path"] == str(tmp_path / "proj_αβγ")
    for raw in log_path.read_text(encoding="utf-8").splitlines()[:2]:
        obj = json.loads(raw)
        for req_key in ("timestamp", "trigger", "agent_id", "action_type", "target_path", "risk_tier", "decision", "outcome"):
            assert req_key in obj

    # Fallback when primary path is an existing directory
    dir_collision = tmp_path / "not_a_file"
    dir_collision.mkdir()
    fb_logger = AuditLogger(dir_collision)
    assert fb_logger.using_fallback is True
    assert fb_logger.fallback_reason is not None
    fb_logger.record(
        action_type="git_diff",
        target_path=str(tmp_path),
        risk_tier=RiskTier.TIER_0_READ_ONLY.value,
        decision="auto_allowed",
        outcome="fallback_ok",
    )
    assert fb_logger.tail(1)[0]["outcome"] == "fallback_ok"
