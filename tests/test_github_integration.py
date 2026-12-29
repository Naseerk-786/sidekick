"""Tests for GitHub CLI (`gh`) integration: safe subprocesses, token scrubbing, HITL approval, AI routing & Dashboard UI."""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.github_agent import GitHubAgent
from app import build_application
from core.config import DEFAULT_CONFIG_PATH, SidekickConfig, load_config
from core.contracts import ActionProposal, AgentEvent, AgentResponse, ModelRequest, ModelResponse, RiskTier
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from integrations.github_service import (
    MAX_FILE_READ_BYTES,
    MAX_PR_DIFF_BYTES,
    GitHubCLINotInstalledError,
    GitHubCLIService,
    GitHubNotAuthenticatedError,
    GitHubServiceError,
)
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from ui.cards import GitHubDashboardCard, GitHubFileBrowserCard
from ui.sidebar import SidekickShell


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


class _FakeModelRouter(BaseModelRouter):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if request.task_type == "code":
            return ModelResponse(
                text="1) Clean module design.\n2) No critical bugs detected in diff.",
                model_used="qwen2.5-coder:3b",
                is_local=True,
                routing_reason="local_ollama",
            )
        return ModelResponse(
            text="• Active momentum on `main`.\n• 1 open issue and 1 open PR pending review.",
            model_used="qwen3:4b",
            is_local=True,
            routing_reason="local_ollama",
        )


class _MockGHRunner:
    """Deterministic mock runner for `gh` and `git` subprocess calls."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.calls: list[list[str]] = []
        self.write_calls: list[list[str]] = []
        self.large_file_text = "x = 1\n" * 6000  # > 24 KB
        self.large_diff_text = "+line\n" * 4000  # > 16 KB

    def __call__(self, cmd: list[str], cwd: str | None, timeout: float) -> tuple[int, str, str]:
        self.calls.append(list(cmd))
        prog = Path(cmd[0]).name.lower()
        args = cmd[1:]

        if prog.startswith("git"):
            if args[:1] == ["init"]:
                self.write_calls.append(list(cmd))
                if cwd:
                    (Path(cwd) / ".git").mkdir(exist_ok=True)
                return 0, "Initialized empty Git repository\n", ""
            if args[:2] == ["rev-parse", "--show-toplevel"]:
                return 0, str(cwd or self.repo_root) + "\n", ""
            if args[:2] == ["rev-parse", "--verify"]:
                return 1, "", "fatal: Needed a single revision"
            if args[:2] == ["branch", "--show-current"]:
                return 0, "main\n", ""
            if args[:2] == ["status", "--short"]:
                return 0, "## main...origin/main\n M app.py\n", ""
            if args[:2] == ["status", "--porcelain"]:
                return 0, "?? main.py\n", ""
            if args[:2] == ["config", "user.name"]:
                return 0, "Naseerk-786\n", ""
            if args[:2] == ["config", "user.email"]:
                return 0, "naseer@example.com\n", ""
            if args[:1] == ["add"]:
                self.write_calls.append(list(cmd))
                return 0, "", ""
            if "commit" in args:
                self.write_calls.append(list(cmd))
                return 0, "[main abc1234] Initial commit via Sidekick\n", ""
            if args[:1] == ["checkout"]:
                self.write_calls.append(list(cmd))
                return 0, "Switched to branch\n", ""
            if args[:3] == ["remote", "get-url", "origin"]:
                if cwd and (Path(cwd) / ".no_origin").exists():
                    return 2, "", "error: No such remote 'origin'"
                return 0, "https://github.com/Naseerk-786/demo.git\n", ""
            if args[:1] == ["pull"]:
                self.write_calls.append(list(cmd))
                return 0, "Already up to date.\n", ""
            if args[:1] == ["push"]:
                self.write_calls.append(list(cmd))
                return 0, "To https://github.com/Naseerk-786/demo.git\n   abc..def  main -> main\n", ""
            return 1, "", "unsupported git cmd"

        # gh commands
        if args == ["--version"]:
            return 0, "gh version 2.108.0 (2026-03-01)\nhttps://github.com/cli/cli/releases\n", ""

        if args == ["auth", "status"]:
            return (
                0,
                "github.com\n"
                "  ✓ Logged in to github.com account Naseerk-786 (keyring)\n"
                "  - Active account: true\n"
                "  - Git operations protocol: https\n"
                "  - Token: gho_SUPERSECRETTOKENVALUE1234567890abcd\n"
                "  - Token scopes: 'gist', 'read:org', 'repo', 'workflow'\n",
                "",
            )

        if args[:2] == ["api", "user"]:
            return (
                0,
                json.dumps(
                    {
                        "login": "Naseerk-786",
                        "name": "Khaja Naseeruddin",
                        "html_url": "https://github.com/Naseerk-786",
                        "public_repos": 5,
                        "total_private_repos": 3,
                    }
                ),
                "",
            )

        if args[:2] == ["repo", "list"]:
            repos = [
                {
                    "nameWithOwner": "Naseerk-786/demo",
                    "name": "demo",
                    "description": "Demo public repository",
                    "isPrivate": False,
                    "primaryLanguage": {"name": "Python"},
                    "stargazerCount": 4,
                    "updatedAt": "2026-12-27T10:00:00Z",
                    "defaultBranchRef": {"name": "main"},
                    "url": "https://github.com/Naseerk-786/demo",
                },
                {
                    "nameWithOwner": "Naseerk-786/private-notes",
                    "name": "private-notes",
                    "description": "Private internship workspace",
                    "isPrivate": True,
                    "primaryLanguage": {"name": "Markdown"},
                    "stargazerCount": 0,
                    "updatedAt": "2026-12-26T10:00:00Z",
                    "defaultBranchRef": {"name": "main"},
                    "url": "https://github.com/Naseerk-786/private-notes",
                },
            ]
            if "--visibility" in args and "private" in args:
                repos = [r for r in repos if r["isPrivate"]]
            return 0, json.dumps(repos), ""

        if args[:2] == ["search", "repos"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "fullName": "tiangolo/fastapi",
                            "name": "fastapi",
                            "description": "FastAPI framework",
                            "isPrivate": False,
                            "language": "Python",
                            "stargazersCount": 80000,
                            "updatedAt": "2026-12-27T00:00:00Z",
                            "url": "https://github.com/tiangolo/fastapi",
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["search", "issues"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "number": 7,
                            "title": "Fix memory leak on startup",
                            "state": "open",
                            "author": {"login": "Naseerk-786"},
                            "repository": {"nameWithOwner": "Naseerk-786/demo"},
                            "updatedAt": "2026-12-27T08:00:00Z",
                            "url": "https://github.com/Naseerk-786/demo/issues/7",
                            "isPullRequest": False,
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["api", "graphql"]:
            return (
                0,
                json.dumps(
                    {
                        "data": {
                            "search": {
                                "nodes": [
                                    {
                                        "number": 3,
                                        "title": "Architecture Q&A discussion",
                                        "url": "https://github.com/Naseerk-786/demo/discussions/3",
                                        "updatedAt": "2026-12-25T12:00:00Z",
                                        "author": {"login": "Naseerk-786"},
                                        "repository": {"nameWithOwner": "Naseerk-786/demo"},
                                    }
                                ]
                            }
                        }
                    }
                ),
                "",
            )

        if args[:1] == ["api"] and len(args) >= 2:
            ep = args[1]
            if ep.endswith("/contents") or ep.endswith("/contents/src"):
                return (
                    0,
                    json.dumps(
                        [
                            {"name": "app.py", "path": "app.py", "type": "file", "size": 210, "html_url": "https://github.com/Naseerk-786/demo/blob/main/app.py"},
                            {"name": "src", "path": "src", "type": "dir", "size": 0, "html_url": "https://github.com/Naseerk-786/demo/tree/main/src"},
                        ]
                    ),
                    "",
                )
            if "/contents/app.py" in ep:
                src = "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n"
                return (
                    0,
                    json.dumps(
                        {
                            "name": "app.py",
                            "path": "app.py",
                            "size": len(src),
                            "encoding": "base64",
                            "content": base64.b64encode(src.encode("utf-8")).decode("ascii"),
                            "html_url": "https://github.com/Naseerk-786/demo/blob/main/app.py",
                        }
                    ),
                    "",
                )
            if "/contents/big.py" in ep:
                raw = self.large_file_text.encode("utf-8")
                return (
                    0,
                    json.dumps(
                        {
                            "name": "big.py",
                            "path": "big.py",
                            "size": len(raw),
                            "encoding": "base64",
                            "content": base64.b64encode(raw).decode("ascii"),
                        }
                    ),
                    "",
                )
            if "/contents/logo.bin" in ep:
                raw = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                return (
                    0,
                    json.dumps(
                        {
                            "name": "logo.bin",
                            "path": "logo.bin",
                            "size": len(raw),
                            "encoding": "base64",
                            "content": base64.b64encode(raw).decode("ascii"),
                        }
                    ),
                    "",
                )
            if "/commits" in ep:
                return (
                    0,
                    json.dumps(
                        [
                            {
                                "sha": "abcdef1234567890",
                                "commit": {
                                    "message": "feat: add GitHub integration\n\nDetails",
                                    "author": {"name": "Khaja", "date": "2026-12-27T09:00:00Z"},
                                },
                                "author": {"login": "Naseerk-786"},
                                "html_url": "https://github.com/Naseerk-786/demo/commit/abcdef1",
                            }
                        ]
                    ),
                    "",
                )
            if "/branches" in ep:
                return (
                    0,
                    json.dumps(
                        [
                            {"name": "main", "protected": True, "commit": {"sha": "abcdef1234567890"}},
                            {"name": "feat/github", "protected": False, "commit": {"sha": "1234567abcdef890"}},
                        ]
                    ),
                    "",
                )

        if args[:2] == ["issue", "list"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "number": 7,
                            "title": "Fix memory leak",
                            "state": "OPEN",
                            "author": {"login": "Naseerk-786"},
                            "labels": [{"name": "bug"}],
                            "createdAt": "2026-12-26T10:00:00Z",
                            "updatedAt": "2026-12-27T08:00:00Z",
                            "url": "https://github.com/Naseerk-786/demo/issues/7",
                            "comments": [{"body": "Investigating"}],
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["issue", "view"]:
            return (
                0,
                json.dumps(
                    {
                        "number": 7,
                        "title": "Fix memory leak",
                        "body": "Memory grows during long idle runs.",
                        "state": "OPEN",
                        "author": {"login": "Naseerk-786"},
                        "labels": [{"name": "bug"}],
                        "createdAt": "2026-12-26T10:00:00Z",
                        "updatedAt": "2026-12-27T08:00:00Z",
                        "url": "https://github.com/Naseerk-786/demo/issues/7",
                        "comments": [{"author": {"login": "reviewer"}, "body": "Reproduced.", "createdAt": "2026-12-27T08:00:00Z"}],
                    }
                ),
                "",
            )

        if args[:2] == ["issue", "create"]:
            self.write_calls.append(list(cmd))
            return 0, "https://github.com/Naseerk-786/demo/issues/99\n", ""

        if args[:2] == ["pr", "list"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "number": 12,
                            "title": "Add GitHub CLI dashboard",
                            "state": "OPEN",
                            "isDraft": False,
                            "author": {"login": "Naseerk-786"},
                            "headRefName": "feat/github",
                            "baseRefName": "main",
                            "updatedAt": "2026-12-27T09:30:00Z",
                            "url": "https://github.com/Naseerk-786/demo/pull/12",
                            "additions": 120,
                            "deletions": 15,
                            "changedFiles": 4,
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["pr", "view"]:
            return (
                0,
                json.dumps(
                    {
                        "number": 12,
                        "title": "Add GitHub CLI dashboard",
                        "body": "Implements dashboard cards and safe gh wrapper.",
                        "state": "OPEN",
                        "isDraft": False,
                        "author": {"login": "Naseerk-786"},
                        "headRefName": "feat/github",
                        "baseRefName": "main",
                        "updatedAt": "2026-12-27T09:30:00Z",
                        "url": "https://github.com/Naseerk-786/demo/pull/12",
                        "additions": 120,
                        "deletions": 15,
                        "changedFiles": 4,
                    }
                ),
                "",
            )

        if args[:2] == ["pr", "diff"]:
            return 0, self.large_diff_text, ""

        if args[:2] == ["pr", "create"]:
            self.write_calls.append(list(cmd))
            return 0, "https://github.com/Naseerk-786/demo/pull/101\n", ""

        if args[:2] == ["repo", "create"]:
            self.write_calls.append(list(cmd))
            name = args[2] if len(args) > 2 else "new-repo"
            return 0, f"https://github.com/Naseerk-786/{name}\n", ""

        if args[:2] == ["repo", "clone"]:
            self.write_calls.append(list(cmd))
            return 0, "Cloning into target...\n", ""

        if args[:2] == ["repo", "fork"]:
            self.write_calls.append(list(cmd))
            return 0, "Created fork Naseerk-786/fastapi\n", ""

        if args[:2] in (["issue", "comment"], ["pr", "comment"]):
            self.write_calls.append(list(cmd))
            return 0, "https://github.com/Naseerk-786/demo/issues/7#issuecomment-1\n", ""

        if args[:2] in (["issue", "close"], ["issue", "reopen"], ["pr", "merge"], ["pr", "review"], ["pr", "close"]):
            self.write_calls.append(list(cmd))
            return 0, "Updated successfully\n", ""

        if args[:2] == ["run", "list"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "databaseId": 555,
                            "displayTitle": "CI Tests",
                            "workflowName": "pytest",
                            "status": "completed",
                            "conclusion": "success",
                            "headBranch": "main",
                            "createdAt": "2026-12-27T11:00:00Z",
                            "url": "https://github.com/Naseerk-786/demo/actions/runs/555",
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["release", "list"]:
            return (
                0,
                json.dumps(
                    [
                        {
                            "tagName": "v1.0.0",
                            "name": "Initial Release",
                            "isDraft": False,
                            "isPrerelease": False,
                            "publishedAt": "2026-12-27T12:00:00Z",
                        }
                    ]
                ),
                "",
            )

        if args[:2] == ["release", "create"]:
            self.write_calls.append(list(cmd))
            return 0, "https://github.com/Naseerk-786/demo/releases/tag/v1.1.0\n", ""

        if args[:2] == ["gist", "list"]:
            return 0, "abc123def456\tQuick snippet\t1 file\tsecret\t2026-12-27T12:00:00Z\n", ""

        if args[:2] == ["gist", "create"]:
            self.write_calls.append(list(cmd))
            return 0, "https://gist.github.com/Naseerk-786/abc123def456\n", ""

        return 1, "", f"Unhandled mock command: {cmd}"


def test_github_cli_status_missing_expired_and_token_scrubbing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Missing `gh` CLI handled gracefully
    monkeypatch.setattr("integrations.github_service.shutil.which", lambda _name: None)
    monkeypatch.setattr("integrations.github_service.os.name", "posix")
    svc_missing = GitHubCLIService(gh_executable=str(tmp_path / "nonexistent-gh"))
    st_missing = svc_missing.get_status()
    assert st_missing.cli_installed is False
    assert "not found" in st_missing.error.lower()
    with pytest.raises(GitHubCLINotInstalledError):
        svc_missing.list_repos()

    # 2. Expired / logged-out auth handled gracefully + tokens stripped from stderr/stdout
    def _expired_runner(cmd: list[str], _cwd: str | None, _timeout: float) -> tuple[int, str, str]:
        if cmd[1:] == ["--version"]:
            return 0, "gh version 2.108.0", ""
        if cmd[1:] == ["auth", "status"]:
            return (
                1,
                "",
                "You are not logged into any GitHub hosts. Run gh auth login.\n"
                "  - Token: gho_LEAKEDSECRETTOKEN999999999999999\n"
                "debug ghp_ANOTHERSECRETTOKEN1234567890abcdef",
            )
        return 1, "", "HTTP 401: Bad credentials ghp_ANOTHERSECRETTOKEN1234567890abcdef"

    svc_exp = GitHubCLIService(runner=_expired_runner)
    st_exp = svc_exp.get_status()
    assert st_exp.cli_installed is True
    assert st_exp.authenticated is False
    assert "gho_LEAKEDSECRETTOKEN" not in st_exp.error
    assert "ghp_ANOTHERSECRETTOKEN" not in st_exp.error

    with pytest.raises(GitHubNotAuthenticatedError):
        svc_exp.list_repos()

    # 3. Hard block on `gh auth token`
    with pytest.raises(GitHubServiceError, match="prohibited"):
        svc_exp._run_gh(["auth", "token"])

    # 4. Authenticated status parses account & scopes while never exposing token line
    mock = _MockGHRunner(tmp_path)
    svc_ok = GitHubCLIService(runner=mock)
    st_ok = svc_ok.get_status()
    assert st_ok.cli_installed is True
    assert st_ok.authenticated is True
    assert st_ok.account == "Naseerk-786"
    assert st_ok.protocol == "https"
    assert "repo" in st_ok.scopes
    assert st_ok.public_repos == 5
    assert st_ok.private_repos == 3
    assert "SUPERSECRETTOKEN" not in json.dumps(st_ok.model_dump())


def test_github_cli_all_14_features_and_input_validation(tmp_path: Path) -> None:
    mock = _MockGHRunner(tmp_path)
    svc = GitHubCLIService(runner=mock)

    # Validation blocks flag injection & path traversal
    for bad_repo in ("--evil/repo", "../escape", "no-slash", "a/b/c"):
        with pytest.raises(GitHubServiceError):
            svc.validate_repo(bad_repo)
    for bad_ref in ("--force", "main..evil", "-b"):
        with pytest.raises(GitHubServiceError):
            svc.validate_ref(bad_ref)
    for bad_remote in ("--upload-pack=x", "-origin", ""):
        with pytest.raises(GitHubServiceError):
            svc.validate_remote(bad_remote)
    with pytest.raises(GitHubServiceError):
        svc.validate_repo_path("../../etc/passwd")

    # 2 & 3: Repos (public + private) & search
    all_repos = svc.list_repos()
    assert [r.full_name for r in all_repos] == ["Naseerk-786/demo", "Naseerk-786/private-notes"]
    priv_repos = svc.list_repos(visibility="private")
    assert len(priv_repos) == 1 and priv_repos[0].is_private is True
    found_repos = svc.search_repos("fastapi")
    assert found_repos[0].full_name == "tiangolo/fastapi"

    # 4 & 5: Browse files & read source/binary/large files
    entries = svc.browse_files("Naseerk-786/demo")
    assert entries[0].entry_type == "dir" and entries[0].name == "src"
    assert entries[1].entry_type == "file" and entries[1].name == "app.py"

    f_text = svc.read_file("Naseerk-786/demo", "app.py")
    assert "def greet" in f_text.content and f_text.truncated is False and f_text.is_binary is False

    f_big = svc.read_file("Naseerk-786/demo", "big.py")
    assert f_big.truncated is True and len(f_big.content.encode("utf-8")) <= MAX_FILE_READ_BYTES

    f_bin = svc.read_file("Naseerk-786/demo", "logo.bin")
    assert f_bin.is_binary is True

    # 6: Issues list / view / create
    issues = svc.list_issues("Naseerk-786/demo")
    assert issues[0].number == 7 and "bug" in issues[0].labels
    idet = svc.view_issue("Naseerk-786/demo", 7)
    assert "Memory grows" in idet.body and len(idet.recent_comments) == 1
    created_i = svc.create_issue("Naseerk-786/demo", title="New bug", body="Details")
    assert created_i["url"].endswith("/issues/99")

    # 7, 8, 9: PRs list / view (with capped diff) / create
    prs = svc.list_prs("Naseerk-786/demo")
    assert prs[0].number == 12 and prs[0].head_branch == "feat/github"
    pr_det = svc.view_pr("Naseerk-786/demo", 12, include_diff=True)
    assert pr_det.diff_truncated is True
    assert len(pr_det.diff_text.encode("utf-8")) <= MAX_PR_DIFF_BYTES
    created_pr = svc.create_pr("Naseerk-786/demo", title="Ship dashboard", head="feat/github", base="main", draft=True)
    assert created_pr["url"].endswith("/pull/101")

    # 10: Commits & branches
    commits = svc.list_commits("Naseerk-786/demo")
    assert commits[0].short_sha == "abcdef1"
    branches = svc.list_branches("Naseerk-786/demo")
    assert branches[0].name == "main" and branches[0].protected is True

    # 11 & 12: Local git status + pull + push
    assert svc.detect_local_github_repo(str(tmp_path)) == "Naseerk-786/demo"
    gst = svc.get_local_git_status(str(tmp_path))
    assert gst["branch"] == "main" and gst["github_repo"] == "Naseerk-786/demo"
    assert "up to date" in svc.git_pull(str(tmp_path)).lower()
    assert "main -> main" in svc.git_push(str(tmp_path))

    # 13: Search issues & discussions (REST + GraphQL merged)
    hits = svc.search_issues_and_discussions("memory")
    kinds = {h.kind for h in hits}
    assert "issue" in kinds and "discussion" in kinds

    # 14: Activity & Dashboard snapshot
    act = svc.get_repo_activity("Naseerk-786/demo")
    assert len(act["commits"]) == 1 and len(act["branches"]) == 2
    snap = svc.get_dashboard_snapshot()
    assert snap["active_repo"] == "Naseerk-786/demo"
    assert len(snap["repos"]) == 2 and len(snap["issues"]) == 1 and len(snap["prs"]) == 1


def test_github_agent_coordinator_hitl_approval_ai_routing_and_audit(tmp_path: Path) -> None:
    ws_dir = tmp_path / "repo"
    ws_dir.mkdir()
    mock = _MockGHRunner(ws_dir)
    svc = GitHubCLIService(runner=mock)
    router = _FakeModelRouter()
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLogger(audit_path)
    policy = PolicyEngine(allowed_roots=[str(tmp_path)])
    reg = PluginRegistry({"agents": {"github": True}})
    agent = GitHubAgent(policy, audit, github_service=svc, model_router=router, default_root=str(ws_dir))
    reg.register_agent(agent)
    coord = RuleCoordinator(reg, audit, default_root=str(ws_dir), event_bus=EventBus())

    def _run(text: str):
        return coord.handle(AgentEvent(trigger="chat", text=text, workspace_path=str(ws_dir)))

    # Read-only slash & NL flows
    r_st = _run("/gh status")
    assert r_st.ok is True and "Naseerk-786" in r_st.message
    assert "SUPERSECRETTOKEN" not in r_st.message

    r_dash = _run("/gh dashboard")
    assert r_dash.ok is True and r_dash.metadata["github_dashboard"]["active_repo"] == "Naseerk-786/demo"

    r_nl_repos = _run("list my github repos")
    assert r_nl_repos.ok is True and "Naseerk-786/private-notes" in r_nl_repos.message

    r_nl_search = _run("search github repos for fastapi")
    assert r_nl_search.ok is True and "tiangolo/fastapi" in r_nl_search.message

    r_files = _run("/gh files Naseerk-786/demo")
    assert r_files.ok is True and len(r_files.metadata["github_files"]["entries"]) == 2

    r_explain = _run("explain file app.py in Naseerk-786/demo")
    assert r_explain.ok is True and r_explain.model_used == "qwen2.5-coder:3b"
    assert router.requests[-1].task_type == "code"

    r_review = _run("review pr 12 in Naseerk-786/demo")
    assert r_review.ok is True and "No critical bugs" in r_review.message
    assert router.requests[-1].task_type == "code"

    r_act = _run("summarize repo activity for Naseerk-786/demo")
    assert r_act.ok is True and r_act.model_used == "qwen3:4b"
    assert router.requests[-1].task_type == "digest"

    r_search_i = _run("search github issues for memory leak")
    assert r_search_i.ok is True and "[DISCUSSION]" in r_search_i.message

    r_gst = _run("/gh git-status")
    assert r_gst.ok is True and "main" in r_gst.message

    # External writes MUST require Tier 1 HITL approval and never execute immediately!
    assert len(mock.write_calls) == 0

    # Create Issue: Cancel first -> 0 writes, then Approve -> 1 write
    r_ci = _run("/gh create-issue Naseerk-786/demo Fix login crash | Stacktrace attached")
    assert r_ci.ok is True and r_ci.proposal is not None
    assert r_ci.proposal.kind == "github_create_issue"
    assert r_ci.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert len(mock.write_calls) == 0

    r_cancel = coord.confirm_action(r_ci.proposal.action_id, approved=False)
    assert "cancelled" in r_cancel.message.lower()
    assert len(mock.write_calls) == 0

    r_ci2 = _run("/gh create-issue Naseerk-786/demo Fix login crash | Stacktrace attached")
    assert r_ci2.proposal is not None
    r_ok_ci = coord.confirm_action(r_ci2.proposal.action_id, approved=True)
    assert r_ok_ci.ok is True and "issues/99" in r_ok_ci.message
    assert len(mock.write_calls) == 1

    # Create PR: Tier 1 HITL
    r_cpr = _run("/gh create-pr Naseerk-786/demo Ship GitHub UI | Adds cards --head feat/github --base main --draft")
    assert r_cpr.proposal is not None and r_cpr.proposal.kind == "github_create_pr"
    assert len(mock.write_calls) == 1
    r_ok_pr = coord.confirm_action(r_cpr.proposal.action_id, approved=True)
    assert r_ok_pr.ok is True and "pull/101" in r_ok_pr.message
    assert len(mock.write_calls) == 2

    # Git Pull & Git Push: Tier 1 HITL
    r_pull = _run("git pull")
    assert r_pull.proposal is not None and r_pull.proposal.kind == "github_git_pull"
    assert len(mock.write_calls) == 2
    r_ok_pull = coord.confirm_action(r_pull.proposal.action_id, approved=True)
    assert r_ok_pull.ok is True and len(mock.write_calls) == 3

    r_push = _run("push code")
    assert r_push.proposal is not None and r_push.proposal.kind == "github_git_push"
    assert len(mock.write_calls) == 3
    r_ok_push = coord.confirm_action(r_push.proposal.action_id, approved=True)
    assert r_ok_push.ok is True and len(mock.write_calls) == 4

    # PolicyEngine re-validation blocks tampered out-of-bounds push target
    tampered = ActionProposal(
        kind="github_git_push",
        risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        target_path=r"C:\Windows\System32",
        summary="Tampered push",
        payload={"remote": "origin", "branch": "main"},
    )
    r_tampered = agent.execute_confirmed(tampered)
    assert r_tampered.ok is False and "Blocked by PolicyEngine" in r_tampered.message
    assert len(mock.write_calls) == 4

    # Audit log must contain zero GitHub tokens
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "SUPERSECRETTOKEN" not in audit_text
    assert "gho_" not in audit_text


def test_github_dashboard_ui_cards_and_build_application_wiring(tmp_path: Path) -> None:
    app = _qapp()
    prod_cfg = load_config(DEFAULT_CONFIG_PATH)
    assert prod_cfg.enabled_plugins.agents.get("github") is True

    cfg_test = SidekickConfig(
        allowed_roots=[str(tmp_path)],
        audit_log_path=str(tmp_path / "gh_audit.jsonl"),
        part2_orchestrator={"enabled": False},
        part3_visual={"visual_kb_dir": str(tmp_path / "vkb")},
        part4_voice_afk={"webhook_enabled": False, "notifications_store_path": str(tmp_path / "n.jsonl")},
        enabled_plugins={"agents": {"workspace": True, "github": True}},
    )
    reg, coord, _policy, _audit = build_application(cfg_test)
    assert reg.get_agent("github") is not None
    assert reg.resolve_intent("github_dashboard") is not None
    assert reg.resolve_intent("github_pr_review") is not None

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 780, "drawer_height": 640, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=coord._event_bus,
    )
    try:
        shell.toggle_drawer()
        app.processEvents()

        # Exact existing 6 sidebar nav items preserved
        assert set(shell.drawer._nav_items.keys()) == {
            "assistant",
            "workspace",
            "git",
            "scaffold",
            "notifications",
            "status",
        }
        assert shell.drawer._github_bar.isVisible() is True
        assert shell.drawer._github_dash_btn.text() == "Dashboard"

        # Clicking GitHub bar buttons dispatches the expected slash commands
        sent: list[str] = []
        orig_submit = shell.drawer.submit_text
        shell.drawer.submit_text = lambda txt, trigger="chat": sent.append(txt)  # type: ignore[method-assign]
        shell.drawer._github_dash_btn.click()
        shell.drawer._github_repos_btn.click()
        shell.drawer._github_issues_btn.click()
        shell.drawer._github_prs_btn.click()
        shell.drawer._github_status_btn.click()
        assert sent == ["/gh dashboard", "/gh repos", "/gh issues", "/gh prs", "/gh status"]
        shell.drawer.submit_text = orig_submit  # type: ignore[method-assign]

        # Render interactive GitHubDashboardCard & GitHubFileBrowserCard
        mock = _MockGHRunner(tmp_path)
        svc = GitHubCLIService(runner=mock)
        snap = svc.get_dashboard_snapshot()
        emitted: list[str] = []

        dash_card = GitHubDashboardCard(snap)
        dash_card.command_requested.connect(emitted.append)
        assert dash_card._stack.currentIndex() == 0
        dash_card.select_tab(1)
        assert dash_card._stack.currentIndex() == 1
        dash_card.select_tab(2)
        assert dash_card._stack.currentIndex() == 2

        # Click "AI Review" inside PR tab -> emits `/gh review-pr 12 Naseerk-786/demo`
        pr_btns = [b for b in dash_card.findChildren(QPushButton) if b.text() == "AI Review"]
        assert pr_btns, "Expected AI Review button on GitHubDashboardCard PR tab"
        pr_btns[0].click()
        assert emitted[-1] == "/gh review-pr 12 Naseerk-786/demo"

        # File Browser Card emits `/gh explain ...`
        files = [e.model_dump() for e in svc.browse_files("Naseerk-786/demo")]
        file_card = GitHubFileBrowserCard("Naseerk-786/demo", "", files)
        file_card.command_requested.connect(emitted.append)
        exp_btns = [b for b in file_card.findChildren(QPushButton) if b.text() == "Explain"]
        assert exp_btns
        exp_btns[0].click()
        assert emitted[-1] == "/gh explain Naseerk-786/demo app.py"

        # Drawer `_on_response` updates GitHub status badge and inserts dashboard card
        shell.drawer._on_response(
            AgentResponse(
                message="Loaded dashboard",
                agent_id="github",
                ok=True,
                metadata={"github_status": snap["status"], "github_dashboard": snap},
            )
        )
        assert "Naseerk-786" in shell.drawer._github_status_lbl.text()
        assert len(shell.drawer.findChildren(GitHubDashboardCard)) >= 1
    finally:
        shell.drawer.shutdown()
        shell.hide_drawer()
        shell.pill.close()
        app.processEvents()


def test_github_direct_folder_publish_and_full_github_operations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a brand-new non-git folder with source code + secrets + junk dirs
    xyz_dir = tmp_path / "xyz_project"
    xyz_dir.mkdir()
    (xyz_dir / ".no_origin").write_text("", encoding="utf-8")
    (xyz_dir / "main.py").write_text("print('hello github')\n", encoding="utf-8")
    (xyz_dir / ".env").write_text("GEMINI_API_KEY=AIzaSyFakeSecretValue123456\n", encoding="utf-8")
    (xyz_dir / "credentials.json").write_text("{}", encoding="utf-8")
    (xyz_dir / ".venv").mkdir()
    (xyz_dir / ".venv" / "pyvenv.cfg").write_text("home=x\n", encoding="utf-8")

    mock = _MockGHRunner(xyz_dir)
    svc = GitHubCLIService(runner=mock)
    audit = AuditLogger(tmp_path / "full_gh_audit.jsonl")
    policy = PolicyEngine(allowed_roots=[str(tmp_path)])
    reg = PluginRegistry({"agents": {"github": True}})
    agent = GitHubAgent(policy, audit, github_service=svc, default_root=str(tmp_path))
    reg.register_agent(agent)
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=EventBus())

    def _run(text: str):
        return coord.handle(AgentEvent(trigger="chat", text=text, workspace_path=str(tmp_path)))

    # Hard block on permanent repo deletion
    with pytest.raises(GitHubServiceError, match="blocked"):
        svc._run_gh(["repo", "delete", "Naseerk-786/demo"])

    # Natural language: "I want this xyz_project folder to be on github immediately" -> Tier 1 proposal with secret warnings!
    r_pub = _run("I want this xyz_project folder to be on github immediately")
    assert r_pub.ok is True and r_pub.proposal is not None
    assert r_pub.proposal.kind == "github_publish_folder"
    assert r_pub.proposal.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
    assert r_pub.proposal.payload["private"] is True
    assert ".env" in r_pub.message and ".venv/" in r_pub.message
    assert len(mock.write_calls) == 0

    # Approve 1-click publish -> creates safe .gitignore, initializes git, stages, commits, and runs `gh repo create --private --source=. --remote=origin --push`!
    r_pub_ok = coord.confirm_action(r_pub.proposal.action_id, approved=True)
    assert r_pub_ok.ok is True
    assert "https://github.com/Naseerk-786/xyz_project" in r_pub_ok.message
    gi_text = (xyz_dir / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi_text and "credentials.json" in gi_text and ".venv/" in gi_text
    assert any(c[1:3] == ["repo", "create"] and "--private" in c and "--push" in c for c in mock.write_calls)

    # Natural language public publish with custom repo name
    r_pub2 = _run(f'upload "{xyz_dir}" to github as public repo called my-showcase')
    assert r_pub2.ok is True and r_pub2.proposal is not None
    assert r_pub2.proposal.payload["private"] is False
    assert r_pub2.proposal.payload["repo_name"] == "my-showcase"

    # PolicyEngine blocks publishing protected C:\Windows folder
    r_bad_pub = _run(r'/gh publish "C:\Windows"')
    assert r_bad_pub.ok is False and "Blocked by PolicyEngine" in r_bad_pub.message

    # Create repo, clone, fork, commit+push, branch checkout — all HITL-confirmed
    r_cr = _run("create a public github repo called sidekick-cli")
    assert r_cr.proposal is not None and r_cr.proposal.kind == "github_repo_create"
    assert coord.confirm_action(r_cr.proposal.action_id, approved=True).ok is True

    clone_dest = tmp_path / "clones"
    clone_dest.mkdir()
    r_cl = _run(f"clone Naseerk-786/skycast to {clone_dest}")
    assert r_cl.proposal is not None and r_cl.proposal.kind == "github_repo_clone"
    assert coord.confirm_action(r_cl.proposal.action_id, approved=True).ok is True

    r_fk = _run("fork tiangolo/fastapi")
    assert r_fk.proposal is not None and r_fk.proposal.kind == "github_repo_fork"
    assert coord.confirm_action(r_fk.proposal.action_id, approved=True).ok is True

    r_cm = _run(f'commit and push changes in "{xyz_dir}" with message Ship feature')
    assert r_cm.proposal is not None and r_cm.proposal.kind == "github_commit_push"
    assert r_cm.proposal.payload["push"] is True
    assert coord.confirm_action(r_cm.proposal.action_id, approved=True).ok is True

    r_br = _run(f'create branch feat/publish in "{xyz_dir}"')
    assert r_br.proposal is not None and r_br.proposal.kind == "github_branch_switch"
    assert r_br.proposal.payload["create"] is True
    assert coord.confirm_action(r_br.proposal.action_id, approved=True).ok is True

    # Issue & PR mutations: comment, close, approve, merge
    r_ic = _run("comment on issue 7 in Naseerk-786/demo Fixed in main")
    assert r_ic.proposal is not None and r_ic.proposal.kind == "github_issue_comment"
    assert coord.confirm_action(r_ic.proposal.action_id, approved=True).ok is True

    r_icl = _run("close issue 7 in Naseerk-786/demo")
    assert r_icl.proposal is not None and r_icl.proposal.kind == "github_issue_state"
    assert coord.confirm_action(r_icl.proposal.action_id, approved=True).ok is True

    r_pa = _run("approve pr 12 in Naseerk-786/demo")
    assert r_pa.proposal is not None and r_pa.proposal.kind == "github_pr_action"
    assert coord.confirm_action(r_pa.proposal.action_id, approved=True).ok is True

    r_pm = _run("merge pr 12 in Naseerk-786/demo")
    assert r_pm.proposal is not None and r_pm.proposal.kind == "github_pr_merge"
    assert coord.confirm_action(r_pm.proposal.action_id, approved=True).ok is True

    # CI Actions runs, Releases & Gists
    r_runs = _run("check github actions for Naseerk-786/demo")
    assert r_runs.ok is True and "CI Tests" in r_runs.message

    r_rels = _run("list releases for Naseerk-786/demo")
    assert r_rels.ok is True and "v1.0.0" in r_rels.message

    r_crel = _run("/gh create-release Naseerk-786/demo v1.1.0 New Release | Highlights")
    assert r_crel.proposal is not None and r_crel.proposal.kind == "github_release_create"
    assert coord.confirm_action(r_crel.proposal.action_id, approved=True).ok is True

    r_gists = _run("list my gists")
    assert r_gists.ok is True and "Quick snippet" in r_gists.message

    r_cg = _run(f'/gh create-gist "{xyz_dir / "main.py"}" --public')
    assert r_cg.proposal is not None and r_cg.proposal.kind == "github_create_gist"
    assert coord.confirm_action(r_cg.proposal.action_id, approved=True).ok is True

    # Sensitive .env refused for gist
    r_cg_bad = _run(f'/gh create-gist "{xyz_dir / ".env"}"')
    assert r_cg_bad.proposal is not None
    r_cg_exec = coord.confirm_action(r_cg_bad.proposal.action_id, approved=True)
    assert r_cg_exec.ok is False and "sensitive" in r_cg_exec.message.lower()

    # Sidebar Publish Folder button picks folder via QFileDialog and submits `/gh publish "..."`
    app = _qapp()
    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 800, "drawer_height": 640, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=coord._event_bus,
    )
    try:
        shell.toggle_drawer()
        app.processEvents()
        assert shell.drawer._github_publish_btn.text() == "Publish Folder"
        submitted: list[str] = []
        shell.drawer.submit_text = lambda txt, trigger="chat": submitted.append(txt)  # type: ignore[method-assign]
        monkeypatch.setattr("ui.sidebar.QFileDialog.getExistingDirectory", lambda *_a, **_k: str(xyz_dir))
        shell.drawer._github_publish_btn.click()
        assert submitted == [f'/gh publish "{xyz_dir}"']
    finally:
        shell.drawer.shutdown()
        shell.hide_drawer()
        shell.pill.close()
        app.processEvents()
