"""Read-only Git repository inspection agent (no mutating subcommands)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from core.contracts import AgentEvent, AgentManifest, AgentResponse, RiskTier
from core.ports import BaseAgent
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine

MAX_DIFF_BYTES = 12288  # 12 KB cap for downstream LLM context safety
WHITELISTED_GIT_SUBCOMMANDS = {"rev-parse", "status", "diff", "log", "symbolic-ref", "branch"}


class GitToolsAgent(BaseAgent):
    """Performs strictly read-only Git status, staged/unstaged diff, and commit-draft inspection."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: AuditLogger,
        default_repo: str = "D:\\winterintern",
    ) -> None:
        self._policy = policy
        self._audit = audit
        self._default_repo = default_repo

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="git_tools",
            name="Read-Only Git Inspector",
            description="Summarizes git status, staged/unstaged diffs, unborn HEADs, and deterministic commit drafts.",
            intents=["git_summary"],
            required_permissions=["git_read_only"],
            max_risk_tier=RiskTier.TIER_0_READ_ONLY,
        )

    def _run_git(self, repo: Path, args: list[str]) -> tuple[bool, str]:
        if not args or args[0] not in WHITELISTED_GIT_SUBCOMMANDS:
            return False, f"Git subcommand '{args[0] if args else ''}' is not whitelisted."
        # Extra read-only lock for subcommands that can mutate when given other flags
        if args[0] == "symbolic-ref" and args != ["symbolic-ref", "--short", "HEAD"]:
            return False, "Only 'git symbolic-ref --short HEAD' is permitted."
        if args[0] == "branch" and args != ["branch", "--show-current"]:
            return False, "Only 'git branch --show-current' is permitted."

        from core.subprocess_utils import hidden_subprocess_kwargs

        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                shell=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                **hidden_subprocess_kwargs(),
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout or "Git command failed").rstrip()
            return True, proc.stdout.rstrip("\r\n")
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc)

    @staticmethod
    def _parse_status_lines(status_short: str) -> tuple[list[str], list[str], list[str]]:
        """Split `git status --short` output into staged, unstaged, and untracked paths."""
        staged: list[str] = []
        unstaged: list[str] = []
        untracked: list[str] = []

        for line in status_short.splitlines():
            if len(line) < 4:
                continue
            xy = line[:2]
            path_part = line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            if xy == "??":
                untracked.append(path_part)
                continue
            x_idx, y_wt = xy[0], xy[1]
            if x_idx not in (" ", "?"):
                staged.append(f"{x_idx}:{path_part}")
            if y_wt not in (" ", "?"):
                unstaged.append(f"{y_wt}:{path_part}")
        return staged, unstaged, untracked

    @staticmethod
    def _draft_commit_message(
        staged: list[str],
        unstaged: list[str],
        untracked: list[str],
        unborn_head: bool,
    ) -> str:
        """Generate a clean, deterministic offline conventional commit-message draft."""
        if not staged and not unstaged and not untracked:
            return ""

        using_staged = bool(staged)
        active_items = staged if using_staged else (unstaged + [f"?:{p}" for p in untracked])

        statuses = [item.split(":", 1)[0] for item in active_items]
        paths = [item.split(":", 1)[1] if ":" in item else item for item in active_items]

        def _is_test(p: str) -> bool:
            lower = p.lower()
            name = Path(lower).name
            return "/tests/" in f"/{lower}" or name.startswith("test_") or name.endswith("_test.py")

        def _is_doc(p: str) -> bool:
            lower = p.lower()
            return lower.endswith((".md", ".rst", ".txt")) or "/docs/" in f"/{lower}"

        def _is_chore(p: str) -> bool:
            name = Path(p.lower()).name
            return name in {
                "config.json",
                "requirements.txt",
                "pyproject.toml",
                ".gitignore",
                "package.json",
            }

        if unborn_head and using_staged:
            ctype = "feat"
        elif paths and all(_is_test(p) for p in paths):
            ctype = "test"
        elif paths and all(_is_doc(p) for p in paths):
            ctype = "docs"
        elif paths and all(_is_chore(p) for p in paths):
            ctype = "chore"
        elif any(s in ("A", "?") for s in statuses):
            ctype = "feat"
        elif any(s == "D" for s in statuses) and all(s == "D" for s in statuses):
            ctype = "chore"
        else:
            ctype = "chore"

        # Infer shared top-level scope if all paths share one directory
        top_dirs = {Path(p).parts[0] for p in paths if len(Path(p).parts) > 1}
        scope = f"({next(iter(top_dirs))})" if len(top_dirs) == 1 else ""

        if unborn_head and using_staged and len(paths) >= 1:
            subject_desc = f"initialize repository with {len(paths)} file(s)"
        elif len(paths) == 1:
            verb = "add" if statuses[0] in ("A", "?") else ("remove" if statuses[0] == "D" else "update")
            subject_desc = f"{verb} {Path(paths[0]).name}"
        else:
            sample = ", ".join(Path(p).name for p in paths[:2])
            extra = f" (+{len(paths) - 2} more)" if len(paths) > 2 else ""
            subject_desc = f"update {len(paths)} files ({sample}{extra})"

        header = f"{ctype}{scope}: {subject_desc}"
        if len(header) > 72:
            header = header[:69].rstrip() + "..."

        note = "" if using_staged else " [preview from unstaged/untracked]"
        bullets = "\n".join(f"- {p}" for p in paths[:5])
        if len(paths) > 5:
            bullets += f"\n- ... and {len(paths) - 5} more"
        return f"{header}{note}\n\n{bullets}"

    def inspect_repo(self, target_path: str) -> dict[str, Any]:
        """Collect branch, unborn-HEAD status, staged/unstaged stats, capped diff, and commit draft."""
        decision = self._policy.evaluate_action("git_diff", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="git_diff",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return {"ok": False, "error": decision.reason, "tier": decision.tier.value}

        repo = Path(decision.canonical_path)
        if not repo.exists() or not repo.is_dir():
            return {"ok": False, "error": f"Directory not found: {repo}", "tier": decision.tier.value}

        is_repo, repo_root_or_err = self._run_git(repo, ["rev-parse", "--show-toplevel"])
        if not is_repo:
            self._audit.record(
                action_type="git_diff",
                target_path=str(repo),
                risk_tier=decision.tier.value,
                decision="auto_allowed",
                outcome="not_a_git_repo",
                agent_id=self.manifest.agent_id,
            )
            return {"ok": False, "error": f"Not a Git repository: {repo}", "tier": decision.tier.value}

        has_head, _ = self._run_git(repo, ["rev-parse", "--verify", "HEAD"])
        unborn_head = not has_head

        if not unborn_head:
            ok_b, branch_out = self._run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
            branch = branch_out if ok_b and branch_out else "HEAD"
            ok_log, recent_log = self._run_git(repo, ["log", "-n", "5", "--oneline"])
            if not ok_log:
                recent_log = ""
        else:
            ok_b, branch_out = self._run_git(repo, ["symbolic-ref", "--short", "HEAD"])
            if not ok_b or not branch_out:
                ok_b, branch_out = self._run_git(repo, ["branch", "--show-current"])
            branch = f"{branch_out} (unborn HEAD)" if ok_b and branch_out else "unborn HEAD"
            recent_log = "(No commits yet — 0-commit repository)"

        _, status_short = self._run_git(repo, ["status", "--short"])
        staged_files, unstaged_files, untracked_files = self._parse_status_lines(status_short)

        ok_ss, staged_stat = self._run_git(repo, ["diff", "--cached", "--stat"])
        if not ok_ss:
            staged_stat = ""
        ok_sd, staged_diff = self._run_git(repo, ["diff", "--cached"])
        if not ok_sd:
            staged_diff = ""

        ok_us, unstaged_stat = self._run_git(repo, ["diff", "--stat"])
        if not ok_us:
            unstaged_stat = ""
        ok_ud, unstaged_diff = self._run_git(repo, ["diff"])
        if not ok_ud:
            unstaged_diff = ""

        stat_sections: list[str] = []
        if staged_stat:
            stat_sections.append(f"[Staged]\n{staged_stat}")
        if unstaged_stat:
            stat_sections.append(f"[Unstaged]\n{unstaged_stat}")
        combined_stat = "\n".join(stat_sections)

        diff_sections: list[str] = []
        if staged_diff:
            diff_sections.append(f"=== STAGED DIFF ===\n{staged_diff}")
        if unstaged_diff:
            diff_sections.append(f"=== UNSTAGED DIFF ===\n{unstaged_diff}")
        raw_diff = "\n\n".join(diff_sections)

        diff_bytes = raw_diff.encode("utf-8", errors="replace")
        truncated = len(diff_bytes) > MAX_DIFF_BYTES
        capped_diff = (
            diff_bytes[:MAX_DIFF_BYTES].decode("utf-8", errors="replace")
            + ("\n... [truncated at 12 KB]" if truncated else "")
        )

        commit_draft = self._draft_commit_message(
            staged=staged_files,
            unstaged=unstaged_files,
            untracked=untracked_files,
            unborn_head=unborn_head,
        )

        self._audit.record(
            action_type="git_diff",
            target_path=str(repo),
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome="inspected_repo",
            agent_id=self.manifest.agent_id,
            extra={"truncated": truncated, "unborn_head": unborn_head},
        )
        return {
            "ok": True,
            "repo_root": repo_root_or_err,
            "branch": branch,
            "unborn_head": unborn_head,
            "status_short": status_short,
            "staged_files": staged_files,
            "unstaged_files": unstaged_files,
            "untracked_files": untracked_files,
            "staged_stat": staged_stat,
            "unstaged_stat": unstaged_stat,
            "diff_stat": combined_stat,
            "diff": capped_diff,
            "truncated": truncated,
            "recent_log": recent_log,
            "commit_draft": commit_draft,
            "is_private": decision.is_private,
        }

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        """Return a human-readable offline Git status, staged/unstaged stat, and commit draft."""
        ctx = context or {}
        target = ctx.get("target_path") or event.workspace_path or self._default_repo
        info = self.inspect_repo(target)
        if not info.get("ok"):
            return AgentResponse(
                message=info.get("error", "Git inspection failed."),
                agent_id=self.manifest.agent_id,
                trace=["GitToolsAgent", f"Failed: {info.get('error')}"],
                ok=False,
            )

        changed_lines = [ln for ln in (info["status_short"] or "").splitlines() if ln.strip()]
        staged_count = len(info["staged_files"])
        unstaged_count = len(info["unstaged_files"])
        untracked_count = len(info["untracked_files"])

        summary_parts = [
            f"**Branch:** `{info['branch']}` "
            f"({len(changed_lines)} changed: {staged_count} staged, {unstaged_count} unstaged, {untracked_count} untracked)",
        ]
        if info["status_short"]:
            summary_parts.append("**Status:**\n" + info["status_short"])
        else:
            summary_parts.append("Working tree is clean.")
        if info["staged_stat"]:
            summary_parts.append("**Staged Diff Stat:**\n" + info["staged_stat"])
        if info["unstaged_stat"]:
            summary_parts.append("**Unstaged Diff Stat:**\n" + info["unstaged_stat"])
        if info["recent_log"]:
            summary_parts.append("**Recent Commits:**\n" + info["recent_log"])
        if info["commit_draft"]:
            summary_parts.append("**Offline Commit Draft:**\n" + info["commit_draft"])
        if info["truncated"]:
            summary_parts.append("*(Unified diff capped at 12 KB.)*")

        return AgentResponse(
            message="\n\n".join(summary_parts),
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Read-Only Git OK",
                f"GitToolsAgent: Inspected {info['repo_root']} ({info['branch']})",
            ],
            metadata={"workspace_path": info["repo_root"], "git_info": info},
        )
