"""GitHub CLI (`gh`) specialist agent with Tier 1 HITL approval for all external writes."""

from __future__ import annotations

from typing import Any

from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    RiskTier,
)
from core.ports import BaseAgent, BaseModelRouter
from integrations.github_service import (
    GitHubCLINotInstalledError,
    GitHubCLIService,
    GitHubNotAuthenticatedError,
    GitHubServiceError,
)
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine


class GitHubAgent(BaseAgent):
    """Implements all 14 GitHub CLI capabilities behind PolicyEngine & ModelRouter."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: AuditLogger,
        *,
        github_service: GitHubCLIService,
        model_router: BaseModelRouter | None = None,
        default_root: str = "D:\\winterintern",
        default_repo: str = "",
        max_results_default: int = 15,
    ) -> None:
        self._policy = policy
        self._audit = audit
        self._gh = github_service
        self._model_router = model_router
        self._default_root = default_root
        self._active_repo = default_repo.strip()
        self._max_results_default = max(1, min(50, int(max_results_default)))

    @property
    def github_service(self) -> GitHubCLIService:
        return self._gh

    @property
    def active_repo(self) -> str:
        return self._active_repo

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        """Attach or swap Sidekick's Part 2 ModelRouter for code explanation, PR review, and summaries."""
        self._model_router = model_router

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="github",
            name="GitHub CLI Agent",
            description="Repos, files, code explain, issues, PR inspection/review, commits/branches, activity summaries, and HITL-approved create/push/pull via `gh`.",
            intents=[
                "github_status",
                "github_dashboard",
                "github_repos",
                "github_search_repos",
                "github_browse_files",
                "github_read_file",
                "github_explain_file",
                "github_issues",
                "github_issue_view",
                "github_issue_create",
                "github_issue_comment",
                "github_issue_state",
                "github_prs",
                "github_pr_view",
                "github_pr_review",
                "github_pr_create",
                "github_pr_comment",
                "github_pr_merge",
                "github_pr_action",
                "github_commits",
                "github_branches",
                "github_git_status",
                "github_git_pull",
                "github_git_push",
                "github_commit_push",
                "github_branch_switch",
                "github_publish_folder",
                "github_repo_create",
                "github_repo_clone",
                "github_repo_fork",
                "github_workflows",
                "github_releases",
                "github_release_create",
                "github_gists",
                "github_create_gist",
                "github_search_issues",
                "github_activity",
            ],
            required_permissions=["gh_cli_authenticated", "hitl_confirm_external_writes"],
            max_risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )

    def _resolve_repo(self, explicit_repo: str | None, workspace_path: str | None) -> str:
        if explicit_repo and explicit_repo.strip():
            clean = self._gh.validate_repo(explicit_repo)
            self._active_repo = clean
            return clean
        if self._active_repo:
            return self._active_repo
        if workspace_path:
            inferred = self._gh.detect_local_github_repo(workspace_path)
            if inferred:
                self._active_repo = inferred
                return inferred
        repos = self._gh.list_repos(limit=1)
        if repos:
            self._active_repo = repos[0].full_name
            return self._active_repo
        raise GitHubServiceError(
            "No repository specified and none detected in the active workspace. Specify `owner/repo`, e.g. `/gh issues Naseerk-786/<repo>`."
        )

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "github_status")
        ws = str(ctx.get("target_path") or event.workspace_path or self._default_root)

        try:
            if intent == "github_status":
                return self._handle_status()
            if intent == "github_dashboard":
                return self._handle_dashboard(str(ctx.get("repo") or ""))
            if intent == "github_repos":
                return self._handle_repos(
                    limit=int(ctx.get("limit") or self._max_results_default),
                    visibility=ctx.get("visibility"),
                )
            if intent == "github_search_repos":
                return self._handle_search_repos(str(ctx.get("query") or ""), int(ctx.get("limit") or self._max_results_default))
            if intent == "github_browse_files":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_browse_files(repo, str(ctx.get("path") or ""), str(ctx.get("ref") or ""))
            if intent == "github_read_file":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_read_file(repo, str(ctx.get("path") or ""), str(ctx.get("ref") or ""))
            if intent == "github_explain_file":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_explain_file(event, repo, str(ctx.get("path") or ""), str(ctx.get("ref") or ""))
            if intent == "github_issues":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_issues(repo, str(ctx.get("state") or "open"), int(ctx.get("limit") or self._max_results_default))
            if intent == "github_issue_view":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_issue_view(repo, int(ctx.get("number") or 0))
            if intent == "github_issue_create":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_create_issue(repo, str(ctx.get("title") or ""), str(ctx.get("body") or ""), ctx.get("labels"))
            if intent == "github_prs":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_prs(repo, str(ctx.get("state") or "open"), int(ctx.get("limit") or self._max_results_default))
            if intent == "github_pr_view":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_pr_view(repo, int(ctx.get("number") or 0))
            if intent == "github_pr_review":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_pr_review(event, repo, int(ctx.get("number") or 0))
            if intent == "github_pr_create":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_create_pr(
                    repo,
                    title=str(ctx.get("title") or ""),
                    body=str(ctx.get("body") or ""),
                    head=str(ctx.get("head") or ""),
                    base=str(ctx.get("base") or ""),
                    draft=bool(ctx.get("draft", False)),
                    cwd=ws,
                )
            if intent == "github_commits":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_commits(repo, str(ctx.get("branch") or ""), int(ctx.get("limit") or 12))
            if intent == "github_branches":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_branches(repo)
            if intent == "github_git_status":
                return self._handle_git_status(ws)
            if intent == "github_git_pull":
                return self._propose_git_sync("github_git_pull", ws, str(ctx.get("remote") or "origin"), str(ctx.get("branch") or ""))
            if intent == "github_git_push":
                return self._propose_git_sync("github_git_push", ws, str(ctx.get("remote") or "origin"), str(ctx.get("branch") or ""))
            if intent == "github_search_issues":
                return self._handle_search_issues(str(ctx.get("query") or ""), str(ctx.get("repo") or ""), int(ctx.get("limit") or 15))
            if intent == "github_activity":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_activity(event, repo)
            if intent == "github_publish_folder":
                return self._propose_publish_folder(
                    ws,
                    repo_name=str(ctx.get("repo_name") or ""),
                    private=bool(ctx.get("private", True)),
                    description=str(ctx.get("description") or ""),
                    commit_message=str(ctx.get("commit_message") or "Initial commit via Sidekick"),
                    branch=str(ctx.get("branch") or "main"),
                )
            if intent == "github_repo_create":
                return self._propose_create_repo(
                    str(ctx.get("repo_name") or ""),
                    private=bool(ctx.get("private", True)),
                    description=str(ctx.get("description") or ""),
                    add_readme=bool(ctx.get("add_readme", False)),
                )
            if intent == "github_repo_clone":
                return self._propose_clone_repo(str(ctx.get("repo") or ""), ws)
            if intent == "github_repo_fork":
                return self._propose_fork_repo(str(ctx.get("repo") or ""))
            if intent == "github_commit_push":
                return self._propose_commit_push(
                    ws,
                    message=str(ctx.get("message") or ""),
                    push=bool(ctx.get("push", False)),
                    remote=str(ctx.get("remote") or "origin"),
                    branch=str(ctx.get("branch") or ""),
                )
            if intent == "github_branch_switch":
                return self._propose_switch_branch(ws, str(ctx.get("branch") or ""), create=bool(ctx.get("create", False)))
            if intent == "github_issue_comment":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_issue_comment(repo, int(ctx.get("number") or 0), str(ctx.get("body") or ""))
            if intent == "github_issue_state":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_issue_state(repo, int(ctx.get("number") or 0), str(ctx.get("state") or "close"))
            if intent == "github_pr_comment":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_pr_comment(repo, int(ctx.get("number") or 0), str(ctx.get("body") or ""))
            if intent == "github_pr_merge":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_pr_merge(
                    repo,
                    int(ctx.get("number") or 0),
                    method=str(ctx.get("method") or "squash"),
                    delete_branch=bool(ctx.get("delete_branch", False)),
                )
            if intent == "github_pr_action":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_pr_action(
                    repo,
                    int(ctx.get("number") or 0),
                    action=str(ctx.get("action") or "approve"),
                    body=str(ctx.get("body") or ""),
                )
            if intent == "github_workflows":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_workflows(repo, int(ctx.get("limit") or 10))
            if intent == "github_releases":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._handle_releases(repo, int(ctx.get("limit") or 10))
            if intent == "github_release_create":
                repo = self._resolve_repo(ctx.get("repo"), ws)
                return self._propose_create_release(
                    repo,
                    tag=str(ctx.get("tag") or ""),
                    title=str(ctx.get("title") or ""),
                    notes=str(ctx.get("notes") or ""),
                    draft=bool(ctx.get("draft", False)),
                )
            if intent == "github_gists":
                return self._handle_gists(int(ctx.get("limit") or 10))
            if intent == "github_create_gist":
                return self._propose_create_gist(
                    str(ctx.get("file_path") or ws),
                    public=bool(ctx.get("public", False)),
                    description=str(ctx.get("description") or ""),
                )
        except (GitHubCLINotInstalledError, GitHubNotAuthenticatedError, GitHubServiceError) as exc:
            self._audit.record(
                action_type=intent,
                target_path="github:cli",
                risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                decision="failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=str(exc),
                agent_id=self.manifest.agent_id,
                trace=[f"GitHubAgent: {type(exc).__name__}"],
                ok=False,
            )

        return AgentResponse(
            message=f"GitHubAgent does not recognize intent `{intent}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"GitHubAgent: Unknown intent {intent}"],
            ok=False,
        )

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Execute a Tier 1 user-confirmed GitHub mutation (create issue/PR, git push/pull)."""
        kind = proposal.kind
        payload = proposal.payload or {}

        try:
            if kind == "github_create_issue":
                res = self._gh.create_issue(
                    str(payload.get("repo") or proposal.target_path),
                    title=str(payload.get("title") or ""),
                    body=str(payload.get("body") or ""),
                    labels=payload.get("labels"),
                )
                self._audit.record(
                    action_type="github_create_issue",
                    target_path=res["repo"],
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"created:{res['url'] or 'ok'}",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Created GitHub issue in `{res['repo']}`: **{res['title']}**\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: issue create ({res['repo']})"],
                    ok=True,
                    metadata={"github_created_issue": res},
                )

            if kind == "github_create_pr":
                res = self._gh.create_pr(
                    str(payload.get("repo") or proposal.target_path),
                    title=str(payload.get("title") or ""),
                    body=str(payload.get("body") or ""),
                    head=str(payload.get("head") or ""),
                    base=str(payload.get("base") or ""),
                    draft=bool(payload.get("draft", False)),
                    cwd=payload.get("cwd"),
                )
                self._audit.record(
                    action_type="github_create_pr",
                    target_path=res["repo"],
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"created:{res['url'] or 'ok'}",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Created Pull Request in `{res['repo']}`: **{res['title']}**\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: pr create ({res['repo']})"],
                    ok=True,
                    metadata={"github_created_pr": res},
                )

            if kind in {"github_git_push", "github_git_pull"}:
                dec = self._policy.evaluate_action(kind, proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    self._audit.record(
                        action_type=kind,
                        target_path=proposal.target_path,
                        risk_tier=dec.tier.value,
                        decision="denied_on_exec",
                        outcome=dec.reason,
                        agent_id=self.manifest.agent_id,
                    )
                    return AgentResponse(
                        message=f"Blocked by PolicyEngine: {dec.reason}",
                        agent_id=self.manifest.agent_id,
                        trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                        ok=False,
                    )
                remote = str(payload.get("remote") or "origin")
                branch = str(payload.get("branch") or "")
                out = (
                    self._gh.git_push(dec.canonical_path, remote=remote, branch=branch)
                    if kind == "github_git_push"
                    else self._gh.git_pull(dec.canonical_path, remote=remote, branch=branch)
                )
                self._audit.record(
                    action_type=kind,
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome="ok",
                    agent_id=self.manifest.agent_id,
                    extra={"remote": remote, "branch": branch},
                )
                verb = "Pushed" if kind == "github_git_push" else "Pulled"
                return AgentResponse(
                    message=f"**{verb} `{dec.canonical_path}`** (`{remote}` {branch or 'current branch'}):\n```text\n{out[:1200]}\n```",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"Git: {kind} OK"],
                    ok=True,
                )

            if kind == "github_publish_folder":
                dec = self._policy.evaluate_action("github_publish_folder", proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    return self._deny_exec(kind, proposal.target_path, dec)
                res = self._gh.publish_folder_to_github(
                    dec.canonical_path,
                    repo_name=str(payload.get("repo_name") or ""),
                    private=bool(payload.get("private", True)),
                    description=str(payload.get("description") or ""),
                    commit_message=str(payload.get("commit_message") or "Initial commit via Sidekick"),
                    branch=str(payload.get("branch") or "main"),
                )
                self._audit.record(
                    action_type="github_publish_folder",
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"{res['mode']}:{res.get('repo_url') or res.get('repo_name')}",
                    agent_id=self.manifest.agent_id,
                )
                vis_txt = f" ({res['visibility']})" if res.get("visibility") else ""
                gi_note = (
                    f"\n• Added `{res['gitignore_added']}` secret/artifact protection rule(s) to `.gitignore`."
                    if res.get("gitignore_added")
                    else ""
                )
                url_line = f"\n• **GitHub URL:** {res['repo_url']}" if res.get("repo_url") else ""
                action_desc = "Created & pushed new GitHub repository" if res["mode"] == "created_and_pushed" else "Committed & pushed folder to GitHub"
                return AgentResponse(
                    message=(
                        f"**{action_desc}{vis_txt}:** `{res['repo_name']}`\n"
                        f"• **Folder:** `{res['folder']}` · **Branch:** `{res['branch']}`"
                        f"{url_line}{gi_note}"
                    ),
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub Publisher: {res['mode']} OK"],
                    ok=True,
                    metadata={"github_published": res},
                )

            if kind == "github_repo_create":
                res = self._gh.create_repo(
                    str(payload.get("repo_name") or proposal.target_path),
                    private=bool(payload.get("private", True)),
                    description=str(payload.get("description") or ""),
                    add_readme=bool(payload.get("add_readme", False)),
                )
                self._audit.record(
                    action_type="github_repo_create",
                    target_path=res["repo_name"],
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=res.get("url") or "created",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Created **{res['visibility']}** GitHub repository `{res['repo_name']}`.\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: repo create ({res['repo_name']})"],
                    ok=True,
                    metadata={"github_created_repo": res},
                )

            if kind == "github_repo_clone":
                dec = self._policy.evaluate_action("github_repo_clone", proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    return self._deny_exec(kind, proposal.target_path, dec)
                res = self._gh.clone_repo(str(payload.get("repo") or ""), dec.canonical_path)
                self._audit.record(
                    action_type="github_repo_clone",
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"cloned:{res['repo']}",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Cloned `{res['repo']}` into `{res['dest_dir']}`.",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: cloned {res['repo']}"],
                    ok=True,
                    metadata={"github_cloned": res, "workspace_path": res["dest_dir"]},
                )

            if kind == "github_repo_fork":
                res = self._gh.fork_repo(str(payload.get("repo") or proposal.target_path))
                self._audit.record(
                    action_type="github_repo_fork",
                    target_path=res["repo"],
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome="forked",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Forked `{res['repo']}` to your GitHub account.\n{res['output']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: forked {res['repo']}"],
                    ok=True,
                )

            if kind == "github_commit_push":
                dec = self._policy.evaluate_action("github_commit_push", proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    return self._deny_exec(kind, proposal.target_path, dec)
                res = self._gh.commit_and_push(
                    dec.canonical_path,
                    message=str(payload.get("message") or ""),
                    push=bool(payload.get("push", False)),
                    remote=str(payload.get("remote") or "origin"),
                    branch=str(payload.get("branch") or ""),
                )
                self._audit.record(
                    action_type="github_commit_push",
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome="committed_pushed" if res["pushed"] else "committed",
                    agent_id=self.manifest.agent_id,
                )
                push_txt = f"\n• **Push:** {res['push_output'][:400]}" if res["pushed"] else ""
                return AgentResponse(
                    message=(
                        f"**Git Commit{' & Push' if res['pushed'] else ''} (`{res['repo_root']}` · `{res['branch']}`):**\n"
                        f"• **Commit:** {res['commit_output'][:400]}{push_txt}"
                    ),
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"Git: commit{'+push' if res['pushed'] else ''} OK"],
                    ok=True,
                )

            if kind == "github_branch_switch":
                dec = self._policy.evaluate_action("github_branch_switch", proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    return self._deny_exec(kind, proposal.target_path, dec)
                res = self._gh.switch_branch(
                    dec.canonical_path,
                    str(payload.get("branch") or ""),
                    create=bool(payload.get("create", False)),
                )
                self._audit.record(
                    action_type="github_branch_switch",
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"branch:{res['branch']}",
                    agent_id=self.manifest.agent_id,
                )
                verb = "Created and switched to" if res["created"] else "Switched to"
                return AgentResponse(
                    message=f"{verb} branch `{res['branch']}` in `{res['repo_root']}`.",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"Git: checkout {res['branch']}"],
                    ok=True,
                )

            if kind == "github_issue_comment":
                res = self._gh.comment_issue(
                    str(payload.get("repo") or proposal.target_path),
                    int(payload.get("number") or 0),
                    str(payload.get("body") or ""),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}#{res['number']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome="commented",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Commented on issue `#{res['number']}` in `{res['repo']}`.\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: issue comment #{res['number']}"],
                    ok=True,
                )

            if kind == "github_issue_state":
                res = self._gh.set_issue_state(
                    str(payload.get("repo") or proposal.target_path),
                    int(payload.get("number") or 0),
                    str(payload.get("state") or "close"),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}#{res['number']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=res["action"],
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Issue `#{res['number']}` in `{res['repo']}` updated (`{res['action']}`).",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: issue {res['action']} #{res['number']}"],
                    ok=True,
                )

            if kind == "github_pr_comment":
                res = self._gh.comment_pr(
                    str(payload.get("repo") or proposal.target_path),
                    int(payload.get("number") or 0),
                    str(payload.get("body") or ""),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}#{res['number']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome="commented",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Commented on PR `#{res['number']}` in `{res['repo']}`.\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: pr comment #{res['number']}"],
                    ok=True,
                )

            if kind == "github_pr_merge":
                res = self._gh.merge_pr(
                    str(payload.get("repo") or proposal.target_path),
                    int(payload.get("number") or 0),
                    method=str(payload.get("method") or "squash"),
                    delete_branch=bool(payload.get("delete_branch", False)),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}#{res['number']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=f"merged:{res['method']}",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Merged PR `#{res['number']}` in `{res['repo']}` using `{res['method']}`.",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: pr merge #{res['number']}"],
                    ok=True,
                )

            if kind == "github_pr_action":
                res = self._gh.review_pr_action(
                    str(payload.get("repo") or proposal.target_path),
                    int(payload.get("number") or 0),
                    action=str(payload.get("action") or "approve"),
                    body=str(payload.get("body") or ""),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}#{res['number']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=res["action"],
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"PR `#{res['number']}` in `{res['repo']}` updated (`{res['action']}`).",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: pr {res['action']} #{res['number']}"],
                    ok=True,
                )

            if kind == "github_release_create":
                res = self._gh.create_release(
                    str(payload.get("repo") or proposal.target_path),
                    tag=str(payload.get("tag") or ""),
                    title=str(payload.get("title") or ""),
                    notes=str(payload.get("notes") or ""),
                    draft=bool(payload.get("draft", False)),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=f"{res['repo']}@{res['tag']}",
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=res.get("url") or "created",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Created release `{res['tag']}` in `{res['repo']}`.\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", f"GitHub CLI: release create {res['tag']}"],
                    ok=True,
                )

            if kind == "github_create_gist":
                dec = self._policy.evaluate_action("github_create_gist", proposal.target_path)
                if not dec.allowed or not dec.canonical_path:
                    return self._deny_exec(kind, proposal.target_path, dec)
                res = self._gh.create_gist(
                    dec.canonical_path,
                    public=bool(payload.get("public", False)),
                    description=str(payload.get("description") or ""),
                )
                self._audit.record(
                    action_type=kind,
                    target_path=dec.canonical_path,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                    decision="approved",
                    outcome=res.get("url") or "created",
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Published GitHub Gist from `{res['file']}`.\n{res['url']}",
                    agent_id=self.manifest.agent_id,
                    trace=["Supervisor: Approved", "GitHub CLI: gist create"],
                    ok=True,
                )
        except GitHubServiceError as exc:
            self._audit.record(
                action_type=kind,
                target_path=proposal.target_path,
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED.value,
                decision="approved_failed",
                outcome=type(exc).__name__,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Action `{kind}` failed: {exc}",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHubAgent: {kind} failed"],
                ok=False,
            )

        return AgentResponse(
            message=f"Unsupported confirmed proposal kind `{kind}`.",
            agent_id=self.manifest.agent_id,
            ok=False,
        )

    # --- Handlers ---

    def _handle_status(self) -> AgentResponse:
        st = self._gh.get_status()
        if not st.cli_installed:
            return AgentResponse(
                message=f"**GitHub CLI Status:** Not installed.\n{st.error}",
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: gh CLI not detected"],
                ok=False,
                metadata={"github_status": st.model_dump()},
            )
        if not st.authenticated:
            return AgentResponse(
                message=(
                    f"**GitHub CLI Detected:** `{st.gh_version}`\n"
                    f"**Authentication:** Not signed in or token expired.\n{st.error}"
                ),
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: gh auth status failed"],
                ok=False,
                metadata={"github_status": st.model_dump()},
            )
        repo_counts = ""
        if st.public_repos is not None or st.private_repos is not None:
            repo_counts = f" · **Repos:** `{st.public_repos or 0}` public / `{st.private_repos or 0}` private"
        scopes_txt = ", ".join(f"`{s}`" for s in st.scopes) or "default"
        msg = (
            f"**GitHub Connected:** `{st.account}`" + (f" ({st.name})" if st.name else "") + f" on `{st.host}`\n"
            f"• **CLI:** `{st.gh_version}` · **Protocol:** `{st.protocol or 'https'}`{repo_counts}\n"
            f"• **Scopes:** {scopes_txt}\n"
            "• Click **Dashboard**, **Repos**, **Issues**, or **PRs** in the GitHub bar, or type `/gh repos`."
        )
        self._audit.record(
            action_type="github_status",
            target_path=f"github:{st.account}",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="authenticated",
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: {st.gh_version}", f"GitHub Auth: {st.account} OK"],
            ok=True,
            metadata={"github_status": st.model_dump()},
        )

    def _handle_dashboard(self, selected_repo: str) -> AgentResponse:
        snap = self._gh.get_dashboard_snapshot(selected_repo=selected_repo or self._active_repo)
        st = snap["status"]
        if not st.get("authenticated"):
            return AgentResponse(
                message=f"**GitHub Dashboard Unavailable:** {st.get('error') or 'Run `gh auth login` first.'}",
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: Dashboard auth check failed"],
                ok=False,
                metadata={"github_dashboard": snap, "github_status": st},
            )
        active = snap["active_repo"]
        if active:
            self._active_repo = active
        msg = (
            f"**GitHub Dashboard (`{st.get('account')}`):** Loaded `{len(snap['repos'])}` repositories"
            + (
                f", `{len(snap['issues'])}` open issue(s) and `{len(snap['prs'])}` open PR(s) for `{active}`."
                if active
                else "."
            )
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Dashboard snapshot ({len(snap['repos'])} repos)"],
            ok=True,
            metadata={
                "github_status": st,
                "github_dashboard": snap,
                "github_repos": snap["repos"],
            },
        )

    def _handle_repos(self, *, limit: int, visibility: str | None) -> AgentResponse:
        repos = self._gh.list_repos(limit=limit, visibility=visibility)
        if repos and not self._active_repo:
            self._active_repo = repos[0].full_name
        self._audit.record(
            action_type="github_repos",
            target_path="github:repos",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{len(repos)}_repos",
            agent_id=self.manifest.agent_id,
        )
        if not repos:
            return AgentResponse(
                message="No accessible GitHub repositories found.",
                agent_id=self.manifest.agent_id,
                trace=["GitHub CLI: 0 repos"],
                ok=True,
                metadata={"github_repos": []},
            )
        lines = [f"**Your GitHub Repositories ({len(repos)} shown):**"]
        for r in repos[:10]:
            vis = "private" if r.is_private else "public"
            lang = f" · `{r.language}`" if r.language else ""
            lines.append(f"• `{r.full_name}` *({vis})*{lang}" + (f" — {r.description[:80]}" if r.description else ""))
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(repos)} repository(ies)"],
            ok=True,
            metadata={"github_repos": [r.model_dump() for r in repos]},
        )

    def _handle_search_repos(self, query: str, limit: int) -> AgentResponse:
        repos = self._gh.search_repos(query, limit=limit)
        if not repos:
            return AgentResponse(
                message=f"No GitHub repositories matched `{query}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: search repos '{query}' -> 0"],
                ok=True,
                metadata={"github_repos": [], "github_query": query},
            )
        lines = [f"**GitHub Repository Search (`{query}` · {len(repos)} shown):**"]
        for r in repos[:8]:
            lines.append(f"• `{r.full_name}` ★{r.stars}" + (f" — {r.description[:80]}" if r.description else ""))
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Found {len(repos)} repo(s) for '{query}'"],
            ok=True,
            metadata={"github_repos": [r.model_dump() for r in repos], "github_query": query},
        )

    def _handle_browse_files(self, repo: str, path: str, ref: str) -> AgentResponse:
        entries = self._gh.browse_files(repo, path=path, ref=ref)
        loc = f"{repo}/{path}" if path else repo
        lines = [f"**Repository Files (`{loc}` · {len(entries)} entries):**"]
        for e in entries[:25]:
            icon = "[DIR]" if e.entry_type == "dir" else "[FILE]"
            lines.append(f"• `{icon}` `{e.path}`" + (f" ({e.size} B)" if e.entry_type != "dir" else ""))
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub API: Browsed {loc} ({len(entries)} items)"],
            ok=True,
            metadata={
                "github_files": {
                    "repo": repo,
                    "path": path,
                    "entries": [e.model_dump() for e in entries],
                }
            },
        )

    def _handle_read_file(self, repo: str, path: str, ref: str) -> AgentResponse:
        fc = self._gh.read_file(repo, path, ref=ref)
        preview = fc.content[:1400] + ("\n... [truncated]" if len(fc.content) > 1400 or fc.truncated else "")
        return AgentResponse(
            message=f"**`{fc.repo}/{fc.path}`** ({fc.size} bytes):\n```\n{preview}\n```",
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub API: Read {fc.repo}/{fc.path}"],
            ok=True,
            metadata={"github_file": fc.model_dump()},
        )

    def _handle_explain_file(self, event: AgentEvent, repo: str, path: str, ref: str) -> AgentResponse:
        fc = self._gh.read_file(repo, path, ref=ref)
        if fc.is_binary:
            return AgentResponse(
                message=f"`{fc.repo}/{fc.path}` is a binary file and cannot be explained as source code.",
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: Binary file skipped"],
                ok=False,
            )
        model_used = "local-rules"
        is_local = True
        routing_reason = "github_code_preview"
        redactions = 0
        explanation = f"Loaded `{fc.path}` ({fc.size} bytes, {len(fc.content.splitlines())} lines). Connect ModelRouter for AI explanation."

        if self._model_router is not None:
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="code",
                    prompt=(
                        f"Explain this source file `{fc.path}` from GitHub repository `{fc.repo}` concisely:\n"
                        "1) Purpose & architecture\n2) Key functions/classes\n3) Notable issues or improvements\n\n"
                        f"```\n{fc.content[:6000]}\n```"
                    ),
                    mode=event.mode,
                    system_hint="You are Sidekick's Code Explainer. Be accurate, technical, and concise.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                explanation = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied

        return AgentResponse(
            message=f"**Code Explanation (`{fc.repo}/{fc.path}`):**\n\n{explanation}",
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub API: Read {fc.path}", f"ModelRouter (code): {model_used} ({routing_reason})"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={"github_file": fc.model_dump()},
        )

    def _handle_issues(self, repo: str, state: str, limit: int) -> AgentResponse:
        issues = self._gh.list_issues(repo, state=state, limit=limit)
        if not issues:
            return AgentResponse(
                message=f"No `{state}` issues found in `{repo}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: 0 {state} issues in {repo}"],
                ok=True,
                metadata={"github_issues": {"repo": repo, "state": state, "items": []}},
            )
        lines = [f"**Issues in `{repo}` (`{state}` · {len(issues)} shown):**"]
        for i in issues[:10]:
            lbls = f" `{'` `'.join(i.labels[:3])}`" if i.labels else ""
            lines.append(f"• `#{i.number}` **{i.title}** *(by {i.author or 'unknown'})*{lbls}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(issues)} issue(s) in {repo}"],
            ok=True,
            metadata={"github_issues": {"repo": repo, "state": state, "items": [i.model_dump() for i in issues]}},
        )

    def _handle_issue_view(self, repo: str, number: int) -> AgentResponse:
        d = self._gh.view_issue(repo, number)
        body_txt = (d.body or "(No description)").strip()[:1500]
        msg = (
            f"**Issue `#{d.number}` ({d.state}) — {d.title}**\n"
            f"• **Repo:** `{d.repo}` · **Author:** `{d.author}` · **Comments:** `{d.comments_count}`\n"
            + (f"• **Labels:** `{', '.join(d.labels)}`\n" if d.labels else "")
            + f"\n{body_txt}"
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Viewed issue #{d.number} in {repo}"],
            ok=True,
            metadata={"github_issue_detail": d.model_dump()},
        )

    def _propose_create_issue(
        self, repo: str, title: str, body: str, labels: list[str] | None
    ) -> AgentResponse:
        clean_title = title.strip()
        if not clean_title:
            return AgentResponse(
                message="Specify an issue title, e.g. `/gh create-issue owner/repo Fix login bug | Steps to reproduce...`.",
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: Missing issue title"],
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_create_issue",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Create GitHub issue in `{repo}`: \"{clean_title}\""
            + (f" — {body[:100]}" if body.strip() else ""),
            app_target="gh",
            payload={"repo": repo, "title": clean_title, "body": body.strip(), "labels": list(labels or [])},
        )
        return AgentResponse(
            message=f"Ready to create GitHub issue in `{repo}`. Confirm below before sending to GitHub.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_create_issue -> {repo})"],
            proposal=proposal,
            ok=True,
        )

    def _handle_prs(self, repo: str, state: str, limit: int) -> AgentResponse:
        prs = self._gh.list_prs(repo, state=state, limit=limit)
        if not prs:
            return AgentResponse(
                message=f"No `{state}` pull requests found in `{repo}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: 0 {state} PRs in {repo}"],
                ok=True,
                metadata={"github_prs": {"repo": repo, "state": state, "items": []}},
            )
        lines = [f"**Pull Requests in `{repo}` (`{state}` · {len(prs)} shown):**"]
        for p in prs[:10]:
            draft_tag = " `[DRAFT]`" if p.is_draft else ""
            lines.append(
                f"• `#{p.number}` **{p.title}**{draft_tag} (`{p.head_branch}` → `{p.base_branch}` · `+{p.additions}/-{p.deletions}`)"
            )
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(prs)} PR(s) in {repo}"],
            ok=True,
            metadata={"github_prs": {"repo": repo, "state": state, "items": [p.model_dump() for p in prs]}},
        )

    def _handle_pr_view(self, repo: str, number: int) -> AgentResponse:
        pr = self._gh.view_pr(repo, number, include_diff=True)
        diff_prev = pr.diff_text[:1200] + ("\n... [diff truncated]" if len(pr.diff_text) > 1200 or pr.diff_truncated else "")
        msg = (
            f"**PR `#{pr.number}` ({pr.state}) — {pr.title}**\n"
            f"• **Repo:** `{pr.repo}` · **Branches:** `{pr.head_branch}` → `{pr.base_branch}` · **Changes:** `+{pr.additions}/-{pr.deletions}` across `{pr.changed_files}` file(s)\n"
            + (f"\n{pr.body[:600]}\n" if pr.body.strip() else "")
            + (f"\n```diff\n{diff_prev}\n```" if diff_prev else "")
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Inspected PR #{pr.number} in {repo}"],
            ok=True,
            metadata={"github_pr_detail": pr.model_dump()},
        )

    def _handle_pr_review(self, event: AgentEvent, repo: str, number: int) -> AgentResponse:
        pr = self._gh.view_pr(repo, number, include_diff=True)
        model_used = "local-rules"
        is_local = True
        routing_reason = "github_pr_stats_fallback"
        redactions = 0
        review_text = (
            f"PR `#{pr.number}` modifies `{pr.changed_files}` file(s) (`+{pr.additions}/-{pr.deletions}`). "
            "Enable ModelRouter for automated diff review."
        )

        if self._model_router is not None:
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="code",
                    prompt=(
                        f"Review Pull Request #{pr.number} (`{pr.title}`) in `{pr.repo}` ({pr.head_branch} -> {pr.base_branch}).\n"
                        "Provide:\n1) High-level summary\n2) Potential bugs, regressions, or security risks\n3) Concrete improvement suggestions\n\n"
                        f"Description:\n{pr.body[:1000]}\n\nDiff:\n```diff\n{pr.diff_text[:7000]}\n```"
                    ),
                    mode=event.mode,
                    system_hint="You are Sidekick's Code Reviewer. Ground every remark strictly in the diff.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                review_text = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied

        return AgentResponse(
            message=f"**AI PR Review (`{pr.repo}#{pr.number}` — {pr.title}):**\n\n{review_text}",
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Fetched PR #{pr.number} diff", f"ModelRouter (code): {model_used} ({routing_reason})"],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={"github_pr_detail": pr.model_dump()},
        )

    def _propose_create_pr(
        self,
        repo: str,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool,
        cwd: str,
    ) -> AgentResponse:
        clean_title = title.strip()
        if not clean_title:
            return AgentResponse(
                message="Specify a PR title, e.g. `/gh create-pr owner/repo Add feature | Details --head feat --base main`.",
                agent_id=self.manifest.agent_id,
                trace=["GitHubAgent: Missing PR title"],
                ok=False,
            )
        branch_desc = f" ({head or 'current branch'} → {base or 'default'})"
        proposal = ActionProposal(
            kind="github_create_pr",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Create {'Draft ' if draft else ''}Pull Request in `{repo}`{branch_desc}: \"{clean_title}\"",
            app_target="gh",
            payload={
                "repo": repo,
                "title": clean_title,
                "body": body.strip(),
                "head": head.strip(),
                "base": base.strip(),
                "draft": draft,
                "cwd": cwd,
            },
        )
        return AgentResponse(
            message=f"Ready to create Pull Request in `{repo}`{branch_desc}. Confirm below to publish.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_create_pr -> {repo})"],
            proposal=proposal,
            ok=True,
        )

    def _handle_commits(self, repo: str, branch: str, limit: int) -> AgentResponse:
        commits = self._gh.list_commits(repo, branch=branch, limit=limit)
        br_lbl = f" on `{branch}`" if branch else ""
        lines = [f"**Recent Commits (`{repo}`{br_lbl} · {len(commits)} shown):**"]
        for c in commits:
            lines.append(f"• `{c.short_sha}` {c.message} — *{c.author}* ({c.date[:10]})")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub API: Listed {len(commits)} commit(s) for {repo}"],
            ok=True,
            metadata={"github_commits": [c.model_dump() for c in commits]},
        )

    def _handle_branches(self, repo: str) -> AgentResponse:
        branches = self._gh.list_branches(repo)
        lines = [f"**Branches (`{repo}` · {len(branches)} shown):**"]
        for b in branches:
            prot = " `[protected]`" if b.protected else ""
            lines.append(f"• `{b.name}` ({b.sha}){prot}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub API: Listed {len(branches)} branch(es) for {repo}"],
            ok=True,
            metadata={"github_branches": [b.model_dump() for b in branches]},
        )

    def _handle_git_status(self, ws: str) -> AgentResponse:
        dec = self._policy.evaluate_action("git_status", ws)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        info = self._gh.get_local_git_status(dec.canonical_path)
        if info.get("github_repo"):
            self._active_repo = str(info["github_repo"])
        st_block = "\n".join(info["status_lines"][:20]) or "(working tree clean)"
        msg = (
            f"**Local Git Status (`{info['repo_root']}`):**\n"
            f"• **Branch:** `{info['branch']}`"
            + (f" · **GitHub Repo:** `{info['github_repo']}`" if info.get("github_repo") else "")
            + f"\n```text\n{st_block}\n```"
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[f"Git: Local status OK ({info['branch']})"],
            ok=True,
            metadata={"github_git_status": info},
        )

    def _propose_git_sync(self, kind: str, ws: str, remote: str, branch: str) -> AgentResponse:
        dec = self._policy.evaluate_action(kind, ws)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        info = self._gh.get_local_git_status(dec.canonical_path)
        eff_branch = branch.strip() or str(info["branch"])
        verb = "Push commits from" if kind == "github_git_push" else "Pull updates into"
        proposal = ActionProposal(
            kind=kind,  # type: ignore[arg-type]
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=info["repo_root"],
            summary=f"{verb} `{info['repo_root']}` (`{remote}` / `{eff_branch}`)",
            app_target="git",
            payload={"remote": remote, "branch": eff_branch},
        )
        return AgentResponse(
            message=f"Confirm below to run `{ 'git push' if kind == 'github_git_push' else 'git pull' } {remote} {eff_branch}` in `{info['repo_root']}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required ({kind})"],
            proposal=proposal,
            ok=True,
        )

    def _handle_search_issues(self, query: str, repo: str, limit: int) -> AgentResponse:
        hits = self._gh.search_issues_and_discussions(query, repo=repo, limit=limit)
        if not hits:
            return AgentResponse(
                message=f"No GitHub issues or discussions matched `{query}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: 0 search hits for '{query}'"],
                ok=True,
                metadata={"github_search_hits": []},
            )
        lines = [f"**GitHub Issues & Discussions Search (`{query}` · {len(hits)} shown):**"]
        for h in hits[:12]:
            lines.append(f"• `[{h.kind.upper()}]` `{h.repo}#{h.number}` **{h.title}** *({h.state} · {h.author})*")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Found {len(hits)} issue/discussion hit(s)"],
            ok=True,
            metadata={"github_search_hits": [h.model_dump() for h in hits]},
        )

    def _handle_activity(self, event: AgentEvent, repo: str) -> AgentResponse:
        act = self._gh.get_repo_activity(repo)
        commits = act["commits"]
        issues = act["issues"]
        prs = act["prs"]
        branches = act["branches"]

        model_used = "local-rules"
        is_local = True
        routing_reason = "github_activity_digest"
        redactions = 0

        summary_bits = [
            f"Repository: {repo}",
            f"Branches ({len(branches)}): {', '.join(b.name for b in branches[:8])}",
            "Recent commits:\n" + ("\n".join(f"- {c.short_sha} ({c.author}, {c.date[:10]}): {c.message}" for c in commits) or "(none)"),
            "Recent issues:\n" + ("\n".join(f"- #{i.number} [{i.state}] {i.title}" for i in issues) or "(none)"),
            "Recent PRs:\n" + ("\n".join(f"- #{p.number} [{p.state}] {p.title} ({p.head_branch}->{p.base_branch})" for p in prs) or "(none)"),
        ]
        raw_ctx = "\n\n".join(summary_bits)

        summary_text = ""
        if self._model_router is not None:
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=(
                        f"Summarize recent GitHub activity for `{repo}` in 3-5 crisp bullet points "
                        f"(development momentum, open PRs/issues, and active branches):\n\n{raw_ctx}"
                    ),
                    mode=event.mode,
                    system_hint="You are Sidekick's GitHub Activity Summarizer. Be factual and concise.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                summary_text = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied

        if not summary_text:
            summary_text = (
                f"• **Commits:** `{len(commits)}` recent" + (f" (latest: `{commits[0].short_sha}` {commits[0].message})" if commits else "") + "\n"
                f"• **Issues:** `{len(issues)}` recent · **PRs:** `{len(prs)}` recent · **Branches:** `{len(branches)}`"
            )

        return AgentResponse(
            message=f"**Repository Activity Summary (`{repo}`):**\n\n{summary_text}",
            agent_id=self.manifest.agent_id,
            trace=[
                f"GitHub CLI: Collected commits/issues/PRs for {repo}",
                f"ModelRouter (digest): {model_used} ({routing_reason})",
            ],
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "github_activity": {
                    "repo": repo,
                    "commit_count": len(commits),
                    "issue_count": len(issues),
                    "pr_count": len(prs),
                    "branch_count": len(branches),
                }
            },
        )

    def _deny_exec(self, kind: str, target: str, dec: Any) -> AgentResponse:
        self._audit.record(
            action_type=kind,
            target_path=target,
            risk_tier=dec.tier.value,
            decision="denied_on_exec",
            outcome=dec.reason,
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=f"Blocked by PolicyEngine: {dec.reason}",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: DENIED ({dec.reason})"],
            ok=False,
        )

    def _propose_publish_folder(
        self,
        folder_dir: str,
        *,
        repo_name: str,
        private: bool,
        description: str,
        commit_message: str,
        branch: str,
    ) -> AgentResponse:
        dec = self._policy.evaluate_action("github_publish_folder", folder_dir)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        scan = self._gh.inspect_folder_for_publish(dec.canonical_path)
        eff_name = self._gh.sanitize_repo_name(repo_name or scan["suggested_repo_name"])
        vis_label = "PRIVATE" if private else "PUBLIC"

        notes: list[str] = []
        if scan["sensitive_files"]:
            notes.append(f"Auto-excluded secrets: {', '.join(scan['sensitive_files'][:4])}")
        if scan["excluded_dirs"]:
            notes.append(f"Auto-excluded dirs: {', '.join(scan['excluded_dirs'][:4])}")
        if scan["large_files"]:
            notes.append(f"WARNING >50 MB files: {', '.join(scan['large_files'][:3])}")

        if scan["existing_remote"]:
            target_desc = f"existing remote `{scan['existing_github_repo'] or scan['existing_remote']}` (`{scan['current_branch']}`)"
            summary = f"Stage, commit & push `{scan['folder']}` → {target_desc} ({scan['publishable_files']} file(s))"
        else:
            target_desc = f"NEW {vis_label} GitHub repo `{eff_name}`"
            summary = (
                f"Initialize Git + safe `.gitignore`, commit & publish `{scan['folder']}` → {target_desc} "
                f"({scan['publishable_files']} file(s))"
            )
        if notes:
            summary += " | " + " · ".join(notes)

        proposal = ActionProposal(
            kind="github_publish_folder",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=scan["folder"],
            summary=summary,
            app_target="gh",
            payload={
                "repo_name": eff_name,
                "private": private,
                "description": description.strip(),
                "commit_message": commit_message.strip() or "Initial commit via Sidekick",
                "branch": branch.strip() or scan["current_branch"],
            },
        )
        msg_lines = [
            f"**Ready to publish folder to GitHub:** `{scan['folder']}` → {target_desc}",
            f"• **Files scanned:** `{scan['publishable_files']}` publishable file(s)",
        ]
        if scan["sensitive_files"]:
            msg_lines.append(
                f"• **Secret protection:** `{', '.join(scan['sensitive_files'][:6])}` will be auto-ignored via `.gitignore`."
            )
        if scan["excluded_dirs"]:
            msg_lines.append(
                f"• **Artifact exclusion:** `{', '.join(scan['excluded_dirs'][:6])}` will be ignored via `.gitignore`."
            )
        if scan["large_files"]:
            msg_lines.append(
                f"• **Large-file warning (>50 MB):** `{', '.join(scan['large_files'])}` — GitHub blocks files over 100 MB."
            )
        msg_lines.append("• Click **Approve** below to run everything automatically in one step.")
        return AgentResponse(
            message="\n".join(msg_lines),
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_publish_folder -> {eff_name})"],
            proposal=proposal,
            ok=True,
            metadata={"github_publish_scan": scan},
        )

    def _propose_create_repo(
        self, repo_name: str, *, private: bool, description: str, add_readme: bool
    ) -> AgentResponse:
        if not repo_name.strip():
            return AgentResponse(
                message="Specify a repository name, e.g. `/gh create-repo my-project --private`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        clean_name = self._gh.sanitize_repo_name(repo_name)
        vis = "PRIVATE" if private else "PUBLIC"
        proposal = ActionProposal(
            kind="github_repo_create",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=clean_name,
            summary=f"Create {vis} GitHub repository `{clean_name}`" + (f" — {description[:80]}" if description else ""),
            app_target="gh",
            payload={"repo_name": clean_name, "private": private, "description": description.strip(), "add_readme": add_readme},
        )
        return AgentResponse(
            message=f"Confirm below to create **{vis}** GitHub repository `{clean_name}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_repo_create -> {clean_name})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_clone_repo(self, repo: str, dest_dir: str) -> AgentResponse:
        clean_repo = self._gh.validate_repo(repo)
        dec = self._policy.evaluate_action("github_repo_clone", dest_dir)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_repo_clone",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=dec.canonical_path,
            summary=f"Clone `{clean_repo}` into `{dec.canonical_path}`",
            app_target="gh",
            payload={"repo": clean_repo},
        )
        return AgentResponse(
            message=f"Confirm below to clone `{clean_repo}` into `{dec.canonical_path}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_repo_clone -> {clean_repo})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_fork_repo(self, repo: str) -> AgentResponse:
        clean_repo = self._gh.validate_repo(repo)
        proposal = ActionProposal(
            kind="github_repo_fork",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=clean_repo,
            summary=f"Fork GitHub repository `{clean_repo}` to your account",
            app_target="gh",
            payload={"repo": clean_repo},
        )
        return AgentResponse(
            message=f"Confirm below to fork `{clean_repo}` to your GitHub account.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_repo_fork -> {clean_repo})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_commit_push(
        self, ws: str, *, message: str, push: bool, remote: str, branch: str
    ) -> AgentResponse:
        if not message.strip():
            return AgentResponse(
                message="Specify a commit message, e.g. `/gh commit Fix auth bug --push`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        dec = self._policy.evaluate_action("github_commit_push", ws)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        info = self._gh.get_local_git_status(dec.canonical_path)
        eff_branch = branch.strip() or str(info["branch"])
        verb = "Stage, commit & push" if push else "Stage & commit"
        proposal = ActionProposal(
            kind="github_commit_push",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=info["repo_root"],
            summary=f"{verb} in `{info['repo_root']}` (`{eff_branch}`): \"{message.strip()[:80]}\"",
            app_target="git",
            payload={"message": message.strip(), "push": push, "remote": remote, "branch": eff_branch},
        )
        return AgentResponse(
            message=f"Confirm below to {verb.lower()} changes in `{info['repo_root']}` (`{eff_branch}`).",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_commit_push)"],
            proposal=proposal,
            ok=True,
        )

    def _propose_switch_branch(self, ws: str, branch: str, *, create: bool) -> AgentResponse:
        clean_br = self._gh.validate_ref(branch)
        if not clean_br:
            return AgentResponse(
                message="Specify a branch name, e.g. `/gh checkout feat/ui --new`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        dec = self._policy.evaluate_action("github_branch_switch", ws)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        info = self._gh.get_local_git_status(dec.canonical_path)
        verb = "Create & switch to branch" if create else "Switch to branch"
        proposal = ActionProposal(
            kind="github_branch_switch",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=info["repo_root"],
            summary=f"{verb} `{clean_br}` in `{info['repo_root']}`",
            app_target="git",
            payload={"branch": clean_br, "create": create},
        )
        return AgentResponse(
            message=f"Confirm below to {verb.lower()} `{clean_br}` in `{info['repo_root']}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_branch_switch)"],
            proposal=proposal,
            ok=True,
        )

    def _propose_issue_comment(self, repo: str, number: int, body: str) -> AgentResponse:
        if number <= 0 or not body.strip():
            return AgentResponse(
                message="Specify an issue number and comment text, e.g. `/gh comment-issue 7 owner/repo Fixed in main`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_issue_comment",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Comment on issue `#{number}` in `{repo}`: \"{body.strip()[:80]}\"",
            app_target="gh",
            payload={"repo": repo, "number": number, "body": body.strip()},
        )
        return AgentResponse(
            message=f"Confirm below to post a comment on issue `#{number}` in `{repo}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_issue_comment -> {repo}#{number})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_issue_state(self, repo: str, number: int, state: str) -> AgentResponse:
        action = state.strip().lower()
        if number <= 0 or action not in {"close", "reopen"}:
            return AgentResponse(
                message="Specify an issue number, e.g. `/gh close-issue 7 owner/repo`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_issue_state",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"{action.title()} issue `#{number}` in `{repo}`",
            app_target="gh",
            payload={"repo": repo, "number": number, "state": action},
        )
        return AgentResponse(
            message=f"Confirm below to **{action}** issue `#{number}` in `{repo}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_issue_state -> {repo}#{number})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_pr_comment(self, repo: str, number: int, body: str) -> AgentResponse:
        if number <= 0 or not body.strip():
            return AgentResponse(
                message="Specify a PR number and comment, e.g. `/gh comment-pr 12 owner/repo Looks great!`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_pr_comment",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Comment on PR `#{number}` in `{repo}`: \"{body.strip()[:80]}\"",
            app_target="gh",
            payload={"repo": repo, "number": number, "body": body.strip()},
        )
        return AgentResponse(
            message=f"Confirm below to post a comment on PR `#{number}` in `{repo}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_pr_comment -> {repo}#{number})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_pr_merge(
        self, repo: str, number: int, *, method: str, delete_branch: bool
    ) -> AgentResponse:
        if number <= 0:
            return AgentResponse(
                message="Specify a PR number, e.g. `/gh merge-pr 12 owner/repo --squash`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        eff = method.lower() if method.lower() in {"squash", "merge", "rebase"} else "squash"
        proposal = ActionProposal(
            kind="github_pr_merge",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Merge PR `#{number}` in `{repo}` (`--{eff}`" + (", delete branch" if delete_branch else "") + ")",
            app_target="gh",
            payload={"repo": repo, "number": number, "method": eff, "delete_branch": delete_branch},
        )
        return AgentResponse(
            message=f"Confirm below to merge PR `#{number}` in `{repo}` via `{eff}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_pr_merge -> {repo}#{number})"],
            proposal=proposal,
            ok=True,
        )

    def _propose_pr_action(self, repo: str, number: int, *, action: str, body: str) -> AgentResponse:
        eff = action.strip().lower()
        if number <= 0 or eff not in {"approve", "close"}:
            return AgentResponse(
                message="Specify a PR number, e.g. `/gh approve-pr 12 owner/repo`.",
                agent_id=self.manifest.agent_id,
                ok=False,
            )
        proposal = ActionProposal(
            kind="github_pr_action",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"{eff.title()} PR `#{number}` in `{repo}`",
            app_target="gh",
            payload={"repo": repo, "number": number, "action": eff, "body": body.strip()},
        )
        return AgentResponse(
            message=f"Confirm below to **{eff}** PR `#{number}` in `{repo}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_pr_action -> {repo}#{number})"],
            proposal=proposal,
            ok=True,
        )

    def _handle_workflows(self, repo: str, limit: int) -> AgentResponse:
        runs = self._gh.list_workflow_runs(repo, limit=limit)
        if not runs:
            return AgentResponse(
                message=f"No GitHub Actions workflow runs found in `{repo}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: 0 workflow runs in {repo}"],
                ok=True,
                metadata={"github_workflows": []},
            )
        lines = [f"**GitHub Actions Workflow Runs (`{repo}` · {len(runs)} shown):**"]
        for r in runs:
            badge = (r.conclusion or r.status or "unknown").upper()
            lines.append(f"• `[{badge}]` **{r.workflow_name or r.title}** on `{r.branch}` — {r.title} ({r.created_at[:10]})")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(runs)} workflow run(s) for {repo}"],
            ok=True,
            metadata={"github_workflows": [r.model_dump() for r in runs]},
        )

    def _handle_releases(self, repo: str, limit: int) -> AgentResponse:
        rels = self._gh.list_releases(repo, limit=limit)
        if not rels:
            return AgentResponse(
                message=f"No GitHub releases found in `{repo}`.",
                agent_id=self.manifest.agent_id,
                trace=[f"GitHub CLI: 0 releases in {repo}"],
                ok=True,
                metadata={"github_releases": []},
            )
        lines = [f"**Releases (`{repo}` · {len(rels)} shown):**"]
        for r in rels:
            flags = " `[DRAFT]`" if r.is_draft else (" `[PRE]`" if r.is_prerelease else "")
            lines.append(f"• `{r.tag}` **{r.name or r.tag}**{flags} ({r.published_at[:10]})")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(rels)} release(s) for {repo}"],
            ok=True,
            metadata={"github_releases": [r.model_dump() for r in rels]},
        )

    def _propose_create_release(
        self, repo: str, *, tag: str, title: str, notes: str, draft: bool
    ) -> AgentResponse:
        clean_tag = self._gh.validate_tag(tag)
        proposal = ActionProposal(
            kind="github_release_create",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=repo,
            summary=f"Create {'Draft ' if draft else ''}GitHub Release `{clean_tag}` in `{repo}`",
            app_target="gh",
            payload={"repo": repo, "tag": clean_tag, "title": title.strip(), "notes": notes.strip(), "draft": draft},
        )
        return AgentResponse(
            message=f"Confirm below to publish release `{clean_tag}` in `{repo}`.",
            agent_id=self.manifest.agent_id,
            trace=[f"PolicyEngine: Tier 1 Approval Required (github_release_create -> {repo}@{clean_tag})"],
            proposal=proposal,
            ok=True,
        )

    def _handle_gists(self, limit: int) -> AgentResponse:
        gists = self._gh.list_gists(limit=limit)
        if not gists:
            return AgentResponse(
                message="No GitHub Gists found on your account.",
                agent_id=self.manifest.agent_id,
                trace=["GitHub CLI: 0 gists"],
                ok=True,
                metadata={"github_gists": []},
            )
        lines = [f"**Your GitHub Gists ({len(gists)} shown):**"]
        for g in gists:
            lines.append(f"• `{g.gist_id[:10]}` **{g.description or '(no description)'}** *({g.visibility} · {g.files_info})*")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"GitHub CLI: Listed {len(gists)} gist(s)"],
            ok=True,
            metadata={"github_gists": [g.model_dump() for g in gists]},
        )

    def _propose_create_gist(self, file_path: str, *, public: bool, description: str) -> AgentResponse:
        dec = self._policy.evaluate_action("github_create_gist", file_path)
        if not dec.allowed or not dec.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=[f"PolicyEngine: DENIED ({dec.reason})"],
                ok=False,
            )
        vis = "PUBLIC" if public else "SECRET"
        proposal = ActionProposal(
            kind="github_create_gist",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=dec.canonical_path,
            summary=f"Create {vis} GitHub Gist from `{dec.canonical_path}`",
            app_target="gh",
            payload={"public": public, "description": description.strip()},
        )
        return AgentResponse(
            message=f"Confirm below to publish `{dec.canonical_path}` as a **{vis}** GitHub Gist.",
            agent_id=self.manifest.agent_id,
            trace=["PolicyEngine: Tier 1 Approval Required (github_create_gist)"],
            proposal=proposal,
            ok=True,
        )
