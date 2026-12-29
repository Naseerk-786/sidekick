"""Bounded, checkpointed task-plan execution over policy-classified workspaces."""

from __future__ import annotations

import configparser
import json
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from core.contracts import (
    AgentEvent,
    ModelRequest,
    RiskTier,
    RoutingMode,
    TaskPlan,
    TaskStep,
    TaskStepStatus,
    WorkspaceContextSnapshot,
)
from core.event_bus import EventBus
from core.ports import BaseModelRouter, CancellationToken, active_processes
from security.audit_log import AuditLogger
from security.fs_policy import AccessLevel, FileAccessPolicy
from security.policy_engine import PolicyEngine
from security.redactor import SecretRedactor

logger = logging.getLogger(__name__)

TaskExecutor = Callable[[TaskStep, WorkspaceContextSnapshot], Any]
TaskAuthorizer = Callable[[TaskStep, WorkspaceContextSnapshot, bool], tuple[bool, str]]
TaskVerifier = Callable[[TaskStep, Any], tuple[bool, str]]

_WRITE_TERMS_RE = re.compile(
    r"\b(edit|write|create|overwrite|move|copy|rename|delete|remove|organize|backup|archive|convert|commit|push|pull|publish|send|deploy|run|execute|test|scaffold|mkdir|touch)\b",
    re.IGNORECASE,
)
_BLOCKED_TERMS_RE = re.compile(
    r"(permanent(?:ly)?\s+delete|force[ -]?push|gh\s+auth\s+token|gh\s+repo\s+delete|"
    r"(?:C:)?[\\/]Windows[\\/]|System32|\$Recycle\.Bin|browser credentials|\.ssh|\.aws|"
    r"bypass\s+(?:uac|captcha)|format\s+[a-z]:|rm\s+-rf)",
    re.IGNORECASE,
)
_SHELL_ESCAPE_RE = re.compile(r"(?:^|\s)(?:cmd(?:\.exe)?\s+/c|powershell(?:\.exe)?\s+-|&&|\|\||;\s*(?:del|rm|format|reg|netsh))", re.IGNORECASE)


class TaskPlanner:
    """Executes typed task steps only through injected, policy-checked tool adapters.

    The planner itself never evaluates model-generated shell commands. Mutating,
    external, or terminal intents stop at an approval checkpoint and are executed
    only after ``approve_next`` re-runs the authorizer.
    """

    MAX_STEPS = 8
    _STACK_MARKERS: ClassVar[dict[str, str]] = {
        "pyproject.toml": "Python",
        "requirements.txt": "Python",
        "package.json": "Node.js",
        "Cargo.toml": "Rust",
        "go.mod": "Go",
        "pom.xml": "Java",
        "build.gradle": "Java/Gradle",
        ".ipynb": "Jupyter",
    }

    def __init__(
        self,
        *,
        file_policy: FileAccessPolicy,
        policy: PolicyEngine,
        audit: AuditLogger,
        event_bus: EventBus | None = None,
        filesystem_state: Any | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self._file_policy = file_policy
        self._policy = policy
        self._audit = audit
        self._event_bus = event_bus
        self._filesystem_state = filesystem_state
        self._redactor = redactor or SecretRedactor()
        self._lock = threading.RLock()
        self._plans: dict[str, TaskPlan] = {}
        self._tokens: dict[str, CancellationToken] = {}
        self._executors: dict[str, TaskExecutor] = {}
        self._authorizers: dict[str, TaskAuthorizer] = {}
        self._verifiers: dict[str, TaskVerifier] = {}
        self._action_plans: dict[str, str] = {}
        self._mutated_steps: dict[str, int] = {}

    @staticmethod
    def _parse_git_metadata(git_dir: Path) -> tuple[str | None, str | None]:
        branch: str | None = None
        remote: str | None = None
        try:
            head = (git_dir / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
            if head.startswith("ref: refs/heads/"):
                branch = head.removeprefix("ref: refs/heads/").strip()
        except OSError:
            pass
        try:
            parser = configparser.ConfigParser()
            parser.read(git_dir / "config", encoding="utf-8")
            for section in parser.sections():
                if section.lower().startswith('remote "'):
                    url = parser.get(section, "url", fallback="").strip()
                    if url:
                        # Expose only owner/repo; discard host, userinfo, query, and credentials.
                        clean = url.rsplit("@", 1)[-1]
                        if "://" in clean:
                            clean = clean.split("://", 1)[1].split("/", 1)[-1]
                        elif ":" in clean:
                            clean = clean.split(":", 1)[1]
                        clean = clean.split("?", 1)[0].replace("\\", "/").strip("/")
                        clean = clean.removesuffix(".git")
                        bits = [part for part in clean.split("/") if part]
                        if len(bits) >= 2:
                            remote = "/".join(bits[-2:])
                            break
        except (OSError, configparser.Error, ValueError):
            pass
        return branch, remote

    def build_snapshot(self, workspace_path: str) -> WorkspaceContextSnapshot:
        """Collect light metadata without reading file contents or entering L2/L3 paths."""
        decision = self._file_policy.classify_path(workspace_path)
        if decision.access_level == AccessLevel.LEVEL_3_BLOCKED or not decision.canonical_path:
            return WorkspaceContextSnapshot(
                directory_path=decision.canonical_path or workspace_path,
                access_level="L3",
                blocked_reason=decision.reason,
            )

        root = Path(decision.canonical_path)
        private_names = {name.lower() for name in getattr(self._file_policy, "private_folder_names", ())}
        privacy_locked = decision.is_sensitive or root.name.lower() in private_names
        entries: list[str] = []
        stack: set[str] = set()
        branch: str | None = None
        remote: str | None = None
        access = "L2" if decision.access_level == AccessLevel.LEVEL_2_APPROVAL_REQUIRED else "L1"

        # Listing a restricted folder is itself a sensitive read; never enumerate it here.
        if access == "L1" and root.is_dir():
            try:
                children = sorted(root.iterdir(), key=lambda item: item.name.lower())[:100]
                entries = [child.name for child in children]
                names = {child.name.lower() for child in children}
                privacy_locked = privacy_locked or any(
                    name in names for name in (".env", ".env.local", "private", "secrets")
                )
                for marker, label in self._STACK_MARKERS.items():
                    if marker == ".ipynb":
                        if any(child.suffix.lower() == marker for child in children):
                            stack.add(label)
                    elif marker.lower() in names:
                        stack.add(label)
                git_dir = root / ".git"
                if git_dir.is_dir():
                    branch, remote = self._parse_git_metadata(git_dir)
                    stack.add("Git")
            except OSError as exc:
                logger.debug("Workspace snapshot listing skipped: %s", exc)
        else:
            privacy_locked = True

        return WorkspaceContextSnapshot(
            directory_path=str(root),
            access_level=access,
            top_level_entries=entries,
            detected_stack=sorted(stack),
            git_branch=branch,
            git_dirty=None,
            github_remote=remote,
            privacy_locked=privacy_locked,
        )

    def create_plan(
        self,
        goal: str,
        workspace_path: str,
        steps: list[TaskStep],
        *,
        model_used: str = "deterministic",
        redactions_applied: int = 0,
    ) -> TaskPlan:
        """Create a bounded, inspectable plan and bind fresh cancellation state."""
        if not goal.strip():
            raise ValueError("A task goal is required.")
        if not steps or len(steps) > self.MAX_STEPS:
            raise ValueError(f"A task plan must contain 1-{self.MAX_STEPS} steps.")
        snapshot = self.build_snapshot(workspace_path)
        if snapshot.access_level == "L3":
            raise PermissionError(snapshot.blocked_reason or "Workspace is Level 3 blocked.")
        normalized_steps = [step.model_copy(deep=True) for step in steps]
        if snapshot.access_level == "L2":
            for step in normalized_steps:
                if step.risk_tier == RiskTier.TIER_0_READ_ONLY:
                    step.risk_tier = RiskTier.TIER_1_CONFIRM_REQUIRED
        plan = TaskPlan(
            goal=goal.strip(),
            workspace=snapshot,
            steps=normalized_steps,
            model_used=model_used,
            redactions_applied=redactions_applied,
        )
        token = CancellationToken()
        token.on_cancel(lambda: active_processes.terminate_all())
        with self._lock:
            self._plans[plan.plan_id] = plan
            self._tokens[plan.plan_id] = token
            self._mutated_steps[plan.plan_id] = 0
        self._publish(plan, "Plan created")
        return plan

    @staticmethod
    def _classify_clause_risk(clause: str) -> RiskTier:
        if _BLOCKED_TERMS_RE.search(clause) or _SHELL_ESCAPE_RE.search(clause):
            return RiskTier.TIER_2_DENIED
        if _WRITE_TERMS_RE.search(clause):
            return RiskTier.TIER_1_CONFIRM_REQUIRED
        return RiskTier.TIER_0_READ_ONLY

    @staticmethod
    def steps_from_goal(goal: str) -> list[TaskStep]:
        """Split a concise goal into at most eight typed request steps conservatively."""
        chunks = re.split(
            r"\s*(?:;|\n|,\s*(?:and\s+)?|\band then\b|\bthen\b|\s+and\s+)\s*",
            goal.strip(),
            flags=re.IGNORECASE,
        )
        clauses = [chunk.strip(" ,.;") for chunk in chunks if chunk.strip(" ,.;")]
        if not clauses:
            raise ValueError("Could not identify a task step in the goal.")
        if len(clauses) > TaskPlanner.MAX_STEPS:
            raise ValueError(f"This goal expands to {len(clauses)} steps; the maximum is {TaskPlanner.MAX_STEPS}.")
        steps: list[TaskStep] = []
        for index, clause in enumerate(clauses, start=1):
            steps.append(
                TaskStep(
                    step_id=f"step-{index}",
                    summary=clause,
                    tool_intent="workspace_request",
                    params={"text": clause},
                    risk_tier=TaskPlanner._classify_clause_risk(clause),
                )
            )
        return steps

    def create_goal_plan(
        self,
        goal: str,
        workspace_path: str,
        *,
        model_router: BaseModelRouter | None = None,
        mode: RoutingMode = RoutingMode.AUTO,
    ) -> TaskPlan:
        """Decompose a goal into a bounded TaskPlan, optionally assisted by ModelRouter."""
        snapshot = self.build_snapshot(workspace_path)
        if snapshot.access_level == "L3":
            raise PermissionError(snapshot.blocked_reason or "Workspace is Level 3 blocked.")

        deterministic_steps = self.steps_from_goal(goal)
        # Only consult ModelRouter for open-ended goals without explicit slash commands.
        if (
            model_router is not None
            and len(deterministic_steps) == 1
            and not goal.strip().startswith("/")
            and len(goal.strip().split()) >= 5
            and deterministic_steps[0].risk_tier != RiskTier.TIER_2_DENIED
        ):
            routed = self._decompose_with_model_router(goal, snapshot, model_router, mode=mode)
            if routed is not None:
                steps, model_used, redactions = routed
                return self.create_plan(
                    goal,
                    workspace_path,
                    steps,
                    model_used=model_used,
                    redactions_applied=redactions,
                )

        return self.create_plan(goal, workspace_path, deterministic_steps)

    def _decompose_with_model_router(
        self,
        goal: str,
        snapshot: WorkspaceContextSnapshot,
        model_router: BaseModelRouter,
        *,
        mode: RoutingMode = RoutingMode.AUTO,
    ) -> tuple[list[TaskStep], str, int] | None:
        """Ask ModelRouter for bounded JSON Sidekick steps; never allow raw shell commands."""
        prompt = (
            f"Workspace: {snapshot.directory_path} (access={snapshot.access_level}, "
            f"stack={', '.join(snapshot.detected_stack) or 'general'}, "
            f"branch={snapshot.git_branch or 'none'})\n"
            f"Top entries: {', '.join(snapshot.top_level_entries[:20]) or 'none'}\n"
            f"User goal: {goal}\n"
            "Return ONLY a JSON array (1 to 6 objects) with keys 'summary' and 'command'. "
            "Each 'command' must be a concise Sidekick natural-language or slash request "
            "(e.g. '/tree', '/git', '/fs ls', '/fs storage', 'summarize README.md'). "
            "NEVER emit raw shell commands, cmd.exe, powershell, or destructive commands."
        )
        try:
            resp = model_router.infer(
                ModelRequest(
                    task_type="routing",
                    prompt=prompt,
                    folder_path=snapshot.directory_path,
                    mode=mode,
                    system_hint="Respond with strict JSON array only.",
                )
            )
            if not resp.text or not resp.text.strip():
                return None
            raw_text = resp.text.strip()
            match = re.search(r"\[.*\]", raw_text, flags=re.DOTALL)
            if not match:
                return None
            parsed = json.loads(match.group(0))
            if not isinstance(parsed, list) or not parsed or len(parsed) > self.MAX_STEPS:
                return None

            steps: list[TaskStep] = []
            for idx, item in enumerate(parsed, start=1):
                if not isinstance(item, dict):
                    return None
                cmd = str(item.get("command") or "").strip()
                summary = str(item.get("summary") or cmd).strip()
                if not cmd or _SHELL_ESCAPE_RE.search(cmd):
                    return None
                # Deterministic safety floor: model can never downgrade Tier 1/Tier 2 risk.
                risk = self._classify_clause_risk(f"{summary} {cmd}")
                steps.append(
                    TaskStep(
                        step_id=f"step-{idx}",
                        summary=summary[:120],
                        tool_intent="workspace_request",
                        params={"text": cmd},
                        risk_tier=risk,
                    )
                )
            return steps, resp.model_used, int(resp.redactions_applied or 0)
        except Exception as exc:
            logger.debug("ModelRouter task decomposition fallback to deterministic: %s", exc)
            return None

    def authorize_step(
        self, step: TaskStep, workspace: WorkspaceContextSnapshot, approved: bool
    ) -> tuple[bool, str]:
        """Recheck both 3-level FileAccessPolicy and PolicyEngine immediately before tool dispatch."""
        target = str(step.params.get("target_path") or workspace.directory_path)
        if step.risk_tier == RiskTier.TIER_2_DENIED:
            return False, "Tier 2 operations are blocked."
        mutating = step.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
        fs_decision = self._file_policy.evaluate("edit" if mutating else "read", target)
        if not fs_decision.allowed or fs_decision.access_level == AccessLevel.LEVEL_3_BLOCKED:
            return False, fs_decision.reason
        if fs_decision.requires_approval and not approved:
            return False, fs_decision.reason

        # Level 1 authorized personal folders (e.g. Downloads, Desktop, Documents) and data drives
        # are governed centrally by FileAccessPolicy; legacy PolicyEngine applies to non-L1 paths.
        if fs_decision.access_level != AccessLevel.LEVEL_1_ALLOWED:
            policy_action = "create_file" if mutating else "scan_tree"
            policy_decision = self._policy.evaluate_action(policy_action, target)
            if policy_decision.tier == RiskTier.TIER_2_DENIED or not policy_decision.allowed:
                return False, policy_decision.reason
            if not mutating and policy_decision.tier != RiskTier.TIER_0_READ_ONLY:
                return False, policy_decision.reason
        if mutating and not approved:
            return False, "This step requires explicit approval."
        return True, "Policy recheck passed."

    def progress_payload(self, plan_id: str, message: str = "") -> dict[str, Any]:
        with self._lock:
            plan = self._require_plan(plan_id)
            return self._safe_progress(plan, message)

    def get_plan(self, plan_id: str) -> TaskPlan | None:
        with self._lock:
            plan = self._plans.get(plan_id)
            return plan.model_copy(deep=True) if plan else None

    def pending_action_id(self, plan_id: str) -> str | None:
        with self._lock:
            return next((action_id for action_id, pid in self._action_plans.items() if pid == plan_id), None)

    def active_plan_id(self) -> str | None:
        with self._lock:
            return next(
                (
                    pid
                    for pid, plan in reversed(list(self._plans.items()))
                    if plan.status in {"running", "awaiting_approval", "pending"}
                ),
                None,
            )

    def get_token(self, plan_id: str) -> CancellationToken | None:
        with self._lock:
            return self._tokens.get(plan_id)

    def cancel(self, plan_id: str | None = None) -> bool:
        """Request hard cancellation (terminates supervised subprocesses and halts remaining steps)."""
        token: CancellationToken | None = None
        with self._lock:
            target_id = plan_id
            if target_id is None:
                target_id = next(
                    (
                        pid
                        for pid, plan in reversed(list(self._plans.items()))
                        if plan.status in {"running", "awaiting_approval", "pending"}
                    ),
                    None,
                )
            token = self._tokens.get(target_id or "")
            plan = self._plans.get(target_id or "")
            if token is None or plan is None or plan.status in {"completed", "failed", "cancelled"}:
                return False
            if plan.status == "awaiting_approval":
                step = plan.steps[plan.current_step_index]
                step.status = TaskStepStatus.CANCELLED
                step.error = "Cancelled by user."
                plan.status = "cancelled"
                self._action_plans = {
                    action_id: pid for action_id, pid in self._action_plans.items() if pid != target_id
                }
                self._audit_step(plan, step, "cancelled", "cancelled_by_user")
                self._publish(plan, "Task cancelled")
                token.cancel()
                return True
        token.cancel()
        return True

    def run(
        self,
        plan_id: str,
        *,
        executor: TaskExecutor,
        authorizer: TaskAuthorizer,
        verifier: TaskVerifier | None = None,
    ) -> TaskPlan:
        """Run allowed read steps until completion, failure, cancellation, or approval."""
        with self._lock:
            plan = self._require_plan(plan_id)
            if plan.status not in {"pending", "running"}:
                raise ValueError(f"Task plan is not runnable ({plan.status}).")
            self._executors[plan_id] = executor
            self._authorizers[plan_id] = authorizer
            self._verifiers[plan_id] = verifier or self._default_verify
            plan.status = "running"
        return self._advance(plan_id, approved_step=False)

    def approve_next(self, plan_id: str, *, approved: bool) -> TaskPlan:
        """Approve exactly the paused checkpoint, recheck policy, then continue bounded work."""
        with self._lock:
            plan = self._require_plan(plan_id)
            if plan.status != "awaiting_approval" or plan.current_step_index >= len(plan.steps):
                raise ValueError("This task plan is not waiting for approval.")
            step = plan.steps[plan.current_step_index]
            if not approved:
                step.status = TaskStepStatus.CANCELLED
                step.error = "Cancelled by user."
                plan.status = "cancelled"
                self._audit_step(plan, step, "cancelled", "cancelled_by_user")
                self._publish(plan, "Approval declined")
                return plan.model_copy(deep=True)
            plan.status = "running"
        return self._advance(plan_id, approved_step=True)

    def complete_confirmed_action(self, action_id: str, result: Any, *, approved: bool) -> TaskPlan | None:
        """Resume a task only after its underlying agent confirmation has completed."""
        with self._lock:
            plan_id = self._action_plans.pop(action_id, None)
            if plan_id is None:
                return None
            plan = self._require_plan(plan_id)
            step = plan.steps[plan.current_step_index]
            if not approved:
                step.status = TaskStepStatus.CANCELLED
                step.error = "Cancelled by user."
                plan.status = "cancelled"
                self._audit_step(plan, step, "cancelled", "action_confirmation_cancelled")
                self._publish(plan, "Task cancelled at approval checkpoint")
                return plan.model_copy(deep=True)
            verifier = self._verifiers[plan_id]
            verified, summary = verifier(step, result)
            if not verified:
                step.status = TaskStepStatus.FAILED
                step.error = self._format_failure_diagnostic(step, summary or "Confirmed action failed verification.")
                plan.error = step.error
                plan.status = "failed"
                self._audit_step(plan, step, "approved", "verification_failed")
                self._publish(plan, step.error)
                return plan.model_copy(deep=True)
            step.status = TaskStepStatus.VERIFIED
            step.output_summary = summary
            if step.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED:
                self._mutated_steps[plan_id] = self._mutated_steps.get(plan_id, 0) + 1
            plan.current_step_index += 1
            plan.status = "running"
            self._audit_step(plan, step, "approved", "verified")
        return self._advance(plan_id, approved_step=False)

    @staticmethod
    def _format_failure_diagnostic(step: TaskStep, raw_error: str) -> str:
        lower = raw_error.lower()
        if "permission" in lower or "denied" in lower or "level 3" in lower:
            return f"{raw_error} (Policy/ACL safeguard kept intact; no bypass attempted.)"
        if "lock" in lower or "in use" in lower or "being used by another process" in lower:
            return f"{raw_error} (File appears locked by another app; close it and retry.)"
        return raw_error

    def _require_plan(self, plan_id: str) -> TaskPlan:
        plan = self._plans.get(plan_id)
        if plan is None:
            raise KeyError(f"Unknown task plan: {plan_id}")
        return plan

    def _advance(self, plan_id: str, *, approved_step: bool) -> TaskPlan:
        with self._lock:
            plan = self._require_plan(plan_id)
            token = self._tokens[plan_id]
            executor = self._executors[plan_id]
            authorizer = self._authorizers[plan_id]
            verifier = self._verifiers[plan_id]

        while plan.current_step_index < len(plan.steps):
            if token.is_cancelled:
                step = plan.steps[plan.current_step_index]
                step.status = TaskStepStatus.CANCELLED
                step.error = "Emergency Stop requested."
                plan.status = "cancelled"
                self._audit_step(plan, step, "cancelled", "hard_cancellation")
                self._publish(plan, "Task cancelled")
                return plan.model_copy(deep=True)

            step = plan.steps[plan.current_step_index]
            if step.risk_tier == RiskTier.TIER_2_DENIED:
                step.status = TaskStepStatus.FAILED
                step.error = "Blocked by Tier 2 policy; no workaround attempted."
                plan.error = step.error
                plan.status = "failed"
                self._audit_step(plan, step, "denied", "tier_2_blocked")
                self._publish(plan, step.error)
                return plan.model_copy(deep=True)

            needs_approval = step.risk_tier == RiskTier.TIER_1_CONFIRM_REQUIRED
            if needs_approval and not approved_step:
                step.status = TaskStepStatus.AWAITING_APPROVAL
                plan.status = "awaiting_approval"
                self._audit_step(plan, step, "approval_required", "checkpoint_created")
                self._publish(plan, "Approval required before this step")
                return plan.model_copy(deep=True)

            try:
                allowed, reason = authorizer(step, plan.workspace, approved_step)
            except Exception as exc:
                allowed, reason = False, f"Policy recheck failed: {type(exc).__name__}."
            if not allowed:
                step.status = TaskStepStatus.FAILED
                step.error = reason or "Policy recheck denied this step."
                plan.error = step.error
                plan.status = "failed"
                self._audit_step(plan, step, "denied", "policy_recheck_failed")
                self._publish(plan, step.error)
                return plan.model_copy(deep=True)

            if needs_approval:
                try:
                    self._snapshot_before_mutation(step)
                except Exception as exc:
                    step.status = TaskStepStatus.FAILED
                    step.error = f"Pre-edit snapshot failed: {type(exc).__name__}."
                    plan.error = step.error
                    plan.status = "failed"
                    self._audit_step(plan, step, "failed", "snapshot_failed")
                    self._publish(plan, step.error)
                    return plan.model_copy(deep=True)
            step.status = TaskStepStatus.RUNNING
            self._publish(plan, f"Running step {plan.current_step_index + 1}")
            try:
                result = executor(step, plan.workspace)
                if token.is_cancelled:
                    step.status = TaskStepStatus.CANCELLED
                    step.error = "Emergency Stop requested."
                    plan.status = "cancelled"
                    self._audit_step(plan, step, "cancelled", "hard_cancellation")
                    self._publish(plan, "Task cancelled")
                    return plan.model_copy(deep=True)
                proposal = getattr(result, "proposal", None)
                if proposal is not None:
                    step.status = TaskStepStatus.AWAITING_APPROVAL
                    plan.status = "awaiting_approval"
                    self._action_plans[str(proposal.action_id)] = plan_id
                    self._publish(plan, "Tool preview ready; explicit confirmation required")
                    return plan.model_copy(deep=True)
                verified, summary = verifier(step, result)
            except InterruptedError:
                step.status = TaskStepStatus.CANCELLED
                step.error = "Emergency Stop terminated active operation."
                plan.status = "cancelled"
                self._audit_step(plan, step, "cancelled", "hard_cancellation")
                self._publish(plan, "Task cancelled by Emergency Stop")
                return plan.model_copy(deep=True)
            except Exception as exc:
                verified, summary = False, f"{type(exc).__name__}: operation failed."

            if not verified:
                step.status = TaskStepStatus.FAILED
                step.error = self._format_failure_diagnostic(step, summary or "Post-step verification failed.")
                plan.error = step.error
                plan.status = "failed"
                self._audit_step(plan, step, "failed", "verification_failed")
                self._publish(plan, step.error)
                return plan.model_copy(deep=True)

            step.status = TaskStepStatus.VERIFIED
            step.output_summary = summary
            if needs_approval:
                with self._lock:
                    self._mutated_steps[plan_id] = self._mutated_steps.get(plan_id, 0) + 1
            self._audit_step(plan, step, "approved" if needs_approval else "auto_allowed", "verified")
            self._publish(plan, f"Verified step {plan.current_step_index + 1}")
            plan.current_step_index += 1
            approved_step = False

        plan.status = "completed"
        self._publish(plan, "Task completed")
        return plan.model_copy(deep=True)

    def _snapshot_before_mutation(self, step: TaskStep) -> None:
        raw_path = str(step.params.get("target_path") or "").strip()
        if not raw_path or self._filesystem_state is None:
            return
        decision = self._file_policy.evaluate("edit", raw_path)
        if decision.access_level == AccessLevel.LEVEL_3_BLOCKED or not decision.canonical_path:
            raise PermissionError(decision.reason)
        try:
            self._filesystem_state.snapshot_file(Path(decision.canonical_path), reason=f"task:{step.tool_intent}")
        except OSError as exc:
            raise RuntimeError(f"Pre-edit snapshot failed: {exc}") from exc

    @staticmethod
    def _default_verify(step: TaskStep, result: Any) -> tuple[bool, str]:
        rule = step.verification_rule
        if rule == "command_exit_zero":
            ok = isinstance(result, dict) and int(result.get("exit_code", -1)) == 0
            return ok, "Command exit code was 0." if ok else "Command exit code was nonzero or unavailable."
        if rule == "json_parses":
            try:
                json.loads(str(result))
                return True, "JSON parsed successfully."
            except (TypeError, ValueError):
                return False, "JSON verification failed."
        if rule == "sha256_copy_matches":
            if not isinstance(result, dict):
                return False, "Copy hash evidence is unavailable."
            ok = result.get("source_sha256") == result.get("destination_sha256")
            return bool(ok), "Copy SHA-256 hashes match." if ok else "Copy hash mismatch."
        if rule == "exists_nonempty":
            if isinstance(result, dict):
                ok = bool(result.get("exists")) and int(result.get("size", 0)) > 0
                return ok, "Output exists and is non-empty." if ok else "Output missing or empty."
            return False, "Existence verification evidence is unavailable."
        if isinstance(result, dict) and "ok" in result:
            ok = bool(result["ok"])
            detail = str(result.get("error") or result.get("message") or "")
        else:
            ok = bool(getattr(result, "ok", result is not None))
            detail = str(getattr(result, "message", "") or "")
        if ok:
            return True, "Executor reported success."
        return False, detail[:220] if detail else "Executor reported failure."

    def _audit_step(self, plan: TaskPlan, step: TaskStep, decision: str, outcome: str) -> None:
        target = step.params.get("target_path")
        self._audit.record(
            action_type=step.tool_intent,
            target_path=str(target) if target else plan.workspace.directory_path,
            risk_tier=step.risk_tier.value,
            decision=decision,
            outcome=outcome,
            agent_id="task_planner",
            extra={"plan_id": plan.plan_id, "step_id": step.step_id},
        )

    def _safe_progress(self, plan: TaskPlan, message: str = "") -> dict[str, Any]:
        safe_steps = []
        for step in plan.steps:
            safe_steps.append(
                {
                    "step_id": step.step_id,
                    "summary": self._redactor.redact(
                        step.summary, folder_path=plan.workspace.directory_path
                    ).redacted_text,
                    "tool_intent": step.tool_intent,
                    "risk_tier": step.risk_tier.value,
                    "status": step.status.value,
                    "output_summary": self._redactor.redact(
                        step.output_summary, folder_path=plan.workspace.directory_path
                    ).redacted_text,
                    "error": self._redactor.redact(
                        step.error, folder_path=plan.workspace.directory_path
                    ).redacted_text,
                    "approval_action_pending": (
                        step.status == TaskStepStatus.AWAITING_APPROVAL
                        and any(pid == plan.plan_id for pid in self._action_plans.values())
                    ),
                }
            )
        mutated_count = self._mutated_steps.get(plan.plan_id, 0)
        return {
            "plan_id": plan.plan_id,
            "goal": self._redactor.redact(
                plan.goal, folder_path=plan.workspace.directory_path
            ).redacted_text,
            "workspace": plan.workspace.model_dump(mode="json"),
            "steps": safe_steps,
            "current_step_index": plan.current_step_index,
            "status": plan.status,
            "message": self._redactor.redact(message).redacted_text,
            "model_used": plan.model_used,
            "redactions_applied": plan.redactions_applied,
            "can_undo": bool(mutated_count > 0 and plan.status in {"failed", "cancelled", "completed"}),
        }

    def _publish(self, plan: TaskPlan, message: str) -> None:
        if self._event_bus is None:
            return
        self._event_bus.publish(
            AgentEvent(
                trigger="system",
                text="task_progress",
                metadata={"task_progress": self._safe_progress(plan, message)},
            )
        )
