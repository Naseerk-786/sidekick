"""Shared Pydantic schemas for Sidekick's hexagonal architecture."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class RiskTier(str, Enum):
    """Three-tier human-in-the-loop autonomy classification."""

    TIER_0_READ_ONLY = "tier_0_read_only"
    TIER_1_CONFIRM_REQUIRED = "tier_1_confirm_required"
    TIER_2_DENIED = "tier_2_denied"


class RoutingMode(str, Enum):
    """Model orchestration routing mode."""

    AUTO = "auto"
    LOCAL_ONLY = "local"
    CLOUD = "cloud"


class AgentManifest(BaseModel):
    """Declarative capability and safety metadata for a pluggable agent."""

    agent_id: str
    name: str
    description: str
    intents: list[str] = Field(default_factory=list)
    required_permissions: list[str] = Field(default_factory=list)
    max_risk_tier: RiskTier = RiskTier.TIER_1_CONFIRM_REQUIRED
    enabled: bool = True


class AgentEvent(BaseModel):
    """Normalized input event emitted by any trigger onto the EventBus."""

    event_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    trigger: Literal["chat", "hotkey", "snap", "voice", "clipboard", "afk", "confirm", "system"]
    text: str = ""
    mode: RoutingMode = RoutingMode.AUTO
    workspace_path: str | None = None
    target_hwnd: int | None = None
    frames: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ActionProposal(BaseModel):
    """Supervised action awaiting explicit user confirmation before OS execution."""

    action_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    kind: Literal[
        "create_dir",
        "create_file",
        "rename_path",
        "scaffold",
        "launch_ide",
        "launch_app",
        "open_file",
        "open_url",
        "insert_text",
        "github_create_issue",
        "github_create_pr",
        "github_git_push",
        "github_git_pull",
        "github_publish_folder",
        "github_repo_create",
        "github_repo_clone",
        "github_repo_fork",
        "github_commit_push",
        "github_branch_switch",
        "github_issue_comment",
        "github_issue_state",
        "github_pr_comment",
        "github_pr_merge",
        "github_pr_action",
        "github_release_create",
        "github_create_gist",
        "fs_create_file",
        "fs_create_dir",
        "fs_edit_file",
        "fs_rename",
        "fs_copy",
        "fs_move",
        "fs_duplicate",
        "fs_delete_recycle",
        "fs_restore_recycle",
        "fs_organize",
        "fs_bulk_rename",
        "fs_batch_replace",
        "fs_archive_create",
        "fs_archive_extract",
        "fs_convert",
        "fs_backup",
        "fs_restore_version",
        "fs_undo",
        "fs_attrib",
        "fs_shortcut",
        "fs_watch_start",
        "fs_schedule_backup",
        "fs_close_window",
        "fs_allow_folder_access",
        "mic_release_app",
        "gdrive_create_folder",
        "gdrive_create_file",
        "gdrive_upload",
        "gdrive_edit_file",
        "gdrive_rename",
        "gdrive_move",
        "gdrive_share",
        "gdrive_unshare",
        "gdrive_trash",
    ]
    risk_tier: RiskTier = RiskTier.TIER_1_CONFIRM_REQUIRED
    target_path: str
    summary: str
    app_target: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class IntentCandidate(BaseModel):
    """Ranked candidate capability produced by Stage 1 semantic routing."""

    intent: str
    score: float
    matched_example: str = ""
    is_out_of_limits: bool = False
    slots_hint: dict[str, Any] = Field(default_factory=dict)


class ExtractedEntities(BaseModel):
    """Entities extracted order-independently from natural human text."""

    apps: list[str] = Field(default_factory=list)
    browsers: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    drive_paths: list[str] = Field(default_factory=list)
    special_folders: list[str] = Field(default_factory=list)
    urls_or_domains: list[str] = Field(default_factory=list)
    settings_pages: list[str] = Field(default_factory=list)
    file_like_tokens: list[str] = Field(default_factory=list)
    topic_text: str = ""


class SemanticRouteResult(BaseModel):
    """Structured output from Part 1 SemanticIntentRouter for direct execution or Part 2 refinement."""

    route_tier: Literal["direct", "ambiguous", "escalate_part2", "out_of_limits"]
    top_intent: str | None = None
    confidence: float = 0.0
    candidates: list[IntentCandidate] = Field(default_factory=list)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    embedder_id: str = "lexical-cpu-v1"
    used_dense_embeddings: bool = False
    learned_command: str | None = None


class ModelRequest(BaseModel):
    """Provider-agnostic inference request passed through Part 2's ModelRouter."""

    task_type: Literal["routing", "code", "vision", "git_summary", "digest", "chat"]
    prompt: str
    image_paths: list[str] = Field(default_factory=list)
    folder_path: str | None = None
    mode: RoutingMode = RoutingMode.AUTO
    candidate_intents: list[IntentCandidate] = Field(default_factory=list)
    extracted_entities: ExtractedEntities | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    system_hint: str = ""


class ModelResponse(BaseModel):
    """Provider-agnostic inference output with transparency metadata."""

    text: str
    model_used: str
    is_local: bool = True
    confidence: float = 1.0
    routing_reason: str = "local_default"
    redactions_applied: int = 0
    refined_intent: str | None = None
    refined_slots: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Structured response returned by any agent or coordinator to the UI."""

    message: str
    agent_id: str = "coordinator"
    trace: list[str] = Field(default_factory=list)
    proposal: ActionProposal | None = None
    prompt_card_text: str | None = None
    digest_items: list[dict[str, Any]] = Field(default_factory=list)
    model_used: str = "local-rules"
    is_local: bool = True
    routing_reason: str = "part1_deterministic"
    redactions_applied: int = 0
    ok: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskStepStatus(str, Enum):
    """Lifecycle state of one bounded, checkpointed task step."""

    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    VERIFIED = "verified"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkspaceContextSnapshot(BaseModel):
    """Minimal workspace facts gathered under filesystem access policy."""

    directory_path: str
    access_level: Literal["L1", "L2", "L3"]
    top_level_entries: list[str] = Field(default_factory=list)
    detected_stack: list[str] = Field(default_factory=list)
    git_branch: str | None = None
    git_dirty: bool | None = None
    github_remote: str | None = None
    privacy_locked: bool = False
    blocked_reason: str = ""


class TaskStep(BaseModel):
    """Inspectable tool intent in a bounded task plan; never an arbitrary shell command."""

    step_id: str
    summary: str
    tool_intent: str
    params: dict[str, Any] = Field(default_factory=dict)
    risk_tier: RiskTier = RiskTier.TIER_0_READ_ONLY
    verification_rule: str = "executor_reports_success"
    status: TaskStepStatus = TaskStepStatus.PENDING
    output_summary: str = ""
    error: str = ""


class TaskPlan(BaseModel):
    """Bounded multi-step plan and resumable checkpoint state."""

    plan_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    goal: str
    workspace: WorkspaceContextSnapshot
    steps: list[TaskStep] = Field(default_factory=list, max_length=8)
    current_step_index: int = 0
    status: Literal["pending", "running", "awaiting_approval", "completed", "failed", "cancelled"] = "pending"
    model_used: str = "deterministic"
    redactions_applied: int = 0
    error: str = ""


class NotificationEvent(BaseModel):
    """Normalized alert from Discord, local script webhooks, or external integrations."""

    notification_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    source: str = "script"
    title: str = ""
    body: str = ""
    sender: str = ""
    channel: str = ""
    severity: Literal["info", "success", "warning", "error", "critical"] = "info"
    urgency_score: float = Field(default=0.5, ge=0.0, le=1.0)
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    acknowledged: bool = False
