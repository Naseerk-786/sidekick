"""Part 1 RuleCoordinator implementing BaseCoordinator behind the shared contract seam."""

from __future__ import annotations

import ctypes
import re
import sys
import time
from collections import deque
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.app_actions import AppActionRegistry, parse_universal_command
from agents.app_discovery import ALIAS_TO_CANONICAL, AppCatalog, normalize_app_token
from agents.research_agent import looks_like_research_request
from agents.nlp_router import (
    explain_out_of_limits,
    match_conversational_smalltalk,
    match_natural_developer_intent,
    normalize_human_input,
)
from agents.semantic_intent_router import (
    SemanticIntentRouter,
    build_action_from_semantic_route,
)
from agents.task_planner import TaskPlanner
from agents.semantic_parser import (
    extract_drive_or_location,
    extract_reason_and_clauses,
    parse_create_file_intent,
    parse_order_independent_action,
    parse_rename_intent,
)
from agents.workspace_agent import probe_unquoted_windows_path
from core.contracts import ActionProposal, AgentEvent, AgentResponse, ModelRequest, RiskTier, RoutingMode
from core.event_bus import EventBus
from core.ports import BaseCoordinator, BaseModelRouter
from core.registry import PluginRegistry
from security.audit_log import AuditLogger
from security.policy_engine import BLOCKED_APP_NAMES, PolicyEngine

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]{1,20}:")
_LOOPBACK_URL_RE = re.compile(r"^(?:localhost|127\.0\.0\.1)(?::\d{1,5})?(?:/[^\s]*)?$", flags=re.I)


def get_process_rss_mb() -> float | None:
    """Query live current-process WorkingSetSize (RSS MB) via Windows kernel32 ctypes."""
    if sys.platform != "win32":
        return None
    try:

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


_SHUTDOWN_EXACT = frozenset(
    {
        "/quit",
        "/exit",
        "/shutdown",
        "/terminate",
        "switch off",
        "turn off",
        "power off",
        "shut down",
        "shutdown",
        "quit sidekick",
        "exit sidekick",
        "terminate sidekick",
        "close sidekick",
        "stop sidekick",
        "sidekick switch off",
        "sidekick turn off",
        "sidekick power off",
        "sidekick shut down",
        "sidekick shutdown",
        "sidekick quit",
        "sidekick exit",
        "sidekick terminate",
        "switch off sidekick",
        "turn off sidekick",
        "power off sidekick",
        "shut down sidekick",
        "shutdown sidekick",
        "hey sidekick switch off",
        "hey sidekick turn off",
        "hey sidekick power off",
        "hey sidekick shut down",
        "hey sidekick shutdown",
        "hey sidekick quit",
        "hey sidekick exit",
        "hey sidekick terminate",
        "hey sidekick close yourself",
        "ok sidekick switch off",
        "okay sidekick switch off",
        "hi sidekick switch off",
    }
)

_SHUTDOWN_EXCLUDE_RE = re.compile(
    r"\b(?:mic|microphone|voice|eye|watch|screen|mode|pc|computer|laptop|windows|system|wifi|bluetooth|monitor|music|spotify|volume)\b",
    flags=re.I,
)


def is_shutdown_command(text: str) -> bool:
    """Return True when the user explicitly asks to silently switch off / terminate Sidekick."""
    raw = (text or "").strip()
    if not raw:
        return False
    low_slash = raw.lower().strip()
    if low_slash in {"/quit", "/exit", "/shutdown", "/terminate"}:
        return True
    cleaned = " ".join(re.sub(r"[.!?,;:'\"-]+", " ", low_slash).split())
    if not cleaned or _SHUTDOWN_EXCLUDE_RE.search(cleaned):
        return False
    if cleaned in _SHUTDOWN_EXACT:
        return True
    # Catch polite variations like "please switch off sidekick now" or "hey sidekick please turn off"
    stripped = re.sub(r"\b(?:please|now|completely|entirely|app|application|yourself)\b", " ", cleaned)
    stripped = " ".join(stripped.split())
    return stripped in _SHUTDOWN_EXACT


class RuleCoordinator(BaseCoordinator):
    """Deterministic slash + natural-language coordinator with universal launcher & multi-turn history."""

    _TEMPLATE_WORDS = {"python", "py", "ml", "ai", "ds", "dl", "web", "frontend", "html"}
    _WORKSPACE_STICKY_INTENTS = {
        "workspace_tree",
        "workspace_open",
        "workspace_advise",
        "git_summary",
        "workspace_use",
    }

    def __init__(
        self,
        registry: PluginRegistry,
        audit: AuditLogger,
        default_root: str = "D:\\winterintern",
        *,
        event_bus: EventBus | None = None,
        policy: PolicyEngine | None = None,
        app_catalog: AppCatalog | None = None,
        semantic_router: SemanticIntentRouter | None = None,
        model_router: BaseModelRouter | None = None,
        task_planner: TaskPlanner | None = None,
        mic_manager: Any | None = None,
        max_history: int = 20,
    ) -> None:
        self._registry = registry
        self._audit = audit
        self._default_root = default_root
        self._event_bus = event_bus
        self._policy = policy
        self._app_catalog = app_catalog
        self._semantic_router = semantic_router or SemanticIntentRouter()
        self._model_router = model_router
        self._task_planner = task_planner
        self._mic_manager = mic_manager
        self._pending: dict[str, tuple[str, ActionProposal]] = {}
        self._task_proposal_previews: dict[str, str] = {}
        self._task_action_owners: dict[str, str] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=max(1, max_history))
        self._last_workspace: str | None = None
        self._recent_workspaces: list[str] = []
        self._started_at = time.monotonic()

    @property
    def last_workspace(self) -> str | None:
        return self._last_workspace

    @property
    def recent_workspaces(self) -> list[str]:
        return list(self._recent_workspaces)

    @property
    def semantic_router(self) -> SemanticIntentRouter:
        """Return the CPU SemanticIntentRouter powering Stage 1 out-of-the-box NLU."""
        return self._semantic_router

    @property
    def model_router(self) -> BaseModelRouter | None:
        """Return attached Part 2 BaseModelRouter if configured, else None."""
        return self._model_router

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        """Attach or swap a Part 2 BaseModelRouter orchestrator at runtime."""
        self._model_router = model_router
        for agent_id in ("code_buddy", "research", "afk_digest", "gmail", "gdrive", "github", "filesystem"):
            ag = self._registry.get_agent(agent_id)
            if ag is not None and hasattr(ag, "bind_model_router"):
                ag.bind_model_router(model_router)

    def bind_bus(self, event_bus: EventBus) -> None:
        """Attach an EventBus instance for status telemetry."""
        self._event_bus = event_bus

    def bind_task_planner(self, task_planner: TaskPlanner | None) -> None:
        """Attach the optional bounded workspace task planner."""
        self._task_planner = task_planner

    def bind_mic_manager(self, mic_manager: Any | None) -> None:
        """Attach the Windows MicAccessManager for /mic health & conflict management."""
        self._mic_manager = mic_manager

    def _discard_task_action(self, plan_id: str) -> None:
        action_ids = [action_id for action_id, owner in self._task_action_owners.items() if owner == plan_id]
        if self._task_planner is not None:
            pending = self._task_planner.pending_action_id(plan_id)
            if pending and pending not in action_ids:
                action_ids.append(pending)
        for action_id in action_ids:
            self._pending.pop(action_id, None)
            self._task_proposal_previews.pop(action_id, None)
            self._task_action_owners.pop(action_id, None)

    def cancel_active_task(self) -> bool:
        """Cooperatively cancel the active task loop and invalidate its pending approval."""
        if self._task_planner is None:
            return False
        plan_id = self._task_planner.active_plan_id()
        if plan_id is None:
            return False
        self._discard_task_action(plan_id)
        return self._task_planner.cancel(plan_id)

    def cancel_task_plan(self, plan_id: str) -> AgentResponse:
        if self._task_planner is None:
            return AgentResponse(message="No cancellable task plan was found.", ok=False)
        self._discard_task_action(plan_id)
        if not self._task_planner.cancel(plan_id):
            return AgentResponse(message="No cancellable task plan was found.", ok=False)
        return self._task_plan_response(plan_id)

    def approve_task_plan(self, plan_id: str, approved: bool = True) -> AgentResponse:
        if self._task_planner is None:
            return AgentResponse(message="Task planning is unavailable.", ok=False)
        try:
            plan = self._task_planner.approve_next(plan_id, approved=approved)
        except (KeyError, ValueError) as exc:
            return AgentResponse(message=str(exc), ok=False)
        return self._task_plan_response(plan_id, plan=plan)

    def get_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent conversation turns in chronological order."""
        if limit <= 0:
            return []
        return list(self._history)[-limit:]

    def clear_history(self) -> None:
        """Clear recorded multi-turn history and sticky/recent workspace memory."""
        self._history.clear()
        self._last_workspace = None
        self._recent_workspaces.clear()

    def _get_policy(self) -> PolicyEngine | None:
        if self._policy is not None:
            return self._policy
        ws_agent = self._registry.get_agent("workspace")
        return getattr(ws_agent, "_policy", None)

    def _get_catalog(self) -> AppCatalog | None:
        if self._app_catalog is not None:
            return self._app_catalog
        ws_agent = self._registry.get_agent("workspace")
        return getattr(ws_agent, "app_catalog", None)

    def _get_pc_search(self) -> Any | None:
        ws_agent = self._registry.get_agent("workspace")
        return getattr(ws_agent, "pc_search", None)

    def _writable_fallback(self, fallback_ws: str) -> str:
        """Prefer fallback_ws when writable under PolicyEngine; otherwise fall back to default_root (e.g. D:\\)."""
        pol = self._get_policy()
        if pol is not None:
            ok, _res, _msg = pol.validate_path(fallback_ws, allow_read_roots=False)
            if ok:
                return fallback_ws
            return self._default_root
        return fallback_ws

    def _search_pc_path_global(
        self,
        query: str,
        fallback_ws: str,
        *,
        extra_roots: list[str] | None = None,
    ) -> str | None:
        """Globally resolve a folder or file name across authorized PC roots via BFS PCFileSearch."""
        pc_search = self._get_pc_search()
        if pc_search is None:
            return None
        from agents.pc_search import strip_pc_search_container_words

        clean_q, kind_hint = strip_pc_search_container_words(query)
        if not clean_q:
            return None
        roots = list(extra_roots or [])
        if fallback_ws and fallback_ws not in roots:
            roots.append(fallback_ws)
        hits = pc_search.search(
            clean_q,
            extra_roots=roots,
            limit=8,
            min_score=0.58,
            kind_preference=kind_hint,
        )
        pol = self._get_policy()
        for h in hits:
            if pol is not None:
                in_scope, _res, _m = pol.validate_path(h.path, allow_read_roots=True)
                if not in_scope or pol.is_private_path(h.path):
                    continue
            if kind_hint == "dir" and h.kind != "dir":
                continue
            if h.score >= 0.72:
                return h.path
        return None

    def _get_action_registry(self) -> AppActionRegistry:
        ws_agent = self._registry.get_agent("workspace")
        reg = getattr(ws_agent, "action_registry", None)
        return reg if isinstance(reg, AppActionRegistry) else AppActionRegistry()

    def _push_recent_workspace(self, ws_path: str) -> None:
        cleaned = str(ws_path)
        if cleaned in self._recent_workspaces:
            self._recent_workspaces.remove(cleaned)
        self._recent_workspaces.insert(0, cleaned)
        if len(self._recent_workspaces) > 10:
            del self._recent_workspaces[10:]

    def _filesystem_cwd(self) -> str | None:
        agent = self._registry.get_agent("filesystem")
        state = getattr(getattr(agent, "core", None), "state", None)
        cwd = getattr(state, "cwd", None)
        return str(cwd) if cwd else None

    def _active_root(self, event_workspace: str | None) -> str:
        return event_workspace or self._last_workspace or self._filesystem_cwd() or self._default_root

    def _record_turn(
        self,
        *,
        trigger: str,
        user_text: str,
        intent: str,
        response: AgentResponse,
        workspace_path: str | None = None,
    ) -> AgentResponse:
        fs_listing = response.metadata.get("fs_listing") if isinstance(response.metadata, dict) else None
        ws = response.metadata.get("workspace_path") or (
            fs_listing.get("path") if isinstance(fs_listing, dict) else None
        ) or workspace_path
        if ws and response.ok and response.proposal is None:
            if intent in self._WORKSPACE_STICKY_INTENTS or isinstance(fs_listing, dict):
                self._last_workspace = str(ws)
                self._push_recent_workspace(self._last_workspace)
            fs_agent = self._registry.get_agent("filesystem")
            state = getattr(getattr(fs_agent, "core", None), "state", None)
            try:
                if state is not None and Path(str(ws)).is_dir() and state.cwd != str(ws):
                    state.navigate_to(str(ws))
            except (OSError, RuntimeError, ValueError):
                pass
        self._history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trigger": trigger,
                "user_text": user_text,
                "intent": intent,
                "agent_id": response.agent_id,
                "ok": response.ok,
                "workspace_path": ws,
                "has_proposal": response.proposal is not None,
            }
        )
        return response

    def handle(self, event: AgentEvent) -> AgentResponse:
        """Route an AgentEvent to a registered agent and return a typed AgentResponse."""
        if event.trigger == "snap":
            if self._registry.resolve_intent("snap_help") is not None:
                return self._dispatch_and_track(
                    "snap_help",
                    event,
                    {"intent": "snap_help", "target_path": self._active_root(event.workspace_path)},
                )
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="snap_help",
                response=AgentResponse(
                    message="Visual Code Buddy (`Snap & Help`) activates in **Part 3**. "
                    "Part 1 already reserves `frames` on `AgentEvent`, `FrameRingBuffer`, and `PromptCopyCard`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Received snap trigger", "Part 3 module not enabled"],
                ),
                workspace_path=event.workspace_path,
            )

        if event.trigger == "chat" and event.metadata.get("pasted_screenshot") and event.frames:
            img_path = str(event.frames[-1])
            if self._registry.resolve_intent("visual_explain_image") is not None:
                return self._dispatch_and_track(
                    "visual_explain_image",
                    event,
                    {
                        "intent": "visual_explain_image",
                        "image_path": img_path,
                        "target_path": self._active_root(event.workspace_path),
                    },
                )
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text or "[Pasted screenshot]",
                intent="visual_explain_image",
                response=AgentResponse(
                    message="Enable `code_buddy` in `config.json` to analyze pasted screenshots.",
                    agent_id="coordinator",
                    trace=["Coordinator: Pasted screenshot received", "Part 3 module not enabled"],
                    ok=False,
                ),
                workspace_path=event.workspace_path,
            )

        if event.trigger == "clipboard":
            if self._registry.resolve_intent("clipboard_snip") is not None:
                return self._dispatch_and_track(
                    "clipboard_snip",
                    event,
                    {"intent": "clipboard_snip", "target_path": self._active_root(event.workspace_path)},
                )
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="clipboard_snip",
                response=AgentResponse(
                    message="Visual Clipboard Snip watcher requires `code_buddy` to be enabled in `config.json`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Received clipboard trigger", "Part 3 module not enabled"],
                ),
                workspace_path=event.workspace_path,
            )

        if event.trigger == "afk":
            if self._registry.resolve_intent("afk_return") is not None:
                return self._dispatch_and_track(
                    "afk_return",
                    event,
                    {
                        "intent": "afk_return",
                        "away_seconds": event.metadata.get("away_seconds", 0.0),
                        "target_path": self._active_root(event.workspace_path),
                    },
                )
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="afk_return",
                response=AgentResponse(
                    message="AFK Notification Digest requires `afk_digest` to be enabled in `config.json`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Received afk trigger", "Part 4 module not enabled"],
                ),
                workspace_path=event.workspace_path,
            )

        if event.trigger == "voice":
            spoken = event.text.strip()
            if spoken:
                v_model = str((event.metadata or {}).get("voice_model") or "faster-whisper")
                routed_ev = event.model_copy(
                    update={
                        "trigger": "chat",
                        "text": spoken,
                        "metadata": {**(event.metadata or {}), "origin_trigger": "voice"},
                    }
                )
                resp = self.handle(routed_ev)
                resp.trace = [f"VoicePTT ({v_model}): '{spoken}'", *resp.trace]
                resp.metadata = {**(resp.metadata or {}), "voice_transcript": spoken}
                return resp

            voice_trig = self._registry.get_trigger("voice_ptt")
            if voice_trig is not None and hasattr(voice_trig, "record_and_transcribe"):
                try:
                    res = voice_trig.record_and_transcribe(mode=event.mode)
                except TypeError:
                    res = voice_trig.record_and_transcribe()
                if res.ok and res.text.strip():
                    spoken_txt = res.text.strip()
                    routed_ev = event.model_copy(
                        update={
                            "trigger": "chat",
                            "text": spoken_txt,
                            "metadata": {**(event.metadata or {}), "origin_trigger": "voice"},
                        }
                    )
                    resp = self.handle(routed_ev)
                    resp.trace = [
                        f"VoicePTT ({res.model_name}, {res.transcribe_ms:.0f}ms CPU): '{spoken_txt}'",
                        *resp.trace,
                    ]
                    resp.metadata = {
                        **(resp.metadata or {}),
                        "voice_transcript": spoken_txt,
                        "voice_transcribe_ms": res.transcribe_ms,
                        "voice_model": res.model_name,
                    }
                    return resp
                return self._record_turn(
                    trigger=event.trigger,
                    user_text="",
                    intent="voice_ptt",
                    response=AgentResponse(
                        message=f"Push-to-Talk Voice: {res.error or 'No speech captured.'}",
                        agent_id="coordinator",
                        trace=[f"VoicePTT: {res.error or 'empty transcript'}"],
                        ok=False,
                    ),
                    workspace_path=event.workspace_path,
                )

            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="voice_ptt",
                response=AgentResponse(
                    message="Push-to-Talk Voice activates in **Part 4** (`faster-whisper` on CPU).",
                    agent_id="coordinator",
                    trace=["Coordinator: Received voice trigger", "Part 4 module not enabled"],
                ),
                workspace_path=event.workspace_path,
            )

        text = event.text.strip()
        if not text or text.lower() in {"/help", "help", "?"}:
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="help",
                response=self._help_response(),
                workspace_path=event.workspace_path,
            )

        lower = text.lower()
        fallback_ws = self._active_root(event.workspace_path)

        # Silent immediate app termination ("Hey Sidekick switch off", "switch off", "/quit", etc.)
        if is_shutdown_command(text):
            self._audit.record(
                action_type="app_terminate",
                target_path="sidekick",
                risk_tier="tier_0",
                decision="auto_allowed",
                outcome="silent_shutdown",
                agent_id="coordinator",
            )
            return AgentResponse(
                message="",
                agent_id="coordinator",
                trace=["Coordinator: Silent shutdown triggered"],
                metadata={
                    "terminate_app": True,
                    "silent": True,
                    "stop_speaking": True,
                    "workspace_path": fallback_ws,
                },
            )

        # Voice/chat speech barge-in and checkpoint approval commands
        clean_ctl = " ".join(re.sub(r"[.!?,;]+", " ", lower).split())
        if clean_ctl in {"stop speaking", "be quiet", "mute speech", "quiet", "sidekick stop speaking"}:
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="tts_stop",
                response=AgentResponse(
                    message="Speech stopped.",
                    agent_id="coordinator",
                    trace=["Coordinator: TTS barge-in stop"],
                    metadata={"stop_speaking": True, "workspace_path": fallback_ws},
                ),
                workspace_path=fallback_ws,
            )

        if clean_ctl in {
            "yes",
            "yeah",
            "yep",
            "yup",
            "sure",
            "ok",
            "okay",
            "allow",
            "allow it",
            "allow once",
            "yes allow",
            "yes allow it",
            "yes please",
            "yes do it",
            "do it",
            "grant",
            "approve",
            "approve step",
            "confirm",
            "yes approve",
            "yes confirm",
            "yes proceed",
            "go ahead",
            "proceed",
        }:
            handled = self._handle_checkpoint_voice_decision(approved=True)
            if handled is not None:
                return handled

        if clean_ctl in {
            "no",
            "nope",
            "nah",
            "don't",
            "dont",
            "don't allow",
            "dont allow",
            "not allow",
            "do not allow",
            "no don't allow",
            "no dont allow",
            "no cancel",
            "deny",
            "cancel",
            "cancel task",
            "abort",
            "reject",
            "decline",
            "stop",
            "stop task",
            "never mind",
        }:
            handled = self._handle_checkpoint_voice_decision(approved=False)
            if handled is not None:
                return handled

        if lower == "/plan" or lower.startswith("/plan "):
            goal = self._extract_arg(text, "/plan").strip()
            return self._start_task_plan(goal, event, fallback_ws)

        # Two-Mode Switcher (/mode voice | /mode text) & natural voice/text mode switching
        if lower == "/mode" or lower.startswith("/mode "):
            mode_arg = self._extract_arg(text, "/mode").strip().lower()
            return self._handle_interaction_mode_switch(mode_arg, text, event, fallback_ws)

        m_mode_nl = re.match(
            r"^(?:switch\s+to|enable|activate|turn\s+on|use|go\s+to|enter)\s+(voice|text)\s+mode[.!?]*$",
            lower,
        ) or re.match(r"^(voice|text)\s+mode(?:\s+on|\s+please)?[.!?]*$", lower)
        if m_mode_nl:
            return self._handle_interaction_mode_switch(m_mode_nl.group(1).lower(), text, event, fallback_ws)

        if re.match(r"^(?:disable|turn\s+off|exit|stop|leave)\s+voice\s+mode[.!?]*$", lower):
            return self._handle_interaction_mode_switch("text", text, event, fallback_ws)

        # Microphone Access, WASAPI Shared Mode & Concurrent App Conflict Inspector (/mic)
        if lower == "/mic" or lower.startswith("/mic "):
            mic_arg = self._extract_arg(text, "/mic").strip()
            return self._handle_mic_command(mic_arg, text, event, fallback_ws)

        if re.search(
            r"\b(?:who\s+is\s+using\s+(?:my\s+)?mic(?:rophone)?|other\s+app(?:s)?\s+(?:taking|using)\s+(?:my\s+)?mic(?:rophone)?|check\s+(?:my\s+)?mic(?:rophone)?(?:\s+access|\s+status)?|mic(?:rophone)?\s+status)\b",
            lower,
        ):
            return self._handle_mic_command("status", text, event, fallback_ws)

        if re.search(
            r"\b(?:release\s+(?:my\s+)?mic(?:rophone)?|free\s+(?:my\s+)?mic(?:rophone)?|disable\s+mic(?:rophone)?\s+for\s+other\s+app)\b",
            lower,
        ):
            return self._handle_mic_command("release", text, event, fallback_ws)

        m_nl_plan = re.match(
            r"^(?:plan\s+and\s+(?:run|execute|do)|step\s+by\s+step|workflow\s*:)\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if m_nl_plan and not event.metadata.get("task_plan_step") and self._task_planner is not None:
            return self._start_task_plan(m_nl_plan.group(1).strip(), event, fallback_ws)

        # Slash commands
        if lower == "/status" or lower.startswith("/status "):
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="status",
                response=self._status_response(),
                workspace_path=event.workspace_path,
            )

        if lower == "/plugins" or lower.startswith("/plugins "):
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="plugins",
                response=self._plugins_response(),
                workspace_path=event.workspace_path,
            )

        if lower == "/logs" or lower.startswith("/logs "):
            arg = self._extract_arg(text, "/logs")
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="logs",
                response=self._logs_response(arg),
                workspace_path=event.workspace_path,
            )

        if lower in {"/model", "/models"} or lower.startswith(("/model ", "/models ")):
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="model_status",
                response=self._models_response(),
                workspace_path=event.workspace_path,
            )

        # Live Online <-> Offline Model Switching via Orchestration Layer (Internship Guidelines #1 & #4)
        if lower == "/switch" or lower.startswith("/switch "):
            sw_arg = self._extract_arg(text, "/switch").strip().lower()
            return self._handle_model_routing_switch(sw_arg, text, event, fallback_ws)

        m_sw_nl = re.match(
            r"^(?:switch\s+to|use|enable|activate|go)\s+(offline|local|ollama|online|cloud|gemini|auto)(?:\s+(?:mode|model|models|ai|orchestration))?[.!?]*$",
            lower,
        )
        if m_sw_nl:
            return self._handle_model_routing_switch(m_sw_nl.group(1), text, event, fallback_ws)

        # Live Local vs Online Side-by-Side Model Orchestration Comparison (/compare)
        if lower == "/compare" or lower.startswith("/compare "):
            cmp_prompt = self._extract_arg(text, "/compare").strip()
            return self._handle_model_compare(cmp_prompt, text, event, fallback_ws)

        m_cmp_nl = re.match(
            r"^compare\s+(?:local\s+and\s+(?:online|cloud)|offline\s+and\s+online|models)(?:\s+(?:on|for|with))?\s*(.*)$",
            text,
            flags=re.IGNORECASE,
        )
        if m_cmp_nl:
            return self._handle_model_compare(m_cmp_nl.group(1).strip(), text, event, fallback_ws)

        # Multi-Agent Autonomous Coding & Visual RAG Debug Pipeline (/debug)
        if lower == "/debug" or lower.startswith("/debug "):
            dbg_q = self._extract_arg(text, "/debug").strip()
            return self._handle_multi_agent_debug(dbg_q, event, fallback_ws)

        # Stealth Visual RAG Research (YouTube, webpages, active screen)
        if lower == "/research" or lower.startswith("/research "):
            res_q = self._extract_arg(text, "/research").strip()
            return self._dispatch_and_track(
                "research_summarize",
                event,
                {
                    "intent": "research_summarize",
                    "user_request": res_q or "Summarize the active YouTube video or webpage on my screen.",
                    "target_path": fallback_ws,
                    "target_hwnd": event.target_hwnd or event.metadata.get("target_hwnd"),
                },
            )

        if re.match(
            r"^(?:debug\s+(?:my\s+screen|this\s+error|my\s+code|this\s+code)|fix\s+(?:this|my)\s+(?:screen\s+)?(?:code\s+)?error|run\s+multi[- ]?agent\s+debug)(.*)$",
            lower,
        ):
            return self._handle_multi_agent_debug(text, event, fallback_ws)

        if lower == "/ask" or lower.startswith("/ask "):
            raw_ask = self._extract_arg(text, "/ask")
            return self._handle_direct_ask(raw_ask, event, fallback_ws)

        if lower == "/snap" or lower.startswith("/snap "):
            raw_q = self._extract_arg(text, "/snap")
            snap_ev = event.model_copy(update={"trigger": "snap", "text": raw_q})
            return self._dispatch_and_track(
                "snap_help",
                snap_ev,
                {"intent": "snap_help", "target_path": fallback_ws},
            )

        if lower == "/kb" or lower.startswith("/kb "):
            kb_arg = self._extract_arg(text, "/kb")
            kb_lower = kb_arg.lower()
            if kb_lower == "save" or kb_lower.startswith("save "):
                note = kb_arg[4:].strip()
                return self._dispatch_and_track(
                    "visual_kb_save",
                    event,
                    {"intent": "visual_kb_save", "solution": note, "target_path": fallback_ws},
                )
            if kb_lower in {"list", "all", "show"}:
                kb_arg = ""
            elif kb_lower.startswith("search "):
                kb_arg = kb_arg[7:].strip()
            return self._dispatch_and_track(
                "visual_kb_search",
                event,
                {"intent": "visual_kb_search", "query": kb_arg, "target_path": fallback_ws},
            )

        if lower == "/explain" or lower.startswith("/explain "):
            img_arg = self._extract_arg(text, "/explain").strip().strip("\"'")
            return self._dispatch_and_track(
                "visual_explain_image",
                event,
                {
                    "intent": "visual_explain_image",
                    "image_path": img_arg or None,
                    "target_path": fallback_ws,
                },
            )

        if lower == "/ipynb" or lower.startswith("/ipynb "):
            nb_raw = self._extract_arg(text, "/ipynb")
            nb_path = self._resolve_dir_arg(nb_raw, fallback_ws) if nb_raw else None
            return self._dispatch_and_track(
                "ipynb_inspect",
                event,
                {
                    "intent": "ipynb_inspect",
                    "notebook_path": nb_path,
                    "target_path": fallback_ws,
                },
            )

        if lower == "/snip" or lower.startswith("/snip "):
            return self._dispatch_and_track(
                "clipboard_snip",
                event,
                {"intent": "clipboard_snip", "target_path": fallback_ws},
            )

        if lower == "/watch" or lower.startswith("/watch "):
            w_arg = self._extract_arg(text, "/watch").strip().lower()
            if w_arg in {"off", "false", "0", "stop", "disable"}:
                enabled = False
            elif w_arg in {"on", "true", "1", "start", "enable"}:
                enabled = True
            else:
                cb = self._registry.get_agent("code_buddy")
                sw = getattr(cb, "screen_watcher", None) if cb is not None else None
                enabled = not bool(getattr(sw, "is_watching", False))
            return self._dispatch_and_track(
                "watch_mode_toggle",
                event,
                {"intent": "watch_mode_toggle", "enabled": enabled, "target_path": fallback_ws},
            )

        if lower == "/digest" or lower.startswith("/digest "):
            d_arg = self._extract_arg(text, "/digest").strip()
            d_lower = d_arg.lower()
            if d_lower in {"clear", "ack", "read", "reset"}:
                return self._dispatch_and_track(
                    "afk_clear",
                    event,
                    {"intent": "afk_clear", "target_path": fallback_ws},
                )
            if d_lower.startswith("ask "):
                q = d_arg[4:].strip()
                return self._dispatch_and_track(
                    "afk_qa",
                    event,
                    {"intent": "afk_qa", "query": q, "target_path": fallback_ws},
                )
            if d_arg and d_lower not in {"show", "list"}:
                return self._dispatch_and_track(
                    "afk_qa",
                    event,
                    {"intent": "afk_qa", "query": d_arg, "target_path": fallback_ws},
                )
            return self._dispatch_and_track(
                "afk_digest",
                event,
                {"intent": "afk_digest", "target_path": fallback_ws},
            )

        if lower == "/notify" or lower.startswith("/notify "):
            raw_n = self._extract_arg(text, "/notify").strip()
            if not raw_n:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=text,
                    intent="notification_ingest",
                    response=AgentResponse(
                        message="Usage: `/notify [info|success|warning|error|critical] <title> | <body>`",
                        agent_id="coordinator",
                        trace=["Coordinator: Missing /notify payload"],
                        ok=False,
                    ),
                )
            parts = raw_n.split(None, 1)
            sev = "info"
            remainder = raw_n
            if parts and parts[0].lower() in {"info", "success", "warning", "error", "critical"}:
                sev = parts[0].lower()
                remainder = parts[1].strip() if len(parts) > 1 else ""
            if "|" in remainder:
                n_title, n_body = [p.strip() for p in remainder.split("|", 1)]
            else:
                n_title, n_body = remainder.strip(), ""
            return self._dispatch_and_track(
                "notification_ingest",
                event,
                {
                    "intent": "notification_ingest",
                    "target_path": fallback_ws,
                    "notification": {
                        "source": "script",
                        "severity": sev,
                        "title": n_title or "Sidekick Alert",
                        "body": n_body,
                    },
                },
            )

        if lower == "/afk" or lower.startswith("/afk "):
            raw_sec = self._extract_arg(text, "/afk").strip()
            away_sec = 600.0
            if raw_sec:
                try:
                    away_sec = max(1.0, float(raw_sec))
                except ValueError:
                    pass
            afk_ev = event.model_copy(
                update={"trigger": "afk", "text": "Simulated AFK return", "metadata": {**event.metadata, "away_seconds": away_sec}}
            )
            return self.handle(afk_ev)

        if lower == "/voice" or lower.startswith("/voice "):
            spoken_arg = self._extract_arg(text, "/voice").strip()
            v_ev = event.model_copy(update={"trigger": "voice", "text": spoken_arg})
            return self.handle(v_ev)

        if lower == "/gmail" or lower.startswith("/gmail "):
            g_arg = self._extract_arg(text, "/gmail").strip()
            return self._handle_gmail_slash(g_arg, event, fallback_ws)

        if lower in {"/drive", "/gdrive"} or lower.startswith(("/drive ", "/gdrive ")):
            prefix = "/gdrive" if lower.startswith("/gdrive") else "/drive"
            gd_arg = self._extract_arg(text, prefix).strip()
            return self._handle_gdrive_slash(gd_arg, event, fallback_ws)

        if lower in {"/gh", "/github"} or lower.startswith(("/gh ", "/github ")):
            prefix = "/github" if lower.startswith("/github") else "/gh"
            gh_arg = self._extract_arg(text, prefix).strip()
            return self._handle_github_slash(gh_arg, event, fallback_ws)

        if (
            lower in {"/fs", "/files", "/explorer"}
            or lower.startswith(("/fs ", "/files ", "/explorer "))
        ):
            prefix = "/explorer" if lower.startswith("/explorer") else ("/files" if lower.startswith("/files") else "/fs")
            fs_arg = self._extract_arg(text, prefix).strip()
            return self._handle_filesystem_slash(fs_arg, event, fallback_ws)

        if lower == "/apps" or lower.startswith("/apps "):
            flt = self._extract_arg(text, "/apps").strip("\"'")
            return self._dispatch_and_track(
                "app_list",
                event,
                {"intent": "app_list", "filter": flt},
            )

        if lower == "/find" or lower.startswith("/find "):
            query = self._extract_arg(text, "/find").strip("\"'")
            return self._dispatch_and_track(
                "pc_search",
                event,
                {"intent": "pc_search", "query": query},
            )

        if lower.startswith("/in ") or lower.startswith("/do "):
            parsed_slash = parse_universal_command(
                text,
                registry=self._get_action_registry(),
                catalog=self._get_catalog(),
            )
            if parsed_slash is not None:
                return self._dispatch_and_track(
                    "universal_action",
                    event,
                    {"intent": "universal_action", "action": parsed_slash},
                )
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="universal_action",
                response=AgentResponse(
                    message="Usage: `/in <app> <open|play|search> <target>`, e.g. `/in brave open youtube` or `/in spotify play blinding lights`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Invalid /in syntax"],
                    ok=False,
                ),
            )

        if lower == "/use" or lower.startswith("/use "):
            arg = self._extract_arg(text, "/use")
            resp = self._use_workspace(arg, fallback_ws)
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="workspace_use",
                response=resp,
                workspace_path=resp.metadata.get("workspace_path"),
            )

        if lower == "/recent" or lower.startswith("/recent "):
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="workspace_recent",
                response=self._recent_response(),
                workspace_path=event.workspace_path,
            )

        if lower == "/tree" or lower.startswith("/tree "):
            raw_arg = self._extract_arg(text, "/tree")
            path = self._resolve_dir_arg(raw_arg, fallback_ws) if raw_arg else fallback_ws
            return self._dispatch_and_track(
                "workspace_tree",
                event,
                {"intent": "workspace_tree", "target_path": path},
            )

        if lower == "/advise" or lower.startswith("/advise "):
            raw_arg = self._extract_arg(text, "/advise")
            path = self._resolve_dir_arg(raw_arg, fallback_ws) if raw_arg else fallback_ws
            return self._dispatch_and_track(
                "workspace_advise",
                event,
                {"intent": "workspace_advise", "target_path": path},
            )

        if lower == "/git" or lower.startswith("/git "):
            raw_arg = self._extract_arg(text, "/git")
            path = self._resolve_dir_arg(raw_arg, fallback_ws) if raw_arg else fallback_ws
            return self._dispatch_and_track(
                "git_summary",
                event,
                {"intent": "git_summary", "target_path": path},
            )

        if lower == "/open" or lower.startswith("/open "):
            rest = self._extract_arg(text, "/open")
            intent, ctx = self._classify_open_request(rest, fallback_ws)
            return self._dispatch_and_track(intent, event, ctx)

        if lower == "/mkdir" or lower.startswith("/mkdir "):
            rest = self._extract_arg(text, "/mkdir")
            target, open_in = self._parse_mkdir_args(rest, fallback_ws)
            if not target:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=text,
                    intent="workspace_mkdir",
                    response=AgentResponse(
                        message="Specify a folder path or name, e.g. `/mkdir lab --open cursor`.",
                        agent_id="coordinator",
                        trace=["Coordinator: Missing folder path"],
                        ok=False,
                    ),
                )
            return self._dispatch_and_track(
                "workspace_mkdir",
                event,
                {"intent": "workspace_mkdir", "target_path": target, "open_in": open_in},
            )

        if lower == "/scaffold" or lower.startswith("/scaffold "):
            rest = self._extract_arg(text, "/scaffold")
            target, template, open_in = self._parse_scaffold_args(rest, fallback_ws)
            if not target:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=text,
                    intent="workspace_scaffold",
                    response=AgentResponse(
                        message=(
                            "Specify a project path/name, e.g. `/scaffold vision-lab --template python --open cursor` "
                            "or `/scaffold D:\\winterintern\\ml-app --template ml`."
                        ),
                        agent_id="coordinator",
                        trace=["Coordinator: Missing scaffold target"],
                        ok=False,
                    ),
                )
            return self._dispatch_and_track(
                "workspace_scaffold",
                event,
                {
                    "intent": "workspace_scaffold",
                    "target_path": target,
                    "template": template,
                    "open_in": open_in,
                },
            )

        if lower == "/paste" or lower.startswith("/paste "):
            payload = self._extract_arg(text, "/paste")
            return self._dispatch_and_track(
                "ui_insert_text",
                event,
                {
                    "intent": "ui_insert_text",
                    "text": payload,
                    "target_hwnd": event.target_hwnd or event.metadata.get("target_hwnd"),
                },
            )

        if lower == "/touch" or lower.startswith("/touch ") or lower.startswith("/newfile "):
            prefix = "/touch" if lower.startswith("/touch") else "/newfile"
            rest = self._extract_arg(text, prefix)
            target, open_in = self._parse_mkdir_args(rest, fallback_ws)
            if not target:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=text,
                    intent="workspace_create_file",
                    response=AgentResponse(
                        message="Specify a file path or name, e.g. `/touch notes.md` or `/touch D:\\todo.txt --open notepad`.",
                        agent_id="coordinator",
                        trace=["Coordinator: Missing file path"],
                        ok=False,
                    ),
                )
            return self._dispatch_and_track(
                "workspace_create_file",
                event,
                {"intent": "workspace_create_file", "target_path": target, "content": "", "open_in": open_in},
            )

        if lower.startswith("/teach "):
            rest = self._extract_arg(text, "/teach")
            m_teach = re.match(r"^(.+?)\s*(?:->|=>|=)\s*(.+)$", rest)
            if not m_teach:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=text,
                    intent="learn_phrase",
                    response=AgentResponse(
                        message="Usage: `/teach chill mode -> open spotify` or say `when I say chill mode, play blinding lights in spotify`.",
                        agent_id="coordinator",
                        trace=["Coordinator: Invalid /teach syntax"],
                        ok=False,
                    ),
                )
            ok_teach, msg_teach = self._semantic_router.phrase_store.teach(m_teach.group(1), m_teach.group(2))
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="learn_phrase",
                response=AgentResponse(
                    message=msg_teach,
                    agent_id="coordinator",
                    trace=["SemanticRouter: Learned custom phrase"],
                    ok=ok_teach,
                ),
            )

        if lower == "/phrases" or lower.startswith("/phrases "):
            items = self._semantic_router.phrase_store.list_all()
            if not items:
                msg = "No custom phrases taught yet. Try `when I say chill mode, play lofi beats` or `/teach <phrase> -> <command>`."
            else:
                lines = ["**Learned Custom Phrases:**"] + [f"• `{k}` → `{v}`" for k, v in sorted(items.items())]
                msg = "\n".join(lines)
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="list_phrases",
                response=AgentResponse(message=msg, agent_id="coordinator", trace=["SemanticRouter: Listed learned phrases"]),
            )

        if lower.startswith("/unlearn "):
            phrase = self._extract_arg(text, "/unlearn")
            removed = self._semantic_router.phrase_store.forget(phrase)
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="forget_phrase",
                response=AgentResponse(
                    message=f"Forgot custom phrase `{phrase}`." if removed else f"No learned phrase matched `{phrase}`.",
                    agent_id="coordinator",
                    trace=["SemanticRouter: Forget phrase"],
                    ok=removed,
                ),
            )

        # Natural teaching phrasing ("when I say chill mode, play lofi beats" / "remember that study time means open vscode")
        m_nl_teach = re.match(
            r"^(?:when\s+i\s+say|whenever\s+i\s+say|remember\s+that)\s+[\"']?(.+?)[\"']?\s*(?:,|means|do|run|->)\s*(.+)$",
            text,
            flags=re.I,
        )
        if m_nl_teach:
            ok_t, msg_t = self._semantic_router.phrase_store.teach(m_nl_teach.group(1), m_nl_teach.group(2))
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent="learn_phrase",
                response=AgentResponse(
                    message=msg_t,
                    agent_id="coordinator",
                    trace=["SemanticRouter: Learned custom phrase"],
                    ok=ok_t,
                ),
            )

        # Conversational greetings, thanks, and capability questions
        smalltalk = match_conversational_smalltalk(text)
        if smalltalk is not None:
            st_intent, st_msg = smalltalk
            return self._record_turn(
                trigger=event.trigger,
                user_text=text,
                intent=st_intent,
                response=AgentResponse(
                    message=st_msg,
                    agent_id="coordinator",
                    trace=[f"NLP: Conversational -> {st_intent}"],
                ),
                workspace_path=event.workspace_path,
            )

        # Multi-clause & goal/reason splitting ("I want to make a web app, so open vscode", "open brave, then open spotify")
        reason_ctx, clauses = extract_reason_and_clauses(text)
        if len(clauses) > 1:
            if self._should_use_task_planner(clauses, text, event):
                return self._start_task_plan(text, event, fallback_ws)
            return self._execute_multi_clause(clauses, event, fallback_ws)

        resp = self._handle_single_nl_clause(clauses[0], event, fallback_ws, original_text=text)
        if reason_ctx:
            resp.trace = [f"NLP: Context understood ('{reason_ctx[:48]}')", *resp.trace]
        return resp

    def _execute_multi_clause(
        self, clauses: list[str], event: AgentEvent, fallback_ws: str
    ) -> AgentResponse:
        """Execute a safe sequence of independent human clauses, pausing cleanly on Tier 1 confirmation."""
        step_messages: list[str] = []
        combined_trace: list[str] = [f"NLP: Multi-step sequence ({len(clauses)} steps)"]
        overall_ok = True
        pending_proposal = None
        last_ws = fallback_ws

        for idx, clause in enumerate(clauses, start=1):
            sub_event = event.model_copy(update={"text": clause, "workspace_path": last_ws})
            sub_resp = self._handle_single_nl_clause(clause, sub_event, last_ws, original_text=clause)
            step_messages.append(f"**Step {idx}:** {sub_resp.message}")
            combined_trace.extend(sub_resp.trace)
            if sub_resp.metadata.get("workspace_path"):
                last_ws = str(sub_resp.metadata["workspace_path"])
            if sub_resp.proposal is not None:
                pending_proposal = sub_resp.proposal
                if idx < len(clauses):
                    remaining = "; ".join(clauses[idx:])
                    step_messages.append(f"*Paused for your confirmation before continuing (`{remaining}`).*")
                break
            if not sub_resp.ok:
                overall_ok = False
                break

        return AgentResponse(
            message="\n\n".join(step_messages),
            agent_id="coordinator",
            trace=combined_trace,
            proposal=pending_proposal,
            ok=overall_ok,
            metadata={"workspace_path": last_ws, "multi_step_count": len(step_messages)},
        )

    def _handle_single_nl_clause(
        self,
        clause: str,
        event: AgentEvent,
        fallback_ws: str,
        *,
        original_text: str,
        _from_learned: bool = False,
    ) -> AgentResponse:
        """Route a single natural-language human clause using semantic NLU + Stage 2 upgrade seam."""
        text = clause.strip()
        if not _from_learned:
            learned_cmd = self._semantic_router.phrase_store.match(text)
            if learned_cmd:
                resp = self._handle_single_nl_clause(
                    learned_cmd,
                    event,
                    fallback_ws,
                    original_text=original_text,
                    _from_learned=True,
                )
                resp.trace = [f"SemanticRouter: Learned phrase -> '{learned_cmd}'", *resp.trace]
                return resp

        norm_text = normalize_human_input(text)
        norm_lower = norm_text.lower()

        # 1. Natural-language project scaffolding (order-independent + "on D drive" support)
        if any(
            k in norm_lower
            for k in (
                "scaffold",
                "create python project",
                "create a python project",
                "make python project",
                "make a python project",
                "make a new python project",
                "build a python project",
                "set up a python project",
                "new python project",
                "create ml project",
                "create an ml project",
                "make an ml project",
                "make ml project",
                "build an ml project",
                "set up an ml project",
                "new ml project",
                "create web project",
                "create a web project",
                "make a web project",
                "make web project",
                "build a web project",
                "set up a web project",
                "new web project",
                "init project",
            )
        ):
            target, template, open_in = self._parse_nl_scaffold(norm_text, fallback_ws)
            if not target:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent="workspace_scaffold",
                    response=AgentResponse(
                        message="Sure — what would you like to name the project? For example: `create a python project called vision-lab on D drive`.",
                        agent_id="coordinator",
                        trace=["Coordinator: Missing project name for scaffold"],
                        ok=False,
                    ),
                )
            return self._dispatch_and_track(
                "workspace_scaffold",
                event,
                {
                    "intent": "workspace_scaffold",
                    "target_path": target,
                    "template": template,
                    "open_in": open_in,
                },
            )

        # 1b. Google Drive natural-language intents (checked before local create/mkdir when "google drive" / "gdrive" / "my drive" is named)
        if self._registry.resolve_intent("gdrive_list") is not None:
            gd_early = self._match_gdrive_nl(norm_text, original_text, fallback_ws)
            if gd_early is not None:
                gd_intent, gd_ctx = gd_early
                return self._dispatch_and_track(gd_intent, event, gd_ctx)

        # 2. Natural-language file creation ("create a file notes.md on D drive",
        #    "make a file name python.ipynb and open in vscode in d drive", "touch app.py")
        create_file_ctx = parse_create_file_intent(
            norm_text,
            fallback_ws,
            self._detect_app,
            pc_search=self._get_pc_search(),
            writable_fallback=self._writable_fallback(fallback_ws),
        )
        if create_file_ctx is not None:
            target_str = str(create_file_ctx.get("target_path") or "")
            pol = self._get_policy()
            # If user explicitly targets a Level 1 personal folder (Desktop/Downloads/Documents/...)
            # outside PolicyEngine's D:\-only root and FileSystemAgent is enabled, route through FileSystemAgent!
            if (
                target_str
                and pol is not None
                and self._registry.resolve_intent("fs_create_file") is not None
                and not pol.validate_path(target_str, allow_read_roots=False)[0]
            ):
                fs_ag = self._registry.get_agent("filesystem")
                fs_pol = getattr(fs_ag, "policy", None) if fs_ag is not None else None
                if fs_pol is not None:
                    ev_dec = fs_pol.evaluate("create", target_str)
                    if ev_dec.level.value != "level_3_blocked":
                        return self._dispatch_and_track(
                            "fs_create_file",
                            event,
                            {
                                "intent": "fs_create_file",
                                "path": target_str,
                                "content": str(create_file_ctx.get("content") or ""),
                                "open_in": create_file_ctx.get("open_in"),
                            },
                        )
            return self._dispatch_and_track("workspace_create_file", event, create_file_ctx)

        # 3. Natural-language safe rename ("rename old.txt to new.txt")
        rename_ctx = parse_rename_intent(norm_text, fallback_ws)
        if rename_ctx is not None:
            return self._dispatch_and_track("workspace_rename", event, rename_ctx)

        if any(
            k in norm_lower
            for k in (
                "advise structure",
                "structure advice",
                "suggest structure",
                "suggest layout",
                "how should i organize",
                "organize folder",
                "organize this project",
                "organize my project",
            )
        ):
            loc, _ = extract_drive_or_location(norm_text, fallback_ws=fallback_ws)
            path = loc or fallback_ws
            return self._dispatch_and_track(
                "workspace_advise",
                event,
                {"intent": "workspace_advise", "target_path": path},
            )

        if any(
            k in norm_lower
            for k in (
                "create folder",
                "create a folder",
                "create a new folder",
                "make folder",
                "make a folder",
                "make a new folder",
                "new folder",
                "mkdir",
                "create directory",
                "create a directory",
                "make directory",
                "make a directory",
            )
        ):
            target, open_in = self._parse_nl_mkdir(norm_text, fallback_ws)
            if not target:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent="workspace_mkdir",
                    response=AgentResponse(
                        message="Sure — what should I call the new folder? For example: `create a folder called vision-lab on D drive`.",
                        agent_id="coordinator",
                        trace=["Coordinator: Missing folder name"],
                        ok=False,
                    ),
                )
            return self._dispatch_and_track(
                "workspace_mkdir",
                event,
                {"intent": "workspace_mkdir", "target_path": target, "open_in": open_in},
            )

        if any(
            k in norm_lower
            for k in ("git diff", "git status", "repo status", "summarize diff", "commit draft", "commit message")
        ):
            loc, _ = extract_drive_or_location(norm_text, fallback_ws=fallback_ws)
            path = loc or fallback_ws
            return self._dispatch_and_track(
                "git_summary",
                event,
                {"intent": "git_summary", "target_path": path},
            )

        if any(k in norm_lower for k in ("tree", "list files", "show folder", "directory structure")):
            loc, _ = extract_drive_or_location(norm_text, fallback_ws=fallback_ws)
            path = loc or fallback_ws
            return self._dispatch_and_track(
                "workspace_tree",
                event,
                {"intent": "workspace_tree", "target_path": path},
            )

        if any(k in norm_lower for k in ("show status", "system status", "sidekick status")):
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="status",
                response=self._status_response(),
            )

        if any(k in norm_lower for k in ("list plugins", "show plugins", "active plugins")):
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="plugins",
                response=self._plugins_response(),
            )

        if any(k in norm_lower for k in ("show logs", "audit logs", "recent logs")):
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="logs",
                response=self._logs_response(""),
            )

        if any(
            k in norm_lower
            for k in (
                "list apps",
                "show apps",
                "available apps",
                "discovered apps",
                "what apps can you open",
                "which apps can you open",
            )
        ):
            return self._dispatch_and_track(
                "app_list",
                event,
                {"intent": "app_list", "filter": ""},
            )

        if any(k in norm_lower for k in ("recent workspaces", "show recent workspaces", "workspace history")):
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="workspace_recent",
                response=self._recent_response(),
            )

        m_use_nl = re.match(r"^(?:switch|set|use)\s+workspace\s+(?:to\s+)?(.+)$", norm_text, flags=re.I)
        if m_use_nl:
            raw_ws = m_use_nl.group(1).strip()
            loc_ws, _ = extract_drive_or_location(raw_ws, fallback_ws=fallback_ws)
            resp = self._use_workspace(loc_ws or raw_ws, fallback_ws)
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="workspace_use",
                response=resp,
                workspace_path=resp.metadata.get("workspace_path"),
            )

        # Conversational human developer intents ("what changed in git?", "what's on D drive?", etc.)
        nat_dev = match_natural_developer_intent(norm_text)
        if nat_dev is not None:
            nat_intent, nat_arg = nat_dev
            if nat_intent == "status":
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent="status",
                    response=self._status_response(),
                )
            if nat_intent == "app_list":
                return self._dispatch_and_track("app_list", event, {"intent": "app_list", "filter": ""})
            if nat_intent == "workspace_use" and nat_arg:
                loc_ws, _ = extract_drive_or_location(nat_arg, fallback_ws=fallback_ws)
                resp = self._use_workspace(loc_ws or nat_arg, fallback_ws)
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent="workspace_use",
                    response=resp,
                    workspace_path=resp.metadata.get("workspace_path"),
                )
            loc_nat, _ = extract_drive_or_location(norm_text, fallback_ws=fallback_ws)
            target_p = (
                loc_nat
                or (self._resolve_dir_arg(nat_arg, fallback_ws) if nat_arg else fallback_ws)
            )
            return self._dispatch_and_track(
                nat_intent,
                event,
                {"intent": nat_intent, "target_path": target_p},
            )

        # File Explorer & File System Agent natural-language intents (active only when filesystem agent is enabled)
        if self._registry.resolve_intent("fs_drives") is not None:
            fs_match = self._match_filesystem_nl(norm_text, original_text, fallback_ws)
            if fs_match is not None:
                fs_intent, fs_ctx = fs_match
                return self._dispatch_and_track(fs_intent, event, fs_ctx)

        # GitHub CLI natural-language intents (active only when github agent is enabled)
        if self._registry.resolve_intent("github_repos") is not None:
            gh_match = self._match_github_nl(norm_text, original_text, fallback_ws)
            if gh_match is not None:
                gh_intent, gh_ctx = gh_match
                return self._dispatch_and_track(gh_intent, event, gh_ctx)

        # Gmail read-only integration natural-language intents (active only when gmail agent is enabled)
        if self._registry.resolve_intent("gmail_list") is not None:
            g_match = self._match_gmail_nl(norm_text, original_text)
            if g_match is not None:
                g_intent, g_ctx = g_match
                return self._dispatch_and_track(g_intent, event, g_ctx)

        # Visual RAG Research natural-language intents (active only when research agent is enabled)
        if self._registry.resolve_intent("research_summarize") is not None:
            if looks_like_research_request(original_text) or looks_like_research_request(norm_text):
                return self._dispatch_and_track(
                    "research_summarize",
                    event,
                    {
                        "intent": "research_summarize",
                        "user_request": original_text,
                        "target_path": fallback_ws,
                        "target_hwnd": event.target_hwnd or event.metadata.get("target_hwnd"),
                    },
                )

        # Part 3 Visual Code Buddy & Visual KB natural-language intents (active only when code_buddy is enabled)
        if self._registry.resolve_intent("snap_help") is not None:
            p3_match = self._match_part3_visual_nl(norm_text, original_text, fallback_ws)
            if p3_match is not None:
                p3_intent, p3_ctx = p3_match
                p3_ev = (
                    event.model_copy(update={"trigger": "snap", "text": original_text})
                    if p3_intent == "snap_help"
                    else event
                )
                return self._dispatch_and_track(p3_intent, p3_ev, p3_ctx)

        # Part 4 AFK Digest & Notification Q&A natural-language intents (active only when afk_digest is enabled)
        if self._registry.resolve_intent("afk_digest") is not None:
            p4_match = self._match_part4_afk_nl(norm_text, original_text, fallback_ws)
            if p4_match is not None:
                p4_intent, p4_ctx = p4_match
                return self._dispatch_and_track(p4_intent, event, p4_ctx)

        # 4. Explicit universal structured patterns ("in brave, open youtube", "open brave and search X")
        universal = parse_universal_command(
            norm_text,
            registry=self._get_action_registry(),
            catalog=self._get_catalog(),
        )
        if universal is not None:
            return self._dispatch_and_track(
                "universal_action",
                event,
                {"intent": "universal_action", "action": universal},
            )

        # 5. Order-independent semantic slot parser ("play X in spotify", "spotify play X", "play X",
        #    "brave open youtube", "search python", "bluetooth settings", "open D drive", "open downloads")
        semantic_hit = parse_order_independent_action(
            norm_text,
            registry=self._get_action_registry(),
            catalog=self._get_catalog(),
            fallback_ws=fallback_ws,
        )
        if semantic_hit is not None:
            sem_intent, sem_ctx = semantic_hit
            return self._dispatch_and_track(sem_intent, event, sem_ctx)

        # 6. Natural PC / File Explorer / D-drive file search
        m_exp_search = re.match(
            r"^(?:open\s+file\s+explorer\s+and\s+)?search\s+(?:for\s+)?(.+?)\s+(?:in|using|via)\s+(?:windows\s+)?(?:file\s+)?explorer[?.!]*$",
            norm_text,
            flags=re.I,
        )
        if m_exp_search:
            q_exp = m_exp_search.group(1).strip().strip("\"'")
            matched_p = self._search_pc_path_global(q_exp, fallback_ws)
            if matched_p:
                return self._dispatch_and_track(
                    "workspace_open",
                    event,
                    {"intent": "workspace_open", "target_path": matched_p, "app_name": "explorer"},
                )
            return self._dispatch_and_track("pc_search", event, {"intent": "pc_search", "query": q_exp})

        m_find_nl = (
            re.match(
                r"^search\s+(?:(?:my|the)\s+)?(?:pc|computer|laptop|files|folders|d\s+drive|drive\s+d)\s+(?:for\s+)?(.+?)[?.!]*$",
                norm_text,
                flags=re.I,
            )
            or re.match(
                r"^(?:find|locate)\s+(?:(?:the|my|a)\s+)?(?:(?:file|folder|app|document|doc)\s+)?(?:(?:called|named)\s+)?(.+?)(?:\s+(?:on|in)\s+(?:(?:my|the)\s+)?(?:pc|computer|d\s+drive|drive\s+d))?[?.!]*$",
                norm_text,
                flags=re.I,
            )
            or re.match(
                r"^where\s+is\s+(?:(?:the|my)\s+)?(.+?)[?.!]*$",
                norm_text,
                flags=re.I,
            )
        )
        if m_find_nl:
            query = m_find_nl.group(1).strip().strip("\"'")
            return self._dispatch_and_track(
                "pc_search",
                event,
                {"intent": "pc_search", "query": query},
            )

        # Catch multi-clause "open <app> and <unsupported action>" (e.g. "open whatsapp and text rahul...")
        m_multi_open = re.match(
            r"^(?:open|launch|start)\s+(.+?)\s+(?:and|then)\s+(.+)$",
            norm_text,
            flags=re.I,
        )
        if m_multi_open:
            raw_joined = f"{m_multi_open.group(1)} and {m_multi_open.group(2)}"
            exists_on_disk = False
            try:
                exists_on_disk = (Path(fallback_ws) / raw_joined).exists()
            except OSError:
                exists_on_disk = False
            if not exists_on_disk:
                reason_tag, limit_msg = explain_out_of_limits(original_text)
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent=reason_tag,
                    response=AgentResponse(
                        message=limit_msg,
                        agent_id="coordinator",
                        trace=[f"NLP: Out of Part 1 limits ({reason_tag})"],
                        ok=False,
                    ),
                )

        m_open_nl = re.match(
            r"^(?:open|launch|start)\s+(.+)$",
            norm_text,
            flags=re.I,
        )
        if m_open_nl:
            intent, ctx = self._classify_open_request(m_open_nl.group(1).strip(), fallback_ws)
            return self._dispatch_and_track(intent, event, ctx)

        # Hard safety/out-of-limits guard before semantic fallback so destructive/messaging/vision/playback
        # requests never get misrouted by incidental word overlap ("laptop", "spotify", "volume", "discord").
        pre_limit_tag, pre_limit_msg = explain_out_of_limits(original_text)
        if pre_limit_tag in {
            "limit_messaging",
            "limit_destructive",
            "limit_vision_part3",
            "limit_system_control",
            "limit_in_app_ui",
        }:
            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent=pre_limit_tag,
                response=AgentResponse(
                    message=pre_limit_msg,
                    agent_id="coordinator",
                    trace=[f"NLP: Out of Part 1 limits ({pre_limit_tag})"],
                    ok=False,
                ),
            )

        # 7. Stage 1 CPU Semantic Intent Router + Entity Extraction (out-of-the-box phrasings!)
        sem = self._semantic_router.analyze(
            original_text,
            catalog=self._get_catalog(),
            registry=self._get_action_registry(),
        )
        if sem.route_tier == "direct" and sem.top_intent:
            built = build_action_from_semantic_route(
                sem,
                raw_text=original_text,
                catalog=self._get_catalog(),
                fallback_ws=fallback_ws,
            )
            if built is not None:
                sem_intent, sem_ctx = built
                if sem_intent == "status":
                    resp = self._status_response()
                    resp.trace = [
                        f"SemanticRouter: {sem.top_intent} ({int(sem.confidence * 100)}%, {sem.embedder_id})",
                        *resp.trace,
                    ]
                    return self._record_turn(
                        trigger=event.trigger,
                        user_text=original_text,
                        intent="status",
                        response=resp,
                    )
                resp = self._dispatch_and_track(sem_intent, event, sem_ctx)
                resp.trace = [
                    f"SemanticRouter: {sem.top_intent} ({int(sem.confidence * 100)}%, {sem.embedder_id})",
                    *resp.trace,
                ]
                return resp

        # 8. Stage 2 Seam: Unified AI Command Bridge for BOTH Voice Mode and Text Mode!
        #    Gives Text Mode and Voice Mode identical global non-hardcoded intelligence while
        #    preserving Part 2 ambiguous intent refinement (`sem.route_tier == "ambiguous"`).
        is_voice_turn = (
            event.trigger == "voice"
            or event.metadata.get("origin_trigger") == "voice"
            or event.metadata.get("interaction_mode") == "voice"
        )
        has_research_agent = self._registry.resolve_intent("research_summarize") is not None
        may_be_creative_research = has_research_agent and bool(
            re.search(
                r"\b(?:youtube|video|lecture|tutorial|watching|playing|tab|webpage|web\s+page|article|"
                r"notes?|flashcards?|quiz|takeaways?|recap|cheat\s*sheet|screen|currently\s+open)\b",
                original_text,
                flags=re.IGNORECASE,
            )
        )
        pre_qa_tag, _ = explain_out_of_limits(original_text)
        has_action_keywords = (
            pre_qa_tag != "limit_llm_part2"
            and "?" not in original_text
            and bool(
                re.search(
                    r"\b(?:open|launch|start|create|make|new|find|search|locate|move|copy|rename|organize|"
                    r"backup|zip|unzip|extract|folder|directory|file|drive|upload|download|share|mail|email|"
                    r"gmail|inbox|github|repo|issue|pr|pull|push|git|play|music|spotify|youtube|browser|"
                    r"tab|vscode|explorer|summary|summarize|notes|snap|screen|inspect|workspace)\b",
                    original_text,
                    flags=re.IGNORECASE,
                )
            )
        )
        looks_actionable_text = sem.route_tier != "ambiguous" and has_action_keywords
        if (
            self._model_router is not None
            and (is_voice_turn or may_be_creative_research or looks_actionable_text)
            and not event.metadata.get("ai_command_mapped")
        ):
            bridged_resp = self._try_ai_voice_command_bridge(original_text, event, fallback_ws)
            if bridged_resp is not None:
                return bridged_resp

        if self._model_router is not None:
            is_open_ended_qa = (
                sem.route_tier != "ambiguous"
                and (pre_qa_tag == "limit_llm_part2" or "?" in original_text)
            )
            if is_open_ended_qa:
                task_type = self._classify_llm_task(original_text)
                m_resp = self._model_router.infer(
                    ModelRequest(
                        task_type=task_type,  # type: ignore[arg-type]
                        prompt=original_text,
                        folder_path=fallback_ws,
                        mode=event.mode,
                        candidate_intents=sem.candidates,
                        extracted_entities=sem.entities,
                        history=self.get_history(5),
                    )
                )
            else:
                m_resp = self._model_router.refine_route(
                    original_text,
                    sem,
                    mode=event.mode,
                    folder_path=fallback_ws,
                    history=self.get_history(5),
                )
            if m_resp.refined_intent:
                refined_sem = sem.model_copy(update={"top_intent": m_resp.refined_intent, "route_tier": "direct"})
                built_ref = build_action_from_semantic_route(
                    refined_sem,
                    raw_text=original_text,
                    catalog=self._get_catalog(),
                    fallback_ws=fallback_ws,
                )
                if built_ref is not None:
                    r_intent, r_ctx = built_ref
                    resp = self._dispatch_and_track(r_intent, event, r_ctx)
                    resp.model_used = m_resp.model_used
                    resp.is_local = m_resp.is_local
                    resp.routing_reason = m_resp.routing_reason
                    resp.redactions_applied = m_resp.redactions_applied
                    resp.trace = [
                        f"Part2 ModelRouter ({m_resp.model_used}): Refined -> {m_resp.refined_intent}",
                        *resp.trace,
                    ]
                    return resp

            # If ambiguous refine_route returned no refined_intent on an actionable Text Mode request,
            # run the exact same AI Command Bridge as Voice Mode for 100% Text/Voice parity!
            if has_action_keywords and not event.metadata.get("ai_command_mapped"):
                bridged_fallback = self._try_ai_voice_command_bridge(original_text, event, fallback_ws)
                if bridged_fallback is not None:
                    return bridged_fallback

            return self._record_turn(
                trigger=event.trigger,
                user_text=original_text,
                intent="part2_model_response",
                response=AgentResponse(
                    message=m_resp.text,
                    agent_id="coordinator",
                    trace=[
                        f"SemanticRouter: Top={sem.top_intent} ({int(sem.confidence * 100)}%)",
                        f"Part2 ModelRouter: {m_resp.model_used} ({m_resp.routing_reason})",
                    ],
                    model_used=m_resp.model_used,
                    is_local=m_resp.is_local,
                    routing_reason=m_resp.routing_reason,
                    redactions_applied=m_resp.redactions_applied,
                    ok=(m_resp.model_used != "unavailable"),
                    metadata={
                        "semantic_candidates": [c.model_dump() for c in sem.candidates],
                        "extracted_entities": sem.entities.model_dump(),
                    },
                ),
            )

        # 9. Part 1 Ambiguous Semantic Clarification (asks cleanly when unsure instead of guessing wrong)
        # Do not override clear open-ended LLM Q&A questions with weak ambiguous guesses.
        fallback_limit_tag, fallback_limit_msg = explain_out_of_limits(original_text)
        if sem.route_tier == "ambiguous" and fallback_limit_tag != "limit_llm_part2":
            actionable = [c for c in sem.candidates if not c.is_out_of_limits and c.score >= 0.46][:2]
            if actionable:
                hints, quick_chips = self._format_ambiguous_suggestions(actionable, sem.entities)
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=original_text,
                    intent="semantic_clarification",
                    response=AgentResponse(
                        message=(
                            "I want to make sure I do the right thing — did you mean:\n"
                            + "\n".join(hints)
                            + "\n\nOr reply with a quick tweak (or teach me anytime: `when I say ..., ...`)."
                        ),
                        agent_id="coordinator",
                        trace=[
                            f"SemanticRouter: Ambiguous ({', '.join(f'{c.intent}:{int(c.score*100)}%' for c in actionable)})",
                            "Part 2 ModelRouter not attached yet",
                        ],
                        ok=False,
                        metadata={
                            "semantic_candidates": [c.model_dump() for c in sem.candidates],
                            "extracted_entities": sem.entities.model_dump(),
                            "quick_chips": quick_chips,
                            "ready_for_part2": True,
                        },
                    ),
                )

        reason_tag, limit_msg = fallback_limit_tag, fallback_limit_msg
        return self._record_turn(
            trigger=event.trigger,
            user_text=original_text,
            intent=reason_tag,
            response=AgentResponse(
                message=limit_msg,
                agent_id="coordinator",
                trace=[f"NLP: {reason_tag}"],
                ok=False,
                metadata={
                    "semantic_candidates": [c.model_dump() for c in sem.candidates],
                    "extracted_entities": sem.entities.model_dump(),
                    "ready_for_part2": True,
                },
            ),
        )

    @staticmethod
    def _split_optional_repo(rest: str) -> tuple[str, str]:
        """Extract leading `owner/repo` token if present, returning `(repo, remainder)`."""
        toks = rest.strip().split(None, 1)
        if toks and "/" in toks[0] and not toks[0].startswith("-") and len(toks[0].split("/")) == 2:
            return toks[0].strip(), (toks[1].strip() if len(toks) > 1 else "")
        return "", rest.strip()

    def _handle_github_slash(self, gh_arg: str, event: AgentEvent, fallback_ws: str) -> AgentResponse:
        if not gh_arg or gh_arg.lower() in {"dashboard", "dash"}:
            return self._dispatch_and_track(
                "github_dashboard", event, {"intent": "github_dashboard", "target_path": fallback_ws}
            )

        parts = gh_arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub == "dashboard" or sub == "dash":
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_dashboard", event, {"intent": "github_dashboard", "repo": repo, "target_path": fallback_ws}
            )
        if sub in {"status", "auth", "whoami"}:
            return self._dispatch_and_track("github_status", event, {"intent": "github_status"})
        if sub in {"repos", "repo", "list"}:
            vis = None
            lim = 15
            for tok in rest.split():
                if tok.lower() in {"public", "private", "internal"}:
                    vis = tok.lower()
                elif tok.isdigit():
                    lim = max(1, min(50, int(tok)))
            return self._dispatch_and_track(
                "github_repos", event, {"intent": "github_repos", "limit": lim, "visibility": vis}
            )
        if sub in {"search", "search-repos"}:
            return self._dispatch_and_track(
                "github_search_repos", event, {"intent": "github_search_repos", "query": rest}
            )
        if sub in {"files", "ls", "browse"}:
            repo, rel = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_browse_files",
                event,
                {"intent": "github_browse_files", "repo": repo, "path": rel, "target_path": fallback_ws},
            )
        if sub in {"read", "cat", "file"}:
            repo, rel = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_read_file",
                event,
                {"intent": "github_read_file", "repo": repo, "path": rel, "target_path": fallback_ws},
            )
        if sub in {"explain", "explain-file"}:
            repo, rel = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_explain_file",
                event,
                {"intent": "github_explain_file", "repo": repo, "path": rel, "target_path": fallback_ws},
            )
        if sub in {"issues"}:
            repo, rem = self._split_optional_repo(rest)
            state = rem.lower() if rem.lower() in {"open", "closed", "all"} else "open"
            return self._dispatch_and_track(
                "github_issues",
                event,
                {"intent": "github_issues", "repo": repo, "state": state, "target_path": fallback_ws},
            )
        if sub == "issue":
            toks = rest.split()
            num = 0
            repo = ""
            for t in toks:
                if t.lstrip("#").isdigit() and not num:
                    num = int(t.lstrip("#"))
                elif "/" in t and not repo:
                    repo = t
            return self._dispatch_and_track(
                "github_issue_view",
                event,
                {"intent": "github_issue_view", "repo": repo, "number": num, "target_path": fallback_ws},
            )
        if sub in {"create-issue", "new-issue"}:
            repo, rem = self._split_optional_repo(rest)
            title, body = ([p.strip() for p in rem.split("|", 1)] if "|" in rem else (rem.strip(), ""))
            return self._dispatch_and_track(
                "github_issue_create",
                event,
                {"intent": "github_issue_create", "repo": repo, "title": title, "body": body, "target_path": fallback_ws},
            )
        if sub in {"prs", "pulls"}:
            repo, rem = self._split_optional_repo(rest)
            state = rem.lower() if rem.lower() in {"open", "closed", "merged", "all"} else "open"
            return self._dispatch_and_track(
                "github_prs",
                event,
                {"intent": "github_prs", "repo": repo, "state": state, "target_path": fallback_ws},
            )
        if sub in {"pr", "review-pr"}:
            toks = rest.split()
            num = 0
            repo = ""
            for t in toks:
                if t.lstrip("#").isdigit() and not num:
                    num = int(t.lstrip("#"))
                elif "/" in t and not repo:
                    repo = t
            intent_name = "github_pr_review" if sub == "review-pr" else "github_pr_view"
            return self._dispatch_and_track(
                intent_name,
                event,
                {"intent": intent_name, "repo": repo, "number": num, "target_path": fallback_ws},
            )
        if sub in {"create-pr", "new-pr"}:
            repo, rem = self._split_optional_repo(rest)
            draft = "--draft" in rem.lower()
            rem = re.sub(r"--draft\b", "", rem, flags=re.I).strip()
            head = ""
            base = ""
            m_h = re.search(r"--head\s+(\S+)", rem, flags=re.I)
            if m_h:
                head = m_h.group(1)
                rem = (rem[: m_h.start()] + " " + rem[m_h.end() :]).strip()
            m_b = re.search(r"--base\s+(\S+)", rem, flags=re.I)
            if m_b:
                base = m_b.group(1)
                rem = (rem[: m_b.start()] + " " + rem[m_b.end() :]).strip()
            title, body = ([p.strip() for p in rem.split("|", 1)] if "|" in rem else (rem.strip(), ""))
            return self._dispatch_and_track(
                "github_pr_create",
                event,
                {
                    "intent": "github_pr_create",
                    "repo": repo,
                    "title": title,
                    "body": body,
                    "head": head,
                    "base": base,
                    "draft": draft,
                    "target_path": fallback_ws,
                },
            )
        if sub == "commits":
            repo, br = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_commits",
                event,
                {"intent": "github_commits", "repo": repo, "branch": br, "target_path": fallback_ws},
            )
        if sub == "branches":
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_branches", event, {"intent": "github_branches", "repo": repo, "target_path": fallback_ws}
            )
        if sub in {"git-status", "local-status"}:
            target = self._resolve_dir_arg(rest, fallback_ws) if rest else fallback_ws
            return self._dispatch_and_track(
                "github_git_status", event, {"intent": "github_git_status", "target_path": target}
            )
        if sub in {"pull", "push"}:
            remote = "origin"
            branch = ""
            rem = rest
            m_r = re.search(r"--remote\s+(\S+)", rem, flags=re.I)
            if m_r:
                remote = m_r.group(1)
                rem = (rem[: m_r.start()] + " " + rem[m_r.end() :]).strip()
            m_b = re.search(r"--branch\s+(\S+)", rem, flags=re.I)
            if m_b:
                branch = m_b.group(1)
                rem = (rem[: m_b.start()] + " " + rem[m_b.end() :]).strip()
            target = self._resolve_dir_arg(rem, fallback_ws) if rem else fallback_ws
            intent_name = "github_git_push" if sub == "push" else "github_git_pull"
            return self._dispatch_and_track(
                intent_name,
                event,
                {"intent": intent_name, "target_path": target, "remote": remote, "branch": branch},
            )
        if sub in {"find-issues", "search-issues", "discussions"}:
            repo, q = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_search_issues",
                event,
                {"intent": "github_search_issues", "repo": repo, "query": q or rest},
            )
        if sub in {"activity", "summary"}:
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_activity", event, {"intent": "github_activity", "repo": repo, "target_path": fallback_ws}
            )
        if sub in {"publish", "upload", "post"}:
            return self._dispatch_github_publish_slash(rest, event, fallback_ws)
        if sub in {"create-repo", "new-repo"}:
            rem = rest
            private = "--public" not in rem.lower()
            add_readme = "--readme" in rem.lower() or "--add-readme" in rem.lower()
            rem = re.sub(r"--(?:public|private|add-readme|readme)\b", "", rem, flags=re.I).strip()
            desc = ""
            m_d = re.search(r"--desc(?:ription)?\s+(?:\"([^\"]+)\"|'([^']+)'|(.+))$", rem, flags=re.I)
            if m_d:
                desc = (m_d.group(1) or m_d.group(2) or m_d.group(3) or "").strip()
                rem = rem[: m_d.start()].strip()
            repo_name = rem.strip().split()[0] if rem.strip() else ""
            return self._dispatch_and_track(
                "github_repo_create",
                event,
                {
                    "intent": "github_repo_create",
                    "repo_name": repo_name,
                    "private": private,
                    "description": desc,
                    "add_readme": add_readme,
                },
            )
        if sub == "clone":
            repo, dest_raw = self._split_optional_repo(rest)
            repo_slug = repo.split("/")[-1] if "/" in repo else "repo"
            if dest_raw:
                dest_dir = self._resolve_dir_arg(dest_raw, fallback_ws)
                # If user gave an existing parent dir like D:\projects, clone into D:\projects\<repo_slug>
                if Path(dest_dir).is_dir() and any(Path(dest_dir).iterdir()):
                    dest_dir = str(Path(dest_dir) / repo_slug)
            else:
                dest_dir = str(Path(fallback_ws) / repo_slug)
            return self._dispatch_and_track(
                "github_repo_clone",
                event,
                {"intent": "github_repo_clone", "repo": repo, "target_path": dest_dir},
            )
        if sub == "fork":
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track("github_repo_fork", event, {"intent": "github_repo_fork", "repo": repo})
        if sub in {"commit", "commit-push"}:
            rem = rest
            do_push = sub == "commit-push" or ("--push" in rem.lower())
            rem = re.sub(r"--push\b", "", rem, flags=re.I).strip()
            remote = "origin"
            branch = ""
            m_r = re.search(r"--remote\s+(\S+)", rem, flags=re.I)
            if m_r:
                remote = m_r.group(1)
                rem = (rem[: m_r.start()] + " " + rem[m_r.end() :]).strip()
            m_b = re.search(r"--branch\s+(\S+)", rem, flags=re.I)
            if m_b:
                branch = m_b.group(1)
                rem = (rem[: m_b.start()] + " " + rem[m_b.end() :]).strip()
            target = fallback_ws
            m_dir = re.match(r"^(?:\"([A-Za-z]:\\[^\"]+)\"|([A-Za-z]:\\\S+))\s+(.+)$", rem)
            if m_dir:
                target = m_dir.group(1) or m_dir.group(2)
                rem = m_dir.group(3).strip()
            return self._dispatch_and_track(
                "github_commit_push",
                event,
                {
                    "intent": "github_commit_push",
                    "target_path": target,
                    "message": rem.strip().strip("\"'"),
                    "push": do_push,
                    "remote": remote,
                    "branch": branch,
                },
            )
        if sub in {"checkout", "branch"}:
            rem = rest
            create_br = bool(re.search(r"(?:--new|-b)\b", rem, flags=re.I))
            rem = re.sub(r"(?:--new|-b)\b", "", rem, flags=re.I).strip()
            target = fallback_ws
            m_dir = re.match(r"^(?:\"([A-Za-z]:\\[^\"]+)\"|([A-Za-z]:\\\S+))\s+(\S+)$", rem)
            if m_dir:
                target = m_dir.group(1) or m_dir.group(2)
                br_name = m_dir.group(3).strip()
            else:
                br_name = rem.strip().split()[0] if rem.strip() else ""
            return self._dispatch_and_track(
                "github_branch_switch",
                event,
                {"intent": "github_branch_switch", "target_path": target, "branch": br_name, "create": create_br},
            )
        if sub in {"comment-issue", "comment-pr"}:
            num, repo, body = self._parse_num_repo_text(rest)
            intent_n = "github_issue_comment" if sub == "comment-issue" else "github_pr_comment"
            return self._dispatch_and_track(
                intent_n,
                event,
                {"intent": intent_n, "repo": repo, "number": num, "body": body, "target_path": fallback_ws},
            )
        if sub in {"close-issue", "reopen-issue"}:
            num, repo, _ = self._parse_num_repo_text(rest)
            st_action = "close" if sub == "close-issue" else "reopen"
            return self._dispatch_and_track(
                "github_issue_state",
                event,
                {"intent": "github_issue_state", "repo": repo, "number": num, "state": st_action, "target_path": fallback_ws},
            )
        if sub == "merge-pr":
            rem = rest
            del_br = "--delete-branch" in rem.lower()
            method = "squash"
            for m_flag in ("merge", "rebase", "squash"):
                if f"--{m_flag}" in rem.lower():
                    method = m_flag
            rem = re.sub(r"--(?:squash|merge|rebase|delete-branch)\b", "", rem, flags=re.I).strip()
            num, repo, _ = self._parse_num_repo_text(rem)
            return self._dispatch_and_track(
                "github_pr_merge",
                event,
                {
                    "intent": "github_pr_merge",
                    "repo": repo,
                    "number": num,
                    "method": method,
                    "delete_branch": del_br,
                    "target_path": fallback_ws,
                },
            )
        if sub in {"approve-pr", "close-pr"}:
            num, repo, body = self._parse_num_repo_text(rest)
            act = "approve" if sub == "approve-pr" else "close"
            return self._dispatch_and_track(
                "github_pr_action",
                event,
                {"intent": "github_pr_action", "repo": repo, "number": num, "action": act, "body": body, "target_path": fallback_ws},
            )
        if sub in {"runs", "actions", "workflows", "ci"}:
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_workflows", event, {"intent": "github_workflows", "repo": repo, "target_path": fallback_ws}
            )
        if sub == "releases":
            repo, _ = self._split_optional_repo(rest)
            return self._dispatch_and_track(
                "github_releases", event, {"intent": "github_releases", "repo": repo, "target_path": fallback_ws}
            )
        if sub in {"create-release", "new-release"}:
            rem = rest
            draft = "--draft" in rem.lower()
            rem = re.sub(r"--draft\b", "", rem, flags=re.I).strip()
            repo, rem = self._split_optional_repo(rem)
            toks = rem.split(None, 1)
            tag = toks[0].strip() if toks else ""
            tail = toks[1].strip() if len(toks) > 1 else ""
            title, notes = ([p.strip() for p in tail.split("|", 1)] if "|" in tail else (tail, ""))
            return self._dispatch_and_track(
                "github_release_create",
                event,
                {
                    "intent": "github_release_create",
                    "repo": repo,
                    "tag": tag,
                    "title": title,
                    "notes": notes,
                    "draft": draft,
                    "target_path": fallback_ws,
                },
            )
        if sub == "gists":
            return self._dispatch_and_track("github_gists", event, {"intent": "github_gists"})
        if sub in {"create-gist", "gist"}:
            rem = rest
            public = "--public" in rem.lower()
            rem = re.sub(r"--(?:public|secret|private)\b", "", rem, flags=re.I).strip()
            desc = ""
            m_d = re.search(r"--desc(?:ription)?\s+(?:\"([^\"]+)\"|'([^']+)'|(.+))$", rem, flags=re.I)
            if m_d:
                desc = (m_d.group(1) or m_d.group(2) or m_d.group(3) or "").strip()
                rem = rem[: m_d.start()].strip()
            fp = self._resolve_dir_arg(rem.strip().strip("\"'"), fallback_ws) if rem.strip() else fallback_ws
            return self._dispatch_and_track(
                "github_create_gist",
                event,
                {"intent": "github_create_gist", "file_path": fp, "public": public, "description": desc},
            )

        return self._dispatch_and_track(
            "github_search_repos", event, {"intent": "github_search_repos", "query": gh_arg}
        )

    @staticmethod
    def _parse_num_repo_text(rest: str) -> tuple[int, str, str]:
        """Parse `<num> [owner/repo] [remaining text]` or `[owner/repo] <num> [remaining text]`."""
        toks = rest.strip().split()
        num = 0
        repo = ""
        body_toks: list[str] = []
        for idx, t in enumerate(toks):
            if not num and t.lstrip("#").isdigit():
                num = int(t.lstrip("#"))
                continue
            if not repo and "/" in t and not t.startswith("-") and len(t.split("/")) == 2 and idx <= 1:
                repo = t.strip()
                continue
            body_toks.append(t)
        return num, repo, " ".join(body_toks).strip()

    def _resolve_publish_folder(self, raw_folder: str, fallback_ws: str) -> str:
        """Resolve an explicit path or bare folder name globally across all authorized PC roots."""
        cleaned = raw_folder.strip().strip("\"'").rstrip("\\/")
        if not cleaned or cleaned.lower() in {
            "this",
            "this folder",
            "this directory",
            "here",
            "current",
            "current folder",
            "current directory",
            "workspace",
            "my workspace",
            "my project",
        }:
            return fallback_ws

        if re.match(r"^[A-Za-z]:[\\/]", cleaned):
            return cleaned

        return self._resolve_dir_arg(cleaned, fallback_ws, kind_hint="dir")

    def _dispatch_github_publish_slash(self, rest: str, event: AgentEvent, fallback_ws: str) -> AgentResponse:
        rem = rest.strip()
        private = "--public" not in rem.lower()
        rem = re.sub(r"--(?:public|private)\b", "", rem, flags=re.I).strip()

        desc = ""
        m_d = re.search(r"--desc(?:ription)?\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))", rem, flags=re.I)
        if m_d:
            desc = (m_d.group(1) or m_d.group(2) or m_d.group(3) or "").strip()
            rem = (rem[: m_d.start()] + " " + rem[m_d.end() :]).strip()

        commit_msg = "Initial commit via Sidekick"
        m_m = re.search(r"--(?:msg|message)\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))", rem, flags=re.I)
        if m_m:
            commit_msg = (m_m.group(1) or m_m.group(2) or m_m.group(3) or commit_msg).strip()
            rem = (rem[: m_m.start()] + " " + rem[m_m.end() :]).strip()

        branch = "main"
        m_b = re.search(r"--branch\s+(\S+)", rem, flags=re.I)
        if m_b:
            branch = m_b.group(1).strip()
            rem = (rem[: m_b.start()] + " " + rem[m_b.end() :]).strip()

        folder_raw = ""
        repo_name = ""
        m_quoted = re.match(r"^\"([^\"]+)\"(?:\s+(\S+))?$", rem)
        if m_quoted:
            folder_raw = m_quoted.group(1).strip()
            repo_name = (m_quoted.group(2) or "").strip()
        elif rem:
            toks = rem.split(None, 1)
            folder_raw = toks[0].strip()
            repo_name = toks[1].strip() if len(toks) > 1 else ""

        folder_path = self._resolve_publish_folder(folder_raw, fallback_ws)
        return self._dispatch_and_track(
            "github_publish_folder",
            event,
            {
                "intent": "github_publish_folder",
                "target_path": folder_path,
                "repo_name": repo_name,
                "private": private,
                "description": desc,
                "commit_message": commit_msg,
                "branch": branch,
            },
        )

    def _match_github_nl(
        self, norm_text: str, original_text: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match natural-language GitHub CLI requests cleanly without breaking browser flows."""
        lower = norm_text.lower().strip()
        orig_lower = original_text.lower().strip()

        if lower.startswith("in github") or orig_lower.startswith("in github"):
            return None

        if any(k in lower for k in ("github dashboard", "open github dashboard", "show github dashboard")):
            return ("github_dashboard", {"intent": "github_dashboard", "target_path": fallback_ws})
        if any(k in lower for k in ("github status", "github connection", "check github auth", "am i logged into github")):
            return ("github_status", {"intent": "github_status"})
        if any(
            k in lower
            for k in (
                "list my github repos",
                "list my repositories",
                "list github repos",
                "show my github repos",
                "show my repositories",
                "my private repos",
                "list private repos",
            )
        ):
            vis = "private" if "private" in lower else None
            return ("github_repos", {"intent": "github_repos", "visibility": vis})

        m_sr = re.match(
            r"^(?:search|find)\s+github\s+(?:repos?|repositories)\s+(?:for\s+)?(.+?)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_sr:
            return ("github_search_repos", {"intent": "github_search_repos", "query": m_sr.group(1).strip()})

        m_si = re.match(
            r"^(?:search|find)\s+github\s+(?:issues|discussions|issues\s+and\s+discussions)\s+(?:for\s+)?(.+?)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_si:
            return ("github_search_issues", {"intent": "github_search_issues", "query": m_si.group(1).strip()})

        m_rev = re.match(
            r"^(?:review|check)\s+(?:pr|pull\s+request)\s+#?(\d+)(?:\s+(?:in|on|of)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_rev:
            return (
                "github_pr_review",
                {
                    "intent": "github_pr_review",
                    "number": int(m_rev.group(1)),
                    "repo": (m_rev.group(2) or "").strip(),
                    "target_path": fallback_ws,
                },
            )

        m_act = re.match(
            r"^(?:summarize|summarise)\s+(?:repo|repository|github)\s+activity(?:\s+(?:for|of|in)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_act:
            return (
                "github_activity",
                {"intent": "github_activity", "repo": (m_act.group(1) or "").strip(), "target_path": fallback_ws},
            )

        m_files = re.match(
            r"^(?:browse|list|show)\s+(?:files|code)\s+in\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:\s+(.+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_files:
            return (
                "github_browse_files",
                {
                    "intent": "github_browse_files",
                    "repo": m_files.group(1).strip(),
                    "path": (m_files.group(2) or "").strip(),
                    "target_path": fallback_ws,
                },
            )

        m_exp = re.match(
            r"^(?:explain|read)\s+(?:file\s+|code\s+)?(\S+)\s+(?:in|from)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_exp:
            intent_n = "github_explain_file" if lower.startswith("explain") else "github_read_file"
            return (
                intent_n,
                {"intent": intent_n, "repo": m_exp.group(2).strip(), "path": m_exp.group(1).strip(), "target_path": fallback_ws},
            )

        if any(k in lower for k in ("list github issues", "show github issues", "list issues")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_issues", {"intent": "github_issues", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})
        if any(k in lower for k in ("list pull requests", "show pull requests", "list prs", "show prs")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_prs", {"intent": "github_prs", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})
        if any(k in lower for k in ("list github commits", "show github commits", "view commits")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_commits", {"intent": "github_commits", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})
        if any(k in lower for k in ("list github branches", "show github branches", "view branches")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_branches", {"intent": "github_branches", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})

        if lower in {"pull code", "git pull", "pull latest code"}:
            return ("github_git_pull", {"intent": "github_git_pull", "target_path": fallback_ws})
        if lower in {"push code", "push my code", "push commits"}:
            return ("github_git_push", {"intent": "github_git_push", "target_path": fallback_ws})

        # Create new empty GitHub repo ("create a private github repo called my-app")
        m_cr = re.match(
            r"^(?:create|make|new)\s+(?:a\s+)?(?:(public|private)\s+)?(?:new\s+)?github\s+(?:repo|repository)\s+(?:(?:called|named)\s+)?([A-Za-z0-9_.-]+)(?:\s+(?:with\s+)?(?:desc(?:ription)?\s+)?(.+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_cr:
            vis_word = (m_cr.group(1) or "private").lower()
            return (
                "github_repo_create",
                {
                    "intent": "github_repo_create",
                    "repo_name": m_cr.group(2).strip(),
                    "private": vis_word != "public",
                    "description": (m_cr.group(3) or "").strip(),
                },
            )

        # Clone repo ("clone Naseerk-786/skycast to D:\projects")
        m_cl = re.match(
            r"^clone\s+(?:github\s+(?:repo\s+)?)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:\s+(?:to|into|in)\s+(.+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_cl:
            repo_full = m_cl.group(1).strip()
            slug = repo_full.split("/")[-1]
            raw_dest = (m_cl.group(2) or "").strip().strip("\"'")
            if raw_dest:
                dest_dir = self._resolve_publish_folder(raw_dest, fallback_ws)
                if Path(dest_dir).is_dir() and any(Path(dest_dir).iterdir()):
                    dest_dir = str(Path(dest_dir) / slug)
            else:
                dest_dir = str(Path(fallback_ws) / slug)
            return ("github_repo_clone", {"intent": "github_repo_clone", "repo": repo_full, "target_path": dest_dir})

        # Fork repo ("fork tiangolo/fastapi")
        m_fk = re.match(
            r"^fork\s+(?:github\s+(?:repo\s+)?)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_fk:
            return ("github_repo_fork", {"intent": "github_repo_fork", "repo": m_fk.group(1).strip()})

        # Commit (& push) ("commit and push changes with message fixed bug")
        m_cm = re.match(
            r"^commit(?:\s+(?:all|my))?(?:\s+changes)?(?:\s+and\s+(push))?(?:\s+(?:in|for)\s+(?:\"([A-Za-z]:\\[^\"]+)\"|([A-Za-z]:\\\S+)))?(?:\s+(?:with\s+message|saying|message|-m))?\s+[\"']?(.+?)[\"']?[?.!]*$",
            original_text.strip(),
            flags=re.I,
        )
        if m_cm and m_cm.group(4).strip():
            return (
                "github_commit_push",
                {
                    "intent": "github_commit_push",
                    "target_path": (m_cm.group(2) or m_cm.group(3) or fallback_ws).strip(),
                    "message": m_cm.group(4).strip(),
                    "push": bool(m_cm.group(1)),
                },
            )

        # Create / switch branch ("create branch feat/login", "switch to branch main", "checkout dev")
        m_br = re.match(
            r"^(?:(create|new)\s+branch|switch\s+to\s+branch|checkout(?:\s+branch)?)\s+([A-Za-z0-9._/\-]+)(?:\s+in\s+(?:\"([A-Za-z]:\\[^\"]+)\"|([A-Za-z]:\\\S+)))?[?.!]*$",
            original_text.strip(),
            flags=re.I,
        )
        if m_br:
            is_create = bool(m_br.group(1))
            return (
                "github_branch_switch",
                {
                    "intent": "github_branch_switch",
                    "branch": m_br.group(2).strip(),
                    "create": is_create,
                    "target_path": (m_br.group(3) or m_br.group(4) or fallback_ws).strip(),
                },
            )

        # Issue / PR comment, close, reopen, approve, merge
        m_ic = re.match(
            r"^comment\s+on\s+(issue|pr|pull\s+request)\s+#?(\d+)(?:\s+(?:in|on)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?\s+(?:saying\s+)?(.+?)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_ic:
            kind_tok = m_ic.group(1).lower()
            intent_n = "github_issue_comment" if kind_tok == "issue" else "github_pr_comment"
            return (
                intent_n,
                {
                    "intent": intent_n,
                    "number": int(m_ic.group(2)),
                    "repo": (m_ic.group(3) or "").strip(),
                    "body": m_ic.group(4).strip().strip("\"'"),
                    "target_path": fallback_ws,
                },
            )

        m_ist = re.match(
            r"^(close|reopen)\s+issue\s+#?(\d+)(?:\s+(?:in|on)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_ist:
            return (
                "github_issue_state",
                {
                    "intent": "github_issue_state",
                    "state": m_ist.group(1).lower(),
                    "number": int(m_ist.group(2)),
                    "repo": (m_ist.group(3) or "").strip(),
                    "target_path": fallback_ws,
                },
            )

        m_pm = re.match(
            r"^merge\s+(?:pr|pull\s+request)\s+#?(\d+)(?:\s+(?:in|on)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_pm:
            return (
                "github_pr_merge",
                {
                    "intent": "github_pr_merge",
                    "number": int(m_pm.group(1)),
                    "repo": (m_pm.group(2) or "").strip(),
                    "method": "squash",
                    "target_path": fallback_ws,
                },
            )

        m_pa = re.match(
            r"^(approve|close)\s+(?:pr|pull\s+request)\s+#?(\d+)(?:\s+(?:in|on)\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_pa:
            return (
                "github_pr_action",
                {
                    "intent": "github_pr_action",
                    "action": m_pa.group(1).lower(),
                    "number": int(m_pa.group(2)),
                    "repo": (m_pa.group(3) or "").strip(),
                    "target_path": fallback_ws,
                },
            )

        # Workflows / CI runs, Releases, Gists
        if any(k in lower for k in ("github actions", "workflow runs", "ci runs", "ci status")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_workflows", {"intent": "github_workflows", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})
        if any(k in lower for k in ("list releases", "show releases", "github releases")):
            m_r = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", norm_text)
            return ("github_releases", {"intent": "github_releases", "repo": m_r.group(1) if m_r else "", "target_path": fallback_ws})
        if any(k in lower for k in ("list gists", "my gists", "show gists", "github gists")):
            return ("github_gists", {"intent": "github_gists"})

        # Direct Folder -> GitHub Publish ("put D:\xyz on github", "I want this xyz folder to be on github immediately", etc.)
        _has_publish_verb = any(
            v in lower for v in ("publish", "upload", "post", "put", "push", "send", "host", "deploy", "sync")
        )
        _has_on_github_folder = (
            any(p in lower for p in ("on github", "to github", "onto github"))
            and not any(w in lower for w in ("search ", "find ", "delete ", "remove "))
            and (
                bool(re.search(r"\b(?:folder|directory|dir|workspace|project)\b", lower))
                or bool(re.search(r"[A-Za-z]:\\", original_text))
            )
        )
        if re.search(r"\bgithub\b", lower) and (_has_publish_verb or _has_on_github_folder):
            private = "public" not in lower
            repo_name = ""
            m_rn = re.search(
                r"\b(?:as\s+(?:a\s+)?(?:public|private)\s+)?(?:repo|repository)\s+(?:named\s+|called\s+)?([A-Za-z0-9_.-]+)\b",
                original_text,
                flags=re.I,
            ) or re.search(r"\b(?:named|called)\s+([A-Za-z0-9_.-]+)\b", original_text, flags=re.I)
            if m_rn and m_rn.group(1).lower() not in {"github", "public", "private", "on", "to", "in"}:
                repo_name = m_rn.group(1).strip()

            folder_raw = ""
            m_qpath = re.search(r"\"([A-Za-z]:\\[^\"]+)\"", original_text)
            m_epath = re.search(r"\b([A-Za-z]:\\[^\s\"'?,!]+)", original_text)
            if m_qpath:
                folder_raw = m_qpath.group(1).strip()
            elif m_epath:
                folder_raw = m_epath.group(1).strip().rstrip(".")
            else:
                m_f1 = re.search(
                    r"\b(?:folder|directory|dir|project)\s+(?:called\s+|named\s+)?\"?([A-Za-z0-9_.\-\\]+)\"?",
                    original_text,
                    flags=re.I,
                )
                m_f2 = re.search(
                    r"\b(?:this\s+|the\s+|my\s+)?\"?([A-Za-z0-9_.\-]+)\"?\s+(?:folder|directory|dir)\b",
                    original_text,
                    flags=re.I,
                )
                if m_f1 and m_f1.group(1).lower() not in {"to", "on", "in", "into", "github", "immediately"}:
                    folder_raw = m_f1.group(1).strip()
                elif m_f2 and m_f2.group(1).lower() not in {"this", "the", "my", "current", "any", "a"}:
                    folder_raw = m_f2.group(1).strip()
                elif any(k in lower for k in ("this folder", "current folder", "this directory", "my workspace", "this project")):
                    folder_raw = "this folder"

            if folder_raw:
                resolved_dir = self._resolve_publish_folder(folder_raw, fallback_ws)
                return (
                    "github_publish_folder",
                    {
                        "intent": "github_publish_folder",
                        "target_path": resolved_dir,
                        "repo_name": repo_name,
                        "private": private,
                        "commit_message": "Initial commit via Sidekick",
                    },
                )

        return None

    @staticmethod
    def _split_arrow_pair(rest: str) -> tuple[str, str]:
        for sep in (" -> ", " => ", " | "):
            if sep in rest:
                a, b = rest.split(sep, 1)
                return a.strip().strip("\"'"), b.strip().strip("\"'")
        m = re.match(r"^(?:\"([^\"]+)\"|(\S+))\s+(?:\"([^\"]+)\"|(.+))$", rest.strip())
        if m:
            return (m.group(1) or m.group(2) or "").strip(), (m.group(3) or m.group(4) or "").strip()
        return rest.strip().strip("\"'"), ""

    def _handle_filesystem_slash(self, fs_arg: str, event: AgentEvent, fallback_ws: str) -> AgentResponse:
        if not fs_arg or fs_arg.lower() in {"drives", "disks"}:
            return self._dispatch_and_track("fs_drives", event, {"intent": "fs_drives"})

        parts = fs_arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"policy", "access", "levels"}:
            return self._dispatch_and_track("fs_policy_status", event, {"intent": "fs_policy_status"})
        if sub in {"ls", "list", "cd", "browse", "dir"}:
            show_hidden = "--hidden" in rest.lower()
            sort_by = "size" if "--size" in rest.lower() else ("modified" if "--modified" in rest.lower() else "name")
            rem = re.sub(r"--(?:hidden|size|modified)\b", "", rest, flags=re.I).strip().strip("\"'")
            return self._dispatch_and_track(
                "fs_list",
                event,
                {"intent": "fs_list", "path": rem or fallback_ws, "show_hidden": show_hidden, "sort_by": sort_by},
            )
        if sub == "back":
            return self._dispatch_and_track("fs_nav_back", event, {"intent": "fs_nav_back"})
        if sub == "forward":
            return self._dispatch_and_track("fs_nav_forward", event, {"intent": "fs_nav_forward"})
        if sub in {"up", "parent"}:
            return self._dispatch_and_track("fs_nav_parent", event, {"intent": "fs_nav_parent"})
        if sub == "bookmarks":
            return self._dispatch_and_track("fs_bookmarks", event, {"intent": "fs_bookmarks"})
        if sub == "bookmark":
            name, path = self._split_arrow_pair(rest) if rest else ("", fallback_ws)
            return self._dispatch_and_track(
                "fs_bookmark_add", event, {"intent": "fs_bookmark_add", "name": name, "path": path or fallback_ws}
            )
        if sub in {"explorer", "reveal"}:
            return self._dispatch_and_track(
                "fs_open_explorer",
                event,
                {"intent": "fs_open_explorer", "path": rest.strip("\"'") or fallback_ws, "reveal": sub == "reveal"},
            )
        if sub == "windows":
            return self._dispatch_and_track("fs_explorer_windows", event, {"intent": "fs_explorer_windows", "query": rest})
        if sub == "open":
            app_name = None
            rem = rest
            m_app = re.search(r"--app\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_app:
                app_name = (m_app.group(1) or m_app.group(2) or "").strip()
                rem = (rem[: m_app.start()] + " " + rem[m_app.end() :]).strip()
            return self._dispatch_and_track(
                "fs_open_file", event, {"intent": "fs_open_file", "path": rem.strip("\"'"), "app": app_name}
            )
        if sub == "terminal":
            shell = "wt"
            rem = rest
            m_sh = re.search(r"--shell\s+(\S+)", rem, flags=re.I)
            if m_sh:
                shell = m_sh.group(1).strip()
                rem = (rem[: m_sh.start()] + " " + rem[m_sh.end() :]).strip()
            return self._dispatch_and_track(
                "fs_open_terminal", event, {"intent": "fs_open_terminal", "path": rem.strip("\"'") or fallback_ws, "shell": shell}
            )
        if sub == "close":
            return self._dispatch_and_track("fs_close_window", event, {"intent": "fs_close_window", "query": rest})
        if sub in {"locks", "inuse"}:
            return self._dispatch_and_track("fs_file_locks", event, {"intent": "fs_file_locks", "path": rest.strip("\"'")})
        if sub == "create":
            rem, body = ([p.strip() for p in rest.split("|", 1)] if "|" in rest else (rest.strip(), ""))
            overwrite = "--overwrite" in rem.lower()
            tpl = None
            m_tpl = re.search(r"--template\s+(\S+)", rem, flags=re.I)
            if m_tpl:
                tpl = m_tpl.group(1).strip()
                rem = (rem[: m_tpl.start()] + " " + rem[m_tpl.end() :]).strip()
            rem = re.sub(r"--overwrite\b", "", rem, flags=re.I).strip().strip("\"'")
            return self._dispatch_and_track(
                "fs_create_file",
                event,
                {"intent": "fs_create_file", "path": rem, "content": body, "template": tpl, "overwrite": overwrite},
            )
        if sub == "mkdir":
            return self._dispatch_and_track("fs_create_dir", event, {"intent": "fs_create_dir", "path": rest.strip("\"'")})
        if sub == "read":
            return self._dispatch_and_track("fs_read_file", event, {"intent": "fs_read_file", "path": rest.strip("\"'")})
        if sub == "edit":
            rem, body = ([p.strip() for p in rest.split("|", 1)] if "|" in rest else (rest.strip(), ""))
            mode = "append"
            m_mo = re.search(r"--mode\s+(\S+)", rem, flags=re.I)
            if m_mo:
                mode = m_mo.group(1).strip().lower()
                rem = (rem[: m_mo.start()] + " " + rem[m_mo.end() :]).strip()
            find_t = ""
            repl_t = ""
            m_f = re.search(r"--find\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_f:
                find_t = m_f.group(1) or m_f.group(2) or ""
                rem = (rem[: m_f.start()] + " " + rem[m_f.end() :]).strip()
                mode = "replace"
            m_r = re.search(r"--replace\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_r:
                repl_t = m_r.group(1) or m_r.group(2) or ""
                rem = (rem[: m_r.start()] + " " + rem[m_r.end() :]).strip()
            return self._dispatch_and_track(
                "fs_edit_file",
                event,
                {"intent": "fs_edit_file", "path": rem.strip("\"'"), "mode": mode, "content": body, "find_text": find_t, "replace_text": repl_t},
            )
        if sub == "undo":
            return self._dispatch_and_track("fs_undo", event, {"intent": "fs_undo"})
        if sub == "versions":
            return self._dispatch_and_track("fs_versions", event, {"intent": "fs_versions", "path": rest.strip("\"'")})
        if sub == "restore-version":
            return self._dispatch_and_track("fs_restore_version", event, {"intent": "fs_restore_version", "version_id": rest.strip()})
        if sub == "rename":
            src, new_n = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_rename", event, {"intent": "fs_rename", "src": src, "new_name": new_n})
        if sub in {"copy", "move"}:
            src, dst = self._split_arrow_pair(rest)
            intent_n = "fs_copy" if sub == "copy" else "fs_move"
            return self._dispatch_and_track(intent_n, event, {"intent": intent_n, "sources": [src], "dest": dst})
        if sub == "duplicate":
            return self._dispatch_and_track("fs_duplicate", event, {"intent": "fs_duplicate", "path": rest.strip("\"'")})
        if sub in {"delete", "recycle", "rm"}:
            return self._dispatch_and_track("fs_delete_recycle", event, {"intent": "fs_delete_recycle", "path": rest.strip("\"'")})
        if sub == "restore-bin":
            return self._dispatch_and_track("fs_restore_recycle", event, {"intent": "fs_restore_recycle", "query": rest.strip("\"'")})
        if sub == "shortcut":
            tgt, lnk = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_shortcut", event, {"intent": "fs_shortcut", "target": tgt, "link_path": lnk})
        if sub == "attrib":
            hidden = True if "--hidden" in rest.lower() else (False if "--unhide" in rest.lower() else None)
            ro = True if "--readonly" in rest.lower() else (False if "--writable" in rest.lower() else None)
            rem = re.sub(r"--(?:hidden|unhide|readonly|writable)\b", "", rest, flags=re.I).strip().strip("\"'")
            return self._dispatch_and_track("fs_attrib", event, {"intent": "fs_attrib", "path": rem, "hidden": hidden, "readonly": ro})
        if sub == "search":
            rem = rest
            roots_arg = None
            ext_arg = None
            kw_arg = ""
            days_arg = None
            regex_arg = ""
            empty_f = "--empty" in rem.lower()
            empty_d = "--empty-dirs" in rem.lower()
            m_in = re.search(r"--in\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_in:
                roots_arg = [m_in.group(1) or m_in.group(2)]
                rem = (rem[: m_in.start()] + " " + rem[m_in.end() :]).strip()
            m_ext = re.search(r"--ext\s+(\S+)", rem, flags=re.I)
            if m_ext:
                ext_arg = [m_ext.group(1)]
                rem = (rem[: m_ext.start()] + " " + rem[m_ext.end() :]).strip()
            m_kw = re.search(r"--content\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_kw:
                kw_arg = m_kw.group(1) or m_kw.group(2) or ""
                rem = (rem[: m_kw.start()] + " " + rem[m_kw.end() :]).strip()
            m_d = re.search(r"--days\s+(\d+(?:\.\d+)?)", rem, flags=re.I)
            if m_d:
                days_arg = float(m_d.group(1))
                rem = (rem[: m_d.start()] + " " + rem[m_d.end() :]).strip()
            m_rx = re.search(r"--regex\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_rx:
                regex_arg = m_rx.group(1) or m_rx.group(2) or ""
                rem = (rem[: m_rx.start()] + " " + rem[m_rx.end() :]).strip()
            rem = re.sub(r"--(?:empty-dirs|empty)\b", "", rem, flags=re.I).strip().strip("\"'")
            return self._dispatch_and_track(
                "fs_search",
                event,
                {
                    "intent": "fs_search",
                    "roots": roots_arg,
                    "name_query": rem,
                    "extensions": ext_arg,
                    "content_keyword": kw_arg,
                    "modified_within_days": days_arg,
                    "regex_pattern": regex_arg,
                    "empty_files_only": empty_f,
                    "empty_dirs_only": empty_d,
                },
            )
        if sub in {"duplicates", "dupes"}:
            cat = ""
            rem = rest
            m_c = re.search(r"--category\s+(\S+)", rem, flags=re.I)
            if m_c:
                cat = m_c.group(1).strip()
                rem = (rem[: m_c.start()] + " " + rem[m_c.end() :]).strip()
            return self._dispatch_and_track(
                "fs_duplicates", event, {"intent": "fs_duplicates", "path": rem.strip("\"'") or fallback_ws, "category": cat}
            )
        if sub == "organize":
            strat = "by_type"
            dest_d = None
            rem = rest
            m_by = re.search(r"--by\s+(\S+)", rem, flags=re.I)
            if m_by:
                raw_s = m_by.group(1).strip().lower()
                strat = f"by_{raw_s}" if raw_s in {"type", "extension", "date"} else raw_s
                rem = (rem[: m_by.start()] + " " + rem[m_by.end() :]).strip()
            m_to = re.search(r"--to\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_to:
                dest_d = m_to.group(1) or m_to.group(2)
                rem = (rem[: m_to.start()] + " " + rem[m_to.end() :]).strip()
            return self._dispatch_and_track(
                "fs_organize",
                event,
                {"intent": "fs_organize", "path": rem.strip("\"'") or fallback_ws, "strategy": strat, "dest_dir": dest_d},
            )
        if sub == "bulk-rename":
            mode = "date_prefix"
            rem = rest
            m_m = re.search(r"--mode\s+(\S+)", rem, flags=re.I)
            if m_m:
                mode = m_m.group(1).strip().lower()
                rem = (rem[: m_m.start()] + " " + rem[m_m.end() :]).strip()
            find_t = ""
            repl_t = ""
            m_f = re.search(r"--find\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_f:
                find_t = m_f.group(1) or m_f.group(2) or ""
                rem = (rem[: m_f.start()] + " " + rem[m_f.end() :]).strip()
            m_r = re.search(r"--replace\s+(?:\"([^\"]+)\"|(\S+))", rem, flags=re.I)
            if m_r:
                repl_t = m_r.group(1) or m_r.group(2) or ""
                rem = (rem[: m_r.start()] + " " + rem[m_r.end() :]).strip()
            return self._dispatch_and_track(
                "fs_bulk_rename",
                event,
                {"intent": "fs_bulk_rename", "path": rem.strip("\"'") or fallback_ws, "mode": mode, "find_text": find_t, "replace_text": repl_t},
            )
        if sub == "batch-replace":
            left, repl_t = self._split_arrow_pair(rest)
            path_s, find_t = self._split_arrow_pair(left)
            return self._dispatch_and_track(
                "fs_batch_replace",
                event,
                {"intent": "fs_batch_replace", "path": path_s or fallback_ws, "find_text": find_t, "replace_text": repl_t},
            )
        if sub == "report":
            return self._dispatch_and_track("fs_folder_report", event, {"intent": "fs_folder_report", "path": rest.strip("\"'") or fallback_ws})
        if sub in {"info", "meta", "metadata", "hash"}:
            return self._dispatch_and_track("fs_metadata", event, {"intent": "fs_metadata", "path": rest.strip("\"'") or fallback_ws})
        if sub == "stats":
            return self._dispatch_and_track("fs_folder_stats", event, {"intent": "fs_folder_stats", "path": rest.strip("\"'") or fallback_ws})
        if sub in {"storage", "disk"}:
            return self._dispatch_and_track("fs_storage", event, {"intent": "fs_storage", "path": rest.strip("\"'") or None})
        if sub in {"preview", "ocr"}:
            return self._dispatch_and_track("fs_preview", event, {"intent": "fs_preview", "path": rest.strip("\"'")})
        if sub in {"summarize", "summary"}:
            return self._dispatch_and_track("fs_summarize", event, {"intent": "fs_summarize", "path": rest.strip("\"'") or fallback_ws})
        if sub == "compare":
            p1, p2 = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_compare_docs", event, {"intent": "fs_compare_docs", "path1": p1, "path2": p2})
        if sub == "ask":
            p1, q = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_ask_file", event, {"intent": "fs_ask_file", "path": p1, "question": q})
        if sub == "zip-list":
            return self._dispatch_and_track("fs_archive_browse", event, {"intent": "fs_archive_browse", "path": rest.strip("\"'")})
        if sub == "zip-verify":
            return self._dispatch_and_track("fs_archive_verify", event, {"intent": "fs_archive_verify", "path": rest.strip("\"'")})
        if sub in {"zip", "compress"}:
            src, dst = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_archive_create", event, {"intent": "fs_archive_create", "sources": [src or fallback_ws], "dest": dst})
        if sub in {"unzip", "extract"}:
            src, dst = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_archive_extract", event, {"intent": "fs_archive_extract", "path": src, "dest": dst})
        if sub == "convert":
            src, tgt_ext = self._split_arrow_pair(rest)
            return self._dispatch_and_track("fs_convert", event, {"intent": "fs_convert", "path": src, "target_ext": tgt_ext})
        if sub == "backup":
            compress = "--folder" not in rest.lower()
            rem = re.sub(r"--folder\b", "", rest, flags=re.I).strip().strip("\"'")
            return self._dispatch_and_track("fs_backup", event, {"intent": "fs_backup", "path": rem or fallback_ws, "compress": compress})
        if sub == "verify-backup":
            return self._dispatch_and_track("fs_verify_backup", event, {"intent": "fs_verify_backup", "path": rest.strip("\"'")})
        if sub == "watch":
            return self._dispatch_and_track("fs_watch_start", event, {"intent": "fs_watch_start", "path": rest.strip("\"'") or fallback_ws})
        if sub == "unwatch":
            return self._dispatch_and_track("fs_watch_stop", event, {"intent": "fs_watch_stop", "path": rest.strip("\"'") or None})
        if sub == "watch-status":
            return self._dispatch_and_track("fs_watch_status", event, {"intent": "fs_watch_status"})
        if sub == "schedule-backup":
            src, mins_s = self._split_arrow_pair(rest)
            mins = int(mins_s) if mins_s.isdigit() else 60
            return self._dispatch_and_track(
                "fs_schedule_backup", event, {"intent": "fs_schedule_backup", "path": src or fallback_ws, "interval_minutes": mins}
            )

        return self._dispatch_and_track("fs_list", event, {"intent": "fs_list", "path": fs_arg.strip("\"'")})

    def _match_filesystem_nl(
        self, norm_text: str, original_text: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match Section 16 natural-language File Explorer & File System commands without breaking legacy tests."""
        lower = norm_text.lower().strip()
        orig = original_text.strip()

        if any(k in lower for k in ("file access policy", "access levels", "restricted directories", "blocked folders")):
            return ("fs_policy_status", {"intent": "fs_policy_status"})
        if any(k in lower for k in ("show drives", "list drives", "available drives", "disk space", "free disk space", "storage report")):
            return ("fs_storage", {"intent": "fs_storage", "path": None})

        m_lg = re.match(
            r"^(?:show\s+me\s+|find\s+)?(?:the\s+)?largest\s+(?:folders|directories|files)(?:\s+(?:on|in)\s+(.+?))?[?.!]*$",
            lower,
        )
        if m_lg:
            scope = (m_lg.group(1) or "").strip() or None
            return ("fs_storage", {"intent": "fs_storage", "path": scope})

        m_org = re.match(
            r"^organize\s+(?:my\s+)?(?:entire\s+)?(.+?)(?:\s+folder|\s+directory)?(?:\s+by\s+(date|extension|type))?[?.!]*$",
            lower,
        )
        if m_org:
            strat_raw = (m_org.group(2) or "type").strip().lower()
            strat = f"by_{strat_raw}" if strat_raw in {"type", "extension", "date"} else strat_raw
            return ("fs_organize", {"intent": "fs_organize", "path": m_org.group(1).strip(), "strategy": strat})

        m_ss = re.match(
            r"^move\s+(?:all\s+)?screenshots\s+from\s+(.+?)\s+(?:into|to)\s+(.+?)[?.!]*$",
            lower,
        )
        if m_ss:
            return (
                "fs_organize",
                {"intent": "fs_organize", "path": m_ss.group(1).strip(), "strategy": "screenshots", "dest_dir": m_ss.group(2).strip()},
            )

        m_dup = re.match(
            r"^find\s+duplicate\s+(?:(images?|photos?|pdfs?|videos?|documents?)\s+)?(?:files?\s+)?(?:in\s+(?:my\s+)?(.+?))?(?:\s+folder)?[?.!]*$",
            lower,
        )
        if m_dup:
            raw_cat = (m_dup.group(1) or "").rstrip("s")
            cat = "image" if raw_cat in {"image", "photo"} else raw_cat
            loc = (m_dup.group(2) or fallback_ws).strip()
            return ("fs_duplicates", {"intent": "fs_duplicates", "path": loc, "category": cat})

        m_kw = re.match(
            r"^find\s+(?:every|all)\s+(pdf|pdfs|python|word|excel|text|code|file|files|document|documents)\s+(?:files?\s+)?containing\s+(?:the\s+word\s+|phrase\s+)?[\"']?(.+?)[\"']?(?:\s+in\s+(.+?))?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_kw:
            kind_w = m_kw.group(1).lower().rstrip("s")
            ext_map = {"pdf": [".pdf"], "python": [".py"], "word": [".docx"], "excel": [".xlsx"], "text": [".txt", ".md"]}
            exts = ext_map.get(kind_w)
            cat = "code" if kind_w == "code" else ("document" if kind_w == "document" else "")
            roots = [m_kw.group(3).strip()] if m_kw.group(3) else None
            return (
                "fs_search",
                {"intent": "fs_search", "roots": roots, "extensions": exts, "category": cat, "content_keyword": m_kw.group(2).strip()},
            )

        m_recent = re.match(
            r"^find\s+(?:the\s+)?(pdf|excel(?:\s+sheet)?|word(?:\s+doc)?|image|video|python\s+file|file)\s+(?:i\s+)?(?:downloaded|edited|modified|created)\s+(yesterday|today|last\s+week)[?.!]*$",
            lower,
        )
        if m_recent:
            kind_w = m_recent.group(1)
            when = m_recent.group(2)
            days = 1.0 if when == "today" else (2.5 if when == "yesterday" else 8.0)
            exts = [".pdf"] if "pdf" in kind_w else ([".xlsx", ".xls", ".csv"] if "excel" in kind_w else ([".docx"] if "word" in kind_w else ([".py"] if "python" in kind_w else None)))
            roots = ["Downloads"] if "downloaded" in lower else None
            return ("fs_search", {"intent": "fs_search", "roots": roots, "extensions": exts, "modified_within_days": days})

        m_multi = re.match(
            r"^find\s+(?:every|all)\s+(?:(python|pdf|image|video|excel|word)\s+)?files?\s+(?:related\s+to|matching|named)\s+(?:my\s+)?(.+?)\s+(?:across|in|on)\s+(.+?)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_multi:
            kind_w = (m_multi.group(1) or "").lower()
            exts = {"python": [".py"], "pdf": [".pdf"], "excel": [".xlsx"], "word": [".docx"]}.get(kind_w)
            cat = "image" if kind_w == "image" else ("video" if kind_w == "video" else "")
            drives_found = [f"{d.upper()}:\\" for d in re.findall(r"\b([A-Za-z])\b(?:\s+drive|\s+and|\s*,|\s*$)", m_multi.group(3))]
            roots = drives_found or [m_multi.group(3).strip()]
            topic = re.sub(r"\bproject\b", "", m_multi.group(2), flags=re.I).strip()
            return ("fs_search", {"intent": "fs_search", "roots": roots, "extensions": exts, "category": cat, "name_query": topic})

        m_bk = re.match(
            r"^(?:create|make)\s+(?:a\s+)?backup\s+of\s+(?:this\s+entire\s+project|this\s+folder|(.+?))[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_bk:
            tgt = (m_bk.group(1) or fallback_ws).strip()
            return ("fs_backup", {"intent": "fs_backup", "path": tgt, "compress": True})

        m_sum = re.match(
            r"^(?:summarize|summarise)\s+(?:all\s+(pdfs?)\s+in\s+)?(.+?)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_sum and not any(w in lower for w in ("email", "gmail", "inbox", "github", "repo", "notification", "afk")):
            cat = "pdf" if m_sum.group(1) else ""
            tgt = m_sum.group(2).strip()
            if tgt.lower() in {"this folder", "this directory", "here"}:
                tgt = fallback_ws
            return ("fs_summarize", {"intent": "fs_summarize", "path": tgt, "category": cat})

        m_term = re.match(
            r"^open\s+(?:the\s+)?(terminal|powershell|command\s+prompt|cmd|git\s+bash)\s+in\s+(.+?)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_term:
            sh = m_term.group(1).lower().replace(" ", "")
            sh_map = {"terminal": "wt", "powershell": "powershell", "commandprompt": "cmd", "cmd": "cmd", "gitbash": "gitbash"}
            tgt = m_term.group(2).strip()
            if tgt.lower() in {"this directory", "this folder", "here"}:
                tgt = fallback_ws
            return ("fs_open_terminal", {"intent": "fs_open_terminal", "path": tgt, "shell": sh_map.get(sh, "wt")})

        m_unz = re.match(
            r"^(?:extract|unzip)\s+[\"']?(.+?\.(?:zip|7z|rar|tar\.gz|tgz))[\"']?(?:\s+(?:into|to)\s+(.+?))?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_unz:
            dest = (m_unz.group(2) or "").strip()
            if dest.lower() in {"a new folder", "new folder"}:
                dest = ""
            return ("fs_archive_extract", {"intent": "fs_archive_extract", "path": m_unz.group(1).strip(), "dest": dest})

        m_conv = re.match(
            r"^convert\s+[\"']?(.+?)[\"']?\s+to\s+\.?([a-z0-9]{2,5})[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_conv:
            return ("fs_convert", {"intent": "fs_convert", "path": m_conv.group(1).strip(), "target_ext": m_conv.group(2).lower()})

        if any(k in lower for k in ("undo last file", "undo file change", "revert last file", "undo organize")):
            return ("fs_undo", {"intent": "fs_undo"})

        m_del = re.match(
            r"^(?:move\s+[\"']?(.+?)[\"']?\s+to\s+(?:the\s+)?recycle\s+bin|recycle\s+[\"']?(.+?)[\"']?)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_del:
            tgt = (m_del.group(1) or m_del.group(2) or "").strip()
            return ("fs_delete_recycle", {"intent": "fs_delete_recycle", "path": tgt})

        m_rb = re.match(r"^restore\s+[\"']?(.+?)[\"']?\s+from\s+(?:the\s+)?recycle\s+bin[?.!]*$", orig, flags=re.I)
        if m_rb:
            return ("fs_restore_recycle", {"intent": "fs_restore_recycle", "query": m_rb.group(1).strip()})

        m_cmp = re.match(r"^compare\s+[\"']?(.+?)[\"']?\s+(?:and|with|vs\.?)\s+[\"']?(.+?)[\"']?[?.!]*$", orig, flags=re.I)
        if m_cmp and ("." in m_cmp.group(1) or "\\" in m_cmp.group(1)):
            return ("fs_compare_docs", {"intent": "fs_compare_docs", "path1": m_cmp.group(1).strip(), "path2": m_cmp.group(2).strip()})

        m_w = re.match(r"^(?:watch|monitor)\s+(?:my\s+)?(.+?)(?:\s+folder|\s+directory)?(?:\s+for\s+changes)?[?.!]*$", lower)
        if m_w and "screen" not in lower:
            return ("fs_watch_start", {"intent": "fs_watch_start", "path": m_w.group(1).strip()})

        m_hash = re.match(r"^(?:hash|sha256|md5|metadata|file\s+info)\s+(?:of|for)\s+[\"']?(.+?)[\"']?[?.!]*$", orig, flags=re.I)
        if m_hash:
            return ("fs_metadata", {"intent": "fs_metadata", "path": m_hash.group(1).strip()})

        m_lock = re.match(r"^(?:who\s+is\s+(?:locking|using)|what\s+is\s+using|check\s+locks?\s+on)\s+[\"']?(.+?)[\"']?[?.!]*$", orig, flags=re.I)
        if m_lock:
            return ("fs_file_locks", {"intent": "fs_file_locks", "path": m_lock.group(1).strip()})

        return None

    def _handle_gmail_slash(self, g_arg: str, event: AgentEvent, fallback_ws: str) -> AgentResponse:
        if not g_arg or g_arg.lower() in {"status", "info"}:
            return self._dispatch_and_track("gmail_status", event, {"intent": "gmail_status"})

        parts = g_arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"connect", "auth", "login"}:
            return self._dispatch_and_track("gmail_connect", event, {"intent": "gmail_connect"})
        if sub in {"test", "verify", "check", "labels"}:
            return self._dispatch_and_track("gmail_test", event, {"intent": "gmail_test"})
        if sub in {"disconnect", "logout", "unlink", "revoke"}:
            return self._dispatch_and_track("gmail_disconnect", event, {"intent": "gmail_disconnect"})
        if sub in {"list", "recent", "inbox"}:
            count = 10
            if rest.isdigit():
                count = max(1, min(25, int(rest)))
            return self._dispatch_and_track(
                "gmail_list", event, {"intent": "gmail_list", "max_results": count}
            )
        if sub in {"latest", "newest", "new"}:
            count = 5
            if rest.isdigit():
                count = max(1, min(10, int(rest)))
            return self._dispatch_and_track(
                "gmail_latest", event, {"intent": "gmail_latest", "max_results": count}
            )
        if sub in {"search", "find"}:
            return self._dispatch_and_track(
                "gmail_search", event, {"intent": "gmail_search", "query": rest}
            )
        if sub in {"read", "open", "view"}:
            return self._dispatch_and_track(
                "gmail_read", event, {"intent": "gmail_read", "message_id": rest}
            )
        if sub in {"summarize", "summary", "tldr"}:
            return self._dispatch_and_track(
                "gmail_summarize",
                event,
                {"intent": "gmail_summarize", "target": rest, "target_path": fallback_ws},
            )
        return self._dispatch_and_track(
            "gmail_search", event, {"intent": "gmail_search", "query": g_arg}
        )

    def _match_gmail_nl(
        self, norm_text: str, original_text: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match read-only Gmail natural-language requests without launching Proton Mail or hijacking send limits."""
        lower = norm_text.lower().strip()
        orig_lower = original_text.lower().strip()

        # Respect explicit requests to open a specific external mail client or browser compose
        if lower.startswith("in gmail") or orig_lower.startswith("in gmail"):
            return None
        if any(ext_app in orig_lower for ext_app in ("proton mail", "protonmail", "outlook", "thunderbird")):
            return None
        if any(
            w in orig_lower
            for w in (
                "send email",
                "send an email",
                "send mail",
                "send a mail",
                "reply to",
                "forward email",
                "forward mail",
                "delete email",
                "delete mail",
                "trash email",
                "modify email",
            )
        ):
            return None

        if any(k in lower for k in ("disconnect gmail", "unlink gmail", "sign out of gmail", "logout gmail")):
            return ("gmail_disconnect", {"intent": "gmail_disconnect"})
        if any(k in lower for k in ("connect gmail", "connect my gmail", "link gmail", "authorize gmail", "login gmail")):
            return ("gmail_connect", {"intent": "gmail_connect"})
        if any(k in lower for k in ("test gmail", "test my gmail", "verify gmail", "gmail connection", "check gmail labels")):
            return ("gmail_test", {"intent": "gmail_test"})
        if any(k in lower for k in ("gmail status", "is gmail connected")):
            return ("gmail_status", {"intent": "gmail_status"})

        m_sum = re.match(
            r"^(?:summarize|summarise|summary\s+of)\s+(?:my\s+|the\s+)?(?:recent\s+|latest\s+|newest\s+)?(?:e-?mails?|mails?|gmail|inbox|messages?)(?:\s+(?:from|about|for|matching)\s+(.+))?[?.!]*$",
            lower,
        ) or re.match(
            r"^(?:summarize|summarise)\s+(?:e-?mail|mail|message)\s+(?:#?\s*)?([A-Za-z0-9_-]+)[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_sum:
            target = (m_sum.group(1) or "").strip() if m_sum.lastindex else ""
            return ("gmail_summarize", {"intent": "gmail_summarize", "target": target})

        m_search = (
            re.match(
                r"^(?:search|find|check|show|read|get)\s+(?:my\s+|in\s+|for\s+)?(?:any\s+)?(?:recent\s+|latest\s+)?(?:e-?mails?|mails?|gmail|inbox)\s+(?:for|about|from|with|regarding)\s+(.+?)[?.!]*$",
                norm_text.strip(),
                flags=re.I,
            )
            or re.match(
                r"^(?:search|find)\s+(?:my\s+|in\s+)?(?:e-?mails?|mails?|gmail|inbox)\s+(.+?)[?.!]*$",
                norm_text.strip(),
                flags=re.I,
            )
            or re.match(
                r"^(?:any|do\s+i\s+have\s+any)\s+(?:new\s+|recent\s+)?(?:e-?mails?|mails?)\s+(?:from|about|for)\s+(.+?)[?.!]*$",
                norm_text.strip(),
                flags=re.I,
            )
        )
        if m_search:
            q_val = m_search.group(1).strip()
            if q_val:
                return ("gmail_search", {"intent": "gmail_search", "query": q_val})

        m_read = re.match(
            r"^(?:read|open|show)\s+(?:e-?mail|mail|gmail\s+message|message)\s+(?:#?\s*)?(\d+|[A-Za-z0-9_-]{12,})[?.!]*$",
            norm_text.strip(),
            flags=re.I,
        )
        if m_read:
            return ("gmail_read", {"intent": "gmail_read", "message_id": m_read.group(1).strip()})

        # Natural latest-mail queries ("check my latest mail", "read my latest email", "tell me my latest messages", "any new mail?")
        if re.search(
            r"\b(?:latest|newest|most\s+recent|last|new|unread)\s+(?:e-?mails?|mails?|gmail(?:\s+messages?)?|inbox\s+messages?|messages?)\b",
            lower,
        ) and not any(w in lower for w in ("discord", "whatsapp", "slack", "notification", "afk")):
            return ("gmail_latest", {"intent": "gmail_latest", "max_results": 5})

        if any(
            k in lower
            for k in (
                "check my mail",
                "check mail",
                "read my mail",
                "open my mail",
                "show my mail",
                "tell me my mail",
                "what's in my inbox",
                "whats in my inbox",
                "check my inbox",
                "check inbox",
                "check my gmail",
                "read my gmail",
                "tell me my gmail",
                "check my emails",
                "read my emails",
                "read recent emails",
                "tell me my emails",
            )
        ):
            return ("gmail_latest", {"intent": "gmail_latest", "max_results": 5})

        if any(
            k in lower
            for k in (
                "list recent emails",
                "list my emails",
                "list my mails",
                "list mails",
                "show recent emails",
                "show my emails",
                "show my mails",
                "recent emails",
                "recent mails",
                "latest emails",
                "my mails",
                "my emails",
            )
        ):
            return ("gmail_list", {"intent": "gmail_list", "max_results": 10})

        return None

    def _match_part4_afk_nl(
        self, norm_text: str, original_text: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match natural-language Part 4 AFK digest, notification Q&A, and inbox-clear phrasings."""
        lower = norm_text.lower().strip()
        orig_lower = original_text.lower().strip()

        if any(
            k in lower
            for k in (
                "clear notifications",
                "clear my notifications",
                "mark notifications read",
                "dismiss notifications",
                "clear afk digest",
            )
        ):
            return ("afk_clear", {"intent": "afk_clear", "target_path": fallback_ws})

        if any(
            k in orig_lower
            for k in (
                "what did i miss",
                "while i was away",
                "show my notifications",
                "check my notifications",
                "show notifications",
                "show digest",
                "show afk digest",
                "missed notifications",
                "any missed alerts",
                "missed alerts",
            )
        ):
            return ("afk_digest", {"intent": "afk_digest", "target_path": fallback_ws})

        if any(
            k in orig_lower
            for k in (
                "did any script fail",
                "did any job fail",
                "did my training finish",
                "did my script finish",
                "any discord messages",
                "summarize my notifications",
                "what happened while i was away",
                "any urgent alerts",
                "any errors while i was away",
            )
        ):
            return ("afk_qa", {"intent": "afk_qa", "query": original_text.strip(), "target_path": fallback_ws})

        return None

    def _handle_gdrive_slash(self, gd_arg: str, event: AgentEvent, fallback_ws: str) -> AgentResponse:
        if not gd_arg or gd_arg.lower() in {"status", "info"}:
            return self._dispatch_and_track("gdrive_status", event, {"intent": "gdrive_status"})

        parts = gd_arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"connect", "auth", "login"}:
            return self._dispatch_and_track("gdrive_connect", event, {"intent": "gdrive_connect"})
        if sub in {"test", "verify", "check"}:
            return self._dispatch_and_track("gdrive_test", event, {"intent": "gdrive_test"})
        if sub in {"disconnect", "logout", "unlink", "revoke"}:
            return self._dispatch_and_track("gdrive_disconnect", event, {"intent": "gdrive_disconnect"})
        if sub in {"ls", "list", "files", "recent"}:
            return self._dispatch_and_track(
                "gdrive_list", event, {"intent": "gdrive_list", "folder": rest.strip("\"'"), "query": ""}
            )
        if sub in {"search", "find"}:
            return self._dispatch_and_track("gdrive_search", event, {"intent": "gdrive_search", "query": rest.strip("\"'")})
        if sub in {"read", "open", "view", "cat"}:
            return self._dispatch_and_track("gdrive_read", event, {"intent": "gdrive_read", "target": rest.strip("\"'")})
        if sub in {"summarize", "summary", "tldr"}:
            return self._dispatch_and_track(
                "gdrive_summarize", event, {"intent": "gdrive_summarize", "target": rest.strip("\"'"), "target_path": fallback_ws}
            )
        if sub in {"download", "get", "export"}:
            src, dst = self._split_arrow_pair(rest) if "->" in rest else (rest.strip("\"'"), "")
            return self._dispatch_and_track("gdrive_download", event, {"intent": "gdrive_download", "target": src, "dest_dir": dst})
        if sub in {"upload", "put"}:
            src, dst_folder = self._split_arrow_pair(rest) if "->" in rest else (rest.strip("\"'"), "")
            local_p = self._resolve_dir_arg(src, fallback_ws, kind_hint="file") if src else ""
            return self._dispatch_and_track(
                "gdrive_upload",
                event,
                {"intent": "gdrive_upload", "local_path": local_p, "parent": dst_folder, "raw_query": src},
            )
        if sub in {"mkdir", "newfolder"}:
            folder_n, parent_f = self._split_arrow_pair(rest) if "->" in rest else (rest.strip("\"'"), "")
            return self._dispatch_and_track("gdrive_mkdir", event, {"intent": "gdrive_mkdir", "name": folder_n, "parent": parent_f})
        if sub in {"create", "new", "touch", "doc"}:
            content = ""
            m_c = re.search(r"--content\s+(?:\"([^\"]*)\"|'([^']*)'|(.+))$", rest, flags=re.I)
            if m_c:
                content = (m_c.group(1) or m_c.group(2) or m_c.group(3) or "").strip()
                rest = rest[: m_c.start()].strip()
            name_part, parent_f = self._split_arrow_pair(rest) if "->" in rest else (rest.strip("\"'"), "")
            return self._dispatch_and_track(
                "gdrive_create_file",
                event,
                {"intent": "gdrive_create_file", "name": name_part, "content": content, "parent": parent_f, "as_google_doc": sub == "doc"},
            )
        if sub in {"edit", "write", "update", "append"}:
            tgt, body = self._split_arrow_pair(rest)
            return self._dispatch_and_track(
                "gdrive_edit_file",
                event,
                {"intent": "gdrive_edit_file", "target": tgt, "content": body, "append": sub == "append"},
            )
        if sub in {"rename", "mv-name"}:
            tgt, new_n = self._split_arrow_pair(rest)
            return self._dispatch_and_track("gdrive_rename", event, {"intent": "gdrive_rename", "target": tgt, "new_name": new_n})
        if sub in {"move", "mv"}:
            tgt, dst_f = self._split_arrow_pair(rest)
            return self._dispatch_and_track("gdrive_move", event, {"intent": "gdrive_move", "target": tgt, "dest_folder": dst_f})
        if sub in {"permissions", "perms", "access"}:
            return self._dispatch_and_track("gdrive_permissions", event, {"intent": "gdrive_permissions", "target": rest.strip("\"'")})
        if sub == "share":
            toks = rest.split()
            tgt = toks[0].strip("\"'") if toks else ""
            email = ""
            role = "reader"
            anyone = False
            for t in toks[1:]:
                tl = t.lower()
                if "@" in t:
                    email = t.strip(",")
                elif tl in {"viewer", "reader", "read", "editor", "writer", "write", "commenter"}:
                    role = tl
                elif tl in {"link", "anyone", "public"}:
                    anyone = True
            return self._dispatch_and_track(
                "gdrive_share",
                event,
                {"intent": "gdrive_share", "target": tgt, "email": email, "role": role, "anyone_with_link": anyone or not email},
            )
        if sub in {"unshare", "revoke"}:
            toks = rest.split(None, 1)
            tgt = toks[0].strip("\"'") if toks else ""
            who = toks[1].strip("\"'") if len(toks) > 1 else ""
            return self._dispatch_and_track("gdrive_unshare", event, {"intent": "gdrive_unshare", "target": tgt, "email": who})
        if sub in {"trash", "delete", "rm"}:
            return self._dispatch_and_track("gdrive_trash", event, {"intent": "gdrive_trash", "target": rest.strip("\"'")})
        if sub in {"web", "open-web"}:
            return self._dispatch_and_track("gdrive_open_web", event, {"intent": "gdrive_open_web", "target": rest.strip("\"'")})

        return self._dispatch_and_track("gdrive_search", event, {"intent": "gdrive_search", "query": gd_arg})

    def _match_gdrive_nl(
        self, norm_text: str, original_text: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match natural-language Google Drive commands without stealing local drive ('D drive') commands."""
        lower = norm_text.lower().strip()
        orig = original_text.strip()
        orig_low = orig.lower()

        if lower.startswith("in google drive") and any(w in lower for w in ("browser", "brave", "chrome", "edge", "tab")):
            return None

        if any(k in lower for k in ("disconnect google drive", "disconnect my google drive", "disconnect drive", "unlink google drive", "unlink drive")):
            return ("gdrive_disconnect", {"intent": "gdrive_disconnect"})
        if any(k in lower for k in ("connect google drive", "connect my google drive", "connect drive", "connect my drive", "link google drive", "authorize google drive")):
            return ("gdrive_connect", {"intent": "gdrive_connect"})
        if any(k in lower for k in ("test google drive", "test drive", "verify google drive", "google drive status", "is google drive connected")):
            intent_n = "gdrive_test" if ("test" in lower or "verify" in lower) else "gdrive_status"
            return (intent_n, {"intent": intent_n})

        # Share with email or generate public link ("share notes.md on google drive with alice@gmail.com as editor")
        m_share_email = re.search(
            r"share\s+(?:file\s+|folder\s+)?[\"']?(.+?)[\"']?\s+(?:(?:on|in|from)\s+(?:google\s+drive|gdrive|my\s+drive)\s+)?with\s+([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})(?:\s+(?:as|with)\s+(viewer|reader|editor|writer|commenter))?(?:\s+(?:on|in)\s+(?:google\s+drive|gdrive|my\s+drive))?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_share_email:
            tgt = re.sub(r"\s+(?:on|in|from)\s+(?:google\s+drive|gdrive|my\s+drive)$", "", m_share_email.group(1), flags=re.I).strip()
            return (
                "gdrive_share",
                {
                    "intent": "gdrive_share",
                    "target": tgt,
                    "email": m_share_email.group(2).strip(),
                    "role": (m_share_email.group(3) or "reader").lower(),
                    "anyone_with_link": False,
                },
            )

        # Require explicit Google Drive / gdrive / my drive mention for all other patterns
        mentions_gdrive = bool(re.search(r"\b(?:google\s+drive|gdrive|my\s+drive)\b", orig_low))
        if not mentions_gdrive:
            return None

        if re.search(r"\b(?:share|get\s+(?:a\s+)?share\s+link|make\s+public|share\s+link)\b", lower):
            m_sh = re.search(r"(?:share|link\s+for)\s+[\"']?(.+?)[\"']?(?:\s+(?:on|in|from)\s+(?:google\s+drive|gdrive|my\s+drive))?[?.!]*$", orig, flags=re.I)
            tgt = m_sh.group(1).strip() if m_sh else ""
            role = "editor" if any(w in lower for w in ("editor", "edit access", "writer")) else "reader"
            return ("gdrive_share", {"intent": "gdrive_share", "target": tgt, "email": "", "role": role, "anyone_with_link": True})

        m_unsh = re.search(
            r"(?:unshare|revoke\s+access|remove\s+access)\s+(?:for\s+)?(\S+)\s+(?:from|on)\s+[\"']?(.+?)[\"']?(?:\s+(?:on|in)\s+(?:google\s+drive|gdrive|my\s+drive))?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_unsh:
            return ("gdrive_unshare", {"intent": "gdrive_unshare", "target": m_unsh.group(2).strip(), "email": m_unsh.group(1).strip()})

        m_perms = re.search(r"(?:who\s+has\s+access\s+to|check\s+permissions\s+(?:on|for)|permissions\s+for)\s+[\"']?(.+?)[\"']?(?:\s+(?:on|in)\s+(?:google\s+drive|gdrive|my\s+drive))?[?.!]*$", orig, flags=re.I)
        if m_perms:
            return ("gdrive_permissions", {"intent": "gdrive_permissions", "target": m_perms.group(1).strip()})

        # Upload in ANY natural word order (also handles minor typos normalized in norm_text, e.g. "uplaod", "dot pptx"):
        #   - "upload finalfinaldraft.pptx to google drive"
        #   - "upload finalfinaldraft.pptx from fe seminar to google drive"
        #   - "finalfinaldraft.pptx upload to google drive"
        #   - "put/send/save/copy/push finalfinaldraft.pptx to/on google drive"
        m_up = (
            re.search(
                r"^(?:upload|put|send|save|copy|push|back\s*up)\s+(?:file\s+|the\s+file\s+)?[\"']?(.+?)[\"']?\s+(?:to|into|in|on|onto)\s+(?:(?:folder\s+)[\"']?(.+?)[\"']?\s+(?:on|in)\s+)?(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
                norm_text.strip(),
                flags=re.I,
            )
            or re.search(
                r"^[\"']?(.+?)[\"']?\s+(?:upload|put|send|save|push)\s+(?:to|into|in|on|onto)\s+(?:(?:folder\s+)[\"']?(.+?)[\"']?\s+(?:on|in)\s+)?(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
                norm_text.strip(),
                flags=re.I,
            )
        )
        if m_up:
            raw_src = re.sub(r"\s+", " ", m_up.group(1)).strip()
            # Normalize "finalfinaldraft.pptx from fe seminar" -> "fe seminar/finalfinaldraft.pptx"
            m_from = re.match(r"^[\"']?(.+?)[\"']?\s+(?:from|in|inside)\s+(?:the\s+|my\s+)?[\"']?(.+?)[\"']?(?:\s+folder|\s+directory)?$", raw_src, flags=re.I)
            if m_from and not re.match(r"^[A-Za-z]:[\\/]", m_from.group(1).strip()):
                raw_src = f"{m_from.group(2).strip()}/{m_from.group(1).strip()}"
            # Only pass literal/special local paths directly; let GDriveAgent._propose_upload run global PC search once!
            if re.match(r"^[A-Za-z]:", raw_src) or raw_src.startswith(("\\\\", "//", "\\??\\")):
                local_p = self._resolve_dir_arg(raw_src, fallback_ws, kind_hint="file")
            else:
                cand_ws = Path(fallback_ws) / raw_src
                cand_def = Path(self._default_root) / raw_src
                local_p = str(cand_ws) if cand_ws.exists() else (str(cand_def) if cand_def.exists() else str(cand_ws))
            return (
                "gdrive_upload",
                {
                    "intent": "gdrive_upload",
                    "local_path": local_p,
                    "parent": (m_up.group(2) or "").strip(),
                    "raw_query": raw_src,
                },
            )

        m_dl = re.search(
            r"^download\s+[\"']?(.+?)[\"']?\s+from\s+(?:google\s+drive|gdrive|my\s+drive)(?:\s+(?:to|into)\s+[\"']?(.+?)[\"']?)?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_dl:
            return ("gdrive_download", {"intent": "gdrive_download", "target": m_dl.group(1).strip(), "dest_dir": (m_dl.group(2) or "").strip()})

        m_mkdir = re.search(
            r"(?:create|make|new)\s+(?:a\s+)?(?:folder|directory)\s+(?:named\s+|called\s+)?[\"']?(.+?)[\"']?\s+(?:in|on|inside)\s+(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_mkdir:
            return ("gdrive_mkdir", {"intent": "gdrive_mkdir", "name": m_mkdir.group(1).strip(), "parent": ""})

        m_cf = re.search(
            r"(?:create|make|new)\s+(?:a\s+)?(?:(google\s+doc|doc)|file)\s+(?:(?:named|called|name)\s+)?[\"']?(.+?)[\"']?(?:\s+(?:with\s+content|saying)\s+[\"'](.+?)[\"'])?\s+(?:in|on|inside)\s+(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_cf:
            return (
                "gdrive_create_file",
                {
                    "intent": "gdrive_create_file",
                    "name": m_cf.group(2).strip(),
                    "content": (m_cf.group(3) or "").strip(),
                    "parent": "",
                    "as_google_doc": bool(m_cf.group(1)),
                },
            )

        m_edit = re.search(
            r"(?:edit|update|append(?:\s+to)?|write\s+to)\s+[\"']?(.+?)[\"']?\s+(?:in|on)\s+(?:google\s+drive|gdrive|my\s+drive)\s+(?:with|to|saying)\s+[\"']?(.+?)[\"']?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_edit:
            return (
                "gdrive_edit_file",
                {
                    "intent": "gdrive_edit_file",
                    "target": m_edit.group(1).strip(),
                    "content": m_edit.group(2).strip(),
                    "append": "append" in lower,
                },
            )

        m_ren = re.search(
            r"rename\s+[\"']?(.+?)[\"']?\s+(?:in|on)\s+(?:google\s+drive|gdrive|my\s+drive)\s+to\s+[\"']?(.+?)[\"']?[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_ren:
            return ("gdrive_rename", {"intent": "gdrive_rename", "target": m_ren.group(1).strip(), "new_name": m_ren.group(2).strip()})

        m_tr = re.search(
            r"(?:delete|trash|remove)\s+[\"']?(.+?)[\"']?\s+(?:from|in|on)\s+(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_tr:
            return ("gdrive_trash", {"intent": "gdrive_trash", "target": m_tr.group(1).strip()})

        m_sum = re.search(
            r"(?:summarize|summarise|read|open)\s+[\"']?(.+?)[\"']?\s+(?:from|in|on)\s+(?:google\s+drive|gdrive|my\s+drive)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_sum:
            intent_n = "gdrive_summarize" if "summar" in lower else "gdrive_read"
            return (intent_n, {"intent": intent_n, "target": m_sum.group(1).strip()})

        m_src = re.search(
            r"(?:search|find)\s+(?:my\s+|in\s+)?(?:google\s+drive|gdrive|my\s+drive)\s+(?:for\s+)?(.+?)[?.!]*$",
            orig,
            flags=re.I,
        )
        if m_src:
            return ("gdrive_search", {"intent": "gdrive_search", "query": m_src.group(1).strip()})

        if any(w in lower for w in ("list", "show", "check", "open", "files", "folders", "what's in", "whats in")):
            return ("gdrive_list", {"intent": "gdrive_list", "query": "", "folder": ""})

        return None

    def _match_part3_visual_nl(
        self, norm_text: str, original_text: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Match natural-language Part 3 visual, notebook, clipboard, and Visual KB phrasings."""
        lower = norm_text.lower().strip()
        orig_lower = original_text.lower().strip()

        # Watch Mode toggle
        if re.search(r"\b(watch\s+mode|watching\s+my\s+screen)\b", lower):
            enabled = not any(w in lower for w in ("off", "stop", "disable", "pause"))
            return ("watch_mode_toggle", {"intent": "watch_mode_toggle", "enabled": enabled, "target_path": fallback_ws})

        # Save to Visual KB / Mark solved
        if any(
            k in lower
            for k in (
                "mark solved",
                "mark this solved",
                "save to visual kb",
                "save this to visual kb",
                "save to kb",
                "save this fix to kb",
                "save this to knowledge base",
            )
        ):
            return ("visual_kb_save", {"intent": "visual_kb_save", "solution": "", "target_path": fallback_ws})

        # Search / list / conversational recall against Visual KB
        m_kb_q = re.match(
            r"^(?:search|find\s+in|check|query|look\s+up\s+in)\s+(?:my\s+|the\s+)?(?:visual\s+kb|visual\s+knowledge\s+base|kb)\s*(?:for\s+)?(.*)$",
            lower,
        )
        if m_kb_q:
            return (
                "visual_kb_search",
                {"intent": "visual_kb_search", "query": m_kb_q.group(1).strip(), "target_path": fallback_ws},
            )
        if any(
            k in lower
            for k in (
                "show visual kb",
                "show my visual kb",
                "open visual kb",
                "list visual kb",
                "visual knowledge base",
                "saved visual",
            )
        ):
            return ("visual_kb_search", {"intent": "visual_kb_search", "query": "", "target_path": fallback_ws})
        if re.search(
            r"\b(?:remember\s+that|did\s+we\s+(?:fix|solve)|what\s+was\s+(?:that|the)\s+(?:fix|solution|plot|chart|error)|past\s+fix\s+for)\b",
            orig_lower,
        ) and any(
            w in orig_lower
            for w in ("error", "fix", "traceback", "plot", "chart", "snip", "screenshot", "bug", "oom", "exception", "loss", "kb")
        ):
            return ("visual_kb_search", {"intent": "visual_kb_search", "query": original_text.strip(), "target_path": fallback_ws})

        # Clipboard image snip / explain
        if any(
            k in lower
            for k in (
                "explain this snip",
                "explain my snip",
                "explain clipboard",
                "explain my clipboard",
                "explain this image",
                "explain this plot",
                "explain this chart",
                "explain this screenshot",
            )
        ):
            return ("visual_explain_image", {"intent": "visual_explain_image", "image_path": None, "target_path": fallback_ws})
        if any(k in lower for k in ("clipboard snip", "check clipboard image", "capture clipboard", "grab clipboard")):
            return ("clipboard_snip", {"intent": "clipboard_snip", "target_path": fallback_ws})

        # Explicit .ipynb notebook inspection (without requiring a screenshot)
        if any(
            k in lower
            for k in (
                "inspect notebook",
                "inspect my notebook",
                "inspect ipynb",
                "inspect my ipynb",
                "read my notebook",
                "read my ipynb",
                "check my ipynb",
                "show notebook cells",
            )
        ):
            loc, _ = extract_drive_or_location(original_text, fallback_ws=fallback_ws)
            nb_path = loc if (loc and loc.lower().endswith(".ipynb")) else None
            return (
                "ipynb_inspect",
                {"intent": "ipynb_inspect", "notebook_path": nb_path, "target_path": fallback_ws},
            )

        # Snap & Help / Visual screen + IDE/Jupyter error diagnosis
        if any(
            k in orig_lower
            for k in (
                "look at my screen",
                "see my screen",
                "read my screen",
                "what's on my screen",
                "whats on my screen",
                "what is on my screen",
                "snap my screen",
                "snap and help",
                "snap & help",
                "take a screenshot",
                "fix this error",
                "fix my error",
                "debug my screen",
                "jupyter notebook crashing",
                "jupyter error",
                "check my jupyter",
                "notebook crashing",
                "error on my screen",
            )
        ):
            return ("snap_help", {"intent": "snap_help", "target_path": fallback_ws})

        return None

    @staticmethod
    def _format_ambiguous_suggestions(candidates: list[Any], entities: Any) -> tuple[list[str], list[str]]:
        topic = (getattr(entities, "topic_text", "") or "").strip() or "that"
        specs: dict[str, tuple[str, str]] = {
            "play_media": (f"Play/listen to media — e.g. `play {topic} on spotify`", f"play {topic} on spotify"),
            "browser_open_tab": (f"Open a website tab — e.g. `open {topic} in brave`", f"open {topic} in brave"),
            "web_search": (f"Search the web — e.g. `search {topic}`", f"search {topic}"),
            "open_drive_or_folder": ("Open a drive or folder — e.g. `open D drive`", "open D drive"),
            "open_app": (f"Launch an application — e.g. `open {topic}`", f"open {topic}"),
            "pc_search": (f"Find a file on your PC — e.g. `find {topic}`", f"find {topic}"),
            "git_summary": ("Check Git status & recent changes — `check my git changes`", "check my git changes"),
            "workspace_tree": ("List files in the current workspace — `show files here`", "show files here"),
            "workspace_advise": ("Review project structure — `how should I organize this project?`", "how should I organize this project?"),
            "workspace_mkdir": (f"Create a new folder — `create folder {topic} on D drive`", f"create folder {topic} on D drive"),
            "workspace_create_file": (f"Create a new file — `create file {topic}.md on D drive`", f"create file {topic}.md on D drive"),
            "workspace_scaffold": (f"Create a starter project — `create a python project called {topic} on D drive`", f"create a python project called {topic} on D drive"),
            "workspace_rename": ("Rename a file or folder — `rename old.txt to new.txt`", "show files here"),
            "windows_settings": ("Open a Windows Settings page — e.g. `bluetooth settings`", "bluetooth settings"),
            "app_list": ("List installed apps — `what apps do I have?`", "what apps do I have?"),
            "status": ("Check Sidekick RAM & status — `show status`", "show status"),
        }
        lines: list[str] = []
        chips: list[str] = []
        for c in candidates:
            label, cmd = specs.get(c.intent, (c.intent, ""))
            lines.append(f"• {label} *({int(c.score * 100)}% match)*")
            if cmd and cmd not in chips:
                chips.append(cmd)
        return lines, chips

    def _execute_task_step(self, step, snapshot, parent_event: AgentEvent, plan_id: str) -> AgentResponse:
        task_event = AgentEvent(
            trigger="chat",
            text=str(step.params.get("text") or ""),
            mode=parent_event.mode,
            workspace_path=snapshot.directory_path,
            target_hwnd=parent_event.target_hwnd,
            metadata={"task_plan_step": step.step_id},
        )
        response = self.handle(task_event)
        if response.proposal is not None:
            self._task_proposal_previews[response.proposal.action_id] = response.message
            self._task_action_owners[response.proposal.action_id] = plan_id
        return response

    def _handle_checkpoint_voice_decision(self, *, approved: bool) -> AgentResponse | None:
        """Resolve an active TaskPlan or pending ActionProposal from a voice/chat approval phrase."""
        if self._task_planner is not None:
            plan_id = self._task_planner.active_plan_id()
            if plan_id is not None:
                plan = self._task_planner.get_plan(plan_id)
                if plan is not None and plan.status == "awaiting_approval":
                    pending_action = self._task_planner.pending_action_id(plan_id)
                    if pending_action and pending_action in self._pending:
                        return self.confirm_action(pending_action, approved)
                    return self.approve_task_plan(plan_id, approved=approved)
                if not approved and plan is not None and plan.status in {"running", "pending"}:
                    return self.cancel_task_plan(plan_id)
        if self._pending:
            last_action_id = list(self._pending.keys())[-1]
            return self.confirm_action(last_action_id, approved)
        return None

    def _should_use_task_planner(
        self, clauses: list[str], raw_text: str, event: AgentEvent
    ) -> bool:
        """Route multi-clause workspace/file/git/github goals through TaskPlanner without hijacking app chains."""
        if self._task_planner is None or event.metadata.get("task_plan_step"):
            return False
        if len(clauses) < 2 or len(clauses) > self._task_planner.MAX_STEPS:
            return False
        lower = raw_text.lower()
        # Keep universal desktop/media/browser multi-step chains on _execute_multi_clause
        app_chain_re = re.compile(
            r"\b(youtube|spotify|brave|chrome|edge|notepad|calculator|whatsapp|discord|vlc|bluetooth|wifi|settings|play\s+[\w\s]+)\b",
            re.IGNORECASE,
        )
        if app_chain_re.search(lower):
            return False
        workspace_goal_re = re.compile(
            r"\b(git|github|repo|repos|issue|issues|pull\s+request|pr|prs|publish|tree|workspace|folder|directory|files?|backup|archive|zip|unzip|extract|storage|drives?|largest|duplicates?|organize|rename|summarize|readme|scaffold|mkdir|touch|undo|status|inspect|convert)\b",
            re.IGNORECASE,
        )
        return bool(workspace_goal_re.search(lower))

    def _handle_interaction_mode_switch(
        self,
        target_mode: str,
        raw_text: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse:
        if target_mode not in {"voice", "text"}:
            resp = AgentResponse(
                message=(
                    "**Sidekick Interaction Modes:**\n"
                    "• **Voice Mode** (`/mode voice` or click **Voice Mode**): Continuous hands-free listening via WASAPI Shared Mic + AI STT + spoken replies + full access to every Sidekick command.\n"
                    "• **Text Mode** (`/mode text` or click **Text Mode**): Silent keyboard/chat workflow with mic disarmed."
                ),
                agent_id="coordinator",
                trace=["Coordinator: Listed interaction modes"],
                metadata={
                    "workspace_path": fallback_ws,
                    "quick_chips": ["/mode voice", "/mode text", "/mic status"],
                },
            )
            return self._record_turn(trigger=event.trigger, user_text=raw_text, intent="mode_info", response=resp)

        if target_mode == "voice":
            mic_note = ""
            if self._mic_manager is not None:
                st = self._mic_manager.ensure_mic_access(auto_unmute=True)
                mic_note = f"\n\n*{st.summary}*"
            msg = (
                "Switched to **Voice Mode**. Speak naturally anytime — every file, GitHub, Gmail, app, "
                "browser, and multi-step workspace task is active hands-free." + mic_note
            )
        else:
            msg = "Switched to **Text Mode**. Continuous microphone listening is off."

        resp = AgentResponse(
            message=msg,
            agent_id="coordinator",
            trace=[f"Coordinator: Switched interaction mode -> {target_mode}"],
            metadata={
                "workspace_path": fallback_ws,
                "set_interaction_mode": target_mode,
            },
        )
        return self._record_turn(
            trigger=event.trigger,
            user_text=raw_text,
            intent=f"mode_{target_mode}",
            response=resp,
        )

    def _handle_mic_command(
        self,
        arg: str,
        raw_text: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse:
        if self._mic_manager is None:
            return AgentResponse(
                message="Microphone manager is not initialized in this session.",
                agent_id="coordinator",
                ok=False,
            )
        sub = (arg or "status").strip()
        sub_low = sub.lower()

        if sub_low in {"settings", "privacy"}:
            opened = self._mic_manager.open_mic_privacy_settings()
            return self._record_turn(
                trigger=event.trigger,
                user_text=raw_text,
                intent="mic_settings",
                response=AgentResponse(
                    message=(
                        "Opened **Windows Microphone Privacy Settings**. Ensure *Microphone access* and "
                        "*Let desktop apps access your microphone* are turned **On**."
                        if opened
                        else "Open **Windows Settings → Privacy & security → Microphone** and allow desktop apps."
                    ),
                    agent_id="coordinator",
                    trace=["MicGuard: Opened Windows Microphone Privacy Settings"],
                    metadata={"workspace_path": fallback_ws},
                ),
            )

        if sub_low == "sound":
            self._mic_manager.open_sound_settings()
            return self._record_turn(
                trigger=event.trigger,
                user_text=raw_text,
                intent="mic_sound_settings",
                response=AgentResponse(
                    message="Opened **Windows Sound Settings**.",
                    agent_id="coordinator",
                    trace=["MicGuard: Opened Windows Sound Settings"],
                    metadata={"workspace_path": fallback_ws},
                ),
            )

        if sub_low == "release" or sub_low.startswith("release "):
            target_app = sub[7:].strip().strip("\"'") if len(sub) > 7 else ""
            apps = self._mic_manager.detect_other_mic_apps()
            releasable = [a for a in apps if a.can_release]
            if target_app:
                releasable = [
                    a for a in releasable
                    if a.app_name.lower() == target_app.lower() or target_app.lower() in a.app_name.lower()
                ]
            if not apps:
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=raw_text,
                    intent="mic_release",
                    response=AgentResponse(
                        message="No other application is currently taking microphone input — Sidekick has clear access.",
                        agent_id="coordinator",
                        trace=["MicGuard: No conflicting mic apps active"],
                        metadata={"workspace_path": fallback_ws},
                    ),
                )
            if not releasable:
                names = ", ".join(f"`{a.app_name}`" for a in apps)
                return self._record_turn(
                    trigger=event.trigger,
                    user_text=raw_text,
                    intent="mic_release",
                    response=AgentResponse(
                        message=(
                            f"Detected {names} using the microphone. Sidekick is already sharing the mic simultaneously "
                            "via **WASAPI Shared Mode**; to mute it in that app, toggle its in-app mic button."
                        ),
                        agent_id="coordinator",
                        trace=["MicGuard: WASAPI Shared active; app not auto-closable"],
                        metadata={"workspace_path": fallback_ws},
                    ),
                )
            chosen = releasable[0]
            proposal = ActionProposal(
                kind="mic_release_app",
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                target_path=chosen.exe_path or chosen.app_name,
                app_target=chosen.app_name,
                summary=f"Close `{chosen.app_name}` (PID {', '.join(str(p) for p in chosen.pids[:4])}) to keep microphone open exclusively for Sidekick",
                payload={"app_name": chosen.app_name, "pids": chosen.pids},
            )
            self._pending[proposal.action_id] = ("coordinator", proposal)
            return self._record_turn(
                trigger=event.trigger,
                user_text=raw_text,
                intent="mic_release_propose",
                response=AgentResponse(
                    message=(
                        f"`{chosen.app_name}` is currently taking microphone input. Sidekick can share the mic "
                        f"simultaneously via WASAPI, or close `{chosen.app_name}` to free the mic exclusively — confirm below (or say **approve**):"
                    ),
                    agent_id="coordinator",
                    proposal=proposal,
                    trace=[f"MicGuard: Proposed releasing mic from {chosen.app_name}"],
                    metadata={"workspace_path": fallback_ws},
                ),
            )

        st = self._mic_manager.ensure_mic_access(auto_unmute=True, force_probe=True)
        lines = [
            f"### Microphone Access & Sharing Status — `{'READY' if st.ready else 'ACTION NEEDED'}`",
            f"• **Windows Privacy Permission:** `{'Allowed' if (st.privacy_allowed and st.desktop_apps_allowed) else 'Blocked'}`",
            f"• **Active Input Stream:** `{st.device_name or 'None'}` (`{st.host_api or 'N/A'}` @ `{st.native_sample_rate} Hz`)",
            f"• **Endpoint Volume:** `{st.volume_pct:.0f}%` (`{'Unmuted' if not st.muted else 'Muted'}`)"
            + (" *(auto-unmuted on check)*" if st.was_auto_unmuted else ""),
        ]
        chips: list[str] = ["/mode voice", "/mode text"]
        if st.other_active_apps:
            app_list = ", ".join(f"`{a.app_name}`" for a in st.other_active_apps)
            lines.append(
                f"• **Other Apps Using Mic ({len(st.other_active_apps)}):** {app_list} — "
                "**Sidekick is simultaneously accepting mic input via WASAPI Shared Mode.**"
            )
            for a in st.other_active_apps[:2]:
                if a.can_release:
                    chips.insert(0, f"/mic release {a.app_name}")
        else:
            lines.append("• **Other Apps Using Mic:** None detected — dedicated clean stream.")
        if not st.privacy_allowed or not st.desktop_apps_allowed:
            chips.insert(0, "/mic settings")
            lines.append(f"• **Fix:** Click `/mic settings` to enable desktop microphone access.")
        elif st.error and not st.ready:
            chips.insert(0, "/mic sound")
            lines.append(f"• **Diagnostic:** {st.error}")

        return self._record_turn(
            trigger=event.trigger,
            user_text=raw_text,
            intent="mic_status",
            response=AgentResponse(
                message="\n".join(lines),
                agent_id="coordinator",
                trace=[f"MicGuard: ready={st.ready}, other_apps={len(st.other_active_apps)}"],
                ok=st.ready,
                metadata={
                    "workspace_path": fallback_ws,
                    "mic_status": st.model_dump(mode="json"),
                    "quick_chips": chips[:4],
                },
            ),
        )

    def _execute_confirmed_mic_release(self, proposal: ActionProposal) -> AgentResponse:
        if self._mic_manager is None:
            return AgentResponse(message="Microphone manager unavailable.", agent_id="coordinator", ok=False)
        app_name = str(proposal.app_target or proposal.payload.get("app_name") or proposal.target_path)
        ok, msg = self._mic_manager.release_conflicting_app(app_name)
        self._audit.record(
            action_type="mic_release_app",
            target_path=app_name,
            risk_tier=proposal.risk_tier.value,
            decision="approved",
            outcome="released" if ok else "failed",
            agent_id="coordinator",
        )
        return AgentResponse(
            message=msg,
            agent_id="coordinator",
            trace=[f"MicGuard: Release {app_name} -> {'ok' if ok else 'failed'}"],
            ok=ok,
        )

    def _try_ai_voice_command_bridge(
        self,
        spoken_text: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse | None:
        """Translate casual spoken English into any canonical Sidekick command for 100% voice/text parity."""
        if self._model_router is None:
            return None
        prompt = (
            f"Active workspace: {fallback_ws}\n"
            f"Pending approval exists: {bool(self._pending or (self._task_planner and self._task_planner.active_plan_id()))}\n"
            f"Spoken user request: {spoken_text}\n\n"
            "Map the spoken user request to ONE exact Sidekick command if they want Sidekick to perform an action, "
            "or output CHAT if it is purely a general knowledge/coding question.\n"
            "Available Sidekick commands:\n"
            "- Files & Explorer: `/fs ls [path]`, `/fs storage`, `/fs search <query>`, `/fs read <file>`, "
            "`/fs create <file>`, `/fs mkdir <folder>`, `/fs copy <src> -> <dst>`, `/fs move <src> -> <dst>`, "
            "`/fs rename <path> -> <new_name>`, `/fs delete <path>`, `/fs duplicates [dir]`, `/fs organize <dir>`, "
            "`/fs zip <src> -> <dst.zip>`, `/fs unzip <archive>`, `/fs backup <path>`, `/fs undo`, `/fs policy`\n"
            "- GitHub: `/gh status`, `/gh repos`, `/gh search <query>`, `/gh files <owner/repo>`, "
            "`/gh issues [owner/repo]`, `/gh prs [owner/repo]`, `/gh publish <folder_path>`, `/gh push`, `/gh pull`\n"
            "- Gmail (CONNECTED — ALWAYS use these for any mail/email/inbox/latest messages request; NEVER open Proton Mail unless explicitly asked!): `/gmail latest`, `/gmail list`, `/gmail read <num>`, `/gmail search <query>`, `/gmail summarize`, `/gmail status`, `/gmail connect`\n"
            "- Google Drive (Read, Edit, Upload, Organize & Share): `/drive status`, `/drive connect`, `/drive test`, `/drive ls [folder]`, `/drive search <q>`, `/drive read <file>`, `/drive summarize <file>`, `/drive download <file>`, `/drive upload <local_path>`, `/drive mkdir <name>`, `/drive create <name> --content \"...\"`, `/drive edit <file> -> <text>`, `/drive rename <file> -> <new>`, `/drive share <file> <email|link> [viewer|editor]`\n"
            "- Workspace, Git & Multi-Agent Debug: `/debug [question]`, `/tree [path]`, `/git [path]`, `/scaffold <name> --template <python|ml|web>`, `/use <path>`, `/status`, `/logs`\n"
            "- Model Switching & Visual RAG: `/switch local`, `/switch cloud`, `/switch auto`, `/compare <prompt>`, `/kb list`, `/kb search <query>`, `/kb save [note]`\n"
            "- Visual RAG Research (YouTube, webpages, active screen): `/research <exact user request>` — USE THIS whenever the user asks in ANY phrasing to summarize, take notes on, create flashcards/quiz from, extract takeaways from, or research a YouTube video, lecture, currently playing video, open webpage/article/tab, or what is on their screen; preserve their exact request wording after `/research `!\n"
            "- Apps, Web & Media: `/open <app_or_path_or_url>`, `/in <browser> open <site>`, `/in spotify play <song>`, `/find <query>`\n"
            "- Screen, Digest & Modes: `/snap`, `/snip`, `/ipynb`, `/digest`, `/mic`, `/mic release`, `/mode text`, `/mode voice`\n"
            "- Multi-step tasks: `/plan <step 1>; <step 2>`\n"
            "- Confirm/Reject pending card: `approve` or `cancel`\n\n"
            "Output ONLY the single command line (no backticks, no explanation), or the single word CHAT."
        )
        try:
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="routing",
                    prompt=prompt,
                    folder_path=fallback_ws,
                    mode=event.mode,
                    history=self.get_history(4),
                    system_hint="Output a single canonical Sidekick command or CHAT.",
                )
            )
            candidate = (m_resp.text or "").strip().splitlines()[0].strip().strip("`\"'")
            if not candidate or candidate.upper() == "CHAT":
                return None
            low_cand = candidate.lower()
            valid_prefixes = (
                "/fs",
                "/gh",
                "/github",
                "/gmail",
                "/drive",
                "/gdrive",
                "/tree",
                "/git",
                "/scaffold",
                "/mkdir",
                "/touch",
                "/use",
                "/status",
                "/logs",
                "/open",
                "/in ",
                "/find",
                "/snap",
                "/snip",
                "/ipynb",
                "/digest",
                "/mic",
                "/mode",
                "/plan ",
                "/switch",
                "/compare",
                "/debug",
                "/research",
                "/kb",
            )
            if not (
                low_cand in {"approve", "cancel", "stop speaking"}
                or any(low_cand == p.strip() or low_cand.startswith(p) for p in valid_prefixes)
            ):
                return None
            mapped_ev = event.model_copy(
                update={
                    "trigger": "chat",
                    "text": candidate,
                    "metadata": {**(event.metadata or {}), "ai_command_mapped": True},
                }
            )
            resp = self.handle(mapped_ev)
            resp.trace = [
                f"AI Voice Command Bridge ({m_resp.model_used}): '{spoken_text}' -> '{candidate}'",
                *resp.trace,
            ]
            if resp.model_used == "local-rules":
                resp.model_used = m_resp.model_used
                resp.is_local = m_resp.is_local
                resp.routing_reason = m_resp.routing_reason
            return resp
        except Exception:
            return None

    def _handle_model_routing_switch(
        self,
        raw_target: str,
        raw_text: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse:
        mapping = {
            "local": "local",
            "offline": "local",
            "ollama": "local",
            "cloud": "cloud",
            "online": "cloud",
            "gemini": "cloud",
            "auto": "auto",
        }
        chosen = mapping.get((raw_target or "").strip().lower())
        if not chosen:
            return self._record_turn(
                trigger=event.trigger,
                user_text=raw_text,
                intent="model_switch_help",
                response=AgentResponse(
                    message=(
                        "**Model Orchestration Modes:**\n"
                        "• `/switch local` — 100% onboard Ollama (`qwen3:4b`, `qwen2.5-coder:3b`, `qwen2.5vl:3b`) + local CPU Whisper STT (zero internet calls).\n"
                        "• `/switch cloud` — Online Gemini (`gemini-3.5-flash-lite`) with automatic Secret Redaction Gate.\n"
                        "• `/switch auto` — 4-Rule Orchestration (Privacy Lock → Redaction → Live VRAM Guard → Task-Aware Model Selection)."
                    ),
                    agent_id="coordinator",
                    trace=["ModelRouter: Listed orchestration switch modes"],
                    metadata={
                        "workspace_path": fallback_ws,
                        "quick_chips": ["/switch local", "/switch cloud", "/switch auto", "/compare Explain Python decorators"],
                    },
                ),
            )
        labels = {
            "local": "Offline / Local Ollama (`qwen3:4b`, `qwen2.5-coder:3b`, `qwen2.5vl:3b`, local Whisper STT)",
            "cloud": "Online Cloud Gemini (`gemini-3.5-flash-lite` behind Secret Redaction Gate)",
            "auto": "Auto 4-Rule Orchestration (Local-first with Privacy Lock + VRAM Guard + Cloud escalation)",
        }
        ollama_status_note = ""
        if chosen in {"local", "auto"} and self._model_router is not None:
            local_p = getattr(self._model_router, "local_provider", None)
            ensure_fn = getattr(local_p, "ensure_running", None)
            if callable(ensure_fn):
                try:
                    up = bool(ensure_fn())
                    if up:
                        list_fn = getattr(local_p, "list_installed_models", None)
                        models = list_fn(force=True) if callable(list_fn) else []
                        ollama_status_note = (
                            f"\n\n*Local Ollama daemon online ({len(models)} model(s) ready).*"
                            if models
                            else "\n\n*Local Ollama daemon online.*"
                        )
                    elif chosen == "local":
                        ollama_status_note = "\n\n*Warning: Local Ollama daemon could not be reached on port 11434.*"
                except Exception:
                    pass
        return self._record_turn(
            trigger=event.trigger,
            user_text=raw_text,
            intent=f"model_switch_{chosen}",
            response=AgentResponse(
                message=f"Switched orchestration layer to **{chosen.upper()}** — {labels[chosen]}.{ollama_status_note}",
                agent_id="coordinator",
                is_local=(chosen != "cloud"),
                routing_reason=f"manual_switch_{chosen}",
                trace=[f"ModelRouter: Switched routing mode -> {chosen}"],
                metadata={
                    "workspace_path": fallback_ws,
                    "set_routing_mode": chosen,
                },
            ),
        )

    def _handle_model_compare(
        self,
        prompt_text: str,
        raw_text: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse:
        if self._model_router is None:
            return AgentResponse(
                message="Orchestration ModelRouter is not enabled in this build.",
                agent_id="coordinator",
                ok=False,
            )
        q = prompt_text.strip() or "In two sentences, explain how a Python generator saves memory."
        t0 = time.perf_counter()
        local_resp = self._model_router.infer(
            ModelRequest(
                task_type="chat",
                prompt=q,
                folder_path=fallback_ws,
                mode=RoutingMode.LOCAL_ONLY,
            )
        )
        local_ms = round((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        cloud_resp = self._model_router.infer(
            ModelRequest(
                task_type="chat",
                prompt=q,
                folder_path=fallback_ws,
                mode=RoutingMode.CLOUD,
            )
        )
        cloud_ms = round((time.perf_counter() - t1) * 1000.0)

        lines = [
            f"### Live Model Orchestration Comparison (`{q[:72]}`)",
            f"**1. Onboard Local (`{local_resp.model_used}` · {local_ms} ms · `{local_resp.routing_reason}`):**",
            local_resp.text[:500],
            "",
            f"**2. Online Cloud (`{cloud_resp.model_used}` · {cloud_ms} ms · `{cloud_resp.routing_reason}` · redacted: {cloud_resp.redactions_applied}):**",
            cloud_resp.text[:500],
        ]
        return self._record_turn(
            trigger=event.trigger,
            user_text=raw_text,
            intent="model_compare",
            response=AgentResponse(
                message="\n".join(lines),
                agent_id="coordinator",
                model_used=f"{local_resp.model_used} vs {cloud_resp.model_used}",
                is_local=local_resp.is_local and cloud_resp.is_local,
                routing_reason="orchestration_comparison",
                redactions_applied=cloud_resp.redactions_applied,
                trace=[
                    f"ModelRouter Local: {local_resp.model_used} ({local_ms}ms)",
                    f"ModelRouter Cloud: {cloud_resp.model_used} ({cloud_ms}ms, redacted={cloud_resp.redactions_applied})",
                ],
                metadata={
                    "workspace_path": fallback_ws,
                    "local_compare_ms": local_ms,
                    "cloud_compare_ms": cloud_ms,
                    "quick_chips": ["/switch local", "/switch cloud", "/switch auto"],
                },
            ),
        )

    def _handle_multi_agent_debug(
        self,
        question: str,
        event: AgentEvent,
        fallback_ws: str,
    ) -> AgentResponse:
        """Multi-Agent Coding Pipeline: CodeBuddy (Vision) -> VisualKB (Image RAG) -> GitTools -> ModelRouter."""
        trace: list[str] = ["Multi-Agent Pipeline: Starting autonomous debug"]
        cb = self._registry.get_agent("code_buddy")
        git_ag = self._registry.get_agent("git_tools")

        snap_resp: AgentResponse | None = None
        if cb is not None:
            snap_ev = event.model_copy(update={"trigger": "snap", "text": question})
            snap_resp = cb.execute(snap_ev, {"intent": "snap_help", "target_path": fallback_ws})
            trace.append(f"Agent 1 (CodeBuddy + VisualKB RAG): {snap_resp.trace[0] if snap_resp.trace else 'ok'}")

        git_excerpt = ""
        if git_ag is not None:
            try:
                g_resp = git_ag.execute(event, {"intent": "git_summary", "target_path": fallback_ws})
                if g_resp.ok and g_resp.message:
                    git_excerpt = g_resp.message[:550]
                    trace.append("Agent 2 (GitTools): Inspected live workspace git status/diff")
            except Exception:
                pass

        if snap_resp is None:
            return AgentResponse(
                message="Multi-agent debug requires `code_buddy` enabled in `config.json`.",
                agent_id="coordinator",
                trace=trace,
                ok=False,
            )

        msg_parts = [snap_resp.message]
        if git_excerpt:
            msg_parts.append(f"\n**Recent Workspace Git Context (GitToolsAgent):**\n{git_excerpt}")

        meta = dict(snap_resp.metadata or {})
        meta["workspace_path"] = fallback_ws
        meta["multi_agent_pipeline"] = ["code_buddy", "visual_kb_rag", "git_tools", "model_router"]
        meta.setdefault("quick_chips", ["/kb save", "/kb list", "/git"])

        combined = snap_resp.model_copy(
            update={
                "message": "\n".join(msg_parts),
                "trace": [*trace, *snap_resp.trace],
                "metadata": meta,
            }
        )
        return self._record_turn(
            trigger=event.trigger,
            user_text=event.text,
            intent="multi_agent_debug",
            response=combined,
            workspace_path=fallback_ws,
        )

    def _start_task_plan(self, goal: str, event: AgentEvent, workspace: str) -> AgentResponse:
        if self._task_planner is None:
            return AgentResponse(
                message="Bounded task planning is not available in this build.",
                ok=False,
                metadata={"workspace_path": workspace},
            )
        try:
            plan = self._task_planner.create_goal_plan(
                goal,
                workspace,
                model_router=self._model_router,
                mode=event.mode,
            )
            task_plan_id = plan.plan_id
            plan = self._task_planner.run(
                task_plan_id,
                executor=lambda step, snapshot: self._execute_task_step(step, snapshot, event, task_plan_id),
                authorizer=self._task_planner.authorize_step,
            )
        except (ValueError, PermissionError) as exc:
            return AgentResponse(
                message=str(exc),
                ok=False,
                trace=["TaskPlanner: Plan rejected before execution"],
                metadata={"workspace_path": workspace},
            )
        is_voice = event.trigger == "voice" or event.metadata.get("origin_trigger") == "voice"
        return self._task_plan_response(plan.plan_id, plan=plan, is_voice=is_voice)

    def _task_plan_response(self, plan_id: str, *, plan=None, is_voice: bool = False) -> AgentResponse:
        if self._task_planner is None:
            return AgentResponse(message="Task planning is unavailable.", ok=False)
        plan = plan or self._task_planner.get_plan(plan_id)
        if plan is None:
            return AgentResponse(message="Task plan is no longer available.", ok=False)
        current = plan.steps[plan.current_step_index] if plan.current_step_index < len(plan.steps) else None
        messages = {
            "completed": f"Task complete in `{plan.workspace.directory_path}`.",
            "awaiting_approval": (
                f"Step {plan.current_step_index + 1} is paused for approval. Review the action preview before approving."
            ),
            "failed": f"Task halted: {plan.error or (current.error if current else 'verification failed')}.",
            "cancelled": "Task cancelled. No later steps were run.",
            "running": "Task is running.",
        }
        message = messages.get(plan.status, "Task plan created.")
        action_id = self._task_planner.pending_action_id(plan_id)
        pending = self._pending.get(action_id or "")
        preview = self._task_proposal_previews.get(action_id or "")
        if preview and plan.status == "awaiting_approval":
            message = f"{preview}\n\nTask paused at this approval checkpoint."
        if is_voice and plan.status == "awaiting_approval":
            message = f"{message} Say approve to continue, or cancel to stop."
        progress = self._task_planner.progress_payload(plan_id, message)
        meta: dict[str, Any] = {
            "workspace_path": plan.workspace.directory_path,
            "task_plan_id": plan.plan_id,
            "task_progress": progress,
        }
        if plan.status == "failed" and progress.get("can_undo"):
            meta["quick_chips"] = ["/fs undo"]
        response = AgentResponse(
            message=message,
            agent_id="task_planner",
            proposal=pending[1] if pending else None,
            trace=[f"TaskPlanner: {plan.status}", f"Workspace: {plan.workspace.directory_path}"],
            model_used=plan.model_used,
            redactions_applied=plan.redactions_applied,
            ok=plan.status not in {"failed", "cancelled"},
            metadata=meta,
        )
        return response

    def confirm_action(self, action_id: str, approved: bool) -> AgentResponse:
        """Execute or cancel a pending ActionProposal cleanly."""
        pending = self._pending.pop(action_id, None)
        self._task_proposal_previews.pop(action_id, None)
        task_owner = self._task_action_owners.pop(action_id, None)
        if not pending:
            return AgentResponse(
                message=f"Action `{action_id}` is no longer pending.",
                agent_id="coordinator",
                trace=["Coordinator: Unknown or expired action_id"],
                ok=False,
            )

        agent_id, proposal = pending
        if task_owner and self._task_planner is not None:
            owner_plan = self._task_planner.get_plan(task_owner)
            if owner_plan is None or owner_plan.status in {"cancelled", "failed", "completed"}:
                return AgentResponse(
                    message="This task checkpoint is no longer active; the action was not executed.",
                    agent_id="task_planner",
                    ok=False,
                    metadata={"task_plan_id": task_owner},
                )
        if not approved:
            self._audit.record(
                action_type=proposal.kind,
                target_path=proposal.target_path,
                risk_tier=proposal.risk_tier.value,
                decision="cancelled",
                outcome="cancelled_by_user",
                agent_id=agent_id,
            )
            response = AgentResponse(
                message=f"Cancelled: {proposal.summary}",
                agent_id=agent_id,
                trace=["Supervisor: Cancelled by user"],
                metadata={
                    "resolved_action_id": action_id,
                    "resolved_approved": False,
                },
            )
            planner = self._task_planner
            task_plan = (
                planner.complete_confirmed_action(action_id, response, approved=False)
                if planner is not None
                else None
            )
            if task_plan is not None and planner is not None:
                response.metadata = {
                    "workspace_path": task_plan.workspace.directory_path,
                    "task_progress": planner.progress_payload(task_plan.plan_id),
                }
            return self._record_turn(
                trigger="confirm",
                user_text=f"cancel:{action_id}",
                intent=f"confirm_{proposal.kind}",
                response=response,
            )

        if proposal.kind == "mic_release_app":
            resp = self._execute_confirmed_mic_release(proposal)
            return self._record_turn(
                trigger="confirm",
                user_text=f"approve:{action_id}",
                intent="confirm_mic_release_app",
                response=resp,
                workspace_path=proposal.target_path,
            )

        agent = self._registry.get_agent(agent_id)
        if not agent:
            return AgentResponse(
                message=f"Agent `{agent_id}` is disabled.",
                agent_id="coordinator",
                trace=[f"Coordinator: Agent {agent_id} unavailable"],
                ok=False,
            )
        resp = agent.execute_confirmed(proposal)
        resp.metadata = {
            **(resp.metadata or {}),
            "resolved_action_id": action_id,
            "resolved_approved": True,
        }
        if resp.ok and proposal.kind in {"launch_app", "launch_ide", "open_file", "open_url", "insert_text"}:
            resp.metadata["auto_collapse_hint"] = True
        planner = self._task_planner
        task_plan = (
            planner.complete_confirmed_action(action_id, resp, approved=True)
            if planner is not None
            else None
        )
        if task_plan is not None and planner is not None:
            resp.metadata = {
                **(resp.metadata or {}),
                "workspace_path": task_plan.workspace.directory_path,
                "task_progress": planner.progress_payload(task_plan.plan_id),
            }
            next_action_id = planner.pending_action_id(task_plan.plan_id)
            next_pending = self._pending.get(next_action_id or "")
            if next_pending is not None:
                resp.proposal = next_pending[1]
                next_preview = self._task_proposal_previews.get(next_action_id or "")
                if next_preview:
                    resp.message = f"{next_preview}\n\nTask paused at this approval checkpoint."
            elif task_plan.status == "completed":
                resp.message = f"{resp.message}\n\nTask complete in `{task_plan.workspace.directory_path}`."
        return self._record_turn(
            trigger="confirm",
            user_text=f"approve:{action_id}",
            intent=f"confirm_{proposal.kind}",
            response=resp,
            workspace_path=proposal.target_path,
        )

    _AUTO_COLLAPSE_INTENTS = frozenset(
        {
            "app_launch",
            "open_url",
            "open_file",
            "universal_action",
            "ui_insert_text",
            "workspace_launch_ide",
            "fs_open_explorer",
            "fs_open_file",
            "fs_open_terminal",
            "mic_settings",
            "mic_sound_settings",
        }
    )

    def _dispatch_and_track(
        self, intent: str, event: AgentEvent, context: dict[str, Any]
    ) -> AgentResponse:
        response = self._dispatch(intent, event, context)
        if response.proposal is not None:
            if "do you really want to allow" not in response.message.lower():
                response.message = (
                    f"{response.message}\n\n"
                    "*Do you really want to allow this? Say **Yes, allow** or **No, don't allow** — or click below.*"
                )
            response.metadata = {
                **(response.metadata or {}),
                "spoken_confirm_prompt": (
                    f"Do you really want to allow Sidekick to {response.proposal.summary}? "
                    "Say yes to allow, or no to cancel."
                ),
            }
        elif response.ok and intent in self._AUTO_COLLAPSE_INTENTS:
            response.metadata = {**(response.metadata or {}), "auto_collapse_hint": True}
        return self._record_turn(
            trigger=event.trigger,
            user_text=event.text,
            intent=intent,
            response=response,
            workspace_path=context.get("target_path") or event.workspace_path,
        )

    def _dispatch(self, intent: str, event: AgentEvent, context: dict[str, Any]) -> AgentResponse:
        if intent == "ambiguous_path":
            query = str(context.get("query") or "")
            candidates = list(context.get("candidates") or [])
            app_name = context.get("app_name")
            app_suffix = f" {app_name}" if app_name else ""
            lines = [f"Found **{len(candidates)}** matches for `{query}` across your PC — pick which one to open:"]
            chips: list[str] = []
            for idx, hit in enumerate(candidates[:6], start=1):
                cpath = str(getattr(hit, "path", hit))
                lines.append(f"{idx}. `{cpath}`")
                if len(chips) < 4:
                    chips.append(f'/open "{cpath}"{app_suffix}')
            return AgentResponse(
                message="\n".join(lines),
                agent_id="coordinator",
                trace=[f"PCFileSearch: Ambiguous global path '{query}' ({len(candidates)} matches)"],
                ok=False,
                metadata={"quick_chips": chips} if chips else {},
            )

        agent = self._registry.resolve_intent(intent)
        if not agent:
            return AgentResponse(
                message=f"Feature for `{intent}` is disabled in `config.json`.",
                agent_id="coordinator",
                trace=[f"PluginRegistry: No active agent for {intent}"],
                ok=False,
            )

        enriched_ctx = {**context, "history": self.get_history(5)}
        response = agent.execute(event, enriched_ctx)
        if response.proposal:
            self._pending[response.proposal.action_id] = (agent.manifest.agent_id, response.proposal)
        response.trace = ["Coordinator: Routed -> " + intent, *response.trace]
        return response

    def _use_workspace(self, raw_arg: str, fallback_ws: str) -> AgentResponse:
        cleaned = raw_arg.strip()
        if not cleaned:
            return AgentResponse(
                message=(
                    f"Current active workspace: `{fallback_ws}`.\n"
                    "Specify a directory or recent index to switch, e.g. `/use D:\\winterintern\\sidekick` or `/use 1`."
                ),
                agent_id="coordinator",
                trace=["Coordinator: Missing /use target"],
                ok=False,
            )

        if cleaned.isdigit():
            idx = int(cleaned) - 1
            if idx < 0 or idx >= len(self._recent_workspaces):
                return AgentResponse(
                    message=f"Recent workspace index `{cleaned}` is out of range ({len(self._recent_workspaces)} saved). Run `/recent`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Invalid /use index"],
                    ok=False,
                )
            candidate = self._recent_workspaces[idx]
        else:
            candidate = self._resolve_dir_arg(cleaned, fallback_ws)

        policy = self._get_policy()
        if policy is not None:
            decision = policy.evaluate_action("scan_tree", candidate)
            if not decision.allowed or not decision.canonical_path:
                self._audit.record(
                    action_type="switch_workspace",
                    target_path=candidate,
                    risk_tier=decision.tier.value,
                    decision="denied",
                    outcome=decision.reason,
                    agent_id="coordinator",
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {decision.reason}",
                    agent_id="coordinator",
                    trace=["Coordinator", f"PolicyEngine: DENIED ({decision.reason})"],
                    ok=False,
                )
            resolved_dir = Path(decision.canonical_path)
        else:
            resolved_dir = Path(candidate).resolve()

        if not resolved_dir.exists() or not resolved_dir.is_dir():
            return AgentResponse(
                message=f"Workspace directory not found: `{resolved_dir}`",
                agent_id="coordinator",
                trace=["Coordinator: Workspace directory missing"],
                ok=False,
            )

        canonical_str = str(resolved_dir)
        self._audit.record(
            action_type="switch_workspace",
            target_path=canonical_str,
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome="switched",
            agent_id="coordinator",
        )
        return AgentResponse(
            message=f"Active workspace switched to `{canonical_str}`.",
            agent_id="coordinator",
            trace=[
                "PolicyEngine: Tier 0 Allowlisted Directory OK",
                f"Coordinator: Switched workspace -> {canonical_str}",
            ],
            metadata={"workspace_path": canonical_str},
        )

    def _recent_response(self) -> AgentResponse:
        active = self._active_root(None)
        lines = [f"**Active Workspace:** `{active}`"]
        if not self._recent_workspaces:
            lines.append("No recent workspace switches recorded yet. Use `/use <path>` or `/tree <path>`.")
        else:
            lines.append("\n**Recent Workspaces:**")
            for idx, ws in enumerate(self._recent_workspaces, start=1):
                marker = " *(active)*" if ws == active else ""
                lines.append(f"{idx}. `{ws}`{marker}")
            lines.append("\nTip: Switch quickly via `/use <number>` or `/use <path>`.")
        return AgentResponse(
            message="\n".join(lines),
            agent_id="coordinator",
            trace=[f"Coordinator: Listed {len(self._recent_workspaces)} recent workspace(s)"],
            metadata={
                "active_workspace": active,
                "recent_workspaces": list(self._recent_workspaces),
            },
        )

    def _help_response(self) -> AgentResponse:
        manifests = self._registry.list_manifests()
        active = ", ".join(m.agent_id for m in manifests) or "none"
        return AgentResponse(
            message=(
                f"**Active Agents:** `{active}`\n\n"
                "**Available Part 1 Commands:**\n"
                "• `/open <app|file|folder|url> [app]` — Universal launcher with similarity matching\n"
                "• `/in <app> <open|play|search> <target>` — Universal app/service actions (or natural language)\n"
                "• `/find <query>` — Similarity search across installed apps & PC user roots\n"
                "• `/apps [filter]` — List discovered & configured Windows apps\n"
                "• Universal NL examples — `in brave, open youtube`, `in spotify, play <song>`, "
                "`in vscode, open sidekick`, `in explorer, open downloads`, `in github, search <topic>`, `in settings, open bluetooth`\n"
                "• `/use <path|#>` & `/recent` — Switch active workspace or browse recent roots\n"
                "• `/tree [path]` — Inspect directory structure\n"
                "• `/advise [path]` — Directory structure advice\n"
                "• `/mkdir <path> [--open <app>]` — Propose creating a folder\n"
                "• `/scaffold <path> [--template python|ml|web] [--open <app>]` — Propose project scaffold\n"
                "• `/git [path]` — Read-only Git status, staged/unstaged stats & commit draft\n"
                "• `/paste <text>` — Stage supervised Ctrl+V text insertion\n"
                "• `/status` — Runtime RAM (RSS), uptime, workspace, apps & bus status\n"
                "• `/model` — Live Part 2 ModelRouter status, Ollama models & GPU VRAM\n"
                "• `/ask [--local|--cloud] <prompt>` — Ask the routed local/cloud LLM directly\n"
                "• `/snap [question]` — Part 3 Visual Code Buddy: capture screen + OCR + `.ipynb` + `qwen2.5vl:3b` diagnosis\n"
                "• `/research <request>` — Stealth Visual RAG Research: hides Sidekick, captures YouTube/webpage/screen + transcript, saves to LanceDB & notifies via pop-out\n"
                "• `/kb [search <q> | save [note]]` — Search or save solved visual fixes in LanceDB Visual Knowledge Base\n"
                "• `/explain [image_path]` — Explain the latest clipboard snip or screenshot\n"
                "• `/ipynb [path]` — Inspect active Jupyter `.ipynb` cells & tracebacks directly\n"
                "• `/snip` & `/watch [on|off]` — Capture clipboard image snip or toggle Watch Mode\n"
                "• `/digest [ask <q> | clear]` — Part 4 AFK prioritized digest & conversational Q&A\n"
                "• `/notify [severity] <title> | <body>` — Push a local alert into the AFK Digest\n"
                "• `/afk [seconds]` & `/voice [text]` — Trigger AFK return digest or Push-to-Talk Voice (`Alt+Space`)\n"
                "• `/gmail [connect|test|disconnect|list|search <q>|read <id>|summarize]` — Read-only Gmail OAuth API integration\n"
                "• `/gh [dashboard|status|repos|search|files|read|explain|issues|create-issue|prs|review-pr|create-pr|commits|branches|push|pull|activity]` — GitHub CLI integration (HITL confirmed writes)\n"
                "• `/plugins` — Active/disabled agents, triggers & intent bindings\n"
                "• `/logs [N]` — Tail recent `actions.jsonl` audit entries\n"
                "• `/help` — Show this help message"
            ),
            agent_id="coordinator",
            trace=["Coordinator: Displayed capabilities"],
        )

    def _status_response(self) -> AgentResponse:
        snap = self._registry.status_snapshot()
        rss_mb = get_process_rss_mb()
        uptime_s = max(0.0, time.monotonic() - self._started_at)
        catalog = self._get_catalog()
        app_count = catalog.count() if catalog is not None else 0
        active_ws = self._active_root(None)

        bus_info = (
            f"subscribers={self._event_bus.subscriber_count()}, "
            f"recent_events={len(self._event_bus.recent_events(50))}, "
            f"frames_buffered={len(self._event_bus.frame_buffer)}"
            if self._event_bus is not None
            else "detached"
        )
        rss_text = f"{rss_mb:.2f} MB" if rss_mb is not None else "unavailable"
        model_status_txt = "standby (Part 2)"
        vram_line = ""
        if self._model_router is not None:
            default_m = getattr(self._model_router, "default_local_model", "attached")
            model_status_txt = f"active ({default_m})"
            snap_fn = getattr(self._model_router, "status_snapshot", None)
            if callable(snap_fn):
                msnap = snap_fn()
                vram_badge = msnap.get("vram_badge")
                if vram_badge:
                    vram_line = f" · **GPU:** `{vram_badge}`"
        lines = [
            "**Sidekick Status:**",
            f"• **Active Agents:** `{', '.join(snap['active_agents']) or 'none'}`",
            f"• **Active Triggers:** `{', '.join(snap['active_triggers']) or 'none'}`",
            f"• **Active Workspace:** `{active_ws}` (default: `{self._default_root}`)",
            f"• **Recent Workspaces:** `{len(self._recent_workspaces)}`",
            f"• **Discovered Apps:** `{app_count}`",
            f"• **Process Memory (RSS):** `{rss_text}` · **Uptime:** `{uptime_s:.1f}s`{vram_line}",
            f"• **Pending Confirmations:** `{len(self._pending)}` · **History Turns:** `{len(self._history)}`",
            f"• **Semantic NLU:** `{self._semantic_router._lexical.embedder_id}` · **Learned Phrases:** `{len(self._semantic_router.phrase_store.list_all())}` · **Part 2 ModelRouter:** `{model_status_txt}`",
            f"• **EventBus:** `{bus_info}`",
            f"• **Audit Log:** `{self._audit.log_path}` ({self._audit.count()} entries"
            + (" · FALLBACK" if self._audit.using_fallback else "")
            + ")",
        ]
        cb_agent = self._registry.get_agent("code_buddy")
        visual_kb_meta: dict[str, Any] = {}
        if cb_agent is not None:
            vkb = getattr(cb_agent, "visual_kb", None)
            sw = getattr(cb_agent, "screen_watcher", None)
            kb_cnt = vkb.count() if (vkb is not None and hasattr(vkb, "count")) else 0
            kb_backend = getattr(vkb, "backend_name", "visual_kb") if vkb is not None else "none"
            watching = bool(getattr(sw, "is_watching", False)) if sw is not None else False
            lines.append(
                f"• **Part 3 Visual Buddy:** Visual KB = `{kb_cnt}` entries (`{kb_backend}`) · Watch Mode = `{'ON' if watching else 'OFF'}`"
            )
            visual_kb_meta = {
                "visual_kb_count": kb_cnt,
                "visual_kb_backend": kb_backend,
                "watch_mode": watching,
            }
        afk_agent = self._registry.get_agent("afk_digest")
        part4_meta: dict[str, Any] = {}
        if afk_agent is not None or self._registry.get_trigger("voice_ptt") is not None:
            pending_n = afk_agent.pending_count() if (afk_agent is not None and hasattr(afk_agent, "pending_count")) else 0
            voice_trig = self._registry.get_trigger("voice_ptt")
            wh_trig = self._registry.get_trigger("webhook_server")
            idle_trig = self._registry.get_trigger("idle_afk")
            voice_model = getattr(voice_trig, "model_name", "disabled") if voice_trig is not None else "disabled"
            wh_url = getattr(wh_trig, "endpoint_url", "disabled") if wh_trig is not None else "disabled"
            idle_thresh = getattr(idle_trig, "afk_threshold_sec", None) if idle_trig is not None else None
            lines.append(
                f"• **Part 4 Voice & AFK:** Unread Alerts = `{pending_n}` · Voice PTT = `{voice_model}` (CPU) · Webhook = `{wh_url}`"
            )
            part4_meta = {
                "unread_notifications": pending_n,
                "voice_model": voice_model,
                "webhook_url": wh_url,
                "afk_threshold_sec": idle_thresh,
            }
        gmail_agent = self._registry.get_agent("gmail")
        gmail_meta: dict[str, Any] = {}
        if gmail_agent is not None:
            g_svc = getattr(gmail_agent, "gmail_service", None)
            g_conn = bool(g_svc.has_stored_token()) if g_svc is not None else False
            lines.append(
                f"• **Gmail Integration:** `{'Connected' if g_conn else 'Disconnected'}` (`gmail.readonly` · Windows Credential Manager)"
            )
            gmail_meta = {"gmail_connected": g_conn}
        gh_agent = self._registry.get_agent("github")
        github_meta: dict[str, Any] = {}
        if gh_agent is not None:
            gh_svc = getattr(gh_agent, "github_service", None)
            gh_bin = gh_svc.resolve_gh_executable() if gh_svc is not None else None
            lines.append(
                f"• **GitHub CLI (`gh`):** `{'Detected' if gh_bin else 'Not installed'}` · Active Repo = `{getattr(gh_agent, 'active_repo', '') or 'auto'}`"
            )
            github_meta = {"github_cli_detected": bool(gh_bin)}
        status_meta = {
            **snap,
            **visual_kb_meta,
            **part4_meta,
            **gmail_meta,
            **github_meta,
            "rss_mb": round(rss_mb, 2) if rss_mb is not None else None,
            "uptime_seconds": round(uptime_s, 2),
            "discovered_apps": app_count,
            "active_workspace": active_ws,
            "recent_workspaces": list(self._recent_workspaces),
        }
        return AgentResponse(
            message="\n".join(lines),
            agent_id="coordinator",
            trace=["Coordinator: Collected runtime status"],
            metadata={"status": status_meta},
        )

    @staticmethod
    def _classify_llm_task(text: str) -> str:
        lower = text.lower()
        code_terms = (
            "python",
            "code",
            "function",
            "script",
            "algorithm",
            "quicksort",
            "mergesort",
            "binary search",
            "regex",
            "sql",
            "traceback",
            "bug",
            "debug",
            "class ",
            "def ",
            "javascript",
            "typescript",
            "refactor",
            "api endpoint",
            "pytest",
        )
        return "code" if any(t in lower for t in code_terms) else "chat"

    def _models_response(self) -> AgentResponse:
        if self._model_router is None:
            return AgentResponse(
                message="Part 2 `ModelRouter` is currently disabled in `config.json` (`part2_orchestrator.enabled: false`).",
                agent_id="coordinator",
                trace=["ModelRouter: disabled"],
                ok=False,
            )
        snap_fn = getattr(self._model_router, "status_snapshot", None)
        if not callable(snap_fn):
            return AgentResponse(
                message="A custom `BaseModelRouter` is attached (no telemetry snapshot method exposed).",
                agent_id="coordinator",
                trace=["ModelRouter: custom adapter"],
            )
        ms = snap_fn()
        vram = ms.get("vram") or {}
        installed = ms.get("installed_local_models") or []
        task_models = ms.get("task_models") or {}
        lines = [
            "**Part 2 Model Orchestrator:**",
            f"• **GPU VRAM:** `{ms.get('vram_badge', 'VRAM: N/A')}` ({vram.get('gpu_name', 'CPU')}, source=`{vram.get('source', 'unavailable')}`, min_free=`{ms.get('vram_min_free_gb', 2.5)} GB`)",
            f"• **Ollama Daemon:** `{'online' if ms.get('ollama_available') else 'offline'}` · **Internet:** `{'online' if ms.get('online') else 'offline'}`",
            f"• **Installed Local Models ({len(installed)}):** `{', '.join(installed) or 'none detected'}`",
            f"• **Cloud Escalation:** `{ms.get('cloud_provider', 'none')}` (`{ms.get('cloud_model', '')}` · `{'configured' if ms.get('cloud_configured') else 'API key not set'}`)",
            "• **Task Routing Table:** " + ", ".join(f"`{k} → {v}`" for k, v in sorted(task_models.items())),
            "• **Privacy Gate:** `private_folders` & `.env` dirs locked local; outbound Cloud payloads scrubbed via `SecretRedactor`.",
        ]
        return AgentResponse(
            message="\n".join(lines),
            agent_id="coordinator",
            trace=["ModelRouter: Collected live orchestration status"],
            metadata={"model_status": ms},
        )

    def _handle_direct_ask(
        self, raw_ask: str, event: AgentEvent, fallback_ws: str
    ) -> AgentResponse:
        if self._model_router is None:
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="ask_llm",
                response=AgentResponse(
                    message="Part 2 `ModelRouter` is disabled in `config.json`. Enable `part2_orchestrator.enabled` to use `/ask`.",
                    agent_id="coordinator",
                    trace=["ModelRouter: disabled"],
                    ok=False,
                ),
            )
        cleaned = raw_ask.strip()
        mode = event.mode
        if cleaned.lower().startswith("--local "):
            mode = RoutingMode.LOCAL_ONLY
            cleaned = cleaned[8:].strip()
        elif cleaned.lower().startswith("--cloud "):
            mode = RoutingMode.CLOUD
            cleaned = cleaned[8:].strip()
        if not cleaned:
            return self._record_turn(
                trigger=event.trigger,
                user_text=event.text,
                intent="ask_llm",
                response=AgentResponse(
                    message="Usage: `/ask [--local|--cloud] <question>`, e.g. `/ask explain decorators in python`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Empty /ask prompt"],
                    ok=False,
                ),
            )
        task_type = self._classify_llm_task(cleaned)
        m_resp = self._model_router.infer(
            ModelRequest(
                task_type=task_type,  # type: ignore[arg-type]
                prompt=cleaned,
                folder_path=fallback_ws,
                mode=mode,
                history=self.get_history(5),
            )
        )
        return self._record_turn(
            trigger=event.trigger,
            user_text=event.text,
            intent="ask_llm",
            response=AgentResponse(
                message=m_resp.text,
                agent_id="coordinator",
                trace=[
                    f"ModelRouter ({task_type}, mode={mode.value}): {m_resp.model_used} ({m_resp.routing_reason})"
                ],
                model_used=m_resp.model_used,
                is_local=m_resp.is_local,
                routing_reason=m_resp.routing_reason,
                redactions_applied=m_resp.redactions_applied,
                ok=(m_resp.model_used != "unavailable"),
            ),
        )

    def _plugins_response(self) -> AgentResponse:
        manifests = self._registry.list_manifests()
        flags = self._registry.list_flags()
        snap = self._registry.status_snapshot()

        lines = ["**Registered Active Agents:**"]
        if not manifests:
            lines.append("• *(none)*")
        for m in manifests:
            lines.append(
                f"• `{m.agent_id}` ({m.name}) — intents: `{', '.join(m.intents)}` · max tier: `{m.max_risk_tier.value}`"
            )

        lines.append("\n**Triggers:** `" + (", ".join(snap["active_triggers"]) or "none") + "`")
        if snap["trigger_errors"]:
            lines.append("**Trigger Errors:** `" + str(snap["trigger_errors"]) + "`")

        lines.append("\n**Feature Flags (`config.json`):**")
        for cat, items in flags.items():
            formatted = ", ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(items.items()))
            lines.append(f"• `{cat}`: {formatted}")

        return AgentResponse(
            message="\n".join(lines),
            agent_id="coordinator",
            trace=["Coordinator: Listed plugins and feature flags"],
            metadata={"plugins": snap},
        )

    def _logs_response(self, raw_arg: str) -> AgentResponse:
        limit = 10
        if raw_arg.strip():
            try:
                limit = max(1, min(50, int(raw_arg.strip().split()[0])))
            except ValueError:
                return AgentResponse(
                    message=f"Invalid `/logs` count `{raw_arg}`. Use e.g. `/logs 10`.",
                    agent_id="coordinator",
                    trace=["Coordinator: Invalid /logs argument"],
                    ok=False,
                )

        entries = self._audit.tail(limit)
        if not entries:
            return AgentResponse(
                message=f"No audit log entries recorded yet at `{self._audit.log_path}`.",
                agent_id="coordinator",
                trace=["AuditLogger: Empty log tail"],
            )

        lines = [f"**Recent Audit Log (`{self._audit.log_path}`, last {len(entries)}):**"]
        for entry in entries:
            ts = str(entry.get("timestamp", ""))[:19].replace("T", " ")
            act = entry.get("action_type", "?")
            dec = entry.get("decision", "?")
            out = entry.get("outcome", "?")
            tgt = entry.get("target_path") or "-"
            lines.append(f"• `{ts}` | `{act}` | `{dec}` → `{out}` | `{tgt}`")

        return AgentResponse(
            message="\n".join(lines),
            agent_id="coordinator",
            trace=[f"AuditLogger: Read tail({len(entries)})"],
            metadata={"log_entries": entries},
        )

    @staticmethod
    def _extract_arg(text: str, prefix: str) -> str:
        return text[len(prefix) :].strip()

    @staticmethod
    def _find_path(text: str) -> str | None:
        """Extract a Windows drive path, probing disk prefixes so unquoted paths with spaces work."""
        return probe_unquoted_windows_path(text)

    def _resolve_existing_path_global(
        self,
        raw_arg: str,
        fallback_ws: str,
        *,
        kind_hint: str | None = None,
    ) -> Any:
        """Globally resolve an existing file/folder across all authorized PC roots without hardcoding."""
        pc_search = self._get_pc_search()
        if pc_search is None or not hasattr(pc_search, "resolve_best"):
            return None
        return pc_search.resolve_best(
            raw_arg,
            fallback_ws=fallback_ws,
            default_root=self._default_root,
            kind_hint=kind_hint,
            policy=self._get_policy(),
        )

    def _resolve_dir_arg(
        self,
        raw_arg: str,
        fallback_ws: str,
        *,
        kind_hint: str | None = None,
    ) -> str:
        probed = self._find_path(raw_arg)
        if probed:
            try:
                if Path(probed).exists():
                    return probed
            except OSError:
                return probed
            # If the full unquoted argument is an explicit drive path with spaces & a typo (e.g. "D:\fe semnar"),
            # probe_unquoted_windows_path truncates at the first space ("D:\fe"); recover using the full string!
            full_unq = raw_arg.strip().strip("\"'")
            typo_target = (
                full_unq
                if (re.match(r"^[A-Za-z]:[\\/]", full_unq) and " --" not in full_unq)
                else probed
            )
            if ".." not in Path(typo_target).parts:
                g_exp = self._resolve_existing_path_global(typo_target, fallback_ws, kind_hint=kind_hint)
                if g_exp is not None and g_exp.status in {"exact", "unique"} and g_exp.path:
                    return g_exp.path
            return probed
        unq = raw_arg.strip().strip("\"'")
        if not unq:
            return fallback_ws
        # Preserve raw Windows device/UNC/drive-relative syntax so PolicyEngine denies unsafe vectors
        if unq.startswith(("\\\\", "//", "\\??\\")) or re.match(r"^[A-Za-z]:", unq):
            return unq
        if ".." in Path(unq).parts:
            return str(Path(fallback_ws) / unq)

        # Special Windows user folders & drives ("Desktop", "Downloads/a.pdf", "D drive", "OneDrive")
        try:
            from agents.pc_search import resolve_special_user_location

            spec = resolve_special_user_location(unq)
            if spec:
                return spec
        except Exception:
            pass

        cand_active = Path(fallback_ws) / unq
        try:
            if cand_active.exists():
                return str(cand_active)
        except OSError:
            pass
        cand_default = Path(self._default_root) / unq
        try:
            if cand_default.exists():
                return str(cand_default)
        except OSError:
            pass

        # Global PC search fallback across all authorized drives & personal folders
        g_res = self._resolve_existing_path_global(unq, fallback_ws, kind_hint=kind_hint)
        if g_res is not None and g_res.status in {"exact", "unique"} and g_res.path:
            return g_res.path

        return str(cand_active)

    def _is_known_or_blocked_app(self, app_query: str) -> bool:
        cleaned = app_query.strip().strip("\"'")
        if not cleaned:
            return False
        norm = normalize_app_token(cleaned)
        if (
            cleaned.lower() in BLOCKED_APP_NAMES
            or Path(cleaned).stem.lower() in BLOCKED_APP_NAMES
            or norm in BLOCKED_APP_NAMES
        ):
            return True
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            return False
        suffix = Path(cleaned).suffix.lower()
        if suffix and suffix not in {".exe", ".lnk", ".com"}:
            return False
        if norm in ALIAS_TO_CANONICAL:
            return True
        catalog = self._get_catalog()
        if catalog is not None and catalog.resolve(cleaned) is not None:
            return True
        return False

    @staticmethod
    def _file_or_folder_intent(target_path: str, app_name: str | None) -> tuple[str, dict[str, Any]]:
        try:
            p = Path(target_path)
            if p.exists() and p.is_file():
                return (
                    "file_open",
                    {"intent": "file_open", "target_path": target_path, "app_name": app_name},
                )
            if p.exists() and p.is_dir():
                return (
                    "workspace_open",
                    {
                        "intent": "workspace_open",
                        "target_path": target_path,
                        "app_name": app_name or "antigravity",
                    },
                )
        except OSError:
            pass

        if Path(target_path).suffix:
            return (
                "file_open",
                {"intent": "file_open", "target_path": target_path, "app_name": app_name},
            )
        return (
            "workspace_open",
            {
                "intent": "workspace_open",
                "target_path": target_path,
                "app_name": app_name or "antigravity",
            },
        )

    def _classify_open_request(
        self, raw_rest: str, fallback_ws: str
    ) -> tuple[str, dict[str, Any]]:
        """Classify a universal `/open` or NL `open/launch/start` target into URL, app, file, or folder."""
        rest = raw_rest.strip()
        if not rest:
            return (
                "workspace_open",
                {"intent": "workspace_open", "target_path": fallback_ws, "app_name": "antigravity"},
            )

        unquoted_all = rest.strip("\"'").strip()

        # 1. URI schemes (>=2 chars before ':', excluding 1-letter Windows drives) & localhost shorthand
        if _URI_SCHEME_RE.match(unquoted_all) or _LOOPBACK_URL_RE.match(unquoted_all):
            return (
                "url_open",
                {"intent": "url_open", "url": unquoted_all, "target_path": unquoted_all},
            )

        # 2. "in <app>" / "with <app>" targeting active workspace (e.g. "open in file explorer")
        m_in_only = re.match(r"^(?:in|with)\s+(.+)$", rest, flags=re.I)
        if m_in_only:
            app_only = m_in_only.group(1).strip().strip("\"'")
            return (
                "workspace_open",
                {"intent": "workspace_open", "target_path": fallback_ws, "app_name": app_only},
            )

        # 3. Leading quoted path: `"/path/to/target" [in] [app]`
        m_quoted = re.match(r"^[\"']([^\"']+)[\"'](?:\s+(?:(?:in|with)\s+)?(.+))?$", rest, flags=re.I)
        if m_quoted:
            q_target = m_quoted.group(1).strip()
            q_app = (m_quoted.group(2) or "").strip().strip("\"'") or None
            if _URI_SCHEME_RE.match(q_target) or _LOOPBACK_URL_RE.match(q_target):
                return ("url_open", {"intent": "url_open", "url": q_target, "target_path": q_target})
            full_q = (
                q_target
                if (q_target.startswith(("\\\\", "//", "\\??\\")) or re.match(r"^[A-Za-z]:", q_target))
                else str(Path(fallback_ws) / q_target)
            )
            return self._file_or_folder_intent(full_q, q_app)

        # 4. Unsafe Windows prefixes (UNC, \\?\, drive-relative) -> route to path validator for Tier 2 denial
        if rest.startswith(("\\\\", "//", "\\??\\")) or (
            re.match(r"^[A-Za-z]:", rest) and not re.match(r"^[A-Za-z]:[\\/]", rest)
        ):
            tok = rest.split()[0]
            return self._file_or_folder_intent(tok, None)

        # 5. Explicit Windows drive path (with unquoted-space prefix probing + typo-tolerant recovery for authorized paths)
        if re.search(r"[A-Za-z]:[\\/]", rest):
            probed = self._find_path(rest)
            if probed:
                pos = rest.find(probed)
                trailing = rest[pos + len(probed) :].strip()
                trailing_app = re.sub(r"^(?:in|with)\s+", "", trailing, flags=re.I).strip().strip("\"'") or None
                try:
                    probed_exists = Path(probed).exists()
                except OSError:
                    probed_exists = False
                if not probed_exists and ".." not in Path(probed).parts:
                    g_exp = self._resolve_existing_path_global(probed, fallback_ws)
                    if g_exp is not None:
                        if g_exp.status == "ambiguous" and g_exp.candidates:
                            return (
                                "ambiguous_path",
                                {"query": probed, "candidates": g_exp.candidates, "app_name": trailing_app},
                            )
                        if g_exp.status in {"exact", "unique"} and g_exp.path:
                            return self._file_or_folder_intent(g_exp.path, trailing_app)
                return self._file_or_folder_intent(probed, trailing_app)

        # 6. Exact existing relative file/folder (checked BEFORE "in" split so names like "v1.0 in progress.md" work)
        rel_full = Path(fallback_ws) / unquoted_all
        try:
            if rel_full.exists():
                return self._file_or_folder_intent(str(rel_full), None)
        except OSError:
            pass

        if fallback_ws != self._default_root:
            rel_def = Path(self._default_root) / unquoted_all
            try:
                if rel_def.exists():
                    return self._file_or_folder_intent(str(rel_def), None)
            except OSError:
                pass

        # 7. Explicit "<relative target> in/with <app_or_drive>"
        m_rel_in = re.match(r"^(.+?)\s+(?:in|with|on)\s+([A-Za-z0-9_.+\- ]+)$", rest, flags=re.I)
        if m_rel_in:
            left_rel = m_rel_in.group(1).strip().strip("\"'")
            right_app = m_rel_in.group(2).strip().strip("\"'")
            # 7a. Handle "open <folder/file> in d drive" / "on d drive" (typo-tolerant)
            m_drv_right = re.match(r"^(?:(?:my|the)\s+)?(?:([A-Za-z])\s+drive|drive\s+([A-Za-z]))$", right_app, flags=re.I)
            if m_drv_right:
                drv_l = (m_drv_right.group(1) or m_drv_right.group(2) or "").upper()
                drv_root = f"{drv_l}:\\"
                pc_s = self._get_pc_search()
                if pc_s is not None and hasattr(pc_s, "resolve_best"):
                    g_drv = pc_s.resolve_best(left_rel, fallback_ws=drv_root, extra_roots=[drv_root], policy=self._get_policy())
                    if g_drv.status == "ambiguous" and g_drv.candidates:
                        return ("ambiguous_path", {"query": left_rel, "candidates": g_drv.candidates, "app_name": None})
                    if g_drv.status in {"exact", "unique"} and g_drv.path:
                        return self._file_or_folder_intent(g_drv.path, "explorer" if Path(g_drv.path).is_dir() else None)
                from agents.pc_search import strip_pc_search_container_words

                clean_left, _kh = strip_pc_search_container_words(left_rel)
                return self._file_or_folder_intent(str(Path(drv_root) / (clean_left or left_rel)), "explorer")

            cand_p = Path(self._resolve_dir_arg(left_rel, fallback_ws))
            try:
                cand_exists = cand_p.exists()
            except OSError:
                cand_exists = False
            if (
                not cand_exists
                and "/" not in left_rel
                and "\\" not in left_rel
                and ".." not in left_rel
                and self._get_action_registry().is_browser_app(right_app, catalog=self._get_catalog())
            ):
                parsed_open = parse_universal_command(
                    f"open {rest}",
                    registry=self._get_action_registry(),
                    catalog=self._get_catalog(),
                )
                if parsed_open is not None:
                    return ("universal_action", {"intent": "universal_action", "action": parsed_open})
            # 7b. Global BFS PC search when opening a named folder/file in an app (e.g. "open dl practical folder in vscode")
            if (
                not cand_exists
                and self._is_known_or_blocked_app(right_app)
                and ".." not in Path(left_rel).parts
            ):
                g_res = self._resolve_existing_path_global(left_rel, fallback_ws)
                if g_res is not None:
                    if g_res.status == "ambiguous" and g_res.candidates:
                        return (
                            "ambiguous_path",
                            {"query": left_rel, "candidates": g_res.candidates, "app_name": right_app},
                        )
                    if g_res.status in {"exact", "unique"} and g_res.path:
                        return self._file_or_folder_intent(g_res.path, right_app)
            if (
                cand_exists
                or self._is_known_or_blocked_app(right_app)
                or "/" in left_rel
                or "\\" in left_rel
                or Path(left_rel).suffix
            ):
                return self._file_or_folder_intent(str(cand_p), right_app)

        # 8. "<relative target> <app>" without "in" (e.g. `/open sidekick cursor`, `/open plan.md notepad`, `/open dl practical vscode`)
        words = rest.split()
        if len(words) >= 2:
            for app_word_count in (2, 1):
                if len(words) <= app_word_count:
                    continue
                app_cand = " ".join(words[-app_word_count:]).strip("\"'")
                left_cand = " ".join(words[:-app_word_count]).strip("\"'")
                if not self._is_known_or_blocked_app(app_cand):
                    continue
                cand_left_path = Path(self._resolve_dir_arg(left_cand, fallback_ws))
                try:
                    left_exists = cand_left_path.exists()
                except OSError:
                    left_exists = False
                if left_exists:
                    return self._file_or_folder_intent(str(cand_left_path), app_cand)
                if ".." not in Path(left_cand).parts:
                    g_left = self._resolve_existing_path_global(left_cand, fallback_ws)
                    if g_left is not None:
                        if g_left.status == "ambiguous" and g_left.candidates:
                            return (
                                "ambiguous_path",
                                {"query": left_cand, "candidates": g_left.candidates, "app_name": app_cand},
                            )
                        if g_left.status in {"exact", "unique"} and g_left.path:
                            return self._file_or_folder_intent(g_left.path, app_cand)
                if "/" in left_cand or "\\" in left_cand or Path(left_cand).suffix:
                    return self._file_or_folder_intent(str(cand_left_path), app_cand)

        # 9. Standalone application (or blocked admin binary)
        if self._is_known_or_blocked_app(unquoted_all):
            return (
                "app_launch",
                {"intent": "app_launch", "app_name": unquoted_all, "target_path": unquoted_all},
            )

        # 10. Global PC lookup for bare filenames/subpaths (e.g. "open finalfinaldraft.pptx" or "open fe seminar/finaldraft.pptx")
        if "/" in unquoted_all or "\\" in unquoted_all or ".." in unquoted_all or Path(unquoted_all).suffix:
            if ".." not in Path(unquoted_all).parts:
                g_res = self._resolve_existing_path_global(unquoted_all, fallback_ws)
                if g_res is not None:
                    if g_res.status == "ambiguous" and g_res.candidates:
                        return (
                            "ambiguous_path",
                            {"query": unquoted_all, "candidates": g_res.candidates, "app_name": None},
                        )
                    if g_res.status in {"exact", "unique"} and g_res.path:
                        return self._file_or_folder_intent(g_res.path, None)
            return self._file_or_folder_intent(str(Path(fallback_ws) / unquoted_all), None)

        return (
            "app_launch",
            {"intent": "app_launch", "app_name": unquoted_all, "target_path": unquoted_all},
        )

    def _detect_app(self, text: str) -> str | None:
        m_phrase = re.search(
            r"\b(?:open|launch)(?:ed)?\s+(?:it\s+)?(?:in|with)\s+([A-Za-z0-9_.+\- ]+?)(?:$|[,.]|(?:\s+(?:and|in|on|at|inside|under)\b))",
            text,
            flags=re.I,
        )
        if m_phrase:
            cand = m_phrase.group(1).strip().strip("\"'")
            if self._is_known_or_blocked_app(cand):
                return cand

        lower = text.lower()
        for phrase, canonical in (
            ("antigravity", "antigravity"),
            ("visual studio code", "vscode"),
            ("vs code", "vscode"),
            ("vscode", "vscode"),
            ("cursor", "cursor"),
            ("file explorer", "explorer"),
            ("explorer", "explorer"),
            ("windows terminal", "terminal"),
            ("terminal", "terminal"),
            ("powershell", "powershell"),
            ("notepad", "notepad"),
            ("chrome", "chrome"),
            ("edge", "edge"),
        ):
            if re.search(rf"\b{re.escape(phrase)}\b", lower):
                return canonical
        return None

    @staticmethod
    def _extract_open_flag(rest: str) -> tuple[str, str | None]:
        m = re.search(r"--open\s+(?:\"([^\"]+)\"|'([^']+)'|([^\s]+))", rest, flags=re.I)
        if not m:
            return rest, None
        app_val = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        cleaned = (rest[: m.start()] + " " + rest[m.end() :]).strip()
        return cleaned, (app_val or None)

    def _parse_mkdir_args(self, rest: str, fallback: str | None) -> tuple[str, str | None]:
        rest_no_flag, open_in = self._extract_open_flag(rest)
        probed = self._find_path(rest_no_flag)
        if probed:
            return probed, open_in
        cleaned = rest_no_flag.strip(" \"'")
        if not cleaned:
            return "", open_in
        if cleaned.startswith(("\\\\", "//", "\\??\\")) or re.match(r"^[A-Za-z]:", cleaned):
            return cleaned, open_in
        base = Path(fallback or self._default_root)
        return str(base / cleaned), open_in

    def _parse_scaffold_args(
        self, rest: str, fallback: str | None
    ) -> tuple[str, str, str | None]:
        rest, open_in = self._extract_open_flag(rest)
        template = "python"

        m_tmpl = re.search(r"(?:--template|-t)\s+([A-Za-z0-9_-]+)\b", rest, flags=re.I)
        explicit_tmpl = False
        if m_tmpl:
            template = m_tmpl.group(1).lower()
            explicit_tmpl = True
            rest = (rest[: m_tmpl.start()] + " " + rest[m_tmpl.end() :]).strip()

        explicit_path = self._find_path(rest)
        if explicit_path:
            leftover = (
                rest.replace(f'"{explicit_path}"', "")
                .replace(f"'{explicit_path}'", "")
                .replace(explicit_path, "")
                .strip()
            )
            if not explicit_tmpl:
                for tok in leftover.split():
                    if tok.lower() in self._TEMPLATE_WORDS:
                        template = tok.lower()
                        break
            return explicit_path, template, open_in

        tokens = [t.strip("\"'") for t in rest.split() if t.strip("\"'")]
        if not tokens:
            return "", template, open_in

        target_name = ""
        for tok in tokens:
            if not explicit_tmpl and tok.lower() in self._TEMPLATE_WORDS and len(tokens) > 1:
                template = tok.lower()
                explicit_tmpl = True
            elif not target_name:
                target_name = tok

        if not target_name:
            return "", template, open_in
        if target_name.startswith(("\\\\", "//", "\\??\\")) or re.match(r"^[A-Za-z]:", target_name):
            return target_name, template, open_in
        return str(Path(fallback or self._default_root) / target_name), template, open_in

    def _parse_nl_scaffold(
        self, text: str, fallback: str | None
    ) -> tuple[str, str, str | None]:
        lower = text.lower()
        open_in = self._detect_app(text)
        template = "python"
        for word in ("python", "ml", "web"):
            if re.search(rf"\b{word}\b", lower):
                template = word
                break

        explicit, cleaned_text = extract_drive_or_location(
            text, fallback_ws=fallback or self._default_root
        )
        m = re.search(
            r"(?:scaffold|create|make|build|set\s+up|new|init)\s+(?:(?:a|an)\s+)?(?:new\s+)?(?:(?:python|ml|web)\s+)?(?:project|app|workspace|folder)?\s*(?:(?:named|called|name)\s+)?([A-Za-z0-9_.-]+)",
            cleaned_text,
            flags=re.I,
        )
        candidate_name = m.group(1) if m else ""
        if candidate_name.lower() in {"in", "on", "at", "into", "python", "ml", "web", "project", "app", "folder", "name", "named", "called"}:
            candidate_name = ""

        base_fallback = self._writable_fallback(fallback or self._default_root)
        if explicit and candidate_name and candidate_name.lower() not in explicit.lower():
            return str(Path(explicit) / candidate_name), template, open_in
        if explicit:
            return explicit, template, open_in
        if candidate_name:
            return str(Path(base_fallback) / candidate_name), template, open_in
        return "", template, open_in

    def _parse_nl_mkdir(self, text: str, fallback: str | None) -> tuple[str, str | None]:
        open_in = self._detect_app(text)
        explicit, cleaned_text = extract_drive_or_location(
            text, fallback_ws=fallback or self._default_root
        )
        m = re.search(
            r"(?:create|make|new)\s+(?:(?:a|an)\s+)?(?:new\s+)?(?:folder|directory)\s+(?:(?:named|called|name)\s+)?([A-Za-z0-9_.\-]+)",
            cleaned_text,
            flags=re.I,
        )
        folder_name = m.group(1) if m else ""
        if folder_name.lower() in {"in", "on", "at", "into", "name", "named", "called"}:
            folder_name = ""
        if explicit and folder_name and folder_name.lower() not in explicit.lower():
            return str(Path(explicit) / folder_name), open_in
        if explicit:
            return explicit, open_in
        if folder_name:
            base = Path(self._writable_fallback(fallback or self._default_root))
            return str(base / folder_name), open_in
        return "", open_in
