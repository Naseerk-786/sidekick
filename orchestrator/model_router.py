"""4-rule ModelRouter orchestrating local Ollama <-> Cloud API switching behind Privacy & VRAM gates."""

from __future__ import annotations

import json
import re
import socket
import time
from typing import Any, Callable

from core.contracts import (
    ModelRequest,
    ModelResponse,
    RiskTier,
    RoutingMode,
    SemanticRouteResult,
)
from core.ports import BaseModelProvider, BaseModelRouter
from orchestrator.providers import OllamaProvider
from orchestrator.vram_monitor import VRAMMonitor, VRAMSnapshot
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from security.redactor import SecretRedactor

_REFINABLE_INTENTS = frozenset(
    {
        "play_media",
        "browser_open_tab",
        "web_search",
        "open_drive_or_folder",
        "open_app",
        "pc_search",
        "git_summary",
        "workspace_tree",
        "workspace_advise",
        "workspace_mkdir",
        "workspace_create_file",
        "workspace_scaffold",
        "windows_settings",
        "app_list",
        "status",
    }
)

_DEFAULT_TASK_MODELS: dict[str, str] = {
    "routing": "qwen3:4b",
    "chat": "qwen3:4b",
    "git_summary": "qwen3:4b",
    "digest": "qwen3:4b",
    "code": "qwen2.5-coder:3b",
    "vision": "qwen2.5vl:3b",
}

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


class ModelRouter(BaseModelRouter):
    """Enforces Privacy Lock, Secret Redaction, Offline Fallback, VRAM Guard, and Task Model Selection."""

    def __init__(
        self,
        *,
        local_provider: BaseModelProvider,
        cloud_provider: BaseModelProvider | None = None,
        policy: PolicyEngine | None = None,
        redactor: SecretRedactor | None = None,
        vram_monitor: VRAMMonitor | None = None,
        audit: AuditLogger | None = None,
        vram_min_free_gb: float = 2.5,
        task_models: dict[str, str] | None = None,
        connectivity_check: Callable[[], bool] | None = None,
    ) -> None:
        self._local_provider = local_provider
        self._cloud_provider = cloud_provider
        self._policy = policy
        self._redactor = redactor or SecretRedactor()
        self._vram_monitor = vram_monitor or VRAMMonitor()
        self._audit = audit
        self._vram_min_free_gb = max(0.5, float(vram_min_free_gb))
        self._task_models = {**_DEFAULT_TASK_MODELS, **(task_models or {})}
        self._connectivity_check = connectivity_check
        self._online_cache: bool | None = None
        self._online_cached_at: float = 0.0

    @property
    def vram_monitor(self) -> VRAMMonitor:
        return self._vram_monitor

    @property
    def redactor(self) -> SecretRedactor:
        return self._redactor

    @property
    def local_provider(self) -> BaseModelProvider:
        return self._local_provider

    @property
    def cloud_provider(self) -> BaseModelProvider | None:
        return self._cloud_provider

    @property
    def task_models(self) -> dict[str, str]:
        return dict(self._task_models)

    @property
    def default_local_model(self) -> str:
        return self._task_models.get("chat", "qwen3:4b")

    def is_online(self) -> bool:
        """Check outbound internet reachability (cached 10s unless custom check injected)."""
        if self._connectivity_check is not None:
            try:
                return bool(self._connectivity_check())
            except Exception:
                return False
        now = time.monotonic()
        if self._online_cache is not None and (now - self._online_cached_at) < 10.0:
            return self._online_cache
        online = False
        try:
            with socket.create_connection(("1.1.1.1", 443), timeout=1.2):
                online = True
        except OSError:
            online = False
        self._online_cache = online
        self._online_cached_at = now
        return online

    def is_cloud_ready(self) -> tuple[bool, str]:
        """Return (ready, reason) verifying cloud adapter configuration and connectivity."""
        if self._cloud_provider is None:
            return False, "cloud_unconfigured"
        is_cfg_fn = getattr(self._cloud_provider, "is_configured", None)
        if callable(is_cfg_fn) and not is_cfg_fn():
            return False, "cloud_unconfigured"
        if not self.is_online():
            return False, "offline"
        return True, "ready"

    def _call_local(
        self,
        request: ModelRequest,
        *,
        model_name: str,
        force_cpu: bool,
    ) -> ModelResponse:
        if isinstance(self._local_provider, OllamaProvider):
            return self._local_provider.generate(
                request, model_override=model_name, force_cpu=force_cpu
            )
        try:
            return self._local_provider.generate(
                request, model_override=model_name, force_cpu=force_cpu  # type: ignore[call-arg]
            )
        except TypeError:
            return self._local_provider.generate(request)

    def _call_cloud_redacted(self, request: ModelRequest, routing_reason: str) -> ModelResponse:
        assert self._cloud_provider is not None
        scrubbed_req, red_res = self._redactor.redact_request(request)
        resp = self._cloud_provider.generate(scrubbed_req)
        return resp.model_copy(
            update={
                "is_local": False,
                "routing_reason": routing_reason,
                "redactions_applied": red_res.redactions_applied,
            }
        )

    def _audit_infer(
        self,
        request: ModelRequest,
        resp: ModelResponse,
        vram_snap: VRAMSnapshot,
    ) -> None:
        if self._audit is None:
            return
        self._audit.record(
            action_type="model_infer",
            target_path=request.folder_path or request.task_type,
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision=resp.routing_reason,
            outcome=f"{'local' if resp.is_local else 'cloud'}:{resp.model_used}",
            agent_id="model_router",
            extra={
                "task_type": request.task_type,
                "mode": request.mode.value,
                "redactions_applied": resp.redactions_applied,
                "free_vram_gb": round(vram_snap.free_gb, 2),
                "vram_source": vram_snap.source,
            },
        )

    def _select_task_model(self, request: ModelRequest) -> str:
        eff_task = "vision" if request.image_paths else request.task_type
        return self._task_models.get(eff_task, self.default_local_model)

    def infer(self, request: ModelRequest) -> ModelResponse:
        """Route a ModelRequest under Sidekick's 4 orchestration rules."""
        # Rule 1: Privacy lock for private_folders or directories containing .env*
        is_private = bool(
            self._policy is not None
            and request.folder_path
            and self._policy.is_private_path(request.folder_path)
        )

        # Rule 4: Task-specific local model selection
        target_local_model = self._select_task_model(request)

        # Rule 3: Live VRAM headroom check
        has_vram, vram_snap = self._vram_monitor.has_headroom(self._vram_min_free_gb)
        cloud_ready, cloud_state = self.is_cloud_ready()

        use_cloud = False
        force_cpu = False
        chosen_reason = "auto_local_task"

        if request.mode == RoutingMode.CLOUD:
            if is_private:
                chosen_reason = "privacy_lock_local"
                force_cpu = not has_vram
            elif cloud_ready:
                use_cloud = True
                chosen_reason = "manual_cloud"
            else:
                chosen_reason = (
                    "offline_fallback_local" if cloud_state == "offline" else "cloud_unconfigured_local"
                )
                force_cpu = not has_vram
        elif request.mode == RoutingMode.LOCAL_ONLY:
            if not has_vram:
                force_cpu = True
                chosen_reason = "low_vram_cpu_fallback"
            else:
                chosen_reason = "privacy_lock_local" if is_private else "manual_local"
        else:  # RoutingMode.AUTO
            if not has_vram:
                if not is_private and cloud_ready:
                    use_cloud = True
                    chosen_reason = "low_vram_cloud_escalation"
                else:
                    force_cpu = True
                    chosen_reason = "low_vram_cpu_fallback"
            else:
                chosen_reason = "privacy_lock_local" if is_private else "auto_local_task"

        resp: ModelResponse
        try:
            if use_cloud:
                resp = self._call_cloud_redacted(request, chosen_reason)
            else:
                local_resp = self._call_local(
                    request, model_name=target_local_model, force_cpu=force_cpu
                )
                resp = local_resp.model_copy(
                    update={"is_local": True, "routing_reason": chosen_reason}
                )
        except Exception as exc:
            if (
                not use_cloud
                and request.mode == RoutingMode.AUTO
                and not is_private
                and cloud_ready
            ):
                try:
                    resp = self._call_cloud_redacted(request, "local_error_cloud_fallback")
                except Exception as cloud_exc:
                    resp = ModelResponse(
                        text=(
                            f"Both local model (`{target_local_model}`) and cloud fallback failed: "
                            f"{exc} / {cloud_exc}"
                        ),
                        model_used="unavailable",
                        is_local=True,
                        confidence=0.0,
                        routing_reason="provider_unavailable",
                    )
            else:
                resp = ModelResponse(
                    text=(
                        f"Local model `{target_local_model}` is currently unavailable ({exc}). "
                        "Make sure Ollama is running (`ollama serve`) or switch to `cloud` mode."
                    ),
                    model_used="unavailable",
                    is_local=True,
                    confidence=0.0,
                    routing_reason="provider_unavailable",
                )

        self._audit_infer(request, resp, vram_snap)
        return resp

    def refine_route(
        self,
        text: str,
        semantic_route: SemanticRouteResult,
        *,
        mode: RoutingMode = RoutingMode.AUTO,
        folder_path: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        """Ask the routed LLM to disambiguate Stage-1 candidates using strict whitelisted JSON."""
        cand_summary = ", ".join(
            f"{c.intent} ({c.score:.2f})"
            for c in semantic_route.candidates[:4]
            if not c.is_out_of_limits
        ) or "none"
        allowed_list = ", ".join(sorted(_REFINABLE_INTENTS))
        system_hint = (
            "You are Sidekick's intent router. Output ONLY a JSON object with keys "
            '{"refined_intent": "<intent_or_null>", "reply": "<concise helpful answer>"}. '
            f"Allowed refined_intent values: {allowed_list}. "
            "Use null if the user is asking a general question or no desktop action matches."
        )
        prompt = (
            f"User request: {text}\n"
            f"Top semantic candidates: {cand_summary}\n"
            f"Entities: apps={semantic_route.entities.apps}, "
            f"browsers={semantic_route.entities.browsers}, "
            f"services={semantic_route.entities.services}, "
            f"drives={semantic_route.entities.drive_paths}, "
            f"files={semantic_route.entities.file_like_tokens}, "
            f"settings={semantic_route.entities.settings_pages}, "
            f"topic={semantic_route.entities.topic_text!r}"
        )
        req = ModelRequest(
            task_type="routing",
            prompt=prompt,
            folder_path=folder_path,
            mode=mode,
            candidate_intents=semantic_route.candidates,
            extracted_entities=semantic_route.entities,
            history=list(history or []),
            system_hint=system_hint,
        )
        resp = self.infer(req)
        if resp.model_used == "unavailable":
            return resp

        parsed_intent: str | None = None
        clean_reply = resp.text.strip()
        m_json = _JSON_BLOCK_RE.search(clean_reply)
        if m_json:
            try:
                data = json.loads(m_json.group(0))
                if isinstance(data, dict):
                    raw_intent = data.get("refined_intent")
                    if isinstance(raw_intent, str) and raw_intent.strip() in _REFINABLE_INTENTS:
                        parsed_intent = raw_intent.strip()
                    raw_reply = data.get("reply")
                    if isinstance(raw_reply, str) and raw_reply.strip():
                        clean_reply = raw_reply.strip()
            except (json.JSONDecodeError, ValueError):
                pass

        return resp.model_copy(
            update={
                "text": clean_reply,
                "refined_intent": parsed_intent,
            }
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Return live telemetry snapshot for /model, /status, and UI badges."""
        vram = self._vram_monitor.snapshot()
        ollama_up = False
        installed: list[str] = []
        if isinstance(self._local_provider, OllamaProvider):
            ollama_up = self._local_provider.is_available()
            installed = self._local_provider.list_installed_models() if ollama_up else []
        cloud_cfg = False
        cloud_id = "none"
        cloud_model = ""
        if self._cloud_provider is not None:
            cloud_id = self._cloud_provider.provider_id
            cloud_model = str(getattr(self._cloud_provider, "model_name", ""))
            is_cfg_fn = getattr(self._cloud_provider, "is_configured", None)
            cloud_cfg = bool(is_cfg_fn()) if callable(is_cfg_fn) else True
        return {
            "vram": vram.model_dump(),
            "vram_badge": vram.badge_text,
            "vram_min_free_gb": self._vram_min_free_gb,
            "task_models": dict(self._task_models),
            "ollama_available": ollama_up,
            "installed_local_models": installed,
            "cloud_provider": cloud_id,
            "cloud_model": cloud_model,
            "cloud_configured": cloud_cfg,
            "online": self.is_online(),
        }
