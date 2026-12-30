"""Comprehensive Part 2 verification: SecretRedactor, VRAMMonitor, Providers, 4-rule ModelRouter, and Coordinator."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.app_discovery import AppCatalog
from agents.coordinator import RuleCoordinator
from agents.git_tools import GitToolsAgent
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from app import build_application
from core.config import SidekickConfig
from core.contracts import (
    AgentEvent,
    ModelRequest,
    ModelResponse,
    RoutingMode,
)
from core.ports import BaseModelProvider
from core.registry import PluginRegistry
from orchestrator.model_router import ModelRouter
from orchestrator.providers import GeminiCloudProvider, OllamaProvider
from orchestrator.vram_monitor import VRAMMonitor, VRAMSnapshot, _parse_nvidia_smi_csv
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine
from security.redactor import SecretRedactor


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _SpyLocalProvider(BaseModelProvider):
    provider_id = "spy_local"

    def __init__(self, reply_text: str = "local answer", *, fail: bool = False) -> None:
        self.calls: list[tuple[ModelRequest, str | None, bool]] = []
        self._reply = reply_text
        self._fail = fail

    def generate(
        self,
        request: ModelRequest,
        *,
        model_override: str | None = None,
        force_cpu: bool = False,
    ) -> ModelResponse:
        self.calls.append((request, model_override, force_cpu))
        if self._fail:
            raise ConnectionError("Ollama daemon stopped")
        return ModelResponse(
            text=self._reply,
            model_used=model_override or "qwen3:4b",
            is_local=True,
            routing_reason="local_ollama_cpu" if force_cpu else "local_ollama",
        )


class _SpyCloudProvider(BaseModelProvider):
    provider_id = "spy_cloud"
    model_name = "gemini-2.5-flash"

    def __init__(self, *, configured: bool = True, reply_text: str = "cloud answer") -> None:
        self._configured = configured
        self._reply = reply_text
        self.calls: list[ModelRequest] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        return ModelResponse(
            text=self._reply,
            model_used=self.model_name,
            is_local=False,
            routing_reason="cloud_gemini",
        )


def test_secret_redactor_patterns_env_literals_and_non_mutating_request(tmp_path: Path) -> None:
    env_dir = tmp_path / "proj"
    env_dir.mkdir()
    (env_dir / ".env").write_text(
        "# secrets\n"
        "MY_CUSTOM_TOKEN=super_secret_custom_value_987\n"
        "DEBUG=true\n"
        "PORT=8080\n",
        encoding="utf-8",
    )

    redactor = SecretRedactor(redact_pii=True)

    # Zero false positives on ordinary technical prose
    clean = "Explain Python list comprehensions and Big-O complexity."
    clean_res = redactor.redact(clean, folder_path=str(env_dir))
    assert clean_res.redactions_applied == 0
    assert clean_res.redacted_text == clean

    raw_pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    sample = (
        f"PEM: {raw_pem}\n"
        "Google: AIzaSyDUMMYKEY1234567890abcdefg\n"
        "OpenAI: sk-proj-1234567890abcdefghijklmnop\n"
        "GitHub: ghp_1234567890abcdefghijklmnopqrstuv\n"
        "AWS: AKIAIOSFODNN7EXAMPLE\n"
        "JWT: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U\n"
        "Header: Bearer abcdefghijklmnopqrstuvwxyz12345\n"
        "DB: postgres://admin:Hunter2Secret!@db.internal:5432/app\n"
        "Cfg: api_key=\"my_inline_secret_value\"\n"
        "Env: super_secret_custom_value_987\n"
        "Contact: dev.user@example.com or 415-555-0199"
    )
    res = redactor.redact(sample, folder_path=str(env_dir))
    assert res.redactions_applied >= 10
    for leak in (
        "MIIEowIBAAKCAQEA",
        "AIzaSyDUMMYKEY1234567890abcdefg",
        "sk-proj-1234567890abcdefghijklmnop",
        "ghp_1234567890abcdefghijklmnopqrstuv",
        "AKIAIOSFODNN7EXAMPLE",
        "Hunter2Secret!",
        "my_inline_secret_value",
        "super_secret_custom_value_987",
        "dev.user@example.com",
        "415-555-0199",
    ):
        assert leak not in res.redacted_text, f"Secret leaked: {leak}"
    for cat in ("PRIVATE_KEY", "GOOGLE_API_KEY", "API_KEY", "GITHUB_TOKEN", "AWS_ACCESS_KEY", "JWT", "ENV_VALUE"):
        assert cat in res.categories

    # redact_request returns a NEW copy without mutating caller's ModelRequest
    orig_req = ModelRequest(
        task_type="chat",
        prompt="Use sk-proj-9999999999abcdefghijklmnop",
        folder_path=str(env_dir),
        history=[{"user_text": "email me at alice@test.org"}],
        system_hint="password=top_secret_pw",
    )
    scrubbed, req_res = redactor.redact_request(orig_req)
    assert req_res.redactions_applied >= 3
    assert "sk-proj-9999999999abcdefghijklmnop" in orig_req.prompt  # unmutated
    assert "sk-proj-9999999999abcdefghijklmnop" not in scrubbed.prompt
    assert "alice@test.org" not in str(scrubbed.history)
    assert "top_secret_pw" not in scrubbed.system_hint


def test_vram_monitor_parsing_cache_and_headroom() -> None:
    snap = _parse_nvidia_smi_csv("NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 4871, 1050\n")
    assert snap is not None
    assert snap.available is True
    assert snap.source == "nvidia-smi"
    assert snap.total_gb == pytest.approx(6.0, abs=0.05)
    assert snap.free_gb == pytest.approx(4.76, abs=0.05)
    assert "4.8/6.0 GB" in snap.badge_text

    calls = [0]

    def _probe() -> VRAMSnapshot:
        calls[0] += 1
        return VRAMSnapshot(
            available=True,
            gpu_name="Mock GPU",
            total_gb=6.0,
            free_gb=1.8 if calls[0] == 1 else 4.2,
            used_gb=4.2 if calls[0] == 1 else 1.8,
            source="nvidia-smi",
        )

    mon = VRAMMonitor(cache_ttl_sec=60.0, probe_fn=_probe)
    ok1, s1 = mon.has_headroom(2.5)
    assert ok1 is False and s1.free_gb == 1.8
    # Cached hit does not re-probe
    ok2, _s2 = mon.has_headroom(2.5)
    assert ok2 is False and calls[0] == 1
    # Force refresh sees new headroom
    ok3, s3 = mon.has_headroom(2.5, force=True)
    assert ok3 is True and s3.free_gb == 4.2 and calls[0] == 2

    # Unavailable GPU degrades cleanly to has_headroom=True (CPU/no-NVIDIA)
    mon_cpu = VRAMMonitor(probe_fn=lambda: VRAMSnapshot())
    assert mon_cpu.snapshot().badge_text == "VRAM: N/A"
    assert mon_cpu.has_headroom(2.5)[0] is True


def test_ollama_and_gemini_providers_request_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "err.png"
    img_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
    img_path.write_bytes(img_bytes)

    captured: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def _fake_urlopen(req, timeout=10.0):
        headers = {k.lower(): v for k, v in req.header_items()}
        if req.full_url.endswith("/api/tags"):
            return _FakeHTTPResponse(
                {"models": [{"name": "qwen3:4b"}, {"name": "qwen2.5-coder:3b"}, {"name": "qwen2.5vl:3b"}]}
            )
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, body, headers))
        if "/api/chat" in req.full_url:
            return _FakeHTTPResponse(
                {"message": {"content": "internal reasoning\n</think>\nFinal concise answer."}}
            )
        return _FakeHTTPResponse(
            {"candidates": [{"content": {"parts": [{"text": "Gemini cloud reply."}]}}]}
        )

    monkeypatch.setattr("orchestrator.providers.urllib.request.urlopen", _fake_urlopen)

    ollama = OllamaProvider(default_model="qwen3:4b")
    assert ollama.is_available() is True
    assert ollama.resolve_model("qwen3:4b") == "qwen3:4b"

    resp_o = ollama.generate(
        ModelRequest(task_type="chat", prompt="Hi", image_paths=[str(img_path)]),
        model_override="qwen3:4b",
        force_cpu=True,
    )
    assert resp_o.text == "Final concise answer."
    assert resp_o.is_local is True
    assert resp_o.routing_reason == "local_ollama_cpu"
    url_o, body_o, _hdr_o = captured[-1]
    assert url_o.endswith("/api/chat")
    assert body_o["think"] is False
    assert body_o["options"]["num_gpu"] == 0
    assert body_o["messages"][-1]["images"][0] == base64.b64encode(img_bytes).decode("ascii")

    # Gemini sends key ONLY in x-goog-api-key header, never in URL
    gem = GeminiCloudProvider(api_key="test_gemini_secret_key", model="gemini-2.5-flash")
    assert gem.is_configured() is True
    resp_g = gem.generate(
        ModelRequest(task_type="vision", prompt="Explain this", image_paths=[str(img_path)])
    )
    assert resp_g.text == "Gemini cloud reply."
    assert resp_g.is_local is False
    url_g, body_g, hdr_g = captured[-1]
    assert "test_gemini_secret_key" not in url_g
    assert hdr_g.get("x-goog-api-key") == "test_gemini_secret_key"
    assert body_g["contents"][-1]["parts"][1]["inlineData"]["mimeType"] == "image/png"


def test_model_router_four_rules_matrix(tmp_path: Path) -> None:
    priv_dir = tmp_path / "private"
    priv_dir.mkdir()
    env_dir = tmp_path / "with_env"
    env_dir.mkdir()
    (env_dir / ".env").write_text("SECRET_TOKEN=hidden_env_secret_123\n", encoding="utf-8")
    pub_dir = tmp_path / "public"
    pub_dir.mkdir()

    policy = PolicyEngine(allowed_roots=[str(tmp_path)], private_folders=[str(priv_dir)])
    audit = AuditLogger(tmp_path / "logs" / "actions.jsonl")
    local = _SpyLocalProvider("ok-local")
    cloud = _SpyCloudProvider(configured=True, reply_text="ok-cloud")

    vram_state = {"free": 4.8}
    online_state = {"online": True}
    mon = VRAMMonitor(
        cache_ttl_sec=0.0,
        probe_fn=lambda: VRAMSnapshot(
            available=True,
            gpu_name="RTX 4050",
            total_gb=6.0,
            free_gb=vram_state["free"],
            used_gb=6.0 - vram_state["free"],
            source="nvidia-smi",
        ),
    )

    router = ModelRouter(
        local_provider=local,
        cloud_provider=cloud,
        policy=policy,
        redactor=SecretRedactor(),
        vram_monitor=mon,
        audit=audit,
        vram_min_free_gb=2.5,
        connectivity_check=lambda: online_state["online"],
    )

    # Rule 4: Task routing picks qwen3:4b / qwen2.5-coder:3b / qwen2.5vl:3b
    r_chat = router.infer(ModelRequest(task_type="chat", prompt="hello", folder_path=str(pub_dir)))
    assert r_chat.model_used == "qwen3:4b" and r_chat.routing_reason == "auto_local_task"
    r_code = router.infer(ModelRequest(task_type="code", prompt="write fn", folder_path=str(pub_dir)))
    assert r_code.model_used == "qwen2.5-coder:3b"
    r_vis = router.infer(
        ModelRequest(task_type="chat", prompt="see plot", image_paths=["x.png"], folder_path=str(pub_dir))
    )
    assert r_vis.model_used == "qwen2.5vl:3b"

    # Rule 1: Private folder & .env dir stay LOCAL even in manual CLOUD mode
    r_priv = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(priv_dir), mode=RoutingMode.CLOUD)
    )
    assert r_priv.is_local is True and r_priv.routing_reason == "privacy_lock_local"
    r_env = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(env_dir), mode=RoutingMode.CLOUD)
    )
    assert r_env.is_local is True and r_env.routing_reason == "privacy_lock_local"
    assert len(cloud.calls) == 0

    # Rule 1 + Manual Cloud: secrets scrubbed before leaving machine, count reported
    r_cloud = router.infer(
        ModelRequest(
            task_type="chat",
            prompt="Debug using sk-proj-1234567890abcdefghijklmnop",
            folder_path=str(pub_dir),
            mode=RoutingMode.CLOUD,
        )
    )
    assert r_cloud.is_local is False
    assert r_cloud.routing_reason == "manual_cloud"
    assert r_cloud.redactions_applied >= 1
    assert "sk-proj-1234567890abcdefghijklmnop" not in cloud.calls[-1].prompt

    # Rule 2: Offline falls back cleanly to local
    online_state["online"] = False
    r_off = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(pub_dir), mode=RoutingMode.CLOUD)
    )
    assert r_off.is_local is True and r_off.routing_reason == "offline_fallback_local"

    # Rule 3: Low VRAM escalates to Cloud when online & public (AUTO), CPU fallback when private/offline/LOCAL_ONLY
    vram_state["free"] = 1.2
    online_state["online"] = True
    r_lv_cloud = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(pub_dir), mode=RoutingMode.AUTO)
    )
    assert r_lv_cloud.is_local is False and r_lv_cloud.routing_reason == "low_vram_cloud_escalation"

    r_lv_priv = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(priv_dir), mode=RoutingMode.AUTO)
    )
    assert r_lv_priv.is_local is True and r_lv_priv.routing_reason == "low_vram_cpu_fallback"
    assert local.calls[-1][2] is True  # force_cpu=True

    r_lv_local = router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(pub_dir), mode=RoutingMode.LOCAL_ONLY)
    )
    assert r_lv_local.is_local is True and r_lv_local.routing_reason == "low_vram_cpu_fallback"

    # Audit log never stores raw secret text
    audit_text = (tmp_path / "logs" / "actions.jsonl").read_text(encoding="utf-8")
    assert "model_infer" in audit_text
    assert "sk-proj-1234567890abcdefghijklmnop" not in audit_text

    # Local error falls back to Cloud in AUTO when online & public
    broken_router = ModelRouter(
        local_provider=_SpyLocalProvider(fail=True),
        cloud_provider=cloud,
        policy=policy,
        vram_monitor=mon,
        connectivity_check=lambda: True,
    )
    vram_state["free"] = 5.0
    r_err_fb = broken_router.infer(
        ModelRequest(task_type="chat", prompt="hi", folder_path=str(pub_dir), mode=RoutingMode.AUTO)
    )
    assert r_err_fb.is_local is False and r_err_fb.routing_reason == "local_error_cloud_fallback"


def test_coordinator_part2_commands_json_refinement_and_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = PolicyEngine([str(tmp_path)])
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"workspace": True, "git_tools": True, "ui_action": True}})
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    reg.register_agent(WorkspaceAgent(policy, audit, default_root=str(tmp_path), app_catalog=catalog))
    reg.register_agent(GitToolsAgent(policy, audit, default_repo=str(tmp_path)))
    reg.register_agent(UIActionAgent(policy, audit))

    local = _SpyLocalProvider(
        reply_text='```json\n{"refined_intent": "windows_settings", "reply": "Opening settings."}\n```'
    )
    cloud = _SpyCloudProvider(configured=True, reply_text="Cloud answer ok.")
    mon = VRAMMonitor(
        probe_fn=lambda: VRAMSnapshot(
            available=True, gpu_name="RTX 4050", total_gb=6.0, free_gb=4.5, used_gb=1.5, source="nvidia-smi"
        )
    )
    router = ModelRouter(
        local_provider=local,
        cloud_provider=cloud,
        policy=policy,
        vram_monitor=mon,
        audit=audit,
        connectivity_check=lambda: True,
    )
    coord = RuleCoordinator(
        reg, audit, default_root=str(tmp_path), policy=policy, app_catalog=catalog, model_router=router
    )

    # /model displays live VRAM and routing table
    m_resp = coord.handle(AgentEvent(trigger="chat", text="/model"))
    assert m_resp.ok is True
    assert "4.5/6.0 GB" in m_resp.message
    assert "qwen3:4b" in m_resp.message
    assert "qwen2.5-coder:3b" in m_resp.message

    # /ask --cloud routes to Cloud and redacts secret
    a_cloud = coord.handle(
        AgentEvent(trigger="chat", text="/ask --cloud check token AIzaSyDUMMYKEY1234567890abcdefg")
    )
    assert a_cloud.ok is True and a_cloud.is_local is False and a_cloud.redactions_applied >= 1

    # /ask coding prompt selects qwen2.5-coder:3b
    a_code = coord.handle(AgentEvent(trigger="chat", text="/ask write a python quicksort function"))
    assert a_code.ok is True and a_code.model_used == "qwen2.5-coder:3b"

    # Fail-closed JSON intent refinement ignores hallucinated intents
    hallucinating_local = _SpyLocalProvider(
        reply_text='{"refined_intent": "delete_everything_now", "reply": "No local action matched."}'
    )
    router_halluc = ModelRouter(
        local_provider=hallucinating_local,
        policy=policy,
        vram_monitor=mon,
        connectivity_check=lambda: False,
    )
    coord.bind_model_router(router_halluc)
    r_hal = coord.handle(AgentEvent(trigger="chat", text="notes layout please"))
    assert r_hal.ok is True
    assert "No local action matched." in r_hal.message

    # Hard safety limits remain blocked BEFORE Stage 2 LLM
    calls_before = len(hallucinating_local.calls)
    r_del = coord.handle(AgentEvent(trigger="chat", text="delete all files in this folder"))
    assert r_del.ok is False
    assert len(hallucinating_local.calls) == calls_before

    # Valid whitelisted JSON intent refinement executes cleanly
    started: list[str] = []
    monkeypatch.setattr("agents.workspace_agent.os.startfile", lambda u: started.append(str(u)), raising=False)
    coord.bind_model_router(router)
    r_ok = coord.handle(AgentEvent(trigger="chat", text="notes layout please"))
    assert r_ok.ok is True and any(s.startswith("ms-settings:") for s in started)


def test_build_application_registers_part2_providers(tmp_path: Path) -> None:
    cfg = SidekickConfig(
        allowed_roots=[str(tmp_path)],
        audit_log_path=str(tmp_path / "actions.jsonl"),
        part2_orchestrator={
            "enabled": True,
            "ollama_url": "http://127.0.0.1:11434",
            "fast_local_model": "qwen3:4b",
            "general_local_model": "qwen3:4b",
            "coder_local_model": "qwen2.5-coder:3b",
            "vision_local_model": "qwen2.5vl:3b",
            "cloud_provider": "openai",
            "cloud_model": "gpt-4o-mini",
        },
    )
    catalog = AppCatalog(auto_discover=False)
    catalog._loaded = True
    reg, coord, _pol, _aud = build_application(cfg, app_catalog=catalog)
    assert coord.model_router is not None
    assert sorted(reg.list_providers()) == ["ollama", "openai_compatible"]


def test_ollama_provider_auto_starts_headless_daemon_and_retries(monkeypatch) -> None:
    """OllamaProvider auto-launches headless daemon once on port 11434 and never spawns on custom test ports."""
    launched: list[str] = []
    daemon_up = {"ready": False}

    def fake_launcher(exe: str) -> None:
        launched.append(exe)
        daemon_up["ready"] = True

    def fake_urlopen(req, timeout=5.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if not daemon_up["ready"]:
            import urllib.error

            raise urllib.error.URLError("connection refused")
        if url.endswith("/api/tags"):
            return _FakeHTTPResponse({"models": [{"name": "qwen3:4b"}, {"name": "qwen2.5-coder:3b"}]})
        return _FakeHTTPResponse({"message": {"content": "Auto-started local response."}})

    monkeypatch.setattr("orchestrator.providers.urllib.request.urlopen", fake_urlopen)

    # 1. Auto-start on default localhost:11434 launches once and completes generate()
    provider = OllamaProvider(
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:4b",
        auto_start=True,
        auto_start_timeout_sec=3.0,
        launcher=fake_launcher,
    )
    resp = provider.generate(ModelRequest(task_type="chat", prompt="Hello local Ollama"))
    assert len(launched) == 1
    assert resp.text == "Auto-started local response."
    assert resp.model_used == "qwen3:4b"
    assert resp.is_local is True

    # Subsequent ensure_running() is a fast no-op since daemon is already up
    assert provider.ensure_running() is True
    assert len(launched) == 1

    # 2. Non-default port or auto_start=False NEVER spawns a daemon
    daemon_up["ready"] = False
    p_custom = OllamaProvider(base_url="http://127.0.0.1:19999", auto_start=True, launcher=fake_launcher)
    assert p_custom.ensure_running() is False
    assert len(launched) == 1

    p_disabled = OllamaProvider(base_url="http://127.0.0.1:11434", auto_start=False, launcher=fake_launcher)
    assert p_disabled.ensure_running() is False
    assert len(launched) == 1
