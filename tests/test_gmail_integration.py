"""Tests for read-only Gmail OAuth API integration, Windows Credential Manager vault, UI buttons, and ModelRouter summary."""

from __future__ import annotations

import base64
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.coordinator import RuleCoordinator
from agents.gmail_agent import GmailAgent
from app import build_application
from core.config import DEFAULT_CONFIG_PATH, SidekickConfig, load_config
from core.contracts import AgentEvent, ModelRequest, ModelResponse
from core.event_bus import EventBus
from core.ports import BaseModelRouter
from core.registry import PluginRegistry
from integrations.gmail_service import (
    GMAIL_READONLY_SCOPE,
    GmailCredentialsError,
    GmailNotConnectedError,
    GmailService,
    GmailServiceError,
    WindowsCredentialVault,
)
from security.audit_log import AuditLogger
from security.redactor import SecretRedactor
from ui.cards import GmailEmailDetailCard, GmailEmailListCard
from ui.sidebar import SidekickShell


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


class _MemoryVault:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def load(self, service: str, account: str) -> str | None:
        return self.data.get((service, account))

    def save(self, service: str, account: str, secret_value: str) -> None:
        self.data[(service, account)] = secret_value

    def delete(self, service: str, account: str) -> bool:
        return self.data.pop((service, account), None) is not None


class _FakeExecute:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def execute(self) -> dict[str, Any]:
        return self._payload


class _FakeGmailAPIService:
    """Mock Gmail v1 service strictly implementing read-only labels/messages endpoints."""

    def __init__(self) -> None:
        self.last_list_kwargs: dict[str, Any] = {}
        self.messages: dict[str, dict[str, Any]] = {
            "msg_alpha_001": {
                "id": "msg_alpha_001",
                "threadId": "thr_001",
                "labelIds": ["INBOX", "IMPORTANT"],
                "snippet": "Your winter internship evaluation is scheduled for Monday at 4 PM.",
                "payload": {
                    "mimeType": "multipart/alternative",
                    "headers": [
                        {"name": "From", "value": "mentor@university.edu"},
                        {"name": "To", "value": "student@example.com"},
                        {"name": "Subject", "value": "Winter Internship Final Review"},
                        {"name": "Date", "value": "Mon, 27 Dec 2026 10:15:00 +0530"},
                    ],
                    "parts": [
                        {
                            "mimeType": "text/plain",
                            "body": {
                                "data": _b64(
                                    "Hi,\nPlease bring your Sidekick demo on Monday at 4 PM.\n"
                                    "Include VRAM routing and Gmail read-only checks."
                                )
                            },
                        }
                    ],
                },
            },
            "msg_beta_002": {
                "id": "msg_beta_002",
                "threadId": "thr_002",
                "labelIds": ["INBOX"],
                "snippet": "Build #42 passed cleanly on main.",
                "payload": {
                    "mimeType": "text/html",
                    "headers": [
                        {"name": "From", "value": "ci@github.com"},
                        {"name": "Subject", "value": "CI Build Passed"},
                        {"name": "Date", "value": "Sun, 26 Dec 2026 18:00:00 +0000"},
                    ],
                    "body": {
                        "data": _b64("<html><body><p>All <b>85</b> checks passed.</p></body></html>")
                    },
                },
            },
        }

    def users(self):
        parent = self

        class _Labels:
            def list(self, userId: str = "me"):
                assert userId == "me"
                return _FakeExecute(
                    {
                        "labels": [
                            {"id": "INBOX", "name": "INBOX"},
                            {"id": "SENT", "name": "SENT"},
                            {"id": "IMPORTANT", "name": "IMPORTANT"},
                        ]
                    }
                )

        class _Messages:
            def list(self, **kwargs):
                parent.last_list_kwargs = dict(kwargs)
                q = str(kwargs.get("q") or "").lower()
                items = []
                for mid, msg in parent.messages.items():
                    blob = json.dumps(msg).lower()
                    if not q or q in blob:
                        items.append({"id": mid, "threadId": msg["threadId"]})
                return _FakeExecute({"messages": items[: int(kwargs.get("maxResults", 10))]})

            def get(self, userId: str = "me", id: str = "", format: str = "metadata", metadataHeaders=None):
                assert userId == "me"
                msg = parent.messages[id]
                if format == "metadata":
                    return _FakeExecute(
                        {
                            "id": msg["id"],
                            "threadId": msg["threadId"],
                            "labelIds": msg["labelIds"],
                            "snippet": msg["snippet"],
                            "payload": {"headers": msg["payload"]["headers"]},
                        }
                    )
                return _FakeExecute(msg)

        class _Users:
            def labels(self):
                return _Labels()

            def messages(self):
                return _Messages()

        return _Users()


class _FakeEmailSummarizerRouter(BaseModelRouter):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def infer(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            text="1) Internship final review is Monday at 4 PM.\n2) Action: Demo VRAM routing and Gmail read-only checks.",
            model_used="qwen3:4b",
            is_local=True,
            routing_reason="local_ollama",
        )


def _write_desktop_creds(path: Path, *, kind: str = "installed") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        kind: {
            "client_id": "458083176159-testclient.apps.googleusercontent.com",
            "project_id": "sidekick-test-proj",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_secret": "GOCSPX-fake_test_client_secret_value",
            "redirect_uris": ["http://localhost"],
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_gmail_oauth_validation_token_refresh_disconnect_and_readonly_safety(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing" / "credentials.json"
    vault = _MemoryVault()
    svc_missing = GmailService(credentials_path=str(missing_path), token_vault=vault)

    # Missing credentials.json raises clear error
    with pytest.raises(GmailCredentialsError):
        svc_missing.connect()

    # Non-desktop ("web") credentials JSON rejected cleanly
    web_path = _write_desktop_creds(tmp_path / "web" / "credentials.json", kind="web")
    svc_web = GmailService(credentials_path=str(web_path), token_vault=vault)
    with pytest.raises(GmailCredentialsError, match="installed"):
        svc_web.connect()

    # Non-readonly scope rejected strictly by GmailService & GmailConfig
    with pytest.raises(GmailServiceError):
        GmailService(
            credentials_path=str(missing_path),
            scopes=["https://www.googleapis.com/auth/gmail.send"],
            token_vault=vault,
        )

    # Valid Desktop OAuth connect -> stores refresh token in vault without leaking secrets
    creds_path = _write_desktop_creds(tmp_path / "secrets" / "credentials.json")
    captured_scopes: list[list[str]] = []
    fake_api = _FakeGmailAPIService()

    def _fake_flow(_p: Path, scopes: list[str]):
        captured_scopes.append(list(scopes))
        return SimpleNamespace(
            token="ya29.fake_initial_access_token_xyz123",
            refresh_token="1//0g_fake_refresh_token_secret_abc999",
            token_uri="https://oauth2.googleapis.com/token",
            scopes=list(scopes),
            expiry=datetime.now(timezone.utc) + timedelta(minutes=30),
        )

    refreshed_calls = {"count": 0}

    def _fake_refresh(creds: Any) -> None:
        refreshed_calls["count"] += 1
        creds.token = "ya29.fake_refreshed_access_token_new789"
        creds.expiry = datetime.now(timezone.utc) + timedelta(hours=1)
        creds.expired = False
        creds.valid = True

    svc = GmailService(
        credentials_path=str(creds_path),
        token_vault=vault,
        oauth_flow_runner=_fake_flow,
        credentials_refresher=_fake_refresh,
        service_builder=lambda _c: fake_api,
    )

    st = svc.connect()
    assert st.connected is True
    assert st.has_refresh_token is True
    assert captured_scopes == [[GMAIL_READONLY_SCOPE]]
    stored_raw = vault.load("Sidekick.Gmail", "oauth_token_readonly")
    assert stored_raw is not None
    # client_secret must NEVER be duplicated into the token store
    assert "GOCSPX-fake_test_client_secret_value" not in stored_raw
    assert "1//0g_fake_refresh_token_secret_abc999" in stored_raw

    # Test Connection verifies labels cleanly
    t1 = svc.test_connection()
    assert t1["ok"] is True
    assert t1["label_count"] == 3
    assert "INBOX" in t1["labels"]
    assert t1["token_refreshed"] is False

    # Force expiry in stored vault -> next call auto-refreshes token via refresh_token!
    rec = json.loads(stored_raw)
    rec["expiry"] = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    vault.save("Sidekick.Gmail", "oauth_token_readonly", json.dumps(rec))

    t2 = svc.test_connection()
    assert t2["ok"] is True
    assert t2["token_refreshed"] is True
    assert refreshed_calls["count"] == 1
    updated_raw = vault.load("Sidekick.Gmail", "oauth_token_readonly") or ""
    assert "ya29.fake_refreshed_access_token_new789" in updated_raw

    # List, Search, Read (plain + HTML)
    emails, _ = svc.list_recent_emails(max_results=5)
    assert len(emails) == 2
    assert emails[0].sender == "mentor@university.edu"
    assert emails[0].subject == "Winter Internship Final Review"

    hits, _ = svc.search_emails("github")
    assert len(hits) == 1 and hits[0].message_id == "msg_beta_002"

    d_plain, _ = svc.read_email("msg_alpha_001")
    assert "Sidekick demo on Monday" in d_plain.body_text
    d_html, _ = svc.read_email("msg_beta_002")
    assert "All 85 checks passed." in d_html.body_text

    # No write/send/delete methods exist anywhere on GmailService
    for forbidden in ("send_email", "delete_email", "modify_email", "trash_email"):
        assert not hasattr(svc, forbidden)

    # Disconnect removes token cleanly from vault
    assert svc.disconnect() is True
    assert svc.has_stored_token() is False
    with pytest.raises(GmailNotConnectedError):
        svc.test_connection()


def test_windows_credential_manager_real_vault_roundtrip_and_gitignore_security() -> None:
    # 1. Real Windows Credential Manager DPAPI test under isolated test service key
    real_vault = WindowsCredentialVault()
    svc_name = "Sidekick.Gmail.UnitTest"
    acct_name = "pytest_roundtrip"
    try:
        real_vault.save(svc_name, acct_name, '{"refresh_token":"1//dummy_unit"}')
        assert real_vault.load(svc_name, acct_name) == '{"refresh_token":"1//dummy_unit"}'
        assert real_vault.delete(svc_name, acct_name) is True
        assert real_vault.load(svc_name, acct_name) is None
    finally:
        real_vault.delete(svc_name, acct_name)

    # 2. Redactor scrubs OAuth access tokens, refresh tokens, and client secrets
    red = SecretRedactor()
    sample = (
        "ya29.a0AcM612SecretAccessTokenValue123456 "
        "1//0gSecretRefreshTokenABC123456 "
        "GOCSPX-SecretClientSecretXYZ"
    )
    res = red.redact(sample)
    assert res.redactions_applied == 3
    assert "ya29." not in res.redacted_text
    assert "1//" not in res.redacted_text
    assert "GOCSPX-" not in res.redacted_text

    # 3. .gitignore protects credentials and secrets
    gi = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("secrets/", "credentials/", "credentials.json", "client_secret*.json", "token.json", ".env"):
        assert pattern in gi


def test_gmail_agent_coordinator_summarization_and_secret_free_audit(tmp_path: Path) -> None:
    creds_path = _write_desktop_creds(tmp_path / "secrets" / "credentials.json")
    vault = _MemoryVault()
    fake_api = _FakeGmailAPIService()
    router = _FakeEmailSummarizerRouter()

    secret_token = "1//0g_secret_must_never_leak_into_logs_9876"
    svc = GmailService(
        credentials_path=str(creds_path),
        token_vault=vault,
        oauth_flow_runner=lambda _p, sc: SimpleNamespace(
            token="ya29.fake_access_token_never_log_12345",
            refresh_token=secret_token,
            token_uri="https://oauth2.googleapis.com/token",
            scopes=list(sc),
            expiry=datetime.now(timezone.utc) + timedelta(hours=1),
        ),
        service_builder=lambda _c: fake_api,
    )
    audit = AuditLogger(tmp_path / "actions.jsonl")
    reg = PluginRegistry({"agents": {"gmail": True}})
    agent = GmailAgent(audit, gmail_service=svc, model_router=router)
    assert reg.register_agent(agent) is True
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), model_router=router)

    # Connect via natural language
    r_conn = coord.handle(AgentEvent(trigger="chat", text="connect gmail"))
    assert r_conn.ok is True
    assert r_conn.metadata["gmail_connected"] is True

    # Test Connection via slash command
    r_test = coord.handle(AgentEvent(trigger="chat", text="/gmail test"))
    assert r_test.ok is True
    assert "3" in r_test.message and "INBOX" in r_test.message

    # List recent emails via natural language
    r_list = coord.handle(AgentEvent(trigger="chat", text="list recent emails"))
    assert r_list.ok is True
    assert len(r_list.metadata["gmail_messages"]) == 2
    assert r_list.metadata["gmail_messages"][0]["sender"] == "mentor@university.edu"

    # Search emails -> #1 in current displayed list is CI Build Passed
    r_search = coord.handle(AgentEvent(trigger="chat", text="search emails for github"))
    assert r_search.ok is True
    assert len(r_search.metadata["gmail_messages"]) == 1

    r_read_search = coord.handle(AgentEvent(trigger="chat", text="/gmail read 1"))
    assert r_read_search.ok is True
    assert r_read_search.metadata["gmail_message"]["subject"] == "CI Build Passed"

    # Read specific message ID cleanly
    r_read = coord.handle(AgentEvent(trigger="chat", text="read email msg_alpha_001"))
    assert r_read.ok is True
    assert r_read.metadata["gmail_message"]["subject"] == "Winter Internship Final Review"

    # Summarize via existing ModelRouter (task_type="digest")
    r_sum = coord.handle(AgentEvent(trigger="chat", text="summarize my recent emails"))
    assert r_sum.ok is True
    assert r_sum.model_used == "qwen3:4b"
    assert router.requests[-1].task_type == "digest"
    assert "Monday at 4 PM" in r_sum.message

    # Safety boundary preserved: sending/deleting emails remains blocked!
    r_send = coord.handle(AgentEvent(trigger="chat", text="send email to boss saying hi"))
    assert r_send.ok is False

    # Disconnect cleanly
    r_disc = coord.handle(AgentEvent(trigger="chat", text="disconnect gmail"))
    assert r_disc.ok is True
    assert r_disc.metadata["gmail_connected"] is False

    # Verify audit log contains ZERO credentials or OAuth tokens
    audit_text = (tmp_path / "actions.jsonl").read_text(encoding="utf-8")
    assert secret_token not in audit_text
    assert "ya29." not in audit_text
    assert "GOCSPX-" not in audit_text


def test_gmail_ui_buttons_cards_and_build_application_wiring(tmp_path: Path) -> None:
    app = _qapp()
    creds_path = _write_desktop_creds(tmp_path / "secrets" / "credentials.json")
    vault = _MemoryVault()
    fake_api = _FakeGmailAPIService()

    svc = GmailService(
        credentials_path=str(creds_path),
        token_vault=vault,
        oauth_flow_runner=lambda _p, sc: SimpleNamespace(
            token="ya29.ui_test_access_token_abcdef",
            refresh_token="1//0g_ui_test_refresh_token_abcdef",
            token_uri="https://oauth2.googleapis.com/token",
            scopes=list(sc),
            expiry=datetime.now(timezone.utc) + timedelta(hours=1),
        ),
        service_builder=lambda _c: fake_api,
    )
    audit = AuditLogger(tmp_path / "ui_actions.jsonl")
    bus = EventBus()
    reg = PluginRegistry({"agents": {"gmail": True}})
    reg.register_agent(GmailAgent(audit, gmail_service=svc, model_router=_FakeEmailSummarizerRouter()))
    coord = RuleCoordinator(reg, audit, default_root=str(tmp_path), event_bus=bus)

    shell = SidekickShell(
        coordinator=coord,
        ui_cfg={"drawer_width": 760, "drawer_height": 620, "default_mode": "auto"},
        on_quit_callback=lambda: None,
        event_bus=bus,
    )
    shell.toggle_drawer()
    app.processEvents()

    # Connect Gmail & Test Connection buttons visible on UI strip
    assert shell.drawer._gmail_bar.isVisible() is True
    assert shell.drawer._gmail_connect_btn.text() == "Connect Gmail"
    assert shell.drawer._gmail_test_btn.text() == "Test Connection"

    # Clicking Connect Gmail & Test Connection routes expected commands cleanly
    sent: list[str] = []
    orig_submit = shell.drawer.submit_text
    shell.drawer.submit_text = lambda txt, trigger="chat": sent.append(txt)  # type: ignore[method-assign]
    shell.drawer._gmail_connect_btn.click()
    shell.drawer._gmail_test_btn.click()
    shell.drawer._gmail_inbox_btn.click()
    shell.drawer._gmail_disconnect_btn.click()
    assert sent == ["/gmail connect", "/gmail test", "/gmail list", "/gmail disconnect"]
    shell.drawer.submit_text = orig_submit  # type: ignore[method-assign]

    # Updating response metadata flips button state cleanly (Connect hidden -> Disconnect visible)
    shell.drawer._on_response(
        coord.handle(AgentEvent(trigger="chat", text="/gmail connect"))
    )
    assert shell.drawer._gmail_connect_btn.isHidden() is True
    assert shell.drawer._gmail_disconnect_btn.isHidden() is False
    assert "Connected" in shell.drawer._gmail_status_lbl.text()

    # Email List & Detail cards emit Read / Summarize actions
    list_card = GmailEmailListCard(
        [
            {
                "message_id": "msg_alpha_001",
                "sender": "mentor@university.edu",
                "subject": "Winter Internship Final Review",
                "date": "Mon, 27 Dec 2026",
                "snippet": "Demo at 4 PM.",
            }
        ]
    )
    reads: list[str] = []
    sums: list[str] = []
    sum_all: list[bool] = []
    list_card.read_requested.connect(reads.append)
    list_card.summarize_requested.connect(sums.append)
    list_card.summarize_all_requested.connect(lambda: sum_all.append(True))
    btns = list_card.findChildren(type(shell.drawer._gmail_connect_btn))
    btns[0].click()
    btns[1].click()
    btns[2].click()
    assert reads == ["msg_alpha_001"]
    assert sums == ["msg_alpha_001"]
    assert sum_all == [True]

    detail_card = GmailEmailDetailCard(
        {
            "message_id": "msg_alpha_001",
            "sender": "mentor@university.edu",
            "subject": "Winter Internship Final Review",
            "date": "Mon, 27 Dec 2026",
            "body_text": "Full body here.",
        }
    )
    d_sums: list[str] = []
    detail_card.summarize_requested.connect(d_sums.append)
    detail_card._sum_btn.click()
    assert d_sums == ["msg_alpha_001"]

    # Production config builds gmail agent cleanly and supports secrets\credentials.json + credentials\client_secret*.json fallback
    prod_cfg = load_config(DEFAULT_CONFIG_PATH)
    assert prod_cfg.gmail.credentials_path == "%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json"
    assert prod_cfg.gmail.fallback_credentials_dir == "%LOCALAPPDATA%\\Sidekick\\credentials"
    assert prod_cfg.gmail.scopes == [GMAIL_READONLY_SCOPE]

    # Verify fallback credentials directory finds client_secret_*.json when primary secrets/credentials.json is absent
    fb_dir = tmp_path / "fallback_creds"
    fb_file = _write_desktop_creds(fb_dir / "client_secret_demo.apps.googleusercontent.com.json")
    svc_fb = GmailService(
        credentials_path=str(tmp_path / "nonexistent" / "credentials.json"),
        fallback_credentials_dir=str(fb_dir),
        token_vault=vault,
    )
    assert svc_fb.resolve_credentials_path() == fb_file
    assert svc_fb.get_status().credentials_present is True

    cfg_test = SidekickConfig(
        allowed_roots=[str(tmp_path)],
        audit_log_path=str(tmp_path / "b.jsonl"),
        part2_orchestrator={"enabled": False},
        part3_visual={"visual_kb_dir": str(tmp_path / "vkb")},
        part4_voice_afk={"webhook_enabled": False, "notifications_store_path": str(tmp_path / "n.jsonl")},
        enabled_plugins={"agents": {"workspace": True, "gmail": True}},
    )
    reg_app, _c_app, _p_app, _a_app = build_application(cfg_test)
    assert reg_app.get_agent("gmail") is not None

    shell.drawer.shutdown()
    shell.hide_drawer()
    shell.pill.close()
    app.processEvents()
