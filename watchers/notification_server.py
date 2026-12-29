"""Part 4 Localhost-only FastAPI POST /api/notifications webhook server for script & external alerts."""

from __future__ import annotations

import logging
import threading
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.afk_digest import AFKDigestAgent
from core.contracts import AgentEvent, NotificationEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger

logger = logging.getLogger(__name__)


class NotificationIn(BaseModel):
    """Inbound JSON schema accepted by POST /api/notifications."""

    source: str = Field(default="script", max_length=64)
    title: str = Field(default="", max_length=200)
    body: str = Field(default="", max_length=2000)
    sender: str = Field(default="", max_length=120)
    channel: str = Field(default="", max_length=120)
    severity: Literal["info", "success", "warning", "error", "critical"] = "info"
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_notification_app(
    digest_agent: AFKDigestAgent,
    *,
    event_bus: EventBus | None = None,
    auth_token: str | None = None,
) -> Any:
    """Create the FastAPI app lazily so startup RSS stays minimal until webhook activates."""
    from fastapi import FastAPI, Header, HTTPException

    app = FastAPI(title="Sidekick Local Notification Webhook", version="1.0.0")

    def _check_token(x_sidekick_token: str | None) -> None:
        if auth_token and x_sidekick_token != auth_token:
            raise HTTPException(status_code=401, detail="Invalid X-Sidekick-Token header.")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Sidekick",
            "pending_notifications": digest_agent.pending_count(),
        }

    @app.get("/api/notifications")
    def list_notifications(
        include_acknowledged: bool = False,
        x_sidekick_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_sidekick_token)
        items = digest_agent.list_notifications(include_acknowledged=include_acknowledged)
        return {
            "count": len(items),
            "pending_count": digest_agent.pending_count(),
            "notifications": [n.model_dump() for n in items],
        }

    @app.post("/api/notifications")
    def post_notification(
        payload: NotificationIn,
        x_sidekick_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_sidekick_token)
        if not payload.title.strip() and not payload.body.strip():
            raise HTTPException(status_code=422, detail="Either 'title' or 'body' must be provided.")

        scored: NotificationEvent = digest_agent.ingest_notification(payload.model_dump())
        pending = digest_agent.pending_count()

        if event_bus is not None:
            event_bus.publish(
                AgentEvent(
                    trigger="system",
                    text=f"Notification received from {scored.source}: {scored.title or scored.body[:80]}",
                    metadata={
                        "notification_received": True,
                        "notification_id": scored.notification_id,
                        "priority": scored.priority,
                        "unread_notifications": pending,
                    },
                )
            )

        return {
            "ok": True,
            "notification_id": scored.notification_id,
            "priority": scored.priority,
            "urgency_score": scored.urgency_score,
            "pending_notifications": pending,
        }

    @app.post("/api/notifications/clear")
    def clear_notifications(
        x_sidekick_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_sidekick_token)
        cleared = digest_agent.acknowledge_all()
        return {"ok": True, "cleared": cleared, "pending_notifications": 0}

    return app


class NotificationWebhookServer(BaseTrigger):
    """Localhost-bound (127.0.0.1) FastAPI + Uvicorn server implementing BaseTrigger."""

    trigger_id = "webhook_server"

    def __init__(
        self,
        digest_agent: AFKDigestAgent,
        *,
        event_bus: EventBus | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
    ) -> None:
        # Enforce strictly local loopback binding for desktop security.
        self._host = "127.0.0.1" if host not in {"127.0.0.1", "localhost", "::1"} else host
        self._port = int(port)
        self._digest_agent = digest_agent
        self._event_bus = event_bus
        self._auth_token = auth_token

        self._lock = threading.RLock()
        self._server: Any | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._last_error: str | None = None

    @property
    def endpoint_url(self) -> str:
        return f"http://{self._host}:{self._port}/api/notifications"

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def build_app(self) -> Any:
        return create_notification_app(
            self._digest_agent,
            event_bus=self._event_bus,
            auth_token=self._auth_token,
        )

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            try:
                import uvicorn
            except ImportError as exc:
                self._last_error = f"uvicorn not installed: {exc}"
                logger.warning("NotificationWebhookServer skipped: %s", self._last_error)
                return

            app = self.build_app()
            config = uvicorn.Config(
                app,
                host=self._host,
                port=self._port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            self._server = server
            self._running = True
            self._last_error = None

            def _serve() -> None:
                try:
                    server.run()
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.warning("NotificationWebhookServer error on %s:%s: %s", self._host, self._port, exc)
                finally:
                    self._running = False

            self._thread = threading.Thread(target=_serve, name="SidekickWebhookServer", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            srv = self._server
            self._server = None
            t = self._thread
            self._thread = None
            self._running = False
            if srv is not None:
                srv.should_exit = True
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
