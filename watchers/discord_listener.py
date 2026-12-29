"""Part 4 Optional official discord.py intake listener feeding AFKDigestAgent."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from agents.afk_digest import AFKDigestAgent
from core.contracts import AgentEvent, NotificationEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger
from orchestrator.providers import _load_dotenv_key

logger = logging.getLogger(__name__)


def normalize_discord_message(
    *,
    author_name: str,
    content: str,
    channel_name: str = "",
    guild_name: str = "",
    is_dm: bool = False,
    is_mention: bool = False,
    attachment_path: str | None = None,
) -> dict[str, Any]:
    """Normalize a Discord message payload into a NotificationEvent dict."""
    chan = "DM" if is_dm else (f"{guild_name}/#{channel_name}" if guild_name and channel_name else channel_name or "discord")
    severity = "warning" if (is_mention or is_dm) else "info"
    title = f"Mention from {author_name}" if is_mention else (f"DM from {author_name}" if is_dm else f"Message in #{channel_name or 'channel'}")
    return {
        "source": "discord",
        "title": title,
        "body": (content or "").strip() or "(attachment)",
        "sender": author_name,
        "channel": chan,
        "severity": severity,
        "image_path": attachment_path,
        "metadata": {
            "is_dm": is_dm,
            "is_mention": is_mention,
            "guild": guild_name,
        },
    }


class DiscordBotTrigger(BaseTrigger):
    """Official discord.py bot listener (lazy import, starts only when DISCORD_BOT_TOKEN is configured)."""

    trigger_id = "discord"

    def __init__(
        self,
        digest_agent: AFKDigestAgent,
        *,
        event_bus: EventBus | None = None,
        token: str | None = None,
        channel_ids: list[int] | None = None,
        attachments_dir: str | Path = "data/visual_kb/discord_snips",
        enabled: bool = False,
    ) -> None:
        self._digest_agent = digest_agent
        self._event_bus = event_bus
        self._token = token if token is not None else (
            os.environ.get("DISCORD_BOT_TOKEN") or _load_dotenv_key(("DISCORD_BOT_TOKEN",))
        )
        self._channel_ids = set(int(c) for c in (channel_ids or []))
        self._attachments_dir = Path(attachments_dir)
        self._enabled = bool(enabled)

        self._lock = threading.RLock()
        self._running = False
        self._loop: Any | None = None
        self._client: Any | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self._enabled and self._token and self._token.strip())

    @property
    def is_running(self) -> bool:
        return self._running

    def ingest_normalized(self, payload: dict[str, Any]) -> NotificationEvent:
        """Ingest a normalized Discord payload and publish a lightweight badge event."""
        scored = self._digest_agent.ingest_notification(payload)
        if self._event_bus is not None:
            self._event_bus.publish(
                AgentEvent(
                    trigger="system",
                    text=f"Discord alert from {scored.sender}: {scored.title}",
                    metadata={
                        "notification_received": True,
                        "notification_id": scored.notification_id,
                        "unread_notifications": self._digest_agent.pending_count(),
                    },
                )
            )
        return scored

    def start(self) -> None:
        if not self.is_configured:
            return
        with self._lock:
            if self._running:
                return
            try:
                import asyncio
                import discord
            except ImportError as exc:
                logger.warning("discord.py not available (%s); DiscordBotTrigger disabled.", exc)
                return

            self._running = True

            def _run_bot() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                intents = discord.Intents.default()
                intents.message_content = True
                client = discord.Client(intents=intents)
                self._client = client

                @client.event
                async def on_message(message: Any) -> None:
                    if getattr(message.author, "bot", False):
                        return
                    if self._channel_ids and getattr(message.channel, "id", None) not in self._channel_ids:
                        return
                    is_dm = getattr(message, "guild", None) is None
                    is_mention = bool(client.user and client.user in getattr(message, "mentions", []))
                    saved_img: str | None = None
                    for att in getattr(message, "attachments", [])[:1]:
                        fname = str(getattr(att, "filename", "")).lower()
                        if fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
                            try:
                                self._attachments_dir.mkdir(parents=True, exist_ok=True)
                                dst = self._attachments_dir / f"discord_{getattr(message, 'id', 'msg')}_{Path(fname).name}"
                                await att.save(dst)
                                saved_img = str(dst)
                            except Exception:
                                pass
                    payload = normalize_discord_message(
                        author_name=str(getattr(message.author, "display_name", message.author)),
                        content=str(getattr(message, "content", "")),
                        channel_name=str(getattr(message.channel, "name", "")),
                        guild_name=str(getattr(message.guild, "name", "")) if not is_dm else "",
                        is_dm=is_dm,
                        is_mention=is_mention,
                        attachment_path=saved_img,
                    )
                    self.ingest_normalized(payload)

                try:
                    loop.run_until_complete(client.start(self._token))
                except Exception as exc:
                    logger.warning("DiscordBotTrigger stopped: %s", exc)
                finally:
                    self._running = False
                    try:
                        loop.close()
                    except Exception:
                        pass

            self._thread = threading.Thread(target=_run_bot, name="SidekickDiscordBot", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            client = self._client
            loop = self._loop
            t = self._thread
            self._client = None
            self._loop = None
            self._thread = None
            if client is not None and loop is not None and not loop.is_closed():
                try:
                    import asyncio

                    asyncio.run_coroutine_threadsafe(client.close(), loop)
                except Exception:
                    pass
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
