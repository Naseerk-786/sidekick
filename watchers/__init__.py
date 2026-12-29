"""Part 3 & Part 4 watchers: Screen, .ipynb, Clipboard, Voice PTT, Idle AFK, Webhook & Discord."""

from watchers.clipboard_watcher import ClipboardSnipWatcher
from watchers.discord_listener import DiscordBotTrigger, normalize_discord_message
from watchers.idle_watcher import IdleAFKWatcher, get_system_idle_seconds
from watchers.ipynb_reader import IpynbReader, NotebookCellContext, NotebookContext
from watchers.notification_server import NotificationWebhookServer, create_notification_app
from watchers.screen_watcher import CaptureResult, ScreenWatcher, WindowInfo
from watchers.voice_ptt import VoicePTTWatcher, VoiceTranscriptResult

__all__ = [
    "CaptureResult",
    "ClipboardSnipWatcher",
    "DiscordBotTrigger",
    "IdleAFKWatcher",
    "IpynbReader",
    "NotebookCellContext",
    "NotebookContext",
    "NotificationWebhookServer",
    "ScreenWatcher",
    "VoicePTTWatcher",
    "VoiceTranscriptResult",
    "WindowInfo",
    "create_notification_app",
    "get_system_idle_seconds",
    "normalize_discord_message",
]
