"""Visual clipboard snip monitor capturing Win+Shift+S / copied images for Visual KB."""

from __future__ import annotations

import hashlib
import io
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.contracts import AgentEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger

logger = logging.getLogger(__name__)


class ClipboardSnipWatcher(BaseTrigger):
    """Captures image snips from Windows clipboard (deduplicated by SHA-256) and emits clipboard events."""

    trigger_id = "clipboard"

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        snip_dir: str | Path = "data/visual_kb/snips",
        poll_interval_sec: float = 1.5,
        max_saved_snips: int = 50,
        auto_poll: bool = False,
        grab_fn: Callable[[], Any] | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._snip_dir = Path(snip_dir)
        self._poll_interval_sec = max(0.4, poll_interval_sec)
        self._max_saved_snips = max(5, max_saved_snips)
        self._auto_poll = bool(auto_poll)
        self._grab_fn = grab_fn

        self._lock = threading.RLock()
        self._last_hash: str = ""
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def snip_dir(self) -> Path:
        return self._snip_dir

    @property
    def is_running(self) -> bool:
        return self._running

    def _grab_clipboard_image(self) -> Any | None:
        if self._grab_fn is not None:
            return self._grab_fn()
        try:
            from PIL import Image, ImageGrab

            item = ImageGrab.grabclipboard()
            if isinstance(item, Image.Image):
                return item
            if isinstance(item, list):
                for entry in item:
                    p = Path(str(entry))
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                        return Image.open(p)
        except Exception:
            return None
        return None

    def _prune_old_snips(self) -> None:
        try:
            if not self._snip_dir.is_dir():
                return
            files = sorted(
                [p for p in self._snip_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in files[self._max_saved_snips :]:
                try:
                    stale.unlink()
                except OSError:
                    continue
        except OSError:
            pass

    def poll_once(self, *, emit: bool = True) -> dict[str, Any] | None:
        """Check clipboard for a new image snip, persist PNG, and optionally emit AgentEvent."""
        img = self._grab_clipboard_image()
        if img is None:
            return None

        try:
            buf = io.BytesIO()
            rgb = img.convert("RGB") if hasattr(img, "convert") else img
            rgb.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            w, h = getattr(rgb, "size", (0, 0))
        except Exception as exc:
            logger.debug("Clipboard image conversion failed: %s", exc)
            return None

        if not raw_bytes:
            return None

        digest = hashlib.sha256(raw_bytes).hexdigest()
        with self._lock:
            if digest == self._last_hash:
                return None
            self._last_hash = digest

        self._snip_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = self._snip_dir / f"snip_{stamp}_{digest[:8]}.png"
        out_path.write_bytes(raw_bytes)
        self._prune_old_snips()

        info = {
            "snip_path": str(out_path),
            "image_hash": digest[:16],
            "width": int(w),
            "height": int(h),
        }
        if emit and self._event_bus is not None:
            self._event_bus.publish(
                AgentEvent(
                    trigger="clipboard",
                    text="Captured a visual clipboard snip.",
                    frames=[str(out_path)],
                    metadata=info,
                )
            )
        return info

    def start(self) -> None:
        """Start background clipboard polling ONLY when explicitly opted in via auto_poll=True."""
        if not self._auto_poll:
            return
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="SidekickClipboardWatcher", daemon=True
            )
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once(emit=True)
            except Exception as exc:
                logger.debug("Clipboard poll error: %s", exc)
            self._stop_event.wait(self._poll_interval_sec)

    def stop(self) -> None:
        """Stop background clipboard polling."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            t = self._thread
            self._thread = None
            if t is not None and t.is_alive():
                t.join(timeout=1.0)
