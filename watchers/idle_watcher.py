"""Part 4 AFK Idle Detector via pure ctypes Windows GetLastInputInfo (0 dependencies)."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime, timezone
from typing import Callable

from core.contracts import AgentEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger

logger = logging.getLogger(__name__)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


def get_system_idle_seconds() -> float:
    """Query elapsed seconds since last keyboard/mouse input via Win32 GetLastInputInfo."""
    if sys.platform != "win32":
        return 0.0
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0
        now_tick = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        last_tick = int(lii.dwTime) & 0xFFFFFFFF
        elapsed_ms = (now_tick - last_tick) & 0xFFFFFFFF
        return round(elapsed_ms / 1000.0, 2)
    except Exception:
        return 0.0


class IdleAFKWatcher(BaseTrigger):
    """Detects workstation AFK intervals and emits an AgentEvent(trigger='afk') on return."""

    trigger_id = "idle_afk"

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        afk_threshold_sec: float = 300.0,
        return_threshold_sec: float = 10.0,
        poll_interval_sec: float = 5.0,
        idle_fn: Callable[[], float] | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._afk_threshold_sec = max(5.0, float(afk_threshold_sec))
        self._return_threshold_sec = max(1.0, min(float(return_threshold_sec), self._afk_threshold_sec * 0.5))
        self._poll_interval_sec = max(0.5, float(poll_interval_sec))
        self._idle_fn = idle_fn or get_system_idle_seconds

        self._lock = threading.RLock()
        self._is_afk = False
        self._afk_started_mono: float = 0.0
        self._afk_started_iso: str = ""
        self._max_idle_seen: float = 0.0
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_afk(self) -> bool:
        return self._is_afk

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def afk_threshold_sec(self) -> float:
        return self._afk_threshold_sec

    def step(self) -> AgentEvent | None:
        """Advance AFK state machine by one poll tick (deterministic for unit tests)."""
        idle_sec = max(0.0, float(self._idle_fn()))
        now_mono = time.monotonic()

        with self._lock:
            if not self._is_afk:
                if idle_sec >= self._afk_threshold_sec:
                    self._is_afk = True
                    self._afk_started_mono = now_mono - idle_sec
                    self._afk_started_iso = datetime.now(timezone.utc).isoformat()
                    self._max_idle_seen = idle_sec
                return None

            # Currently marked AFK
            self._max_idle_seen = max(self._max_idle_seen, idle_sec)
            if idle_sec < self._return_threshold_sec:
                away_seconds = max(self._max_idle_seen, now_mono - self._afk_started_mono)
                afk_since = self._afk_started_iso
                self._is_afk = False
                self._afk_started_mono = 0.0
                self._afk_started_iso = ""
                self._max_idle_seen = 0.0

                event = AgentEvent(
                    trigger="afk",
                    text="User returned from AFK",
                    metadata={
                        "away_seconds": round(away_seconds, 1),
                        "afk_since": afk_since,
                        "idle_trigger": True,
                    },
                )
                if self._event_bus is not None:
                    self._event_bus.publish(event)
                return event
            return None

    def simulate_afk_return(self, away_seconds: float = 600.0) -> AgentEvent:
        """Emit a deterministic AFK return event on demand (for demos and tests)."""
        event = AgentEvent(
            trigger="afk",
            text="User returned from AFK",
            metadata={
                "away_seconds": round(max(1.0, float(away_seconds)), 1),
                "afk_since": datetime.now(timezone.utc).isoformat(),
                "simulated": True,
                "idle_trigger": True,
            },
        )
        if self._event_bus is not None:
            self._event_bus.publish(event)
        return event

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="SidekickIdleAFKWatcher", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step()
            except Exception as exc:
                logger.debug("IdleAFKWatcher poll error: %s", exc)
            self._stop_event.wait(self._poll_interval_sec)

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._stop_event.set()
            t = self._thread
            self._thread = None
            if t is not None and t.is_alive():
                t.join(timeout=1.0)
