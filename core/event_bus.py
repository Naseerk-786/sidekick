"""Thread-safe typed EventBus, frame ring buffer, and middleware pipeline."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from typing import Callable

from core.contracts import AgentEvent

logger = logging.getLogger(__name__)

EventHandler = Callable[[AgentEvent], None]
EventMiddleware = Callable[[AgentEvent], AgentEvent | None]
BusErrorHandler = Callable[[str, Exception, AgentEvent], None]


class FrameRingBuffer:
    """Thread-safe bounded ring buffer for recent screen-capture frames (Part 3 ready)."""

    def __init__(self, maxlen: int = 4) -> None:
        if maxlen < 1:
            raise ValueError("FrameRingBuffer maxlen must be >= 1.")
        self._lock = threading.RLock()
        self._frames: deque[str] = deque(maxlen=maxlen)

    @property
    def maxlen(self) -> int:
        return self._frames.maxlen or 4

    def push(self, frame_ref: str) -> None:
        """Append a frame path or token, evicting the oldest if at capacity."""
        if not frame_ref:
            return
        with self._lock:
            self._frames.append(frame_ref)

    def latest(self, count: int | None = None) -> list[str]:
        """Return up to `count` most recent frames in chronological order."""
        with self._lock:
            items = list(self._frames)
        if count is not None and count >= 0:
            return items[-count:] if count > 0 else []
        return items

    def clear(self) -> None:
        """Clear all buffered frames."""
        with self._lock:
            self._frames.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)


def make_frame_enricher(
    buffer: FrameRingBuffer,
    triggers: tuple[str, ...] = ("snap", "voice", "chat"),
) -> EventMiddleware:
    """Create EventBus middleware attaching buffered frames when capture is active."""

    def _enrich(event: AgentEvent) -> AgentEvent:
        if event.trigger not in triggers:
            return event
        should_attach = (
            event.trigger == "snap"
            or bool(event.metadata.get("eye_enabled"))
            or bool(event.metadata.get("attach_frames"))
        )
        if not should_attach:
            return event

        buffered = buffer.latest()
        if not buffered:
            return event

        merged = list(event.frames)
        for frame in buffered:
            if frame not in merged:
                merged.append(frame)
        event.frames = merged
        return event

    return _enrich


class EventBus:
    """In-process pub/sub bus decoupling triggers, middleware, and consumers."""

    def __init__(
        self,
        history_size: int = 50,
        frame_buffer_size: int = 4,
        on_error: BusErrorHandler | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)
        self._middlewares: list[EventMiddleware] = []
        self._history: deque[AgentEvent] = deque(maxlen=max(1, history_size))
        self._errors: deque[dict[str, str]] = deque(maxlen=50)
        self._on_error = on_error
        self.frame_buffer = FrameRingBuffer(maxlen=max(1, frame_buffer_size))

    def add_middleware(self, middleware: EventMiddleware) -> None:
        """Register a pre-dispatch middleware that can enrich or drop events."""
        with self._lock:
            if middleware not in self._middlewares:
                self._middlewares.append(middleware)

    def remove_middleware(self, middleware: EventMiddleware) -> None:
        """Remove a previously registered middleware."""
        with self._lock:
            if middleware in self._middlewares:
                self._middlewares.remove(middleware)

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        """Subscribe a handler to a trigger topic or '*' for all topics."""
        with self._lock:
            if handler not in self._subscribers[topic]:
                self._subscribers[topic].append(handler)

    def subscribe_many(self, topics: tuple[str, ...] | list[str], handler: EventHandler) -> None:
        """Subscribe one handler across multiple trigger topics."""
        for topic in topics:
            self.subscribe(topic, handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        """Remove a previously registered handler."""
        with self._lock:
            if handler in self._subscribers[topic]:
                self._subscribers[topic].remove(handler)

    def subscriber_count(self, topic: str | None = None) -> int:
        """Return count of active subscribers for one topic or across all topics."""
        with self._lock:
            if topic is not None:
                return len(self._subscribers.get(topic, ()))
            return sum(len(handlers) for handlers in self._subscribers.values())

    def recent_events(self, limit: int = 20) -> list[AgentEvent]:
        """Return recent published events for observability and debugging."""
        with self._lock:
            items = list(self._history)
        return items[-max(0, limit) :] if limit > 0 else []

    def recent_errors(self, limit: int = 20) -> list[dict[str, str]]:
        """Return recent middleware/subscriber error records."""
        with self._lock:
            items = list(self._errors)
        return items[-max(0, limit) :] if limit > 0 else []

    def clear(self) -> None:
        """Clear subscribers, middlewares, history, errors, and buffered frames."""
        with self._lock:
            self._subscribers.clear()
            self._middlewares.clear()
            self._history.clear()
            self._errors.clear()
            self.frame_buffer.clear()

    def _record_error(self, stage: str, exc: Exception, event: AgentEvent) -> None:
        logger.exception("EventBus error in %s for event %s", stage, event.event_id)
        with self._lock:
            self._errors.append(
                {
                    "stage": stage,
                    "event_id": event.event_id,
                    "trigger": event.trigger,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            cb = self._on_error
        if cb is not None:
            try:
                cb(stage, exc, event)
            except Exception:
                logger.exception("EventBus error handler raised")

    def publish(self, event: AgentEvent) -> AgentEvent | None:
        """Run middleware chain and notify matching subscribers with error isolation."""
        current: AgentEvent | None = event
        with self._lock:
            middlewares = list(self._middlewares)

        for mw in middlewares:
            if current is None:
                return None
            try:
                current = mw(current)
            except Exception as exc:
                self._record_error(f"middleware:{getattr(mw, '__name__', 'unknown')}", exc, current)
                continue

        if current is None:
            return None

        with self._lock:
            self._history.append(current)
            handlers = list(self._subscribers.get(current.trigger, []))
            if current.trigger != "*":
                handlers.extend(self._subscribers.get("*", []))

        for handler in handlers:
            try:
                handler(current)
            except Exception as exc:
                self._record_error(f"subscriber:{getattr(handler, '__name__', 'unknown')}", exc, current)
        return current
