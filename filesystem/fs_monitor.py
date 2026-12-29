"""Real-time directory monitoring (watchdog) and scheduled backups (APScheduler), guarded by FileAccessPolicy."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from core.contracts import AgentEvent
from core.event_bus import EventBus
from filesystem.fs_core import FileSystemCore, FileSystemError
from filesystem.fs_docs_media import FileDocsMediaService


class _SidekickWatchHandler(FileSystemEventHandler):
    """Forwards non-blocked filesystem change events to monitor history and Sidekick EventBus."""

    def __init__(self, monitor: FileMonitorService, root_dir: str) -> None:
        super().__init__()
        self._monitor = monitor
        self._root_dir = root_dir

    def on_any_event(self, event: FileSystemEvent) -> None:
        src = str(getattr(event, "src_path", "") or "")
        if not src or self._monitor._policy.is_path_blocked(src):
            return
        etype = str(getattr(event, "event_type", "modified"))
        dst = str(getattr(event, "dest_path", "") or "")
        self._monitor._record_change(
            {
                "event_type": etype,
                "src_path": src,
                "dest_path": dst,
                "is_directory": bool(getattr(event, "is_directory", False)),
                "watched_root": self._root_dir,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )


class FileMonitorService:
    """Lazy-started watchdog directory monitor and APScheduler recurring backup scheduler."""

    def __init__(
        self,
        core: FileSystemCore,
        docs_media: FileDocsMediaService,
        *,
        event_bus: EventBus | None = None,
    ) -> None:
        self._core = core
        self._policy = core.policy
        self._docs = docs_media
        self._event_bus = event_bus
        self._lock = threading.Lock()
        self._observer: Observer | None = None
        self._watches: dict[str, Any] = {}
        self._recent_events: list[dict[str, Any]] = []
        self._scheduler: Any = None
        self._scheduled_jobs: dict[str, dict[str, Any]] = {}

    def _record_change(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._recent_events.insert(0, rec)
            self._recent_events = self._recent_events[:100]
        if self._event_bus is not None and rec["event_type"] in {"created", "deleted", "moved"}:
            try:
                self._event_bus.publish(
                    AgentEvent(
                        trigger="system",
                        text=f"[FileWatch:{rec['event_type']}] {rec['src_path']}",
                        metadata={"fs_watch_event": rec},
                    )
                )
            except Exception:
                pass

    def start_watch(self, raw_dir: str, *, recursive: bool = True) -> dict[str, Any]:
        """Start monitoring an authorized directory with watchdog (refuses Level 3 paths)."""
        target, _ = self._core._require("watch_start", self._core.resolve_path(raw_dir))
        if not target.is_dir():
            raise FileSystemError(f"Directory not found: `{target}`.")
        key = str(target).lower()
        with self._lock:
            if key in self._watches:
                return {"ok": True, "watching": str(target), "already_active": True}
            if self._observer is None:
                obs = Observer()
                obs.daemon = True
                obs.start()
                self._observer = obs
            handler = _SidekickWatchHandler(self, str(target))
            handle = self._observer.schedule(handler, str(target), recursive=recursive)
            self._watches[key] = {"path": str(target), "handle": handle, "recursive": recursive}
        return {"ok": True, "watching": str(target), "recursive": recursive, "already_active": False}

    def stop_watch(self, raw_dir: str | None = None) -> dict[str, Any]:
        """Stop monitoring one directory or all active watches."""
        stopped: list[str] = []
        with self._lock:
            if raw_dir:
                key = str(Path(self._core.resolve_path(raw_dir))).lower()
                item = self._watches.pop(key, None)
                if item and self._observer is not None:
                    try:
                        self._observer.unschedule(item["handle"])
                    except Exception:
                        pass
                    stopped.append(item["path"])
            else:
                for item in list(self._watches.values()):
                    if self._observer is not None:
                        try:
                            self._observer.unschedule(item["handle"])
                        except Exception:
                            pass
                    stopped.append(item["path"])
                self._watches.clear()
        return {"ok": True, "stopped": stopped}

    def schedule_backup(self, raw_source: str, *, interval_minutes: int = 60, compress: bool = True) -> dict[str, Any]:
        """Schedule a recurring verified backup via APScheduler (lazy-started)."""
        src, _ = self._core._require("schedule_backup", self._core.resolve_path(raw_source))
        if not src.exists():
            raise FileSystemError(f"Source not found: `{src}`.")
        mins = max(5, min(10080, int(interval_minutes)))
        job_id = f"backup:{str(src).lower()}"

        with self._lock:
            if self._scheduler is None:
                from apscheduler.schedulers.background import BackgroundScheduler

                sched = BackgroundScheduler(daemon=True)
                sched.start()
                self._scheduler = sched
            self._scheduler.add_job(
                func=lambda s=str(src), c=compress: self._docs.create_backup(s, compress=c, label="scheduled"),
                trigger="interval",
                minutes=mins,
                id=job_id,
                replace_existing=True,
            )
            self._scheduled_jobs[job_id] = {
                "job_id": job_id,
                "source": str(src),
                "interval_minutes": mins,
                "compress": compress,
            }
        return {"ok": True, "job_id": job_id, "source": str(src), "interval_minutes": mins}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "watched_dirs": [v["path"] for v in self._watches.values()],
                "scheduled_backups": list(self._scheduled_jobs.values()),
                "recent_events": list(self._recent_events[:20]),
            }

    def shutdown(self) -> None:
        with self._lock:
            if self._observer is not None:
                try:
                    self._observer.stop()
                    self._observer.join(timeout=1.5)
                except Exception:
                    pass
                self._observer = None
                self._watches.clear()
            if self._scheduler is not None:
                try:
                    self._scheduler.shutdown(wait=False)
                except Exception:
                    pass
                self._scheduler = None
                self._scheduled_jobs.clear()
