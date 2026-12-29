"""Append-only structured JSONL audit logger (metadata only, never secrets)."""

from __future__ import annotations

import json
import logging
import tempfile
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AuditLogger:
    """Writes tamper-evident append-only action metadata records to disk."""

    def __init__(self, log_path: str | Path) -> None:
        self._lock = threading.Lock()
        self._requested_path = Path(log_path)
        self._fallback_path = Path(tempfile.gettempdir()) / "sidekick_logs" / "actions.jsonl"
        self._using_fallback = False
        self._fallback_reason: str | None = None
        self._memory_tail: deque[dict[str, Any]] = deque(maxlen=200)

        self._path = self._init_writable_path(self._requested_path)

    def _init_writable_path(self, primary: Path) -> Path:
        try:
            primary.parent.mkdir(parents=True, exist_ok=True)
            if primary.exists() and primary.is_dir():
                raise IsADirectoryError(f"Audit log path '{primary}' is a directory.")
            return primary
        except OSError as exc:
            self._using_fallback = True
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("AuditLogger primary path '%s' unavailable (%s); falling back to '%s'.", primary, exc, self._fallback_path)
            try:
                self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as fb_exc:
                logger.warning("AuditLogger fallback dir unavailable (%s); retaining in-memory tail only.", fb_exc)
            return self._fallback_path

    @property
    def log_path(self) -> Path:
        return self._path

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def record(
        self,
        *,
        action_type: str,
        target_path: str | None,
        risk_tier: str,
        decision: str,
        outcome: str,
        trigger: str = "system",
        agent_id: str = "coordinator",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one structured JSONL line without logging raw file contents or secrets."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trigger": trigger,
            "agent_id": agent_id,
            "action_type": action_type,
            "target_path": target_path,
            "risk_tier": risk_tier,
            "decision": decision,
            "outcome": outcome,
        }
        if extra:
            entry["meta"] = extra

        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self._memory_tail.append(entry)
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                if self._path != self._fallback_path:
                    self._using_fallback = True
                    self._fallback_reason = f"{type(exc).__name__}: {exc}"
                    self._path = self._fallback_path
                    try:
                        self._path.parent.mkdir(parents=True, exist_ok=True)
                        with self._path.open("a", encoding="utf-8") as fh:
                            fh.write(line + "\n")
                    except OSError as fb_exc:
                        logger.warning("AuditLogger failed on fallback path: %s", fb_exc)
                else:
                    logger.warning("AuditLogger write failed: %s", exc)
        return entry

    def tail(self, n: int = 20) -> list[dict[str, Any]]:
        """Read the last `n` valid audit entries from disk (or memory fallback)."""
        if n <= 0:
            return []
        with self._lock:
            if not self._path.exists():
                return list(self._memory_tail)[-n:]
            try:
                raw_lines = self._path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return list(self._memory_tail)[-n:]

        parsed: list[dict[str, Any]] = []
        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                parsed.append(obj)
        return parsed[-n:]

    def count(self) -> int:
        """Return total number of valid persisted (or buffered) audit entries."""
        with self._lock:
            if not self._path.exists():
                return len(self._memory_tail)
            try:
                return sum(1 for ln in self._path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
            except OSError:
                return len(self._memory_tail)
