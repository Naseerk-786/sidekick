"""Persistent navigation history, bookmarks, frequent folders, file version snapshots, and undo journal."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class FileSystemState:
    """Manages directory navigation history, bookmarks, frequent locations, versions, and undo logs."""

    MAX_HISTORY = 60
    MAX_UNDO = 40
    MAX_VERSIONS = 80

    def __init__(self, state_path: Path, versions_dir: Path, default_cwd: str = "D:\\") -> None:
        self._state_path = Path(state_path)
        self._versions_dir = Path(versions_dir)
        self._default_cwd = default_cwd
        self._data: dict[str, Any] = {
            "cwd": default_cwd,
            "back_stack": [],
            "forward_stack": [],
            "recent_locations": [],
            "bookmarks": {},
            "visit_counts": {},
            "recently_closed": [],
            "undo_stack": [],
            "versions": [],
            "backup_history": [],
            "workflows": {},
        }
        self._load()

    def _load(self) -> None:
        if not self._state_path.is_file():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in self._data:
                    if key in raw and type(raw[key]) is type(self._data[key]):
                        self._data[key] = raw[key]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        except OSError:
            pass

    @property
    def cwd(self) -> str:
        return str(self._data.get("cwd") or self._default_cwd)

    def navigate_to(self, path_str: str) -> None:
        clean = str(Path(path_str))
        prev = self.cwd
        if prev and prev.lower() != clean.lower():
            back: list[str] = list(self._data["back_stack"])
            back.append(prev)
            self._data["back_stack"] = back[-self.MAX_HISTORY :]
            self._data["forward_stack"] = []
        self._data["cwd"] = clean
        self._record_visit(clean)
        self._save()

    def _record_visit(self, path_str: str) -> None:
        recents: list[str] = [p for p in self._data["recent_locations"] if p.lower() != path_str.lower()]
        recents.insert(0, path_str)
        self._data["recent_locations"] = recents[:25]
        counts: dict[str, int] = dict(self._data["visit_counts"])
        counts[path_str] = int(counts.get(path_str, 0)) + 1
        self._data["visit_counts"] = counts

    def go_back(self) -> str | None:
        back: list[str] = list(self._data["back_stack"])
        if not back:
            return None
        target = back.pop()
        fwd: list[str] = list(self._data["forward_stack"])
        fwd.append(self.cwd)
        self._data["back_stack"] = back
        self._data["forward_stack"] = fwd[-self.MAX_HISTORY :]
        self._data["cwd"] = target
        self._record_visit(target)
        self._save()
        return target

    def go_forward(self) -> str | None:
        fwd: list[str] = list(self._data["forward_stack"])
        if not fwd:
            return None
        target = fwd.pop()
        back: list[str] = list(self._data["back_stack"])
        back.append(self.cwd)
        self._data["forward_stack"] = fwd
        self._data["back_stack"] = back[-self.MAX_HISTORY :]
        self._data["cwd"] = target
        self._record_visit(target)
        self._save()
        return target

    def add_bookmark(self, name: str, path_str: str) -> None:
        key = name.strip().lower()
        if not key:
            return
        self._data["bookmarks"][key] = str(Path(path_str))
        self._save()

    def remove_bookmark(self, name: str) -> bool:
        key = name.strip().lower()
        if key in self._data["bookmarks"]:
            del self._data["bookmarks"][key]
            self._save()
            return True
        return False

    def get_bookmarks(self) -> dict[str, str]:
        return dict(self._data["bookmarks"])

    def get_recent_locations(self, limit: int = 12) -> list[str]:
        return list(self._data["recent_locations"])[:limit]

    def get_frequent_folders(self, limit: int = 10) -> list[tuple[str, int]]:
        items = [(p, int(c)) for p, c in self._data["visit_counts"].items()]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:limit]

    def record_closed_file(self, path_or_title: str) -> None:
        closed: list[str] = [x for x in self._data["recently_closed"] if x != path_or_title]
        closed.insert(0, path_or_title)
        self._data["recently_closed"] = closed[:20]
        self._save()

    def pop_recently_closed(self) -> str | None:
        closed: list[str] = list(self._data["recently_closed"])
        if not closed:
            return None
        item = closed.pop(0)
        self._data["recently_closed"] = closed
        self._save()
        return item

    # --- File Version Snapshots & Undo Journal ---

    def snapshot_file(self, file_path: Path, *, reason: str = "edit") -> dict[str, Any] | None:
        """Copy an existing file into Sidekick's version store prior to modification."""
        if not file_path.is_file():
            return None
        try:
            if file_path.stat().st_size > 25 * 1024 * 1024:
                return None  # Skip snapshotting massive >25 MB binary blobs inline
        except OSError:
            return None

        vid = uuid4().hex[:10]
        snap_dir = self._versions_dir / vid
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_file = snap_dir / file_path.name
        shutil.copy2(file_path, snap_file)

        entry = {
            "version_id": vid,
            "original_path": str(file_path),
            "snapshot_path": str(snap_file),
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "size": snap_file.stat().st_size,
        }
        versions: list[dict[str, Any]] = list(self._data["versions"])
        versions.insert(0, entry)
        self._data["versions"] = versions[: self.MAX_VERSIONS]
        self._save()
        return entry

    def list_versions(self, file_path: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        versions: list[dict[str, Any]] = list(self._data["versions"])
        if file_path:
            low = str(Path(file_path)).lower()
            versions = [v for v in versions if str(v.get("original_path", "")).lower() == low]
        return versions[:limit]

    def find_version(self, version_id: str) -> dict[str, Any] | None:
        for v in self._data["versions"]:
            if v.get("version_id") == version_id:
                return dict(v)
        return None

    def push_undo(self, op_kind: str, summary: str, steps: list[dict[str, Any]]) -> str:
        """Push a reversible operation onto Sidekick's undo stack."""
        op_id = uuid4().hex[:10]
        entry = {
            "op_id": op_id,
            "op_kind": op_kind,
            "summary": summary,
            "steps": steps,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        stack: list[dict[str, Any]] = list(self._data["undo_stack"])
        stack.append(entry)
        self._data["undo_stack"] = stack[-self.MAX_UNDO :]
        self._save()
        return op_id

    def peek_undo(self) -> dict[str, Any] | None:
        stack: list[dict[str, Any]] = list(self._data["undo_stack"])
        return dict(stack[-1]) if stack else None

    def pop_undo(self) -> dict[str, Any] | None:
        stack: list[dict[str, Any]] = list(self._data["undo_stack"])
        if not stack:
            return None
        item = stack.pop()
        self._data["undo_stack"] = stack
        self._save()
        return item

    def list_undo_history(self, limit: int = 10) -> list[dict[str, Any]]:
        return list(reversed(self._data["undo_stack"]))[:limit]

    def record_backup(self, entry: dict[str, Any]) -> None:
        hist: list[dict[str, Any]] = list(self._data["backup_history"])
        hist.insert(0, entry)
        self._data["backup_history"] = hist[:40]
        self._save()

    def list_backups(self, limit: int = 15) -> list[dict[str, Any]]:
        return list(self._data["backup_history"])[:limit]
