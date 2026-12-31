"""Core Windows File Explorer & File System Engine guarded centrally by FileAccessPolicy."""

from __future__ import annotations

import csv
import ctypes
import difflib
import hashlib
import json
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from filesystem.fs_state import FileSystemState
from security.fs_policy import AccessLevel, FileAccessPolicy, FilePolicyDecision


class FileSystemError(RuntimeError):
    """Raised when a filesystem operation is blocked by policy or fails cleanly."""


class AmbiguousPathError(FileSystemError):
    """Raised when a bare file/folder name matches multiple authorized paths across the PC."""

    def __init__(self, query: str, candidates: list[Any]) -> None:
        self.query = query
        self.candidates = list(candidates)
        paths_txt = "\n".join(f"• `{getattr(c, 'path', str(c))}`" for c in self.candidates[:6])
        super().__init__(f"Found multiple matches for `{query}`:\n{paths_txt}")


# Windows SHFileOperationW structures for safe Recycle Bin deletion (FO_DELETE + FOF_ALLOWUNDO)
_FO_DELETE = 3
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400

_FILE_ATTRIBUTE_READONLY = 0x01
_FILE_ATTRIBUTE_HIDDEN = 0x02
_FILE_ATTRIBUTE_SYSTEM = 0x04
_FILE_ATTRIBUTE_ARCHIVE = 0x20


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_uint16),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


# Magic header signatures for basic corruption & mismatched-extension checks
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".zip": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
    ".docx": (b"PK\x03\x04",),
    ".xlsx": (b"PK\x03\x04",),
    ".pptx": (b"PK\x03\x04",),
    ".7z": (b"7z\xbc\xaf\x27\x1c",),
    ".rar": (b"Rar!\x1a\x07",),
    ".gz": (b"\x1f\x8b",),
}

_FILE_TEMPLATES: dict[str, str] = {
    "python": '"""Module description."""\n\nfrom __future__ import annotations\n\n\ndef main() -> None:\n    print("Hello from Sidekick")\n\n\nif __name__ == "__main__":\n    main()\n',
    "fastapi": 'from fastapi import FastAPI\n\napp = FastAPI(title="Sidekick Service")\n\n\n@app.get("/health")\ndef health() -> dict[str, str]:\n    return {"status": "ok"}\n',
    "html": '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="UTF-8" />\n  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n  <title>Document</title>\n</head>\n<body>\n  <h1>Hello World</h1>\n</body>\n</html>\n',
    "markdown": "# Title\n\n## Overview\n\n- Item 1\n- Item 2\n",
    "readme": "# Project Name\n\n## Setup\n\n```powershell\npip install -r requirements.txt\n```\n",
    "json": '{\n  "name": "sidekick-config",\n  "version": "1.0.0"\n}\n',
    "csv": "name,value,notes\nitem_1,100,sample\n",
}


def _human_size(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def _iso_ts(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return ""


class FileSystemCore:
    """Centralized, policy-enforced File Explorer & File System operations layer."""

    def __init__(
        self,
        policy: FileAccessPolicy,
        state: FileSystemState,
        *,
        app_catalog: Any | None = None,
        pc_search: Any | None = None,
        low_storage_warn_pct: float = 10.0,
    ) -> None:
        self._policy = policy
        self._state = state
        self._catalog = app_catalog
        self._pc_search = pc_search
        self._low_storage_warn_pct = float(low_storage_warn_pct)

    @property
    def policy(self) -> FileAccessPolicy:
        return self._policy

    @property
    def state(self) -> FileSystemState:
        return self._state

    def _require(
        self,
        operation: str,
        raw_path: str,
        *,
        is_bulk: bool = False,
        is_overwrite: bool = False,
        is_recursive_delete: bool = False,
    ) -> tuple[Path, FilePolicyDecision]:
        dec = self._policy.evaluate(
            operation,
            raw_path,
            is_bulk=is_bulk,
            is_overwrite=is_overwrite,
            is_recursive_delete=is_recursive_delete,
        )
        if not dec.allowed or dec.access_level == AccessLevel.LEVEL_3_BLOCKED or not dec.canonical_path:
            raise FileSystemError(dec.reason)
        return Path(dec.canonical_path), dec

    # --- 1. Path Resolution, Drives & Directory Navigation ---

    def resolve_path(
        self,
        raw_path: str,
        *,
        base_dir: str | None = None,
        search_existing: bool = True,
        kind_hint: str | None = None,
    ) -> str:
        """Resolve special Windows folders, drive shortcuts, bookmarks, relative paths, or global PC matches."""
        clean = raw_path.strip().strip("\"'")
        cwd = base_dir or self._state.cwd
        if not clean or clean.lower() in {".", "here", "current", "current folder", "this folder", "this directory"}:
            return cwd
        if clean == "..":
            return str(Path(cwd).parent)

        low = clean.lower().rstrip("\\/")
        home = Path(os.path.expandvars("%USERPROFILE%")).resolve(strict=False)
        special_map: dict[str, Path] = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "download": home / "Downloads",
            "documents": home / "Documents",
            "docs": home / "Documents",
            "pictures": home / "Pictures",
            "photos": home / "Pictures",
            "screenshots": home / "Pictures" / "Screenshots",
            "videos": home / "Videos",
            "music": home / "Music",
            "home": home,
        }
        try:
            from agents.pc_search import discover_windows_shell_folders

            shells = discover_windows_shell_folders()
            if "desktop" in shells:
                special_map["desktop"] = shells["desktop"]
            if "downloads" in shells:
                special_map["downloads"] = shells["downloads"]
                special_map["download"] = shells["downloads"]
            if "documents" in shells:
                special_map["documents"] = shells["documents"]
                special_map["docs"] = shells["documents"]
            if "pictures" in shells:
                special_map["pictures"] = shells["pictures"]
                special_map["photos"] = shells["pictures"]
                special_map["screenshots"] = shells["pictures"] / "Screenshots"
            if "videos" in shells:
                special_map["videos"] = shells["videos"]
            if "music" in shells:
                special_map["music"] = shells["music"]
            if "onedrive" in shells:
                special_map["onedrive"] = shells["onedrive"]
                special_map["one drive"] = shells["onedrive"]
        except Exception:
            pass

        if low in special_map:
            return str(special_map[low])

        # Bookmark lookup (@name or bare bookmark name)
        bmarks = self._state.get_bookmarks()
        bkey = low.lstrip("@")
        if bkey in bmarks:
            return bmarks[bkey]

        # "D drive" / "drive E" / "D:"
        m_drv = re.fullmatch(r"(?:(?:my|the)\s+)?(?:drive\s+([a-z])|([a-z])(?:\s+drive|:))", low)
        if m_drv:
            drv_letter = (m_drv.group(1) or m_drv.group(2) or "").upper()
            if drv_letter:
                return f"{drv_letter}:\\"

        # Relative to special folder, e.g. "Downloads/report.pdf" or "Desktop\notes.txt"
        parts = re.split(r"[\\/]", clean, maxsplit=1)
        if len(parts) == 2 and parts[0].lower() in special_map:
            return str(special_map[parts[0].lower()] / parts[1])

        expanded = os.path.expandvars(clean)
        if expanded.startswith("\\\\") or expanded.startswith("//"):
            return expanded
        if re.match(r"^[A-Za-z]:[\\/]", expanded):
            if search_existing and self._pc_search is not None and ".." not in Path(expanded).parts:
                try:
                    exists_now = Path(expanded).exists()
                except OSError:
                    exists_now = False
                if not exists_now:
                    res = self._pc_search.resolve_best(
                        expanded,
                        fallback_ws=cwd,
                        kind_hint=kind_hint,
                        fs_policy=self._policy,
                    )
                    if res.status in {"exact", "unique"} and res.path:
                        return res.path
                    if res.status == "ambiguous" and res.candidates:
                        raise AmbiguousPathError(clean, res.candidates)
            return expanded
        # Preserve drive-relative or traversal strings so FileAccessPolicy rejects unsafe syntax
        if re.match(r"^[A-Za-z]:", expanded) or ".." in Path(expanded).parts:
            return str((Path(cwd) / expanded).resolve(strict=False))

        # Direct child of current working directory
        local_cand = (Path(cwd) / expanded).resolve(strict=False)
        try:
            if local_cand.exists():
                return str(local_cand)
        except OSError:
            pass

        # Global PC lookup across all authorized drives & personal folders (zero hardcoding!)
        if search_existing and self._pc_search is not None:
            res = self._pc_search.resolve_best(
                clean,
                fallback_ws=cwd,
                kind_hint=kind_hint,
                fs_policy=self._policy,
            )
            if res.status in {"exact", "unique"} and res.path:
                return res.path
            if res.status == "ambiguous" and res.candidates:
                raise AmbiguousPathError(clean, res.candidates)

        return str(local_cand)

    def list_drives(self) -> list[dict[str, Any]]:
        """List available Windows drives (fixed, external/USB, network) with free/total storage."""
        drives: list[dict[str, Any]] = []
        seen: set[str] = set()
        for part in psutil.disk_partitions(all=False):
            mp = part.mountpoint
            if not mp or mp.lower() in seen:
                continue
            seen.add(mp.lower())
            opts = (part.opts or "").lower()
            if "removable" in opts:
                dtype = "Removable / USB"
            elif "cdrom" in opts:
                dtype = "Optical"
            elif mp.startswith("\\\\") or "remote" in opts:
                dtype = "Network"
            else:
                dtype = "Fixed Drive"
            try:
                usage = psutil.disk_usage(mp)
                total_gb = round(usage.total / (1024**3), 2)
                free_gb = round(usage.free / (1024**3), 2)
                used_gb = round(usage.used / (1024**3), 2)
                used_pct = round(usage.percent, 1)
                free_pct = round(100.0 - usage.percent, 1)
                low_warn = free_pct <= self._low_storage_warn_pct or free_gb < 10.0
            except OSError:
                total_gb = free_gb = used_gb = used_pct = free_pct = 0.0
                low_warn = False

            # Check access level of drive root (C:\ shows personal folders are L1 while system dirs are L3)
            dec = self._policy.classify_path(mp)
            drives.append(
                {
                    "drive": mp,
                    "fstype": part.fstype or "NTFS",
                    "drive_type": dtype,
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "free_gb": free_gb,
                    "used_pct": used_pct,
                    "free_pct": free_pct,
                    "low_storage": low_warn,
                    "access_level": dec.access_level.value,
                }
            )
        return drives

    @staticmethod
    def _win_file_flags(path: Path) -> dict[str, bool]:
        hidden = path.name.startswith(".")
        readonly = False
        system = False
        if os.name == "nt":
            try:
                attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
                if attrs != 0xFFFFFFFF:
                    hidden = hidden or bool(attrs & _FILE_ATTRIBUTE_HIDDEN)
                    readonly = bool(attrs & _FILE_ATTRIBUTE_READONLY)
                    system = bool(attrs & _FILE_ATTRIBUTE_SYSTEM)
            except Exception:
                pass
        return {"hidden": hidden, "readonly": readonly, "system": system}

    def list_directory(
        self,
        raw_path: str,
        *,
        show_hidden: bool = False,
        sort_by: str = "name",
        limit: int = 120,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """List contents of a permitted directory, skipping Level 3 entries automatically."""
        resolved_str = self.resolve_path(raw_path, kind_hint="dir")
        target, dec = self._require("list", resolved_str)
        if not target.exists():
            raise FileSystemError(f"Directory not found: `{target}`.")
        if not target.is_dir():
            raise FileSystemError(f"`{target}` is a file, not a directory.")

        entries: list[dict[str, Any]] = []
        skipped_restricted = 0
        try:
            raw_children = list(target.iterdir())
        except PermissionError as exc:
            raise FileSystemError(f"Windows permissions denied access to `{target}`: {exc}") from exc
        except OSError as exc:
            raise FileSystemError(f"Could not read `{target}`: {exc}") from exc

        for child in raw_children:
            if self._policy.is_path_blocked(str(child)):
                skipped_restricted += 1
                continue
            flags = self._win_file_flags(child)
            if flags["hidden"] and not show_hidden:
                continue
            try:
                st = child.stat()
                is_dir = stat.S_ISDIR(st.st_mode)
                sz = 0 if is_dir else st.st_size
                mtime = st.st_mtime
            except OSError:
                is_dir = child.is_dir()
                sz = 0
                mtime = 0.0
            entries.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "is_dir": is_dir,
                    "extension": "" if is_dir else child.suffix.lower(),
                    "size": sz,
                    "size_human": "—" if is_dir else _human_size(sz),
                    "modified": _iso_ts(mtime),
                    "mtime_epoch": mtime,
                    "hidden": flags["hidden"],
                    "readonly": flags["readonly"],
                }
            )

        if sort_by == "size":
            entries.sort(key=lambda e: (0 if e["is_dir"] else 1, -e["size"], e["name"].lower()))
        elif sort_by == "modified":
            entries.sort(key=lambda e: (0 if e["is_dir"] else 1, -e["mtime_epoch"], e["name"].lower()))
        else:
            entries.sort(key=lambda e: (0 if e["is_dir"] else 1, e["name"].lower()))

        if record_history:
            self._state.navigate_to(str(target))

        return {
            "path": str(target),
            "parent": str(target.parent) if target.parent != target else "",
            "access_level": dec.access_level.value,
            "total_entries": len(entries),
            "skipped_restricted": skipped_restricted,
            "entries": entries[:limit],
            "truncated": len(entries) > limit,
        }

    def open_in_explorer(self, raw_paths: list[str], *, reveal: bool = False) -> list[str]:
        """Open one or more folders in Windows File Explorer or reveal specific files."""
        opened: list[str] = []
        for rp in raw_paths:
            resolved_str = self.resolve_path(rp)
            target, _ = self._require("reveal" if reveal else "open_explorer", resolved_str)
            if not target.exists():
                raise FileSystemError(f"Path not found: `{target}`.")
            if os.name == "nt":
                if reveal and target.is_file():
                    subprocess.Popen(["explorer.exe", f"/select,{target}"], shell=False)
                else:
                    subprocess.Popen(["explorer.exe", str(target)], shell=False)
            opened.append(str(target))
        return opened

    @staticmethod
    def list_explorer_windows() -> list[dict[str, Any]]:
        """Enumerate currently open Windows File Explorer windows."""
        if os.name != "nt":
            return []
        windows: list[dict[str, Any]] = []
        user32 = ctypes.windll.user32

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            if cls_buf.value == "CabinetWClass":
                title_buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, title_buf, 256)
                if title_buf.value.strip():
                    windows.append({"hwnd": int(hwnd), "title": title_buf.value.strip()})
            return True

        try:
            user32.EnumWindows(_cb, 0)
        except Exception:
            pass
        return windows

    @staticmethod
    def focus_window_by_title(query: str) -> dict[str, Any] | None:
        """Bring an open Explorer or app window matching `query` to the foreground."""
        if os.name != "nt" or not query.strip():
            return None
        q = query.strip().lower()
        user32 = ctypes.windll.user32
        found: list[dict[str, Any]] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value.strip()
            if title and q in title.lower():
                found.append({"hwnd": int(hwnd), "title": title})
                return False
            return True

        try:
            user32.EnumWindows(_cb, 0)
            if found:
                hwnd = found[0]["hwnd"]
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                user32.SetForegroundWindow(hwnd)
                return found[0]
        except Exception:
            pass
        return None

    # --- 2 & 15. Opening/Closing Files, Terminals, App Associations & Lock Detection ---

    @staticmethod
    def get_associated_app(ext: str) -> str:
        """Look up the default Windows registered handler for a file extension."""
        if os.name != "nt" or not ext:
            return ""
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, clean_ext) as k:
                prog_id, _ = winreg.QueryValueEx(k, "")
            if prog_id:
                with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, f"{prog_id}\\shell\\open\\command") as ck:
                    cmd, _ = winreg.QueryValueEx(ck, "")
                    return str(cmd)
        except OSError:
            pass
        return ""

    def open_file(self, raw_path: str, *, app_name: str | None = None) -> dict[str, Any]:
        """Open a permitted file in its default Windows app or a specified installed application."""
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("open_file", resolved_str)
        if not target.exists():
            raise FileSystemError(f"File not found: `{target}`.")

        launched_with = "default"
        if app_name and app_name.strip():
            app_low = app_name.strip().lower()
            exe = self._resolve_app_executable(app_low)
            if not exe:
                raise FileSystemError(f"Could not find installed application `{app_name}` on this PC.")
            from core.subprocess_utils import hidden_subprocess_kwargs

            popen_kw: dict[str, Any] = {"shell": False, "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
            if Path(exe).suffix.lower() in {".cmd", ".bat"}:
                popen_kw.update(hidden_subprocess_kwargs(new_process_group=True))
            subprocess.Popen([exe, str(target)], **popen_kw)
            launched_with = exe
        else:
            if os.name == "nt":
                os.startfile(str(target))  # type: ignore[attr-defined]
            launched_with = self.get_associated_app(target.suffix) or "default"

        return {"ok": True, "path": str(target), "app": launched_with}

    def _resolve_app_executable(self, app_low: str) -> str | None:
        alias_bins: dict[str, list[str]] = {
            "vscode": ["Code.exe", "code.cmd", "code"],
            "vs code": ["Code.exe", "code.cmd", "code"],
            "code": ["Code.exe", "code.cmd", "code"],
            "notepad": ["notepad.exe"],
            "word": ["WINWORD.EXE"],
            "excel": ["EXCEL.EXE"],
            "powerpoint": ["POWERPNT.EXE"],
            "explorer": ["explorer.exe"],
            "chrome": ["chrome.exe"],
            "brave": ["brave.exe"],
            "edge": ["msedge.exe"],
        }
        if app_low in {"vscode", "vs code", "code"}:
            for cand in (
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
                os.path.expandvars(r"%ProgramFiles%\Microsoft VS Code\Code.exe"),
            ):
                if cand and Path(cand).is_file():
                    return cand
        if self._catalog is not None and hasattr(self._catalog, "resolve"):
            try:
                hit = self._catalog.resolve(app_low)
                if hit and getattr(hit, "entry", None) and getattr(hit.entry, "path", ""):
                    return str(hit.entry.path)
            except Exception:
                pass
        for cand in alias_bins.get(app_low, [app_low]):
            found = shutil.which(cand)
            if found:
                return found
        return None

    def open_terminal(self, raw_path: str, *, shell_kind: str = "wt") -> dict[str, Any]:
        """Open Windows Terminal, PowerShell, Command Prompt, or Git Bash inside a permitted directory."""
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("open_terminal", resolved_str)
        if target.is_file():
            target = target.parent
        if not target.is_dir():
            raise FileSystemError(f"Directory not found: `{target}`.")

        sk = shell_kind.strip().lower()
        if sk in {"gitbash", "git bash", "bash"}:
            gb = shutil.which("git-bash.exe") or r"C:\Program Files\Git\git-bash.exe"
            if not Path(gb).is_file():
                raise FileSystemError("Git Bash (`git-bash.exe`) was not found on this PC.")
            subprocess.Popen([gb, f"--cd={target}"], shell=False)
            used = "Git Bash"
        elif sk in {"cmd", "command prompt"}:
            subprocess.Popen(["cmd.exe", "/K", f"cd /d {target}"], cwd=str(target), shell=False, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            used = "Command Prompt"
        elif sk in {"powershell", "ps"}:
            subprocess.Popen(
                ["powershell.exe", "-NoExit", "-Command", f"Set-Location -LiteralPath '{target}'"],
                cwd=str(target),
                shell=False,
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
            used = "PowerShell"
        else:
            wt = shutil.which("wt.exe")
            if wt:
                subprocess.Popen([wt, "-d", str(target)], shell=False)
                used = "Windows Terminal"
            else:
                subprocess.Popen(
                    ["powershell.exe", "-NoExit", "-Command", f"Set-Location -LiteralPath '{target}'"],
                    cwd=str(target),
                    shell=False,
                    creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                )
                used = "PowerShell"
        return {"ok": True, "directory": str(target), "shell": used}

    def close_window(self, query: str) -> dict[str, Any]:
        """Gracefully send WM_CLOSE to a matching user window (never kills OS system processes)."""
        if os.name != "nt":
            raise FileSystemError("Window closing is supported on Windows.")
        q = query.strip().lower()
        if not q or q in {"explorer", "desktop", "program manager", "sidekick"}:
            raise FileSystemError("Specify a document or application window title to close cleanly.")
        user32 = ctypes.windll.user32
        wm_close = 0x0010
        closed_titles: list[str] = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value.strip()
            if title and q in title.lower() and "sidekick" not in title.lower():
                user32.PostMessageW(hwnd, wm_close, 0, 0)
                closed_titles.append(title)
            return True

        user32.EnumWindows(_cb, 0)
        if not closed_titles:
            raise FileSystemError(f"No open window matching `{query}` was found.")
        for t in closed_titles:
            self._state.record_closed_file(t)
        return {"ok": True, "closed_windows": closed_titles}

    def identify_locking_processes(self, raw_path: str) -> dict[str, Any]:
        """Detect whether a file is read-only, locked, or currently opened by an accessible user process."""
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("file_locks", resolved_str)
        if not target.exists():
            raise FileSystemError(f"Path not found: `{target}`.")

        flags = self._win_file_flags(target)
        locked = False
        if target.is_file() and not flags["readonly"]:
            try:
                with open(target, "r+b"):
                    pass
            except PermissionError:
                locked = True
            except OSError:
                locked = True

        target_low = str(target).lower()
        holders: list[dict[str, Any]] = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                for of in proc.open_files():
                    if of.path.lower() == target_low or (target.is_dir() and of.path.lower().startswith(target_low + "\\")):
                        holders.append({"pid": proc.info["pid"], "name": proc.info["name"], "path": of.path})
                        break
            except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                continue

        return {
            "path": str(target),
            "readonly": flags["readonly"],
            "locked": locked or bool(holders),
            "processes": holders,
        }

    # --- 3. File Creation (Text, Code, Templates, Word, Excel, PowerPoint, PDF) ---

    def create_file(
        self,
        raw_path: str,
        *,
        content: str = "",
        template: str | None = None,
        overwrite: bool = False,
        title: str = "",
    ) -> dict[str, Any]:
        """Create a text, source-code, template, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), or PDF file."""
        resolved_str = self.resolve_path(raw_path, search_existing=False)
        target, _ = self._require("overwrite" if overwrite else "create_file", resolved_str, is_overwrite=overwrite)
        if target.exists() and not overwrite:
            raise FileSystemError(f"File already exists (refusing overwrite without explicit approval): `{target}`.")
        if target.exists() and overwrite:
            self._state.snapshot_file(target, reason="before_overwrite")

        target.parent.mkdir(parents=True, exist_ok=True)
        ext = target.suffix.lower()

        if template and template.strip().lower() in _FILE_TEMPLATES and not content:
            content = _FILE_TEMPLATES[template.strip().lower()]

        if ext == ".docx":
            from docx import Document

            doc = Document()
            doc.add_heading(title or target.stem.replace("_", " ").title(), level=1)
            for para in (content or "Created by Sidekick.").splitlines():
                doc.add_paragraph(para)
            doc.save(str(target))
        elif ext == ".xlsx":
            from openpyxl import Workbook

            wb = Workbook()
            ws = wb.active
            ws.title = (title or "Sheet1")[:31]
            if content.strip():
                for row in csv.reader(content.strip().splitlines()):
                    ws.append(row)
            else:
                ws.append(["Column A", "Column B", "Notes"])
            wb.save(str(target))
        elif ext == ".pptx":
            from pptx import Presentation

            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            slide.shapes.title.text = title or target.stem.replace("_", " ").title()
            if len(slide.placeholders) > 1:
                slide.placeholders[1].text = content or "Generated by Sidekick"
            prs.save(str(target))
        elif ext == ".pdf":
            self._write_text_pdf(target, title or target.stem, content or "Generated by Sidekick.")
        else:
            target.write_text(content, encoding="utf-8")

        self._state.push_undo(
            "create_file",
            f"Created `{target.name}`",
            [{"action": "delete_created", "path": str(target)}],
        )
        return {"ok": True, "path": str(target), "size": target.stat().st_size}

    @staticmethod
    def _write_text_pdf(target: Path, title: str, content: str) -> None:
        """Write a clean, thread-safe, searchable multi-page PDF 1.4 using built-in Type1 Helvetica."""
        import textwrap

        def _pdf_esc(s: str) -> str:
            ascii_s = s.encode("latin-1", errors="replace").decode("latin-1")
            return ascii_s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

        wrapped_lines: list[tuple[str, bool]] = []
        if title.strip():
            wrapped_lines.append((title.strip(), True))
            wrapped_lines.append(("", False))
        for raw_ln in (content or "").splitlines() or [""]:
            if not raw_ln.strip():
                wrapped_lines.append(("", False))
            else:
                for chunk in textwrap.wrap(raw_ln, width=82) or [""]:
                    wrapped_lines.append((chunk, False))

        lines_per_page = 46
        pages = [wrapped_lines[i : i + lines_per_page] for i in range(0, max(1, len(wrapped_lines)), lines_per_page)]

        # PDF object IDs: 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, then (page_obj, content_obj) per page
        objects: list[bytes] = []
        objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        page_ids = [5 + 2 * i for i in range(len(pages))]
        kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
        objects.append(b"2 0 obj\n<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(pages)).encode("ascii") + b" >>\nendobj\n")
        objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n")
        objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n")

        for idx, page_lines in enumerate(pages):
            p_id = 5 + 2 * idx
            c_id = p_id + 1
            stream_cmds: list[str] = ["BT"]
            y = 790
            for ln_txt, is_title in page_lines:
                font = "/F2 16 Tf" if is_title else "/F1 11 Tf"
                stream_cmds.append(f"{font} 1 0 0 1 50 {y} Tm ({_pdf_esc(ln_txt)}) Tj")
                y -= 22 if is_title else 15
            stream_cmds.append("ET")
            stream_bytes = "\n".join(stream_cmds).encode("latin-1")
            objects.append(
                f"{p_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {c_id} 0 R >>\nendobj\n".encode("ascii")
            )
            objects.append(
                f"{c_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream\nendobj\n"
            )

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj in objects:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        target.write_bytes(bytes(out))

    def create_directory(self, raw_path: str) -> dict[str, Any]:
        resolved_str = self.resolve_path(raw_path, search_existing=False)
        target, _ = self._require("create_dir", resolved_str)
        if target.exists() and not target.is_dir():
            raise FileSystemError(f"Path already exists as a file: `{target}`.")
        target.mkdir(parents=True, exist_ok=True)
        return {"ok": True, "path": str(target)}

    # --- 4. File Reading, Diff Preview, Editing, Versions & Undo ---

    def read_file_text(self, raw_path: str, *, max_bytes: int = 65536) -> dict[str, Any]:
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("read", resolved_str)
        if not target.is_file():
            raise FileSystemError(f"File not found: `{target}`.")
        raw = target.read_bytes()
        truncated = len(raw) > max_bytes
        if b"\x00" in raw[:2048]:
            raise FileSystemError(f"`{target.name}` appears to be a binary file. Use `/fs preview` or metadata inspection.")
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        return {"path": str(target), "size": len(raw), "truncated": truncated, "content": text}

    def preview_edit(
        self,
        raw_path: str,
        *,
        mode: str = "rewrite",
        content: str = "",
        find_text: str = "",
        replace_text: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        """Compute resulting text and unified diff without modifying disk."""
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("read", resolved_str)
        if not target.is_file():
            raise FileSystemError(f"File not found: `{target}`.")
        old_text = target.read_text(encoding="utf-8", errors="replace")
        new_text = self._compute_edited_text(
            old_text,
            mode=mode,
            content=content,
            find_text=find_text,
            replace_text=replace_text,
            start_line=start_line,
            end_line=end_line,
        )
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{target.name}",
                tofile=f"b/{target.name}",
                n=2,
            )
        )
        return {
            "path": str(target),
            "changed": old_text != new_text,
            "diff": "".join(diff_lines)[:3500],
            "old_lines": len(old_text.splitlines()),
            "new_lines": len(new_text.splitlines()),
        }

    @staticmethod
    def _compute_edited_text(
        old_text: str,
        *,
        mode: str,
        content: str = "",
        find_text: str = "",
        replace_text: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        m = mode.strip().lower()
        if m == "append":
            sep = "" if (not old_text or old_text.endswith("\n")) else "\n"
            return old_text + sep + content
        if m == "replace":
            if not find_text:
                raise FileSystemError("Specify `find_text` for find-and-replace.")
            if find_text not in old_text:
                raise FileSystemError(f"Text `{find_text[:60]}` was not found in file.")
            return old_text.replace(find_text, replace_text)
        if m == "replace_lines":
            if start_line is None or start_line < 1:
                raise FileSystemError("Specify a valid 1-based `start_line`.")
            lines = old_text.splitlines(keepends=True)
            e_line = end_line if end_line and end_line >= start_line else start_line
            repl_lines = content.splitlines(keepends=True)
            if repl_lines and not repl_lines[-1].endswith("\n"):
                repl_lines[-1] += "\n"
            lines[start_line - 1 : e_line] = repl_lines
            return "".join(lines)
        return content

    def edit_file(
        self,
        raw_path: str,
        *,
        mode: str = "rewrite",
        content: str = "",
        find_text: str = "",
        replace_text: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        """Modify a text, code, JSON/CSV, or Office file with automatic pre-edit version snapshot + undo."""
        resolved_str = self.resolve_path(raw_path)
        target, _ = self._require("edit", resolved_str, is_overwrite=True)
        if not target.is_file():
            raise FileSystemError(f"File not found: `{target}`.")

        snap = self._state.snapshot_file(target, reason=f"before_{mode}")
        ext = target.suffix.lower()

        if ext == ".docx":
            from docx import Document

            doc = Document(str(target))
            if mode == "replace" and find_text:
                for p in doc.paragraphs:
                    if find_text in p.text:
                        p.text = p.text.replace(find_text, replace_text)
            else:
                for ln in content.splitlines():
                    doc.add_paragraph(ln)
            doc.save(str(target))
            diff_preview = f"Updated Word document `{target.name}`."
        elif ext == ".xlsx":
            from openpyxl import load_workbook

            wb = load_workbook(str(target))
            ws = wb.active
            for row in csv.reader(content.strip().splitlines()):
                ws.append(row)
            wb.save(str(target))
            diff_preview = f"Appended row(s) to Excel workbook `{target.name}`."
        elif ext == ".pptx":
            from pptx import Presentation

            prs = Presentation(str(target))
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            lines = content.splitlines()
            slide.shapes.title.text = lines[0] if lines else "New Slide"
            if len(slide.placeholders) > 1 and len(lines) > 1:
                slide.placeholders[1].text = "\n".join(lines[1:])
            prs.save(str(target))
            diff_preview = f"Added slide to PowerPoint `{target.name}`."
        else:
            old_text = target.read_text(encoding="utf-8", errors="replace")
            new_text = self._compute_edited_text(
                old_text,
                mode=mode,
                content=content,
                find_text=find_text,
                replace_text=replace_text,
                start_line=start_line,
                end_line=end_line,
            )
            if ext == ".json":
                try:
                    json.loads(new_text)
                except json.JSONDecodeError as exc:
                    raise FileSystemError(f"Edited JSON is invalid (aborted before saving): {exc}") from exc
            target.write_text(new_text, encoding="utf-8")
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{target.name}",
                    tofile=f"b/{target.name}",
                    n=2,
                )
            )
            diff_preview = "".join(diff_lines)[:2000]

        if snap:
            self._state.push_undo(
                "edit_file",
                f"Edited `{target.name}` ({mode})",
                [{"action": "restore_snapshot", "target": str(target), "snapshot": snap["snapshot_path"]}],
            )
        return {
            "ok": True,
            "path": str(target),
            "version_id": snap["version_id"] if snap else "",
            "diff": diff_preview,
        }

    def restore_version(self, version_id: str) -> dict[str, Any]:
        """Restore a file from Sidekick's saved version snapshot."""
        entry = self._state.find_version(version_id)
        if not entry:
            raise FileSystemError(f"Version `{version_id}` not found.")
        target, _ = self._require("restore_version", str(entry["original_path"]), is_overwrite=True)
        snap = Path(entry["snapshot_path"])
        if not snap.is_file():
            raise FileSystemError(f"Snapshot file for version `{version_id}` is missing.")
        if target.is_file():
            self._state.snapshot_file(target, reason="before_restore")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snap, target)
        return {"ok": True, "restored_path": str(target), "version_id": version_id}

    def undo_last_operation(self) -> dict[str, Any]:
        """Roll back the most recent reversible Sidekick file operation."""
        entry = self._state.pop_undo()
        if not entry:
            raise FileSystemError("Nothing to undo in Sidekick's file operation history.")
        reverted = 0
        errors: list[str] = []
        for step in reversed(entry.get("steps") or []):
            act = step.get("action")
            try:
                if act == "restore_snapshot":
                    dst, _ = self._require("undo", str(step["target"]))
                    shutil.copy2(Path(step["snapshot"]), dst)
                    reverted += 1
                elif act == "move_back":
                    cur, _ = self._require("undo", str(step["current"]))
                    orig, _ = self._require("undo", str(step["original"]))
                    is_case_only = str(cur).lower() == str(orig).lower()
                    if cur.exists() and (not orig.exists() or is_case_only):
                        orig.parent.mkdir(parents=True, exist_ok=True)
                        if is_case_only:
                            cur.rename(orig)
                        else:
                            shutil.move(str(cur), str(orig))
                        reverted += 1
                elif act == "delete_created":
                    created, _ = self._require("undo", str(step["path"]))
                    if created.exists():
                        self._send_to_recycle_bin_native(created)
                        reverted += 1
            except Exception as exc:
                errors.append(str(exc))
        return {
            "ok": not errors,
            "undone_summary": entry.get("summary", ""),
            "reverted_steps": reverted,
            "errors": errors,
        }

    # --- 5. Rename, Copy, Move, Duplicate, Recycle Bin Delete/Restore, Shortcuts & Attributes ---

    def rename_path(self, raw_src: str, new_name: str) -> dict[str, Any]:
        src_str = self.resolve_path(raw_src)
        src, _ = self._require("rename", src_str)
        if not src.exists():
            raise FileSystemError(f"Path not found: `{src}`.")
        clean_name = new_name.strip().strip("\"'")
        if not clean_name or any(ch in clean_name for ch in ("\\", "/", ":", "*", "?", '"', "<", ">", "|")):
            raise FileSystemError(f"Invalid filename `{new_name}`.")
        dst_raw = str(src.parent / clean_name)
        dst, _ = self._require("rename", dst_raw)
        if dst.exists() and str(dst).lower() != str(src).lower():
            raise FileSystemError(f"Target already exists: `{dst}`.")
        src.rename(dst)
        self._state.push_undo(
            "rename",
            f"Renamed `{src.name}` -> `{dst.name}`",
            [{"action": "move_back", "current": str(dst), "original": str(src)}],
        )
        return {"ok": True, "old_path": str(src), "new_path": str(dst)}

    @staticmethod
    def file_hashes(path: Path) -> dict[str, str]:
        md5 = hashlib.md5()
        sha256 = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                md5.update(chunk)
                sha256.update(chunk)
        return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}

    def copy_paths(self, raw_sources: list[str], raw_dest_dir: str, *, overwrite: bool = False) -> dict[str, Any]:
        """Copy files or folders with disk-space check, recursive-into-self guard, and SHA-256 verification."""
        dest_str = self.resolve_path(raw_dest_dir)
        dest_dir, _ = self._require("copy", dest_str, is_bulk=len(raw_sources) > 1, is_overwrite=overwrite)
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Estimate required space
        total_needed = 0
        validated_srcs: list[Path] = []
        for rs in raw_sources:
            sp, _ = self._require("read", self.resolve_path(rs))
            if not sp.exists():
                raise FileSystemError(f"Source not found: `{sp}`.")
            if sp.is_dir():
                try:
                    if dest_dir.is_relative_to(sp):
                        raise FileSystemError(f"Cannot copy folder `{sp}` into itself (`{dest_dir}`).")
                except ValueError:
                    pass
                for root, _dirs, files in os.walk(sp):
                    for f in files:
                        try:
                            total_needed += (Path(root) / f).stat().st_size
                        except OSError:
                            pass
            else:
                total_needed += sp.stat().st_size
            validated_srcs.append(sp)

        free_bytes = shutil.disk_usage(dest_dir).free
        if total_needed > free_bytes:
            raise FileSystemError(
                f"Insufficient disk space at `{dest_dir}` (need {_human_size(total_needed)}, free {_human_size(free_bytes)})."
            )

        copied: list[dict[str, Any]] = []
        undo_steps: list[dict[str, Any]] = []
        for sp in validated_srcs:
            dst = dest_dir / sp.name
            if dst.exists() and not overwrite:
                dst = self._unique_dest(dst)
            if sp.is_dir():
                shutil.copytree(sp, dst, dirs_exist_ok=overwrite, symlinks=False)
                copied.append({"src": str(sp), "dst": str(dst), "verified": True})
            else:
                src_hash = self.file_hashes(sp)["sha256"]
                shutil.copy2(sp, dst)
                dst_hash = self.file_hashes(dst)["sha256"]
                if src_hash != dst_hash:
                    raise FileSystemError(f"Copy integrity check failed (SHA-256 mismatch) for `{sp.name}`.")
                copied.append({"src": str(sp), "dst": str(dst), "sha256": dst_hash, "verified": True})
            undo_steps.append({"action": "delete_created", "path": str(dst)})

        self._state.push_undo("copy", f"Copied {len(copied)} item(s) to `{dest_dir.name}`", undo_steps)
        return {"ok": True, "copied": copied, "dest_dir": str(dest_dir)}

    def move_paths(self, raw_sources: list[str], raw_dest_dir: str, *, overwrite: bool = False) -> dict[str, Any]:
        """Move files or folders safely with recursive guard, conflict safety, and atomic undo."""
        dest_str = self.resolve_path(raw_dest_dir)
        dest_dir, _ = self._require("move", dest_str, is_bulk=len(raw_sources) > 1, is_overwrite=overwrite)
        dest_dir.mkdir(parents=True, exist_ok=True)

        moved: list[dict[str, str]] = []
        undo_steps: list[dict[str, Any]] = []
        for rs in raw_sources:
            sp, _ = self._require("move", self.resolve_path(rs))
            if not sp.exists():
                raise FileSystemError(f"Source not found: `{sp}`.")
            if sp.is_dir():
                try:
                    if dest_dir.is_relative_to(sp):
                        raise FileSystemError(f"Cannot move folder `{sp}` inside itself (`{dest_dir}`).")
                except ValueError:
                    pass
            dst = dest_dir / sp.name
            if dst.exists() and not overwrite:
                dst = self._unique_dest(dst)
            shutil.move(str(sp), str(dst))
            moved.append({"src": str(sp), "dst": str(dst)})
            undo_steps.append({"action": "move_back", "current": str(dst), "original": str(sp)})

        self._state.push_undo("move", f"Moved {len(moved)} item(s) to `{dest_dir.name}`", undo_steps)
        return {"ok": True, "moved": moved, "dest_dir": str(dest_dir)}

    def duplicate_path(self, raw_src: str) -> dict[str, Any]:
        sp, _ = self._require("duplicate", self.resolve_path(raw_src))
        if not sp.exists():
            raise FileSystemError(f"Path not found: `{sp}`.")
        dst = self._unique_dest(sp.parent / f"{sp.stem}_copy{sp.suffix}")
        if sp.is_dir():
            shutil.copytree(sp, dst, symlinks=False)
        else:
            shutil.copy2(sp, dst)
        self._state.push_undo("duplicate", f"Duplicated `{sp.name}`", [{"action": "delete_created", "path": str(dst)}])
        return {"ok": True, "src": str(sp), "dst": str(dst)}

    @staticmethod
    def _unique_dest(dst: Path) -> Path:
        if not dst.exists():
            return dst
        for idx in range(1, 500):
            cand = dst.parent / f"{dst.stem}_{idx}{dst.suffix}"
            if not cand.exists():
                return cand
        raise FileSystemError(f"Could not allocate unique destination near `{dst}`.")

    @staticmethod
    def _send_to_recycle_bin_native(target: Path) -> None:
        """Move file or directory safely to the Windows Recycle Bin (never permanent deletion)."""
        if os.name != "nt":
            raise FileSystemError("Native Windows Recycle Bin requires Windows.")
        op = _SHFILEOPSTRUCTW()
        op.hwnd = None
        op.wFunc = _FO_DELETE
        op.pFrom = str(target) + "\0\0"
        op.pTo = None
        op.fFlags = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_SILENT | _FOF_NOERRORUI
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if res != 0 or op.fAnyOperationsAborted:
            raise FileSystemError(f"Windows Recycle Bin operation failed for `{target}` (code {res}).")

    def delete_to_recycle_bin(self, raw_paths: list[str]) -> dict[str, Any]:
        """Move one or more files/folders safely into Windows Recycle Bin (ONLY after Level 2 approval)."""
        recycled: list[str] = []
        errors: list[str] = []
        for rp in raw_paths:
            sp, _ = self._require(
                "delete_recursive_recycle" if Path(self.resolve_path(rp)).is_dir() else "delete_recycle",
                self.resolve_path(rp),
                is_bulk=len(raw_paths) > 1,
                is_recursive_delete=Path(self.resolve_path(rp)).is_dir(),
            )
            if not sp.exists():
                errors.append(f"Not found: {sp}")
                continue
            try:
                self._send_to_recycle_bin_native(sp)
                recycled.append(str(sp))
            except Exception as exc:
                errors.append(f"{sp.name}: {exc}")
        return {"ok": bool(recycled) and not errors, "recycled": recycled, "errors": errors}

    def restore_from_recycle_bin(self, filename_query: str) -> dict[str, Any]:
        """Restore a matching item from the current user's Windows Recycle Bin via Shell COM."""
        q = filename_query.strip().strip("\"'")
        if not q or any(ch in q for ch in ("'", '"', ";", "`", "$", "\n", "\r")):
            raise FileSystemError("Provide a clean filename to restore from the Recycle Bin.")
        ps = (
            "$shell = New-Object -ComObject Shell.Application; "
            "$bin = $shell.NameSpace(10); "
            f"$hit = $bin.Items() | Where-Object {{ $_.Name -like '*{q}*' }} | Select-Object -First 1; "
            "if (-not $hit) { Write-Output 'NOT_FOUND'; exit 0 }; "
            "$name = $hit.Name; "
            "$verb = $hit.Verbs() | Where-Object { $_.Name -replace '&','' -eq 'Restore' } | Select-Object -First 1; "
            "if ($verb) { $verb.DoIt(); Write-Output ('RESTORED:' + $name) } else { Write-Output 'NO_VERB' }"
        )
        from core.subprocess_utils import hidden_subprocess_kwargs

        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15.0,
            **hidden_subprocess_kwargs(),
        )
        out = (proc.stdout or "").strip()
        if out.startswith("RESTORED:"):
            return {"ok": True, "restored": out.split(":", 1)[1]}
        raise FileSystemError(f"No matching item `{q}` found or restorable in the Recycle Bin.")

    def create_shortcut(self, raw_target: str, raw_link_path: str) -> dict[str, Any]:
        target, _ = self._require("read", self.resolve_path(raw_target))
        if not target.exists():
            raise FileSystemError(f"Shortcut target does not exist: `{target}`.")
        link_str = self.resolve_path(raw_link_path)
        if not link_str.lower().endswith(".lnk"):
            link_str += ".lnk"
        link_p, _ = self._require("shortcut", link_str)
        link_p.parent.mkdir(parents=True, exist_ok=True)

        t_esc = str(target).replace("'", "''")
        l_esc = str(link_p).replace("'", "''")
        ps = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{l_esc}'); "
            f"$s.TargetPath = '{t_esc}'; "
            "$s.Save()"
        )
        from core.subprocess_utils import hidden_subprocess_kwargs

        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0:
            raise FileSystemError(proc.stderr.strip() or "Failed to create shortcut.")
        return {"ok": True, "shortcut": str(link_p), "target": str(target)}

    def set_attributes(self, raw_path: str, *, hidden: bool | None = None, readonly: bool | None = None) -> dict[str, Any]:
        target, _ = self._require("attrib", self.resolve_path(raw_path))
        if not target.exists():
            raise FileSystemError(f"Path not found: `{target}`.")
        if os.name != "nt":
            raise FileSystemError("Windows file attributes require Windows.")
        cur = ctypes.windll.kernel32.GetFileAttributesW(str(target))
        if cur == 0xFFFFFFFF:
            raise FileSystemError(f"Could not read file attributes for `{target}`.")
        new_attrs = cur
        if hidden is True:
            new_attrs |= _FILE_ATTRIBUTE_HIDDEN
        elif hidden is False:
            new_attrs &= ~_FILE_ATTRIBUTE_HIDDEN
        if readonly is True:
            new_attrs |= _FILE_ATTRIBUTE_READONLY
        elif readonly is False:
            new_attrs &= ~_FILE_ATTRIBUTE_READONLY
        ok = ctypes.windll.kernel32.SetFileAttributesW(str(target), new_attrs)
        if not ok:
            raise FileSystemError(f"Failed to update attributes for `{target}`.")
        return {"ok": True, "path": str(target), "flags": self._win_file_flags(target)}

    # --- 8 & 14. Metadata, Hashes, Integrity Checks & Storage Intelligence ---

    def get_metadata(self, raw_path: str, *, compute_hashes: bool = True) -> dict[str, Any]:
        target, dec = self._require("metadata", self.resolve_path(raw_path))
        if not target.exists():
            raise FileSystemError(f"Path not found: `{target}`.")
        st = target.stat()
        is_dir = target.is_dir()
        flags = self._win_file_flags(target)
        mime, _ = mimetypes.guess_type(str(target))

        hashes: dict[str, str] = {}
        corruption_warning = ""
        if not is_dir:
            if compute_hashes and st.st_size <= 200 * 1024 * 1024:
                hashes = self.file_hashes(target)
            ext = target.suffix.lower()
            if ext in _MAGIC_SIGNATURES and st.st_size > 0:
                try:
                    head = target.read_bytes()[:16]
                    if not any(head.startswith(sig) for sig in _MAGIC_SIGNATURES[ext]):
                        corruption_warning = f"Header bytes do not match expected `{ext}` format (possibly corrupted or misnamed)."
                except OSError:
                    pass
            elif st.st_size == 0 and ext in _MAGIC_SIGNATURES:
                corruption_warning = f"Zero-byte `{ext}` file (possibly empty/corrupted)."

        return {
            "name": target.name,
            "path": str(target),
            "is_dir": is_dir,
            "extension": "" if is_dir else target.suffix.lower(),
            "mime_type": "directory" if is_dir else (mime or "application/octet-stream"),
            "size": st.st_size,
            "size_human": _human_size(st.st_size),
            "created": _iso_ts(st.st_ctime),
            "modified": _iso_ts(st.st_mtime),
            "accessed": _iso_ts(st.st_atime),
            "hidden": flags["hidden"],
            "readonly": flags["readonly"],
            "access_level": dec.access_level.value,
            "associated_app": "" if is_dir else self.get_associated_app(target.suffix),
            "md5": hashes.get("md5", ""),
            "sha256": hashes.get("sha256", ""),
            "corruption_warning": corruption_warning,
        }

    def folder_stats(self, raw_path: str, *, max_files_scan: int = 15000) -> dict[str, Any]:
        target, _ = self._require("folder_stats", self.resolve_path(raw_path))
        if not target.is_dir():
            raise FileSystemError(f"Directory not found: `{target}`.")

        total_bytes = 0
        file_count = 0
        dir_count = 0
        by_ext: dict[str, dict[str, int]] = {}
        all_files: list[tuple[int, float, str]] = []
        truncated = False

        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if not self._policy.is_path_blocked(str(Path(root) / d))]
            dir_count += len(dirs)
            for fn in files:
                if file_count >= max_files_scan:
                    truncated = True
                    break
                fp = Path(root) / fn
                if self._policy.is_path_blocked(str(fp)):
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                sz = st.st_size
                total_bytes += sz
                file_count += 1
                ext = fp.suffix.lower() or "(no ext)"
                bucket = by_ext.setdefault(ext, {"count": 0, "bytes": 0})
                bucket["count"] += 1
                bucket["bytes"] += sz
                all_files.append((sz, st.st_mtime, str(fp)))
            if truncated:
                break

        largest = sorted(all_files, key=lambda x: x[0], reverse=True)[:10]
        newest = sorted(all_files, key=lambda x: x[1], reverse=True)[:5]
        oldest = sorted(all_files, key=lambda x: x[1])[:5]
        top_exts = sorted(by_ext.items(), key=lambda kv: kv[1]["bytes"], reverse=True)[:10]

        return {
            "path": str(target),
            "total_bytes": total_bytes,
            "total_human": _human_size(total_bytes),
            "file_count": file_count,
            "dir_count": dir_count,
            "truncated": truncated,
            "top_extensions": [
                {"ext": k, "count": v["count"], "size_human": _human_size(v["bytes"])} for k, v in top_exts
            ],
            "largest_files": [{"path": p, "size": s, "size_human": _human_size(s)} for s, _, p in largest],
            "newest_files": [{"path": p, "modified": _iso_ts(t)} for _, t, p in newest],
            "oldest_files": [{"path": p, "modified": _iso_ts(t)} for _, t, p in oldest],
        }

    def storage_report(self, raw_path: str | None = None, *, top_n: int = 8, max_scan_sec: float = 4.0) -> dict[str, Any]:
        """Generate a drive overview + largest subfolders + largest files + cleanup suggestions."""
        drives = self.list_drives()
        target_str = self.resolve_path(raw_path) if raw_path else self._state.cwd
        target, _ = self._require("storage", target_str)
        if not target.is_dir():
            target = target.parent

        sub_sizes: list[tuple[int, str]] = []
        large_files: list[tuple[int, str]] = []
        temp_candidates: list[tuple[int, str]] = []
        deadline = time.monotonic() + max(0.5, float(max_scan_sec))

        try:
            top_entries = list(target.iterdir())
        except OSError:
            top_entries = []

        for entry in top_entries:
            if time.monotonic() > deadline:
                break
            if self._policy.is_path_blocked(str(entry)):
                continue
            if entry.is_file():
                try:
                    sz = entry.stat().st_size
                    large_files.append((sz, str(entry)))
                    if entry.suffix.lower() in {".tmp", ".log", ".bak", ".dmp"}:
                        temp_candidates.append((sz, str(entry)))
                except OSError:
                    continue
            elif entry.is_dir():
                dir_bytes = 0
                scanned = 0
                for root, dirs, files in os.walk(entry):
                    if time.monotonic() > deadline:
                        break
                    dirs[:] = [d for d in dirs if not self._policy.is_path_blocked(str(Path(root) / d))]
                    for fn in files:
                        scanned += 1
                        if scanned > 3000 or time.monotonic() > deadline:
                            break
                        fp = Path(root) / fn
                        try:
                            sz = fp.stat().st_size
                            dir_bytes += sz
                            if sz > 10 * 1024 * 1024:
                                large_files.append((sz, str(fp)))
                            if fp.suffix.lower() in {".tmp", ".bak", ".dmp"}:
                                temp_candidates.append((sz, str(fp)))
                        except OSError:
                            continue
                    if scanned > 3000:
                        break
                sub_sizes.append((dir_bytes, str(entry)))

        sub_sizes.sort(key=lambda x: x[0], reverse=True)
        large_files.sort(key=lambda x: x[0], reverse=True)
        temp_bytes = sum(s for s, _ in temp_candidates)

        return {
            "scope": str(target),
            "drives": drives,
            "low_storage_drives": [d["drive"] for d in drives if d["low_storage"]],
            "largest_folders": [{"path": p, "size": s, "size_human": _human_size(s)} for s, p in sub_sizes[:top_n]],
            "largest_files": [{"path": p, "size": s, "size_human": _human_size(s)} for s, p in large_files[:top_n]],
            "temp_files_count": len(temp_candidates),
            "temp_files_human": _human_size(temp_bytes),
        }
