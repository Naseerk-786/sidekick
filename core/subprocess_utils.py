"""Centralized Windows-safe hidden subprocess helpers to prevent blank Terminal popups."""

from __future__ import annotations

import subprocess
import sys
from typing import Any


def hidden_subprocess_kwargs(*, new_process_group: bool = False) -> dict[str, Any]:
    """Return Windows subprocess kwargs that guarantee zero visible console / Terminal windows.

    Never combines ``CREATE_NO_WINDOW`` with ``DETACHED_PROCESS`` (which Win32 ``CreateProcess``
    documents as mutually exclusive and which can spawn blank Windows 11 Terminal windows).
    """
    if sys.platform != "win32":
        return {}

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if new_process_group:
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    startupinfo.wShowWindow = 0  # SW_HIDE

    return {
        "creationflags": flags,
        "startupinfo": startupinfo,
    }


def hidden_creation_flags(*, new_process_group: bool = False) -> int:
    """Return Windows CREATE_NO_WINDOW flags without mutually-exclusive DETACHED_PROCESS."""
    if sys.platform != "win32":
        return 0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if new_process_group:
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return flags
