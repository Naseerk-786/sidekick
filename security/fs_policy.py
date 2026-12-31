"""Centralized Three-Access-Level Filesystem Access Control Engine (tool-layer enforced).

Access Levels:
  - LEVEL_1_ALLOWED (Default): Authorized personal folders (Desktop, Downloads, Documents,
    Pictures, Videos, Music), user project roots, and accessible non-OS data/external drives
    (D:, E:, USB/HDD), subject to native Windows ACLs.
  - LEVEL_2_APPROVAL_REQUIRED (Restricted): Sensitive user folders (private folders, .env dirs,
    individually approved AppData exceptions), exceptional user folders, and all mutating,
    bulk, overwrite, archive, conversion, backup, or Recycle Bin deletion operations.
  - LEVEL_3_BLOCKED (Never access): Protected Windows system directories, Program Files,
    ProgramData, Recovery, System Volume Information, $Recycle.Bin, default AppData, browser
    credential stores, system/user secret vaults, and any symlink/junction escaping into Level 3.
"""

from __future__ import annotations

import os
import re
import time
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Iterable

import psutil
from pydantic import BaseModel, Field

from core.contracts import RiskTier


class AccessLevel(str, Enum):
    """Three-level access policy enforced centrally at the filesystem tool layer."""

    LEVEL_1_ALLOWED = "level_1_allowed"
    LEVEL_2_APPROVAL_REQUIRED = "level_2_approval_required"
    LEVEL_3_BLOCKED = "level_3_blocked"


class FilePolicyDecision(BaseModel):
    """Structured result from FileAccessPolicy.evaluate()."""

    allowed: bool
    access_level: AccessLevel
    risk_tier: RiskTier
    requires_approval: bool = False
    canonical_path: str | None = None
    reason: str
    matched_rule: str = ""
    is_sensitive: bool = False


# Strict Level 3 Windows system directories (never read, write, list, search, modify, or delete).
STRICT_LEVEL3_WIN_PATHS: tuple[str, ...] = (
    r"C:\Windows",
    r"C:\Windows\System32",
    r"C:\Windows\SysWOW64",
    r"C:\Windows\WinSxS",
    r"C:\Windows\SystemApps",
    r"C:\Program Files",
    r"C:\Program Files (x86)",
    r"C:\Program Files\WindowsApps",
    r"C:\ProgramData",
    r"C:\Recovery",
    r"C:\System Volume Information",
    r"C:\$Recycle.Bin",
)

# Protected root-level system folders on ANY drive letter (e.g. D:\$Recycle.Bin, E:\System Volume Information).
PROTECTED_DRIVE_ROOT_DIRS: frozenset[str] = frozenset(
    {
        "$recycle.bin",
        "system volume information",
        "recovery",
        "msocache",
        "perflogs",
        "$windows.~bt",
        "$windows.~ws",
        "config.msi",
    }
)

# Browser credential / profile stores & OS/developer secret stores (Level 3 — Never access).
PROTECTED_SECRET_DIR_MARKERS: tuple[tuple[str, ...], ...] = (
    ("google", "chrome", "user data"),
    ("microsoft", "edge", "user data"),
    ("bravesoftware", "brave-browser", "user data"),
    ("mozilla", "firefox", "profiles"),
    ("opera software", "opera stable"),
    ("vivaldi", "user data"),
    ("microsoft", "credentials"),
    ("microsoft", "protect"),
    ("microsoft", "vault"),
    ("microsoft", "crypto"),
)

PROTECTED_SECRET_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".azure",
    }
)

PROTECTED_SECRET_FILENAMES: frozenset[str] = frozenset(
    {
        "login data",
        "login data for account",
        "cookies",
        "local state",
        "web data",
        "logins.json",
        "key4.db",
        "key3.db",
        "cert9.db",
        "ntuser.dat",
        "usrclass.dat",
        "sam",
        "security",
        "system",
        "pagefile.sys",
        "hiberfil.sys",
        "swapfile.sys",
    }
)

# Operations classified as read-only / non-mutating vs approval-requiring mutations.
READ_OPERATIONS: frozenset[str] = frozenset(
    {
        "navigate",
        "list",
        "read",
        "preview",
        "search",
        "metadata",
        "hash",
        "storage",
        "folder_stats",
        "duplicates",
        "open_explorer",
        "reveal",
        "open_file",
        "open_terminal",
        "file_locks",
        "archive_browse",
        "archive_verify",
        "backup_verify",
        "backup_compare",
        "versions_list",
        "watch_status",
    }
)

APPROVAL_OPERATIONS: frozenset[str] = frozenset(
    {
        "create_file",
        "create_dir",
        "edit",
        "overwrite",
        "rename",
        "copy",
        "move",
        "duplicate",
        "delete_recycle",
        "delete_recursive_recycle",
        "restore_recycle",
        "bulk_rename",
        "bulk_organize",
        "bulk_replace",
        "bulk_delete",
        "bulk_copy",
        "bulk_move",
        "bulk_convert",
        "bulk_attrib",
        "archive_create",
        "archive_extract",
        "convert",
        "backup_create",
        "restore_version",
        "undo",
        "attrib",
        "shortcut",
        "symlink",
        "watch_start",
        "schedule_backup",
    }
)

NEVER_ALLOWED_OPERATIONS: frozenset[str] = frozenset(
    {
        "permanent_delete",
        "wipe_disk",
        "format_disk",
        "take_ownership",
        "chmod_system",
        "elevate_admin",
    }
)

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


def _norm_path(raw: str) -> Path:
    return Path(os.path.expandvars(raw.strip())).resolve(strict=False)


class FileAccessPolicy:
    """Central three-level filesystem access policy enforced before every tool-layer OS call."""

    PERSONAL_FOLDER_NAMES: tuple[str, ...] = (
        "Desktop",
        "Downloads",
        "Documents",
        "Pictures",
        "Videos",
        "Music",
    )

    def __init__(
        self,
        *,
        allowed_roots: list[str] | None = None,
        personal_folders: list[str] | None = None,
        private_folders: list[str] | None = None,
        approved_appdata_exceptions: list[str] | None = None,
        authorized_network_roots: list[str] | None = None,
        extra_blocked_paths: list[str] | None = None,
        allow_dynamic_data_drives: bool = True,
    ) -> None:
        self._allow_dynamic_data_drives = allow_dynamic_data_drives
        self._system_drive = (os.environ.get("SystemDrive") or "C:").upper().rstrip("\\")

        # Level 1 roots: explicit allowed roots + authorized personal user folders
        l1: list[Path] = []
        for r in allowed_roots or ["D:\\"]:
            if r and r.strip():
                l1.append(_norm_path(r))

        if personal_folders is None:
            home = Path(os.path.expandvars("%USERPROFILE%")).resolve(strict=False)
            for name in self.PERSONAL_FOLDER_NAMES:
                cand = (home / name).resolve(strict=False)
                l1.append(cand)
            # Also honor real Windows Shell Folders (e.g. OneDrive-redirected Desktop/Documents/Pictures)
            try:
                from agents.pc_search import discover_windows_shell_folders

                for shell_p in discover_windows_shell_folders().values():
                    l1.append(shell_p.resolve(strict=False))
            except Exception:
                pass
        else:
            for pf in personal_folders:
                if pf and pf.strip():
                    l1.append(_norm_path(pf))

        self._level1_roots: list[Path] = self._dedup_paths(l1)
        self._private_folders: list[Path] = self._dedup_paths(
            [_norm_path(p) for p in (private_folders or []) if p and p.strip()]
        )
        self._session_approved_roots: list[Path] = []
        self._appdata_exceptions: list[Path] = self._dedup_paths(
            [_norm_path(p) for p in (approved_appdata_exceptions or []) if p and p.strip()]
        )
        self._authorized_network_roots: list[str] = [
            p.strip().replace("/", "\\").rstrip("\\").lower()
            for p in (authorized_network_roots or [])
            if p and p.strip().replace("/", "\\").startswith("\\\\")
        ]

        # Level 3 strict system paths (always enforced)
        blocked: list[Path] = [_norm_path(p) for p in STRICT_LEVEL3_WIN_PATHS]
        win_root = os.environ.get("SystemRoot")
        if win_root:
            blocked.append(_norm_path(win_root))
        for env_k in ("ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
            v = os.environ.get(env_k)
            if v:
                blocked.append(_norm_path(v))
        for p in extra_blocked_paths or []:
            if p and p.strip():
                blocked.append(_norm_path(p))
        self._level3_paths: list[Path] = self._dedup_paths(blocked)

        # AppData root (blocked by default unless under individually approved exceptions)
        appdata_roots: list[Path] = []
        home = Path(os.path.expandvars("%USERPROFILE%")).resolve(strict=False)
        appdata_roots.append((home / "AppData").resolve(strict=False))
        for env_k in ("APPDATA", "LOCALAPPDATA"):
            v = os.environ.get(env_k)
            if v:
                appdata_roots.append(_norm_path(v))
        self._appdata_roots: list[Path] = self._dedup_paths(appdata_roots)
        self._user_home: Path = home
        self._dyn_drives_cache: list[Path] = []
        self._dyn_drives_ts: float = 0.0

    @staticmethod
    def _dedup_paths(paths: Iterable[Path]) -> list[Path]:
        seen: set[str] = set()
        out: list[Path] = []
        for p in paths:
            k = str(p).lower()
            if k not in seen:
                seen.add(k)
                out.append(p)
        return out

    def _dynamic_data_drive_roots(self) -> list[Path]:
        """Discover accessible non-OS data & removable USB/HDD drives (cached 15s for fast traversal)."""
        if not self._allow_dynamic_data_drives:
            return []
        now = time.monotonic()
        if self._dyn_drives_ts and (now - self._dyn_drives_ts) < 15.0:
            return list(self._dyn_drives_cache)
        roots: list[Path] = []
        try:
            for part in psutil.disk_partitions(all=False):
                mp = (part.mountpoint or "").strip()
                if not mp:
                    continue
                drive = mp[:2].upper()
                if drive == self._system_drive:
                    continue
                if re.match(r"^[A-Za-z]:\\?$", mp):
                    roots.append(Path(mp).resolve(strict=False))
        except Exception:
            pass
        self._dyn_drives_cache = roots
        self._dyn_drives_ts = now
        return list(roots)

    def get_level1_roots(self) -> list[Path]:
        return self._dedup_paths([*self._level1_roots, *self._dynamic_data_drive_roots()])

    def _check_syntax(self, raw_path: str) -> tuple[bool, str, str, bool]:
        """Validate path syntax against Windows bypass vectors. Returns (ok, expanded, err, is_unc)."""
        if not raw_path or not raw_path.strip():
            return False, "", "Empty path is not permitted.", False
        if "\x00" in raw_path:
            return False, "", "Null bytes are not permitted in paths.", False

        expanded = os.path.expandvars(raw_path.strip().strip("\"'"))
        if not expanded or "\x00" in expanded:
            return False, "", "Expanded path is empty or contains null bytes.", False

        norm = expanded.replace("/", "\\")
        low = norm.lower()

        # Block Win32/NT device & extended namespaces (\\?\, \\.\, \??\)
        if low.startswith(("\\\\?\\", "\\\\.\\", "\\??\\")):
            return False, "", "Device or extended namespace paths (\\\\?\\, \\\\.\\, \\??\\) are blocked (Level 3).", False

        # UNC network paths allowed ONLY if explicitly in authorized_network_roots
        if norm.startswith("\\\\"):
            norm_clean = norm.rstrip("\\").lower()
            for auth_unc in self._authorized_network_roots:
                if norm_clean == auth_unc or norm_clean.startswith(auth_unc + "\\"):
                    return True, norm, "", True
            return False, "", "Unauthorized UNC network path is blocked (Level 3).", True

        # Drive-relative paths & NTFS Alternate Data Streams
        if _DRIVE_PREFIX_RE.match(expanded):
            if len(expanded) == 2 or expanded[2] not in ("\\", "/"):
                return False, "", "Drive-relative paths (e.g. 'D:foo') are not permitted; specify an absolute path.", False
            if ":" in expanded[2:]:
                return False, "", "NTFS Alternate Data Streams (':') are blocked (Level 3).", False
        elif ":" in expanded:
            return False, "", "Unexpected ':' in non-drive path.", False

        if os.name == "nt":
            wp = PureWindowsPath(expanded)
            if not wp.is_absolute() or (wp.drive and not wp.root):
                return False, "", "Relative paths must be resolved to an absolute path before policy evaluation.", False
        else:
            if not Path(expanded).is_absolute():
                return False, "", "Relative paths must be resolved to an absolute path before policy evaluation.", False

        return True, expanded, "", False

    def _check_level3_blocked(self, candidate: Path, *, is_unc: bool = False) -> tuple[bool, str]:
        """Return (is_blocked, reason) if candidate hits ANY Level 3 restricted path, secret store, or escape."""
        cand_str = str(candidate)
        if not is_unc and cand_str.startswith("\\\\"):
            return True, "Resolved symlink/junction target points to an unauthorized UNC or device path (Level 3)."

        # 1. Explicit Level 3 Windows system & protected directories
        for blk in self._level3_paths:
            try:
                if candidate.is_relative_to(blk):
                    return True, f"Access to protected Windows/system directory `{blk}` is strictly blocked (Level 3)."
            except ValueError:
                continue

        # 2. Root-level protected folders on ANY drive ($Recycle.Bin, System Volume Information, Recovery)
        parts_low = [p.lower() for p in candidate.parts]
        if len(parts_low) >= 2 and parts_low[1] in PROTECTED_DRIVE_ROOT_DIRS:
            return True, f"Access to protected drive system folder `{candidate.parts[1]}` is strictly blocked (Level 3)."

        # 3. Protected filenames (browser credential DBs, OS hives)
        if candidate.name.lower() in PROTECTED_SECRET_FILENAMES:
            return True, f"Access to system/browser credential file `{candidate.name}` is strictly blocked (Level 3)."

        # 4. Protected secret directory markers anywhere in path
        for marker in PROTECTED_SECRET_DIR_MARKERS:
            m_len = len(marker)
            for idx in range(0, max(0, len(parts_low) - m_len + 1)):
                if tuple(parts_low[idx : idx + m_len]) == marker:
                    return True, f"Access to browser/Windows credential store `{'/'.join(marker)}` is strictly blocked (Level 3)."

        for seg in parts_low:
            if seg in PROTECTED_SECRET_DIR_NAMES:
                return True, f"Access to secret credential directory `{seg}` is strictly blocked (Level 3)."

        # 5. AppData blocked by default UNLESS under an individually approved exception
        in_appdata = False
        for ad in self._appdata_roots:
            try:
                if candidate.is_relative_to(ad):
                    in_appdata = True
                    break
            except ValueError:
                continue
        if in_appdata:
            for exc in self._appdata_exceptions:
                try:
                    if candidate.is_relative_to(exc):
                        return False, ""
                except ValueError:
                    continue
            return True, "AppData access is blocked by default (Level 3). Add an explicit exception to allow Level 2 access."

        return False, ""

    def _check_symlink_chain_safety(self, raw_expanded: str, *, is_unc: bool = False) -> tuple[bool, str]:
        """Detect symlinks or NTFS junctions along the path whose resolved target escapes into Level 3."""
        raw_p = Path(raw_expanded)
        # Walk existing prefix components to detect reparse points / symlinks pointing into Level 3
        cur = raw_p
        checked: set[str] = set()
        for _ in range(32):
            key = str(cur).lower()
            if key in checked:
                break
            checked.add(key)
            try:
                is_link = cur.is_symlink() or (hasattr(cur, "is_junction") and cur.is_junction())
            except OSError:
                is_link = False
            if is_link:
                try:
                    resolved_link = cur.resolve(strict=False)
                except OSError:
                    return True, "Unable to verify symlink/junction target safely (Level 3)."
                blk, reason = self._check_level3_blocked(resolved_link, is_unc=is_unc)
                if blk:
                    return True, f"Symlink/junction escape into restricted path blocked: {reason}"
            if cur.parent == cur:
                break
            cur = cur.parent
        return False, ""

    def _is_sensitive_user_path(self, candidate: Path) -> tuple[bool, str]:
        """Check whether candidate is in private_folders, approved AppData exception, or contains .env*."""
        for exc in self._appdata_exceptions:
            try:
                if candidate.is_relative_to(exc):
                    return True, f"Individually approved AppData exception `{exc}` (Level 2)"
            except ValueError:
                continue

        for priv in self._private_folders:
            try:
                if candidate.is_relative_to(priv):
                    return True, f"Private user folder `{priv}` (Level 2)"
            except ValueError:
                continue

        if candidate.name.lower() == ".env" or candidate.name.lower().startswith(".env."):
            return True, "Environment secret file `.env*` (Level 2)"

        # Bounded check for .env in current directory
        check_dir = candidate if candidate.is_dir() else candidate.parent
        try:
            if check_dir.is_dir():
                for entry in check_dir.iterdir():
                    low = entry.name.lower()
                    if low == ".env" or low.startswith(".env."):
                        return True, f"Directory contains `.env` secrets (`{check_dir.name}`)"
        except OSError:
            pass

        return False, ""

    def classify_path(self, raw_path: str) -> FilePolicyDecision:
        """Classify a single path into Level 1 (Allowed), Level 2 (Approval Required), or Level 3 (Blocked)."""
        ok_syn, expanded, err, is_unc = self._check_syntax(raw_path)
        if not ok_syn:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                requires_approval=False,
                reason=err,
                matched_rule="unsafe_syntax",
            )

        # Check symlink/junction escapes BEFORE resolution
        link_blk, link_reason = self._check_symlink_chain_safety(expanded, is_unc=is_unc)
        if link_blk:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                requires_approval=False,
                reason=link_reason,
                matched_rule="symlink_junction_escape",
            )

        try:
            candidate = Path(expanded).resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                reason=f"Cannot resolve path `{raw_path}`: {exc}",
                matched_rule="resolve_error",
            )

        # Level 3 strict block check
        is_blk, blk_reason = self._check_level3_blocked(candidate, is_unc=is_unc)
        if is_blk:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                requires_approval=False,
                canonical_path=str(candidate),
                reason=blk_reason,
                matched_rule="level_3_system_or_secret",
            )

        # User-approved session exception for Level 2 folders (never overrides Level 3!)
        for approved_root in self._session_approved_roots:
            try:
                if candidate.is_relative_to(approved_root):
                    return FilePolicyDecision(
                        allowed=True,
                        access_level=AccessLevel.LEVEL_1_ALLOWED,
                        risk_tier=RiskTier.TIER_0_READ_ONLY,
                        requires_approval=False,
                        canonical_path=str(candidate),
                        reason=f"Session-approved user folder under `{approved_root}`.",
                        matched_rule="level_2_session_approved",
                    )
            except ValueError:
                continue

        # Sensitive user path -> Level 2 Approval Required
        sens, sens_reason = self._is_sensitive_user_path(candidate)
        if sens:
            return FilePolicyDecision(
                allowed=True,
                access_level=AccessLevel.LEVEL_2_APPROVAL_REQUIRED,
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                requires_approval=True,
                canonical_path=str(candidate),
                reason=sens_reason,
                matched_rule="level_2_sensitive",
                is_sensitive=True,
            )

        # Authorized network root -> Level 1 Allowed
        if is_unc:
            return FilePolicyDecision(
                allowed=True,
                access_level=AccessLevel.LEVEL_1_ALLOWED,
                risk_tier=RiskTier.TIER_0_READ_ONLY,
                requires_approval=False,
                canonical_path=str(candidate),
                reason="Authorized network location (Level 1).",
                matched_rule="level_1_network",
            )

        # Level 1 roots (personal folders + D:\ + accessible non-OS data/external drives)
        for root in self.get_level1_roots():
            try:
                if candidate.is_relative_to(root):
                    return FilePolicyDecision(
                        allowed=True,
                        access_level=AccessLevel.LEVEL_1_ALLOWED,
                        risk_tier=RiskTier.TIER_0_READ_ONLY,
                        requires_approval=False,
                        canonical_path=str(candidate),
                        reason=f"Authorized Level 1 location under `{root}`.",
                        matched_rule="level_1_root",
                    )
            except ValueError:
                continue

        # Exceptional non-system user folder under %USERPROFILE% -> Level 2 Approval Required
        try:
            if candidate.is_relative_to(self._user_home):
                return FilePolicyDecision(
                    allowed=True,
                    access_level=AccessLevel.LEVEL_2_APPROVAL_REQUIRED,
                    risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                    requires_approval=True,
                    canonical_path=str(candidate),
                    reason=f"Exceptional user directory `{candidate}` outside default Level 1 folders requires approval (Level 2).",
                    matched_rule="level_2_exceptional_user_dir",
                )
        except ValueError:
            pass

        # Anything else on C:\ root (outside %USERPROFILE% and outside explicit Level 1 roots) -> Level 3 Blocked!
        if candidate.drive.upper() == self._system_drive:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                requires_approval=False,
                canonical_path=str(candidate),
                reason=f"System drive path `{candidate}` outside authorized personal folders is blocked (Level 3).",
                matched_rule="level_3_system_drive_root",
            )

        # Non-system drive not currently mounted in psutil (e.g. disconnected drive) -> Level 2 approval / fail cleanly
        return FilePolicyDecision(
            allowed=True,
            access_level=AccessLevel.LEVEL_2_APPROVAL_REQUIRED,
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            requires_approval=True,
            canonical_path=str(candidate),
            reason=f"External or non-standard path `{candidate}` requires explicit approval (Level 2).",
            matched_rule="level_2_unlisted_drive",
        )

    def grant_session_folder_access(self, raw_path: str) -> tuple[bool, str]:
        """Grant scoped session access for a Level 2 user folder after explicit user confirmation.

        Strictly refuses Level 3 OS system, credential, or secret paths.
        """
        dec = self.classify_path(raw_path)
        if dec.access_level == AccessLevel.LEVEL_3_BLOCKED or not dec.canonical_path:
            return False, (
                dec.reason
                or "Blocked by Level 3 OS & Credential protection — system folders cannot be unlocked."
            )
        target = Path(dec.canonical_path)
        root = target if target.is_dir() else target.parent
        if root not in self._session_approved_roots:
            self._session_approved_roots.append(root)
        return True, f"Session access allowed for `{root}`."

    def evaluate(
        self,
        operation: str,
        raw_path: str,
        *,
        is_bulk: bool = False,
        is_overwrite: bool = False,
        is_recursive_delete: bool = False,
    ) -> FilePolicyDecision:
        """Central tool-layer gate: checks both path access level AND operation sensitivity."""
        op = operation.strip().lower()
        if op in NEVER_ALLOWED_OPERATIONS:
            return FilePolicyDecision(
                allowed=False,
                access_level=AccessLevel.LEVEL_3_BLOCKED,
                risk_tier=RiskTier.TIER_2_DENIED,
                requires_approval=False,
                reason=f"Operation `{op}` is permanently prohibited by Sidekick security policy (Level 3).",
                matched_rule="level_3_prohibited_op",
            )

        path_dec = self.classify_path(raw_path)
        if not path_dec.allowed or path_dec.access_level == AccessLevel.LEVEL_3_BLOCKED:
            return path_dec

        # Any mutating, bulk, overwrite, or recursive-delete operation escalates to Level 2 Approval Required
        if op in APPROVAL_OPERATIONS or is_bulk or is_overwrite or is_recursive_delete:
            tags: list[str] = [op]
            if is_bulk:
                tags.append("bulk")
            if is_overwrite:
                tags.append("overwrite")
            if is_recursive_delete:
                tags.append("recursive_recycle")
            return FilePolicyDecision(
                allowed=True,
                access_level=AccessLevel.LEVEL_2_APPROVAL_REQUIRED,
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                requires_approval=True,
                canonical_path=path_dec.canonical_path,
                reason=f"Operation `{', '.join(tags)}` on `{path_dec.canonical_path}` requires user approval (Level 2).",
                matched_rule=f"level_2_op:{op}",
                is_sensitive=path_dec.is_sensitive,
            )

        if op in READ_OPERATIONS:
            return path_dec

        # Unknown operation fails closed
        return FilePolicyDecision(
            allowed=False,
            access_level=AccessLevel.LEVEL_3_BLOCKED,
            risk_tier=RiskTier.TIER_2_DENIED,
            requires_approval=False,
            canonical_path=path_dec.canonical_path,
            reason=f"Unrecognized filesystem operation `{op}` is blocked (fail-closed).",
            matched_rule="level_3_unknown_op",
        )

    def is_path_blocked(self, raw_path: str) -> bool:
        """Fast helper used during recursive directory traversal to skip Level 3 dirs/links."""
        ok_syn, expanded, _err, is_unc = self._check_syntax(raw_path)
        if not ok_syn:
            return True
        p = Path(expanded)
        try:
            is_link = p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction())
        except OSError:
            is_link = False
        if is_link:
            link_blk, _ = self._check_symlink_chain_safety(expanded, is_unc=is_unc)
            if link_blk:
                return True
        try:
            cand = p.resolve(strict=False)
        except OSError:
            return True
        blk, _ = self._check_level3_blocked(cand, is_unc=is_unc)
        return blk

    def get_policy_summary(self) -> dict[str, object]:
        """Return a structured summary of Level 1, Level 2, and Level 3 rules for UI/status."""
        return {
            "level_1_allowed_roots": [str(p) for p in self.get_level1_roots()],
            "level_2_sensitive_folders": [str(p) for p in self._private_folders],
            "level_2_appdata_exceptions": [str(p) for p in self._appdata_exceptions],
            "level_2_rules": [
                "Sensitive user folders (.env, private folders, approved AppData exceptions)",
                "All file edits, overwrites, moves, copies, renames, archives, conversions & backups",
                "Bulk operations & recursive Recycle Bin deletions (with preview & undo)",
            ],
            "level_3_blocked_paths": [str(p) for p in self._level3_paths[:12]],
            "level_3_extra_guards": [
                "Default AppData blocked",
                "Browser credential stores (Chrome/Edge/Brave/Firefox) & OS/.ssh/.aws secrets blocked",
                "Symlink & NTFS junction escapes into Level 3 blocked",
                "No permanent silent deletion (Recycle Bin only) & no automatic UAC/admin elevation",
            ],
        }
