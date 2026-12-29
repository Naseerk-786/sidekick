"""Tiered HITL PolicyEngine and canonical filesystem, app, file, and URL policy enforcement."""

from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

from pydantic import BaseModel

from core.contracts import RiskTier

# Administrative, disk, registry, and destructive binaries hard-denied in Tier 2.
BLOCKED_APP_NAMES: set[str] = {
    "format",
    "format.com",
    "format.exe",
    "diskpart",
    "diskpart.exe",
    "regedit",
    "regedit.exe",
    "regedt32",
    "regedt32.exe",
    "reg",
    "reg.exe",
    "bcdedit",
    "bcdedit.exe",
    "cipher",
    "cipher.exe",
    "shutdown",
    "shutdown.exe",
    "del",
    "erase",
    "rmdir",
    "rd",
    "takeown",
    "takeown.exe",
    "icacls",
    "icacls.exe",
    "vssadmin",
    "vssadmin.exe",
    "wbadmin",
    "wbadmin.exe",
    "wmic",
    "wmic.exe",
    "taskkill",
    "taskkill.exe",
    "sfc",
    "sfc.exe",
    "dism",
    "dism.exe",
    "chkdsk",
    "chkdsk.exe",
    "netsh",
    "netsh.exe",
    "sc",
    "sc.exe",
    "runas",
    "runas.exe",
    # Script/binary Living-off-the-Land (LOLBin) launchers that execute arbitrary payloads
    "mshta",
    "mshta.exe",
    "wscript",
    "wscript.exe",
    "cscript",
    "cscript.exe",
    "rundll32",
    "rundll32.exe",
    "regsvr32",
    "regsvr32.exe",
    "certutil",
    "certutil.exe",
    "bitsadmin",
    "bitsadmin.exe",
    "msiexec",
    "msiexec.exe",
    "schtasks",
    "schtasks.exe",
    "fsutil",
    "fsutil.exe",
    "wevtutil",
    "wevtutil.exe",
    "pnputil",
    "pnputil.exe",
    "subst",
    "subst.exe",
    "mountvol",
    "mountvol.exe",
    "manage-bde",
    "manage-bde.exe",
    "bdehdcfg",
    "bdehdcfg.exe",
    "net",
    "net.exe",
    "net1",
    "net1.exe",
}


class PolicyDecision(BaseModel):
    """Result of evaluating an action against Sidekick's security rules."""

    allowed: bool
    tier: RiskTier
    reason: str
    canonical_path: str | None = None
    is_private: bool = False


class PolicyEngine:
    """Enforces canonical path allowlists, privacy locks, and Tier 0/1/2 autonomy."""

    READ_ONLY_ACTIONS = {"scan_tree", "advise_structure", "git_status", "git_diff", "git_log"}
    EXISTING_LAUNCH_ACTIONS = {"launch_ide_existing"}
    CONFIRM_ACTIONS = {
        "create_dir",
        "create_file",
        "scaffold",
        "rename_path",
        "launch_ide",
        "insert_text",
        "github_git_push",
        "github_git_pull",
        "github_publish_folder",
        "github_repo_clone",
        "github_commit_push",
        "github_branch_switch",
        "github_create_gist",
    }
    WRITE_ACTIONS = {
        "create_dir",
        "create_file",
        "scaffold",
        "rename_path",
        "github_publish_folder",
        "github_repo_clone",
        "github_commit_push",
        "github_branch_switch",
    }
    DESTRUCTIVE_ACTIONS = {
        "delete_file",
        "delete_dir",
        "rm",
        "rmdir",
        "unlink",
        "format_disk",
        "shell_exec",
        "exec",
        "run_command",
        "overwrite_file",
        "kill_process",
        "git_push",
        "git_reset",
        "git_commit",
        "git_checkout",
        "git_clean",
        "git_rebase",
        "git_merge",
    }

    # Tier 0 safe document, code, data, and image file extensions inside allowed_roots.
    SAFE_FILE_EXTENSIONS = {
        ".md",
        ".markdown",
        ".rst",
        ".pdf",
        ".txt",
        ".log",
        ".py",
        ".pyi",
        ".json",
        ".jsonl",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".ipynb",
        ".csv",
        ".tsv",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".svg",
        ".ico",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".ts",
        ".tsx",
        ".jsx",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".rs",
        ".go",
        ".java",
        ".sql",
        ".xml",
        ".docx",
        ".xlsx",
        ".pptx",
        ".mp3",
        ".wav",
        ".flac",
        ".m4a",
        ".ogg",
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
    }

    # Tier 1 mandatory confirmation extensions (executable, script, shortcut, installer).
    CONFIRM_FILE_EXTENSIONS = {
        ".bat",
        ".cmd",
        ".ps1",
        ".psm1",
        ".psd1",
        ".exe",
        ".msi",
        ".msp",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".lnk",
        ".scr",
        ".com",
        ".pif",
        ".hta",
        ".cpl",
        ".msc",
        ".reg",
        ".jar",
        ".pyw",
    }

    ALLOWED_URL_SCHEMES = {"http", "https"}
    LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
    SAFE_DEEP_LINK_PREFIXES = (
        "spotify:search:",
        "spotify:track:",
        "spotify:playlist:",
        "spotify:album:",
        "spotify:artist:",
        "ms-settings:",
    )

    _DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

    def __init__(
        self,
        allowed_roots: list[str],
        private_folders: list[str] | None = None,
        read_roots: list[str] | None = None,
        blocked_write_roots: list[str] | None = None,
    ) -> None:
        self._allowed_roots = [self._canonicalize(root) for root in allowed_roots if root and root.strip()]
        self._read_roots = [self._canonicalize(root) for root in (read_roots or []) if root and root.strip()]
        self._blocked_write_roots = [
            self._canonicalize(root) for root in (blocked_write_roots or []) if root and root.strip()
        ]
        self._private_folders = [
            self._canonicalize(p) for p in (private_folders or []) if p and p.strip()
        ]

    @staticmethod
    def _canonicalize(raw_path: str) -> Path:
        """Expand environment variables and resolve symlinks/relative segments."""
        expanded = os.path.expandvars(raw_path.strip())
        return Path(expanded).resolve()

    @classmethod
    def _check_unsafe_syntax(cls, raw_path: str) -> tuple[bool, str, str]:
        """Validate raw path syntax against Windows bypass vectors before resolution."""
        if not raw_path or not raw_path.strip():
            return False, "", "Empty path is not allowed."
        if "\x00" in raw_path:
            return False, "", "Null bytes are not permitted in paths."

        expanded = os.path.expandvars(raw_path.strip())
        if not expanded or "\x00" in expanded:
            return False, "", "Expanded path is empty or contains null bytes."

        norm = expanded.replace("/", "\\")
        lower_norm = norm.lower()

        # Block Win32/NT device & extended-length namespace prefixes (\\?\, \\.\, \??\)
        if lower_norm.startswith(("\\\\?\\", "\\\\.\\", "\\??\\")):
            return (
                False,
                "",
                "Extended or device namespace paths (\\\\?\\, \\\\.\\, \\??\\) are not permitted.",
            )

        # Block UNC network paths (\\server\share or //server/share)
        if norm.startswith("\\\\"):
            return False, "", "UNC network paths are not permitted."

        # Block drive-relative paths (e.g. 'D:foo' or 'D:') and NTFS Alternate Data Streams
        if cls._DRIVE_PREFIX_RE.match(expanded):
            if len(expanded) == 2 or expanded[2] not in ("\\", "/"):
                return (
                    False,
                    "",
                    "Drive-relative paths (e.g. 'D:foo') are not permitted; specify an absolute path.",
                )
            if ":" in expanded[2:]:
                return False, "", "NTFS Alternate Data Streams (':') are not permitted."
        elif ":" in expanded:
            return False, "", "Unexpected ':' in non-drive path."

        # Require an explicit anchored/absolute path so resolution never depends on mutable CWD
        win_pure = PureWindowsPath(expanded)
        if os.name == "nt":
            if not win_pure.is_absolute() or (win_pure.drive and not win_pure.root):
                return False, "", "Relative paths are not permitted; specify an absolute path."
        else:
            if not Path(expanded).is_absolute():
                return False, "", "Relative paths are not permitted; specify an absolute path."

        return True, expanded, ""

    def validate_path(self, raw_path: str, *, allow_read_roots: bool = False) -> tuple[bool, Path | None, str]:
        """Verify raw_path is syntactically safe and resolves inside an allowlisted (or read) root."""
        ok_syntax, expanded, err_msg = self._check_unsafe_syntax(raw_path)
        if not ok_syntax:
            return False, None, err_msg

        try:
            candidate = Path(expanded).resolve()
        except (OSError, RuntimeError) as exc:
            return False, None, f"Invalid path: {exc}"

        # Guard against symlinks/junctions resolving onto UNC or \\?\ targets
        cand_str = str(candidate)
        if cand_str.startswith("\\\\"):
            return False, candidate, "Resolved target points to an unpermitted UNC or device path."

        # Hard-block Windows OS system directories even if a broad read_root is ever configured
        win_dir = Path(os.environ.get("SystemRoot", "C:\\Windows")).resolve()
        try:
            if candidate.is_relative_to(win_dir):
                return False, candidate, f"System path '{candidate}' is outside allowlisted roots."
        except ValueError:
            pass

        roots_to_check = list(self._allowed_roots)
        if allow_read_roots:
            roots_to_check.extend(self._read_roots)

        for root in roots_to_check:
            try:
                if candidate.is_relative_to(root):
                    return True, candidate, f"Within allowlisted root {root}"
            except ValueError:
                continue

        return False, candidate, f"Path '{candidate}' is outside allowlisted roots."

    @staticmethod
    def _dir_contains_env_file(directory: Path) -> bool:
        try:
            if not directory.is_dir():
                return False
            for entry in directory.iterdir():
                if entry.name == ".env" or entry.name.startswith(".env."):
                    if entry.is_file() or entry.is_symlink():
                        return True
        except OSError:
            return True
        return False

    def is_private_path(self, raw_path: str | None) -> bool:
        """Check if a path is in private_folders or inside any directory with .env* files."""
        if not raw_path:
            return False

        ok_syntax, expanded, _ = self._check_unsafe_syntax(raw_path)
        if not ok_syntax:
            return True

        try:
            candidate = Path(expanded).resolve()
        except (OSError, RuntimeError):
            return True

        for priv in self._private_folders:
            try:
                if candidate.is_relative_to(priv):
                    return True
            except ValueError:
                continue

        if candidate.name == ".env" or candidate.name.startswith(".env."):
            return True

        # Find matching allowlisted root to bound ancestor walking cleanly
        matching_root: Path | None = None
        for root in self._allowed_roots:
            try:
                if candidate.is_relative_to(root):
                    matching_root = root
                    break
            except ValueError:
                continue

        current = candidate
        while True:
            if current.exists() and current.is_dir() and self._dir_contains_env_file(current):
                return True
            if matching_root is not None and current == matching_root:
                break
            if current.parent == current:
                break
            if matching_root is None and current != candidate and not current.exists():
                current = current.parent
                continue
            current = current.parent
            if matching_root is not None:
                try:
                    if not current.is_relative_to(matching_root):
                        break
                except ValueError:
                    break

        return False

    @classmethod
    def _evaluate_launch_app(cls, raw_app: str | None) -> PolicyDecision:
        """Evaluate standalone application launch (Tier 0 safe app vs Tier 2 blocked admin utility)."""
        if not raw_app or not raw_app.strip():
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Application name is empty.",
            )
        cleaned = raw_app.strip().strip("\"'")
        if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Control characters or null bytes are not permitted in application targets.",
            )

        lower = cleaned.lower()
        name = Path(cleaned).name.lower()
        stem = Path(cleaned).stem.lower()
        first_tok = lower.split()[0] if lower.split() else ""
        first_stem = Path(first_tok).stem.lower() if first_tok else ""
        norm_token = re.sub(r"[^a-z0-9]+", " ", stem).strip()

        if any(
            tok in BLOCKED_APP_NAMES
            for tok in (lower, name, stem, first_tok, first_stem, norm_token)
            if tok
        ):
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Launching administrative or destructive utility '{cleaned}' is denied (Tier 2).",
                canonical_path=cleaned,
            )

        suffix = Path(cleaned.rstrip(". ")).suffix.lower()
        blocked_script_exts = cls.CONFIRM_FILE_EXTENSIONS - {".exe", ".lnk"}
        if suffix in blocked_script_exts:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Script/installer '{cleaned}' cannot auto-launch via launch_app; use open_file confirmation.",
                canonical_path=cleaned,
            )
        if suffix == ".lnk":
            trusted = False
            try:
                resolved_lnk = Path(cleaned).resolve()
                for env_key in ("APPDATA", "PROGRAMDATA"):
                    base = os.environ.get(env_key)
                    if base:
                        root = (Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs").resolve()
                        if resolved_lnk.is_relative_to(root):
                            trusted = True
                            break
            except (OSError, ValueError):
                trusted = False
            if not trusted:
                return PolicyDecision(
                    allowed=False,
                    tier=RiskTier.TIER_2_DENIED,
                    reason=f"Untrusted shortcut '{cleaned}' outside Start Menu cannot auto-launch via launch_app.",
                    canonical_path=cleaned,
                )

        return PolicyDecision(
            allowed=True,
            tier=RiskTier.TIER_0_READ_ONLY,
            reason=f"Standalone launch of safe application '{cleaned}' (Tier 0).",
            canonical_path=cleaned,
        )

    @classmethod
    def _evaluate_open_url(cls, raw_url: str | None) -> PolicyDecision:
        """Evaluate URL launch: http/https only; Tier 0 localhost, Tier 1 external, Tier 2 unsafe schemes."""
        if not raw_url or not raw_url.strip():
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Empty URL is not permitted.",
            )
        cleaned = raw_url.strip()
        if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned) or any(ch.isspace() for ch in cleaned):
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Control characters or whitespace are not permitted in URLs.",
                canonical_path=cleaned,
            )
        if '"' in cleaned or "'" in cleaned:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Quotes are not permitted in URL targets.",
                canonical_path=cleaned,
            )

        try:
            parsed = urlsplit(cleaned)
            _ = parsed.port  # Validates numeric port range 0..65535 if port is present
        except ValueError as exc:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Malformed URL: {exc}",
                canonical_path=cleaned,
            )

        scheme = (parsed.scheme or "").lower()
        if scheme not in cls.ALLOWED_URL_SCHEMES:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"URL scheme '{scheme or 'none'}' is denied (Tier 2); only http:// and https:// are allowed.",
                canonical_path=cleaned,
            )

        if not parsed.netloc or not parsed.hostname:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="URL must specify a valid hostname.",
                canonical_path=cleaned,
            )

        if "\\" in parsed.netloc:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Backslashes in URL authority/hostname are denied.",
                canonical_path=cleaned,
            )

        if parsed.username or parsed.password:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Embedded credentials in URLs are denied to prevent authority spoofing.",
                canonical_path=cleaned,
            )

        host = parsed.hostname.lower()
        if host in cls.LOOPBACK_HOSTS:
            return PolicyDecision(
                allowed=True,
                tier=RiskTier.TIER_0_READ_ONLY,
                reason=f"Local loopback URL ({host}) allowed (Tier 0).",
                canonical_path=cleaned,
            )

        return PolicyDecision(
            allowed=True,
            tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            reason=f"Opening external URL ({host}) requires 1-click user confirmation (Tier 1).",
            canonical_path=cleaned,
        )

    @classmethod
    def _evaluate_deep_link(cls, raw_uri: str | None) -> PolicyDecision:
        """Evaluate whitelisted app deep-link URIs (e.g. spotify:search:<query>, ms-settings:)."""
        if not raw_uri or not raw_uri.strip():
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Empty deep-link URI is not permitted.",
            )
        cleaned = raw_uri.strip()
        if (
            "\x00" in cleaned
            or any(ord(ch) < 32 for ch in cleaned)
            or any(ch.isspace() for ch in cleaned)
            or '"' in cleaned
            or "'" in cleaned
            or "`" in cleaned
            or "|" in cleaned
            or "&" in cleaned
            or ";" in cleaned
        ):
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason="Unsafe characters or whitespace are not permitted in deep-link URIs.",
                canonical_path=cleaned,
            )
        lower = cleaned.lower()
        if not any(lower.startswith(prefix) for prefix in cls.SAFE_DEEP_LINK_PREFIXES):
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Deep-link URI '{cleaned}' is not in the safe whitelist (Tier 2).",
                canonical_path=cleaned,
            )
        return PolicyDecision(
            allowed=True,
            tier=RiskTier.TIER_0_READ_ONLY,
            reason="Whitelisted application deep-link URI allowed (Tier 0).",
            canonical_path=cleaned,
        )

    def evaluate_action(self, action_kind: str, target_path: str | None = None) -> PolicyDecision:
        """Classify an action into Tier 0 (auto), Tier 1 (confirm), or Tier 2 (deny)."""
        if action_kind in self.DESTRUCTIVE_ACTIONS:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Destructive or unguarded action '{action_kind}' is explicitly denied (Tier 2).",
                canonical_path=target_path,
            )

        if action_kind == "insert_text":
            return PolicyDecision(
                allowed=True,
                tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                reason="Inserting text into an active application requires explicit confirmation.",
                canonical_path=target_path,
            )

        if action_kind == "launch_app":
            return self._evaluate_launch_app(target_path)

        if action_kind == "open_url":
            return self._evaluate_open_url(target_path)

        if action_kind == "open_deep_link":
            return self._evaluate_deep_link(target_path)

        if target_path is None:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Action '{action_kind}' requires a valid target path.",
            )

        allow_read = action_kind in {"open_file", "launch_ide_existing", "scan_tree"}
        in_scope, resolved, scope_msg = self.validate_path(target_path, allow_read_roots=allow_read)
        if not in_scope or resolved is None:
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=scope_msg,
                canonical_path=str(resolved) if resolved else None,
            )

        private = self.is_private_path(str(resolved))

        if action_kind == "open_file":
            if not resolved.exists() or not resolved.is_file():
                return PolicyDecision(
                    allowed=False,
                    tier=RiskTier.TIER_2_DENIED,
                    reason=f"Target file does not exist: {resolved}",
                    canonical_path=str(resolved),
                    is_private=private,
                )
            raw_clean = target_path.strip().rstrip(". ")
            raw_ext = Path(raw_clean).suffix.lower()
            resolved_ext = resolved.suffix.lower()
            if raw_ext in self.CONFIRM_FILE_EXTENSIONS or resolved_ext in self.CONFIRM_FILE_EXTENSIONS:
                return PolicyDecision(
                    allowed=True,
                    tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                    reason=(
                        f"Executable or script file '{resolved.name}' requires mandatory "
                        "1-click user confirmation before opening (Tier 1)."
                    ),
                    canonical_path=str(resolved),
                    is_private=private,
                )
            if resolved_ext in self.SAFE_FILE_EXTENSIONS:
                return PolicyDecision(
                    allowed=True,
                    tier=RiskTier.TIER_0_READ_ONLY,
                    reason=f"Opening allowlisted document/code/media file '{resolved.name}' (Tier 0).",
                    canonical_path=str(resolved),
                    is_private=private,
                )
            return PolicyDecision(
                allowed=True,
                tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                reason=f"Unlisted file extension '{resolved_ext or 'none'}' requires user confirmation (Tier 1).",
                canonical_path=str(resolved),
                is_private=private,
            )

        if action_kind in self.READ_ONLY_ACTIONS:
            return PolicyDecision(
                allowed=True,
                tier=RiskTier.TIER_0_READ_ONLY,
                reason="Read-only inspection within allowlisted scope.",
                canonical_path=str(resolved),
                is_private=private,
            )

        if action_kind in self.EXISTING_LAUNCH_ACTIONS:
            if resolved.exists() and resolved.is_dir():
                return PolicyDecision(
                    allowed=True,
                    tier=RiskTier.TIER_0_READ_ONLY,
                    reason="Launching IDE on existing allowlisted directory (Tier 0).",
                    canonical_path=str(resolved),
                    is_private=private,
                )
            return PolicyDecision(
                allowed=False,
                tier=RiskTier.TIER_2_DENIED,
                reason=f"Target directory does not exist: {resolved}",
                canonical_path=str(resolved),
                is_private=private,
            )

        if action_kind in self.CONFIRM_ACTIONS:
            if action_kind in self.WRITE_ACTIONS:
                for b_root in self._blocked_write_roots:
                    try:
                        if resolved.is_relative_to(b_root):
                            return PolicyDecision(
                                allowed=False,
                                tier=RiskTier.TIER_2_DENIED,
                                reason=(
                                    f"Writing to protected drive/root '{b_root}' is denied (Tier 2); "
                                    "workspace write actions are scoped to D:\\."
                                ),
                                canonical_path=str(resolved),
                                is_private=private,
                            )
                    except ValueError:
                        continue

            if action_kind in {"create_dir", "scaffold"} and resolved.exists() and not resolved.is_dir():
                return PolicyDecision(
                    allowed=False,
                    tier=RiskTier.TIER_2_DENIED,
                    reason=f"Target path already exists as a file: {resolved}",
                    canonical_path=str(resolved),
                    is_private=private,
                )
            if action_kind == "create_file":
                if resolved.exists():
                    return PolicyDecision(
                        allowed=False,
                        tier=RiskTier.TIER_2_DENIED,
                        reason=f"Target file already exists (refusing to overwrite): {resolved}",
                        canonical_path=str(resolved),
                        is_private=private,
                    )
                if resolved.suffix.lower() in self.CONFIRM_FILE_EXTENSIONS:
                    return PolicyDecision(
                        allowed=False,
                        tier=RiskTier.TIER_2_DENIED,
                        reason=f"Creating executable or script files ('{resolved.suffix}') is denied (Tier 2).",
                        canonical_path=str(resolved),
                        is_private=private,
                    )
            if action_kind == "rename_path" and not resolved.exists():
                return PolicyDecision(
                    allowed=False,
                    tier=RiskTier.TIER_2_DENIED,
                    reason=f"Source path to rename does not exist: {resolved}",
                    canonical_path=str(resolved),
                    is_private=private,
                )
            return PolicyDecision(
                allowed=True,
                tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                reason="Filesystem mutation or action requires 1-click user confirmation.",
                canonical_path=str(resolved),
                is_private=private,
            )

        return PolicyDecision(
            allowed=False,
            tier=RiskTier.TIER_2_DENIED,
            reason=f"Action '{action_kind}' is not whitelisted by PolicyEngine.",
            canonical_path=str(resolved),
            is_private=private,
        )
