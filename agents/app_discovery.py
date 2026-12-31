"""Pure-stdlib Windows application discovery and fuzzy alias resolution catalog."""

from __future__ import annotations

import difflib
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Literal

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore[assignment]

from pydantic import BaseModel, Field

from security.policy_engine import BLOCKED_APP_NAMES as BLOCKED_ADMIN_BINARIES

# Noise binaries, runtimes, uninstallers, MCP servers, and background services skipped during scans.
_IGNORED_BINARY_PATTERNS = re.compile(
    r"(^unins\d*(?:\.exe)?$|^uninst(?:all)?|uninstall|updater?(?:\.exe)?$|updatemanager|crashpad|helper|setup|installer|"
    r"ssh-askpass|ssh-proxy|chrome-native-host|command-runner|make-data-folder|elevatedft|"
    r"actionsmcphost|createdump|vc_?redist|mcp[_-]?server|shellmcpservers|webview2|"
    r"clicktorun|maintenanceservice|mdnsresponder|nvcontainer|nvfvsdk|xboxservice|"
    r"adminserver$|packagemanager.*server$|rawinputproxy|autostarter|shellext|licensemanager|"
    r"uhssvc|uihost|storpsctl|mssense|wabmig|wmprph|oalinst|npfinstall|syspin|iediagcmd|"
    r"lghub_agent|sso_handler|browsersubprocess|darkmodecheck|diagnostic_tool|aqauserps|"
    r"msoadfsb|msoasb|msoxmled|skypeserver|spotify_cli|desktopstickereditor|"
    r"ms-teams_ac|tabtip|senseoverlay|planet9[_\s]?stub|autop5|ldbrst|logo_digital_music|"
    r"mc-launch|imagingdevices|integratedoffice|windowsdesktop-runtime|xboxpcappce)",
    flags=re.I,
)

# Subpaths belonging to Windows package caches, uninstallers, telemetry, or vendor background agents.
_IGNORED_INSTALL_PATH_FRAGMENTS: tuple[str, ...] = (
    "\\package cache\\",
    "\\uninst\\",
    "\\uninstall\\",
    "\\prerequisites\\",
    "\\clicktorun\\",
    "\\edgewebview\\",
    "\\windows defender",
    "\\microsoft update health tools\\",
    "\\microsoft gameinput\\",
    "\\bonjour\\",
    "\\nvcontainer\\",
    "\\frameviewsdk\\",
    "\\acerccagent\\",
    "\\acer\\care center\\",
    "\\acer\\jumpstart",
    "\\acer\\acer jumpstart\\",
    "\\acer\\expressvpn\\",
    "\\mcafee\\webadvisor\\",
    "\\mcafee\\wps\\",
    "\\internet explorer\\",
    "\\windows mail\\",
    "\\windows photo viewer\\",
)

# Low-value CLI shims or obscure single/two-letter helper binaries skipped during Program Files / WindowsApps scans.
_IGNORED_DISCOVERY_STEMS: set[str] = {
    "7z",
    "dotnet",
    "node",
    "git-cmd",
    "winget",
    "python",
    "python3",
    "pip",
    "gethelp",
    "pbrush",
    "browser",
    "launcher",
    "fub",
    "ig",
    "ur",
    "wns",
    "wab",
    "wall",
    "olk",
    "store",
    "visualassist",
    "copilotapp",
    "dism",
    "usbstick",
    "wmlaunch",
}

# Registry Uninstall DisplayNames for runtimes, redistributables, installers, or OS metadata stubs.
_IGNORED_DISPLAY_NAME_PATTERNS = re.compile(
    r"(\bredistributable\b|\bdesktop\s+runtime\b|\bwebview2\s+runtime\b|\binstaller\b|"
    r"\bupdate\s+health\b|\btaskbar\s+icons\b|\bmaintenance\s+service\b|"
    r"\bprerequisite\b|\bmcp\s*server\b|^python\s+\d|^microsoft\s+365\s+-|"
    r"^microsoft\s+onenote\s+-|^gethelp$|^openal$)",
    flags=re.I,
)

_IGNORED_START_MENU_DIRS = {
    "administrative tools",
    "system tools",
    "maintenance",
    "startup",
    "accessibility",
    "sdk",
    "utilities",
    "microsoft office tools",
}

# Start Menu documentation, release notes, manuals, SDK references, and DOS helper shortcuts.
_IGNORED_START_MENU_NAME_PATTERNS = re.compile(
    r"(\bprivate\s+browsing\b|\badministrative\b|\breadme\b|\bwhat(?:'?s|\s+is)\s+new\b|"
    r"\brelease\s+notes\b|\buser\s+guide\b|\bdocumentation\b|\bmanual(?:s)?\b|\bmodule\s+docs\b|"
    r"\breference\b|\bhelp$|\bsamples$|^install\s+|^uninstall\s+|^launch\s+[a-z0-9_]+\.exe$|"
    r"\bdocuments$|\bshare\s+config$|\bcbp2make$|\(x86\)$|\blanguage\s+preferences\b|"
    r"\boverlay\s+host\b|\bwith\s+console\b|\bcommand\s+prompt$|\bise\s+\d)",
    flags=re.I,
)

# Canonical app_id -> friendly display name & common user aliases.
WELL_KNOWN_APPS: dict[str, tuple[str, list[str]]] = {
    "antigravity": ("Antigravity IDE", ["antigravity", "antigravity ide", "agy"]),
    "vscode": (
        "Visual Studio Code",
        ["vscode", "vs code", "visual studio code", "microsoft visual studio code", "code"],
    ),
    "cursor": ("Cursor", ["cursor", "cursor ide"]),
    "pycharm": ("PyCharm", ["pycharm", "pycharm community", "pycharm community edition", "pycharm64"]),
    "zed": ("Zed", ["zed", "zed ide"]),
    "kiro": ("Kiro", ["kiro", "kiro ide"]),
    "android_studio": ("Android Studio", ["android studio", "androidstudio"]),
    "explorer": ("File Explorer", ["explorer", "file explorer", "windows explorer", "files"]),
    "terminal": ("Windows Terminal", ["terminal", "windows terminal", "wt"]),
    "powershell": ("Windows PowerShell", ["powershell", "pwsh", "windows powershell"]),
    "cmd": ("Command Prompt", ["cmd", "command prompt"]),
    "notepad": ("Notepad", ["notepad"]),
    "calculator": ("Calculator", ["calculator", "calc"]),
    "paint": ("Paint", ["paint", "mspaint"]),
    "snippingtool": ("Snipping Tool", ["snippingtool", "snipping tool", "snip"]),
    "chrome": ("Google Chrome", ["chrome", "google chrome"]),
    "edge": ("Microsoft Edge", ["edge", "msedge", "microsoft edge"]),
    "firefox": ("Mozilla Firefox", ["firefox", "mozilla firefox"]),
    "brave": ("Brave Browser", ["brave", "brave browser"]),
    "discord": ("Discord", ["discord"]),
    "whatsapp": ("WhatsApp", ["whatsapp"]),
    "spotify": ("Spotify", ["spotify"]),
    "claude": ("Claude Desktop", ["claude", "claude desktop", "claude-desktop"]),
    "chatgpt": ("ChatGPT Desktop", ["chatgpt", "chatgpt desktop", "chatgpt-desktop"]),
    "perplexity": ("Perplexity", ["perplexity"]),
    "ollama": ("Ollama", ["ollama"]),
    "word": ("Microsoft Word", ["word", "winword", "ms word", "microsoft word", "doc"]),
    "excel": ("Microsoft Excel", ["excel", "ms excel", "microsoft excel", "xls"]),
    "powerpoint": ("Microsoft PowerPoint", ["powerpoint", "ppt", "powerpnt", "ms powerpoint", "microsoft powerpoint"]),
    "outlook": ("Microsoft Outlook", ["outlook", "ms outlook", "microsoft outlook"]),
    "onenote": ("Microsoft OneNote", ["onenote", "ms onenote", "microsoft onenote"]),
    "vlc": ("VLC Media Player", ["vlc", "vlc player", "vlc media player"]),
    "obs": ("OBS Studio", ["obs", "obs studio", "obs64"]),
    "steam": ("Steam", ["steam"]),
    "telegram": ("Telegram", ["telegram", "telegram desktop"]),
    "notion": ("Notion", ["notion"]),
    "figma": ("Figma", ["figma"]),
    "slack": ("Slack", ["slack"]),
    "zoom": ("Zoom", ["zoom", "zoom workplace"]),
    "teams": ("Microsoft Teams", ["teams", "ms teams", "microsoft teams"]),
    "postman": ("Postman", ["postman"]),
    "blender": ("Blender", ["blender"]),
    "taskmgr": ("Task Manager", ["taskmgr", "task manager", "taskman"]),
    "gitbash": ("Git Bash", ["git bash", "gitbash"]),
    "jupyter": ("Jupyter Notebook", ["jupyter", "jupyter lab", "jupyterlab", "jupyter notebook"]),
    "winrar": ("WinRAR", ["winrar", "rar"]),
    "qbittorrent": ("qBittorrent", ["qbittorrent", "torrent"]),
    "google_drive": ("Google Drive", ["google drive", "googledrivefs"]),
    "proton_vpn": ("Proton VPN", ["proton vpn", "protonvpn"]),
    "anydesk": ("AnyDesk", ["anydesk"]),
    "onedrive": ("OneDrive", ["onedrive"]),
    "freecad": ("FreeCAD", ["freecad"]),
    "unity_hub": ("Unity Hub", ["unity hub", "unityhub"]),
}

# Reverse alias -> canonical app_id lookup.
ALIAS_TO_CANONICAL: dict[str, str] = {}
for _cid, (_disp, _aliases) in WELL_KNOWN_APPS.items():
    ALIAS_TO_CANONICAL[_cid] = _cid
    for _al in _aliases:
        ALIAS_TO_CANONICAL[_al] = _cid


def normalize_app_token(raw: str) -> str:
    """Normalize an app query/filename into a clean lowercase alphanumeric space-separated key."""
    cleaned = raw.strip().strip("\"'").lower()
    for ext in (".exe", ".lnk", ".cmd", ".bat", ".com"):
        if cleaned.endswith(ext):
            cleaned = cleaned[: -len(ext)]
            break
    cleaned = re.sub(r"[_\-]+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9 +.#]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _char_trigrams(text: str) -> set[str]:
    padded = f"  {text}  "
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _damerau_levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    """Fast bounded Damerau-Levenshtein distance (counts swaps like 'floder'<->'folder' as 1 edit)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    # Standard DP over short token/filename strings (bounded by length check above)
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(
                prev1[j] + 1,      # deletion
                curr[j - 1] + 1,   # insertion
                prev1[j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + 1)  # adjacent transposition
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1 = prev1, curr
    return prev1[lb]


def _token_fuzzy_score(qt: str, tt: str) -> float:
    """Score a single query token against a single target token with minor-typo tolerance."""
    if qt == tt:
        return 1.0
    if len(qt) >= 3 and tt.startswith(qt):
        return round(0.84 + 0.12 * (len(qt) / len(tt)), 4)
    if len(qt) >= 4 and len(tt) >= 4:
        dist = _damerau_levenshtein_bounded(qt, tt, max_dist=2)
        if dist == 1:
            return 0.91
        if dist == 2 and max(len(qt), len(tt)) >= 6:
            return 0.83
    return difflib.SequenceMatcher(None, qt, tt).ratio()


def _bigram_bitmask(text: str) -> int:
    """128-bit Bloom bitmask of consecutive 2-char bigrams for nanosecond-speed fuzzy pruning."""
    n = len(text)
    if n < 2:
        return 0
    mask = 0
    for i in range(n - 1):
        code = ((ord(text[i]) * 33) ^ ord(text[i + 1])) & 127
        mask |= 1 << code
    return mask


def _alnum_bitmask(text: str) -> int:
    mask = 0
    for ch in text:
        o = ord(ch)
        if 97 <= o <= 122:
            mask |= 1 << (o - 97)
        elif 48 <= o <= 57:
            mask |= 1 << (26 + o - 48)
    return mask


def prepare_query_profile(
    query: str,
) -> tuple[str, str, tuple[str, ...], frozenset[str], int, int]:
    """Precompute normalized form, compact form, tokens, trigrams, char mask, and bigram mask once per query."""
    q = normalize_app_token(query)
    if not q:
        return "", "", (), frozenset(), 0, 0
    q_compact = q.replace(" ", "")
    q_tokens = tuple(q.split())
    q_tri = frozenset(_char_trigrams(q_compact))
    return q, q_compact, q_tokens, q_tri, _alnum_bitmask(q_compact), _bigram_bitmask(q_compact)


def score_similarity_fast(
    q_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int],
    t_norm: str,
    t_compact: str,
    t_tokens: tuple[str, ...],
    t_mask: int,
    t_bi_mask: int = 0,
    *,
    min_score: float = 0.0,
) -> float:
    """Fast equivalent of score_similarity() using pre-normalized target data and char+bigram pruning."""
    q, q_compact, q_tokens, q_tri, q_mask, q_bi_mask = q_profile
    if not q or not t_norm:
        return 0.0
    if q == t_norm:
        return 1.0
    if q_compact == t_compact:
        return 0.97

    if len(q_tokens) == 1 and len(t_tokens) >= 2:
        acronym = "".join(tok[0] for tok in t_tokens if tok)
        if q_compact == acronym and len(acronym) >= 2:
            return 0.90

    if all(qt in t_tokens for qt in q_tokens):
        return round(0.88 + 0.09 * (len(q_tokens) / max(1, len(t_tokens))), 4)

    if len(q_compact) >= 3 and all(any(tt.startswith(qt) for tt in t_tokens) for qt in q_tokens):
        avg_ratio = sum(
            max((len(qt) / len(tt) for tt in t_tokens if tt.startswith(qt)), default=0.0)
            for qt in q_tokens
        ) / len(q_tokens)
        return round(0.76 + 0.14 * avg_ratio, 4)

    if len(q_compact) >= 3 and q_compact in t_compact:
        return round(0.72 + 0.16 * (len(q_compact) / len(t_compact)), 4)

    # Fast nanosecond bitmask rejection (character overlap + 128-bit bigram overlap)
    if min_score >= 0.50:
        if q_mask and t_mask:
            q_bits = q_mask.bit_count()
            if q_bits >= 4 and (q_mask & t_mask).bit_count() * 2 < q_bits:
                return 0.0
        if q_bi_mask and t_bi_mask:
            q_bi_bits = q_bi_mask.bit_count()
            if q_bi_bits >= 4 and (q_bi_mask & t_bi_mask).bit_count() * 100 < q_bi_bits * 35:
                return 0.0

    typo_boost = 0.0
    if len(q_compact) >= 4 and len(t_compact) >= 4 and abs(len(q_compact) - len(t_compact)) <= 2:
        full_dist = _damerau_levenshtein_bounded(q_compact, t_compact, max_dist=2)
        if full_dist == 1:
            typo_boost = max(typo_boost, 0.91)
        elif full_dist == 2 and max(len(q_compact), len(t_compact)) >= 7:
            typo_boost = max(typo_boost, 0.84)

    if len(q_tokens) >= 2 and t_tokens:
        per_tok_scores = [max(_token_fuzzy_score(qt, tt) for tt in t_tokens) for qt in q_tokens]
        min_tok = min(per_tok_scores)
        avg_tok = sum(per_tok_scores) / len(per_tok_scores)
        if min_tok >= 0.70 and avg_tok >= 0.81:
            coverage = min(1.0, len(q_tokens) / max(1, len(t_tokens)))
            typo_boost = max(typo_boost, round(min(0.94, avg_tok * (0.87 + 0.09 * coverage)), 4))

    if len(q_tokens) == 1 and len(q_compact) >= 5 and t_tokens:
        for tt in t_tokens:
            if len(tt) >= 4 and abs(len(q_compact) - len(tt)) <= 1:
                if _damerau_levenshtein_bounded(q_compact, tt, max_dist=1) == 1:
                    typo_boost = max(typo_boost, 0.84)
                    break

    if typo_boost >= min_score and min_score > 0.0 and typo_boost >= 0.84:
        return typo_boost

    seq_full = difflib.SequenceMatcher(None, q_compact, t_compact).ratio()
    seq_tok = max(
        (
            difflib.SequenceMatcher(None, q_compact, tt).ratio()
            for tt in t_tokens
            if 2 * min(len(q_compact), len(tt)) >= 0.50 * (len(q_compact) + len(tt))
        ),
        default=0.0,
    )
    seq_best = max(seq_full, seq_tok * 0.96)

    if min_score > 0.0 and typo_boost < min_score and (0.65 * seq_best + 0.35) < min_score:
        return round(0.65 * seq_best, 4)

    t_tri = _char_trigrams(t_compact)
    tri_jaccard = len(q_tri & t_tri) / max(1, len(q_tri | t_tri))
    tok_tri_best = max(
        (
            len(q_tri & _char_trigrams(tt)) / max(1, len(q_tri | _char_trigrams(tt)))
            for tt in t_tokens
        ),
        default=0.0,
    )
    tri_best = max(tri_jaccard, tok_tri_best * 0.95)
    blended = round(0.65 * seq_best + 0.35 * tri_best, 4)
    return max(blended, typo_boost)


def score_similarity(query: str, target: str) -> float:
    """Multi-signal similarity scorer (exact, token, acronym, prefix, typo-tolerant alignment, trigram, SequenceMatcher)."""
    q = normalize_app_token(query)
    t = normalize_app_token(target)
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0

    q_compact = q.replace(" ", "")
    t_compact = t.replace(" ", "")
    if q_compact == t_compact:
        return 0.97

    q_tokens = q.split()
    t_tokens = t.split()

    # Exact acronym / initialism match (e.g. "vsc" -> "visual studio code")
    if len(q_tokens) == 1 and len(t_tokens) >= 2:
        acronym = "".join(tok[0] for tok in t_tokens if tok)
        if q_compact == acronym and len(acronym) >= 2:
            return 0.90

    # All query tokens match target tokens exactly (e.g. "brave" in "brave browser")
    if all(qt in t_tokens for qt in q_tokens):
        coverage = len(q_tokens) / max(1, len(t_tokens))
        return round(0.88 + 0.09 * coverage, 4)

    # Every query token is a prefix of a distinct target token (e.g. "brav" -> "brave browser")
    if len(q_compact) >= 3 and all(any(tt.startswith(qt) for tt in t_tokens) for qt in q_tokens):
        matched_ratios = []
        for qt in q_tokens:
            best_len = max((len(qt) / len(tt) for tt in t_tokens if tt.startswith(qt)), default=0.0)
            matched_ratios.append(best_len)
        avg_ratio = sum(matched_ratios) / len(matched_ratios)
        return round(0.76 + 0.14 * avg_ratio, 4)

    # Substring containment for >= 3-char queries (e.g. "spot" in "spotify")
    if len(q_compact) >= 3 and q_compact in t_compact:
        ratio = len(q_compact) / len(t_compact)
        return round(0.72 + 0.16 * ratio, 4)

    typo_boost = 0.0

    # Compact whole-string Damerau-Levenshtein boost for minor 1-2 char typos ("dlpractcal"->"dlpractical")
    if len(q_compact) >= 4 and len(t_compact) >= 4:
        full_dist = _damerau_levenshtein_bounded(q_compact, t_compact, max_dist=2)
        if full_dist == 1:
            typo_boost = max(typo_boost, 0.91)
        elif full_dist == 2 and max(len(q_compact), len(t_compact)) >= 7:
            typo_boost = max(typo_boost, 0.84)

    # Per-token fuzzy alignment for multi-word queries ("dl practcal", "eshan ppts", "ishan ppts", "fe semnar")
    if len(q_tokens) >= 2 and t_tokens:
        per_tok_scores = [max(_token_fuzzy_score(qt, tt) for tt in t_tokens) for qt in q_tokens]
        min_tok = min(per_tok_scores)
        avg_tok = sum(per_tok_scores) / len(per_tok_scores)
        if min_tok >= 0.70 and avg_tok >= 0.81:
            coverage = min(1.0, len(q_tokens) / max(1, len(t_tokens)))
            typo_boost = max(typo_boost, round(min(0.94, avg_tok * (0.87 + 0.09 * coverage)), 4))

    # Single-token 1-char typo against a target token (e.g. "resme" -> "Quarterly_Resume_2026")
    if len(q_tokens) == 1 and len(q_compact) >= 5 and t_tokens:
        best_tok_dist = min(
            (_damerau_levenshtein_bounded(q_compact, tt, max_dist=1) for tt in t_tokens if len(tt) >= 4),
            default=2,
        )
        if best_tok_dist == 1:
            typo_boost = max(typo_boost, 0.84)

    # Blend SequenceMatcher + character-trigram Jaccard for typo tolerance ("spotfy", "discrod", "brve")
    seq_full = difflib.SequenceMatcher(None, q_compact, t_compact).ratio()
    seq_tok = max(
        (difflib.SequenceMatcher(None, q_compact, tt).ratio() for tt in t_tokens),
        default=0.0,
    )
    seq_best = max(seq_full, seq_tok * 0.96)

    q_tri = _char_trigrams(q_compact)
    t_tri = _char_trigrams(t_compact)
    tri_jaccard = len(q_tri & t_tri) / max(1, len(q_tri | t_tri))
    tok_tri_best = max(
        (
            len(q_tri & _char_trigrams(tt)) / max(1, len(q_tri | _char_trigrams(tt)))
            for tt in t_tokens
        ),
        default=0.0,
    )
    tri_best = max(tri_jaccard, tok_tri_best * 0.95)
    blended = round(0.65 * seq_best + 0.35 * tri_best, 4)
    return max(blended, typo_boost)


class AppEntry(BaseModel):
    """Discovered or configured launchable Windows application."""

    app_id: str
    display_name: str
    path: str
    kind: Literal["exe", "lnk"] = "exe"
    source: Literal[
        "config", "builtin", "programs", "registry", "windows_apps", "start_menu", "path"
    ] = "config"
    aliases: list[str] = Field(default_factory=list)
    supports_path_arg: bool = True


class AppCatalog:
    """Pure-stdlib Windows application catalog with lazy discovery and multi-signal similarity search."""

    _SOURCE_PRIORITY = {
        "config": 0,
        "builtin": 1,
        "programs": 2,
        "registry": 3,
        "path": 4,
        "windows_apps": 5,
        "start_menu": 6,
    }

    def __init__(
        self,
        executables: dict[str, str] | None = None,
        *,
        auto_discover: bool = True,
    ) -> None:
        self._configured_executables = dict(executables or {})
        self._auto_discover = auto_discover
        self._loaded = False
        self._discovering = False
        self._entries: dict[str, AppEntry] = {}
        self._alias_index: dict[str, str] = {}
        self._path_index: dict[str, str] = {}

    @staticmethod
    def _is_noisy_discovery_binary(exe_path: Path) -> bool:
        """Return True if a discovered binary/path is an uninstaller, runtime, driver, or background daemon."""
        full_lower = str(exe_path).lower()
        if any(frag in full_lower for frag in _IGNORED_INSTALL_PATH_FRAGMENTS):
            return True
        name = exe_path.name
        stem = exe_path.stem.lower()
        if stem in _IGNORED_DISCOVERY_STEMS:
            return True
        if _IGNORED_BINARY_PATTERNS.search(name) or _IGNORED_BINARY_PATTERNS.search(stem):
            return True
        return False

    @staticmethod
    def _clean_uninstall_display_name(raw_name: str) -> str:
        """Strip trailing '(User)', '(64-bit)', '(x64 en-US)', and version suffixes from DisplayName."""
        cleaned = raw_name.strip()
        # Strip parenthetical installer scopes / architectures
        cleaned = re.sub(
            r"\s*\((?:user|all\s+users|64-bit|32-bit|x64[^)]*|x86[^)]*|machine|classic|new)\)\s*$",
            "",
            cleaned,
            flags=re.I,
        ).strip()
        # Strip trailing "version 1.2.3", "v1.2.3", "1.2.3", or " - en-us" (only if parens stay balanced)
        candidate = re.sub(
            r"\s+(?:version\s+.*|v?\d+(?:\.\d+)+.*|-\s*[a-z]{2}-[a-z]{2})$",
            "",
            cleaned,
            flags=re.I,
        ).strip()
        if candidate and candidate.count("(") == candidate.count(")"):
            cleaned = candidate
        # Run parenthetical strip once more in case version came after "(User)" or vice versa
        cleaned = re.sub(
            r"\s*\((?:user|all\s+users|64-bit|32-bit|x64[^)]*|x86[^)]*)\)\s*$",
            "",
            cleaned,
            flags=re.I,
        ).strip()
        return cleaned or raw_name.strip()

    @staticmethod
    def is_blocked(query: str) -> bool:
        """Return True if query or path targets a hard-blocked administrative/destructive tool."""
        if not query or not query.strip():
            return False
        raw = query.strip().strip("\"'")
        candidates = {
            raw.lower(),
            normalize_app_token(raw),
            Path(raw).name.lower(),
            Path(raw).stem.lower(),
        }
        first_tok = raw.split()[0].lower() if raw.split() else ""
        if first_tok:
            candidates.add(first_tok)
            candidates.add(Path(first_tok).name.lower())
            candidates.add(Path(first_tok).stem.lower())
        return any(c in BLOCKED_ADMIN_BINARIES for c in candidates if c)

    @staticmethod
    def trusted_start_menu_roots() -> list[Path]:
        """Return canonical Start Menu Programs directories allowed for .lnk launching."""
        roots: list[Path] = []
        for env_key in ("APPDATA", "PROGRAMDATA"):
            val = os.environ.get(env_key)
            if val:
                p = Path(val) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if p.exists():
                    try:
                        roots.append(p.resolve())
                    except OSError:
                        continue
        return roots

    @classmethod
    def is_trusted_shortcut(cls, shortcut_path: str | Path) -> bool:
        """Verify a .lnk file resides strictly inside a trusted Windows Start Menu folder."""
        try:
            resolved = Path(shortcut_path).resolve()
        except OSError:
            return False
        if resolved.suffix.lower() != ".lnk" or not resolved.is_file():
            return False
        for root in cls.trusted_start_menu_roots():
            try:
                if resolved.is_relative_to(root):
                    return True
            except ValueError:
                continue
        return False

    def refresh(self) -> None:
        """Force re-indexing of configured and system applications."""
        self._entries.clear()
        self._alias_index.clear()
        self._path_index.clear()
        self._loaded = True

        self._load_configured()
        if self._auto_discover:
            self._discovering = True
            try:
                self._load_builtins()
                self._load_well_known_installs()
                self._load_local_programs()
                self._load_program_files_apps()
                self._load_registry_app_paths()
                self._load_registry_uninstall_apps()
                self._load_windows_apps()
                self._load_start_menu_shortcuts()
            finally:
                self._discovering = False

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.refresh()

    def _register(self, entry: AppEntry) -> None:
        if self.is_blocked(entry.app_id) or self.is_blocked(entry.path):
            return

        try:
            canon_path = str(Path(entry.path).resolve()).lower()
        except OSError:
            canon_path = entry.path.strip().lower()

        # Deduplicate entries pointing to the exact same binary on disk: keep higher-priority entry & merge aliases
        existing_path_id = self._path_index.get(canon_path)
        if existing_path_id and existing_path_id in self._entries and existing_path_id != entry.app_id:
            owner = self._entries[existing_path_id]
            old_prio = self._SOURCE_PRIORITY.get(owner.source, 99)
            new_prio = self._SOURCE_PRIORITY.get(entry.source, 99)
            if old_prio <= new_prio:
                for extra_al in [entry.app_id.replace("_", " "), entry.display_name, *entry.aliases]:
                    norm_al = normalize_app_token(extra_al)
                    if norm_al and norm_al not in owner.aliases:
                        owner.aliases.append(norm_al)
                    if norm_al and norm_al not in self._alias_index:
                        self._alias_index[norm_al] = owner.app_id
                return

        existing = self._entries.get(entry.app_id)
        if existing is not None:
            old_prio = self._SOURCE_PRIORITY.get(existing.source, 99)
            new_prio = self._SOURCE_PRIORITY.get(entry.source, 99)
            if self._discovering:
                # During auto-discovery, prefer config and earlier well-known .exe hits over later scans
                if existing.source == "config":
                    return
                if existing.kind == "exe" and entry.kind == "lnk":
                    return
                if old_prio <= new_prio and not (existing.kind == "lnk" and entry.kind == "exe"):
                    return
            elif old_prio < new_prio:
                return

        self._entries[entry.app_id] = entry
        self._path_index[canon_path] = entry.app_id
        all_keys = {
            normalize_app_token(entry.app_id),
            normalize_app_token(entry.display_name),
            *(normalize_app_token(a) for a in entry.aliases),
        }
        for key in all_keys:
            if not key:
                continue
            # Do not overwrite an alias already owned by a higher-priority entry
            owner_id = self._alias_index.get(key)
            if owner_id and owner_id in self._entries and owner_id != entry.app_id:
                owner = self._entries[owner_id]
                if self._SOURCE_PRIORITY.get(owner.source, 99) <= self._SOURCE_PRIORITY.get(entry.source, 99):
                    continue
            self._alias_index[key] = entry.app_id

    @staticmethod
    def _canonical_meta(raw_name: str) -> tuple[str, str, list[str]]:
        norm = normalize_app_token(raw_name)
        canonical_id = ALIAS_TO_CANONICAL.get(norm)
        if canonical_id and canonical_id in WELL_KNOWN_APPS:
            disp, aliases = WELL_KNOWN_APPS[canonical_id]
            return canonical_id, disp, list(aliases)
        compact_id = norm.replace(" ", "_") or "app"
        return compact_id, raw_name.strip(), [norm] if norm else []

    @staticmethod
    def _safe_which(token: str) -> str | None:
        """Resolve a binary strictly via explicit PATH entries, never CWD."""
        if not token or os.sep in token or "/" in token:
            return None
        raw_path_env = os.environ.get("PATH", "")
        safe_dirs: list[str] = []
        for entry in raw_path_env.split(os.pathsep):
            cleaned = entry.strip().strip('"')
            if not cleaned or cleaned in {".", ".\\", "./"}:
                continue
            safe_dirs.append(cleaned)
        if not safe_dirs:
            return None
        hit = shutil.which(token, path=os.pathsep.join(safe_dirs))
        if not hit:
            return None
        try:
            hit_parent = Path(hit).resolve().parent
            cwd_resolved = Path.cwd().resolve()
            explicit_dirs: set[Path] = set()
            for d in safe_dirs:
                try:
                    dp = Path(d)
                    if dp.exists():
                        explicit_dirs.add(dp.resolve())
                except OSError:
                    continue
            if hit_parent == cwd_resolved and cwd_resolved not in explicit_dirs:
                return None
        except OSError:
            return None
        return hit

    @classmethod
    def _resolve_raw_binary(cls, raw_cmd: str) -> str | None:
        expanded = os.path.expandvars(raw_cmd.strip().strip("\"'"))
        if not expanded:
            return None
        candidate = Path(expanded)
        try:
            if candidate.exists() and not candidate.is_dir():
                return str(candidate)
        except OSError:
            pass
        found = cls._safe_which(expanded)
        if not found:
            return None
        found_path = Path(found)
        # Upgrade CLI .cmd/.bat wrappers (e.g. VS Code's bin\code.CMD) to native GUI .exe when adjacent
        if found_path.suffix.lower() in {".cmd", ".bat"} and found_path.parent.name.lower() == "bin":
            for gui_name in (f"{found_path.stem}.exe", "Code.exe", "Cursor.exe", "Antigravity.exe"):
                sibling_exe = found_path.parent.parent / gui_name
                if sibling_exe.is_file() and gui_name.lower().startswith(found_path.stem.lower()[:4]):
                    return str(sibling_exe)
        return found

    def _load_configured(self) -> None:
        for key, raw_val in self._configured_executables.items():
            if not raw_val or self.is_blocked(key) or self.is_blocked(raw_val):
                continue
            resolved = self._resolve_raw_binary(raw_val)
            if not resolved:
                continue
            app_id, disp, aliases = self._canonical_meta(key)
            if normalize_app_token(key) not in aliases:
                aliases.append(normalize_app_token(key))
            kind: Literal["exe", "lnk"] = "lnk" if resolved.lower().endswith(".lnk") else "exe"
            self._register(
                AppEntry(
                    app_id=app_id,
                    display_name=disp,
                    path=resolved,
                    kind=kind,
                    source="config",
                    aliases=aliases,
                    supports_path_arg=(kind == "exe"),
                )
            )

    def _load_builtins(self) -> None:
        win_dir = Path(os.environ.get("SystemRoot", "C:\\Windows"))
        sys32 = win_dir / "System32"
        local_win_apps = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps"

        builtin_specs: list[tuple[str, list[Path | str]]] = [
            ("explorer", [win_dir / "explorer.exe", "explorer.exe"]),
            ("notepad", [sys32 / "notepad.exe", win_dir / "notepad.exe", "notepad.exe"]),
            ("calculator", [sys32 / "calc.exe", "calc.exe"]),
            ("paint", [sys32 / "mspaint.exe", local_win_apps / "mspaint.exe", "mspaint.exe"]),
            ("cmd", [sys32 / "cmd.exe", "cmd.exe"]),
            (
                "powershell",
                [
                    "pwsh.exe",
                    sys32 / "WindowsPowerShell" / "v1.0" / "powershell.exe",
                    "powershell.exe",
                ],
            ),
            ("terminal", [local_win_apps / "wt.exe", "wt.exe"]),
            ("snippingtool", [sys32 / "SnippingTool.exe", local_win_apps / "SnippingTool.exe", "SnippingTool.exe"]),
            ("taskmgr", [sys32 / "Taskmgr.exe", "taskmgr.exe"]),
        ]

        for canonical_id, candidates in builtin_specs:
            disp, aliases = WELL_KNOWN_APPS[canonical_id]
            for cand in candidates:
                resolved = self._resolve_raw_binary(str(cand))
                if resolved:
                    self._register(
                        AppEntry(
                            app_id=canonical_id,
                            display_name=disp,
                            path=resolved,
                            kind="exe",
                            source="builtin",
                            aliases=list(aliases),
                            supports_path_arg=(canonical_id not in {"calculator", "snippingtool"}),
                        )
                    )
                    break

    def _load_well_known_installs(self) -> None:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        roaming_app = Path(os.environ.get("APPDATA", ""))
        prog_files = Path(os.environ.get("ProgramFiles", "C:\\Program Files"))
        prog_x86 = Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)"))

        known_paths: list[tuple[str, list[Path]]] = [
            (
                "antigravity",
                [
                    local_app / "Programs" / "Antigravity" / "Antigravity.exe",
                    local_app / "Programs" / "Antigravity IDE" / "Antigravity IDE.exe",
                    prog_files / "Antigravity" / "Antigravity.exe",
                ],
            ),
            (
                "vscode",
                [
                    local_app / "Programs" / "Microsoft VS Code" / "Code.exe",
                    prog_files / "Microsoft VS Code" / "Code.exe",
                ],
            ),
            (
                "cursor",
                [
                    local_app / "Programs" / "cursor" / "Cursor.exe",
                    local_app / "Programs" / "Cursor" / "Cursor.exe",
                    prog_files / "Cursor" / "Cursor.exe",
                ],
            ),
            (
                "chrome",
                [
                    prog_files / "Google" / "Chrome" / "Application" / "chrome.exe",
                    prog_x86 / "Google" / "Chrome" / "Application" / "chrome.exe",
                    local_app / "Google" / "Chrome" / "Application" / "chrome.exe",
                ],
            ),
            (
                "edge",
                [
                    prog_x86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    prog_files / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                ],
            ),
            (
                "firefox",
                [
                    prog_files / "Mozilla Firefox" / "firefox.exe",
                    prog_x86 / "Mozilla Firefox" / "firefox.exe",
                ],
            ),
            (
                "brave",
                [
                    prog_files / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                    prog_x86 / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                    local_app / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                ],
            ),
            (
                "spotify",
                [
                    roaming_app / "Spotify" / "Spotify.exe",
                    local_app / "Microsoft" / "WindowsApps" / "Spotify.exe",
                ],
            ),
            (
                "whatsapp",
                [
                    local_app / "Microsoft" / "WindowsApps" / "WhatsApp.exe",
                    local_app / "WhatsApp" / "WhatsApp.exe",
                ],
            ),
            (
                "perplexity",
                [
                    local_app / "Programs" / "Perplexity" / "Perplexity.exe",
                ],
            ),
            (
                "ollama",
                [
                    local_app / "Programs" / "Ollama" / "ollama app.exe",
                    local_app / "Programs" / "Ollama" / "ollama.exe",
                ],
            ),
        ]

        # Discord Squirrel versioned folder (%LOCALAPPDATA%\Discord\app-*\Discord.exe)
        discord_dir = local_app / "Discord"
        if discord_dir.is_dir():
            try:
                app_dirs = sorted(
                    [d for d in discord_dir.iterdir() if d.is_dir() and d.name.lower().startswith("app-")],
                    reverse=True,
                )
                discord_candidates = [d / "Discord.exe" for d in app_dirs]
                if discord_candidates:
                    known_paths.append(("discord", discord_candidates))
            except OSError:
                pass

        for canonical_id, paths in known_paths:
            disp, aliases = WELL_KNOWN_APPS[canonical_id]
            for p in paths:
                try:
                    if p.exists() and not p.is_dir():
                        self._register(
                            AppEntry(
                                app_id=canonical_id,
                                display_name=disp,
                                path=str(p),
                                kind="exe",
                                source="programs",
                                aliases=list(aliases),
                                supports_path_arg=True,
                            )
                        )
                        break
                except OSError:
                    continue

    def _load_local_programs(self) -> None:
        programs_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"
        if not programs_dir.is_dir():
            return
        try:
            subdirs = list(programs_dir.iterdir())
        except OSError:
            return

        for subdir in subdirs:
            if not subdir.is_dir() or subdir.name.lower() in {"common", "python"}:
                continue
            try:
                exes = [
                    f
                    for f in subdir.iterdir()
                    if f.suffix.lower() == ".exe"
                    and not f.is_dir()
                    and not self._is_noisy_discovery_binary(f)
                ]
            except OSError:
                continue
            if not exes:
                continue
            # Prefer executable matching folder name
            folder_norm = normalize_app_token(subdir.name)
            exes.sort(key=lambda f: (normalize_app_token(f.stem) != folder_norm, len(f.name)))
            chosen = exes[0]
            app_id, disp, aliases = self._canonical_meta(chosen.stem)
            if folder_norm and folder_norm not in aliases:
                aliases.append(folder_norm)
            self._register(
                AppEntry(
                    app_id=app_id,
                    display_name=disp,
                    path=str(chosen),
                    kind="exe",
                    source="programs",
                    aliases=aliases,
                    supports_path_arg=True,
                )
            )

    def _load_program_files_apps(self) -> None:
        """Scan top-level Program Files folders (depth <= 2) for main GUI .exe binaries."""
        roots: list[Path] = []
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            val = os.environ.get(env_key)
            if val:
                p = Path(val)
                if p.is_dir():
                    roots.append(p)

        skip_vendors = {
            "common files",
            "windows defender",
            "windows nt",
            "windowsapps",
            "internet explorer",
            "microsoft.net",
            "reference assemblies",
            "msbuild",
            "windows multimedia platform",
            "windows portable devices",
            "windows security",
            "windows sidebar",
            "uninstall information",
            "modifiablewindowsapps",
        }
        for root in roots:
            try:
                subdirs = list(root.iterdir())
            except OSError:
                continue
            for subdir in subdirs:
                if not subdir.is_dir() or subdir.name.lower() in skip_vendors:
                    continue
                self._scan_program_folder(subdir, depth=0, max_depth=1)

    def _scan_program_folder(self, folder: Path, depth: int, max_depth: int) -> None:
        try:
            children = list(folder.iterdir())
        except OSError:
            return
        exes = [
            f
            for f in children
            if f.suffix.lower() == ".exe"
            and f.is_file()
            and not self._is_noisy_discovery_binary(f)
            and not self.is_blocked(f.name)
        ]
        if exes:
            folder_norm = normalize_app_token(folder.name)
            exes.sort(key=lambda f: (normalize_app_token(f.stem) != folder_norm, len(f.name)))
            chosen = exes[0]
            app_id, disp, aliases = self._canonical_meta(chosen.stem)
            if folder_norm and folder_norm not in aliases:
                aliases.append(folder_norm)
            self._register(
                AppEntry(
                    app_id=app_id,
                    display_name=disp,
                    path=str(chosen),
                    kind="exe",
                    source="programs",
                    aliases=aliases,
                    supports_path_arg=True,
                )
            )
            return
        if depth < max_depth:
            for sub in children[:15]:
                if sub.is_dir() and sub.name.lower() not in {"bin", "lib", "resources", "locales", "data"}:
                    self._scan_program_folder(sub, depth + 1, max_depth)

    def _load_registry_app_paths(self) -> None:
        """Index Windows Registry App Paths (Office, browsers, media players, utilities)."""
        if winreg is None or sys.platform != "win32":
            return
        subkey_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                root_key = winreg.OpenKey(hive, subkey_path)
            except OSError:
                continue
            with root_key:
                idx = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root_key, idx)
                        idx += 1
                    except OSError:
                        break
                    if not sub_name.lower().endswith(".exe") or _IGNORED_BINARY_PATTERNS.search(sub_name):
                        continue
                    try:
                        with winreg.OpenKey(root_key, sub_name) as app_key:
                            raw_val, _ = winreg.QueryValueEx(app_key, "")
                    except OSError:
                        continue
                    if not isinstance(raw_val, str) or not raw_val.strip():
                        continue
                    expanded = os.path.expandvars(raw_val.strip().strip('"'))
                    exe_path = Path(expanded)
                    try:
                        if not exe_path.is_file() or exe_path.suffix.lower() != ".exe":
                            continue
                    except OSError:
                        continue
                    if self._is_noisy_discovery_binary(exe_path) or self.is_blocked(exe_path.name) or self.is_blocked(sub_name):
                        continue
                    app_id, disp, aliases = self._canonical_meta(exe_path.stem)
                    reg_stem = normalize_app_token(Path(sub_name).stem)
                    if reg_stem and reg_stem not in aliases:
                        aliases.append(reg_stem)
                    self._register(
                        AppEntry(
                            app_id=app_id,
                            display_name=disp,
                            path=str(exe_path),
                            kind="exe",
                            source="registry",
                            aliases=aliases,
                            supports_path_arg=True,
                        )
                    )

    def _load_registry_uninstall_apps(self) -> None:
        """Index installed desktop apps via Windows Uninstall DisplayName + DisplayIcon .exe."""
        if winreg is None or sys.platform != "win32":
            return
        uninstall_paths = [
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        ]
        for hive, subkey_path in uninstall_paths:
            try:
                root_key = winreg.OpenKey(hive, subkey_path)
            except OSError:
                continue
            with root_key:
                idx = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root_key, idx)
                        idx += 1
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(root_key, sub_name) as item_key:
                            disp_name, _ = winreg.QueryValueEx(item_key, "DisplayName")
                            try:
                                disp_icon, _ = winreg.QueryValueEx(item_key, "DisplayIcon")
                            except OSError:
                                disp_icon = ""
                    except OSError:
                        continue
                    if not isinstance(disp_name, str) or not disp_name.strip():
                        continue
                    if not isinstance(disp_icon, str) or ".exe" not in disp_icon.lower():
                        continue
                    icon_clean = disp_icon.split(",")[0].strip().strip('"')
                    expanded = os.path.expandvars(icon_clean)
                    exe_path = Path(expanded)
                    try:
                        if not exe_path.is_file() or exe_path.suffix.lower() != ".exe":
                            continue
                    except OSError:
                        continue
                    if self._is_noisy_discovery_binary(exe_path) or self.is_blocked(exe_path.name):
                        continue
                    if _IGNORED_DISPLAY_NAME_PATTERNS.search(disp_name):
                        continue
                    cleaned_disp = self._clean_uninstall_display_name(disp_name)
                    app_id, canon_disp, aliases = self._canonical_meta(cleaned_disp)
                    norm_disp = normalize_app_token(canon_disp)
                    norm_stem = normalize_app_token(exe_path.stem)
                    for al in (norm_disp, norm_stem):
                        if al and al not in aliases:
                            aliases.append(al)
                    self._register(
                        AppEntry(
                            app_id=app_id,
                            display_name=canon_disp,
                            path=str(exe_path),
                            kind="exe",
                            source="registry",
                            aliases=aliases,
                            supports_path_arg=True,
                        )
                    )

    def _load_windows_apps(self) -> None:
        win_apps = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps"
        if not win_apps.is_dir():
            return
        try:
            items = list(win_apps.iterdir())
        except OSError:
            return

        for item in items:
            if item.suffix.lower() != ".exe" or self._is_noisy_discovery_binary(item):
                continue
            stem = item.stem
            app_id, disp, aliases = self._canonical_meta(stem)
            self._register(
                AppEntry(
                    app_id=app_id,
                    display_name=disp,
                    path=str(item),
                    kind="exe",
                    source="windows_apps",
                    aliases=aliases,
                    supports_path_arg=True,
                )
            )

    def _load_start_menu_shortcuts(self) -> None:
        for root in self.trusted_start_menu_roots():
            self._scan_start_menu_dir(root, depth=0, max_depth=2)

    def _scan_start_menu_dir(self, directory: Path, depth: int, max_depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = list(directory.iterdir())
        except OSError:
            return

        for entry in entries:
            try:
                if entry.is_dir():
                    if entry.name.lower() in _IGNORED_START_MENU_DIRS:
                        continue
                    self._scan_start_menu_dir(entry, depth + 1, max_depth)
                elif entry.suffix.lower() == ".lnk":
                    if (
                        _IGNORED_BINARY_PATTERNS.search(entry.stem)
                        or _IGNORED_START_MENU_NAME_PATTERNS.search(entry.stem)
                    ):
                        continue
                    cleaned_lnk = self._clean_uninstall_display_name(entry.stem)
                    app_id, disp, aliases = self._canonical_meta(cleaned_lnk)
                    self._register(
                        AppEntry(
                            app_id=app_id,
                            display_name=disp,
                            path=str(entry.resolve()),
                            kind="lnk",
                            source="start_menu",
                            aliases=aliases,
                            supports_path_arg=False,
                        )
                    )
            except OSError:
                continue

    def search_ranked(
        self, query: str, *, limit: int = 5, min_score: float = 0.45
    ) -> list[tuple[AppEntry, float]]:
        """Rank discovered apps by multi-signal similarity score against query."""
        if not query or not query.strip() or self.is_blocked(query):
            return []
        self._ensure_loaded()
        norm = normalize_app_token(query)
        if not norm:
            return []

        scored: list[tuple[float, int, AppEntry]] = []
        for entry in self._entries.values():
            if self.is_blocked(entry.app_id) or self.is_blocked(entry.path):
                continue
            candidates = {
                entry.app_id.replace("_", " "),
                entry.display_name,
                Path(entry.path).stem,
                *entry.aliases,
            }
            best = max((score_similarity(norm, cand) for cand in candidates if cand), default=0.0)
            if best >= min_score:
                scored.append((best, -self._SOURCE_PRIORITY.get(entry.source, 99), entry))

        scored.sort(key=lambda item: (item[0], item[1], -len(item[2].display_name)), reverse=True)
        return [(entry, score) for score, _prio, entry in scored[: max(1, limit)]]

    def resolve_with_score(
        self, query: str, *, min_confidence: float = 0.72
    ) -> tuple[AppEntry | None, float, list[tuple[AppEntry, float]]]:
        """Resolve an app with similarity confidence and top disambiguation suggestions."""
        if not query or not query.strip() or self.is_blocked(query):
            return None, 0.0, []

        self._ensure_loaded()
        norm = normalize_app_token(query)
        if not norm:
            return None, 0.0, []

        # 1. Exact canonical or alias hit
        canonical = ALIAS_TO_CANONICAL.get(norm)
        if canonical and canonical in self._entries:
            ent = self._entries[canonical]
            return ent, 1.0, [(ent, 1.0)]

        mapped_id = self._alias_index.get(norm)
        if mapped_id and mapped_id in self._entries:
            ent = self._entries[mapped_id]
            return ent, 1.0, [(ent, 1.0)]

        compact = norm.replace(" ", "_")
        if compact in self._entries:
            ent = self._entries[compact]
            return ent, 1.0, [(ent, 1.0)]

        # 2. On-demand explicit PATH lookup for safe .exe binaries only (never CWD; only when auto_discover=True)
        raw_token = query.strip().strip("\"'")
        if self._auto_discover and re.match(r"^[A-Za-z0-9_.+\-]+$", raw_token):
            which_hit = self._safe_which(raw_token)
            if (
                which_hit
                and Path(which_hit).suffix.lower() == ".exe"
                and not self.is_blocked(which_hit)
            ):
                app_id, disp, aliases = self._canonical_meta(Path(which_hit).stem)
                entry = AppEntry(
                    app_id=app_id,
                    display_name=disp,
                    path=which_hit,
                    kind="exe",
                    source="path",
                    aliases=aliases,
                    supports_path_arg=True,
                )
                self._register(entry)
                resolved_ent = self._entries.get(app_id, entry)
                return resolved_ent, 0.98, [(resolved_ent, 0.98)]

        # 3. Guard against typo-matching blocked admin/LOLBin names
        blocked_roots = [b for b in BLOCKED_ADMIN_BINARIES if len(b) >= 4 and "." not in b]
        blocked_close = difflib.get_close_matches(
            norm.replace(" ", ""), blocked_roots, n=1, cutoff=0.84
        )
        if blocked_close:
            return None, 0.0, []

        # 4. Multi-signal similarity search across all discovered apps
        ranked = self.search_ranked(norm, limit=5, min_score=0.45)
        if ranked and ranked[0][1] >= min_confidence:
            return ranked[0][0], ranked[0][1], ranked

        return None, (ranked[0][1] if ranked else 0.0), ranked

    def resolve(self, query: str) -> AppEntry | None:
        """Resolve an app name or similarity match to an AppEntry, returning None if blocked/uncertain."""
        entry, _score, _suggestions = self.resolve_with_score(query)
        return entry

    def list_apps(self, query_filter: str = "") -> list[AppEntry]:
        """Return discovered & configured applications (ranked by similarity when filtered)."""
        self._ensure_loaded()
        if query_filter and query_filter.strip():
            ranked = self.search_ranked(query_filter, limit=50, min_score=0.42)
            return [ent for ent, _score in ranked]
        results = list(self._entries.values())
        results.sort(key=lambda e: (self._SOURCE_PRIORITY.get(e.source, 99), e.app_id))
        return results

    def count(self) -> int:
        """Return total number of discovered & configured apps."""
        self._ensure_loaded()
        return len(self._entries)
