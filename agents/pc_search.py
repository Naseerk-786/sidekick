"""Safe, fast, similarity-ranked PC-wide file and folder search across all authorized user roots."""

from __future__ import annotations

import collections
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.app_discovery import (
    _alnum_bitmask,
    _bigram_bitmask,
    _damerau_levenshtein_bounded,
    normalize_app_token,
    prepare_query_profile,
    score_similarity,
    score_similarity_fast,
)

_SPOKEN_DOT_EXT_RE = re.compile(
    r"\s+dot\s+(pdf|pptx?|docx?|xlsx?|csv|txt|md|py|ipynb|js|ts|tsx|jsx|html?|css|json|ya?ml|xml|png|jpe?g|webp|mp4|mp3|wav|zip|rar|7z)\b",
    flags=re.I,
)
_EXT_FAMILIES: dict[str, str] = {
    ".ppt": "ppt",
    ".pptx": "ppt",
    ".doc": "doc",
    ".docx": "doc",
    ".xls": "xls",
    ".xlsx": "xls",
    ".jpg": "img",
    ".jpeg": "img",
    ".htm": "html",
    ".html": "html",
    ".md": "md",
    ".markdown": "md",
    ".yml": "yaml",
    ".yaml": "yaml",
}


def normalize_spoken_filename(raw: str) -> str:
    """Convert spoken voice STT 'dot <ext>' ('final draft dot pptx') into clean '.<ext>'."""
    if not raw:
        return raw
    return _SPOKEN_DOT_EXT_RE.sub(lambda m: f".{m.group(1).lower()}", raw)

_CONTAINER_NOISE_RE = re.compile(
    r"^(?:the|my|this|that)\s+|\s+(?:folder|directory|dir|project|workspace|file)$",
    flags=re.I,
)
_DRIVE_ONLY_RE = re.compile(r"^(?:(?:my|the)\s+)?(?:drive\s+([a-z])|([a-z])(?:\s+drive|:))$", flags=re.I)

_SHELL_FOLDER_FALLBACKS: dict[str, str] = {
    "desktop": "Desktop",
    "documents": "Documents",
    "downloads": "Downloads",
    "pictures": "Pictures",
    "videos": "Videos",
    "music": "Music",
}

_SHELL_FOLDER_REG_KEYS: dict[str, str] = {
    "desktop": "Desktop",
    "documents": "Personal",
    "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "pictures": "My Pictures",
    "videos": "My Video",
    "music": "My Music",
}

_SHELL_FOLDER_ALIASES: dict[str, str] = {
    "desktop": "desktop",
    "documents": "documents",
    "docs": "documents",
    "downloads": "downloads",
    "download": "downloads",
    "pictures": "pictures",
    "photos": "pictures",
    "videos": "videos",
    "music": "music",
    "onedrive": "onedrive",
    "one drive": "onedrive",
}


def discover_windows_shell_folders() -> dict[str, Path]:
    """Return real Windows personal shell folders (handling OneDrive redirection safely)."""
    home = Path(os.path.expandvars("%USERPROFILE%")).resolve(strict=False)
    resolved: dict[str, Path] = {}

    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                for canonical, reg_name in _SHELL_FOLDER_REG_KEYS.items():
                    try:
                        val, _ = winreg.QueryValueEx(key, reg_name)
                        if isinstance(val, str) and val.strip():
                            p = Path(os.path.expandvars(val.strip())).resolve(strict=False)
                            if p.exists() and p.is_dir():
                                resolved[canonical] = p
                    except OSError:
                        continue
        except OSError:
            pass

    for canonical, default_name in _SHELL_FOLDER_FALLBACKS.items():
        if canonical not in resolved:
            cand = (home / default_name).resolve(strict=False)
            resolved[canonical] = cand

    for env_key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        od = os.environ.get(env_key, "").strip()
        if od:
            od_p = Path(od).resolve(strict=False)
            if od_p.exists() and od_p.is_dir():
                resolved["onedrive"] = od_p
                break
    if "onedrive" not in resolved:
        od_cand = (home / "OneDrive").resolve(strict=False)
        if od_cand.exists() and od_cand.is_dir():
            resolved["onedrive"] = od_cand

    return resolved


def resolve_special_user_location(raw: str) -> str | None:
    """Resolve 'Desktop', 'Downloads/report.pdf', 'OneDrive', 'D drive', etc. (including minor typos)."""
    clean = normalize_spoken_filename((raw or "").strip().strip("\"'"))
    if not clean:
        return None
    low = clean.lower().rstrip("\\/")

    m_drv = _DRIVE_ONLY_RE.fullmatch(low)
    if m_drv:
        letter = (m_drv.group(1) or m_drv.group(2) or "").upper()
        if letter:
            return f"{letter}:\\"

    folders = discover_windows_shell_folders()
    if low == "screenshots":
        pics = folders.get("pictures")
        return str(pics / "Screenshots") if pics else None
    if low == "home":
        return str(Path(os.path.expandvars("%USERPROFILE%")).resolve(strict=False))

    def _lookup_alias(token: str) -> str | None:
        exact = _SHELL_FOLDER_ALIASES.get(token)
        if exact and exact in folders:
            return exact
        if len(token) >= 5 and " " not in token:
            for al, canon in _SHELL_FOLDER_ALIASES.items():
                if len(al) >= 5 and canon in folders and _damerau_levenshtein_bounded(token, al, max_dist=1) <= 1:
                    return canon
        return None

    canonical = _lookup_alias(low)
    if canonical and canonical in folders:
        return str(folders[canonical])

    parts = re.split(r"[\\/]", clean, maxsplit=1)
    if len(parts) == 2:
        head_canon = _lookup_alias(parts[0].strip().lower())
        if head_canon and head_canon in folders and parts[1].strip():
            return str((folders[head_canon] / parts[1].strip()).resolve(strict=False))
    return None


def strip_pc_search_container_words(query: str) -> tuple[str, Literal["dir", "file"] | None]:
    """Strip natural container words ('folder', 'directory', 'project', 'file') and infer type hint."""
    raw = (query or "").strip().strip("\"'")
    if not raw:
        return "", None
    kind_hint: Literal["dir", "file"] | None = None
    low = raw.lower()
    if re.search(r"\b(?:folder|directory|dir|project|workspace)\s*$", low):
        kind_hint = "dir"
    elif re.search(r"\bfile\s*$", low):
        kind_hint = "file"

    cleaned = raw
    for _ in range(3):
        nxt = _CONTAINER_NOISE_RE.sub("", cleaned).strip()
        if not nxt or nxt == cleaned:
            break
        cleaned = nxt
    return (cleaned or raw), kind_hint


SKIP_SEARCH_DIRS = {
    ".git",
    ".svn",
    ".hg",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "site-packages",
    "__pycache__",
    "__macosx",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".next",
    ".nuxt",
    ".idea",
    ".vscode",
    ".cache",
    "dist",
    "build",
    "target",
    "coverage",
    "$recycle.bin",
    "system volume information",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "appdata",
    "recovery",
    "perflogs",
}

SKIP_SEARCH_EXTENSIONS = {
    ".tmp",
    ".temp",
    ".pyc",
    ".pyo",
    ".o",
    ".obj",
    ".pdb",
    ".ilk",
    ".suo",
    ".cache",
    ".bak",
    ".swp",
    ".dmp",
    ".crdownload",
    ".part",
}


class SearchHit(BaseModel):
    """Ranked file or folder hit returned by PCFileSearch."""

    path: str
    name: str
    kind: Literal["file", "dir"]
    score: float
    root: str
    depth: int = 0


class GlobalPathResolution(BaseModel):
    """Structured result of resolving any bare filename, folder name, or path across the PC."""

    status: Literal["explicit", "exact", "unique", "ambiguous", "not_found"]
    path: str | None = None
    candidates: list[SearchHit] = Field(default_factory=list)
    query: str = ""


# Cached lightweight entry tuple:
# (full_path, name, lower_name, stem_lower, rel_lower, is_dir, depth,
#  norm_name, compact_name, tokens_name, mask_name, bi_name, norm_stem, compact_stem, tokens_stem, mask_stem, bi_stem)
_IndexEntry = tuple[
    str,
    str,
    str,
    str,
    str,
    bool,
    int,
    str,
    str,
    tuple[str, ...],
    int,
    int,
    str,
    str,
    tuple[str, ...],
    int,
    int,
]


class PCFileSearch:
    """Depth-capped, cached BFS similarity search & global path locator over authorized PC roots."""

    def __init__(
        self,
        search_roots: list[str] | None = None,
        *,
        max_depth: int = 6,
        max_entries_per_root: int = 12000,
        include_dynamic_drives: bool = False,
        cache_ttl_sec: float = 30.0,
    ) -> None:
        self._raw_roots = list(search_roots or [])
        self._max_depth = max(1, max_depth)
        self._max_entries_per_root = max(100, max_entries_per_root)
        self._include_dynamic_drives = bool(include_dynamic_drives)
        self._cache_ttl_sec = max(0.0, float(cache_ttl_sec))
        # Cache large roots (>= 250 entries) so repeated global lookups take <15 ms while small test dirs stay live
        self._root_cache: dict[str, tuple[float, int, list[_IndexEntry]]] = {}

    def invalidate_cache(self) -> None:
        """Clear cached directory snapshots (e.g. after creating/moving/deleting files)."""
        self._root_cache.clear()

    @staticmethod
    def _discover_non_system_drives() -> list[Path]:
        if os.name != "nt":
            return []
        sys_drive = (os.environ.get("SystemDrive") or "C:").upper().rstrip("\\")
        drives: list[Path] = []
        for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
            if f"{letter}:" == sys_drive:
                continue
            cand = Path(f"{letter}:\\")
            try:
                if cand.exists() and cand.is_dir():
                    drives.append(cand)
            except OSError:
                continue
        return drives

    @staticmethod
    def _is_forbidden_root(p: Path) -> bool:
        """Hard guard: never crawl C:\\ root or protected Windows system trees."""
        low = str(p).rstrip("\\/").lower()
        if low == "c:":
            return True
        blocked_prefixes = (
            "c:\\windows",
            "c:\\program files",
            "c:\\programdata",
            "c:\\recovery",
            "c:\\system volume information",
            "c:\\$recycle.bin",
        )
        if any(low == bp or low.startswith(bp + "\\") for bp in blocked_prefixes):
            return True
        parts_low = [part.lower() for part in p.parts]
        if "$recycle.bin" in parts_low or "system volume information" in parts_low:
            return True
        # Block AppData roots EXCEPT explicit Temp roots (used by isolated test fixtures)
        if "appdata" in parts_low:
            idx = parts_low.index("appdata")
            tail = parts_low[idx + 1 :]
            if not (len(tail) >= 2 and tail[0] == "local" and tail[1] == "temp"):
                return True
        return False

    def resolved_roots(self) -> list[Path]:
        """Expand environment variables & shell folders and return existing canonical roots (never C:\\ root)."""
        roots: list[Path] = []
        seen: set[str] = set()
        raw_list: list[str] = list(self._raw_roots)
        if self._include_dynamic_drives:
            for drv in self._discover_non_system_drives():
                raw_list.append(str(drv))
            for folder_p in discover_windows_shell_folders().values():
                raw_list.append(str(folder_p))
            for sub in ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music"):
                raw_list.append(f"%USERPROFILE%\\{sub}")
        for raw in raw_list:
            if not raw or not raw.strip():
                continue
            try:
                p = Path(os.path.expandvars(raw.strip())).resolve()
                if self._is_forbidden_root(p):
                    continue
                key = str(p).lower()
                if p.exists() and p.is_dir() and key not in seen:
                    seen.add(key)
                    roots.append(p)
            except OSError:
                continue
        return roots

    def _get_root_entries(self, root: Path) -> list[_IndexEntry]:
        """Collect BFS entries for a root, caching large roots briefly for sub-15ms global lookups."""
        root_key = str(root).lower()
        now = time.monotonic()
        try:
            root_mtime_ns = root.stat().st_mtime_ns
        except OSError:
            root_mtime_ns = 0

        if self._cache_ttl_sec > 0.0:
            cached = self._root_cache.get(root_key)
            if cached is not None:
                ts, mtime_ns, entries = cached
                if (now - ts) <= self._cache_ttl_sec and mtime_ns == root_mtime_ns:
                    return entries

        entries = self._scan_root_bfs(root)
        if self._cache_ttl_sec > 0.0 and len(entries) >= 250:
            self._root_cache[root_key] = (now, root_mtime_ns, entries)
        return entries

    def _scan_root_bfs(self, root: Path) -> list[_IndexEntry]:
        """Level-order traversal with a generous per-dir cap so shallow folders & files always index first."""
        out: list[_IndexEntry] = []
        scanned = 0
        per_dir_cap = 800
        root_str = str(root).rstrip("\\/")
        root_prefix_len = len(root_str) + 1
        queue: collections.deque[tuple[Path, int]] = collections.deque([(root, 0)])

        while queue and scanned < self._max_entries_per_root:
            current, depth = queue.popleft()
            if depth > self._max_depth:
                continue
            try:
                with os.scandir(current) as it:
                    dir_entries = list(it)
            except OSError:
                continue

            dir_seen = 0
            for entry in dir_entries:
                if scanned >= self._max_entries_per_root or dir_seen >= per_dir_cap:
                    break
                name = entry.name
                lower_name = name.lower()
                if lower_name in SKIP_SEARCH_DIRS or lower_name.startswith(".") or name.startswith("~$"):
                    continue

                try:
                    if entry.is_symlink():
                        continue
                    is_dir = entry.is_dir(follow_symlinks=False)
                    is_file = entry.is_file(follow_symlinks=False)
                except OSError:
                    continue

                if not is_dir and not is_file:
                    continue
                if is_file:
                    dot = lower_name.rfind(".")
                    if dot > 0 and lower_name[dot:] in SKIP_SEARCH_EXTENSIONS:
                        continue
                    stem_lower = lower_name[:dot] if dot > 0 else lower_name
                else:
                    stem_lower = lower_name

                scanned += 1
                dir_seen += 1
                full_path = entry.path
                rel_lower = (
                    full_path[root_prefix_len:].replace("\\", "/").lower()
                    if len(full_path) > root_prefix_len
                    else lower_name
                )
                norm_n = normalize_app_token(name)
                comp_n = norm_n.replace(" ", "")
                toks_n = tuple(norm_n.split())
                mask_n = _alnum_bitmask(comp_n)
                bi_n = _bigram_bitmask(comp_n)
                if is_dir or stem_lower == lower_name:
                    norm_s, comp_s, toks_s, mask_s, bi_s = norm_n, comp_n, toks_n, mask_n, bi_n
                else:
                    norm_s = normalize_app_token(stem_lower)
                    comp_s = norm_s.replace(" ", "")
                    toks_s = tuple(norm_s.split())
                    mask_s = _alnum_bitmask(comp_s)
                    bi_s = _bigram_bitmask(comp_s)

                out.append(
                    (
                        full_path,
                        name,
                        lower_name,
                        stem_lower,
                        rel_lower,
                        is_dir,
                        depth,
                        norm_n,
                        comp_n,
                        toks_n,
                        mask_n,
                        bi_n,
                        norm_s,
                        comp_s,
                        toks_s,
                        mask_s,
                        bi_s,
                    )
                )

                if is_dir and depth < self._max_depth:
                    queue.append((Path(full_path), depth + 1))

        return out

    @staticmethod
    def _ext_compatible(q_ext: str, t_ext: str) -> bool:
        if not q_ext or not t_ext:
            return False
        if q_ext == t_ext:
            return True
        if _EXT_FAMILIES.get(q_ext) and _EXT_FAMILIES.get(q_ext) == _EXT_FAMILIES.get(t_ext):
            return True
        return _damerau_levenshtein_bounded(q_ext.lstrip("."), t_ext.lstrip("."), max_dist=1) <= 1

    @classmethod
    def _score_leaf(
        cls,
        leaf_low: str,
        leaf_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int],
        q_ext: str,
        stem_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        entry: _IndexEntry,
        *,
        min_score: float = 0.0,
    ) -> float:
        """Typo-tolerant & extension-aware scoring using pre-normalized index metadata."""
        _fp, _name, lower_name, stem_lower, _rel, is_dir, _d, nn, cn, tn, mn, bn, ns, cs, ts, ms, bs = entry
        if lower_name == leaf_low:
            return 1.0
        if stem_lower == leaf_low:
            return 0.97

        if q_ext and stem_profile is not None:
            t_dot = lower_name.rfind(".")
            t_ext = lower_name[t_dot:] if 0 < t_dot < len(lower_name) - 1 else ""
            stem_sim = score_similarity_fast(
                stem_profile,
                ns,
                cs,
                ts,
                ms,
                bs,
                min_score=max(0.0, min_score - 0.04),
            )
            if t_ext and cls._ext_compatible(q_ext, t_ext):
                if stem_profile[0] == ns:
                    return 0.96
                return round(min(0.95, stem_sim + 0.04), 4)
            return round(stem_sim * 0.92, 4)

        best = score_similarity_fast(leaf_profile, nn, cn, tn, mn, bn, min_score=min_score)
        if not is_dir and ns != nn and leaf_profile[0] != nn:
            best = max(best, score_similarity_fast(leaf_profile, ns, cs, ts, ms, bs, min_score=min_score))
        return best

    @classmethod
    def _score_entry(
        cls,
        raw_low: str,
        raw_slash_low: str,
        q_tokens: list[str],
        leaf_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int],
        q_ext: str,
        stem_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        subpath_leaf_low: str,
        subpath_leaf_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        subpath_ext: str,
        subpath_stem_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        subpath_parent_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        parent_phrase_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        last_tok_low: str,
        last_tok_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        last_tok_ext: str,
        last_tok_stem_profile: tuple[str, str, tuple[str, ...], frozenset[str], int, int] | None,
        entry: _IndexEntry,
        *,
        min_score: float = 0.0,
    ) -> float:
        """Multi-signal score: exact name/stem, fuzzy relative subpath, parent+name tokens, and typo similarity."""
        _fp, _name, lower_name, stem_lower, rel_lower = entry[0], entry[1], entry[2], entry[3], entry[4]
        if lower_name == raw_low:
            return 1.0
        if "/" in raw_slash_low:
            if rel_lower == raw_slash_low or rel_lower.endswith("/" + raw_slash_low):
                return 1.0
            if "." not in raw_slash_low.rsplit("/", 1)[-1]:
                rel_no_ext = rel_lower.rsplit(".", 1)[0] if "." in lower_name else rel_lower
                if rel_no_ext == raw_slash_low or rel_no_ext.endswith("/" + raw_slash_low):
                    return 0.98
            if "/" in rel_lower and subpath_leaf_profile is not None and subpath_parent_profile is not None:
                leaf_sim = cls._score_leaf(
                    subpath_leaf_low,
                    subpath_leaf_profile,
                    subpath_ext,
                    subpath_stem_profile,
                    entry,
                    min_score=0.72,
                )
                if leaf_sim >= 0.72:
                    r_parent = rel_lower.rsplit("/", 1)[0]
                    parent_last = r_parent.rsplit("/", 1)[-1]
                    parent_sim = max(
                        score_similarity(subpath_parent_profile[0], parent_last),
                        score_similarity(subpath_parent_profile[0], r_parent.replace("/", " ")),
                    )
                    if parent_sim >= 0.70:
                        return round(min(0.97, 0.65 * leaf_sim + 0.35 * parent_sim), 4)
        if stem_lower == raw_low:
            return 0.97

        if len(q_tokens) >= 2 and last_tok_profile is not None and parent_phrase_profile is not None and "/" in rel_lower:
            leaf_tok_sim = cls._score_leaf(
                last_tok_low,
                last_tok_profile,
                last_tok_ext,
                last_tok_stem_profile,
                entry,
                min_score=0.80,
            )
            if leaf_tok_sim >= 0.80:
                parent_part = rel_lower.rsplit("/", 1)[0]
                parent_last = parent_part.rsplit("/", 1)[-1]
                parent_sim = max(
                    score_similarity(parent_phrase_profile[0], parent_last),
                    score_similarity(parent_phrase_profile[0], parent_part.replace("/", " ")),
                )
                if parent_sim >= 0.72:
                    return round(min(0.96, 0.62 * leaf_tok_sim + 0.38 * parent_sim), 4)

        return cls._score_leaf(raw_low, leaf_profile, q_ext, stem_profile, entry, min_score=min_score)

    @staticmethod
    def _ext_parts(text_low: str) -> tuple[str, str]:
        dot = text_low.rfind(".")
        if 0 < dot < len(text_low) - 1:
            return text_low[dot:], text_low[:dot]
        return "", text_low

    def search(
        self,
        query: str,
        *,
        extra_roots: list[str] | None = None,
        limit: int = 8,
        min_score: float = 0.50,
        kind_preference: Literal["dir", "file"] | None = None,
        only_kind: Literal["dir", "file"] | None = None,
    ) -> list[SearchHit]:
        """Breadth-first similarity & exact-path search over all authorized PC roots."""
        stripped_q, inferred_kind = strip_pc_search_container_words(normalize_spoken_filename(query))
        raw_low = stripped_q.strip().lower()
        raw_slash_low = raw_low.replace("\\", "/").strip("/")
        norm_q = normalize_app_token(stripped_q)
        if not norm_q and not raw_low:
            return []
        effective_kind = kind_preference or inferred_kind
        q_tokens = [t for t in re.split(r"[\s/\\]+", raw_low) if t]

        leaf_profile = prepare_query_profile(raw_low)
        q_ext, q_stem_low = self._ext_parts(raw_low)
        stem_profile = prepare_query_profile(q_stem_low) if q_ext else None

        subpath_leaf_low = ""
        subpath_leaf_profile = None
        subpath_ext = ""
        subpath_stem_profile = None
        subpath_parent_profile = None
        if "/" in raw_slash_low:
            q_parent, subpath_leaf_low = raw_slash_low.rsplit("/", 1)
            subpath_leaf_profile = prepare_query_profile(subpath_leaf_low)
            subpath_ext, sub_stem = self._ext_parts(subpath_leaf_low)
            subpath_stem_profile = prepare_query_profile(sub_stem) if subpath_ext else None
            subpath_parent_profile = prepare_query_profile(q_parent)

        parent_phrase_profile = None
        last_tok_low = ""
        last_tok_profile = None
        last_tok_ext = ""
        last_tok_stem_profile = None
        if len(q_tokens) >= 2:
            last_tok_low = q_tokens[-1]
            last_tok_profile = prepare_query_profile(last_tok_low)
            last_tok_ext, lt_stem = self._ext_parts(last_tok_low)
            last_tok_stem_profile = prepare_query_profile(lt_stem) if last_tok_ext else None
            parent_phrase_profile = prepare_query_profile(" ".join(q_tokens[:-1]))

        roots = self.resolved_roots()
        if extra_roots:
            seen = {str(r).lower() for r in roots}
            for raw in extra_roots:
                if not raw or not raw.strip():
                    continue
                try:
                    p = Path(os.path.expandvars(raw.strip())).resolve()
                    if self._is_forbidden_root(p):
                        continue
                    pk = str(p).lower()
                    if p.exists() and p.is_dir() and pk not in seen:
                        seen.add(pk)
                        roots.insert(0, p)
                except OSError:
                    continue

        hits_by_path: dict[str, SearchHit] = {}
        for root in roots:
            root_str = str(root)
            for entry in self._get_root_entries(root):
                is_dir = entry[5]
                if only_kind == "dir" and not is_dir:
                    continue
                if only_kind == "file" and is_dir:
                    continue
                score = self._score_entry(
                    raw_low,
                    raw_slash_low,
                    q_tokens,
                    leaf_profile,
                    q_ext,
                    stem_profile,
                    subpath_leaf_low,
                    subpath_leaf_profile,
                    subpath_ext,
                    subpath_stem_profile,
                    subpath_parent_profile,
                    parent_phrase_profile,
                    last_tok_low,
                    last_tok_profile,
                    last_tok_ext,
                    last_tok_stem_profile,
                    entry,
                    min_score=min_score,
                )
                if score >= min_score:
                    full_path, name, _ln, _sl, _rl, _id, depth = entry[:7]
                    key = full_path.lower()
                    existing = hits_by_path.get(key)
                    if existing is None or score > existing.score:
                        hits_by_path[key] = SearchHit(
                            path=full_path,
                            name=name,
                            kind="dir" if is_dir else "file",
                            score=score,
                            root=root_str,
                            depth=depth,
                        )

        ranked = sorted(
            hits_by_path.values(),
            key=lambda h: (
                round(h.score + (0.04 if effective_kind and h.kind == effective_kind else 0.0), 4),
                effective_kind is not None and h.kind == effective_kind,
                -h.depth,
                h.kind == "dir" if effective_kind == "dir" else h.kind == "file",
                -len(h.name),
            ),
            reverse=True,
        )
        return ranked[: max(1, limit)]

    def resolve_best(
        self,
        query: str,
        *,
        fallback_ws: str | None = None,
        default_root: str | None = None,
        extra_roots: list[str] | None = None,
        kind_hint: Literal["dir", "file"] | None = None,
        policy: Any | None = None,
        fs_policy: Any | None = None,
        min_score: float = 0.60,
    ) -> GlobalPathResolution:
        """Resolve any bare filename, folder name, subpath, or explicit path globally across the PC.

        Tolerates minor spelling mistakes (in both Voice Mode and Text Mode) across authorized
        C: personal folders and D:/E: data drives, while strictly preserving unsafe Windows
        syntax and Level 3 blocked paths as status='explicit' for policy denial!
        """
        raw = normalize_spoken_filename((query or "").strip().strip("\"'"))
        if not raw:
            return GlobalPathResolution(status="not_found", query="")

        # 1. Preserve unsafe Windows syntax & traversal so security policy rejects them cleanly
        if (
            raw.startswith(("\\\\", "//", "\\??\\"))
            or ".." in Path(raw).parts
            or (re.match(r"^[A-Za-z]:", raw) and not re.match(r"^[A-Za-z]:[\\/]", raw))
        ):
            return GlobalPathResolution(status="explicit", path=raw, query=raw)

        # 2. Explicit Windows drive path (e.g. D:\fe seminar\finalfinaldraft.pptx or typo D:\dl practcal)
        expanded = os.path.expandvars(raw)
        if re.match(r"^[A-Za-z]:[\\/]", expanded):
            exp_path = Path(expanded)
            # Never fuzzy-recover forbidden system/AppData paths; always pass straight to policy!
            if self._is_forbidden_root(exp_path) or not self._passes_policy(expanded, policy=policy, fs_policy=fs_policy):
                return GlobalPathResolution(status="explicit", path=expanded, query=raw)
            try:
                if exp_path.exists():
                    return GlobalPathResolution(status="explicit", path=expanded, query=raw)
            except OSError:
                return GlobalPathResolution(status="explicit", path=expanded, query=raw)

            # Authorized explicit path does not exist verbatim -> try typo-tolerant recovery under that same root!
            matched_root: Path | None = None
            for root_p in self.resolved_roots():
                try:
                    if exp_path.resolve(strict=False).is_relative_to(root_p):
                        if matched_root is None or len(str(root_p)) > len(str(matched_root)):
                            matched_root = root_p
                except (OSError, ValueError):
                    continue
            if matched_root is not None:
                try:
                    rel_tail = str(exp_path.resolve(strict=False).relative_to(matched_root)).replace("\\", "/")
                except ValueError:
                    rel_tail = exp_path.name
                if rel_tail and rel_tail != ".":
                    typo_hits = [
                        h
                        for h in self.search(
                            rel_tail,
                            extra_roots=[str(matched_root)],
                            limit=8,
                            min_score=max(min_score, 0.64),
                            kind_preference=kind_hint,
                        )
                        if self._passes_policy(h.path, policy=policy, fs_policy=fs_policy)
                        and (kind_hint is None or h.kind == kind_hint)
                    ]
                    if typo_hits:
                        top_t = typo_hits[0]
                        ties_t = [h for h in typo_hits if h.score >= 0.94 and (top_t.score - h.score) <= 0.02]
                        if len(ties_t) > 1:
                            return GlobalPathResolution(status="ambiguous", path=ties_t[0].path, candidates=ties_t[:6], query=raw)
                        if top_t.score >= 0.72 and (len(typo_hits) == 1 or top_t.score >= 0.90 or (top_t.score - typo_hits[1].score) >= 0.05):
                            return GlobalPathResolution(status="unique", path=top_t.path, candidates=typo_hits[:6], query=raw)
                        return GlobalPathResolution(status="ambiguous", path=top_t.path, candidates=typo_hits[:6], query=raw)
            return GlobalPathResolution(status="explicit", path=expanded, query=raw)

        # 3. Special Windows user folder / drive phrase ("Desktop", "Dowloads/a.pdf", "OneDrive", "D drive")
        special = resolve_special_user_location(raw)
        if special:
            spec_p = Path(special)
            # If "<SpecialFolder>/<misspelled_file>" doesn't exist verbatim, search inside that special folder!
            if ("/" in raw or "\\" in raw) and not spec_p.exists() and spec_p.parent.is_dir():
                leaf_tail = raw.replace("\\", "/").split("/", 1)[1].strip()
                sub_hits = [
                    h
                    for h in self.search(
                        leaf_tail,
                        extra_roots=[str(spec_p.parent)],
                        limit=8,
                        min_score=max(min_score, 0.62),
                        kind_preference=kind_hint,
                    )
                    if self._passes_policy(h.path, policy=policy, fs_policy=fs_policy)
                    and (kind_hint is None or h.kind == kind_hint)
                ]
                if sub_hits:
                    top_s = sub_hits[0]
                    if top_s.score >= 0.72 and (len(sub_hits) == 1 or (top_s.score - sub_hits[1].score) >= 0.05):
                        return GlobalPathResolution(status="unique", path=top_s.path, candidates=sub_hits[:6], query=raw)
                    return GlobalPathResolution(status="ambiguous", path=top_s.path, candidates=sub_hits[:6], query=raw)
            return GlobalPathResolution(status="exact", path=special, query=raw)

        # 4. Direct existing match inside fallback_ws or default_root
        stripped_q, inferred_kind = strip_pc_search_container_words(raw)
        eff_kind = kind_hint or inferred_kind
        for base in (fallback_ws, default_root):
            if not base:
                continue
            for cand_name in (raw, stripped_q):
                if not cand_name:
                    continue
                try:
                    cand = (Path(base) / cand_name).resolve(strict=False)
                    if not cand.exists():
                        continue
                    if eff_kind == "file" and not cand.is_file():
                        continue
                    if eff_kind == "dir" and not cand.is_dir():
                        continue
                    if self._passes_policy(str(cand), policy=policy, fs_policy=fs_policy):
                        return GlobalPathResolution(status="exact", path=str(cand), query=raw)
                except OSError:
                    continue

        # 5. Global BFS search across all authorized PC roots (D:\, E:\..., Desktop, Documents, Downloads, Pictures, OneDrive...)
        search_extra = list(extra_roots or [])
        for base in (fallback_ws, default_root):
            if base and base not in search_extra:
                search_extra.append(base)

        raw_hits = self.search(
            stripped_q or raw,
            extra_roots=search_extra,
            limit=12,
            min_score=min_score,
            kind_preference=eff_kind,
            only_kind=eff_kind,
        )
        filtered = [
            h
            for h in raw_hits
            if self._passes_policy(h.path, policy=policy, fs_policy=fs_policy)
            and (eff_kind is None or h.kind == eff_kind)
        ]
        if not filtered:
            return GlobalPathResolution(status="not_found", path=None, candidates=[], query=raw)

        top = filtered[0]
        # Detect multiple exact/near-identical matches (e.g. same filename in two different folders!)
        exact_ties = [h for h in filtered if h.score >= 0.94 and (top.score - h.score) <= 0.02]
        if len(exact_ties) > 1:
            return GlobalPathResolution(
                status="ambiguous",
                path=exact_ties[0].path,
                candidates=exact_ties[:8],
                query=raw,
            )

        if top.score >= 0.72 and (
            len(filtered) == 1
            or top.score >= 0.94
            or (top.score - filtered[1].score) >= 0.05
        ):
            return GlobalPathResolution(
                status="unique",
                path=top.path,
                candidates=filtered[:6],
                query=raw,
            )

        # Close fuzzy similarity matches -> surface them as clickable 1-click suggestions!
        close_hits = [h for h in filtered if (top.score - h.score) < 0.12]
        return GlobalPathResolution(
            status="ambiguous",
            path=top.path,
            candidates=close_hits[:6],
            query=raw,
        )

    @staticmethod
    def _passes_policy(path_str: str, *, policy: Any | None = None, fs_policy: Any | None = None) -> bool:
        if fs_policy is not None:
            try:
                dec = fs_policy.classify_path(path_str)
                if not dec.allowed or dec.access_level.value == "level_3_blocked":
                    return False
            except Exception:
                return False
        if policy is not None:
            try:
                in_scope, _res, _m = policy.validate_path(path_str, allow_read_roots=True)
                if not in_scope or policy.is_private_path(path_str):
                    return False
            except Exception:
                return False
        return True
