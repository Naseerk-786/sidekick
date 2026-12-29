"""Safe, fast, similarity-ranked PC-wide file and folder search across configured user roots."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from agents.app_discovery import normalize_app_token, score_similarity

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


class PCFileSearch:
    """Depth-capped similarity search over user-configured PC roots (read-only metadata)."""

    def __init__(
        self,
        search_roots: list[str] | None = None,
        *,
        max_depth: int = 3,
        max_entries_per_root: int = 1500,
    ) -> None:
        self._raw_roots = list(search_roots or [])
        self._max_depth = max(1, max_depth)
        self._max_entries_per_root = max(100, max_entries_per_root)

    def resolved_roots(self) -> list[Path]:
        """Expand environment variables and return existing canonical search roots."""
        roots: list[Path] = []
        seen: set[Path] = set()
        for raw in self._raw_roots:
            if not raw or not raw.strip():
                continue
            try:
                p = Path(os.path.expandvars(raw.strip())).resolve()
                if p.exists() and p.is_dir() and p not in seen:
                    seen.add(p)
                    roots.append(p)
            except OSError:
                continue
        return roots

    def search(
        self,
        query: str,
        *,
        extra_roots: list[str] | None = None,
        limit: int = 8,
        min_score: float = 0.50,
    ) -> list[SearchHit]:
        """Search configured PC roots and rank files/folders by multi-signal similarity."""
        norm_q = normalize_app_token(query)
        if not norm_q:
            return []

        roots = self.resolved_roots()
        if extra_roots:
            seen = set(roots)
            for raw in extra_roots:
                try:
                    p = Path(os.path.expandvars(raw.strip())).resolve()
                    if p.exists() and p.is_dir() and p not in seen:
                        seen.add(p)
                        roots.insert(0, p)
                except OSError:
                    continue

        hits_by_path: dict[str, SearchHit] = {}
        for root in roots:
            scanned = [0]
            self._walk(root, root, norm_q, depth=0, scanned=scanned, min_score=min_score, out=hits_by_path)

        ranked = sorted(
            hits_by_path.values(),
            key=lambda h: (round(h.score, 4), -h.depth, h.kind == "file", -len(h.name)),
            reverse=True,
        )
        return ranked[: max(1, limit)]

    def _walk(
        self,
        root: Path,
        current: Path,
        norm_q: str,
        *,
        depth: int,
        scanned: list[int],
        min_score: float,
        out: dict[str, SearchHit],
    ) -> None:
        if depth > self._max_depth or scanned[0] >= self._max_entries_per_root:
            return
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            return

        for entry in entries:
            if scanned[0] >= self._max_entries_per_root:
                return
            name = entry.name
            lower_name = name.lower()
            if lower_name in SKIP_SEARCH_DIRS or lower_name.startswith(".") or name.startswith("~$"):
                continue

            try:
                is_symlink = entry.is_symlink()
                if is_symlink:
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                continue

            if not is_dir and not is_file:
                continue
            if is_file and Path(name).suffix.lower() in SKIP_SEARCH_EXTENSIONS:
                continue
            scanned[0] += 1

            p = Path(entry.path)
            stem = p.stem if is_file else name
            score = max(
                score_similarity(norm_q, name),
                score_similarity(norm_q, stem),
            )
            if score >= min_score:
                key = str(p)
                existing = out.get(key)
                if existing is None or score > existing.score:
                    out[key] = SearchHit(
                        path=key,
                        name=name,
                        kind="dir" if is_dir else "file",
                        score=score,
                        root=str(root),
                        depth=depth,
                    )

            if is_dir and depth < self._max_depth:
                self._walk(
                    root,
                    p,
                    norm_q,
                    depth=depth + 1,
                    scanned=scanned,
                    min_score=min_score,
                    out=out,
                )
