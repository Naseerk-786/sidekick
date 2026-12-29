"""Advanced multi-drive search, duplicate detection, intelligent file organization, and batch operations."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filesystem.fs_core import FileSystemCore, FileSystemError, _human_size, _iso_ts

CATEGORY_EXTENSIONS: dict[str, set[str]] = {
    "pdf": {".pdf"},
    "image": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".ico", ".tiff", ".heic"},
    "video": {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv"},
    "audio": {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"},
    "document": {".doc", ".docx", ".pdf", ".txt", ".md", ".rtf", ".odt"},
    "spreadsheet": {".xlsx", ".xls", ".csv", ".ods", ".tsv"},
    "presentation": {".ppt", ".pptx", ".odp"},
    "code": {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".scss", ".json", ".yaml", ".yml",
        ".xml", ".sql", ".c", ".cpp", ".h", ".java", ".go", ".rs", ".ipynb", ".ps1", ".sh",
    },
    "archive": {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz"},
    "installer": {".exe", ".msi", ".msix"},
}

ORGANIZE_TYPE_BUCKETS: tuple[tuple[str, set[str]], ...] = (
    ("PDFs", {".pdf"}),
    ("Documents", {".doc", ".docx", ".txt", ".md", ".rtf", ".odt"}),
    ("Spreadsheets", {".xlsx", ".xls", ".csv", ".ods", ".tsv"}),
    ("Presentations", {".ppt", ".pptx", ".odp"}),
    ("Images", CATEGORY_EXTENSIONS["image"]),
    ("Videos", CATEGORY_EXTENSIONS["video"]),
    ("Audio", CATEGORY_EXTENSIONS["audio"]),
    ("Archives", CATEGORY_EXTENSIONS["archive"]),
    ("Code", CATEGORY_EXTENSIONS["code"]),
    ("Installers", CATEGORY_EXTENSIONS["installer"]),
)

_SCREENSHOT_RE = re.compile(r"(screenshot|screen[\s_-]?shot|snip|capture|img_\d+)", flags=re.I)


class FileSearchOrganizer:
    """Multi-drive search, content search, duplicate finder, organizer, bulk rename & batch replace."""

    def __init__(self, core: FileSystemCore) -> None:
        self._core = core
        self._policy = core.policy

    @staticmethod
    def _extract_searchable_text(path: Path, max_chars: int = 120000) -> str:
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                import logging
                from pypdf import PdfReader

                logging.getLogger("pypdf").setLevel(logging.ERROR)
                reader = PdfReader(str(path), strict=False)
                parts: list[str] = []
                for page in reader.pages[:25]:
                    parts.append(page.extract_text() or "")
                    if sum(len(x) for x in parts) >= max_chars:
                        break
                return "\n".join(parts)[:max_chars]
            if ext == ".docx":
                from docx import Document

                doc = Document(str(path))
                return "\n".join(p.text for p in doc.paragraphs)[:max_chars]
            if ext == ".xlsx":
                from openpyxl import load_workbook

                wb = load_workbook(str(path), read_only=True, data_only=True)
                bits: list[str] = []
                for ws in wb.worksheets[:5]:
                    for row in ws.iter_rows(max_row=200, values_only=True):
                        bits.append(" ".join(str(c) for c in row if c is not None))
                wb.close()
                return "\n".join(bits)[:max_chars]
            if ext in CATEGORY_EXTENSIONS["code"] | {".txt", ".md", ".csv", ".log", ".ini", ".cfg", ".toml", ".env"}:
                if path.stat().st_size <= 2 * 1024 * 1024:
                    return path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        except Exception:
            return ""
        return ""

    def search_files(
        self,
        *,
        roots: list[str] | None = None,
        name_query: str = "",
        wildcard: str = "",
        regex_pattern: str = "",
        extensions: list[str] | None = None,
        category: str = "",
        content_keyword: str = "",
        min_size_bytes: int | None = None,
        max_size_bytes: int | None = None,
        modified_within_days: float | None = None,
        created_within_days: float | None = None,
        empty_files_only: bool = False,
        empty_dirs_only: bool = False,
        broken_links_only: bool = False,
        include_dirs: bool = False,
        similar_to: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Advanced policy-enforced file & folder search across one or multiple permitted drives/dirs."""
        search_roots: list[Path] = []
        if roots:
            for r in roots:
                rp = self._core.resolve_path(r)
                p, _ = self._core._require("search", rp)
                if p.is_dir():
                    search_roots.append(p)
        else:
            for p in self._policy.get_level1_roots():
                if p.is_dir():
                    search_roots.append(p)

        if not search_roots:
            raise FileSystemError("No accessible directories available for search.")

        ext_filter: set[str] = set()
        if extensions:
            for e in extensions:
                clean = e.strip().lower()
                if clean:
                    ext_filter.add(clean if clean.startswith(".") else f".{clean}")
        if category and category.strip().lower() in CATEGORY_EXTENSIONS:
            ext_filter |= CATEGORY_EXTENSIONS[category.strip().lower()]

        compiled_re = None
        if regex_pattern.strip():
            try:
                compiled_re = re.compile(regex_pattern.strip(), flags=re.I)
            except re.error as exc:
                raise FileSystemError(f"Invalid search regex `{regex_pattern}`: {exc}") from exc

        now = time.time()
        mod_cutoff = (now - modified_within_days * 86400.0) if modified_within_days is not None else None
        cre_cutoff = (now - created_within_days * 86400.0) if created_within_days is not None else None
        name_low = name_query.strip().lower()
        name_tokens = [t for t in re.split(r"[\s_\-]+", name_low) if t]
        kw_low = content_keyword.strip().lower()
        sim_low = similar_to.strip().lower()

        matches: list[dict[str, Any]] = []
        scanned_count = 0
        max_scan = 25000
        skip_heavy = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}

        for root_dir in search_roots:
            for cur_root, dirs, files in os.walk(root_dir):
                # Prune Level 3 blocked directories and heavy virtual envs
                safe_dirs: list[str] = []
                for d in dirs:
                    dp = Path(cur_root) / d
                    if d.lower() in skip_heavy or self._policy.is_path_blocked(str(dp)):
                        continue
                    if broken_links_only:
                        try:
                            if dp.is_symlink() and not dp.exists():
                                matches.append({"path": str(dp), "name": d, "is_dir": True, "issue": "broken_symlink"})
                        except OSError:
                            pass
                    if empty_dirs_only:
                        try:
                            if not any(dp.iterdir()):
                                matches.append({"path": str(dp), "name": d, "is_dir": True, "size": 0, "size_human": "0 B"})
                        except OSError:
                            pass
                    elif include_dirs and not empty_files_only and not kw_low and not ext_filter:
                        if self._match_name(d, name_low, name_tokens, wildcard, compiled_re, sim_low):
                            matches.append({"path": str(dp), "name": d, "is_dir": True, "size": 0, "size_human": "—"})
                    safe_dirs.append(d)
                    if len(matches) >= limit:
                        break
                dirs[:] = safe_dirs
                if len(matches) >= limit or scanned_count >= max_scan:
                    break

                if empty_dirs_only:
                    continue

                for fn in files:
                    scanned_count += 1
                    if scanned_count > max_scan or len(matches) >= limit:
                        break
                    fp = Path(cur_root) / fn
                    if self._policy.is_path_blocked(str(fp)):
                        continue
                    if broken_links_only:
                        try:
                            if fp.is_symlink() and not fp.exists():
                                matches.append({"path": str(fp), "name": fn, "is_dir": False, "issue": "broken_symlink"})
                        except OSError:
                            pass
                        continue

                    ext = fp.suffix.lower()
                    if ext_filter and ext not in ext_filter:
                        continue
                    if not self._match_name(fn, name_low, name_tokens, wildcard, compiled_re, sim_low):
                        continue

                    try:
                        st = fp.stat()
                    except OSError:
                        continue

                    if empty_files_only and st.st_size != 0:
                        continue
                    if min_size_bytes is not None and st.st_size < min_size_bytes:
                        continue
                    if max_size_bytes is not None and st.st_size > max_size_bytes:
                        continue
                    if mod_cutoff is not None and st.st_mtime < mod_cutoff:
                        continue
                    if cre_cutoff is not None and st.st_ctime < cre_cutoff:
                        continue

                    snippet = ""
                    if kw_low:
                        body = self._extract_searchable_text(fp)
                        idx = body.lower().find(kw_low)
                        if idx < 0:
                            continue
                        start_i = max(0, idx - 50)
                        snippet = body[start_i : idx + len(kw_low) + 80].replace("\n", " ").strip()

                    matches.append(
                        {
                            "path": str(fp),
                            "name": fn,
                            "is_dir": False,
                            "extension": ext,
                            "size": st.st_size,
                            "size_human": _human_size(st.st_size),
                            "modified": _iso_ts(st.st_mtime),
                            "mtime_epoch": st.st_mtime,
                            "snippet": snippet,
                        }
                    )
            if len(matches) >= limit or scanned_count >= max_scan:
                break

        matches.sort(key=lambda m: float(m.get("mtime_epoch") or 0.0), reverse=True)
        return {
            "roots": [str(r) for r in search_roots],
            "count": len(matches),
            "scanned_files": scanned_count,
            "matches": matches[:limit],
        }

    @staticmethod
    def _match_name(
        filename: str,
        name_low: str,
        name_tokens: list[str],
        wildcard: str,
        compiled_re: re.Pattern[str] | None,
        sim_low: str,
    ) -> bool:
        low = filename.lower()
        if wildcard and not fnmatch.fnmatch(low, wildcard.lower()):
            return False
        if compiled_re is not None and not compiled_re.search(filename):
            return False
        if sim_low:
            ratio = difflib.SequenceMatcher(None, sim_low, Path(filename).stem.lower()).ratio()
            if ratio < 0.62 and sim_low not in low:
                return False
        if name_low:
            if name_low in low:
                return True
            if name_tokens and all(tok in low for tok in name_tokens):
                return True
            return False
        return True

    def find_duplicates(
        self,
        raw_roots: list[str],
        *,
        category: str = "",
        extensions: list[str] | None = None,
        min_size_bytes: int = 1,
        max_groups: int = 40,
    ) -> dict[str, Any]:
        """Fast 2-stage duplicate detector (file size -> SHA-256) across folders or drives."""
        roots: list[Path] = []
        for r in raw_roots:
            p, _ = self._core._require("duplicates", self._core.resolve_path(r))
            if p.is_dir():
                roots.append(p)
        if not roots:
            raise FileSystemError("Specify an accessible folder or drive to scan for duplicates.")

        ext_filter: set[str] = set()
        if extensions:
            ext_filter |= {e if e.startswith(".") else f".{e}" for e in (x.lower().strip() for x in extensions) if e}
        if category and category.lower() in CATEGORY_EXTENSIONS:
            ext_filter |= CATEGORY_EXTENSIONS[category.lower()]

        by_size: dict[int, list[Path]] = {}
        skip_heavy = {".git", ".venv", "venv", "node_modules", "__pycache__"}
        scanned = 0
        for root_dir in roots:
            for cur_root, dirs, files in os.walk(root_dir):
                dirs[:] = [
                    d for d in dirs
                    if d.lower() not in skip_heavy and not self._policy.is_path_blocked(str(Path(cur_root) / d))
                ]
                for fn in files:
                    scanned += 1
                    if scanned > 25000:
                        break
                    fp = Path(cur_root) / fn
                    if self._policy.is_path_blocked(str(fp)):
                        continue
                    if ext_filter and fp.suffix.lower() not in ext_filter:
                        continue
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        continue
                    if sz < min_size_bytes or sz > 500 * 1024 * 1024:
                        continue
                    by_size.setdefault(sz, []).append(fp)

        groups: list[dict[str, Any]] = []
        wasted_bytes = 0
        for sz, paths in by_size.items():
            if len(paths) < 2:
                continue
            by_hash: dict[str, list[Path]] = {}
            for fp in paths:
                try:
                    h = self._core.file_hashes(fp)["sha256"]
                except OSError:
                    continue
                by_hash.setdefault(h, []).append(fp)
            for h, dupes in by_hash.items():
                if len(dupes) >= 2:
                    dupes.sort(key=lambda p: p.stat().st_mtime)
                    reclaim = sz * (len(dupes) - 1)
                    wasted_bytes += reclaim
                    groups.append(
                        {
                            "sha256": h[:16],
                            "size": sz,
                            "size_human": _human_size(sz),
                            "keep": str(dupes[0]),
                            "duplicates": [str(p) for p in dupes[1:]],
                            "all_paths": [str(p) for p in dupes],
                        }
                    )

        groups.sort(key=lambda g: g["size"] * len(g["duplicates"]), reverse=True)
        return {
            "roots": [str(r) for r in roots],
            "scanned_files": scanned,
            "group_count": len(groups),
            "reclaimable_bytes": wasted_bytes,
            "reclaimable_human": _human_size(wasted_bytes),
            "groups": groups[:max_groups],
        }

    # --- 7 & 10. File Organization (Dry-Run Plan + Atomic Execution with Undo) ---

    def plan_organize(
        self,
        raw_dir: str,
        *,
        strategy: str = "by_type",
        target_dir: str | None = None,
        custom_rules: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build a preview plan for organizing files without touching disk yet."""
        src_dir, _ = self._core._require("bulk_organize", self._core.resolve_path(raw_dir), is_bulk=True)
        if not src_dir.is_dir():
            raise FileSystemError(f"Directory not found: `{src_dir}`.")

        dst_root = src_dir
        if target_dir:
            dst_root, _ = self._core._require("bulk_organize", self._core.resolve_path(target_dir), is_bulk=True)

        strat = strategy.strip().lower()
        moves: list[dict[str, str]] = []
        bucket_counts: dict[str, int] = {}

        for entry in sorted(src_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or self._policy.is_path_blocked(str(entry)):
                continue
            ext = entry.suffix.lower()
            bucket = ""

            if strat == "screenshots":
                if ext in CATEGORY_EXTENSIONS["image"] and _SCREENSHOT_RE.search(entry.name):
                    bucket = "Screenshots" if dst_root.name.lower() != "screenshots" else ""
                else:
                    continue
            elif strat == "by_date":
                dt = datetime.fromtimestamp(entry.stat().st_mtime, tz=timezone.utc).astimezone()
                bucket = dt.strftime("%Y-%m")
            elif strat == "by_extension":
                bucket = (ext.lstrip(".").upper() + "_Files") if ext else "Other"
            elif custom_rules and ext in custom_rules:
                bucket = custom_rules[ext]
            else:
                bucket = "Other"
                for b_name, exts in ORGANIZE_TYPE_BUCKETS:
                    if ext in exts:
                        bucket = b_name
                        break

            dest_folder = (dst_root / bucket) if bucket else dst_root
            dest_path = dest_folder / entry.name
            if dest_path.resolve(strict=False) == entry.resolve(strict=False):
                continue
            moves.append({"src": str(entry), "dst": str(dest_path), "bucket": bucket or dst_root.name})
            bucket_counts[bucket or dst_root.name] = bucket_counts.get(bucket or dst_root.name, 0) + 1

        return {
            "source_dir": str(src_dir),
            "dest_root": str(dst_root),
            "strategy": strat,
            "total_moves": len(moves),
            "bucket_counts": bucket_counts,
            "moves": moves,
        }

    def execute_organize_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Execute an approved organize plan with conflict suffixing and single atomic undo batch."""
        moves: list[dict[str, str]] = list(plan.get("moves") or [])
        completed: list[dict[str, str]] = []
        undo_steps: list[dict[str, Any]] = []
        errors: list[str] = []

        for item in moves:
            try:
                src, _ = self._core._require("bulk_organize", item["src"], is_bulk=True)
                dst, _ = self._core._require("bulk_organize", item["dst"], is_bulk=True)
                if not src.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst = self._core._unique_dest(dst)
                shutil.move(str(src), str(dst))
                completed.append({"src": str(src), "dst": str(dst)})
                undo_steps.append({"action": "move_back", "current": str(dst), "original": str(src)})
            except Exception as exc:
                errors.append(f"{Path(item['src']).name}: {exc}")

        if undo_steps:
            self._core.state.push_undo(
                "bulk_organize",
                f"Organized {len(completed)} file(s) in `{Path(plan.get('source_dir', '')).name}` ({plan.get('strategy')})",
                undo_steps,
            )
        return {"ok": not errors, "moved_count": len(completed), "errors": errors, "completed": completed[:25]}

    # --- Bulk Rename & Batch Text Replace ---

    def plan_bulk_rename(
        self,
        raw_dir: str,
        *,
        mode: str = "date_prefix",
        find_text: str = "",
        replace_text: str = "",
        prefix: str = "",
        extensions: list[str] | None = None,
    ) -> dict[str, Any]:
        src_dir, _ = self._core._require("bulk_rename", self._core.resolve_path(raw_dir), is_bulk=True)
        if not src_dir.is_dir():
            raise FileSystemError(f"Directory not found: `{src_dir}`.")

        ext_filter = {e if e.startswith(".") else f".{e}" for e in (x.lower().strip() for x in (extensions or [])) if e}
        renames: list[dict[str, str]] = []
        files = sorted([p for p in src_dir.iterdir() if p.is_file()], key=lambda p: p.name.lower())
        seq = 1
        for fp in files:
            if self._policy.is_path_blocked(str(fp)):
                continue
            if ext_filter and fp.suffix.lower() not in ext_filter:
                continue

            new_name = fp.name
            m = mode.strip().lower()
            if m == "date_prefix":
                dt = datetime.fromtimestamp(fp.stat().st_ctime, tz=timezone.utc).astimezone().strftime("%Y-%m-%d")
                if not fp.name.startswith(dt):
                    new_name = f"{dt}_{fp.name}"
            elif m == "replace" and find_text:
                new_name = fp.name.replace(find_text, replace_text)
            elif m == "regex" and find_text:
                new_name = re.sub(find_text, replace_text, fp.name)
            elif m == "slugify":
                slug = re.sub(r"[^A-Za-z0-9._\-]+", "_", fp.stem).strip("_").lower() or fp.stem
                new_name = f"{slug}{fp.suffix.lower()}"
            elif m == "sequential":
                base = prefix.strip() or src_dir.name
                new_name = f"{base}_{seq:03d}{fp.suffix.lower()}"
                seq += 1

            if new_name != fp.name:
                renames.append({"src": str(fp), "dst": str(fp.parent / new_name), "old_name": fp.name, "new_name": new_name})

        return {"dir": str(src_dir), "mode": mode, "count": len(renames), "renames": renames}

    def execute_bulk_rename(self, plan: dict[str, Any]) -> dict[str, Any]:
        done: list[dict[str, str]] = []
        undo_steps: list[dict[str, Any]] = []
        errors: list[str] = []
        for item in plan.get("renames") or []:
            try:
                src, _ = self._core._require("bulk_rename", item["src"], is_bulk=True)
                dst, _ = self._core._require("bulk_rename", item["dst"], is_bulk=True)
                if not src.exists():
                    continue
                is_case_only = str(src).lower() == str(dst).lower()
                if dst.exists() and not is_case_only:
                    dst = self._core._unique_dest(dst)
                src.rename(dst)
                done.append({"old": src.name, "new": dst.name})
                undo_steps.append({"action": "move_back", "current": str(dst), "original": str(src)})
            except Exception as exc:
                errors.append(f"{item.get('old_name')}: {exc}")
        if undo_steps:
            self._core.state.push_undo("bulk_rename", f"Bulk renamed {len(done)} file(s)", undo_steps)
        return {"ok": not errors, "renamed_count": len(done), "errors": errors, "renamed": done[:25]}

    def batch_text_replace(
        self,
        raw_dir: str,
        find_text: str,
        replace_text: str,
        *,
        extensions: list[str] | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Preview or apply text replacement across multiple text/code files with version snapshots & undo."""
        if not find_text:
            raise FileSystemError("Specify text to find for batch replace.")
        root_dir, _ = self._core._require("bulk_replace", self._core.resolve_path(raw_dir), is_bulk=True, is_overwrite=True)
        if not root_dir.is_dir():
            raise FileSystemError(f"Directory not found: `{root_dir}`.")

        allowed_exts = (
            {e if e.startswith(".") else f".{e}" for e in (x.lower().strip() for x in extensions) if e}
            if extensions
            else (CATEGORY_EXTENSIONS["code"] | {".txt", ".md", ".csv"})
        )
        affected: list[dict[str, Any]] = []
        undo_steps: list[dict[str, Any]] = []

        for cur_root, dirs, files in os.walk(root_dir):
            dirs[:] = [
                d for d in dirs
                if d.lower() not in {".git", ".venv", "node_modules", "__pycache__"}
                and not self._policy.is_path_blocked(str(Path(cur_root) / d))
            ]
            for fn in files:
                fp = Path(cur_root) / fn
                if fp.suffix.lower() not in allowed_exts or self._policy.is_path_blocked(str(fp)):
                    continue
                try:
                    if fp.stat().st_size > 2 * 1024 * 1024:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                occurrences = text.count(find_text)
                if occurrences <= 0:
                    continue
                affected.append({"path": str(fp), "occurrences": occurrences})
                if not dry_run:
                    snap = self._core.state.snapshot_file(fp, reason="batch_replace")
                    fp.write_text(text.replace(find_text, replace_text), encoding="utf-8")
                    if snap:
                        undo_steps.append(
                            {"action": "restore_snapshot", "target": str(fp), "snapshot": snap["snapshot_path"]}
                        )

        if not dry_run and undo_steps:
            self._core.state.push_undo("bulk_replace", f"Batch replaced text in {len(undo_steps)} file(s)", undo_steps)

        return {
            "ok": True,
            "dry_run": dry_run,
            "dir": str(root_dir),
            "files_matched": len(affected),
            "total_occurrences": sum(a["occurrences"] for a in affected),
            "affected": affected[:40],
        }

    def generate_folder_report(self, raw_dir: str) -> str:
        """Produce a structured Markdown directory index & statistics report."""
        stats = self._core.folder_stats(raw_dir)
        lines = [
            f"# Directory Report: `{stats['path']}`",
            "",
            f"- **Total Size:** {stats['total_human']}",
            f"- **Files:** {stats['file_count']} · **Subfolders:** {stats['dir_count']}",
            "",
            "## Top File Extensions",
        ]
        for row in stats["top_extensions"]:
            lines.append(f"- `{row['ext']}` — {row['count']} file(s) ({row['size_human']})")
        lines.append("\n## Largest Files")
        for lf in stats["largest_files"][:8]:
            lines.append(f"- `{lf['path']}` ({lf['size_human']})")
        return "\n".join(lines)
