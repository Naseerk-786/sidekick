"""Direct Jupyter .ipynb JSON parser extracting recent cells, outputs, and Python tracebacks."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from security.policy_engine import PolicyEngine

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_IPYNB_NAME_RE = re.compile(r"([A-Za-z0-9_.\- ]+\.ipynb)\b", flags=re.I)
_MAX_NOTEBOOK_BYTES = 10 * 1024 * 1024

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    "dist",
    "build",
    "site-packages",
}


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences from Jupyter traceback lines."""
    return _ANSI_ESCAPE_RE.sub("", text)


def _join_lines(raw: object) -> str:
    if isinstance(raw, list):
        return "".join(str(x) for x in raw)
    if isinstance(raw, str):
        return raw
    return ""


class NotebookCellContext(BaseModel):
    """Normalized summary of a single Jupyter notebook cell."""

    cell_index: int
    cell_type: str = "code"
    execution_count: int | None = None
    source_preview: str = ""
    output_text: str = ""
    error_ename: str = ""
    error_evalue: str = ""
    traceback_text: str = ""


class NotebookContext(BaseModel):
    """Structured context extracted from an active .ipynb file on disk."""

    notebook_path: str
    notebook_name: str
    modified_ts: float = 0.0
    total_cells: int = 0
    recent_cells: list[NotebookCellContext] = Field(default_factory=list)
    latest_error_summary: str = ""
    latest_traceback: str = ""


class IpynbReader:
    """Pure-stdlib Jupyter notebook locator and traceback/cell extractor."""

    def __init__(self, *, policy: PolicyEngine | None = None, max_depth: int = 3) -> None:
        self._policy = policy
        self._max_depth = max(1, max_depth)

    def _is_path_allowed(self, candidate: Path) -> bool:
        if self._policy is None:
            return True
        ok, _res, _msg = self._policy.validate_path(str(candidate), allow_read_roots=True)
        return ok

    def find_active_notebook(
        self,
        workspace_roots: list[str],
        *,
        window_title: str = "",
        max_entries: int = 1200,
    ) -> Path | None:
        """Locate the active .ipynb matching window_title or the most recently modified notebook."""
        title_hint = ""
        m_title = _IPYNB_NAME_RE.search(window_title or "")
        if m_title:
            title_hint = m_title.group(1).strip().lower()

        candidates: list[tuple[bool, float, Path]] = []
        seen: set[Path] = set()

        for raw_root in workspace_roots:
            if not raw_root:
                continue
            try:
                root = Path(os.path.expandvars(raw_root)).resolve()
                if not root.exists() or not root.is_dir():
                    continue
            except OSError:
                continue

            scanned = [0]
            self._walk_notebooks(root, depth=0, scanned=scanned, max_entries=max_entries, out=candidates, seen=seen, title_hint=title_hint)

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def _walk_notebooks(
        self,
        current: Path,
        *,
        depth: int,
        scanned: list[int],
        max_entries: int,
        out: list[tuple[bool, float, Path]],
        seen: set[Path],
        title_hint: str,
    ) -> None:
        if depth > self._max_depth or scanned[0] >= max_entries:
            return
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            return

        for entry in entries:
            if scanned[0] >= max_entries:
                return
            lower_name = entry.name.lower()
            if lower_name in _SKIP_DIRS or lower_name.startswith("."):
                continue
            try:
                if entry.is_symlink():
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                continue
            scanned[0] += 1
            p = Path(entry.path)
            if is_file and lower_name.endswith(".ipynb"):
                try:
                    resolved = p.resolve()
                    if resolved in seen or not self._is_path_allowed(resolved):
                        continue
                    seen.add(resolved)
                    mtime = resolved.stat().st_mtime
                    title_match = bool(title_hint) and (
                        resolved.name.lower() == title_hint or title_hint in resolved.name.lower()
                    )
                    out.append((title_match, mtime, resolved))
                except OSError:
                    continue
            elif is_dir and depth < self._max_depth:
                self._walk_notebooks(
                    p,
                    depth=depth + 1,
                    scanned=scanned,
                    max_entries=max_entries,
                    out=out,
                    seen=seen,
                    title_hint=title_hint,
                )

    def read_notebook(
        self,
        notebook_path: str | Path,
        *,
        max_cells: int = 5,
        max_chars_per_cell: int = 900,
        max_traceback_chars: int = 1800,
    ) -> NotebookContext | None:
        """Parse an .ipynb JSON file and extract recent executed cells and latest traceback."""
        try:
            path = Path(notebook_path).resolve()
            if not path.is_file() or path.suffix.lower() != ".ipynb":
                return None
            if not self._is_path_allowed(path):
                return None
            stat = path.stat()
            if stat.st_size <= 0 or stat.st_size > _MAX_NOTEBOOK_BYTES:
                return None
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None

        if not isinstance(data, dict):
            return None
        raw_cells = data.get("cells")
        if not isinstance(raw_cells, list):
            return None

        parsed_cells: list[NotebookCellContext] = []
        latest_err_summary = ""
        latest_tb = ""

        for idx, cell in enumerate(raw_cells):
            if not isinstance(cell, dict):
                continue
            ctype = str(cell.get("cell_type") or "code")
            src = _join_lines(cell.get("source")).strip()
            if not src and ctype != "code":
                continue

            exec_cnt = cell.get("execution_count")
            exec_int = int(exec_cnt) if isinstance(exec_cnt, int) else None

            out_chunks: list[str] = []
            err_ename = ""
            err_evalue = ""
            tb_text = ""

            for out_item in cell.get("outputs") or []:
                if not isinstance(out_item, dict):
                    continue
                otype = str(out_item.get("output_type") or "")
                if otype == "error":
                    err_ename = strip_ansi(str(out_item.get("ename") or "")).strip()
                    err_evalue = strip_ansi(str(out_item.get("evalue") or "")).strip()
                    raw_tb = out_item.get("traceback") or []
                    if isinstance(raw_tb, list):
                        tb_text = strip_ansi("\n".join(str(ln) for ln in raw_tb)).strip()
                    else:
                        tb_text = strip_ansi(str(raw_tb)).strip()
                    if len(tb_text) > max_traceback_chars:
                        tb_text = tb_text[-max_traceback_chars:]
                    latest_err_summary = f"{err_ename}: {err_evalue}".strip(": ")
                    latest_tb = tb_text
                elif otype == "stream":
                    txt = strip_ansi(_join_lines(out_item.get("text"))).strip()
                    if txt:
                        out_chunks.append(txt[:400])
                elif otype in {"execute_result", "display_data"}:
                    data_map = out_item.get("data")
                    if isinstance(data_map, dict):
                        plain = strip_ansi(_join_lines(data_map.get("text/plain"))).strip()
                        if plain:
                            out_chunks.append(plain[:350])
                        if "image/png" in data_map:
                            out_chunks.append("[plot/image output present]")

            src_preview = src if len(src) <= max_chars_per_cell else (src[:max_chars_per_cell] + "\n... (truncated)")
            out_preview = "\n".join(out_chunks)
            if len(out_preview) > 500:
                out_preview = out_preview[:500] + "..."

            parsed_cells.append(
                NotebookCellContext(
                    cell_index=idx,
                    cell_type=ctype,
                    execution_count=exec_int,
                    source_preview=src_preview,
                    output_text=out_preview,
                    error_ename=err_ename,
                    error_evalue=err_evalue,
                    traceback_text=tb_text,
                )
            )

        # Keep the error cell(s) and the most recent code cells.
        code_cells = [c for c in parsed_cells if c.cell_type == "code" and c.source_preview]
        error_cells = [c for c in code_cells if c.error_ename or c.traceback_text]
        selected: list[NotebookCellContext] = []
        seen_idx: set[int] = set()
        for c in (code_cells[-max_cells:] + error_cells[-2:]):
            if c.cell_index not in seen_idx:
                seen_idx.add(c.cell_index)
                selected.append(c)
        selected.sort(key=lambda c: c.cell_index)

        return NotebookContext(
            notebook_path=str(path),
            notebook_name=path.name,
            modified_ts=stat.st_mtime,
            total_cells=len(raw_cells),
            recent_cells=selected[-max_cells:],
            latest_error_summary=latest_err_summary,
            latest_traceback=latest_tb,
        )

    @staticmethod
    def format_for_prompt(ctx: NotebookContext) -> str:
        """Render a compact text block of recent cells & traceback for VLM/Antigravity prompts."""
        lines = [f"Active Notebook: {ctx.notebook_path} ({ctx.total_cells} cells)"]
        if ctx.latest_error_summary:
            lines.append(f"Latest Notebook Error: {ctx.latest_error_summary}")
        if ctx.latest_traceback:
            lines.append("Traceback:\n" + ctx.latest_traceback)
        for cell in ctx.recent_cells:
            tag = f"In [{cell.execution_count}]" if cell.execution_count is not None else f"Cell #{cell.cell_index}"
            lines.append(f"\n--- {tag} ---\n{cell.source_preview}")
            if cell.output_text:
                lines.append(f"Output: {cell.output_text}")
        return "\n".join(lines).strip()
