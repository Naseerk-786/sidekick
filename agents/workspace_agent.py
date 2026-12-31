"""Scoped filesystem inspector, project scaffolder, and universal Windows launcher."""

from __future__ import annotations

import os
import re
import subprocess
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

from agents.app_actions import (
    AppActionRegistry,
    ParsedUniversalAction,
    ServiceProfile,
    looks_like_url_or_domain,
    strip_app_wrappers,
    strip_media_fillers,
    strip_tab_fillers,
)
from agents.app_discovery import AppCatalog, AppEntry
from agents.pc_search import PCFileSearch, strip_pc_search_container_words
from core.subprocess_utils import hidden_subprocess_kwargs
from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    RiskTier,
)
from core.ports import BaseAgent
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".idea",
    ".pytest_cache",
    "dist",
    "build",
}

TEMPLATE_ALIASES = {
    "python": "python",
    "py": "python",
    "ml": "ml",
    "ai": "ml",
    "ds": "ml",
    "dl": "ml",
    "web": "web",
    "frontend": "web",
    "html": "web",
}

SCAFFOLD_TEMPLATES: dict[str, dict[str, Any]] = {
    "python": {
        "description": "Python package layout with src/, tests/, README.md, .gitignore, and requirements.txt",
        "dirs": ["src", "tests", "docs"],
        "files": {
            "README.md": (
                "# {project_name}\n\n"
                "Python project scaffolded by Sidekick.\n\n"
                "## Quickstart\n"
                "```powershell\n"
                "python -m venv .venv\n"
                ".venv\\Scripts\\Activate.ps1\n"
                "pip install -r requirements.txt\n"
                "pytest -v\n"
                "```\n"
            ),
            ".gitignore": (
                "__pycache__/\n"
                "*.py[cod]\n"
                ".venv/\n"
                "venv/\n"
                ".env\n"
                ".env.*\n"
                ".pytest_cache/\n"
                "dist/\n"
                "build/\n"
            ),
            "requirements.txt": "pytest>=8.0.0\n",
            "src/__init__.py": '"""Package root for {project_name}."""\n',
            "src/main.py": (
                '"""Entry point for {project_name}."""\n\n\n'
                "def main() -> None:\n"
                '    print("Hello from {project_name}")\n\n\n'
                'if __name__ == "__main__":\n'
                "    main()\n"
            ),
            "tests/test_smoke.py": (
                "def test_smoke() -> None:\n"
                "    assert True\n"
            ),
        },
    },
    "ml": {
        "description": "Machine Learning workspace with data/, notebooks/, src/, models/, tests/, README.md, and .gitignore",
        "dirs": ["data/raw", "data/processed", "notebooks", "src", "models", "tests"],
        "files": {
            "README.md": (
                "# {project_name}\n\n"
                "Machine learning workspace scaffolded by Sidekick.\n\n"
                "## Layout\n"
                "- `data/raw` & `data/processed`: datasets (gitignored)\n"
                "- `notebooks/`: exploratory `.ipynb` notebooks\n"
                "- `src/`: reproducible training & evaluation code\n"
                "- `models/`: local checkpoints (gitignored)\n"
            ),
            ".gitignore": (
                "__pycache__/\n"
                "*.py[cod]\n"
                ".venv/\n"
                ".env\n"
                ".env.*\n"
                ".ipynb_checkpoints/\n"
                "data/raw/\n"
                "data/processed/\n"
                "models/*.pt\n"
                "models/*.pth\n"
                "models/*.ckpt\n"
                "models/*.safetensors\n"
            ),
            "requirements.txt": "numpy\npandas\nscikit-learn\npytest>=8.0.0\n",
            "src/__init__.py": '"""ML pipeline modules for {project_name}."""\n',
            "src/train.py": (
                '"""Training entry point for {project_name}."""\n\n\n'
                "def train() -> None:\n"
                '    print("{project_name}: training pipeline ready.")\n\n\n'
                'if __name__ == "__main__":\n'
                "    train()\n"
            ),
            "tests/test_pipeline.py": (
                "def test_pipeline_placeholder() -> None:\n"
                "    assert True\n"
            ),
        },
    },
    "web": {
        "description": "Static/frontend web workspace with src/, public/, styles/, tests/, README.md, and .gitignore",
        "dirs": ["src", "public", "styles", "tests"],
        "files": {
            "README.md": (
                "# {project_name}\n\n"
                "Web project scaffolded by Sidekick.\n\n"
                "## Structure\n"
                "- `public/index.html`: entry HTML page\n"
                "- `styles/main.css`: stylesheets\n"
                "- `src/app.js`: client logic\n"
            ),
            ".gitignore": (
                "node_modules/\n"
                "dist/\n"
                "build/\n"
                ".env\n"
                ".env.local\n"
                ".DS_Store\n"
            ),
            "public/index.html": (
                "<!doctype html>\n"
                '<html lang="en">\n'
                "<head>\n"
                '  <meta charset="utf-8" />\n'
                '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
                "  <title>{project_name}</title>\n"
                '  <link rel="stylesheet" href="../styles/main.css" />\n'
                "</head>\n"
                "<body>\n"
                "  <main>\n"
                "    <h1>{project_name}</h1>\n"
                "  </main>\n"
                '  <script src="../src/app.js"></script>\n'
                "</body>\n"
                "</html>\n"
            ),
            "styles/main.css": (
                "body {\n"
                "  font-family: system-ui, -apple-system, sans-serif;\n"
                "  margin: 2rem;\n"
                "  background: #0f172a;\n"
                "  color: #f8fafc;\n"
                "}\n"
            ),
            "src/app.js": 'console.log("{project_name} initialized");\n',
        },
    },
}

_LOOPBACK_SHORTHAND_RE = re.compile(
    r"^(?:localhost|127\.0\.0\.1)(?::\d{1,5})?(?:/[^\s]*)?$",
    flags=re.I,
)

# Well-known web shorthands when no native desktop app matches.
WEB_APP_SHORTHANDS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "perplexity": "https://www.perplexity.ai",
    "whatsapp": "https://web.whatsapp.com",
    "spotify": "https://open.spotify.com",
    "discord": "https://discord.com/app",
    "reddit": "https://www.reddit.com",
    "linkedin": "https://www.linkedin.com",
    "netflix": "https://www.netflix.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
}


class WorkspaceAgent(BaseAgent):
    """Handles allowlisted directory scanning, scaffolding, PC search, and universal launching."""

    def __init__(
        self,
        policy: PolicyEngine,
        audit: AuditLogger,
        executables: dict[str, str] | None = None,
        default_root: str = "D:\\winterintern",
        *,
        app_catalog: AppCatalog | None = None,
        pc_search: PCFileSearch | None = None,
        action_registry: AppActionRegistry | None = None,
    ) -> None:
        self._policy = policy
        self._audit = audit
        self._executables = dict(executables or {})
        self._default_root = default_root
        self._catalog = app_catalog or AppCatalog(executables=self._executables)
        self._pc_search = pc_search or PCFileSearch(search_roots=[default_root])
        self._action_registry = action_registry or AppActionRegistry()

    @property
    def app_catalog(self) -> AppCatalog:
        """Return the AppCatalog backing universal app resolution."""
        return self._catalog

    @property
    def pc_search(self) -> PCFileSearch:
        """Return the PCFileSearch engine backing PC-wide read-only similarity lookup."""
        return self._pc_search

    @property
    def action_registry(self) -> AppActionRegistry:
        """Return the declarative AppActionRegistry backing universal app/service actions."""
        return self._action_registry

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="workspace",
            name="Workspace & Universal Launcher",
            description="Scans directories, searches PC files/apps by similarity, scaffolds projects, and launches apps/files/media/URLs.",
            intents=[
                "workspace_tree",
                "workspace_open",
                "workspace_mkdir",
                "workspace_create_file",
                "workspace_rename",
                "workspace_scaffold",
                "workspace_advise",
                "app_launch",
                "app_list",
                "file_open",
                "url_open",
                "pc_search",
                "media_action",
                "universal_action",
            ],
            required_permissions=["fs_read_allowlisted", "fs_mkdir_confirm", "process_launch"],
            max_risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )

    def _resolve_app_entry(self, app_name: str) -> AppEntry | None:
        """Resolve an app identifier or alias through AppCatalog."""
        return self._catalog.resolve(app_name)

    def _resolve_executable(self, app_name: str) -> list[str] | None:
        """Backwards-compatible argv resolver for .exe entries."""
        entry = self._resolve_app_entry(app_name)
        if entry is None or entry.kind != "exe":
            return None
        return [entry.path]

    @staticmethod
    def _open_with_os_default(file_path: str) -> tuple[bool, str]:
        """Open an already-validated file using the default Windows file association."""
        try:
            if hasattr(os, "startfile"):
                os.startfile(file_path)  # type: ignore[attr-defined]
            else:
                opener = "open" if os.uname().sysname == "Darwin" else "xdg-open"
                subprocess.Popen(
                    [opener, file_path],
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            return True, f"Opened `{file_path}` with default viewer."
        except OSError as exc:
            return False, f"Failed to open `{file_path}`: {exc}"

    def _spawn_app(self, app_name: str, folder_path: str | None = None) -> tuple[bool, str]:
        """Launch a resolved application standalone or against a validated folder/file path."""
        app_dec = self._policy.evaluate_action("launch_app", app_name)
        if not app_dec.allowed:
            return False, f"Blocked by PolicyEngine: {app_dec.reason}"

        entry = self._resolve_app_entry(app_name)
        if entry is None:
            return (
                False,
                f"Executable for '{app_name}' was not found on this PC. Run `/apps` to list discovered apps.",
            )

        bin_dec = self._policy.evaluate_action("launch_app", entry.path)
        if not bin_dec.allowed:
            return False, f"Blocked by PolicyEngine: {bin_dec.reason}"

        if entry.kind == "lnk":
            if not AppCatalog.is_trusted_shortcut(entry.path):
                return False, f"Blocked untrusted shortcut outside Windows Start Menu: {entry.path}"
            if folder_path is not None:
                return (
                    False,
                    f"Start Menu shortcut '{entry.display_name}' cannot take a path argument directly; "
                    f"launch `{entry.app_id}` standalone or choose an editor/IDE `.exe`.",
                )
            try:
                if hasattr(os, "startfile"):
                    os.startfile(entry.path)  # type: ignore[attr-defined]
                    return True, f"Launched **{entry.display_name}** (`{entry.app_id}`)."
                return False, "Start Menu .lnk launching is only supported on Windows."
            except OSError as exc:
                return False, f"Failed to launch {entry.display_name}: {exc}"

        exe_path = entry.path
        # Prefer direct Code.exe over code.cmd shim so opening VS Code NEVER flashes a console window!
        if entry.app_id == "vscode" or Path(exe_path).name.lower() in {"code.cmd", "code"}:
            for direct_vscode in (
                str(Path(exe_path).resolve().parent.parent / "Code.exe"),
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
                os.path.expandvars(r"%ProgramFiles%\Microsoft VS Code\Code.exe"),
            ):
                if direct_vscode and Path(direct_vscode).is_file():
                    exe_path = direct_vscode
                    break

        cmd = [exe_path]
        extra_kwargs: dict[str, Any] = {}
        if folder_path is not None:
            p_obj = Path(folder_path)
            is_dir = p_obj.is_dir()
            exe_lower = Path(exe_path).name.lower()
            if entry.app_id == "terminal" or exe_lower == "wt.exe":
                dir_target = folder_path if is_dir else str(p_obj.parent)
                cmd = [exe_path, "-d", dir_target]
            elif entry.app_id in {"cmd", "powershell"} and is_dir:
                cmd = [exe_path]
                extra_kwargs["cwd"] = folder_path
            else:
                cmd = [exe_path, folder_path]

        is_explicit_console = entry.app_id in {"cmd", "powershell", "terminal"} or Path(exe_path).name.lower() in {
            "cmd.exe",
            "powershell.exe",
            "pwsh.exe",
            "wt.exe",
        }
        if is_explicit_console:
            creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            spawn_extra = {"creationflags": creation_flags}
        elif Path(exe_path).suffix.lower() in {".cmd", ".bat"}:
            # Hide transient console shims like VS Code's `code.cmd` so no black Terminal pops up!
            spawn_extra = hidden_subprocess_kwargs(new_process_group=True)
        else:
            spawn_extra = {
                "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            }
        try:
            subprocess.Popen(
                cmd,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **spawn_extra,
                **extra_kwargs,
            )
            if folder_path is not None:
                return True, f"Opened `{folder_path}` in **{app_name}**."
            return True, f"Launched **{entry.display_name}** (`{entry.app_id}`)."
        except OSError as exc:
            return False, f"Failed to launch {app_name}: {exc}"

    def scan_tree(self, target_path: str, max_depth: int = 3) -> AgentResponse:
        """Return a depth-capped directory tree preview (Tier 0 read-only)."""
        decision = self._policy.evaluate_action("scan_tree", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="scan_tree",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        root = Path(decision.canonical_path)
        if not root.exists() or not root.is_dir():
            return AgentResponse(
                message=f"Directory not found: {root}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Directory missing"],
                ok=False,
            )

        lines = [f"{root.name or str(root)}/"]
        truncated_flag = [False]
        self._walk_tree(root, prefix="", depth=1, max_depth=max_depth, lines=lines, truncated_flag=truncated_flag)
        if truncated_flag[0] or len(lines) >= 120:
            lines = lines[:119]
            lines.append("... (truncated: tree cap reached)")

        self._audit.record(
            action_type="scan_tree",
            target_path=str(root),
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome=f"listed_{len(lines)}_entries",
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message="Directory structure:\n" + "\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Read-Only OK",
                f"WorkspaceAgent: Scanned {root} (depth <= {max_depth})",
            ],
            metadata={"workspace_path": str(root)},
        )

    def _walk_tree(
        self,
        current: Path,
        prefix: str,
        depth: int,
        max_depth: int,
        lines: list[str],
        truncated_flag: list[bool],
    ) -> None:
        if depth > max_depth:
            return
        if len(lines) >= 120:
            truncated_flag[0] = True
            return
        try:
            entries = sorted(
                [p for p in current.iterdir() if p.name not in IGNORED_DIRS],
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            return

        visible = entries[:40]
        if len(entries) > 40:
            truncated_flag[0] = True

        for idx, entry in enumerate(visible):
            if len(lines) >= 119:
                truncated_flag[0] = True
                return
            is_last = idx == len(visible) - 1 and len(entries) <= 40
            branch = "└── " if is_last else "├── "
            if entry.is_symlink():
                lines.append(f"{prefix}{branch}{entry.name} -> [symlink skipped]")
                continue
            is_dir = entry.is_dir()
            suffix = "/" if is_dir else ""
            lines.append(f"{prefix}{branch}{entry.name}{suffix}")
            if is_dir and depth < max_depth:
                in_scope, _resolved, _msg = self._policy.validate_path(
                    str(entry), allow_read_roots=True
                )
                if not in_scope:
                    continue
                ext = "    " if is_last else "│   "
                self._walk_tree(entry, prefix + ext, depth + 1, max_depth, lines, truncated_flag)

        if len(entries) > 40 and len(lines) < 119:
            lines.append(f"{prefix}└── ... ({len(entries) - 40} more entries truncated)")

    def advise_structure(self, target_path: str) -> AgentResponse:
        """Analyze directory layout (metadata only) and suggest improvements."""
        decision = self._policy.evaluate_action("advise_structure", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="advise_structure",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        root = Path(decision.canonical_path)
        if not root.exists() or not root.is_dir():
            return AgentResponse(
                message=f"Directory `{root}` does not exist yet. Try `/scaffold {root} --template python` to create a structured project.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Target directory missing"],
                ok=False,
            )

        try:
            items = [p for p in root.iterdir() if p.name not in IGNORED_DIRS]
        except OSError as exc:
            return AgentResponse(
                message=f"Unable to inspect `{root}`: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"Read error: {exc}"],
                ok=False,
            )

        names = {p.name.lower(): p for p in items}
        dirs = {p.name.lower() for p in items if p.is_dir()}
        files = [p for p in items if p.is_file()]
        py_files = [p for p in files if p.suffix.lower() == ".py"]
        ipynb_files = [p for p in files if p.suffix.lower() == ".ipynb"]
        web_files = [p for p in files if p.suffix.lower() in {".html", ".css", ".js", ".ts"}]

        suggestions: list[str] = []
        if not items:
            suggestions.append(
                f"Folder is empty. Run `/scaffold {root} --template python` (or `ml` / `web`) to initialize a clean layout."
            )
        else:
            if not any(n.startswith("readme") for n in names):
                suggestions.append("Add a `README.md` documenting setup, goals, and run commands.")
            if ".gitignore" not in names:
                suggestions.append("Add a `.gitignore` so `.venv/`, `__pycache__/`, `.env`, and artifacts stay untracked.")
            if "tests" not in dirs and "test" not in dirs:
                suggestions.append("Create a `tests/` directory for automated `pytest` verification.")
            if len(py_files) >= 4 and "src" not in dirs:
                suggestions.append(
                    f"Detected {len(py_files)} Python files in the root; group modules under `src/` to keep the root clean."
                )
            if ipynb_files and "notebooks" not in dirs:
                suggestions.append(
                    f"Detected {len(ipynb_files)} notebook(s) in root; consider organizing `.ipynb` files under `notebooks/` and datasets under `data/`."
                )
            if web_files and "src" not in dirs and "public" not in dirs:
                suggestions.append("Separate static assets (`public/`, `styles/`) from application scripts (`src/`).")
            if py_files and "requirements.txt" not in names and "pyproject.toml" not in names:
                suggestions.append("Pin dependencies in `requirements.txt` or `pyproject.toml`.")

        self._audit.record(
            action_type="advise_structure",
            target_path=str(root),
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome=f"suggestions_{len(suggestions)}",
            agent_id=self.manifest.agent_id,
        )

        if not suggestions:
            body = f"Directory `{root}` already follows a clean project layout (`README`, `.gitignore`, and organized subdirectories)."
        else:
            bullets = "\n".join(f"• {s}" for s in suggestions)
            body = f"**Structure Advice for `{root}`:**\n{bullets}"

        return AgentResponse(
            message=body,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Read-Only OK",
                f"WorkspaceAgent: Generated {len(suggestions)} structure suggestion(s)",
            ],
            metadata={"workspace_path": str(root)},
        )

    def launch_app(self, app_name: str, *, active_workspace: str | None = None) -> AgentResponse:
        """Launch a discovered Windows app by similarity, falling back to web shorthands or PC files."""
        decision = self._policy.evaluate_action("launch_app", app_name)
        if not decision.allowed:
            self._audit.record(
                action_type="launch_app",
                target_path=app_name,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        clean_pc_query, pc_kind_hint = strip_pc_search_container_words(app_name)

        # If the user explicitly asked for a folder/directory/project (e.g. "open dl practical folder"),
        # search authorized PC roots FIRST so folders are opened directly instead of failing app matching!
        if pc_kind_hint == "dir":
            extra_roots = [active_workspace] if active_workspace else None
            raw_dir_hits = self._pc_search.search(
                clean_pc_query,
                extra_roots=extra_roots,
                limit=10,
                min_score=0.55,
                kind_preference="dir",
            )
            dir_hits = [h for h in self._filter_policy_hits(raw_dir_hits) if h.kind == "dir"]
            if dir_hits and dir_hits[0].score >= 0.72:
                top_dir = dir_hits[0]
                resp = self.open_existing(top_dir.path, app_name="explorer")
                resp.trace = [
                    f"PCFileSearch: Matched folder '{app_name}' -> {top_dir.name} ({int(top_dir.score * 100)}%)",
                    *resp.trace,
                ]
                return resp

        clean_app_query = strip_app_wrappers(app_name) or app_name
        entry, score, suggestions = self._catalog.resolve_with_score(app_name)
        if entry is None and clean_app_query.lower() != app_name.strip().lower():
            entry, score, suggestions = self._catalog.resolve_with_score(clean_app_query)
        if entry is not None:
            ok, msg = self._spawn_app(entry.app_id, folder_path=None)
            match_note = (
                f" *(similarity {int(score * 100)}% for `{app_name}`)*"
                if score < 1.0
                else ""
            )
            self._audit.record(
                action_type="launch_app",
                target_path=entry.path,
                risk_tier=decision.tier.value,
                decision="auto_allowed",
                outcome="launched" if ok else f"error:{msg}",
                agent_id=self.manifest.agent_id,
                extra={
                    "app_id": entry.app_id,
                    "kind": entry.kind,
                    "source": entry.source,
                    "similarity": score,
                },
            )
            return AgentResponse(
                message=f"{msg}{match_note}",
                agent_id=self.manifest.agent_id,
                trace=[
                    "PolicyEngine: Tier 0 Safe App Launch OK",
                    f"Similarity: '{app_name}' -> {entry.display_name} ({int(score * 100)}%)",
                ],
                ok=ok,
            )

        # Fallback 1: Well-known web shorthands or ServiceProfile homepages (e.g. "open youtube", "open github")
        norm_key = app_name.strip().strip("\"'").lower()
        if norm_key in WEB_APP_SHORTHANDS:
            return self.open_url(WEB_APP_SHORTHANDS[norm_key])
        svc_hit, _svc_sc = self._action_registry.resolve_service(app_name, min_confidence=0.84)
        if svc_hit is not None and svc_hit.homepage_url:
            return self.open_url(svc_hit.homepage_url)

        # Fallback 2: High-confidence PC-wide safe document/folder similarity match across search_roots.
        # Never implicitly open executables, scripts, or shortcuts via extensionless stem fallback.
        extra_roots = [active_workspace] if active_workspace else None
        raw_pc_hits = self._pc_search.search(
            clean_pc_query or app_name,
            extra_roots=extra_roots,
            limit=10,
            min_score=0.55,
            kind_preference=pc_kind_hint,
        )
        pc_hits = self._filter_policy_hits(raw_pc_hits)[:5]
        safe_auto_hits = [
            h
            for h in pc_hits
            if h.kind == "dir" or Path(h.path).suffix.lower() in PolicyEngine.SAFE_FILE_EXTENSIONS
        ]
        auto_threshold = 0.72 if pc_kind_hint is not None else 0.74
        if safe_auto_hits and safe_auto_hits[0].score >= auto_threshold:
            top = safe_auto_hits[0]
            exact_ties = [h for h in safe_auto_hits if h.score >= 0.94 and (top.score - h.score) <= 0.02]
            close_ties = [h for h in safe_auto_hits if (top.score - h.score) < 0.05]
            if len(exact_ties) > 1 or (top.score < 0.90 and len(close_ties) > 1):
                shown_ties = exact_ties if len(exact_ties) > 1 else close_ties
                lines = [f"Found **{len(shown_ties)}** similar matches for `{app_name}` across your PC — pick which one to open:"]
                chips: list[str] = []
                for idx, hit in enumerate(shown_ties[:6], start=1):
                    lines.append(f"{idx}. `{hit.path}` *({int(hit.score * 100)}%)*")
                    if len(chips) < 4:
                        chips.append(f'/open "{hit.path}"')
                return AgentResponse(
                    message="\n".join(lines),
                    agent_id=self.manifest.agent_id,
                    trace=[f"PCFileSearch: Ambiguous similarity match for '{app_name}' ({len(shown_ties)} hits)"],
                    ok=False,
                    metadata={"quick_chips": chips},
                )
            if top.kind == "file":
                resp = self.open_file(top.path)
            else:
                resp = self.open_existing(top.path, app_name="explorer")
            if top.score < 0.99 and resp.ok:
                resp.message = f"{resp.message} *(matched `{top.name}` · {int(top.score * 100)}% similarity)*"
            resp.trace = [f"PCFileSearch: Matched '{app_name}' -> {top.name} ({int(top.score * 100)}%)", *resp.trace]
            return resp

        # Build helpful ranked disambiguation suggestions instead of a dead-end error
        sugg_lines: list[str] = []
        quick_chips: list[str] = []
        if suggestions:
            sugg_lines.append("**Closest Apps:**")
            for ent, sc in suggestions[:4]:
                sugg_lines.append(f"• `/open {ent.app_id}` — **{ent.display_name}** ({int(sc * 100)}%)")
                if len(quick_chips) < 4:
                    quick_chips.append(f"open {ent.app_id}")
        if pc_hits:
            sugg_lines.append("**Closest PC Files/Folders:**")
            for hit in pc_hits[:4]:
                sugg_lines.append(f"• `/open \"{hit.path}\"` — `{hit.name}` ({int(hit.score * 100)}%)")
                if len(quick_chips) < 4:
                    quick_chips.append(f'/open "{hit.path}"')

        self._audit.record(
            action_type="launch_app",
            target_path=app_name,
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome="app_not_found",
            agent_id=self.manifest.agent_id,
        )
        msg = f"Could not confidently match `{app_name}`."
        if sugg_lines:
            msg += "\n\nDid you mean:\n" + "\n".join(sugg_lines)
        else:
            msg += " Run `/apps` to see discovered apps or `/find <name>` to search your PC."
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=["WorkspaceAgent", f"No high-confidence match for '{app_name}'"],
            ok=False,
            metadata={"quick_chips": quick_chips} if quick_chips else {},
        )

    def _filter_policy_hits(self, hits: list[Any]) -> list[Any]:
        """Keep only PC search hits inside allowed/read roots and outside private/.env folders."""
        safe: list[Any] = []
        for hit in hits:
            in_scope, _resolved, _msg = self._policy.validate_path(hit.path, allow_read_roots=True)
            if not in_scope:
                continue
            if self._policy.is_private_path(hit.path):
                continue
            safe.append(hit)
        return safe

    def find_on_pc(self, query: str, *, active_workspace: str | None = None) -> AgentResponse:
        """Search both discovered apps and PC user roots using multi-signal similarity."""
        cleaned = query.strip().strip("\"'")
        if not cleaned:
            return AgentResponse(
                message="Provide a search term, e.g. `/find brave` or `/find resume`.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Empty /find query"],
                ok=False,
            )

        app_hits = self._catalog.search_ranked(cleaned, limit=5, min_score=0.45)
        extra_roots = [active_workspace] if active_workspace else None
        raw_file_hits = self._pc_search.search(cleaned, extra_roots=extra_roots, limit=16, min_score=0.48)
        file_hits = self._filter_policy_hits(raw_file_hits)[:8]

        if not app_hits and not file_hits:
            return AgentResponse(
                message=f"No apps, files, or folders matched `{cleaned}` across configured PC roots.",
                agent_id=self.manifest.agent_id,
                trace=[f"PCFileSearch: 0 hits for '{cleaned}'"],
                ok=True,
                metadata={"apps": [], "files": []},
            )

        lines = [f"**Similarity Search Results for `{cleaned}`:**"]
        if app_hits:
            lines.append("\n**Apps:**")
            for ent, sc in app_hits:
                lines.append(
                    f"• `{ent.app_id}` — **{ent.display_name}** ({int(sc * 100)}%) · `/open {ent.app_id}`"
                )
        if file_hits:
            lines.append("\n**Files & Folders:**")
            for hit in file_hits:
                kind_tag = "folder" if hit.kind == "dir" else "file"
                lines.append(f"• `{hit.name}` [{kind_tag}] ({int(hit.score * 100)}%) — `{hit.path}`")

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[
                f"SimilaritySearch: {len(app_hits)} app(s), {len(file_hits)} PC file/folder hit(s)"
            ],
            metadata={
                "apps": [{"app_id": e.app_id, "display_name": e.display_name, "score": sc} for e, sc in app_hits],
                "files": [h.model_dump() for h in file_hits],
            },
        )

    def _open_deep_link_uri(self, uri: str, description: str) -> AgentResponse:
        """Validate a deep-link URI via PolicyEngine and launch it cleanly on Windows."""
        decision = self._policy.evaluate_action("open_deep_link", uri)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="open_deep_link",
                target_path=uri,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )
        try:
            if hasattr(os, "startfile"):
                os.startfile(decision.canonical_path)  # type: ignore[attr-defined]
            else:
                webbrowser.open(decision.canonical_path, new=2)
            ok = True
            msg = description
            outcome = "opened"
        except OSError as exc:
            ok = False
            msg = f"Failed to open deep link `{decision.canonical_path}`: {exc}"
            outcome = f"error:{exc}"

        self._audit.record(
            action_type="open_deep_link",
            target_path=decision.canonical_path,
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome=outcome,
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Safe Deep-Link OK",
                f"WorkspaceAgent: {description}",
            ],
            ok=ok,
        )

    def run_media_or_browser_action(
        self,
        action_type: str,
        *,
        app_name: str | None = None,
        query: str = "",
    ) -> AgentResponse:
        """Execute compound media/browser/settings actions (Spotify search, YouTube, browser search)."""
        clean_q = query.strip()

        if action_type == "windows_settings":
            return self._open_deep_link_uri("ms-settings:", "Opened **Windows Settings** (`ms-settings:`).")

        if action_type == "spotify_play":
            if not clean_q:
                return self.launch_app("spotify")
            encoded = quote(clean_q, safe="")
            spotify_entry = self._catalog.resolve("spotify")
            if spotify_entry is not None:
                uri = f"spotify:search:{encoded}"
                return self._open_deep_link_uri(
                    uri,
                    f"Opened **Spotify** searching for **{clean_q}** (`{uri}`).",
                )
            fallback_url = f"https://open.spotify.com/search/{encoded}"
            return self._open_search_url(
                fallback_url,
                browser_name=app_name,
                label=f"Spotify web search for **{clean_q}**",
            )

        if action_type == "youtube_play":
            if not clean_q:
                return self.open_url("https://www.youtube.com")
            url = f"https://www.youtube.com/results?search_query={quote_plus(clean_q)}"
            return self._open_search_url(
                url,
                browser_name=app_name,
                label=f"YouTube search for **{clean_q}**",
            )

        if action_type == "browser_search":
            if not clean_q:
                return self.launch_app(app_name or "chrome")
            url = f"https://www.google.com/search?q={quote_plus(clean_q)}"
            return self._open_search_url(
                url,
                browser_name=app_name,
                label=f"web search for **{clean_q}**",
            )

        if action_type == "browser_goto":
            target_url = clean_q
            if target_url:
                if _LOOPBACK_SHORTHAND_RE.match(target_url):
                    target_url = f"http://{target_url}"
                elif not re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:", target_url):
                    target_url = f"https://{target_url}"
            decision = self._policy.evaluate_action("open_url", target_url)
            if not decision.allowed or not decision.canonical_path:
                self._audit.record(
                    action_type="open_url",
                    target_path=target_url,
                    risk_tier=decision.tier.value,
                    decision="denied",
                    outcome=decision.reason,
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {decision.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                    ok=False,
                )
            if app_name:
                return self._open_search_url(
                    decision.canonical_path,
                    browser_name=app_name,
                    label=f"`{decision.canonical_path}`",
                )
            return self.open_url(decision.canonical_path)

        return AgentResponse(
            message=f"Unsupported media/browser action `{action_type}`.",
            agent_id=self.manifest.agent_id,
            trace=["WorkspaceAgent", f"Unsupported action '{action_type}'"],
            ok=False,
        )

    def run_universal_action(
        self,
        action: ParsedUniversalAction,
        *,
        active_workspace: str | None = None,
    ) -> AgentResponse:
        """Execute a universal '<app>, <verb> <target>' command via capability adapters."""
        # 1. Policy check on target app and optional browser host FIRST (blocks LOLBins/admin tools)
        for app_tok in (action.app_query, action.via_app):
            if not app_tok:
                continue
            app_dec = self._policy.evaluate_action("launch_app", app_tok)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="universal_action",
                    target_path=f"{app_tok}:{action.verb}:{action.target}",
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )

        # 2. Windows Settings protocol adapter ("open windows settings [subpage]" / "in settings, open bluetooth")
        if action.verb == "settings" or action.app_query.strip().lower() in {
            "settings",
            "windows settings",
            "win settings",
            "system settings",
        }:
            sub = strip_tab_fillers(action.target) if action.target else ""
            uri = self._action_registry.resolve_settings_uri(sub)
            label = (
                f"Opened **Windows Settings → {sub}** (`{uri}`)."
                if sub and uri != "ms-settings:"
                else f"Opened **Windows Settings** (`{uri}`)."
            )
            return self._open_deep_link_uri(uri, label)

        # 3. Browser capability adapter ("in brave, open this tab like youtube" / "in chrome, search X")
        if action.via_app is None and self._action_registry.is_browser_app(
            action.app_query, catalog=self._catalog
        ):
            return self._execute_browser_action(action, active_workspace=active_workspace)

        # 4. Declarative Service / Deep-Link adapter ("in spotify, play X", "in github, search Y", "in brave, play Z on youtube")
        svc, svc_score = self._action_registry.resolve_service(action.app_query, min_confidence=0.76)
        if svc is not None:
            return self._execute_service_action(
                svc,
                action,
                svc_score=svc_score,
                active_workspace=active_workspace,
            )

        # 5. Desktop App / IDE / Editor / File Manager / Media Player adapter (any app in AppCatalog)
        clean_app_q = strip_app_wrappers(action.app_query) or action.app_query
        entry, app_score, app_suggs = self._catalog.resolve_with_score(clean_app_q)
        if entry is not None:
            return self._execute_desktop_app_action(
                entry,
                action,
                app_score=app_score,
                active_workspace=active_workspace,
            )

        # 6. Unknown app/service -> return friendly ranked disambiguation from BOTH apps and services
        svc_suggs = self._action_registry.search_services(clean_app_q, limit=4, min_score=0.45)
        lines = [f"Could not match app or service `{action.app_query}` for `{action.verb}`."]
        if app_suggs or svc_suggs:
            lines.append("\nDid you mean one of these?")
            for ent, sc in app_suggs[:3]:
                lines.append(
                    f"• **{ent.display_name}** ({int(sc * 100)}%) — try `{action.verb} {action.target} in {ent.app_id}`"
                )
            for s_ent, sc in svc_suggs[:3]:
                lines.append(
                    f"• **{s_ent.display_name}** ({int(sc * 100)}%) — try `{action.verb} {action.target} on {s_ent.service_id}`"
                )
        else:
            lines.append("Try checking installed apps with `what apps do i have?` or searching files with `find <name>`.")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=["WorkspaceAgent", f"UniversalAction: No match for '{action.app_query}'"],
            ok=False,
        )

    def _execute_browser_action(
        self,
        action: ParsedUniversalAction,
        *,
        active_workspace: str | None = None,
    ) -> AgentResponse:
        browser = action.app_query
        if action.verb == "new_tab" or not action.target.strip():
            return self.launch_app(browser, active_workspace=active_workspace)

        if action.verb == "search":
            query = action.target.strip().strip("\"'")
            url = f"https://www.google.com/search?q={quote_plus(query)}"
            return self._open_search_url(url, browser_name=browser, label=f"web search for **{query}**")

        if action.verb == "play":
            query = strip_media_fillers(action.target)
            url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
            return self._open_search_url(
                url,
                browser_name=browser,
                label=f"YouTube search for **{query}**",
            )

        # verb == "open": resolve tab/site/URL/service/local-file
        stripped = strip_tab_fillers(action.target)
        if not stripped:
            return self.launch_app(browser, active_workspace=active_workspace)

        # 3a. Explicit URL, URI scheme, loopback, or domain name (e.g. github.com, localhost:8000, javascript:...)
        if looks_like_url_or_domain(stripped):
            return self.run_media_or_browser_action(
                "browser_goto",
                app_name=browser,
                query=stripped,
            )

        # 3b. Service Registry match (e.g. "youtube", "yt", "github", "chatgpt", "gmail")
        svc, _sc = self._action_registry.resolve_service(stripped, min_confidence=0.76)
        if svc is not None and svc.homepage_url:
            return self._open_search_url(
                svc.homepage_url,
                browser_name=browser,
                label=f"**{svc.display_name}** (`{svc.homepage_url}`)",
            )

        # 3c. "<service> <subpage>" (e.g. "github trending", "gmail compose", "youtube shorts")
        parts = stripped.split(None, 1)
        if len(parts) == 2:
            svc_head, _ = self._action_registry.resolve_service(parts[0], min_confidence=0.80)
            if svc_head is not None and svc_head.subpages:
                sub_norm = parts[1].strip().lower()
                if sub_norm in svc_head.subpages:
                    sub_url = svc_head.subpages[sub_norm]
                    return self._open_search_url(
                        sub_url,
                        browser_name=browser,
                        label=f"**{svc_head.display_name} ({sub_norm})** (`{sub_url}`)",
                    )

        # 3d. Local safe HTML/PDF/image file in workspace or PC roots
        local_candidate = self._resolve_local_target_for_app(
            stripped,
            active_workspace=active_workspace,
            allow_dirs=False,
        )
        if local_candidate is not None:
            return self.open_file(local_candidate, app_name=browser)

        # 3e. Plain natural topic -> search it in that browser
        url = f"https://www.google.com/search?q={quote_plus(stripped)}"
        return self._open_search_url(url, browser_name=browser, label=f"web search for **{stripped}**")

    def _execute_service_action(
        self,
        svc: ServiceProfile,
        action: ParsedUniversalAction,
        *,
        svc_score: float,
        active_workspace: str | None = None,
    ) -> AgentResponse:
        via_browser = action.via_app
        raw_target = action.target.strip()

        if svc.service_id == "settings":
            sub = strip_tab_fillers(raw_target) if raw_target else ""
            uri = self._action_registry.resolve_settings_uri(sub)
            return self._open_deep_link_uri(uri, f"Opened **Windows Settings** (`{uri}`).")

        # Empty target -> launch native app if available (and no explicit browser), else homepage
        if not raw_target:
            if via_browser and svc.homepage_url:
                return self._open_search_url(
                    svc.homepage_url,
                    browser_name=via_browser,
                    label=f"**{svc.display_name}** (`{svc.homepage_url}`)",
                )
            if svc.native_app_id and self._catalog.resolve(svc.native_app_id) is not None:
                return self.launch_app(svc.native_app_id, active_workspace=active_workspace)
            if svc.homepage_url:
                return self.open_url(svc.homepage_url)
            return AgentResponse(
                message=f"Specify what to {action.verb} in **{svc.display_name}**.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"Missing target for {svc.service_id}"],
                ok=False,
            )

        clean_q = (
            strip_media_fillers(raw_target)
            if action.verb == "play"
            else strip_tab_fillers(raw_target)
            if action.verb == "open"
            else raw_target.strip("\"'")
        )

        # Subpage match for "open" (e.g., "in gmail, open compose", "in github, open trending")
        if action.verb == "open" and svc.subpages:
            sub_key = clean_q.lower()
            if sub_key in svc.subpages:
                sub_url = svc.subpages[sub_key]
                return self._open_search_url(
                    sub_url,
                    browser_name=via_browser,
                    label=f"**{svc.display_name} ({sub_key})** (`{sub_url}`)",
                )

        # Native OS deep-link when native desktop app is installed and user did not ask for a specific browser
        tmpl_key = "play" if action.verb == "play" else "search"
        native_tmpl = svc.native_deep_link_templates.get(tmpl_key)
        if (
            native_tmpl
            and via_browser is None
            and svc.native_app_id
            and self._catalog.resolve(svc.native_app_id) is not None
        ):
            uri = self._action_registry.render_template(native_tmpl, clean_q)
            verb_word = "searching/playing" if action.verb == "play" else "searching for"
            return self._open_deep_link_uri(
                uri,
                f"Opened **{svc.display_name}** {verb_word} **{clean_q}** (`{uri}`).",
            )

        # Web template URL (play_url_template -> search_url_template -> homepage)
        url_tmpl = (
            svc.play_url_template or svc.search_url_template
            if action.verb == "play"
            else svc.search_url_template
        )
        if url_tmpl:
            url = self._action_registry.render_template(url_tmpl, clean_q)
            return self._open_search_url(
                url,
                browser_name=via_browser,
                label=f"**{svc.display_name}** search for **{clean_q}**",
            )

        if svc.homepage_url:
            return self._open_search_url(
                svc.homepage_url,
                browser_name=via_browser,
                label=f"**{svc.display_name}** (`{svc.homepage_url}`)",
            )

        return AgentResponse(
            message=f"**{svc.display_name}** does not define a `{action.verb}` action yet.",
            agent_id=self.manifest.agent_id,
            trace=["WorkspaceAgent", f"No template for {svc.service_id}:{action.verb}"],
            ok=False,
        )

    def _resolve_local_target_for_app(
        self,
        raw_target: str,
        *,
        active_workspace: str | None = None,
        allow_dirs: bool = True,
    ) -> str | None:
        """Resolve a special folder, explicit path, workspace relative path, or safe PCFileSearch hit."""
        cleaned = raw_target.strip().strip("\"'")
        if not cleaned:
            return None

        # 1. Special Windows user folders ("downloads", "desktop", "documents")
        if allow_dirs:
            special = self._action_registry.resolve_special_folder(cleaned)
            if special:
                return special

        # 2. Explicit Windows drive / UNC / device path (let PolicyEngine validate/deny)
        if (
            cleaned.startswith(("\\\\", "//", "\\??\\"))
            or re.match(r"^[A-Za-z]:", cleaned)
        ):
            probed = probe_unquoted_windows_path(cleaned)
            return probed or cleaned

        # 3. Relative path inside active_workspace or default_root
        base_candidates = [active_workspace, self._default_root]
        for base in base_candidates:
            if not base:
                continue
            cand = Path(base) / cleaned
            try:
                if cand.exists():
                    if cand.is_dir() and not allow_dirs:
                        continue
                    return str(cand)
            except OSError:
                continue

        # Preserve traversal paths (../escape) for PolicyEngine validation
        if ".." in Path(cleaned).parts:
            base = active_workspace or self._default_root
            return str(Path(base) / cleaned)

        # 4. Safe PC-wide similarity & exact filename/subpath search across ALL authorized roots
        extra_roots = [active_workspace] if active_workspace else None
        raw_hits = self._pc_search.search(cleaned, extra_roots=extra_roots, limit=10, min_score=0.60)
        safe_hits = [
            h
            for h in self._filter_policy_hits(raw_hits)
            if (h.kind == "dir" and allow_dirs)
            or (h.kind == "file" and Path(h.path).suffix.lower() in PolicyEngine.SAFE_FILE_EXTENSIONS)
        ]
        if safe_hits and safe_hits[0].score >= 0.72:
            return safe_hits[0].path

        # Fallback to workspace-relative path for path-like strings so PolicyEngine/caller reports cleanly
        if "/" in cleaned or "\\" in cleaned or Path(cleaned).suffix:
            base = active_workspace or self._default_root
            return str(Path(base) / cleaned)
        return None

    def _execute_desktop_app_action(
        self,
        entry: AppEntry,
        action: ParsedUniversalAction,
        *,
        app_score: float,
        active_workspace: str | None = None,
    ) -> AgentResponse:
        target_raw = strip_media_fillers(action.target) if action.verb == "play" else action.target.strip()
        if not target_raw:
            return self.launch_app(entry.app_id, active_workspace=active_workspace)

        if action.verb == "search":
            return AgentResponse(
                message=(
                    f"**{entry.display_name}** is a desktop app without a direct Part 1 search deep-link. "
                    f"Use `/find {target_raw}` to search your PC or `in brave, search {target_raw}` for the web "
                    "(in-app UI control arrives in Parts 3–4)."
                ),
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"Desktop app '{entry.app_id}' has no search deep-link"],
                ok=False,
            )

        resolved_target = self._resolve_local_target_for_app(
            target_raw,
            active_workspace=active_workspace,
            allow_dirs=(action.verb != "play"),
        )
        if resolved_target is None:
            return AgentResponse(
                message=(
                    f"Could not find a matching file or folder `{target_raw}` to open in **{entry.display_name}**. "
                    f"Try `/find {target_raw}` or pass a full path."
                ),
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"No local target matched '{target_raw}' for {entry.app_id}"],
                ok=False,
            )

        p_obj = Path(resolved_target)
        try:
            is_existing_file = p_obj.exists() and p_obj.is_file()
            is_existing_dir = p_obj.exists() and p_obj.is_dir()
        except OSError:
            is_existing_file = False
            is_existing_dir = False

        if is_existing_file or (not is_existing_dir and p_obj.suffix):
            resp = self.open_file(resolved_target, app_name=entry.app_id)
        else:
            resp = self.open_existing(resolved_target, app_name=entry.app_id)

        if app_score < 1.0:
            resp.trace = [
                f"Similarity: '{action.app_query}' -> {entry.display_name} ({int(app_score * 100)}%)",
                *resp.trace,
            ]
        return resp

    def _open_search_url(
        self, url: str, *, browser_name: str | None, label: str
    ) -> AgentResponse:
        """Open a validated search/media https URL in a specific discovered browser or default browser."""
        decision = self._policy.evaluate_action("open_url", url)
        if not decision.allowed or not decision.canonical_path:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        if browser_name:
            app_dec = self._policy.evaluate_action("launch_app", browser_name)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="open_deep_link",
                    target_path=decision.canonical_path,
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                    extra={"browser": browser_name},
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )
            entry = self._catalog.resolve(browser_name)
            if entry is not None and entry.kind == "exe":
                ok, msg = self._spawn_app(entry.app_id, folder_path=decision.canonical_path)
                self._audit.record(
                    action_type="open_deep_link",
                    target_path=decision.canonical_path,
                    risk_tier=RiskTier.TIER_0_READ_ONLY.value,
                    decision="auto_allowed",
                    outcome="launched" if ok else f"error:{msg}",
                    agent_id=self.manifest.agent_id,
                    extra={"browser": entry.app_id},
                )
                return AgentResponse(
                    message=f"Opened {label} in **{entry.display_name}**." if ok else msg,
                    agent_id=self.manifest.agent_id,
                    trace=[
                        "PolicyEngine: Tier 0 User-Requested Search/Media URL OK",
                        f"WorkspaceAgent: Opened in {entry.display_name}",
                    ],
                    ok=ok,
                )

        try:
            webbrowser.open(decision.canonical_path, new=2)
            ok = True
            msg = f"Opened {label} in default browser."
            outcome = "opened"
        except Exception as exc:
            ok = False
            msg = f"Failed to open {label}: {exc}"
            outcome = f"error:{exc}"

        self._audit.record(
            action_type="open_deep_link",
            target_path=decision.canonical_path,
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=outcome,
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 User-Requested Search/Media URL OK",
                f"WorkspaceAgent: {msg}",
            ],
            ok=ok,
        )

    def list_apps(self, query_filter: str = "") -> AgentResponse:
        """List discovered and configured Windows applications."""
        entries = self._catalog.list_apps(query_filter)
        if not entries:
            msg = (
                f"No discovered applications matched `{query_filter}`."
                if query_filter
                else "No launchable applications were discovered."
            )
            return AgentResponse(
                message=msg,
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "AppCatalog returned 0 matches"],
                ok=True,
                metadata={"apps": [], "total_count": 0},
            )

        shown = entries[:35]
        header = (
            f"**Discovered Applications matching `{query_filter}` ({len(entries)}):**"
            if query_filter
            else f"**Discovered Windows Applications ({len(entries)} total, showing top {len(shown)}):**"
        )
        lines = [header]
        for ent in shown:
            lines.append(f"• `{ent.app_id}` — **{ent.display_name}** `[{ent.source}/{ent.kind}]`")
        if len(entries) > len(shown):
            lines.append(f"• *... and {len(entries) - len(shown)} more (filter with `/apps <keyword>`).*")
        lines.append("\nTip: Run `/open <app>` or `/open <path> <app>`.")

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"AppCatalog: Listed {len(entries)} app(s)"],
            metadata={
                "apps": [e.model_dump() for e in shown],
                "total_count": len(entries),
            },
        )

    def open_file(self, target_path: str, app_name: str | None = None) -> AgentResponse:
        """Open an allowlisted file (Tier 0 for docs/code/media, Tier 1 confirm for scripts/binaries)."""
        if app_name:
            app_dec = self._policy.evaluate_action("launch_app", app_name)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="open_file",
                    target_path=target_path,
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                    extra={"app": app_name},
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )

        decision = self._policy.evaluate_action("open_file", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="open_file",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        canonical = decision.canonical_path
        if decision.tier == RiskTier.TIER_1_CONFIRM_REQUIRED:
            via_note = f" in **{app_name}**" if app_name else " with default Windows handler"
            proposal = ActionProposal(
                kind="open_file",
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                target_path=canonical,
                summary=f"Open executable/script file `{canonical}`{via_note}.",
                app_target=app_name,
                payload={"app_name": app_name},
            )
            return AgentResponse(
                message=(
                    f"`{Path(canonical).name}` is an executable/script file (`{Path(canonical).suffix}`). "
                    f"Explicit confirmation is required before opening{via_note}."
                ),
                agent_id=self.manifest.agent_id,
                trace=[
                    "PolicyEngine: Tier 1 Confirmation Required (executable/script)",
                    f"WorkspaceAgent: Staged open_file proposal ({proposal.action_id})",
                ],
                proposal=proposal,
            )

        if app_name:
            ok, msg = self._spawn_app(app_name, canonical)
        else:
            ok, msg = self._open_with_os_default(canonical)

        self._audit.record(
            action_type="open_file",
            target_path=canonical,
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome="opened" if ok else f"error:{msg}",
            agent_id=self.manifest.agent_id,
            extra={"app": app_name or "os_default"},
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Safe File Open OK",
                f"WorkspaceAgent: Opened {canonical}" + (f" in {app_name}" if app_name else ""),
            ],
            ok=ok,
            metadata={"workspace_path": str(Path(canonical).parent)},
        )

    def open_url(self, raw_url: str) -> AgentResponse:
        """Open a validated http/https URL (Tier 0 localhost, Tier 1 external confirm, Tier 2 unsafe schemes)."""
        cleaned = raw_url.strip().strip("\"'")
        if _LOOPBACK_SHORTHAND_RE.match(cleaned):
            cleaned = f"http://{cleaned}"

        decision = self._policy.evaluate_action("open_url", cleaned)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="open_url",
                target_path=raw_url,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        url = decision.canonical_path
        if decision.tier == RiskTier.TIER_1_CONFIRM_REQUIRED:
            proposal = ActionProposal(
                kind="open_url",
                risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
                target_path=url,
                summary=f"Open external URL `{url}` in default browser.",
                payload={"url": url},
            )
            return AgentResponse(
                message=f"Ready to open external URL `{url}` in your browser. Please confirm below.",
                agent_id=self.manifest.agent_id,
                trace=[
                    "PolicyEngine: Tier 1 External URL Confirmation Required",
                    f"WorkspaceAgent: Staged open_url proposal ({proposal.action_id})",
                ],
                proposal=proposal,
            )

        try:
            opened = bool(webbrowser.open(url, new=2))
            ok = True
            msg = f"Opened local URL `{url}` in default browser."
            outcome = "opened" if opened else "browser_invoked"
        except Exception as exc:
            ok = False
            msg = f"Failed to open URL `{url}`: {exc}"
            outcome = f"error:{exc}"

        self._audit.record(
            action_type="open_url",
            target_path=url,
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome=outcome,
            agent_id=self.manifest.agent_id,
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Loopback URL OK",
                f"WorkspaceAgent: Opened {url}",
            ],
            ok=ok,
        )

    def open_existing(self, target_path: str, app_name: str = "antigravity") -> AgentResponse:
        """Launch an app/IDE/Explorer/Terminal on an existing allowlisted folder (or file if file path)."""
        app_dec = self._policy.evaluate_action("launch_app", app_name)
        if not app_dec.allowed:
            self._audit.record(
                action_type="launch_ide_existing",
                target_path=target_path,
                risk_tier=app_dec.tier.value,
                decision="denied",
                outcome=app_dec.reason,
                agent_id=self.manifest.agent_id,
                extra={"app": app_name},
            )
            return AgentResponse(
                message=f"Cannot launch {app_name}: {app_dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: {app_dec.reason}"],
                ok=False,
            )

        # If target resolves inside allowed/read roots to an existing file, route through open_file safety gates
        in_scope, resolved, _ = self._policy.validate_path(target_path, allow_read_roots=True)
        if in_scope and resolved is not None and resolved.exists() and resolved.is_file():
            return self.open_file(str(resolved), app_name=app_name)

        decision = self._policy.evaluate_action("launch_ide_existing", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="launch_ide_existing",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Cannot launch {app_name}: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: {decision.reason}"],
                ok=False,
            )

        ok, msg = self._spawn_app(app_name, decision.canonical_path)
        self._audit.record(
            action_type="launch_ide_existing",
            target_path=decision.canonical_path,
            risk_tier=decision.tier.value,
            decision="auto_allowed",
            outcome="launched" if ok else f"error:{msg}",
            agent_id=self.manifest.agent_id,
            extra={"app": app_name},
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 0 Existing Directory OK",
                f"WorkspaceAgent: Launched {app_name} -> {decision.canonical_path}",
            ],
            ok=ok,
            metadata={"workspace_path": decision.canonical_path},
        )

    def propose_create_dir(
        self, target_path: str, open_in: str | None = None
    ) -> AgentResponse:
        """Create a Tier 1 ActionProposal for creating a folder without touching disk."""
        if open_in:
            app_dec = self._policy.evaluate_action("launch_app", open_in)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="create_dir",
                    target_path=target_path,
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                    extra={"open_in": open_in},
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )

        decision = self._policy.evaluate_action("create_dir", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="create_dir",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        canonical = decision.canonical_path
        open_note = f" and open in {open_in}" if open_in else ""
        proposal = ActionProposal(
            kind="create_dir",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=canonical,
            summary=f"Create folder `{canonical}`{open_note}.",
            app_target=open_in,
            payload={"open_in": open_in},
        )
        return AgentResponse(
            message=f"Ready to create `{canonical}`{open_note}. Please confirm below.",
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 1 Confirmation Required",
                f"WorkspaceAgent: Prepared ActionProposal ({proposal.action_id})",
            ],
            proposal=proposal,
            metadata={"workspace_path": canonical},
        )

    def propose_scaffold(
        self,
        target_path: str,
        template: str = "python",
        open_in: str | None = None,
    ) -> AgentResponse:
        """Create a Tier 1 ActionProposal for scaffolding a project template without touching disk."""
        tmpl_key = TEMPLATE_ALIASES.get(template.strip().lower())
        if not tmpl_key or tmpl_key not in SCAFFOLD_TEMPLATES:
            supported = ", ".join(sorted(SCAFFOLD_TEMPLATES.keys()))
            return AgentResponse(
                message=f"Unknown scaffold template `{template}`. Supported templates: `{supported}`.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"Invalid template '{template}'"],
                ok=False,
            )

        if open_in:
            app_dec = self._policy.evaluate_action("launch_app", open_in)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="scaffold",
                    target_path=target_path,
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                    extra={"open_in": open_in},
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )

        decision = self._policy.evaluate_action("scaffold", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="scaffold",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        canonical = decision.canonical_path
        spec = SCAFFOLD_TEMPLATES[tmpl_key]
        dirs = list(spec["dirs"])
        files = sorted(spec["files"].keys())
        open_note = f" and open in {open_in}" if open_in else ""

        proposal = ActionProposal(
            kind="scaffold",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=canonical,
            summary=(
                f"Scaffold `{tmpl_key}` project at `{canonical}` "
                f"({len(dirs)} dirs, {len(files)} starter files){open_note}."
            ),
            app_target=open_in,
            payload={
                "template": tmpl_key,
                "dirs": dirs,
                "files": files,
                "open_in": open_in,
            },
        )
        preview_lines = [
            f"Proposed `{tmpl_key}` scaffold at `{canonical}`{open_note}:",
            "• Dirs: " + ", ".join(f"`{d}/`" for d in dirs),
            "• Files: " + ", ".join(f"`{f}`" for f in files),
            "Existing files will NOT be overwritten. Confirm below to create.",
        ]
        return AgentResponse(
            message="\n".join(preview_lines),
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 1 Confirmation Required",
                f"WorkspaceAgent: Staged '{tmpl_key}' scaffold ({proposal.action_id})",
            ],
            proposal=proposal,
            metadata={"workspace_path": canonical},
        )

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Re-validate and execute a confirmed folder creation, scaffold, app/IDE, file, or URL proposal."""
        decision = self._policy.evaluate_action(proposal.kind, proposal.target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type=proposal.kind,
                target_path=proposal.target_path,
                risk_tier=decision.tier.value,
                decision="denied_on_exec",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Execution blocked: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Execution denied by PolicyEngine"],
                ok=False,
            )

        open_in = proposal.app_target or proposal.payload.get("open_in") or proposal.payload.get("app_name")

        if proposal.kind == "open_url":
            url = decision.canonical_path
            try:
                opened = bool(webbrowser.open(url, new=2))
                ok = True
                msg = f"Opened external URL `{url}` in default browser."
                outcome = "opened" if opened else "browser_invoked"
            except Exception as exc:
                ok = False
                msg = f"Failed to open URL `{url}`: {exc}"
                outcome = f"error:{exc}"
            self._audit.record(
                action_type="open_url",
                target_path=url,
                risk_tier=decision.tier.value,
                decision="approved",
                outcome=outcome,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=msg,
                agent_id=self.manifest.agent_id,
                trace=["Supervisor: Approved", f"WorkspaceAgent: Opened {url}"],
                ok=ok,
            )

        if proposal.kind == "launch_app":
            return self.launch_app(decision.canonical_path)

        target = Path(decision.canonical_path)

        if proposal.kind == "open_file":
            if open_in:
                app_dec = self._policy.evaluate_action("launch_app", open_in)
                if not app_dec.allowed:
                    self._audit.record(
                        action_type="open_file",
                        target_path=str(target),
                        risk_tier=app_dec.tier.value,
                        decision="denied_on_exec",
                        outcome=app_dec.reason,
                        agent_id=self.manifest.agent_id,
                    )
                    return AgentResponse(
                        message=f"Execution blocked: {app_dec.reason}",
                        agent_id=self.manifest.agent_id,
                        trace=["WorkspaceAgent", "App denied by PolicyEngine"],
                        ok=False,
                    )
                ok, msg = self._spawn_app(open_in, str(target))
            else:
                ok, msg = self._open_with_os_default(str(target))
            self._audit.record(
                action_type="open_file",
                target_path=str(target),
                risk_tier=decision.tier.value,
                decision="approved",
                outcome="opened" if ok else f"error:{msg}",
                agent_id=self.manifest.agent_id,
                extra={"app": open_in or "os_default"},
            )
            return AgentResponse(
                message=msg,
                agent_id=self.manifest.agent_id,
                trace=["Supervisor: Approved", f"WorkspaceAgent: Opened {target}"],
                ok=ok,
                metadata={"workspace_path": str(target.parent)},
            )

        if proposal.kind == "launch_ide":
            if not target.exists() or not target.is_dir():
                return AgentResponse(
                    message=f"Target directory does not exist: `{target}`",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", "Target directory missing"],
                    ok=False,
                )
            app_target = open_in or "antigravity"
            ok, msg = self._spawn_app(app_target, str(target))
            self._audit.record(
                action_type="launch_ide",
                target_path=str(target),
                risk_tier=decision.tier.value,
                decision="approved",
                outcome="launched" if ok else f"error:{msg}",
                agent_id=self.manifest.agent_id,
                extra={"app": app_target},
            )
            return AgentResponse(
                message=msg,
                agent_id=self.manifest.agent_id,
                trace=["Supervisor: Approved", f"WorkspaceAgent: Launched {app_target}"],
                ok=ok,
                metadata={"workspace_path": str(target)},
            )

        if proposal.kind == "scaffold":
            return self._execute_confirmed_scaffold(target, proposal, decision.tier.value, open_in)

        if proposal.kind == "create_file":
            return self._execute_confirmed_create_file(target, proposal, decision.tier.value, open_in)

        if proposal.kind == "rename_path":
            return self._execute_confirmed_rename(target, proposal, decision.tier.value)

        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._audit.record(
                action_type=proposal.kind,
                target_path=str(target),
                risk_tier=decision.tier.value,
                decision="approved",
                outcome=f"mkdir_failed:{exc}",
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Failed to create folder `{target}`: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"mkdir error: {exc}"],
                ok=False,
            )

        msg = f"Created folder `{target}`."
        ok = True
        if open_in:
            launched, launch_msg = self._spawn_app(open_in, str(target))
            ok = launched
            msg = f"{msg} {launch_msg}"

        self._audit.record(
            action_type=proposal.kind,
            target_path=str(target),
            risk_tier=decision.tier.value,
            decision="approved",
            outcome="success" if ok else "created_but_launch_failed",
            agent_id=self.manifest.agent_id,
            extra={"open_in": open_in},
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=[
                "Supervisor: Approved",
                f"WorkspaceAgent: Created {target}" + (f" & launched {open_in}" if open_in else ""),
            ],
            ok=ok,
            metadata={"workspace_path": str(target)},
        )

    def propose_create_file(
        self,
        target_path: str,
        *,
        content: str = "",
        open_in: str | None = None,
    ) -> AgentResponse:
        """Create a Tier 1 ActionProposal for creating a new non-executable file without overwriting."""
        if open_in:
            app_dec = self._policy.evaluate_action("launch_app", open_in)
            if not app_dec.allowed:
                self._audit.record(
                    action_type="create_file",
                    target_path=target_path,
                    risk_tier=app_dec.tier.value,
                    decision="denied",
                    outcome=app_dec.reason,
                    agent_id=self.manifest.agent_id,
                    extra={"open_in": open_in},
                )
                return AgentResponse(
                    message=f"Blocked by PolicyEngine: {app_dec.reason}",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({app_dec.reason})"],
                    ok=False,
                )

        decision = self._policy.evaluate_action("create_file", target_path)
        if not decision.allowed or not decision.canonical_path:
            self._audit.record(
                action_type="create_file",
                target_path=target_path,
                risk_tier=decision.tier.value,
                decision="denied",
                outcome=decision.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {decision.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({decision.reason})"],
                ok=False,
            )

        canonical = decision.canonical_path
        open_note = f" and open in {open_in}" if open_in else ""
        proposal = ActionProposal(
            kind="create_file",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=canonical,
            summary=f"Create file `{canonical}`{open_note}.",
            app_target=open_in,
            payload={"content": content, "open_in": open_in},
        )
        return AgentResponse(
            message=f"Ready to create file `{canonical}`{open_note}. Please confirm below.",
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 1 Confirmation Required",
                f"WorkspaceAgent: Staged create_file proposal ({proposal.action_id})",
            ],
            proposal=proposal,
            metadata={"workspace_path": str(Path(canonical).parent)},
        )

    def propose_rename(self, src_path: str, new_name: str) -> AgentResponse:
        """Create a Tier 1 ActionProposal for safely renaming a file/folder inside allowed_roots."""
        cleaned_new = new_name.strip().strip("\"'")
        if not cleaned_new or "/" in cleaned_new or "\\" in cleaned_new or ".." in cleaned_new:
            return AgentResponse(
                message=f"Please provide a simple new name without slashes or `..` (got `{new_name}`).",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Invalid rename target name"],
                ok=False,
            )

        src_dec = self._policy.evaluate_action("rename_path", src_path)
        if not src_dec.allowed or not src_dec.canonical_path:
            self._audit.record(
                action_type="rename_path",
                target_path=src_path,
                risk_tier=src_dec.tier.value,
                decision="denied",
                outcome=src_dec.reason,
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {src_dec.reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({src_dec.reason})"],
                ok=False,
            )

        src_canonical = Path(src_dec.canonical_path)
        dst_candidate = src_canonical.parent / cleaned_new
        dst_in_scope, dst_resolved, dst_reason = self._policy.validate_path(str(dst_candidate))
        if not dst_in_scope or dst_resolved is None:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: {dst_reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"PolicyEngine: DENIED ({dst_reason})"],
                ok=False,
            )
        if dst_resolved.exists():
            return AgentResponse(
                message=f"Cannot rename: `{dst_resolved}` already exists (Sidekick will not overwrite existing files).",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Rename destination already exists"],
                ok=False,
            )
        if src_canonical.is_file() and dst_resolved.suffix.lower() in PolicyEngine.CONFIRM_FILE_EXTENSIONS:
            return AgentResponse(
                message=f"Blocked by PolicyEngine: Renaming into an executable/script extension (`{dst_resolved.suffix}`) is denied.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "PolicyEngine: DENIED (executable extension rename)"],
                ok=False,
            )

        proposal = ActionProposal(
            kind="rename_path",
            risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
            target_path=str(src_canonical),
            summary=f"Rename `{src_canonical.name}` → `{dst_resolved.name}` in `{src_canonical.parent}`.",
            payload={"destination_path": str(dst_resolved)},
        )
        return AgentResponse(
            message=f"Ready to rename `{src_canonical}` → `{dst_resolved}`. Please confirm below.",
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 1 Confirmation Required",
                f"WorkspaceAgent: Staged rename_path proposal ({proposal.action_id})",
            ],
            proposal=proposal,
            metadata={"workspace_path": str(src_canonical.parent)},
        )

    def _execute_confirmed_create_file(
        self,
        target: Path,
        proposal: ActionProposal,
        risk_tier: str,
        open_in: str | None,
    ) -> AgentResponse:
        content = str(proposal.payload.get("content") or "")
        if not content and target.suffix.lower() == ".ipynb":
            # Seed a valid minimal Jupyter notebook JSON so VS Code / Jupyter opens it cleanly
            content = (
                '{\n'
                ' "cells": [\n'
                '  {\n'
                '   "cell_type": "code",\n'
                '   "execution_count": null,\n'
                '   "metadata": {},\n'
                '   "outputs": [],\n'
                '   "source": []\n'
                '  }\n'
                ' ],\n'
                ' "metadata": {},\n'
                ' "nbformat": 4,\n'
                ' "nbformat_minor": 5\n'
                '}\n'
            )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                return AgentResponse(
                    message=f"Refused to overwrite existing file `{target}`.",
                    agent_id=self.manifest.agent_id,
                    trace=["WorkspaceAgent", "File already exists"],
                    ok=False,
                )
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            self._audit.record(
                action_type="create_file",
                target_path=str(target),
                risk_tier=risk_tier,
                decision="approved",
                outcome=f"create_file_failed:{exc}",
                agent_id=self.manifest.agent_id,
            )
            return AgentResponse(
                message=f"Failed to create file `{target}`: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"create_file error: {exc}"],
                ok=False,
            )

        msg = f"Created file `{target}`."
        ok = True
        if open_in:
            launched, launch_msg = self._spawn_app(open_in, str(target))
            ok = launched
            msg = f"{msg} {launch_msg}"

        self._audit.record(
            action_type="create_file",
            target_path=str(target),
            risk_tier=risk_tier,
            decision="approved",
            outcome="success" if ok else "created_but_launch_failed",
            agent_id=self.manifest.agent_id,
            extra={"open_in": open_in},
        )
        return AgentResponse(
            message=msg,
            agent_id=self.manifest.agent_id,
            trace=["Supervisor: Approved", f"WorkspaceAgent: Created file {target}"],
            ok=ok,
            metadata={"workspace_path": str(target.parent)},
        )

    def _execute_confirmed_rename(
        self,
        src: Path,
        proposal: ActionProposal,
        risk_tier: str,
    ) -> AgentResponse:
        dst_raw = str(proposal.payload.get("destination_path") or "")
        in_scope, dst_resolved, reason = self._policy.validate_path(dst_raw)
        if not in_scope or dst_resolved is None:
            return AgentResponse(
                message=f"Execution blocked: {reason}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Rename destination blocked"],
                ok=False,
            )
        if dst_resolved.exists():
            return AgentResponse(
                message=f"Rename aborted: `{dst_resolved}` already exists.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Rename destination collision"],
                ok=False,
            )
        try:
            src.rename(dst_resolved)
        except OSError as exc:
            self._audit.record(
                action_type="rename_path",
                target_path=str(src),
                risk_tier=risk_tier,
                decision="approved",
                outcome=f"rename_failed:{exc}",
                agent_id=self.manifest.agent_id,
                extra={"destination": str(dst_resolved)},
            )
            return AgentResponse(
                message=f"Failed to rename `{src}`: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"rename error: {exc}"],
                ok=False,
            )
        self._audit.record(
            action_type="rename_path",
            target_path=str(src),
            risk_tier=risk_tier,
            decision="approved",
            outcome="renamed",
            agent_id=self.manifest.agent_id,
            extra={"destination": str(dst_resolved)},
        )
        return AgentResponse(
            message=f"Renamed `{src.name}` → `{dst_resolved.name}` in `{dst_resolved.parent}`.",
            agent_id=self.manifest.agent_id,
            trace=["Supervisor: Approved", f"WorkspaceAgent: Renamed -> {dst_resolved}"],
            ok=True,
            metadata={"workspace_path": str(dst_resolved.parent)},
        )

    def _execute_confirmed_scaffold(
        self,
        target: Path,
        proposal: ActionProposal,
        risk_tier: str,
        open_in: str | None,
    ) -> AgentResponse:
        tmpl_key = str(proposal.payload.get("template", "python")).lower()
        spec = SCAFFOLD_TEMPLATES.get(tmpl_key)
        if not spec:
            return AgentResponse(
                message=f"Unknown scaffold template `{tmpl_key}`.",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", "Unknown scaffold template"],
                ok=False,
            )

        project_name = target.name or "sidekick-project"
        created_dirs = 0
        created_files: list[str] = []
        skipped_files: list[str] = []

        try:
            target.mkdir(parents=True, exist_ok=True)
            resolved_root = target.resolve()

            for rel_dir in spec["dirs"]:
                dir_path = (resolved_root / rel_dir).resolve()
                if not dir_path.is_relative_to(resolved_root):
                    raise OSError(f"Template directory escaped target root: {rel_dir}")
                if not dir_path.exists():
                    dir_path.mkdir(parents=True, exist_ok=True)
                    created_dirs += 1

            for rel_file, raw_content in spec["files"].items():
                file_path = (resolved_root / rel_file).resolve()
                if not file_path.is_relative_to(resolved_root):
                    raise OSError(f"Template file escaped target root: {rel_file}")
                file_path.parent.mkdir(parents=True, exist_ok=True)
                if file_path.exists():
                    skipped_files.append(rel_file)
                    continue
                rendered = raw_content.replace("{project_name}", project_name)
                file_path.write_text(rendered, encoding="utf-8")
                created_files.append(rel_file)
        except OSError as exc:
            self._audit.record(
                action_type="scaffold",
                target_path=str(target),
                risk_tier=risk_tier,
                decision="approved",
                outcome=f"scaffold_failed:{exc}",
                agent_id=self.manifest.agent_id,
                extra={"template": tmpl_key},
            )
            return AgentResponse(
                message=f"Scaffold failed at `{target}`: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["WorkspaceAgent", f"Scaffold error: {exc}"],
                ok=False,
            )

        parts = [
            f"Scaffolded `{tmpl_key}` project at `{target}` "
            f"({created_dirs} new dirs, {len(created_files)} created files"
            + (f", {len(skipped_files)} existing skipped" if skipped_files else "")
            + ")."
        ]
        ok = True
        if open_in:
            launched, launch_msg = self._spawn_app(open_in, str(target))
            ok = launched
            parts.append(launch_msg)

        self._audit.record(
            action_type="scaffold",
            target_path=str(target),
            risk_tier=risk_tier,
            decision="approved",
            outcome="success" if ok else "scaffolded_but_launch_failed",
            agent_id=self.manifest.agent_id,
            extra={
                "template": tmpl_key,
                "created_files": len(created_files),
                "skipped_files": len(skipped_files),
                "open_in": open_in,
            },
        )
        return AgentResponse(
            message=" ".join(parts),
            agent_id=self.manifest.agent_id,
            trace=[
                "Supervisor: Approved",
                f"WorkspaceAgent: Scaffolded '{tmpl_key}' -> {target}",
            ],
            ok=ok,
            metadata={"workspace_path": str(target)},
        )

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        """Dispatch workspace and universal launcher intents."""
        ctx = context or {}
        intent = ctx.get("intent", "workspace_tree")
        target = ctx.get("target_path") or event.workspace_path or self._default_root
        app_name = ctx.get("app_name")

        if intent == "workspace_mkdir":
            return self.propose_create_dir(target, open_in=ctx.get("open_in"))
        if intent == "workspace_create_file":
            return self.propose_create_file(
                target,
                content=str(ctx.get("content") or ""),
                open_in=ctx.get("open_in"),
            )
        if intent == "workspace_rename":
            return self.propose_rename(target, str(ctx.get("new_name") or ""))
        if intent == "workspace_scaffold":
            return self.propose_scaffold(
                target,
                template=ctx.get("template", "python"),
                open_in=ctx.get("open_in"),
            )
        if intent == "workspace_advise":
            return self.advise_structure(target)
        if intent == "app_launch":
            return self.launch_app(
                str(app_name or ctx.get("target_path") or ""),
                active_workspace=event.workspace_path or self._default_root,
            )
        if intent == "app_list":
            return self.list_apps(str(ctx.get("filter") or ""))
        if intent == "pc_search":
            return self.find_on_pc(
                str(ctx.get("query") or event.text),
                active_workspace=event.workspace_path or self._default_root,
            )
        if intent == "media_action":
            return self.run_media_or_browser_action(
                str(ctx.get("action_type") or ""),
                app_name=ctx.get("app_name"),
                query=str(ctx.get("query") or ""),
            )
        if intent == "universal_action":
            raw_act = ctx.get("action")
            parsed = (
                raw_act
                if isinstance(raw_act, ParsedUniversalAction)
                else ParsedUniversalAction.model_validate(raw_act)
            )
            return self.run_universal_action(
                parsed,
                active_workspace=event.workspace_path or self._default_root,
            )
        if intent == "file_open":
            return self.open_file(str(target), app_name=app_name)
        if intent == "url_open":
            return self.open_url(str(ctx.get("url") or target))
        if intent == "workspace_open":
            return self.open_existing(str(target), app_name=str(app_name or "antigravity"))
        return self.scan_tree(str(target))


def probe_unquoted_windows_path(text: str) -> str | None:
    """Extract a quoted or unquoted Windows drive path, probing disk for paths containing spaces."""
    quoted = re.search(r"[\"']([A-Za-z]:[\\/][^\"']+)[\"']", text)
    if quoted:
        return quoted.group(1).strip().rstrip(".,;:")

    drive_match = re.search(r"[A-Za-z]:[\\/]", text)
    if not drive_match:
        return None

    tail = text[drive_match.start() :].strip()
    # Cut off CLI flags like --open or --template before probing prefixes
    flag_split = re.search(r"\s+--[A-Za-z]", tail)
    if flag_split:
        tail = tail[: flag_split.start()].strip()

    words = tail.split()
    if not words:
        return None

    # Pass 1: Greedy longest existing file/directory prefix on disk (handles spaces in names!)
    for end_idx in range(len(words), 0, -1):
        cand = " ".join(words[:end_idx]).rstrip(".,;:")
        try:
            if Path(cand).exists():
                return cand
        except OSError:
            continue

    # Pass 2: Existing parent directory with spaces + one final child name (e.g. C:\Users\John Doe\new_dir)
    for end_idx in range(len(words), 1, -1):
        cand = " ".join(words[:end_idx]).rstrip(".,;:")
        if "\\" not in cand[3:] and "/" not in cand[3:]:
            continue
        sep_idx = max(cand.rfind("\\"), cand.rfind("/"))
        parent_str = cand[:sep_idx]
        leaf_str = cand[sep_idx + 1 :]
        if not leaf_str or " " in leaf_str:
            continue
        try:
            if Path(parent_str).is_dir():
                return cand
        except OSError:
            continue

    # Pass 3: Fallback to first whitespace-delimited drive path token
    return words[0].rstrip(".,;:")


def extract_windows_path(text: str, default_root: str) -> str | None:
    """Extract an explicit Windows path (including unquoted paths with spaces on disk)."""
    return probe_unquoted_windows_path(text)
