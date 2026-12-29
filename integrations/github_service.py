"""GitHub CLI (`gh`) safe subprocess integration (zero PAT prompts, zero token leakage)."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from pydantic import BaseModel, Field

from core.ports import active_processes
from security.redactor import SecretRedactor

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")
_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_GITHUB_REMOTE_URL_RE = re.compile(
    r"(?:github\.com[:/])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    flags=re.I,
)
_AUTH_ACCOUNT_RE = re.compile(r"Logged in to\s+(\S+)\s+account\s+([A-Za-z0-9\-]+)", flags=re.I)
_AUTH_PROTO_RE = re.compile(r"Git operations protocol:\s*(\S+)", flags=re.I)
_AUTH_SCOPES_RE = re.compile(r"Token scopes:\s*(.+)$", flags=re.I)
_TOKEN_LINE_RE = re.compile(r"^\s*[-*]?\s*Token\s*:", flags=re.I)

MAX_FILE_READ_BYTES = 24 * 1024
MAX_PR_DIFF_BYTES = 16 * 1024
MAX_SINGLE_FILE_WARN_BYTES = 50 * 1024 * 1024

SAFE_GITIGNORE_ENTRIES: tuple[str, ...] = (
    ".env",
    ".env.*",
    "credentials.json",
    "client_secret*.json",
    "token.json",
    "secrets.json",
    "*.pem",
    "*.key",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    "node_modules/",
    "dist/",
    "build/",
)

_JUNK_DIR_NAMES: set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".next",
    ".cache",
    "dist",
    "build",
}

_SENSITIVE_EXACT: set[str] = {
    ".env",
    "credentials.json",
    "token.json",
    "secrets.json",
    "id_rsa",
    "id_ed25519",
}


class GitHubServiceError(RuntimeError):
    """Base error raised for GitHub CLI or GitHub API failures."""


class GitHubCLINotInstalledError(GitHubServiceError):
    """Raised when the `gh` executable cannot be found on PATH or standard install locations."""


class GitHubNotAuthenticatedError(GitHubServiceError):
    """Raised when `gh` is installed but not logged in or token is expired."""


class GitHubConnectionStatus(BaseModel):
    """Sanitized GitHub CLI authentication and account status (never holds tokens)."""

    cli_installed: bool = False
    gh_path: str = ""
    gh_version: str = ""
    authenticated: bool = False
    host: str = "github.com"
    account: str = ""
    name: str = ""
    protocol: str = ""
    scopes: list[str] = Field(default_factory=list)
    public_repos: int | None = None
    private_repos: int | None = None
    profile_url: str = ""
    error: str = ""


class GitHubRepo(BaseModel):
    """Summary metadata for a GitHub repository."""

    full_name: str
    name: str = ""
    description: str = ""
    is_private: bool = False
    language: str = ""
    stars: int = 0
    default_branch: str = "main"
    updated_at: str = ""
    url: str = ""


class GitHubFileEntry(BaseModel):
    """Directory or file entry inside a GitHub repository."""

    name: str
    path: str
    entry_type: str = "file"  # "dir" | "file" | "symlink" | "submodule"
    size: int = 0
    url: str = ""


class GitHubFileContent(BaseModel):
    """Decoded source file fetched read-only via GitHub API."""

    repo: str
    path: str
    ref: str = ""
    size: int = 0
    content: str = ""
    truncated: bool = False
    is_binary: bool = False
    url: str = ""


class GitHubIssue(BaseModel):
    """GitHub issue summary."""

    number: int
    title: str
    state: str = "OPEN"
    author: str = ""
    labels: list[str] = Field(default_factory=list)
    comments_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    url: str = ""
    repo: str = ""


class GitHubIssueDetail(GitHubIssue):
    """Full GitHub issue detail including body and recent comments."""

    body: str = ""
    recent_comments: list[dict[str, str]] = Field(default_factory=list)


class GitHubPullRequest(BaseModel):
    """GitHub pull request summary."""

    number: int
    title: str
    state: str = "OPEN"
    is_draft: bool = False
    author: str = ""
    head_branch: str = ""
    base_branch: str = ""
    additions: int = 0
    deletions: int = 0
    changed_files: int = 0
    updated_at: str = ""
    url: str = ""
    repo: str = ""


class GitHubPRDetail(GitHubPullRequest):
    """Detailed GitHub pull request with body and capped unified diff."""

    body: str = ""
    diff_text: str = ""
    diff_truncated: bool = False


class GitHubCommit(BaseModel):
    """Summary of a GitHub repository commit."""

    sha: str
    short_sha: str
    message: str
    author: str = ""
    date: str = ""
    url: str = ""


class GitHubBranch(BaseModel):
    """Summary of a GitHub repository branch."""

    name: str
    protected: bool = False
    sha: str = ""


class GitHubSearchHit(BaseModel):
    """Unified search result across GitHub issues and discussions."""

    kind: str = "issue"  # "issue" | "pr" | "discussion"
    repo: str = ""
    number: int = 0
    title: str = ""
    state: str = ""
    author: str = ""
    updated_at: str = ""
    url: str = ""


class GitHubWorkflowRun(BaseModel):
    """Summary of a GitHub Actions workflow run."""

    run_id: int = 0
    workflow_name: str = ""
    title: str = ""
    status: str = ""
    conclusion: str = ""
    branch: str = ""
    created_at: str = ""
    url: str = ""


class GitHubRelease(BaseModel):
    """Summary of a GitHub repository release."""

    tag: str
    name: str = ""
    is_draft: bool = False
    is_prerelease: bool = False
    published_at: str = ""


class GitHubGist(BaseModel):
    """Summary of a user GitHub Gist."""

    gist_id: str
    description: str = ""
    files_info: str = ""
    visibility: str = ""
    updated_at: str = ""


class GitHubCLIService:
    """Safe wrapper over GitHub CLI (`gh`) & `git` subprocesses with strict token scrubbing."""

    def __init__(
        self,
        *,
        gh_executable: str = "",
        timeout_sec: float = 20.0,
        runner: Callable[[list[str], str | None, float], tuple[int, str, str]] | None = None,
    ) -> None:
        self._configured_gh = gh_executable.strip()
        self._timeout_sec = max(3.0, float(timeout_sec))
        self._runner = runner
        self._redactor = SecretRedactor(redact_pii=False)
        self._resolved_gh: str | None = None

    def resolve_gh_executable(self) -> str | None:
        """Locate `gh.exe` from config, PATH, or standard Windows GitHub CLI install paths."""
        if self._runner is not None:
            return self._configured_gh or "gh"
        if self._resolved_gh and Path(self._resolved_gh).is_file():
            return self._resolved_gh

        candidates: list[str] = []
        if self._configured_gh:
            candidates.append(os.path.expandvars(self._configured_gh))
        which_gh = shutil.which("gh")
        if which_gh:
            candidates.append(which_gh)

        if os.name == "nt":
            candidates.extend(
                [
                    r"C:\Program Files\GitHub CLI\gh.exe",
                    os.path.expandvars(r"%LOCALAPPDATA%\Programs\GitHub CLI\gh.exe"),
                    os.path.expandvars(r"%ProgramFiles%\GitHub CLI\gh.exe"),
                    os.path.expandvars(r"%ProgramFiles(x86)%\GitHub CLI\gh.exe"),
                ]
            )

        for cand in candidates:
            if not cand:
                continue
            p = Path(cand)
            if p.is_file():
                self._resolved_gh = str(p)
                return self._resolved_gh
        return None

    def _sanitize(self, text: str) -> str:
        if not text:
            return ""
        safe_lines = [ln for ln in text.splitlines() if not _TOKEN_LINE_RE.match(ln)]
        joined = "\n".join(safe_lines)
        return self._redactor.redact(joined).redacted_text

    def _exec(
        self,
        cmd: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> tuple[int, str, str]:
        eff_timeout = timeout if timeout is not None else self._timeout_sec
        if self._runner is not None:
            return self._runner(cmd, cwd, eff_timeout)

        env = dict(os.environ)
        env["GH_PROMPT_DISABLED"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = active_processes.run_managed(
                cmd,
                cwd=cwd,
                env=env,
                timeout=eff_timeout,
                creationflags=creation_flags,
            )
            return proc.returncode, proc.stdout or "", proc.stderr or ""
        except InterruptedError as exc:
            raise GitHubServiceError("GitHub command stopped by Emergency Stop.") from exc
        except FileNotFoundError as exc:
            raise GitHubCLINotInstalledError(
                "GitHub CLI (`gh`) is not installed or could not be found. Install it via `winget install GitHub.cli` and run `gh auth login`."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GitHubServiceError(f"Command timed out after {eff_timeout:.0f}s.") from exc
        except OSError as exc:
            raise GitHubServiceError(f"Subprocess execution failed: {self._sanitize(str(exc))}") from exc

    def _run_gh(
        self,
        args: list[str],
        *,
        cwd: str | None = None,
        require_auth: bool = True,
        timeout: float | None = None,
    ) -> str:
        # Hard guard: never invoke `gh auth token` or destructive `gh repo delete` from Sidekick.
        if len(args) >= 2 and args[0].lower() == "auth" and args[1].lower() == "token":
            raise GitHubServiceError("Reading raw GitHub tokens is prohibited by Sidekick security policy.")
        if len(args) >= 2 and args[0].lower() == "repo" and args[1].lower() == "delete":
            raise GitHubServiceError(
                "Permanent repository deletion (`gh repo delete`) is blocked by Sidekick safety policy. Delete repositories directly on GitHub.com."
            )

        gh_bin = self.resolve_gh_executable()
        if not gh_bin:
            raise GitHubCLINotInstalledError(
                "GitHub CLI (`gh`) was not found on this PC. Install via `winget install GitHub.cli`, then run `gh auth login`."
            )

        rc, out, err = self._exec([gh_bin, *args], cwd=cwd, timeout=timeout)
        if rc != 0:
            combined = self._sanitize((err or out).strip())
            lower = combined.lower()
            if require_auth and any(
                k in lower
                for k in (
                    "not logged into",
                    "authentication failed",
                    "bad credentials",
                    "token expired",
                    "gh auth login",
                    "http 401",
                )
            ):
                raise GitHubNotAuthenticatedError(
                    "GitHub CLI authentication is missing or expired. Run `gh auth login` (or `gh auth refresh`) in a terminal."
                )
            raise GitHubServiceError(combined or f"`gh {' '.join(args[:2])}` failed (exit {rc}).")
        return out

    def _run_gh_json(
        self,
        args: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> Any:
        raw = self._run_gh(args, cwd=cwd, require_auth=True, timeout=timeout).strip()
        if not raw:
            return []
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GitHubServiceError(f"Invalid JSON from GitHub CLI: {exc}") from exc

    @staticmethod
    def validate_repo(repo: str) -> str:
        clean = repo.strip().strip("\"'")
        if clean.startswith("-") or ".." in clean or not _REPO_RE.fullmatch(clean):
            raise GitHubServiceError(
                f"Invalid GitHub repository `{repo}`. Expected `owner/repo` format (e.g. `Naseerk-786/my-project`)."
            )
        return clean

    @staticmethod
    def validate_ref(ref: str) -> str:
        clean = ref.strip()
        if not clean:
            return ""
        if clean.startswith("-") or ".." in clean or not _REF_RE.fullmatch(clean):
            raise GitHubServiceError(f"Invalid Git branch/ref `{ref}`.")
        return clean

    @staticmethod
    def validate_remote(remote: str) -> str:
        clean = remote.strip()
        if not clean or clean.startswith("-") or not _REMOTE_RE.fullmatch(clean):
            raise GitHubServiceError(f"Invalid Git remote `{remote}`.")
        return clean

    @staticmethod
    def validate_repo_path(rel_path: str) -> str:
        cleaned = rel_path.strip().replace("\\", "/").strip("/")
        if not cleaned:
            return ""
        parts = [p for p in cleaned.split("/") if p]
        if any(p in {".", ".."} or "\x00" in p for p in parts):
            raise GitHubServiceError(f"Invalid repository path `{rel_path}`.")
        return "/".join(parts)

    @staticmethod
    def sanitize_repo_name(raw_name: str) -> str:
        """Convert any folder or requested name into a safe GitHub repository name."""
        cleaned = raw_name.strip().strip("\"'")
        if "/" in cleaned:
            cleaned = cleaned.split("/")[-1]
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", cleaned).strip("-.")
        if not slug or slug.startswith("-") or ".." in slug or not _REPO_NAME_RE.fullmatch(slug):
            raise GitHubServiceError(
                f"Invalid repository name `{raw_name}`. Use letters, numbers, hyphens, dots, or underscores."
            )
        return slug

    @staticmethod
    def validate_tag(tag: str) -> str:
        clean = tag.strip()
        if not clean or clean.startswith("-") or ".." in clean or not _TAG_RE.fullmatch(clean):
            raise GitHubServiceError(f"Invalid release tag `{tag}` (e.g. `v1.0.0`).")
        return clean

    @staticmethod
    def _is_sensitive_filename(filename: str) -> bool:
        low = filename.lower()
        if low in _SENSITIVE_EXACT or low.startswith(".env."):
            return True
        if low.startswith("client_secret") and low.endswith(".json"):
            return True
        if low.endswith((".pem", ".key", ".p12", ".pfx")):
            return True
        return False

    # 1. Connection status, version detection & authenticated account profile
    def get_status(self) -> GitHubConnectionStatus:
        """Detect `gh --version`, verify `gh auth status`, and fetch authenticated profile safely."""
        gh_bin = self.resolve_gh_executable()
        if not gh_bin:
            return GitHubConnectionStatus(
                cli_installed=False,
                error="GitHub CLI (`gh`) not found. Install via `winget install GitHub.cli` and run `gh auth login`.",
            )

        version_str = ""
        try:
            rc_v, out_v, _err_v = self._exec([gh_bin, "--version"], timeout=5.0)
            if rc_v == 0 and out_v.strip():
                version_str = out_v.strip().splitlines()[0].strip()
        except GitHubServiceError as exc:
            return GitHubConnectionStatus(cli_installed=False, gh_path=gh_bin, error=str(exc))

        rc_a, out_a, err_a = self._exec([gh_bin, "auth", "status"], timeout=10.0)
        combined_auth = self._sanitize(f"{out_a}\n{err_a}".strip())
        if rc_a != 0:
            return GitHubConnectionStatus(
                cli_installed=True,
                gh_path=gh_bin,
                gh_version=version_str,
                authenticated=False,
                error=combined_auth or "Not authenticated. Run `gh auth login` to connect your GitHub account.",
            )

        host = "github.com"
        account = ""
        protocol = ""
        scopes: list[str] = []

        m_acc = _AUTH_ACCOUNT_RE.search(combined_auth)
        if m_acc:
            host = m_acc.group(1).strip()
            account = m_acc.group(2).strip()
        m_proto = _AUTH_PROTO_RE.search(combined_auth)
        if m_proto:
            protocol = m_proto.group(1).strip()
        m_sc = _AUTH_SCOPES_RE.search(combined_auth)
        if m_sc:
            scopes = [s.strip().strip("'\"") for s in m_sc.group(1).split(",") if s.strip()]

        name = ""
        pub_repos: int | None = None
        priv_repos: int | None = None
        profile_url = ""
        try:
            user_data = self._run_gh_json(["api", "user"], timeout=10.0)
            if isinstance(user_data, dict):
                account = str(user_data.get("login") or account)
                name = str(user_data.get("name") or "")
                profile_url = str(user_data.get("html_url") or "")
                if isinstance(user_data.get("public_repos"), int):
                    pub_repos = int(user_data["public_repos"])
                if isinstance(user_data.get("total_private_repos"), int):
                    priv_repos = int(user_data["total_private_repos"])
                elif isinstance(user_data.get("owned_private_repos"), int):
                    priv_repos = int(user_data["owned_private_repos"])
        except GitHubServiceError:
            pass

        return GitHubConnectionStatus(
            cli_installed=True,
            gh_path=gh_bin,
            gh_version=version_str,
            authenticated=True,
            host=host,
            account=account,
            name=name,
            protocol=protocol,
            scopes=scopes,
            public_repos=pub_repos,
            private_repos=priv_repos,
            profile_url=profile_url,
        )

    # 2. List personal & accessible private repositories
    def list_repos(self, *, limit: int = 20, visibility: str | None = None) -> list[GitHubRepo]:
        lim = max(1, min(50, int(limit)))
        args = [
            "repo",
            "list",
            "--limit",
            str(lim),
            "--json",
            "nameWithOwner,name,description,isPrivate,primaryLanguage,stargazerCount,updatedAt,defaultBranchRef,url",
        ]
        if visibility in {"public", "private", "internal"}:
            args.extend(["--visibility", visibility])
        data = self._run_gh_json(args)
        repos: list[GitHubRepo] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            lang_obj = item.get("primaryLanguage")
            lang = str(lang_obj.get("name") or "") if isinstance(lang_obj, dict) else str(lang_obj or "")
            br_obj = item.get("defaultBranchRef")
            default_br = str(br_obj.get("name") or "main") if isinstance(br_obj, dict) else "main"
            repos.append(
                GitHubRepo(
                    full_name=str(item.get("nameWithOwner") or item.get("name") or ""),
                    name=str(item.get("name") or ""),
                    description=str(item.get("description") or "").strip(),
                    is_private=bool(item.get("isPrivate", False)),
                    language=lang,
                    stars=int(item.get("stargazerCount") or 0),
                    default_branch=default_br,
                    updated_at=str(item.get("updatedAt") or ""),
                    url=str(item.get("url") or ""),
                )
            )
        return repos

    # 3. Search repositories
    def search_repos(self, query: str, *, limit: int = 15) -> list[GitHubRepo]:
        clean_q = query.strip()
        if not clean_q:
            raise GitHubServiceError("Specify a repository search query.")
        lim = max(1, min(30, int(limit)))
        data = self._run_gh_json(
            [
                "search",
                "repos",
                clean_q,
                "--limit",
                str(lim),
                "--json",
                "fullName,name,description,isPrivate,language,stargazersCount,updatedAt,url",
            ]
        )
        repos: list[GitHubRepo] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            repos.append(
                GitHubRepo(
                    full_name=str(item.get("fullName") or item.get("name") or ""),
                    name=str(item.get("name") or ""),
                    description=str(item.get("description") or "").strip(),
                    is_private=bool(item.get("isPrivate", False)),
                    language=str(item.get("language") or ""),
                    stars=int(item.get("stargazersCount") or 0),
                    updated_at=str(item.get("updatedAt") or ""),
                    url=str(item.get("url") or ""),
                )
            )
        return repos

    # 4. Browse repository files
    def browse_files(self, repo: str, *, path: str = "", ref: str = "") -> list[GitHubFileEntry]:
        clean_repo = self.validate_repo(repo)
        clean_path = self.validate_repo_path(path)
        clean_ref = self.validate_ref(ref)

        encoded_path = "/".join(quote(seg, safe="") for seg in clean_path.split("/")) if clean_path else ""
        endpoint = f"repos/{clean_repo}/contents" + (f"/{encoded_path}" if encoded_path else "")
        if clean_ref:
            endpoint += f"?ref={quote(clean_ref, safe='')}"

        data = self._run_gh_json(["api", endpoint])
        if isinstance(data, dict):
            data = [data]

        entries: list[GitHubFileEntry] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            entries.append(
                GitHubFileEntry(
                    name=str(item.get("name") or ""),
                    path=str(item.get("path") or ""),
                    entry_type=str(item.get("type") or "file"),
                    size=int(item.get("size") or 0),
                    url=str(item.get("html_url") or ""),
                )
            )
        entries.sort(key=lambda e: (0 if e.entry_type == "dir" else 1, e.name.lower()))
        return entries

    # 5. Read source file content
    def read_file(self, repo: str, path: str, *, ref: str = "") -> GitHubFileContent:
        clean_repo = self.validate_repo(repo)
        clean_path = self.validate_repo_path(path)
        if not clean_path:
            raise GitHubServiceError("Specify a file path inside the repository (e.g. `README.md`).")
        clean_ref = self.validate_ref(ref)

        encoded_path = "/".join(quote(seg, safe="") for seg in clean_path.split("/"))
        endpoint = f"repos/{clean_repo}/contents/{encoded_path}"
        if clean_ref:
            endpoint += f"?ref={quote(clean_ref, safe='')}"

        data = self._run_gh_json(["api", endpoint])
        if isinstance(data, list):
            raise GitHubServiceError(f"`{clean_path}` is a directory, not a file. Use `/gh files {clean_repo} {clean_path}`.")
        if not isinstance(data, dict):
            raise GitHubServiceError(f"Could not read `{clean_path}` from `{clean_repo}`.")

        size = int(data.get("size") or 0)
        encoding = str(data.get("encoding") or "").lower()
        raw_b64 = str(data.get("content") or "")
        url = str(data.get("html_url") or "")

        if encoding == "base64" and raw_b64:
            raw_bytes = base64.b64decode(raw_b64.replace("\n", ""))
            is_binary = b"\x00" in raw_bytes[:2048]
            if is_binary:
                return GitHubFileContent(
                    repo=clean_repo,
                    path=clean_path,
                    ref=clean_ref,
                    size=size or len(raw_bytes),
                    content="(Binary file — preview omitted)",
                    is_binary=True,
                    url=url,
                )
            truncated = len(raw_bytes) > MAX_FILE_READ_BYTES
            text = raw_bytes[:MAX_FILE_READ_BYTES].decode("utf-8", errors="replace")
            return GitHubFileContent(
                repo=clean_repo,
                path=clean_path,
                ref=clean_ref,
                size=size or len(raw_bytes),
                content=text,
                truncated=truncated,
                url=url,
            )

        return GitHubFileContent(
            repo=clean_repo,
            path=clean_path,
            ref=clean_ref,
            size=size,
            content="(File exceeds GitHub contents API inline limit or has empty content.)",
            truncated=size > MAX_FILE_READ_BYTES,
            url=url,
        )

    # 6. List, view & create issues
    def list_issues(self, repo: str, *, state: str = "open", limit: int = 15) -> list[GitHubIssue]:
        clean_repo = self.validate_repo(repo)
        eff_state = state if state in {"open", "closed", "all"} else "open"
        lim = max(1, min(50, int(limit)))
        data = self._run_gh_json(
            [
                "issue",
                "list",
                "--repo",
                clean_repo,
                "--state",
                eff_state,
                "--limit",
                str(lim),
                "--json",
                "number,title,state,author,labels,createdAt,updatedAt,url,comments",
            ]
        )
        issues: list[GitHubIssue] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            auth = item.get("author")
            labels = [str(l.get("name")) for l in (item.get("labels") or []) if isinstance(l, dict) and l.get("name")]
            comments = item.get("comments") or []
            issues.append(
                GitHubIssue(
                    number=int(item.get("number") or 0),
                    title=str(item.get("title") or ""),
                    state=str(item.get("state") or "OPEN"),
                    author=str(auth.get("login") or "") if isinstance(auth, dict) else str(auth or ""),
                    labels=labels,
                    comments_count=len(comments) if isinstance(comments, list) else 0,
                    created_at=str(item.get("createdAt") or ""),
                    updated_at=str(item.get("updatedAt") or ""),
                    url=str(item.get("url") or ""),
                    repo=clean_repo,
                )
            )
        return issues

    def view_issue(self, repo: str, number: int) -> GitHubIssueDetail:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        if num <= 0:
            raise GitHubServiceError("Issue number must be a positive integer.")
        item = self._run_gh_json(
            [
                "issue",
                "view",
                str(num),
                "--repo",
                clean_repo,
                "--json",
                "number,title,body,state,author,labels,createdAt,updatedAt,url,comments",
            ]
        )
        if not isinstance(item, dict):
            raise GitHubServiceError(f"Issue #{num} not found in `{clean_repo}`.")
        auth = item.get("author")
        labels = [str(l.get("name")) for l in (item.get("labels") or []) if isinstance(l, dict) and l.get("name")]
        raw_comments = item.get("comments") or []
        parsed_comments: list[dict[str, str]] = []
        for c in raw_comments[-5:]:
            if not isinstance(c, dict):
                continue
            ca = c.get("author")
            parsed_comments.append(
                {
                    "author": str(ca.get("login") or "") if isinstance(ca, dict) else str(ca or ""),
                    "body": str(c.get("body") or "")[:400],
                    "created_at": str(c.get("createdAt") or ""),
                }
            )
        return GitHubIssueDetail(
            number=int(item.get("number") or num),
            title=str(item.get("title") or ""),
            body=str(item.get("body") or "")[:6000],
            state=str(item.get("state") or "OPEN"),
            author=str(auth.get("login") or "") if isinstance(auth, dict) else str(auth or ""),
            labels=labels,
            comments_count=len(raw_comments) if isinstance(raw_comments, list) else 0,
            created_at=str(item.get("createdAt") or ""),
            updated_at=str(item.get("updatedAt") or ""),
            url=str(item.get("url") or ""),
            repo=clean_repo,
            recent_comments=parsed_comments,
        )

    def create_issue(
        self,
        repo: str,
        *,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a GitHub issue (ONLY call after explicit Tier 1 user confirmation)."""
        clean_repo = self.validate_repo(repo)
        clean_title = title.strip()
        if not clean_title:
            raise GitHubServiceError("Issue title cannot be empty.")
        args = ["issue", "create", "--repo", clean_repo, "--title", clean_title, "--body", body.strip() or "Created via Sidekick."]
        for lbl in labels or []:
            if lbl.strip():
                args.extend(["--label", lbl.strip()])
        out = self._run_gh(args).strip()
        return {"ok": True, "repo": clean_repo, "title": clean_title, "url": out.splitlines()[-1].strip() if out else ""}

    # 7 & 8. List & inspect pull requests (with capped diff for AI review)
    def list_prs(self, repo: str, *, state: str = "open", limit: int = 15) -> list[GitHubPullRequest]:
        clean_repo = self.validate_repo(repo)
        eff_state = state if state in {"open", "closed", "merged", "all"} else "open"
        lim = max(1, min(50, int(limit)))
        data = self._run_gh_json(
            [
                "pr",
                "list",
                "--repo",
                clean_repo,
                "--state",
                eff_state,
                "--limit",
                str(lim),
                "--json",
                "number,title,state,isDraft,author,headRefName,baseRefName,updatedAt,url,additions,deletions,changedFiles",
            ]
        )
        prs: list[GitHubPullRequest] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            auth = item.get("author")
            prs.append(
                GitHubPullRequest(
                    number=int(item.get("number") or 0),
                    title=str(item.get("title") or ""),
                    state=str(item.get("state") or "OPEN"),
                    is_draft=bool(item.get("isDraft", False)),
                    author=str(auth.get("login") or "") if isinstance(auth, dict) else str(auth or ""),
                    head_branch=str(item.get("headRefName") or ""),
                    base_branch=str(item.get("baseRefName") or ""),
                    additions=int(item.get("additions") or 0),
                    deletions=int(item.get("deletions") or 0),
                    changed_files=int(item.get("changedFiles") or 0),
                    updated_at=str(item.get("updatedAt") or ""),
                    url=str(item.get("url") or ""),
                    repo=clean_repo,
                )
            )
        return prs

    def view_pr(self, repo: str, number: int, *, include_diff: bool = True) -> GitHubPRDetail:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        if num <= 0:
            raise GitHubServiceError("Pull request number must be a positive integer.")
        item = self._run_gh_json(
            [
                "pr",
                "view",
                str(num),
                "--repo",
                clean_repo,
                "--json",
                "number,title,body,state,isDraft,author,headRefName,baseRefName,updatedAt,url,additions,deletions,changedFiles",
            ]
        )
        if not isinstance(item, dict):
            raise GitHubServiceError(f"Pull request #{num} not found in `{clean_repo}`.")

        diff_text = ""
        diff_truncated = False
        if include_diff:
            try:
                raw_diff = self._run_gh(["pr", "diff", str(num), "--repo", clean_repo])
                raw_bytes = raw_diff.encode("utf-8", errors="replace")
                diff_truncated = len(raw_bytes) > MAX_PR_DIFF_BYTES
                diff_text = raw_bytes[:MAX_PR_DIFF_BYTES].decode("utf-8", errors="replace")
            except GitHubServiceError:
                diff_text = ""

        auth = item.get("author")
        return GitHubPRDetail(
            number=int(item.get("number") or num),
            title=str(item.get("title") or ""),
            body=str(item.get("body") or "")[:5000],
            state=str(item.get("state") or "OPEN"),
            is_draft=bool(item.get("isDraft", False)),
            author=str(auth.get("login") or "") if isinstance(auth, dict) else str(auth or ""),
            head_branch=str(item.get("headRefName") or ""),
            base_branch=str(item.get("baseRefName") or ""),
            additions=int(item.get("additions") or 0),
            deletions=int(item.get("deletions") or 0),
            changed_files=int(item.get("changedFiles") or 0),
            updated_at=str(item.get("updatedAt") or ""),
            url=str(item.get("url") or ""),
            repo=clean_repo,
            diff_text=diff_text,
            diff_truncated=diff_truncated,
        )

    # 9. Create pull request (ONLY call after explicit Tier 1 user confirmation)
    def create_pr(
        self,
        repo: str,
        *,
        title: str,
        body: str = "",
        head: str = "",
        base: str = "",
        draft: bool = False,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        clean_title = title.strip()
        if not clean_title:
            raise GitHubServiceError("Pull request title cannot be empty.")
        args = ["pr", "create", "--repo", clean_repo, "--title", clean_title, "--body", body.strip() or "Created via Sidekick."]
        if head.strip():
            args.extend(["--head", self.validate_ref(head)])
        if base.strip():
            args.extend(["--base", self.validate_ref(base)])
        if draft:
            args.append("--draft")
        out = self._run_gh(args, cwd=cwd).strip()
        return {"ok": True, "repo": clean_repo, "title": clean_title, "url": out.splitlines()[-1].strip() if out else ""}

    # 10. View commits & branches
    def list_commits(self, repo: str, *, branch: str = "", limit: int = 12) -> list[GitHubCommit]:
        clean_repo = self.validate_repo(repo)
        clean_branch = self.validate_ref(branch)
        lim = max(1, min(30, int(limit)))
        endpoint = f"repos/{clean_repo}/commits?per_page={lim}"
        if clean_branch:
            endpoint += f"&sha={quote(clean_branch, safe='')}"
        data = self._run_gh_json(["api", endpoint])
        commits: list[GitHubCommit] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            sha = str(item.get("sha") or "")
            c_obj = item.get("commit") or {}
            a_obj = c_obj.get("author") or {}
            gh_author = item.get("author") or {}
            msg = str(c_obj.get("message") or "").splitlines()[0].strip() if c_obj.get("message") else ""
            commits.append(
                GitHubCommit(
                    sha=sha,
                    short_sha=sha[:7],
                    message=msg,
                    author=str(gh_author.get("login") or a_obj.get("name") or ""),
                    date=str(a_obj.get("date") or ""),
                    url=str(item.get("html_url") or ""),
                )
            )
        return commits

    def list_branches(self, repo: str, *, limit: int = 25) -> list[GitHubBranch]:
        clean_repo = self.validate_repo(repo)
        lim = max(1, min(50, int(limit)))
        data = self._run_gh_json(["api", f"repos/{clean_repo}/branches?per_page={lim}"])
        branches: list[GitHubBranch] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            c_obj = item.get("commit") or {}
            branches.append(
                GitHubBranch(
                    name=str(item.get("name") or ""),
                    protected=bool(item.get("protected", False)),
                    sha=str(c_obj.get("sha") or "")[:7],
                )
            )
        return branches

    # 11 & 12. Local Git status + supervised Push & Pull
    def detect_local_github_repo(self, repo_dir: str) -> str | None:
        """Infer `owner/repo` from local Git `origin` remote URL if available."""
        p = Path(repo_dir)
        if not p.is_dir():
            return None
        rc, out, _err = self._exec(["git", "remote", "get-url", "origin"], cwd=str(p), timeout=5.0)
        if rc != 0 or not out.strip():
            return None
        m = _GITHUB_REMOTE_URL_RE.search(out.strip())
        return m.group(1) if m else None

    def get_local_git_status(self, repo_dir: str) -> dict[str, Any]:
        """Collect local Git root, branch, tracking status, remote URL, and inferred GitHub repo."""
        p = Path(repo_dir)
        if not p.is_dir():
            raise GitHubServiceError(f"Directory not found: `{repo_dir}`.")

        rc_r, root_out, err_r = self._exec(["git", "rev-parse", "--show-toplevel"], cwd=str(p), timeout=5.0)
        if rc_r != 0:
            raise GitHubServiceError(f"Not a Git repository: `{repo_dir}` ({self._sanitize(err_r.strip())}).")

        rc_b, br_out, _ = self._exec(["git", "branch", "--show-current"], cwd=str(p), timeout=5.0)
        rc_s, st_out, _ = self._exec(["git", "status", "--short", "--branch"], cwd=str(p), timeout=5.0)
        rc_u, url_out, _ = self._exec(["git", "remote", "get-url", "origin"], cwd=str(p), timeout=5.0)
        remote_url = url_out.strip() if rc_u == 0 else ""
        inferred = None
        if remote_url:
            m = _GITHUB_REMOTE_URL_RE.search(remote_url)
            inferred = m.group(1) if m else None

        return {
            "repo_root": root_out.strip(),
            "branch": br_out.strip() if rc_b == 0 and br_out.strip() else "HEAD",
            "status_lines": st_out.strip().splitlines() if rc_s == 0 else [],
            "remote_url": self._sanitize(remote_url),
            "github_repo": inferred,
        }

    def git_pull(self, repo_dir: str, *, remote: str = "origin", branch: str = "") -> str:
        """Pull remote updates safely (ONLY call after explicit Tier 1 confirmation & PolicyEngine check)."""
        clean_remote = self.validate_remote(remote)
        args = ["git", "pull", clean_remote]
        if branch.strip():
            args.append(self.validate_ref(branch))
        rc, out, err = self._exec(args, cwd=repo_dir, timeout=30.0)
        combined = self._sanitize(f"{out}\n{err}".strip())
        if rc != 0:
            raise GitHubServiceError(combined or f"`git pull` failed (exit {rc}).")
        return combined or "Already up to date."

    def git_push(self, repo_dir: str, *, remote: str = "origin", branch: str = "") -> str:
        """Push commits safely without force flags (ONLY call after Tier 1 confirmation & PolicyEngine check)."""
        clean_remote = self.validate_remote(remote)
        args = ["git", "push", "-u", clean_remote]
        if branch.strip():
            args.append(self.validate_ref(branch))
        rc, out, err = self._exec(args, cwd=repo_dir, timeout=45.0)
        combined = self._sanitize(f"{out}\n{err}".strip())
        if rc != 0:
            raise GitHubServiceError(combined or f"`git push` failed (exit {rc}).")
        return combined or "Push completed cleanly."

    # 13. Search GitHub issues & discussions
    def search_issues_and_discussions(
        self, query: str, *, repo: str = "", limit: int = 15
    ) -> list[GitHubSearchHit]:
        clean_q = query.strip()
        if not clean_q:
            raise GitHubServiceError("Specify a query to search GitHub issues and discussions.")
        lim = max(1, min(30, int(limit)))
        clean_repo = self.validate_repo(repo) if repo.strip() else ""

        args = [
            "search",
            "issues",
            clean_q,
            "--limit",
            str(lim),
            "--json",
            "number,title,state,author,repository,updatedAt,url,isPullRequest",
        ]
        if clean_repo:
            args.extend(["--repo", clean_repo])
        issue_data = self._run_gh_json(args)

        hits: list[GitHubSearchHit] = []
        for item in issue_data if isinstance(issue_data, list) else []:
            if not isinstance(item, dict):
                continue
            auth = item.get("author")
            r_obj = item.get("repository")
            hits.append(
                GitHubSearchHit(
                    kind="pr" if item.get("isPullRequest") else "issue",
                    repo=str(r_obj.get("nameWithOwner") or clean_repo) if isinstance(r_obj, dict) else clean_repo,
                    number=int(item.get("number") or 0),
                    title=str(item.get("title") or ""),
                    state=str(item.get("state") or ""),
                    author=str(auth.get("login") or "") if isinstance(auth, dict) else str(auth or ""),
                    updated_at=str(item.get("updatedAt") or ""),
                    url=str(item.get("url") or ""),
                )
            )

        # Best-effort GitHub Discussions search via GraphQL API
        disc_hits: list[GitHubSearchHit] = []
        disc_limit = min(5, max(2, lim // 3))
        disc_query = f"repo:{clean_repo} {clean_q}" if clean_repo else clean_q
        gql = (
            "query($q: String!, $n: Int!) { "
            "search(query: $q, type: DISCUSSION, first: $n) { "
            "nodes { ... on Discussion { number title url updatedAt author { login } repository { nameWithOwner } } } "
            "} }"
        )
        try:
            gql_res = self._run_gh_json(
                [
                    "api",
                    "graphql",
                    "-f",
                    f"query={gql}",
                    "-f",
                    f"q={disc_query}",
                    "-F",
                    f"n={disc_limit}",
                ]
            )
            nodes = (((gql_res or {}).get("data") or {}).get("search") or {}).get("nodes") or []
            for node in nodes:
                if not isinstance(node, dict) or not node.get("title"):
                    continue
                auth = node.get("author") or {}
                r_obj = node.get("repository") or {}
                disc_hits.append(
                    GitHubSearchHit(
                        kind="discussion",
                        repo=str(r_obj.get("nameWithOwner") or clean_repo),
                        number=int(node.get("number") or 0),
                        title=str(node.get("title") or ""),
                        state="DISCUSSION",
                        author=str(auth.get("login") or "") if isinstance(auth, dict) else "",
                        updated_at=str(node.get("updatedAt") or ""),
                        url=str(node.get("url") or ""),
                    )
                )
        except GitHubServiceError:
            pass

        if disc_hits:
            issue_cap = max(0, lim - len(disc_hits))
            return (hits[:issue_cap] + disc_hits)[:lim]
        return hits[:lim]

    # 14. Repository activity bundle & sidebar dashboard snapshot
    def get_repo_activity(self, repo: str) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        commits = self.list_commits(clean_repo, limit=8)
        issues = self.list_issues(clean_repo, state="all", limit=6)
        prs = self.list_prs(clean_repo, state="all", limit=6)
        branches = self.list_branches(clean_repo, limit=10)
        return {
            "repo": clean_repo,
            "commits": commits,
            "issues": issues,
            "prs": prs,
            "branches": branches,
        }

    def get_dashboard_snapshot(self, *, selected_repo: str = "", repo_limit: int = 12) -> dict[str, Any]:
        """Collect sanitized account status, repository list, and issues/PRs for the active repo."""
        status = self.get_status()
        if not status.authenticated:
            return {
                "status": status.model_dump(),
                "repos": [],
                "active_repo": "",
                "issues": [],
                "prs": [],
            }
        repos = self.list_repos(limit=repo_limit)
        active = ""
        if selected_repo.strip():
            try:
                active = self.validate_repo(selected_repo)
            except GitHubServiceError:
                active = ""
        if not active and repos:
            active = repos[0].full_name

        issues: list[GitHubIssue] = []
        prs: list[GitHubPullRequest] = []
        if active:
            try:
                issues = self.list_issues(active, state="open", limit=10)
            except GitHubServiceError:
                issues = []
            try:
                prs = self.list_prs(active, state="open", limit=10)
            except GitHubServiceError:
                prs = []

        return {
            "status": status.model_dump(),
            "repos": [r.model_dump() for r in repos],
            "active_repo": active,
            "issues": [i.model_dump() for i in issues],
            "prs": [p.model_dump() for p in prs],
        }

    # 15. One-Click Direct Folder -> GitHub Publisher (with automatic secret & junk .gitignore protection)
    def inspect_folder_for_publish(self, folder_dir: str) -> dict[str, Any]:
        """Pre-flight scan of any local directory before publishing to GitHub."""
        p = Path(folder_dir)
        if not p.exists() or not p.is_dir():
            raise GitHubServiceError(f"Folder not found: `{folder_dir}`.")

        is_git_repo = (p / ".git").exists()
        current_branch = "main"
        existing_remote = ""
        existing_github_repo = None
        if is_git_repo:
            rc_b, out_b, _ = self._exec(["git", "branch", "--show-current"], cwd=str(p), timeout=5.0)
            if rc_b == 0 and out_b.strip():
                current_branch = out_b.strip()
            rc_u, out_u, _ = self._exec(["git", "remote", "get-url", "origin"], cwd=str(p), timeout=5.0)
            if rc_u == 0 and out_u.strip():
                existing_remote = self._sanitize(out_u.strip())
                m = _GITHUB_REMOTE_URL_RE.search(out_u.strip())
                existing_github_repo = m.group(1) if m else None

        publishable_files = 0
        sensitive_files: list[str] = []
        excluded_dirs: list[str] = []
        large_files: list[str] = []

        def _walk(cur: Path, depth: int) -> None:
            nonlocal publishable_files
            if depth > 4:
                return
            try:
                entries = list(cur.iterdir())
            except OSError:
                return
            for entry in entries:
                if entry.is_symlink():
                    continue
                rel = str(entry.relative_to(p)).replace("\\", "/")
                if entry.is_dir():
                    if entry.name.lower() in _JUNK_DIR_NAMES:
                        if entry.name != ".git" and len(excluded_dirs) < 12:
                            excluded_dirs.append(rel + "/")
                        continue
                    _walk(entry, depth + 1)
                elif entry.is_file():
                    if self._is_sensitive_filename(entry.name):
                        if len(sensitive_files) < 12:
                            sensitive_files.append(rel)
                        continue
                    publishable_files += 1
                    try:
                        sz = entry.stat().st_size
                        if sz > MAX_SINGLE_FILE_WARN_BYTES and len(large_files) < 8:
                            large_files.append(f"{rel} ({sz / (1024 * 1024):.1f} MB)")
                    except OSError:
                        pass

        _walk(p, 0)
        suggested_name = self.sanitize_repo_name(p.name or "sidekick-project")
        return {
            "folder": str(p),
            "suggested_repo_name": suggested_name,
            "is_git_repo": is_git_repo,
            "current_branch": current_branch,
            "existing_remote": existing_remote,
            "existing_github_repo": existing_github_repo,
            "publishable_files": publishable_files,
            "sensitive_files": sensitive_files,
            "excluded_dirs": excluded_dirs,
            "large_files": large_files,
        }

    @staticmethod
    def ensure_safe_gitignore(folder_dir: str) -> list[str]:
        """Create or safely append secret/junk patterns to `.gitignore` without overwriting user rules."""
        gi_path = Path(folder_dir) / ".gitignore"
        existing_text = ""
        existing_lines: set[str] = set()
        if gi_path.is_file():
            try:
                existing_text = gi_path.read_text(encoding="utf-8", errors="replace")
                existing_lines = {ln.strip() for ln in existing_text.splitlines() if ln.strip()}
            except OSError:
                existing_text = ""
                existing_lines = set()

        missing = [pat for pat in SAFE_GITIGNORE_ENTRIES if pat not in existing_lines]
        if not missing:
            return []

        block = "# Added by Sidekick GitHub Publisher (secret & build artifact protection)\n" + "\n".join(missing) + "\n"
        new_content = (existing_text.rstrip("\n") + "\n\n" + block) if existing_text.strip() else block
        gi_path.write_text(new_content, encoding="utf-8")
        return missing

    def _git_commit_args(self, folder_dir: str, message: str) -> list[str]:
        """Build `git commit` command with automatic fallback identity if user.name/email aren't configured."""
        rc_n, out_n, _ = self._exec(["git", "config", "user.name"], cwd=folder_dir, timeout=5.0)
        rc_e, out_e, _ = self._exec(["git", "config", "user.email"], cwd=folder_dir, timeout=5.0)
        prefix: list[str] = ["git"]
        if rc_n != 0 or not out_n.strip() or rc_e != 0 or not out_e.strip():
            acct = "SidekickUser"
            try:
                st = self.get_status()
                if st.account:
                    acct = st.account
            except GitHubServiceError:
                pass
            if rc_n != 0 or not out_n.strip():
                prefix.extend(["-c", f"user.name={acct}"])
            if rc_e != 0 or not out_e.strip():
                prefix.extend(["-c", f"user.email={acct}@users.noreply.github.com"])
        return [*prefix, "commit", "-m", message.strip() or "Update via Sidekick"]

    def publish_folder_to_github(
        self,
        folder_dir: str,
        *,
        repo_name: str = "",
        private: bool = True,
        description: str = "",
        commit_message: str = "Initial commit via Sidekick",
        branch: str = "main",
    ) -> dict[str, Any]:
        """Publish ANY local folder directly to GitHub (init + safe .gitignore + commit + create/push)."""
        p = Path(folder_dir)
        if not p.exists() or not p.is_dir():
            raise GitHubServiceError(f"Folder not found: `{folder_dir}`.")

        clean_branch = self.validate_ref(branch or "main")
        clean_repo_name = self.sanitize_repo_name(repo_name or p.name)
        added_ignores = self.ensure_safe_gitignore(str(p))

        # 1. Initialize Git repo if needed
        initialized = False
        if not (p / ".git").exists():
            rc_i, _out_i, err_i = self._exec(["git", "init", "-b", clean_branch], cwd=str(p), timeout=15.0)
            if rc_i != 0:
                rc_i2, _o2, err_i2 = self._exec(["git", "init"], cwd=str(p), timeout=15.0)
                if rc_i2 != 0:
                    raise GitHubServiceError(self._sanitize(err_i2 or err_i) or "Failed to run `git init`.")
                self._exec(["git", "checkout", "-B", clean_branch], cwd=str(p), timeout=10.0)
            initialized = True

        # Detect active branch name
        rc_br, out_br, _ = self._exec(["git", "branch", "--show-current"], cwd=str(p), timeout=5.0)
        active_branch = out_br.strip() if rc_br == 0 and out_br.strip() else clean_branch

        # 2. Ensure at least one file exists when committing to a brand-new unborn repo
        rc_head, _, _ = self._exec(["git", "rev-parse", "--verify", "HEAD"], cwd=str(p), timeout=5.0)
        has_commits = rc_head == 0
        rc_st0, out_st0, _ = self._exec(["git", "status", "--porcelain"], cwd=str(p), timeout=10.0)
        if not has_commits and not (out_st0 or "").strip():
            readme = p / "README.md"
            if not readme.exists():
                readme.write_text(f"# {clean_repo_name}\n\nPublished directly from Sidekick.\n", encoding="utf-8")

        # 3. Stage all non-ignored files & commit if dirty
        rc_add, _out_add, err_add = self._exec(["git", "add", "-A"], cwd=str(p), timeout=20.0)
        if rc_add != 0:
            raise GitHubServiceError(self._sanitize(err_add) or "`git add -A` failed.")

        rc_st1, out_st1, _ = self._exec(["git", "status", "--porcelain"], cwd=str(p), timeout=10.0)
        committed = False
        if (out_st1 or "").strip():
            commit_cmd = self._git_commit_args(str(p), commit_message)
            rc_c, out_c, err_c = self._exec(commit_cmd, cwd=str(p), timeout=25.0)
            if rc_c != 0:
                raise GitHubServiceError(self._sanitize(f"{out_c}\n{err_c}".strip()) or "`git commit` failed.")
            committed = True

        # 4. Push to existing `origin` OR create new GitHub repository & push immediately
        rc_rem, out_rem, _ = self._exec(["git", "remote", "get-url", "origin"], cwd=str(p), timeout=5.0)
        if rc_rem == 0 and out_rem.strip():
            push_out = self.git_push(str(p), remote="origin", branch=active_branch)
            remote_url = self._sanitize(out_rem.strip())
            return {
                "ok": True,
                "mode": "pushed_existing",
                "folder": str(p),
                "repo_name": clean_repo_name,
                "repo_url": remote_url,
                "branch": active_branch,
                "initialized_git": initialized,
                "committed": committed,
                "gitignore_added": len(added_ignores),
                "output": push_out,
            }

        vis_flag = "--private" if private else "--public"
        gh_args = [
            "repo",
            "create",
            clean_repo_name,
            vis_flag,
            "--source=.",
            "--remote=origin",
            "--push",
        ]
        if description.strip():
            gh_args.extend(["--description", description.strip()[:250]])
        out_create = self._run_gh(gh_args, cwd=str(p), timeout=60.0).strip()
        repo_url = ""
        for ln in reversed(out_create.splitlines()):
            if "github.com/" in ln:
                m_url = re.search(r"https://github\.com/\S+", ln)
                if m_url:
                    repo_url = m_url.group(0).rstrip(".,)")
                    break
        if not repo_url:
            rc_u2, out_u2, _ = self._exec(["git", "remote", "get-url", "origin"], cwd=str(p), timeout=5.0)
            if rc_u2 == 0 and out_u2.strip():
                repo_url = self._sanitize(out_u2.strip())
        return {
            "ok": True,
            "mode": "created_and_pushed",
            "folder": str(p),
            "repo_name": clean_repo_name,
            "visibility": "private" if private else "public",
            "repo_url": repo_url,
            "branch": active_branch,
            "initialized_git": initialized,
            "committed": committed,
            "gitignore_added": len(added_ignores),
            "output": self._sanitize(out_create),
        }

    # 16. Full Repository Lifecycle (create, clone, fork)
    def create_repo(
        self,
        name: str,
        *,
        private: bool = True,
        description: str = "",
        add_readme: bool = False,
    ) -> dict[str, Any]:
        """Create a new GitHub repository (ONLY call after Tier 1 confirmation)."""
        clean_name = self.sanitize_repo_name(name)
        args = ["repo", "create", clean_name, "--private" if private else "--public"]
        if description.strip():
            args.extend(["--description", description.strip()[:250]])
        if add_readme:
            args.append("--add-readme")
        out = self._run_gh(args, timeout=30.0).strip()
        url = out.splitlines()[-1].strip() if out else ""
        return {
            "ok": True,
            "repo_name": clean_name,
            "visibility": "private" if private else "public",
            "url": self._sanitize(url),
        }

    def clone_repo(self, repo: str, dest_dir: str) -> dict[str, Any]:
        """Clone a GitHub repository into a target directory (ONLY call after Tier 1 confirmation)."""
        clean_repo = self.validate_repo(repo)
        dest = Path(dest_dir)
        if dest.exists():
            if dest.is_file():
                raise GitHubServiceError(f"Destination exists as a file: `{dest}`.")
            try:
                if any(dest.iterdir()):
                    raise GitHubServiceError(
                        f"Destination folder `{dest}` is not empty. Choose an empty or new folder path."
                    )
            except OSError as exc:
                raise GitHubServiceError(f"Cannot access `{dest}`: {exc}") from exc
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)

        out = self._run_gh(["repo", "clone", clean_repo, str(dest)], timeout=60.0).strip()
        return {"ok": True, "repo": clean_repo, "dest_dir": str(dest), "output": self._sanitize(out)}

    def fork_repo(self, repo: str) -> dict[str, Any]:
        """Fork a GitHub repository to the authenticated account (ONLY call after Tier 1 confirmation)."""
        clean_repo = self.validate_repo(repo)
        out = self._run_gh(["repo", "fork", clean_repo, "--clone=false"], timeout=30.0).strip()
        return {"ok": True, "repo": clean_repo, "output": self._sanitize(out)}

    # 17. Local Git Commit (+ optional Push) & Branch Checkout/Create
    def commit_and_push(
        self,
        repo_dir: str,
        *,
        message: str,
        push: bool = False,
        remote: str = "origin",
        branch: str = "",
    ) -> dict[str, Any]:
        """Stage all non-ignored changes, commit, and optionally push (ONLY after Tier 1 confirmation)."""
        clean_msg = message.strip()
        if not clean_msg:
            raise GitHubServiceError("Commit message cannot be empty.")
        info = self.get_local_git_status(repo_dir)
        root = info["repo_root"]
        self.ensure_safe_gitignore(root)

        rc_add, _oa, err_a = self._exec(["git", "add", "-A"], cwd=root, timeout=20.0)
        if rc_add != 0:
            raise GitHubServiceError(self._sanitize(err_a) or "`git add -A` failed.")

        rc_st, out_st, _ = self._exec(["git", "status", "--porcelain"], cwd=root, timeout=10.0)
        committed = False
        commit_out = "Nothing new to commit."
        if (out_st or "").strip():
            cmd = self._git_commit_args(root, clean_msg)
            rc_c, out_c, err_c = self._exec(cmd, cwd=root, timeout=25.0)
            if rc_c != 0:
                raise GitHubServiceError(self._sanitize(f"{out_c}\n{err_c}".strip()) or "`git commit` failed.")
            committed = True
            commit_out = self._sanitize(out_c.strip())

        push_out = ""
        if push:
            eff_branch = branch.strip() or str(info["branch"])
            push_out = self.git_push(root, remote=remote, branch=eff_branch)

        return {
            "ok": True,
            "repo_root": root,
            "branch": branch.strip() or str(info["branch"]),
            "committed": committed,
            "commit_output": commit_out,
            "pushed": push,
            "push_output": push_out,
        }

    def switch_branch(self, repo_dir: str, branch: str, *, create: bool = False) -> dict[str, Any]:
        """Create or switch local Git branch (ONLY after Tier 1 confirmation)."""
        clean_br = self.validate_ref(branch)
        if not clean_br:
            raise GitHubServiceError("Specify a branch name.")
        info = self.get_local_git_status(repo_dir)
        root = info["repo_root"]
        args = ["git", "checkout", "-b", clean_br] if create else ["git", "checkout", clean_br]
        rc, out, err = self._exec(args, cwd=root, timeout=15.0)
        combined = self._sanitize(f"{out}\n{err}".strip())
        if rc != 0:
            raise GitHubServiceError(combined or f"Failed to switch to branch `{clean_br}`.")
        return {"ok": True, "repo_root": root, "branch": clean_br, "created": create, "output": combined}

    # 18. Full Issue & PR Mutations (Comment, Close/Reopen, Approve, Merge)
    def comment_issue(self, repo: str, number: int, body: str) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        if num <= 0 or not body.strip():
            raise GitHubServiceError("Provide a positive issue number and non-empty comment.")
        out = self._run_gh(["issue", "comment", str(num), "--repo", clean_repo, "--body", body.strip()]).strip()
        return {"ok": True, "repo": clean_repo, "number": num, "url": self._sanitize(out.splitlines()[-1] if out else "")}

    def set_issue_state(self, repo: str, number: int, state: str) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        action = state.strip().lower()
        if num <= 0 or action not in {"close", "reopen"}:
            raise GitHubServiceError("Issue action must be `close` or `reopen` with a positive issue number.")
        out = self._run_gh(["issue", action, str(num), "--repo", clean_repo]).strip()
        return {"ok": True, "repo": clean_repo, "number": num, "action": action, "output": self._sanitize(out)}

    def comment_pr(self, repo: str, number: int, body: str) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        if num <= 0 or not body.strip():
            raise GitHubServiceError("Provide a positive PR number and non-empty comment.")
        out = self._run_gh(["pr", "comment", str(num), "--repo", clean_repo, "--body", body.strip()]).strip()
        return {"ok": True, "repo": clean_repo, "number": num, "url": self._sanitize(out.splitlines()[-1] if out else "")}

    def merge_pr(
        self, repo: str, number: int, *, method: str = "squash", delete_branch: bool = False
    ) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        if num <= 0:
            raise GitHubServiceError("Pull request number must be positive.")
        eff_method = method.strip().lower() if method.strip().lower() in {"squash", "merge", "rebase"} else "squash"
        args = ["pr", "merge", str(num), "--repo", clean_repo, f"--{eff_method}"]
        if delete_branch:
            args.append("--delete-branch")
        out = self._run_gh(args, timeout=30.0).strip()
        return {"ok": True, "repo": clean_repo, "number": num, "method": eff_method, "output": self._sanitize(out)}

    def review_pr_action(self, repo: str, number: int, *, action: str = "approve", body: str = "") -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        num = int(number)
        eff = action.strip().lower()
        if num <= 0 or eff not in {"approve", "close"}:
            raise GitHubServiceError("PR action must be `approve` or `close`.")
        if eff == "approve":
            args = ["pr", "review", str(num), "--repo", clean_repo, "--approve"]
            if body.strip():
                args.extend(["--body", body.strip()])
        else:
            args = ["pr", "close", str(num), "--repo", clean_repo]
        out = self._run_gh(args, timeout=20.0).strip()
        return {"ok": True, "repo": clean_repo, "number": num, "action": eff, "output": self._sanitize(out)}

    # 19. GitHub Actions Workflow Runs, Releases & Gists
    def list_workflow_runs(self, repo: str, *, limit: int = 10) -> list[GitHubWorkflowRun]:
        clean_repo = self.validate_repo(repo)
        lim = max(1, min(30, int(limit)))
        data = self._run_gh_json(
            [
                "run",
                "list",
                "--repo",
                clean_repo,
                "--limit",
                str(lim),
                "--json",
                "databaseId,displayTitle,workflowName,status,conclusion,headBranch,createdAt,url",
            ]
        )
        runs: list[GitHubWorkflowRun] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            runs.append(
                GitHubWorkflowRun(
                    run_id=int(item.get("databaseId") or 0),
                    workflow_name=str(item.get("workflowName") or ""),
                    title=str(item.get("displayTitle") or ""),
                    status=str(item.get("status") or ""),
                    conclusion=str(item.get("conclusion") or ""),
                    branch=str(item.get("headBranch") or ""),
                    created_at=str(item.get("createdAt") or ""),
                    url=str(item.get("url") or ""),
                )
            )
        return runs

    def list_releases(self, repo: str, *, limit: int = 10) -> list[GitHubRelease]:
        clean_repo = self.validate_repo(repo)
        lim = max(1, min(30, int(limit)))
        data = self._run_gh_json(
            [
                "release",
                "list",
                "--repo",
                clean_repo,
                "--limit",
                str(lim),
                "--json",
                "tagName,name,isDraft,isPrerelease,publishedAt",
            ]
        )
        releases: list[GitHubRelease] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            releases.append(
                GitHubRelease(
                    tag=str(item.get("tagName") or ""),
                    name=str(item.get("name") or ""),
                    is_draft=bool(item.get("isDraft", False)),
                    is_prerelease=bool(item.get("isPrerelease", False)),
                    published_at=str(item.get("publishedAt") or ""),
                )
            )
        return releases

    def create_release(
        self,
        repo: str,
        *,
        tag: str,
        title: str = "",
        notes: str = "",
        draft: bool = False,
    ) -> dict[str, Any]:
        clean_repo = self.validate_repo(repo)
        clean_tag = self.validate_tag(tag)
        args = ["release", "create", clean_tag, "--repo", clean_repo]
        if title.strip():
            args.extend(["--title", title.strip()])
        if notes.strip():
            args.extend(["--notes", notes.strip()])
        else:
            args.append("--generate-notes")
        if draft:
            args.append("--draft")
        out = self._run_gh(args, timeout=30.0).strip()
        return {
            "ok": True,
            "repo": clean_repo,
            "tag": clean_tag,
            "url": self._sanitize(out.splitlines()[-1].strip() if out else ""),
        }

    def list_gists(self, *, limit: int = 10) -> list[GitHubGist]:
        lim = max(1, min(30, int(limit)))
        raw = self._run_gh(["gist", "list", "--limit", str(lim)]).strip()
        gists: list[GitHubGist] = []
        for ln in raw.splitlines():
            cols = [c.strip() for c in ln.split("\t")]
            if not cols or not cols[0]:
                continue
            gists.append(
                GitHubGist(
                    gist_id=cols[0],
                    description=cols[1] if len(cols) > 1 else "",
                    files_info=cols[2] if len(cols) > 2 else "",
                    visibility=cols[3] if len(cols) > 3 else "",
                    updated_at=cols[4] if len(cols) > 4 else "",
                )
            )
        return gists

    def create_gist(self, file_path: str, *, public: bool = False, description: str = "") -> dict[str, Any]:
        p = Path(file_path)
        if not p.is_file():
            raise GitHubServiceError(f"File not found: `{file_path}`.")
        if self._is_sensitive_filename(p.name):
            raise GitHubServiceError(f"Refusing to publish sensitive file `{p.name}` as a GitHub Gist.")
        args = ["gist", "create", str(p)]
        if public:
            args.append("--public")
        if description.strip():
            args.extend(["--desc", description.strip()[:200]])
        out = self._run_gh(args, timeout=25.0).strip()
        return {
            "ok": True,
            "file": str(p),
            "public": public,
            "url": self._sanitize(out.splitlines()[-1].strip() if out else ""),
        }
