"""Outbound regex secret, .env literal value, and PII redactor for Cloud API payloads."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.contracts import ModelRequest

_MAX_ENV_BYTES = 64 * 1024
_IGNORED_ENV_LITERALS = {
    "true",
    "false",
    "none",
    "null",
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "debug",
    "info",
    "warning",
    "error",
    "development",
    "production",
    "staging",
    "testing",
    "utf-8",
    "utf8",
}

_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_GOOGLE_API_KEY_RE = re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,})\b")
_GOOGLE_OAUTH_SECRET_RE = re.compile(
    r"(?:ya29\.[0-9A-Za-z\-_]{20,}|1//[0-9A-Za-z\-_]{20,}|GOCSPX-[0-9A-Za-z\-_]{12,})"
)
_API_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9\-_]{16,}\b")
_GITHUB_TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")
_BEARER_RE = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._\-~+/=]{12,}")
_CONN_URI_RE = re.compile(
    r"\b((?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp|https?)://[^:\s/@]+):([^@\s/]+)@"
)
_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"password|passwd|pwd|private[_-]?key)\s*[:=]\s*[\"']?)([^\s\"'`,;]{6,})([\"']?)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s\-]?)?(?:\(\d{3}\)|\d{3})[\s\-]\d{3}[\s\-]\d{4}(?!\w)"
)


class RedactionResult(BaseModel):
    """Sanitized outbound payload summary with zero raw secrets retained."""

    redacted_text: str
    redactions_applied: int = 0
    categories: list[str] = Field(default_factory=list)


class SecretRedactor:
    """Scrubs API keys, tokens, credentials, .env literals, and optional PII before Cloud calls."""

    def __init__(self, *, redact_pii: bool = True) -> None:
        self._redact_pii = redact_pii

    @staticmethod
    def _load_env_literals(folder_path: str | None) -> list[str]:
        if not folder_path:
            return []
        try:
            target = Path(folder_path)
            if not target.exists():
                return []
            base_dir = target.parent if target.is_file() else target
            if not base_dir.is_dir():
                return []
            env_files = [
                p
                for p in base_dir.iterdir()
                if (p.name == ".env" or p.name.startswith(".env.")) and p.is_file()
            ]
        except OSError:
            return []

        values: set[str] = set()
        for env_file in env_files[:6]:
            try:
                if env_file.stat().st_size > _MAX_ENV_BYTES:
                    continue
                content = env_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for raw_line in content.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.lower().startswith("export "):
                    line = line[7:].strip()
                _key, raw_val = line.split("=", 1)
                val = raw_val.strip().strip("\"'")
                if len(val) < 6 or val.lower() in _IGNORED_ENV_LITERALS:
                    continue
                if val.isdigit():
                    continue
                values.add(val)

        # Replace longest secrets first so substrings do not leave partial fragments.
        return sorted(values, key=len, reverse=True)

    @staticmethod
    def _apply_pattern(
        text: str,
        pattern: re.Pattern[str],
        replacement: str,
        category: str,
        categories: set[str],
    ) -> tuple[str, int]:
        def _repl(match: re.Match[str]) -> str:
            # Skip already-redacted placeholders to avoid double counting.
            matched = match.group(0)
            if "[REDACTED:" in matched:
                return matched
            return match.expand(replacement)

        updated, count = pattern.subn(_repl, text)
        if count > 0 and updated != text:
            # Count actual substitutions that changed text (ignoring skipped placeholders).
            real_hits = len(
                [
                    m
                    for m in pattern.finditer(text)
                    if "[REDACTED:" not in m.group(0)
                ]
            )
            if real_hits > 0:
                categories.add(category)
            return updated, real_hits
        return updated, 0

    def redact(self, text: str, *, folder_path: str | None = None) -> RedactionResult:
        """Redact secrets, optional PII, and .env literal values from text."""
        if not text:
            return RedactionResult(redacted_text=text, redactions_applied=0, categories=[])

        current = text
        total = 0
        categories: set[str] = set()

        # 1. Exact literal values loaded from local .env / .env.* files (never logged)
        for literal in self._load_env_literals(folder_path):
            if literal in current:
                occurrences = current.count(literal)
                current = current.replace(literal, "[REDACTED:ENV_VALUE]")
                total += occurrences
                categories.add("ENV_VALUE")

        # 2. Structured cryptographic & cloud secret regex rules
        rules: list[tuple[re.Pattern[str], str, str]] = [
            (_PEM_KEY_RE, "[REDACTED:PRIVATE_KEY]", "PRIVATE_KEY"),
            (_GOOGLE_API_KEY_RE, "[REDACTED:GOOGLE_API_KEY]", "GOOGLE_API_KEY"),
            (_GOOGLE_OAUTH_SECRET_RE, "[REDACTED:GOOGLE_OAUTH_SECRET]", "GOOGLE_OAUTH_SECRET"),
            (_API_KEY_RE, "[REDACTED:API_KEY]", "API_KEY"),
            (_GITHUB_TOKEN_RE, "[REDACTED:GITHUB_TOKEN]", "GITHUB_TOKEN"),
            (_AWS_KEY_RE, "[REDACTED:AWS_ACCESS_KEY]", "AWS_ACCESS_KEY"),
            (_JWT_RE, "[REDACTED:JWT]", "JWT"),
            (_BEARER_RE, r"\1 [REDACTED:BEARER_TOKEN]", "BEARER_TOKEN"),
            (_CONN_URI_RE, r"\1:[REDACTED:DB_PASSWORD]@", "CONNECTION_URI"),
            (_ASSIGNED_SECRET_RE, r"\1[REDACTED:SECRET]\3", "ASSIGNED_SECRET"),
        ]
        if self._redact_pii:
            rules.extend(
                [
                    (_EMAIL_RE, "[REDACTED:EMAIL]", "EMAIL"),
                    (_PHONE_RE, "[REDACTED:PHONE]", "PHONE"),
                ]
            )

        for pattern, repl, cat in rules:
            current, hits = self._apply_pattern(current, pattern, repl, cat, categories)
            total += hits

        return RedactionResult(
            redacted_text=current,
            redactions_applied=total,
            categories=sorted(categories),
        )

    def redact_request(self, request: ModelRequest) -> tuple[ModelRequest, RedactionResult]:
        """Return a scrubbed copy of ModelRequest plus aggregate RedactionResult."""
        total = 0
        categories: set[str] = set()
        folder = request.folder_path

        def _scrub(val: str) -> str:
            nonlocal total
            res = self.redact(val, folder_path=folder)
            total += res.redactions_applied
            categories.update(res.categories)
            return res.redacted_text

        new_prompt = _scrub(request.prompt)
        new_system_hint = _scrub(request.system_hint) if request.system_hint else ""

        new_history: list[dict[str, Any]] = []
        for turn in request.history:
            scrubbed_turn: dict[str, Any] = {}
            for k, v in turn.items():
                if isinstance(v, str):
                    scrubbed_turn[k] = _scrub(v)
                else:
                    scrubbed_turn[k] = v
            new_history.append(scrubbed_turn)

        sanitized_req = request.model_copy(
            update={
                "prompt": new_prompt,
                "system_hint": new_system_hint,
                "history": new_history,
            }
        )
        return sanitized_req, RedactionResult(
            redacted_text=new_prompt,
            redactions_applied=total,
            categories=sorted(categories),
        )
