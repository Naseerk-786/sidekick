"""Official Google Gmail API & Desktop OAuth 2.0 adapter (read-only + Windows Credential Manager)."""

from __future__ import annotations

import base64
import json
import os
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Protocol

from pydantic import BaseModel, Field

from security.redactor import SecretRedactor

GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_READONLY_SCOPES: tuple[str, ...] = (GMAIL_READONLY_SCOPE,)
DEFAULT_GMAIL_CREDENTIALS_PATH = "%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json"

_VALID_MESSAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,128}$")


class GmailServiceError(RuntimeError):
    """Base error raised for Gmail OAuth or API operations."""


class GmailCredentialsError(GmailServiceError):
    """Raised when Desktop OAuth credentials JSON is missing or invalid."""


class GmailNotConnectedError(GmailServiceError):
    """Raised when Gmail API calls are attempted before OAuth authorization."""


class GmailConnectionStatus(BaseModel):
    """Sanitized status view of Gmail OAuth readiness (never includes secrets or tokens)."""

    connected: bool = False
    credentials_present: bool = False
    credentials_path: str = ""
    scope: str = GMAIL_READONLY_SCOPE
    has_refresh_token: bool = False
    token_expired: bool = False
    last_verified_labels: int | None = None
    sample_labels: list[str] = Field(default_factory=list)


class GmailEmailSummary(BaseModel):
    """Read-only Gmail message header summary."""

    message_id: str
    thread_id: str = ""
    sender: str = "(Unknown sender)"
    subject: str = "(No subject)"
    date: str = ""
    snippet: str = ""
    labels: list[str] = Field(default_factory=list)


class GmailEmailDetail(GmailEmailSummary):
    """Read-only Gmail message detail with decoded text body."""

    to: str = ""
    body_text: str = ""


class TokenVault(Protocol):
    """Minimal secret storage protocol backed by Windows Credential Manager (`keyring`)."""

    def load(self, service: str, account: str) -> str | None:
        ...

    def save(self, service: str, account: str, secret_value: str) -> None:
        ...

    def delete(self, service: str, account: str) -> bool:
        ...


class WindowsCredentialVault:
    """Lazy Windows Credential Manager backend via keyring (zero secrets on disk/logs)."""

    def load(self, service: str, account: str) -> str | None:
        import keyring

        return keyring.get_password(service, account)

    def save(self, service: str, account: str, secret_value: str) -> None:
        import keyring

        keyring.set_password(service, account, secret_value)

    def delete(self, service: str, account: str) -> bool:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(service, account)
            return True
        except PasswordDeleteError:
            return False


class _HTMLTextExtractor(HTMLParser):
    """Convert HTML email parts to readable plain text without external HTML parsers."""

    _SKIP_TAGS = {"script", "style", "head"}
    _BLOCK_TAGS = {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_depth += 1
        elif low in self._BLOCK_TAGS and self._skip_depth == 0:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif low in self._BLOCK_TAGS and self._skip_depth == 0:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [ln.rstrip() for ln in raw.splitlines()]
        collapsed = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _decode_b64url(data: str) -> str:
    if not data:
        return ""
    padded = data + ("=" * (-len(data) % 4))
    raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    return raw.decode("utf-8", errors="replace")


def _extract_body_from_payload(payload: dict[str, Any]) -> str:
    """Recursively extract clean plain text (preferred) or stripped HTML from Gmail MIME payload."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    def _walk(node: dict[str, Any]) -> None:
        mime = str(node.get("mimeType") or "").lower()
        body_data = str((node.get("body") or {}).get("data") or "")
        if body_data:
            try:
                decoded = _decode_b64url(body_data)
            except Exception:
                decoded = ""
            if decoded.strip():
                if mime == "text/plain":
                    plain_parts.append(decoded.strip())
                elif mime == "text/html":
                    html_parts.append(decoded)
        for child in node.get("parts") or []:
            if isinstance(child, dict):
                _walk(child)

    _walk(payload)
    if plain_parts:
        return "\n\n".join(plain_parts).strip()
    if html_parts:
        parser = _HTMLTextExtractor()
        parser.feed(html_parts[0])
        return parser.get_text()
    return ""


def _parse_headers(payload: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for item in payload.get("headers") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip().lower()
        val = str(item.get("value") or "").strip()
        if name and name not in headers:
            headers[name] = val
    return headers


class GmailService:
    """Secure read-only Gmail API & Desktop OAuth manager (lazy imports, keyring vault)."""

    def __init__(
        self,
        *,
        credentials_path: str = DEFAULT_GMAIL_CREDENTIALS_PATH,
        fallback_credentials_dir: str | None = None,
        scopes: list[str] | tuple[str, ...] = GMAIL_READONLY_SCOPES,
        keyring_service: str = "Sidekick.Gmail",
        keyring_account: str = "oauth_token_readonly",
        token_vault: TokenVault | None = None,
        oauth_flow_runner: Callable[[Path, list[str]], Any] | None = None,
        credentials_refresher: Callable[[Any], None] | None = None,
        service_builder: Callable[[Any], Any] | None = None,
    ) -> None:
        self._credentials_path_raw = credentials_path
        self._fallback_credentials_dir_raw = (fallback_credentials_dir or "").strip() or None
        clean_scopes = [str(s).strip() for s in scopes if str(s).strip()]
        if not clean_scopes or any(s != GMAIL_READONLY_SCOPE for s in clean_scopes):
            raise GmailServiceError("Only gmail.readonly OAuth scope is permitted.")
        self._scopes = clean_scopes
        self._keyring_service = keyring_service
        self._keyring_account = keyring_account
        self._vault: TokenVault = token_vault or WindowsCredentialVault()
        self._oauth_flow_runner = oauth_flow_runner
        self._credentials_refresher = credentials_refresher
        self._service_builder = service_builder
        self._redactor = SecretRedactor(redact_pii=False)

    @property
    def scopes(self) -> list[str]:
        return list(self._scopes)

    def resolve_credentials_path(self) -> Path:
        """Expand primary credentials path, falling back to credentials/client_secret*.json if configured."""
        primary = Path(os.path.expandvars(self._credentials_path_raw)).expanduser()
        if primary.is_file() or not self._fallback_credentials_dir_raw:
            return primary

        fb_dir = Path(os.path.expandvars(self._fallback_credentials_dir_raw)).expanduser()
        if not fb_dir.is_dir():
            return primary

        exact_fb = fb_dir / "credentials.json"
        if exact_fb.is_file():
            return exact_fb

        candidates = sorted(
            [p for p in fb_dir.glob("client_secret*.json") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
        return primary

    def _sanitize_text(self, text: str, *secret_literals: str) -> str:
        cleaned = self._redactor.redact(text).redacted_text
        for lit in secret_literals:
            if lit and len(lit) >= 6:
                cleaned = cleaned.replace(lit, "[REDACTED:OAUTH_SECRET]")
        return cleaned

    def _read_installed_client_config(self) -> tuple[Path, dict[str, str]]:
        creds_path = self.resolve_credentials_path()
        if not creds_path.is_file():
            raise GmailCredentialsError(
                f"Gmail Desktop OAuth credentials file not found at `{creds_path}`.\n"
                "Place your Google Cloud Desktop App credentials JSON at `%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json`."
            )
        try:
            data = json.loads(creds_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GmailCredentialsError(f"Could not parse OAuth JSON at `{creds_path}`: {exc}") from exc

        if not isinstance(data, dict):
            raise GmailCredentialsError("OAuth credentials JSON root must be a JSON object.")

        if "installed" not in data:
            if "web" in data:
                raise GmailCredentialsError(
                    "OAuth credentials JSON uses `" + "web" + "` client format instead of Desktop (`installed`). "
                    "Create a Desktop App OAuth Client ID in Google Cloud Console and save it as `%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json`."
                )
            raise GmailCredentialsError("OAuth credentials JSON is missing the required `installed` client block.")

        block = data["installed"]
        if not isinstance(block, dict):
            raise GmailCredentialsError("OAuth `installed` block must be a JSON object.")

        client_id = str(block.get("client_id") or "").strip()
        client_secret = str(block.get("client_secret") or "").strip()
        token_uri = str(block.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
        if not client_id or not client_secret:
            raise GmailCredentialsError("OAuth `installed` block is missing client_id or client_secret.")

        return creds_path, {
            "client_id": client_id,
            "client_secret": client_secret,
            "token_uri": token_uri,
        }

    def _load_stored_token_record(self) -> dict[str, Any] | None:
        try:
            raw = self._vault.load(self._keyring_service, self._keyring_account)
        except Exception as exc:
            raise GmailServiceError(
                f"Could not access Windows Credential Manager: {self._sanitize_text(str(exc))}"
            ) from exc
        if not raw or not str(raw).strip():
            return None
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def _save_creds_to_vault(self, creds: Any) -> None:
        expiry_val = getattr(creds, "expiry", None)
        expiry_iso = (
            expiry_val.isoformat()
            if isinstance(expiry_val, datetime)
            else (str(expiry_val) if expiry_val else None)
        )
        # Store only token fields in Windows Credential Manager; client_id/client_secret stay in credentials.json.
        record = {
            "token": str(getattr(creds, "token", "") or ""),
            "refresh_token": str(getattr(creds, "refresh_token", "") or ""),
            "token_uri": str(getattr(creds, "token_uri", "") or "https://oauth2.googleapis.com/token"),
            "scopes": list(getattr(creds, "scopes", None) or self._scopes),
            "expiry": expiry_iso,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._vault.save(
                self._keyring_service,
                self._keyring_account,
                json.dumps(record, ensure_ascii=False),
            )
        except Exception as exc:
            raise GmailServiceError(
                f"Failed to store Gmail token in Windows Credential Manager: {self._sanitize_text(str(exc))}"
            ) from exc

    def has_stored_token(self) -> bool:
        """Return True if a stored Gmail OAuth refresh token exists in Windows Credential Manager."""
        try:
            rec = self._load_stored_token_record()
            return bool(rec and (rec.get("refresh_token") or rec.get("token")))
        except Exception:
            return False

    def get_status(self) -> GmailConnectionStatus:
        """Return sanitized connection readiness without performing network requests."""
        creds_path = self.resolve_credentials_path()
        rec = None
        try:
            rec = self._load_stored_token_record()
        except Exception:
            rec = None
        has_refresh = bool(rec and rec.get("refresh_token"))
        connected = bool(rec and (rec.get("refresh_token") or rec.get("token")))
        expired = False
        if rec and rec.get("expiry"):
            try:
                exp_dt = datetime.fromisoformat(str(rec["expiry"]))
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                expired = exp_dt <= datetime.now(timezone.utc)
            except Exception:
                expired = False

        return GmailConnectionStatus(
            connected=connected,
            credentials_present=creds_path.is_file(),
            credentials_path=str(creds_path),
            scope=", ".join(self._scopes),
            has_refresh_token=has_refresh,
            token_expired=expired,
        )

    def connect(self) -> GmailConnectionStatus:
        """Run Google Desktop OAuth via system browser + localhost callback and save tokens in Windows Credential Manager."""
        creds_path, client_meta = self._read_installed_client_config()

        if self._oauth_flow_runner is not None:
            creds = self._oauth_flow_runner(creds_path, self._scopes)
        else:
            from google_auth_oauthlib.flow import InstalledAppFlow

            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), scopes=self._scopes)
            creds = flow.run_local_server(
                port=0,
                open_browser=True,
                access_type="offline",
                prompt="consent",
            )

        if creds is None or (not getattr(creds, "refresh_token", None) and not getattr(creds, "token", None)):
            raise GmailServiceError("Google OAuth authorization completed without returning a valid token.")

        if not getattr(creds, "refresh_token", None):
            # Preserve an existing refresh token if user re-consented without Google returning a new one
            existing = self._load_stored_token_record()
            if existing and existing.get("refresh_token"):
                creds.refresh_token = existing["refresh_token"]

        try:
            self._save_creds_to_vault(creds)
        except Exception as exc:
            raise GmailServiceError(
                self._sanitize_text(str(exc), client_meta["client_secret"], client_meta["client_id"])
            ) from exc

        status = self.get_status()
        if not status.has_refresh_token:
            raise GmailServiceError(
                "Authorized session received only a short-lived token (no refresh_token). "
                "Revoke Sidekick access in your Google Account permissions and click Connect Gmail again."
            )
        return status

    def disconnect(self) -> bool:
        """Remove stored Gmail OAuth tokens from Windows Credential Manager cleanly."""
        try:
            return self._vault.delete(self._keyring_service, self._keyring_account)
        except Exception as exc:
            raise GmailServiceError(
                f"Failed to remove Gmail token from Windows Credential Manager: {self._sanitize_text(str(exc))}"
            ) from exc

    def _get_valid_credentials(self) -> tuple[Any, bool]:
        """Load stored token + client config and refresh access token automatically when expired."""
        rec = self._load_stored_token_record()
        if not rec or (not rec.get("refresh_token") and not rec.get("token")):
            raise GmailNotConnectedError(
                "Gmail is not connected yet. Click **Connect Gmail** to complete Google browser authorization."
            )

        _creds_path, client_meta = self._read_installed_client_config()

        if self._credentials_refresher is not None:
            from types import SimpleNamespace

            exp_dt = None
            if rec.get("expiry"):
                try:
                    exp_dt = datetime.fromisoformat(str(rec["expiry"]))
                except Exception:
                    exp_dt = None
            is_expired = bool(exp_dt is not None and (exp_dt.replace(tzinfo=timezone.utc) if exp_dt.tzinfo is None else exp_dt) <= datetime.now(timezone.utc))
            creds: Any = SimpleNamespace(
                token=rec.get("token"),
                refresh_token=rec.get("refresh_token"),
                token_uri=client_meta["token_uri"],
                client_id=client_meta["client_id"],
                client_secret=client_meta["client_secret"],
                scopes=list(rec.get("scopes") or self._scopes),
                expiry=exp_dt,
                expired=is_expired,
                valid=bool(rec.get("token") and not is_expired),
            )
        else:
            from google.oauth2.credentials import Credentials

            exp_dt = None
            if rec.get("expiry"):
                try:
                    parsed = datetime.fromisoformat(str(rec["expiry"]))
                    # google-auth Credentials expects naive UTC datetime
                    if parsed.tzinfo is not None:
                        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                    exp_dt = parsed
                except Exception:
                    exp_dt = None

            creds = Credentials(
                token=rec.get("token") or None,
                refresh_token=rec.get("refresh_token") or None,
                token_uri=client_meta["token_uri"],
                client_id=client_meta["client_id"],
                client_secret=client_meta["client_secret"],
                scopes=list(rec.get("scopes") or self._scopes),
                expiry=exp_dt,
            )

        refreshed = False
        if not creds.valid:
            if getattr(creds, "refresh_token", None):
                try:
                    if self._credentials_refresher is not None:
                        self._credentials_refresher(creds)
                    else:
                        from google.auth.transport.requests import Request

                        creds.refresh(Request())
                    self._save_creds_to_vault(creds)
                    refreshed = True
                except Exception as exc:
                    safe_err = self._sanitize_text(
                        str(exc),
                        client_meta["client_secret"],
                        client_meta["client_id"],
                        str(rec.get("refresh_token") or ""),
                        str(rec.get("token") or ""),
                    )
                    raise GmailServiceError(
                        f"Gmail token refresh failed ({safe_err}). Please click **Connect Gmail** to re-authorize."
                    ) from exc
            else:
                raise GmailNotConnectedError(
                    "Stored Gmail session has expired and has no refresh token. Click **Connect Gmail** again."
                )

        return creds, refreshed

    def _build_gmail_client(self, creds: Any) -> Any:
        if self._service_builder is not None:
            return self._service_builder(creds)
        from googleapiclient.discovery import build

        return build("gmail", "v1", credentials=creds, cache_discovery=False)

    def test_connection(self) -> dict[str, Any]:
        """Verify live Gmail API access by refreshing credentials if needed and listing Gmail labels."""
        creds, refreshed = self._get_valid_credentials()
        service = self._build_gmail_client(creds)
        resp = service.users().labels().list(userId="me").execute()
        raw_labels = resp.get("labels") or []
        label_names = [
            str(lbl.get("name") or lbl.get("id") or "").strip()
            for lbl in raw_labels
            if isinstance(lbl, dict) and (lbl.get("name") or lbl.get("id"))
        ]
        return {
            "ok": True,
            "label_count": len(label_names),
            "labels": label_names[:20],
            "token_refreshed": refreshed,
            "scope": ", ".join(self._scopes),
        }

    def list_recent_emails(
        self,
        *,
        max_results: int = 10,
        query: str = "",
    ) -> tuple[list[GmailEmailSummary], bool]:
        """Fetch recent or search-filtered Gmail message metadata (Sender, Subject, Date, Snippet)."""
        limit = max(1, min(25, int(max_results)))
        creds, refreshed = self._get_valid_credentials()
        service = self._build_gmail_client(creds)

        list_kwargs: dict[str, Any] = {"userId": "me", "maxResults": limit}
        if query.strip():
            list_kwargs["q"] = query.strip()

        listing = service.users().messages().list(**list_kwargs).execute()
        stubs = listing.get("messages") or []
        results: list[GmailEmailSummary] = []

        for stub in stubs[:limit]:
            msg_id = str(stub.get("id") or "").strip()
            if not msg_id:
                continue
            detail = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                )
                .execute()
            )
            payload = detail.get("payload") or {}
            hdrs = _parse_headers(payload)
            results.append(
                GmailEmailSummary(
                    message_id=msg_id,
                    thread_id=str(detail.get("threadId") or stub.get("threadId") or ""),
                    sender=hdrs.get("from", "(Unknown sender)"),
                    subject=hdrs.get("subject", "(No subject)"),
                    date=hdrs.get("date", ""),
                    snippet=str(detail.get("snippet") or "").strip(),
                    labels=[str(x) for x in (detail.get("labelIds") or [])],
                )
            )
        return results, refreshed

    def search_emails(self, query: str, *, max_results: int = 10) -> tuple[list[GmailEmailSummary], bool]:
        """Search Gmail emails read-only using Gmail query syntax."""
        return self.list_recent_emails(max_results=max_results, query=query)

    def read_email(self, message_id: str) -> tuple[GmailEmailDetail, bool]:
        """Read full headers and decoded body of a single Gmail message (read-only)."""
        clean_id = message_id.strip()
        if not _VALID_MESSAGE_ID_RE.fullmatch(clean_id):
            raise GmailServiceError(f"Invalid Gmail message ID `{message_id}`.")

        creds, refreshed = self._get_valid_credentials()
        service = self._build_gmail_client(creds)
        raw_msg = service.users().messages().get(userId="me", id=clean_id, format="full").execute()
        payload = raw_msg.get("payload") or {}
        hdrs = _parse_headers(payload)
        body = _extract_body_from_payload(payload)
        if not body:
            body = str(raw_msg.get("snippet") or "").strip()

        detail = GmailEmailDetail(
            message_id=clean_id,
            thread_id=str(raw_msg.get("threadId") or ""),
            sender=hdrs.get("from", "(Unknown sender)"),
            to=hdrs.get("to", ""),
            subject=hdrs.get("subject", "(No subject)"),
            date=hdrs.get("date", ""),
            snippet=str(raw_msg.get("snippet") or "").strip(),
            labels=[str(x) for x in (raw_msg.get("labelIds") or [])],
            body_text=body[:8000],
        )
        return detail, refreshed
