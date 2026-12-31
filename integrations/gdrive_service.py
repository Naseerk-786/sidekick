"""Official Google Drive API v3 & Desktop OAuth 2.0 service (read, edit, upload, organize, share)."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from integrations.gmail_service import (
    DEFAULT_GMAIL_CREDENTIALS_PATH,
    TokenVault,
    WindowsCredentialVault,
)
from security.redactor import SecretRedactor

GDRIVE_FULL_SCOPE = "https://www.googleapis.com/auth/drive"
GDRIVE_ALLOWED_SCOPES: frozenset[str] = frozenset(
    {
        GDRIVE_FULL_SCOPE,
        "https://www.googleapis.com/auth/drive.file",
        "https://www.googleapis.com/auth/drive.readonly",
    }
)
GDRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
GDRIVE_DOC_MIME = "application/vnd.google-apps.document"
GDRIVE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
GDRIVE_SLIDES_MIME = "application/vnd.google-apps.presentation"

_GOOGLE_EXPORT_MAP: dict[str, tuple[str, str]] = {
    GDRIVE_DOC_MIME: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".docx",
    ),
    GDRIVE_SHEET_MIME: (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xlsx",
    ),
    GDRIVE_SLIDES_MIME: (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".pptx",
    ),
    "application/vnd.google-apps.drawing": ("image/png", ".png"),
}

_GOOGLE_TEXT_EXPORT_MAP: dict[str, str] = {
    GDRIVE_DOC_MIME: "text/plain",
    GDRIVE_SHEET_MIME: "text/csv",
    GDRIVE_SLIDES_MIME: "text/plain",
}

_VALID_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,160}$")


class GDriveServiceError(RuntimeError):
    """Base error raised for Google Drive OAuth or API operations."""


class GDriveCredentialsError(GDriveServiceError):
    """Raised when Desktop OAuth credentials JSON is missing or invalid."""


class GDriveNotConnectedError(GDriveServiceError):
    """Raised when Google Drive API calls are attempted before OAuth authorization."""


class GDriveConnectionStatus(BaseModel):
    """Sanitized status view of Google Drive OAuth readiness (never includes secrets/tokens)."""

    connected: bool = False
    credentials_present: bool = False
    credentials_path: str = ""
    scope: str = GDRIVE_FULL_SCOPE
    has_refresh_token: bool = False
    token_expired: bool = False
    user_email: str = ""
    display_name: str = ""


class GDriveFileItem(BaseModel):
    """Metadata representation of a Google Drive file or folder."""

    file_id: str
    name: str
    mime_type: str = "application/octet-stream"
    is_folder: bool = False
    size_bytes: int | None = None
    modified_time: str = ""
    parents: list[str] = Field(default_factory=list)
    web_view_link: str = ""
    shared: bool = False
    owners: list[str] = Field(default_factory=list)


class GDrivePermissionItem(BaseModel):
    """Sanitized permission entry for a Google Drive file/folder."""

    permission_id: str
    role: str = "reader"
    perm_type: str = "user"
    email: str = ""
    display_name: str = ""


class GDriveService:
    """Secure Google Drive API v3 & Desktop OAuth manager backed by Windows Credential Manager."""

    def __init__(
        self,
        *,
        credentials_path: str = DEFAULT_GMAIL_CREDENTIALS_PATH,
        fallback_credentials_dir: str | None = None,
        scopes: list[str] | tuple[str, ...] = (GDRIVE_FULL_SCOPE,),
        keyring_service: str = "Sidekick.GDrive",
        keyring_account: str = "oauth_token_drive",
        download_dir: str = "D:\\Sidekick Downloads\\Drive",
        token_vault: TokenVault | None = None,
        oauth_flow_runner: Callable[[Path, list[str]], Any] | None = None,
        credentials_refresher: Callable[[Any], None] | None = None,
        service_builder: Callable[[Any], Any] | None = None,
    ) -> None:
        self._credentials_path_raw = credentials_path
        self._fallback_credentials_dir_raw = (fallback_credentials_dir or "").strip() or None
        clean_scopes = [str(s).strip() for s in scopes if str(s).strip()]
        if not clean_scopes or any(s not in GDRIVE_ALLOWED_SCOPES for s in clean_scopes):
            raise GDriveServiceError("Invalid Google Drive OAuth scope requested.")
        self._scopes = clean_scopes
        self._keyring_service = keyring_service
        self._keyring_account = keyring_account
        self._download_dir_raw = download_dir
        self._vault: TokenVault = token_vault or WindowsCredentialVault()
        self._oauth_flow_runner = oauth_flow_runner
        self._credentials_refresher = credentials_refresher
        self._service_builder = service_builder
        self._redactor = SecretRedactor(redact_pii=False)

    @property
    def scopes(self) -> list[str]:
        return list(self._scopes)

    @property
    def default_download_dir(self) -> Path:
        return Path(os.path.expandvars(self._download_dir_raw)).expanduser()

    def resolve_credentials_path(self) -> Path:
        """Expand primary credentials path, falling back to credentials/client_secret*.json."""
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
            raise GDriveCredentialsError(
                f"Google OAuth credentials file not found at `{creds_path}`.\n"
                "Place your Google Cloud Desktop App JSON at `%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json`."
            )
        try:
            data = json.loads(creds_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GDriveCredentialsError(f"Could not parse OAuth JSON at `{creds_path}`: {exc}") from exc

        if not isinstance(data, dict) or "installed" not in data or not isinstance(data["installed"], dict):
            raise GDriveCredentialsError(
                "OAuth credentials JSON must contain an `installed` Desktop App client block."
            )
        block = data["installed"]
        client_id = str(block.get("client_id") or "").strip()
        client_secret = str(block.get("client_secret") or "").strip()
        token_uri = str(block.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
        if not client_id or not client_secret:
            raise GDriveCredentialsError("OAuth `installed` block is missing client_id or client_secret.")
        return creds_path, {
            "client_id": client_id,
            "client_secret": client_secret,
            "token_uri": token_uri,
        }

    def _load_stored_token_record(self) -> dict[str, Any] | None:
        try:
            raw = self._vault.load(self._keyring_service, self._keyring_account)
        except Exception as exc:
            raise GDriveServiceError(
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
            raise GDriveServiceError(
                f"Failed to store Google Drive token in Windows Credential Manager: {self._sanitize_text(str(exc))}"
            ) from exc

    def has_stored_token(self) -> bool:
        try:
            rec = self._load_stored_token_record()
            return bool(rec and (rec.get("refresh_token") or rec.get("token")))
        except Exception:
            return False

    def get_status(self) -> GDriveConnectionStatus:
        """Return sanitized Google Drive OAuth status without making network calls."""
        creds_path = self.resolve_credentials_path()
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

        return GDriveConnectionStatus(
            connected=connected,
            credentials_present=creds_path.is_file(),
            credentials_path=str(creds_path),
            scope=", ".join(self._scopes),
            has_refresh_token=has_refresh,
            token_expired=expired,
        )

    def connect(self) -> GDriveConnectionStatus:
        """Run Google Desktop OAuth via browser + localhost callback and store token in Windows Credential Manager."""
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
            raise GDriveServiceError("Google Drive OAuth finished without returning a valid token.")

        if not getattr(creds, "refresh_token", None):
            existing = self._load_stored_token_record()
            if existing and existing.get("refresh_token"):
                creds.refresh_token = existing["refresh_token"]

        try:
            self._save_creds_to_vault(creds)
        except Exception as exc:
            raise GDriveServiceError(
                self._sanitize_text(str(exc), client_meta["client_secret"], client_meta["client_id"])
            ) from exc

        status = self.get_status()
        if not status.has_refresh_token:
            raise GDriveServiceError(
                "Authorized session has no refresh_token. Revoke Sidekick in Google Account permissions and reconnect."
            )
        return status

    def disconnect(self) -> bool:
        """Remove stored Google Drive tokens from Windows Credential Manager."""
        try:
            return self._vault.delete(self._keyring_service, self._keyring_account)
        except Exception as exc:
            raise GDriveServiceError(
                f"Failed to remove Google Drive token: {self._sanitize_text(str(exc))}"
            ) from exc

    def _get_valid_credentials(self) -> tuple[Any, bool]:
        rec = self._load_stored_token_record()
        if not rec or (not rec.get("refresh_token") and not rec.get("token")):
            raise GDriveNotConnectedError(
                "Google Drive is not connected yet. Click **Connect Drive** or run `/drive connect` to authorize."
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
            is_expired = bool(
                exp_dt is not None
                and (exp_dt.replace(tzinfo=timezone.utc) if exp_dt.tzinfo is None else exp_dt)
                <= datetime.now(timezone.utc)
            )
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
                    raise GDriveServiceError(
                        f"Google Drive token refresh failed ({safe_err}). Run `/drive connect` to re-authorize."
                    ) from exc
            else:
                raise GDriveNotConnectedError(
                    "Stored Google Drive session expired and has no refresh token. Run `/drive connect` again."
                )

        return creds, refreshed

    def _build_drive_client(self, creds: Any) -> Any:
        if self._service_builder is not None:
            return self._service_builder(creds)
        from googleapiclient.discovery import build

        return build("drive", "v3", credentials=creds, cache_discovery=False)

    @staticmethod
    def _parse_file_item(raw: dict[str, Any]) -> GDriveFileItem:
        mime = str(raw.get("mimeType") or "application/octet-stream")
        raw_sz = raw.get("size")
        size_int: int | None = None
        if raw_sz is not None:
            try:
                size_int = int(raw_sz)
            except (TypeError, ValueError):
                size_int = None
        owners = [
            str(o.get("emailAddress") or o.get("displayName") or "").strip()
            for o in (raw.get("owners") or [])
            if isinstance(o, dict) and (o.get("emailAddress") or o.get("displayName"))
        ]
        return GDriveFileItem(
            file_id=str(raw.get("id") or ""),
            name=str(raw.get("name") or "(Untitled)"),
            mime_type=mime,
            is_folder=(mime == GDRIVE_FOLDER_MIME),
            size_bytes=size_int,
            modified_time=str(raw.get("modifiedTime") or ""),
            parents=[str(p) for p in (raw.get("parents") or [])],
            web_view_link=str(raw.get("webViewLink") or ""),
            shared=bool(raw.get("shared", False)),
            owners=owners,
        )

    def test_connection(self) -> dict[str, Any]:
        """Verify live Google Drive API access via about.get + sample file count."""
        creds, refreshed = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        about = service.about().get(fields="user(displayName,emailAddress),storageQuota(limit,usage)").execute()
        user = about.get("user") or {}
        quota = about.get("storageQuota") or {}
        used_bytes = int(quota.get("usage") or 0)
        limit_bytes = int(quota.get("limit") or 0)
        used_gb = round(used_bytes / (1024 ** 3), 2)
        limit_gb = round(limit_bytes / (1024 ** 3), 2) if limit_bytes else 0.0
        sample = (
            service.files()
            .list(
                pageSize=5,
                q="trashed = false",
                fields="files(id,name,mimeType)",
            )
            .execute()
        )
        return {
            "ok": True,
            "user_email": str(user.get("emailAddress") or ""),
            "display_name": str(user.get("displayName") or ""),
            "used_gb": used_gb,
            "limit_gb": limit_gb,
            "sample_count": len(sample.get("files") or []),
            "token_refreshed": refreshed,
            "scope": ", ".join(self._scopes),
        }

    def list_files(
        self,
        *,
        query: str = "",
        folder_id: str | None = None,
        max_results: int = 15,
    ) -> tuple[list[GDriveFileItem], bool]:
        """List recent files or search Google Drive by name/content."""
        limit = max(1, min(50, int(max_results)))
        creds, refreshed = self._get_valid_credentials()
        service = self._build_drive_client(creds)

        clauses = ["trashed = false"]
        if folder_id and _VALID_FILE_ID_RE.fullmatch(folder_id.strip()):
            clauses.append(f"'{folder_id.strip()}' in parents")
        clean_q = query.strip()
        if clean_q:
            escaped = clean_q.replace("\\", "\\\\").replace("'", "\\'")
            clauses.append(f"(name contains '{escaped}' or fullText contains '{escaped}')")

        resp = (
            service.files()
            .list(
                pageSize=limit,
                q=" and ".join(clauses),
                orderBy="folder,modifiedTime desc",
                fields=(
                    "files(id,name,mimeType,size,modifiedTime,parents,webViewLink,shared,"
                    "owners(displayName,emailAddress))"
                ),
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        items = [self._parse_file_item(r) for r in (resp.get("files") or []) if isinstance(r, dict)]
        return items, refreshed

    def get_file_metadata(self, file_id: str) -> GDriveFileItem:
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        raw = (
            service.files()
            .get(
                fileId=clean_id,
                fields=(
                    "id,name,mimeType,size,modifiedTime,parents,webViewLink,shared,"
                    "owners(displayName,emailAddress)"
                ),
                supportsAllDrives=True,
            )
            .execute()
        )
        return self._parse_file_item(raw)

    def resolve_file_or_folder(
        self,
        name_or_id: str,
        *,
        folders_only: bool = False,
    ) -> GDriveFileItem | None:
        """Resolve a Drive file/folder by exact ID or case-insensitive name match."""
        ref = name_or_id.strip().strip("\"'")
        if not ref:
            return None

        # 1. Likely Drive ID (no spaces, >= 20 chars)
        if _VALID_FILE_ID_RE.fullmatch(ref) and len(ref) >= 18 and "." not in ref:
            try:
                item = self.get_file_metadata(ref)
                if not folders_only or item.is_folder:
                    return item
            except Exception:
                pass

        # 2. Exact or partial name search on Drive
        items, _ = self.list_files(query=ref, max_results=15)
        if folders_only:
            items = [it for it in items if it.is_folder]
        if not items:
            return None
        low_ref = ref.lower()
        for it in items:
            if it.name.lower() == low_ref:
                return it
        return items[0]

    def read_file_text(self, file_id: str, *, max_chars: int = 12000) -> tuple[GDriveFileItem, str, bool]:
        """Read readable text content (supports Google Docs/Sheets/Slides export, text/code, and PDFs)."""
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        creds, refreshed = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        meta_raw = (
            service.files()
            .get(fileId=clean_id, fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared")
            .execute()
        )
        item = self._parse_file_item(meta_raw)
        if item.is_folder:
            children, _ = self.list_files(folder_id=item.file_id, max_results=20)
            listing = "\n".join(
                f"- [{'Folder' if c.is_folder else 'File'}] {c.name} (`{c.file_id}`)"
                for c in children
            ) or "(Empty folder)"
            return item, listing, refreshed

        raw_bytes: bytes
        if item.mime_type in _GOOGLE_TEXT_EXPORT_MAP:
            export_mime = _GOOGLE_TEXT_EXPORT_MAP[item.mime_type]
            raw_bytes = bytes(service.files().export(fileId=clean_id, mimeType=export_mime).execute() or b"")
        elif item.mime_type.startswith("application/vnd.google-apps."):
            raise GDriveServiceError(
                f"Cannot read Google Workspace file `{item.name}` (`{item.mime_type}`) as plain text."
            )
        else:
            raw_bytes = bytes(service.files().get_media(fileId=clean_id).execute() or b"")

        if item.mime_type == "application/pdf" or item.name.lower().endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                pages = [pg.extract_text() or "" for pg in reader.pages[:15]]
                text = "\n\n".join(p.strip() for p in pages if p.strip())
                return item, (text[:max_chars] or "(PDF has no extractable text)"), refreshed
            except Exception:
                pass

        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... (truncated)"
        return item, text, refreshed

    def download_file(self, file_id: str, dest_dir: Path) -> tuple[GDriveFileItem, Path, bool]:
        """Download a Drive file (or export Google Doc/Sheet/Slide) into ``dest_dir``."""
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        creds, refreshed = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        meta_raw = (
            service.files()
            .get(fileId=clean_id, fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared")
            .execute()
        )
        item = self._parse_file_item(meta_raw)
        if item.is_folder:
            raise GDriveServiceError(f"`{item.name}` is a folder; select a file inside it to download.")

        safe_name = re.sub(r'[<>:"/\\|?*]+', "_", item.name).strip() or f"drive_{item.file_id}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        if item.mime_type in _GOOGLE_EXPORT_MAP:
            export_mime, ext = _GOOGLE_EXPORT_MAP[item.mime_type]
            if not safe_name.lower().endswith(ext):
                safe_name = f"{safe_name}{ext}"
            data = bytes(service.files().export(fileId=clean_id, mimeType=export_mime).execute() or b"")
        elif item.mime_type.startswith("application/vnd.google-apps."):
            raise GDriveServiceError(f"Export format unsupported for `{item.mime_type}`.")
        else:
            data = bytes(service.files().get_media(fileId=clean_id).execute() or b"")

        out_path = dest_dir / safe_name
        out_path.write_bytes(data)
        return item, out_path, refreshed

    def create_folder(self, name: str, *, parent_id: str | None = None) -> GDriveFileItem:
        clean_name = name.strip()
        if not clean_name:
            raise GDriveServiceError("Folder name cannot be empty.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        body: dict[str, Any] = {"name": clean_name, "mimeType": GDRIVE_FOLDER_MIME}
        if parent_id:
            body["parents"] = [parent_id]
        created = (
            service.files()
            .create(
                body=body,
                fields="id,name,mimeType,modifiedTime,parents,webViewLink,shared",
            )
            .execute()
        )
        return self._parse_file_item(created)

    def create_or_update_text_file(
        self,
        *,
        name: str,
        content: str = "",
        file_id: str | None = None,
        parent_id: str | None = None,
        as_google_doc: bool = False,
    ) -> GDriveFileItem:
        """Create a new text/code/Google Doc file OR update an existing file's text content."""
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)

        from googleapiclient.http import MediaInMemoryUpload

        mime_guess, _ = mimetypes.guess_type(name)
        src_mime = mime_guess or "text/plain"
        media = MediaInMemoryUpload(content.encode("utf-8"), mimetype=src_mime, resumable=False)

        if file_id:
            clean_id = file_id.strip()
            if not _VALID_FILE_ID_RE.fullmatch(clean_id):
                raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
            updated = (
                service.files()
                .update(
                    fileId=clean_id,
                    media_body=media,
                    fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
                )
                .execute()
            )
            return self._parse_file_item(updated)

        clean_name = name.strip()
        if not clean_name:
            raise GDriveServiceError("File name cannot be empty.")
        body: dict[str, Any] = {"name": clean_name}
        if as_google_doc:
            body["mimeType"] = GDRIVE_DOC_MIME
        if parent_id:
            body["parents"] = [parent_id]
        created = (
            service.files()
            .create(
                body=body,
                media_body=media,
                fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
            )
            .execute()
        )
        return self._parse_file_item(created)

    def upload_file(
        self,
        local_path: Path,
        *,
        parent_id: str | None = None,
        target_name: str | None = None,
    ) -> GDriveFileItem:
        """Upload a local file to Google Drive."""
        if not local_path.is_file():
            raise GDriveServiceError(f"Local file not found: `{local_path}`.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)

        from googleapiclient.http import MediaFileUpload

        mime, _ = mimetypes.guess_type(str(local_path))
        media = MediaFileUpload(str(local_path), mimetype=mime or "application/octet-stream", resumable=True)
        body: dict[str, Any] = {"name": (target_name or local_path.name)}
        if parent_id:
            body["parents"] = [parent_id]
        created = (
            service.files()
            .create(
                body=body,
                media_body=media,
                fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
            )
            .execute()
        )
        return self._parse_file_item(created)

    def rename_file(self, file_id: str, new_name: str) -> GDriveFileItem:
        clean_id = file_id.strip()
        clean_new = new_name.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id) or not clean_new:
            raise GDriveServiceError("Invalid Drive file ID or new name.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        updated = (
            service.files()
            .update(
                fileId=clean_id,
                body={"name": clean_new},
                fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
            )
            .execute()
        )
        return self._parse_file_item(updated)

    def move_file(self, file_id: str, target_folder_id: str) -> GDriveFileItem:
        clean_id = file_id.strip()
        clean_dest = target_folder_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id) or not _VALID_FILE_ID_RE.fullmatch(clean_dest):
            raise GDriveServiceError("Invalid Drive file or destination folder ID.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        cur = service.files().get(fileId=clean_id, fields="parents").execute()
        prev_parents = ",".join(str(p) for p in (cur.get("parents") or []))
        kwargs: dict[str, Any] = {
            "fileId": clean_id,
            "addParents": clean_dest,
            "fields": "id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
        }
        if prev_parents:
            kwargs["removeParents"] = prev_parents
        updated = service.files().update(**kwargs).execute()
        return self._parse_file_item(updated)

    def list_permissions(self, file_id: str) -> list[GDrivePermissionItem]:
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        resp = (
            service.permissions()
            .list(fileId=clean_id, fields="permissions(id,type,role,emailAddress,displayName)")
            .execute()
        )
        out: list[GDrivePermissionItem] = []
        for p in resp.get("permissions") or []:
            if not isinstance(p, dict):
                continue
            out.append(
                GDrivePermissionItem(
                    permission_id=str(p.get("id") or ""),
                    role=str(p.get("role") or "reader"),
                    perm_type=str(p.get("type") or "user"),
                    email=str(p.get("emailAddress") or ""),
                    display_name=str(p.get("displayName") or ""),
                )
            )
        return out

    def share_file(
        self,
        file_id: str,
        *,
        email: str = "",
        role: str = "reader",
        anyone_with_link: bool = False,
    ) -> dict[str, Any]:
        """Share a Drive file/folder with an email address or anyone-with-link."""
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        norm_role = role.strip().lower()
        role_map = {"viewer": "reader", "read": "reader", "reader": "reader", "editor": "writer", "write": "writer", "writer": "writer", "commenter": "commenter"}
        api_role = role_map.get(norm_role, "reader")

        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)

        if anyone_with_link or not email.strip():
            perm_body = {"type": "anyone", "role": api_role}
        else:
            perm_body = {"type": "user", "role": api_role, "emailAddress": email.strip()}

        perm = (
            service.permissions()
            .create(
                fileId=clean_id,
                body=perm_body,
                fields="id,type,role,emailAddress",
                sendNotificationEmail=bool(email.strip() and not anyone_with_link),
            )
            .execute()
        )
        meta = self.get_file_metadata(clean_id)
        return {
            "permission_id": str(perm.get("id") or ""),
            "role": str(perm.get("role") or api_role),
            "type": str(perm.get("type") or perm_body["type"]),
            "email": str(perm.get("emailAddress") or email.strip()),
            "web_view_link": meta.web_view_link,
            "name": meta.name,
            "file_id": meta.file_id,
        }

    def unshare_file(self, file_id: str, email_or_perm_id: str) -> dict[str, Any]:
        """Revoke sharing permission by email address, 'anyone', or permission ID."""
        clean_id = file_id.strip()
        target = email_or_perm_id.strip().lower()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id) or not target:
            raise GDriveServiceError("Invalid file ID or target to unshare.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        perms = self.list_permissions(clean_id)
        matched = None
        for p in perms:
            if p.role == "owner":
                continue
            if (
                p.permission_id.lower() == target
                or (p.email and p.email.lower() == target)
                or (target in {"anyone", "public", "link"} and p.perm_type == "anyone")
            ):
                matched = p
                break
        if matched is None:
            raise GDriveServiceError(f"No matching removable permission `{email_or_perm_id}` on this file.")
        service.permissions().delete(fileId=clean_id, permissionId=matched.permission_id).execute()
        return {
            "removed_permission_id": matched.permission_id,
            "email": matched.email or matched.perm_type,
            "role": matched.role,
        }

    def trash_file(self, file_id: str) -> GDriveFileItem:
        """Move a Drive file or folder to Trash (recoverable)."""
        clean_id = file_id.strip()
        if not _VALID_FILE_ID_RE.fullmatch(clean_id):
            raise GDriveServiceError(f"Invalid Google Drive file ID `{file_id}`.")
        creds, _ = self._get_valid_credentials()
        service = self._build_drive_client(creds)
        updated = (
            service.files()
            .update(
                fileId=clean_id,
                body={"trashed": True},
                fields="id,name,mimeType,size,modifiedTime,parents,webViewLink,shared",
            )
            .execute()
        )
        return self._parse_file_item(updated)
