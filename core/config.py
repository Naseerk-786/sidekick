"""Typed Pydantic configuration schema and resilient loader for Sidekick."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from core.contracts import RoutingMode

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


class ConfigValidationError(ValueError):
    """Raised when Sidekick configuration is missing, malformed, or invalid."""


class ExecutablesConfig(BaseModel):
    """Configured launcher commands / paths for supported IDEs and terminals."""

    model_config = ConfigDict(extra="allow")

    antigravity: str = "%LOCALAPPDATA%\\Programs\\Antigravity IDE\\Antigravity IDE.exe"
    vscode: str = "code"
    terminal: str = "wt.exe"

    def as_dict(self) -> dict[str, str]:
        """Return all configured executable mappings as string values."""
        return {k: str(v) for k, v in self.model_dump().items() if isinstance(v, str)}


class HotkeysConfig(BaseModel):
    """Global keyboard shortcut bindings."""

    model_config = ConfigDict(extra="allow")

    toggle_drawer: str = "<ctrl>+<shift>+<space>"
    snap_help: str = "<ctrl>+<shift>+e"
    voice_ptt: str = "<alt>+<space>"

    def as_dict(self) -> dict[str, str]:
        """Return all hotkey bindings as string values."""
        return {k: str(v) for k, v in self.model_dump().items() if isinstance(v, str)}


class UIConfig(BaseModel):
    """Floating shell and drawer layout preferences."""

    drawer_width: int = Field(default=390, ge=280, le=900)
    drawer_height: int = Field(default=560, ge=320, le=1200)
    auto_collapse: bool = True
    auto_hide_after_action: bool = True
    compact_toolbars: bool = False
    show_status_strip: bool = False
    show_bubble_debug_badges: bool = False
    default_mode: RoutingMode = RoutingMode.AUTO
    default_interaction_mode: str = "text"
    ensure_mic_on_launch: bool = True

    @field_validator("default_mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("default_interaction_mode", mode="before")
    @classmethod
    def _normalize_interaction_mode(cls, value: Any) -> str:
        val = str(value or "text").strip().lower()
        return "voice" if val == "voice" else "text"


class SemanticRouterConfig(BaseModel):
    """Part 1 CPU semantic intent scoring and learned phrase settings."""

    enabled: bool = True
    direct_threshold: float = Field(default=0.72, ge=0.35, le=0.98)
    ambiguous_threshold: float = Field(default=0.46, ge=0.20, le=0.90)
    use_ollama_embeddings: bool = False
    ollama_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "nomic-embed-text:latest"
    learned_phrases_path: str = "data/learned_phrases.json"


class Part2OrchestratorConfig(BaseModel):
    """Configuration contract for Part 2 local/online 4-rule ModelRouter."""

    enabled: bool = False
    ollama_url: str = "http://127.0.0.1:11434"
    fast_local_model: str = "qwen3:4b"
    general_local_model: str = "qwen3:4b"
    coder_local_model: str = "qwen2.5-coder:3b"
    vision_local_model: str = "qwen2.5vl:3b"
    cloud_provider: str = "gemini"
    cloud_model: str = "gemini-3.5-flash-lite"
    request_timeout_sec: float = Field(default=30.0, ge=2.0, le=180.0)
    keep_alive: str = "2m"
    auto_start_ollama: bool = True
    ollama_start_timeout_sec: float = Field(default=10.0, ge=2.0, le=30.0)


class Part3VisualConfig(BaseModel):
    """Configuration contract for Part 3 Visual Code Buddy, Watch Mode, and Visual KB."""

    visual_kb_dir: str = "data/visual_kb"
    use_siglip: bool = False
    siglip_model: str = "google/siglip-base-patch16-384"
    watch_interval_sec: float = Field(default=2.5, ge=0.5, le=60.0)
    max_edge_px: int = Field(default=1280, ge=320, le=3840)
    clipboard_poll_interval_sec: float = Field(default=1.5, ge=0.4, le=30.0)
    clipboard_auto_trigger: bool = False


class Part4VoiceAfkConfig(BaseModel):
    """Configuration contract for Part 4 Push-to-Talk Voice, AFK Digest, Webhook, and Discord."""

    whisper_model: str = "tiny.en"
    whisper_compute_type: str = "int8"
    ptt_max_seconds: float = Field(default=12.0, ge=2.0, le=60.0)
    ptt_silence_seconds: float = Field(default=1.6, ge=0.4, le=10.0)
    ptt_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    wake_word_model: str = "hey_sidekick"
    wake_word_model_path: str = ""
    wake_word_phrase: str = "hey sidekick"
    wake_word_threshold: float = Field(default=0.55, ge=0.05, le=0.99)
    voice_reply_enabled: bool = True
    gemini_live_enabled: bool = True
    gemini_live_model: str = "models/gemini-live-1"
    gemini_live_voice: str = "Fola"
    webhook_enabled: bool = True
    webhook_host: str = "127.0.0.1"
    webhook_port: int = Field(default=8765, ge=1024, le=65535)
    notifications_store_path: str = "data/notifications.jsonl"
    discord_enabled: bool = False
    discord_channel_ids: list[int] = Field(default_factory=list)
    idle_poll_interval_sec: float = Field(default=5.0, ge=0.5, le=60.0)


class GmailConfig(BaseModel):
    """Configuration contract for read-only Desktop OAuth Gmail integration."""

    credentials_path: str = "%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json"
    fallback_credentials_dir: str = "%LOCALAPPDATA%\\Sidekick\\credentials"
    scopes: list[str] = Field(
        default_factory=lambda: ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    keyring_service: str = "Sidekick.Gmail"
    keyring_account: str = "oauth_token_readonly"
    max_results_default: int = Field(default=10, ge=1, le=50)

    @field_validator("scopes")
    @classmethod
    def _enforce_readonly_scopes(cls, value: list[str]) -> list[str]:
        allowed = {"https://www.googleapis.com/auth/gmail.readonly"}
        cleaned = [s.strip() for s in value if isinstance(s, str) and s.strip()]
        if not cleaned or any(s not in allowed for s in cleaned):
            raise ValueError("Only https://www.googleapis.com/auth/gmail.readonly scope is permitted.")
        return cleaned


class GDriveConfig(BaseModel):
    """Configuration contract for Desktop OAuth Google Drive integration."""

    credentials_path: str = "%LOCALAPPDATA%\\Sidekick\\secrets\\credentials.json"
    fallback_credentials_dir: str = "%LOCALAPPDATA%\\Sidekick\\credentials"
    scopes: list[str] = Field(
        default_factory=lambda: ["https://www.googleapis.com/auth/drive"]
    )
    keyring_service: str = "Sidekick.GDrive"
    keyring_account: str = "oauth_token_drive"
    download_dir: str = "D:\\Sidekick Downloads\\Drive"
    max_results_default: int = Field(default=15, ge=1, le=50)

    @field_validator("scopes")
    @classmethod
    def _validate_drive_scopes(cls, value: list[str]) -> list[str]:
        allowed = {
            "https://www.googleapis.com/auth/drive",
            "https://www.googleapis.com/auth/drive.file",
            "https://www.googleapis.com/auth/drive.readonly",
        }
        cleaned = [s.strip() for s in value if isinstance(s, str) and s.strip()]
        if not cleaned or any(s not in allowed for s in cleaned):
            raise ValueError("Invalid Google Drive OAuth scope configured.")
        return cleaned


class GitHubConfig(BaseModel):
    """Configuration contract for GitHub CLI (`gh`) integration (zero stored PATs)."""

    gh_executable: str = ""
    default_repo: str = ""
    command_timeout_sec: float = Field(default=20.0, ge=3.0, le=120.0)
    max_results_default: int = Field(default=15, ge=1, le=50)


class FileSystemConfig(BaseModel):
    """Configuration contract for Sidekick's 3-Access-Level File Explorer & File System Agent."""

    enabled: bool = True
    state_path: str = "data/fs_state.json"
    versions_dir: str = "data/fs_versions"
    backups_dir: str = "D:\\Sidekick Backups"
    approved_appdata_exceptions: list[str] = Field(default_factory=list)
    authorized_network_roots: list[str] = Field(default_factory=list)
    extra_blocked_paths: list[str] = Field(default_factory=list)
    allow_dynamic_data_drives: bool = True
    max_search_results: int = Field(default=50, ge=5, le=500)
    low_storage_warn_pct: float = Field(default=10.0, ge=1.0, le=50.0)


class EnabledPluginsConfig(BaseModel):
    """Feature flags controlling pluggable agents, triggers, and future extensions."""

    model_config = ConfigDict(extra="allow")

    agents: dict[str, bool] = Field(
        default_factory=lambda: {
            "workspace": True,
            "git_tools": True,
            "ui_action": True,
            "code_buddy": False,
            "research": False,
            "afk_digest": False,
            "gmail": False,
            "gdrive": False,
            "github": False,
            "filesystem": False,
        }
    )
    triggers: dict[str, bool] = Field(
        default_factory=lambda: {
            "hotkey": True,
            "screen_watch": False,
            "clipboard": False,
            "voice_ptt": False,
            "idle_afk": False,
        }
    )


class SidekickConfig(BaseModel):
    """Root validated schema for Sidekick's config.json."""

    model_config = ConfigDict(extra="ignore")

    app_name: str = "Sidekick"
    version: str = "0.1.0-part1"
    allowed_roots: list[str] = Field(default_factory=lambda: ["D:\\"])
    blocked_write_roots: list[str] = Field(default_factory=list)
    search_roots: list[str] = Field(default_factory=list)
    private_folders: list[str] = Field(default_factory=list)
    executables: ExecutablesConfig = Field(default_factory=ExecutablesConfig)
    hotkeys: HotkeysConfig = Field(default_factory=HotkeysConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    semantic_router: SemanticRouterConfig = Field(default_factory=SemanticRouterConfig)
    part2_orchestrator: Part2OrchestratorConfig = Field(default_factory=Part2OrchestratorConfig)
    part3_visual: Part3VisualConfig = Field(default_factory=Part3VisualConfig)
    part4_voice_afk: Part4VoiceAfkConfig = Field(default_factory=Part4VoiceAfkConfig)
    gmail: GmailConfig = Field(default_factory=GmailConfig)
    gdrive: GDriveConfig = Field(default_factory=GDriveConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    filesystem: FileSystemConfig = Field(default_factory=FileSystemConfig)
    enabled_plugins: EnabledPluginsConfig = Field(default_factory=EnabledPluginsConfig)
    vram_min_free_gb: float = Field(default=2.5, ge=0.5, le=48.0)
    afk_idle_seconds: int = Field(default=300, ge=10, le=86400)
    audit_log_path: str = "logs/actions.jsonl"
    frame_buffer_size: int = Field(default=4, ge=1, le=16)
    max_history_turns: int = Field(default=20, ge=1, le=200)

    @field_validator("allowed_roots")
    @classmethod
    def _validate_allowed_roots(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("allowed_roots must contain at least one non-empty path.")
        return cleaned

    @field_validator("private_folders")
    @classmethod
    def _validate_private_folders(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]

    @field_validator("audit_log_path")
    @classmethod
    def _validate_audit_log_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("audit_log_path must not be empty.")
        return cleaned


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)


def load_config_with_warnings(
    config_path: str | Path | None = None,
) -> tuple[SidekickConfig, list[str]]:
    """Load and validate SidekickConfig, recovering valid fields and defaulting invalid ones."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    warnings: list[str] = []

    if not path.exists():
        warnings.append(f"Config file not found at '{path}'; using SidekickConfig defaults.")
        return SidekickConfig(), warnings

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        warnings.append(f"Unable to read config '{path}': {exc}; using defaults.")
        return SidekickConfig(), warnings

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        warnings.append(f"Malformed JSON in '{path}' ({exc}); using defaults.")
        return SidekickConfig(), warnings

    if not isinstance(data, dict):
        warnings.append(f"Config root in '{path}' must be a JSON object; using defaults.")
        return SidekickConfig(), warnings

    try:
        return SidekickConfig.model_validate(data), warnings
    except ValidationError as exc:
        warnings.append(f"Config validation failed ({_format_validation_error(exc)}); recovering valid fields.")

    # Field-by-field recovery so one bad section does not discard valid settings.
    defaults = SidekickConfig().model_dump()
    recovered: dict[str, Any] = {}
    for field_name, default_val in defaults.items():
        if field_name not in data:
            recovered[field_name] = default_val
            continue
        candidate = {**defaults, field_name: data[field_name]}
        try:
            validated = SidekickConfig.model_validate(candidate)
            recovered[field_name] = getattr(validated, field_name)
        except ValidationError:
            recovered[field_name] = default_val
            warnings.append(f"Reverted invalid config field '{field_name}' to default.")

    return SidekickConfig.model_validate(recovered), warnings


def load_config(
    config_path: str | Path | None = None,
    *,
    fallback_to_defaults: bool = False,
) -> SidekickConfig:
    """Load SidekickConfig strictly by default, or fall back cleanly with defaults."""
    if fallback_to_defaults:
        cfg, _warnings = load_config_with_warnings(config_path)
        return cfg

    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigValidationError(f"Config file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError(f"Unable to read config '{path}': {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Malformed JSON in '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigValidationError(f"Config root in '{path}' must be a JSON object.")

    try:
        return SidekickConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigValidationError(
            f"Invalid configuration in '{path}': {_format_validation_error(exc)}"
        ) from exc
