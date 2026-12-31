"""Composition root for Sidekick Part 1."""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Callable

from pynput import keyboard
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from agents.afk_digest import AFKDigestAgent
from agents.app_discovery import AppCatalog
from agents.code_buddy import CodeBuddyAgent
from agents.coordinator import RuleCoordinator
from agents.filesystem_agent import FileSystemAgent
from agents.gdrive_agent import GDriveAgent
from agents.git_tools import GitToolsAgent
from agents.github_agent import GitHubAgent
from agents.gmail_agent import GmailAgent
from agents.pc_search import PCFileSearch
from agents.research_agent import ResearchAgent
from agents.semantic_intent_router import (
    LearnedPhraseStore,
    OllamaCPUEmbedder,
    SemanticIntentRouter,
)
from agents.task_planner import TaskPlanner
from agents.ui_action_agent import UIActionAgent
from agents.workspace_agent import WorkspaceAgent
from core.config import (
    DEFAULT_CONFIG_PATH,
    HotkeysConfig,
    SidekickConfig,
    load_config as load_typed_config,
    load_config_with_warnings,
)
from core.contracts import AgentEvent
from core.event_bus import EventBus, make_frame_enricher
from core.ports import BaseEmbeddingProvider, BaseModelRouter, BaseTrigger
from core.registry import PluginRegistry
from filesystem.fs_core import FileSystemCore
from filesystem.fs_docs_media import FileDocsMediaService
from filesystem.fs_monitor import FileMonitorService
from filesystem.fs_search_org import FileSearchOrganizer
from filesystem.fs_state import FileSystemState
from integrations.gdrive_service import GDriveService
from integrations.github_service import GitHubCLIService
from integrations.gmail_service import GmailService
from memory.visual_kb import VisualKnowledgeBase
from orchestrator.model_router import ModelRouter
from orchestrator.providers import (
    GeminiCloudProvider,
    OllamaProvider,
    OpenAICompatibleCloudProvider,
)
from orchestrator.vram_monitor import VRAMMonitor
from security.audit_log import AuditLogger
from security.fs_policy import FileAccessPolicy
from security.policy_engine import PolicyEngine
from security.redactor import SecretRedactor
from ui.sidebar import SidekickShell, get_foreground_hwnd
from watchers.clipboard_watcher import ClipboardSnipWatcher
from watchers.discord_listener import DiscordBotTrigger
from watchers.idle_watcher import IdleAFKWatcher
from watchers.ipynb_reader import IpynbReader
from watchers.mic_guard import MicAccessManager
from watchers.notification_server import NotificationWebhookServer
from watchers.screen_watcher import ScreenWatcher
from watchers.voice_ptt import VoicePTTWatcher
from watchers.wake_word import WakeWordWatcher

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


class HotkeySignalBridge(QObject):
    """Bridges background hotkey/EventBus threads safely to the Qt main thread."""

    toggle_drawer = Signal(object)
    snap_help = Signal(object)
    voice_ptt = Signal(object)
    clipboard_snip = Signal(object)
    watch_snap = Signal(object)
    afk_returned = Signal(object)
    notification_badge = Signal(int)
    voice_event = Signal(object)
    wake_detected = Signal(object)
    task_progress = Signal(object)


class HotkeyTrigger(BaseTrigger):
    """Global Windows hotkey listener implementing BaseTrigger."""

    trigger_id = "hotkey"

    def __init__(
        self,
        hotkeys: dict[str, str] | HotkeysConfig,
        bridge: HotkeySignalBridge | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self._hotkeys = hotkeys.as_dict() if hasattr(hotkeys, "as_dict") else dict(hotkeys)
        self._bridge = bridge
        self._event_bus = event_bus
        self._listener: keyboard.GlobalHotKeys | None = None
        self._active_combos: dict[str, str] = {}
        self._start_error: str | None = None

    @property
    def active_combos(self) -> dict[str, str]:
        return dict(self._active_combos)

    @property
    def start_error(self) -> str | None:
        return self._start_error

    def _emit_bridge_fallback(self, action_name: str, target_hwnd: int | None) -> None:
        if self._bridge is None:
            return
        if action_name == "toggle_drawer":
            self._bridge.toggle_drawer.emit(target_hwnd)
        elif action_name == "snap_help":
            self._bridge.snap_help.emit(target_hwnd)
        elif action_name == "voice_ptt":
            self._bridge.voice_ptt.emit(target_hwnd)

    def _make_callback(self, action_name: str, combo: str) -> Callable[[], None]:
        def _on_triggered() -> None:
            target_hwnd = get_foreground_hwnd()
            metadata: dict[str, object] = {"hotkey_combo": combo}
            if target_hwnd is not None:
                metadata["target_hwnd"] = target_hwnd
            event = AgentEvent(
                trigger="hotkey",
                text=action_name,
                target_hwnd=target_hwnd,
                metadata=metadata,
            )
            if self._event_bus is not None:
                self._event_bus.publish(event)
            else:
                self._emit_bridge_fallback(action_name, target_hwnd)

        return _on_triggered

    def _build_mapping(self, include_voice: bool = True) -> dict[str, Callable[[], None]]:
        mapping: dict[str, Callable[[], None]] = {}
        self._active_combos = {}
        action_keys = ["toggle_drawer", "snap_help"]
        if include_voice:
            action_keys.append("voice_ptt")
        for action_name in action_keys:
            combo = (self._hotkeys.get(action_name) or "").strip()
            if not combo:
                continue
            try:
                keyboard.HotKey.parse(combo)
            except Exception as exc:
                logger.warning("Skipping invalid hotkey '%s' (%s): %s", action_name, combo, exc)
                continue
            mapping[combo] = self._make_callback(action_name, combo)
            self._active_combos[action_name] = combo
        return mapping

    def start(self) -> None:
        if self._listener is not None:
            return
        self._start_error = None
        mapping = self._build_mapping(include_voice=True)
        if not mapping:
            return

        try:
            listener = keyboard.GlobalHotKeys(mapping)
            listener.start()
            self._listener = listener
            return
        except Exception as exc:
            logger.warning("GlobalHotKeys failed with all combos (%s); retrying without voice_ptt.", exc)
            self._start_error = str(exc)

        fallback_mapping = self._build_mapping(include_voice=False)
        if not fallback_mapping:
            self._active_combos = {}
            return
        try:
            listener = keyboard.GlobalHotKeys(fallback_mapping)
            listener.start()
            self._listener = listener
            self._start_error = None
        except Exception as exc:
            logger.warning("GlobalHotKeys unavailable in this session: %s", exc)
            self._active_combos = {}
            self._listener = None
            self._start_error = str(exc)

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
            self._active_combos = {}


def load_config(
    config_path: Path | None = None,
    *,
    fallback_to_defaults: bool = False,
) -> SidekickConfig:
    """Load and validate Sidekick configuration via Pydantic schema."""
    return load_typed_config(config_path, fallback_to_defaults=fallback_to_defaults)


def _coerce_config(config: SidekickConfig | dict) -> SidekickConfig:
    if isinstance(config, SidekickConfig):
        return config
    return SidekickConfig.model_validate(config)


def build_application(
    config: SidekickConfig | dict,
    event_bus: EventBus | None = None,
    app_catalog: AppCatalog | None = None,
    model_router: BaseModelRouter | None = None,
) -> tuple[PluginRegistry, RuleCoordinator, PolicyEngine, AuditLogger]:
    """Assemble core, security, and Part 1 agents without UI dependencies."""
    cfg = _coerce_config(config)
    allowed_roots = cfg.allowed_roots
    private_folders = cfg.private_folders
    audit_cfg = Path(cfg.audit_log_path)
    audit_path = audit_cfg if audit_cfg.is_absolute() else (BASE_DIR / audit_cfg)

    pc_search = PCFileSearch(
        search_roots=cfg.search_roots or allowed_roots,
        include_dynamic_drives=bool(cfg.filesystem.allow_dynamic_data_drives),
    )

    # Expand PolicyEngine read_roots with all authorized non-system user folders & non-C drives
    # discovered by PCFileSearch (never C:\ root, Windows, Program Files, or AppData).
    expanded_read_roots = list(cfg.search_roots or [])
    if cfg.filesystem.allow_dynamic_data_drives:
        seen_rr = {str(Path(os.path.expandvars(r)).resolve(strict=False)).lower() for r in expanded_read_roots if r.strip()}
        for root_p in pc_search.resolved_roots():
            rk = str(root_p).lower()
            if rk not in seen_rr:
                seen_rr.add(rk)
                expanded_read_roots.append(str(root_p))

    policy = PolicyEngine(
        allowed_roots=allowed_roots,
        private_folders=private_folders,
        read_roots=expanded_read_roots,
        blocked_write_roots=cfg.blocked_write_roots,
    )
    audit = AuditLogger(audit_path)
    registry = PluginRegistry(cfg.enabled_plugins)

    bus = event_bus or EventBus(frame_buffer_size=cfg.frame_buffer_size)
    bus.add_middleware(make_frame_enricher(bus.frame_buffer))

    default_root = allowed_roots[0]

    executables = cfg.executables.as_dict()
    catalog = app_catalog or AppCatalog(executables=executables)

    sem_cfg = cfg.semantic_router
    phrases_raw = Path(sem_cfg.learned_phrases_path)
    phrases_path = phrases_raw if phrases_raw.is_absolute() else (BASE_DIR / phrases_raw)
    ext_embedder: BaseEmbeddingProvider | None = (
        OllamaCPUEmbedder(model=sem_cfg.embedding_model, ollama_url=sem_cfg.ollama_url)
        if sem_cfg.enabled and sem_cfg.use_ollama_embeddings
        else None
    )
    semantic_router = SemanticIntentRouter(
        embedder=ext_embedder,
        phrase_store=LearnedPhraseStore(phrases_path),
        direct_threshold=sem_cfg.direct_threshold,
        ambiguous_threshold=sem_cfg.ambiguous_threshold,
    )

    ws_kwargs: dict[str, object] = {"default_root": default_root}
    try:
        ws_sig = inspect.signature(WorkspaceAgent.__init__)
        if "app_catalog" in ws_sig.parameters:
            ws_kwargs["app_catalog"] = catalog
        if "pc_search" in ws_sig.parameters:
            ws_kwargs["pc_search"] = pc_search
    except (TypeError, ValueError):
        pass

    registry.register_agent(WorkspaceAgent(policy, audit, executables, **ws_kwargs))  # type: ignore[arg-type]
    registry.register_agent(GitToolsAgent(policy, audit, default_repo=default_root))
    registry.register_agent(UIActionAgent(policy, audit))

    if model_router is None and cfg.part2_orchestrator.enabled:
        p2 = cfg.part2_orchestrator
        local_provider = OllamaProvider(
            base_url=p2.ollama_url,
            default_model=p2.general_local_model,
            timeout_sec=p2.request_timeout_sec,
            keep_alive=p2.keep_alive,
            auto_start=p2.auto_start_ollama,
            auto_start_timeout_sec=p2.ollama_start_timeout_sec,
        )
        registry.register_provider(local_provider)

        cloud_provider = (
            OpenAICompatibleCloudProvider(
                model=p2.cloud_model,
                timeout_sec=p2.request_timeout_sec,
            )
            if p2.cloud_provider.strip().lower() in {"openai", "openai_compatible"}
            else GeminiCloudProvider(
                model=p2.cloud_model,
                timeout_sec=p2.request_timeout_sec,
            )
        )
        registry.register_provider(cloud_provider)

        model_router = ModelRouter(
            local_provider=local_provider,
            cloud_provider=cloud_provider,
            policy=policy,
            redactor=SecretRedactor(),
            vram_monitor=VRAMMonitor(),
            audit=audit,
            vram_min_free_gb=cfg.vram_min_free_gb,
            task_models={
                "routing": p2.fast_local_model,
                "chat": p2.general_local_model,
                "git_summary": p2.fast_local_model,
                "digest": p2.fast_local_model,
                "code": p2.coder_local_model,
                "vision": p2.vision_local_model,
            },
        )

    # Part 3 Visual Code Buddy, .ipynb Reader, Clipboard Snip Watcher & Embedded LanceDB Visual KB
    p3 = cfg.part3_visual
    kb_raw = Path(p3.visual_kb_dir)
    kb_dir = kb_raw if kb_raw.is_absolute() else (BASE_DIR / kb_raw)
    visual_kb = VisualKnowledgeBase(
        kb_dir,
        use_siglip=p3.use_siglip,
        siglip_model=p3.siglip_model,
    )
    registry.register_memory_store("visual_kb", visual_kb)

    screen_watcher = ScreenWatcher(
        event_bus=bus,
        capture_dir=kb_dir / "captures",
        max_edge_px=p3.max_edge_px,
        watch_interval_sec=p3.watch_interval_sec,
    )
    ipynb_reader = IpynbReader(policy=policy)
    clipboard_watcher = ClipboardSnipWatcher(
        event_bus=bus,
        snip_dir=kb_dir / "snips",
        poll_interval_sec=p3.clipboard_poll_interval_sec,
        auto_poll=p3.clipboard_auto_trigger,
    )
    registry.register_agent(
        CodeBuddyAgent(
            policy,
            audit,
            screen_watcher=screen_watcher,
            ipynb_reader=ipynb_reader,
            visual_kb=visual_kb,
            clipboard_watcher=clipboard_watcher,
            model_router=model_router,
            default_root=default_root,
        )
    )
    registry.register_agent(
        ResearchAgent(
            audit,
            screen_watcher=screen_watcher,
            visual_kb=visual_kb,
            model_router=model_router,
        )
    )
    registry.register_trigger(screen_watcher)
    registry.register_trigger(clipboard_watcher)

    # Part 4 Push-to-Talk Voice (CPU faster-whisper), AFK Idle Detector, FastAPI Webhook & Discord Intake
    p4 = cfg.part4_voice_afk
    notif_raw = Path(p4.notifications_store_path)
    notif_path = notif_raw if notif_raw.is_absolute() else (BASE_DIR / notif_raw)
    afk_agent = AFKDigestAgent(
        audit,
        store_path=notif_path,
        model_router=model_router,
        default_root=default_root,
    )
    afk_registered = registry.register_agent(afk_agent)

    mic_manager = MicAccessManager()
    cloud_stt_fn = None
    cloud_stt_model_name = "gemini-3.5-flash-lite-stt"
    if model_router is not None:
        cp = getattr(model_router, "cloud_provider", None)
        if cp is not None and callable(getattr(cp, "is_configured", None)) and cp.is_configured():
            transcribe_fn = getattr(cp, "transcribe_audio", None)
            if callable(transcribe_fn):
                cloud_stt_fn = transcribe_fn
                cloud_stt_model_name = f"{getattr(cp, 'model_name', 'gemini')}-stt"

    voice_ptt = VoicePTTWatcher(
        event_bus=bus,
        model_name=p4.whisper_model,
        compute_type=p4.whisper_compute_type,
        sample_rate=p4.ptt_sample_rate,
        max_seconds=p4.ptt_max_seconds,
        silence_seconds=p4.ptt_silence_seconds,
        mic_manager=mic_manager,
        cloud_stt_fn=cloud_stt_fn,
        cloud_stt_model_name=cloud_stt_model_name,
    )
    voice_ptt.set_routing_mode(cfg.ui.default_mode)
    registry.register_trigger(voice_ptt)
    wake_word = WakeWordWatcher(
        event_bus=bus,
        voice_ptt=voice_ptt,
        model_name=p4.wake_word_model,
        model_path=p4.wake_word_model_path,
        wake_phrase=p4.wake_word_phrase,
        threshold=p4.wake_word_threshold,
        sample_rate=p4.ptt_sample_rate,
        mic_manager=mic_manager,
        foreground_provider=get_foreground_hwnd,
    )
    registry.register_trigger(wake_word)

    idle_watcher = IdleAFKWatcher(
        event_bus=bus,
        afk_threshold_sec=cfg.afk_idle_seconds,
        poll_interval_sec=p4.idle_poll_interval_sec,
    )
    registry.register_trigger(idle_watcher)

    if afk_registered and p4.webhook_enabled:
        webhook_server = NotificationWebhookServer(
            afk_agent,
            event_bus=bus,
            host=p4.webhook_host,
            port=p4.webhook_port,
        )
        registry.register_trigger(webhook_server)

    if afk_registered and p4.discord_enabled:
        discord_trigger = DiscordBotTrigger(
            afk_agent,
            event_bus=bus,
            channel_ids=p4.discord_channel_ids,
            attachments_dir=kb_dir / "discord_snips",
            enabled=p4.discord_enabled,
        )
        registry.register_trigger(discord_trigger)

    # Read-only Gmail Desktop OAuth + Windows Credential Manager Integration
    gm = cfg.gmail
    gmail_service = GmailService(
        credentials_path=gm.credentials_path,
        fallback_credentials_dir=gm.fallback_credentials_dir,
        scopes=gm.scopes,
        keyring_service=gm.keyring_service,
        keyring_account=gm.keyring_account,
    )
    registry.register_agent(
        GmailAgent(
            audit,
            gmail_service=gmail_service,
            model_router=model_router,
            max_results_default=gm.max_results_default,
        )
    )

    # Google Drive Desktop OAuth (Read, Edit, Upload, Organize, Share) + Windows Credential Manager
    gd = cfg.gdrive
    gdrive_service = GDriveService(
        credentials_path=gd.credentials_path,
        fallback_credentials_dir=gd.fallback_credentials_dir,
        scopes=gd.scopes,
        keyring_service=gd.keyring_service,
        keyring_account=gd.keyring_account,
        download_dir=gd.download_dir,
    )
    registry.register_agent(
        GDriveAgent(
            policy,
            audit,
            gdrive_service=gdrive_service,
            model_router=model_router,
            pc_search=pc_search,
            max_results_default=gd.max_results_default,
        )
    )

    # GitHub CLI (`gh`) Integration (reuses authenticated `gh` session; HITL approval for external writes)
    gh_cfg = cfg.github
    gh_service = GitHubCLIService(
        gh_executable=gh_cfg.gh_executable,
        timeout_sec=gh_cfg.command_timeout_sec,
    )
    registry.register_agent(
        GitHubAgent(
            policy,
            audit,
            github_service=gh_service,
            model_router=model_router,
            default_root=default_root,
            default_repo=gh_cfg.default_repo,
            max_results_default=gh_cfg.max_results_default,
        )
    )

    # 3-Access-Level File Explorer & File System Agent
    fs_cfg = cfg.filesystem
    fs_policy = FileAccessPolicy(
        allowed_roots=allowed_roots,
        private_folders=private_folders,
        approved_appdata_exceptions=fs_cfg.approved_appdata_exceptions,
        authorized_network_roots=fs_cfg.authorized_network_roots,
        extra_blocked_paths=fs_cfg.extra_blocked_paths,
        allow_dynamic_data_drives=fs_cfg.allow_dynamic_data_drives,
    )
    fs_state_p = Path(fs_cfg.state_path)
    fs_state_path = fs_state_p if fs_state_p.is_absolute() else (BASE_DIR / fs_state_p)
    fs_ver_p = Path(fs_cfg.versions_dir)
    fs_versions_dir = fs_ver_p if fs_ver_p.is_absolute() else (BASE_DIR / fs_ver_p)
    fs_state = FileSystemState(fs_state_path, fs_versions_dir, default_cwd=default_root)
    fs_core = FileSystemCore(
        fs_policy,
        fs_state,
        app_catalog=catalog,
        pc_search=pc_search,
        low_storage_warn_pct=fs_cfg.low_storage_warn_pct,
    )
    fs_search_org = FileSearchOrganizer(fs_core)
    fs_docs_media = FileDocsMediaService(fs_core, default_backups_dir=fs_cfg.backups_dir)
    fs_monitor = FileMonitorService(fs_core, fs_docs_media, event_bus=bus)
    registry.register_agent(
        FileSystemAgent(
            fs_policy,
            audit,
            core=fs_core,
            search_org=fs_search_org,
            docs_media=fs_docs_media,
            monitor=fs_monitor,
            model_router=model_router,
        )
    )
    task_planner = TaskPlanner(
        file_policy=fs_policy,
        policy=policy,
        audit=audit,
        event_bus=bus,
        filesystem_state=fs_state,
        redactor=SecretRedactor(),
    )

    coord_kwargs: dict[str, object] = {
        "registry": registry,
        "audit": audit,
        "default_root": default_root,
    }
    try:
        sig = inspect.signature(RuleCoordinator.__init__)
        if "event_bus" in sig.parameters:
            coord_kwargs["event_bus"] = bus
        if "policy" in sig.parameters:
            coord_kwargs["policy"] = policy
        if "app_catalog" in sig.parameters:
            coord_kwargs["app_catalog"] = catalog
        if "semantic_router" in sig.parameters:
            coord_kwargs["semantic_router"] = semantic_router
        if "model_router" in sig.parameters and model_router is not None:
            coord_kwargs["model_router"] = model_router
        if "max_history" in sig.parameters:
            coord_kwargs["max_history"] = cfg.max_history_turns
        if "task_planner" in sig.parameters:
            coord_kwargs["task_planner"] = task_planner
        if "mic_manager" in sig.parameters:
            coord_kwargs["mic_manager"] = mic_manager
    except (TypeError, ValueError):
        pass

    coordinator = RuleCoordinator(**coord_kwargs)  # type: ignore[arg-type]
    return registry, coordinator, policy, audit


def _wire_hotkey_bus(bus: EventBus, bridge: HotkeySignalBridge) -> None:
    """Subscribe a thread-safe Qt bridge dispatcher for hotkey, clipboard, and watch events."""

    def _on_hotkey_event(event: AgentEvent) -> None:
        raw_hwnd = event.metadata.get("target_hwnd")
        target_hwnd = int(raw_hwnd) if isinstance(raw_hwnd, int) and raw_hwnd > 0 else None
        action = (event.text or "").strip()
        if action == "toggle_drawer":
            bridge.toggle_drawer.emit(target_hwnd)
        elif action == "snap_help":
            bridge.snap_help.emit(target_hwnd)
        elif action == "voice_ptt":
            bridge.voice_ptt.emit(target_hwnd)

    def _on_clipboard_event(event: AgentEvent) -> None:
        bridge.clipboard_snip.emit(event)

    def _on_watch_snap_event(event: AgentEvent) -> None:
        if event.metadata.get("watch_mode"):
            bridge.watch_snap.emit(event)

    def _on_afk_event(event: AgentEvent) -> None:
        if event.metadata.get("idle_trigger"):
            bridge.afk_returned.emit(event)

    def _on_system_event(event: AgentEvent) -> None:
        if event.metadata.get("notification_received") and "unread_notifications" in event.metadata:
            try:
                bridge.notification_badge.emit(int(event.metadata["unread_notifications"]))
            except (TypeError, ValueError):
                pass
        if event.metadata.get("wake_word_detected"):
            bridge.wake_detected.emit(event)
        if isinstance(event.metadata.get("task_progress"), dict):
            bridge.task_progress.emit(event)

    def _on_voice_event(event: AgentEvent) -> None:
        # Only forward background wake-word transcripts; manual Talk / Alt+Space
        # already runs directly on CoordinatorWorker and must not double-dispatch.
        if event.metadata.get("wake_word_detected") and (event.text or "").strip():
            bridge.voice_event.emit(event)

    bus.subscribe("hotkey", _on_hotkey_event)
    bus.subscribe("voice", _on_voice_event)
    bus.subscribe("clipboard", _on_clipboard_event)
    bus.subscribe("snap", _on_watch_snap_event)
    bus.subscribe("afk", _on_afk_event)
    bus.subscribe("system", _on_system_event)


def _acquire_single_instance_mutex() -> int | None:
    """Prevent duplicate Sidekick background instances on Windows (returns mutex handle or None if already running)."""
    if sys.platform != "win32":
        return 1
    if os.environ.get("SIDEKICK_ALLOW_MULTIPLE") == "1" or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return 1
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_bool
        handle = k32.CreateMutexW(None, False, "Local\\SidekickDesktopAssistantSingleton")
        if not handle:
            return 1
        err = ctypes.get_last_error()
        if err == 183:  # ERROR_ALREADY_EXISTS
            k32.CloseHandle(handle)
            return None
        return int(handle)
    except Exception:
        return 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    mutex_handle = _acquire_single_instance_mutex()
    if mutex_handle is None:
        logger.info("Sidekick is already running; skipping duplicate launch.")
        return 0

    config, warnings = load_config_with_warnings(DEFAULT_CONFIG_PATH)
    for warn in warnings:
        logger.warning("%s", warn)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    bus = EventBus(frame_buffer_size=config.frame_buffer_size)
    registry, coordinator, _policy, audit = build_application(config, event_bus=bus)

    bridge = HotkeySignalBridge()
    _wire_hotkey_bus(bus, bridge)

    hotkey_trigger = HotkeyTrigger(config.hotkeys, bridge=bridge, event_bus=bus)
    registry.register_trigger(hotkey_trigger)

    shell = SidekickShell(
        coordinator=coordinator,
        ui_cfg={
            **config.ui.model_dump(),
            "voice_reply_enabled": config.part4_voice_afk.voice_reply_enabled,
            "gemini_live_enabled": config.part4_voice_afk.gemini_live_enabled,
            "gemini_live_model": config.part4_voice_afk.gemini_live_model,
            "gemini_live_voice": config.part4_voice_afk.gemini_live_voice,
            "clipboard_auto_trigger": config.part3_visual.clipboard_auto_trigger,
            "auto_start_ollama": config.part2_orchestrator.auto_start_ollama,
        },
        on_quit_callback=registry.stop_triggers,
        event_bus=bus,
        audit_log_path=audit.log_path,
        config_path=DEFAULT_CONFIG_PATH,
    )
    bridge.toggle_drawer.connect(shell.toggle_drawer)
    bridge.snap_help.connect(shell._on_snap)
    bridge.voice_ptt.connect(shell._on_voice_ptt)
    bridge.clipboard_snip.connect(shell.handle_clipboard_event)
    bridge.watch_snap.connect(shell.handle_watch_snap_event)
    bridge.afk_returned.connect(shell.handle_afk_event)
    bridge.notification_badge.connect(shell.update_notifications_badge)
    bridge.voice_event.connect(shell.handle_voice_event)
    bridge.wake_detected.connect(shell.handle_wake_detected)
    bridge.task_progress.connect(shell.handle_task_progress_event)

    def _cleanup() -> None:
        if shell._live_voice is not None:
            shell._live_voice.stop()
        shell._voice_tts.stop()
        shell.drawer.shutdown()
        registry.stop_triggers()
        if sys.platform == "win32" and isinstance(mutex_handle, int) and mutex_handle > 1:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_bool
                k32.CloseHandle(mutex_handle)
            except Exception:
                pass

    registry.start_triggers()
    shell.show()
    app.aboutToQuit.connect(_cleanup)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
