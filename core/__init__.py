"""Layer 0 core package for Sidekick contracts, ports, events, config, and registry."""

from core.config import (
    ConfigValidationError,
    EnabledPluginsConfig,
    ExecutablesConfig,
    HotkeysConfig,
    SidekickConfig,
    UIConfig,
    load_config,
    load_config_with_warnings,
)
from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    ModelResponse,
    RiskTier,
    RoutingMode,
)
from core.event_bus import EventBus, FrameRingBuffer, make_frame_enricher
from core.registry import PluginRegistry

__all__ = [
    "ActionProposal",
    "AgentEvent",
    "AgentManifest",
    "AgentResponse",
    "ConfigValidationError",
    "EnabledPluginsConfig",
    "EventBus",
    "ExecutablesConfig",
    "FrameRingBuffer",
    "HotkeysConfig",
    "ModelRequest",
    "ModelResponse",
    "PluginRegistry",
    "RiskTier",
    "RoutingMode",
    "SidekickConfig",
    "UIConfig",
    "load_config",
    "load_config_with_warnings",
    "make_frame_enricher",
]
