"""Feature-flag aware registry for pluggable agents, triggers, and providers."""

from __future__ import annotations

import logging
from typing import Any

from core.contracts import AgentManifest
from core.ports import BaseAgent, BaseMemoryStore, BaseModelProvider, BaseTrigger

logger = logging.getLogger(__name__)


class PluginRegistry:
    """Tracks enabled Sidekick adapters and resolves intents dynamically."""

    def __init__(self, enabled_plugins: Any = None) -> None:
        if enabled_plugins is None:
            self._flags: dict[str, Any] = {}
        elif hasattr(enabled_plugins, "model_dump"):
            self._flags = enabled_plugins.model_dump()
        elif isinstance(enabled_plugins, dict):
            self._flags = dict(enabled_plugins)
        else:
            self._flags = {}

        self._agents: dict[str, BaseAgent] = {}
        self._intent_map: dict[str, str] = {}
        self._triggers: dict[str, BaseTrigger] = {}
        self._providers: dict[str, BaseModelProvider] = {}
        self._memory_stores: dict[str, BaseMemoryStore] = {}
        self._trigger_errors: dict[str, str] = {}

    def is_enabled(self, category: str, plugin_id: str, default: bool = True) -> bool:
        """Check whether a plugin category/id is enabled in config.json."""
        cat_flags = self._flags.get(category, {})
        if isinstance(cat_flags, dict) and plugin_id in cat_flags:
            return bool(cat_flags[plugin_id])
        return default

    def list_flags(self) -> dict[str, dict[str, bool]]:
        """Return normalized feature-flag map by category."""
        result: dict[str, dict[str, bool]] = {}
        for category, items in self._flags.items():
            if isinstance(items, dict):
                result[category] = {str(k): bool(v) for k, v in items.items()}
        return result

    def register_agent(self, agent: BaseAgent) -> bool:
        """Register an agent if enabled by config flags and manifest."""
        manifest = agent.manifest
        if not manifest.enabled or not self.is_enabled("agents", manifest.agent_id):
            return False
        self.unregister_agent(manifest.agent_id)
        self._agents[manifest.agent_id] = agent
        for intent in manifest.intents:
            self._intent_map[intent] = manifest.agent_id
        return True

    def unregister_agent(self, agent_id: str) -> None:
        """Detach an agent and its intent bindings cleanly."""
        self._agents.pop(agent_id, None)
        for intent in [k for k, v in self._intent_map.items() if v == agent_id]:
            self._intent_map.pop(intent, None)

    def get_agent(self, agent_id: str) -> BaseAgent | None:
        """Look up a registered agent by ID."""
        return self._agents.get(agent_id)

    def resolve_intent(self, intent: str) -> BaseAgent | None:
        """Find the active agent registered for a given intent name."""
        agent_id = self._intent_map.get(intent)
        return self._agents.get(agent_id) if agent_id else None

    def list_manifests(self) -> list[AgentManifest]:
        """Return manifests of all currently active agents."""
        return [agent.manifest for agent in self._agents.values()]

    def list_intents(self) -> dict[str, str]:
        """Return active intent -> agent_id bindings."""
        return dict(self._intent_map)

    def register_trigger(self, trigger: BaseTrigger) -> bool:
        """Register an input trigger if enabled in config."""
        if not self.is_enabled("triggers", trigger.trigger_id):
            return False
        self._triggers[trigger.trigger_id] = trigger
        return True

    def get_trigger(self, trigger_id: str) -> BaseTrigger | None:
        """Look up a registered trigger by ID."""
        return self._triggers.get(trigger_id)

    def unregister_trigger(self, trigger_id: str) -> None:
        """Stop and remove a registered trigger cleanly."""
        trigger = self._triggers.pop(trigger_id, None)
        if trigger is not None:
            try:
                trigger.stop()
            except Exception as exc:
                logger.warning("Failed to stop trigger '%s': %s", trigger_id, exc)

    def start_triggers(self) -> dict[str, str]:
        """Start all enabled triggers, isolating per-trigger failures."""
        self._trigger_errors.clear()
        for trigger_id, trigger in self._triggers.items():
            try:
                trigger.start()
            except Exception as exc:
                self._trigger_errors[trigger_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Trigger '%s' failed to start: %s", trigger_id, exc)
        return dict(self._trigger_errors)

    def stop_triggers(self) -> None:
        """Stop all enabled triggers cleanly."""
        for trigger_id, trigger in self._triggers.items():
            try:
                trigger.stop()
            except Exception as exc:
                logger.warning("Trigger '%s' failed to stop cleanly: %s", trigger_id, exc)

    def register_provider(self, provider: BaseModelProvider) -> None:
        """Register a model inference provider."""
        self._providers[provider.provider_id] = provider

    def get_provider(self, provider_id: str) -> BaseModelProvider | None:
        """Retrieve a registered model provider."""
        return self._providers.get(provider_id)

    def register_memory_store(self, name: str, store: BaseMemoryStore) -> None:
        """Register a multimodal memory backend."""
        self._memory_stores[name] = store

    def get_memory_store(self, name: str) -> BaseMemoryStore | None:
        """Retrieve a registered multimodal memory backend."""
        return self._memory_stores.get(name)

    def list_triggers(self) -> list[str]:
        """Return IDs of all registered active triggers."""
        return sorted(self._triggers.keys())

    def list_providers(self) -> list[str]:
        """Return IDs of all registered model providers."""
        return sorted(self._providers.keys())

    def status(self) -> dict[str, Any]:
        """Alias for status_snapshot() returning active and flagged plugin status."""
        return self.status_snapshot()

    def status_snapshot(self) -> dict[str, Any]:
        """Return a structured runtime summary of active and flagged plugins."""
        return {
            "active_agents": [m.agent_id for m in self.list_manifests()],
            "active_triggers": sorted(self._triggers.keys()),
            "trigger_errors": dict(self._trigger_errors),
            "providers": sorted(self._providers.keys()),
            "memory_stores": sorted(self._memory_stores.keys()),
            "intents": dict(self._intent_map),
            "flags": self.list_flags(),
        }
