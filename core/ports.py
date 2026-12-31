"""Abstract port interfaces enforcing hexagonal dependency inversion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import logging
import subprocess
import threading
from typing import Any

from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    ModelResponse,
    RoutingMode,
    SemanticRouteResult,
)

logger = logging.getLogger(__name__)


def _force_terminate_proc(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child process promptly, escalating to kill() if it lingers."""
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=0.15)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
    except Exception as exc:
        logger.debug("Subprocess termination error: %s", exc)


class CancellationToken:
    """Thread-safe cancellation token with cancel callbacks and hard subprocess termination."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.RLock()
        self._callbacks: list[Callable[[], None]] = []
        self._processes: set[subprocess.Popen[Any]] = set()

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Register a callback invoked immediately upon cancellation."""
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(callback)
        if run_now:
            try:
                callback()
            except Exception as exc:
                logger.debug("Cancel callback error: %s", exc)

    def register_process(self, proc: subprocess.Popen[Any]) -> None:
        """Bind a running subprocess so cancel() forcibly terminates it."""
        kill_now = False
        with self._lock:
            if self._event.is_set():
                kill_now = True
            else:
                self._processes.add(proc)
        if kill_now:
            _force_terminate_proc(proc)

    def unregister_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.discard(proc)

    def cancel(self) -> None:
        with self._lock:
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
            procs = list(self._processes)
            self._processes.clear()
        for proc in procs:
            _force_terminate_proc(proc)
        for cb in callbacks:
            try:
                cb()
            except Exception as exc:
                logger.debug("Cancel callback error: %s", exc)

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


class ProcessSupervisor:
    """Tracks active Sidekick child subprocesses so Emergency Stop can terminate them hard."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._processes: set[subprocess.Popen[Any]] = set()

    def register(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.add(proc)

    def unregister(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.discard(proc)

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(1 for proc in self._processes if proc.poll() is None)

    def terminate_all(self) -> int:
        """Forcibly terminate all tracked active child subprocesses; return count stopped."""
        with self._lock:
            procs = list(self._processes)
            self._processes.clear()
        stopped = 0
        for proc in procs:
            if proc.poll() is None:
                _force_terminate_proc(proc)
                stopped += 1
        return stopped

    def run_managed(
        self,
        cmd: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
        token: CancellationToken | None = None,
        creationflags: int = 0,
        encoding: str = "utf-8",
    ) -> subprocess.CompletedProcess[str]:
        """Run a subprocess under Emergency Stop supervision without shell=True."""
        if token is not None and token.is_cancelled:
            raise InterruptedError("Operation cancelled by Emergency Stop.")

        from core.subprocess_utils import hidden_subprocess_kwargs

        hidden_kw = hidden_subprocess_kwargs()
        effective_flags = creationflags or int(hidden_kw.get("creationflags", 0))
        extra_popen: dict[str, Any] = {}
        if "startupinfo" in hidden_kw and effective_flags:
            extra_popen["startupinfo"] = hidden_kw["startupinfo"]

        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=encoding,
            errors="replace",
            creationflags=effective_flags,
            **extra_popen,
        )
        self.register(proc)
        if token is not None:
            token.register_process(proc)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            if token is not None and token.is_cancelled:
                raise InterruptedError("Operation cancelled by Emergency Stop.")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=int(proc.returncode if proc.returncode is not None else -1),
                stdout=stdout or "",
                stderr=stderr or "",
            )
        except subprocess.TimeoutExpired:
            _force_terminate_proc(proc)
            raise
        finally:
            self.unregister(proc)
            if token is not None:
                token.unregister_process(proc)


active_processes = ProcessSupervisor()


class BaseEmbeddingProvider(ABC):
    """Swappable CPU text embedding adapter (stdlib lexical TF-IDF, Ollama CPU, or fastembed)."""

    embedder_id: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when the embedding backend is ready to serve vectors."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of strings into normalized float vectors."""


class BaseModelRouter(ABC):
    """Part 2 Orchestration port governing local Ollama <-> Cloud switching and refinement."""

    @abstractmethod
    def infer(self, request: ModelRequest) -> ModelResponse:
        """Route and execute a ModelRequest across local/cloud providers behind Privacy + VRAM gates."""

    def refine_route(
        self,
        text: str,
        semantic_route: SemanticRouteResult,
        *,
        mode: RoutingMode = RoutingMode.AUTO,
        folder_path: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        """Refine ambiguous Stage-1 semantic candidates using a Part 2 LLM via infer()."""
        req = ModelRequest(
            task_type="routing",
            prompt=text,
            folder_path=folder_path,
            mode=mode,
            candidate_intents=semantic_route.candidates,
            extracted_entities=semantic_route.entities,
            history=list(history or []),
            system_hint=(
                "Disambiguate the user's request using candidate_intents and extracted_entities, "
                "or reply concisely if no local desktop action applies."
            ),
        )
        return self.infer(req)


class BaseTrigger(ABC):
    """Input adapter emitting AgentEvents onto the EventBus."""

    trigger_id: str

    @abstractmethod
    def start(self) -> None:
        """Start listening for trigger events."""

    @abstractmethod
    def stop(self) -> None:
        """Stop listening and release resources cleanly."""


class BaseAgent(ABC):
    """Domain specialist agent executing a declared manifest of intents."""

    @property
    @abstractmethod
    def manifest(self) -> AgentManifest:
        """Return declarative metadata for PluginRegistry and PolicyEngine."""

    @abstractmethod
    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        """Process an AgentEvent without performing unapproved Tier 1 mutations."""

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Execute a previously proposed action after user confirmation."""
        raise NotImplementedError(f"{self.manifest.agent_id} does not support confirmed proposals.")


class BaseCoordinator(ABC):
    """Top-level orchestrator routing events across registered agents."""

    @abstractmethod
    def handle(self, event: AgentEvent) -> AgentResponse:
        """Route and process an incoming AgentEvent."""

    @abstractmethod
    def confirm_action(self, action_id: str, approved: bool) -> AgentResponse:
        """Approve or cancel a pending ActionProposal."""


class BaseModelProvider(ABC):
    """Swappable LLM/VLM inference provider (Ollama, Cloud API, or mock)."""

    provider_id: str

    @abstractmethod
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Run inference for a normalized ModelRequest."""


class BaseMemoryStore(ABC):
    """Swappable multimodal knowledge store (LanceDB, Chroma, or in-memory)."""

    @abstractmethod
    def search(
        self, query: str, image_path: str | None = None, k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve relevant historical records."""

    @abstractmethod
    def save(self, record: dict[str, Any]) -> str:
        """Persist a new knowledge record and return its identifier."""
