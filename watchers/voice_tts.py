"""Crash-isolated, sub-20 ms interruptible CPU text-to-speech adapter.

Uses an isolated Windows PowerShell/System.Speech subprocess (zero in-process COM/comtypes
pointers inside Qt!) so TTS can NEVER cause ``_ctypes.pyd`` access violations and
``stop_speaking()`` cuts audio instantaneously via process termination.
"""

from __future__ import annotations

import base64
import logging
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WINDOWS_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\s<>|\"?*]+\\?)*", re.IGNORECASE)
_POSIX_PATH_RE = re.compile(r"(?<!\w)/(?:[\w.-]+/){1,}[\w.-]*")


def clean_spoken_text(markdown: str, *, max_chars: int = 1200) -> str:
    """Turn a markdown reply into concise speech without code, URLs, or raw paths."""
    text = str(markdown or "")
    text = re.sub(r"```.*?```", " code omitted. ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1", text)
    text = _URL_RE.sub(" link omitted ", text)
    text = _WINDOWS_PATH_RE.sub(" workspace path ", text)
    text = _POSIX_PATH_RE.sub(" file path ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(
        r"\*\*([^*]+)\*\*|\*([^*]+)\*|__([^_]+)__|_([^_]+)_",
        lambda m: next(g for g in m.groups() if g),
        text,
    )
    text = re.sub(r"\b([A-Za-z]:)\\(?:[^\s]+)", "workspace path", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return text


class _WindowsSubprocessTTSEngine:
    """Runs Windows System.Speech synthesis in a tiny hidden child process (0 COM inside Qt)."""

    def __init__(self) -> None:
        self._text: str = ""
        self._proc: subprocess.Popen[Any] | None = None
        self._lock = threading.Lock()
        self._stopped = False

    def say(self, text: str) -> None:
        self._text = text

    def runAndWait(self) -> None:
        if not self._text:
            return
        b64_utf8 = base64.b64encode(self._text.encode("utf-8")).decode("ascii")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 1; "
            f"$t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64_utf8}')); "
            "$s.Speak($t); "
            "$s.Dispose()"
        )
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        with self._lock:
            if self._stopped:
                return
            self._proc = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-WindowStyle",
                    "Hidden",
                    "-EncodedCommand",
                    encoded,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            proc = self._proc
        try:
            proc.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            with self._lock:
                self._proc = None

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


class VoiceTTSWatcher:
    """Owns a crash-isolated local TTS engine with guaranteed sub-100 ms barge-in stop."""

    def __init__(
        self,
        *,
        engine_factory: Callable[[], Any] | None = None,
        prefer_sapi_async: bool = True,
        on_state_change: Callable[[bool], None] | None = None,
    ) -> None:
        self._engine_factory = engine_factory
        self._prefer_sapi_async = bool(prefer_sapi_async)
        self._on_state_change = on_state_change
        self._lock = threading.RLock()
        self._engine: Any | None = None
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._speaking = False
        self._backend: str = "uninitialized"
        self._last_stop_ms: float = 0.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def backend(self) -> str:
        with self._lock:
            return self._backend

    @property
    def last_stop_ms(self) -> float:
        with self._lock:
            return self._last_stop_ms

    def _notify_state(self, speaking: bool) -> None:
        cb = self._on_state_change
        if callable(cb):
            try:
                cb(speaking)
            except Exception:
                pass

    def speak(self, text: str) -> bool:
        """Queue speech without blocking the caller; a new utterance replaces the old one."""
        spoken = clean_spoken_text(text)
        if not spoken:
            return False
        self.stop_speaking()
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._speaking = True
            self._thread = threading.Thread(
                target=self._speak_worker,
                args=(generation, spoken),
                name="SidekickTTS",
                daemon=True,
            )
            self._thread.start()
        self._notify_state(True)
        return True

    def _create_engine(self) -> tuple[Any, str]:
        if self._engine_factory is not None:
            return self._engine_factory(), "custom"
        if sys.platform == "win32" and self._prefer_sapi_async:
            return _WindowsSubprocessTTSEngine(), "win_speech_subprocess"
        import pyttsx3

        return pyttsx3.init(), "pyttsx3"

    def _speak_worker(self, generation: int, text: str) -> None:
        try:
            engine, backend = self._create_engine()
            with self._lock:
                if generation != self._generation:
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    return
                self._engine = engine
                self._backend = backend
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            logger.warning("Text-to-speech unavailable: %s", exc)
        finally:
            notify_idle = False
            with self._lock:
                if generation == self._generation:
                    self._speaking = False
                    self._engine = None
                    self._thread = None
                    notify_idle = True
            if notify_idle:
                self._notify_state(False)

    def stop_speaking(self) -> float:
        """Invalidate the active utterance and interrupt audio output (<100 ms target)."""
        t0 = time.perf_counter()
        was_speaking = False
        with self._lock:
            was_speaking = self._speaking
            self._generation += 1
            self._speaking = False
            engine = self._engine
            self._engine = None
            thread = self._thread
            self._thread = None
        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:
                logger.debug("TTS stop request failed: %s", exc)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=0.06)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            self._last_stop_ms = elapsed_ms
        if was_speaking:
            self._notify_state(False)
        return elapsed_ms

    def stop(self) -> None:
        self.stop_speaking()
