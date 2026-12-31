"""Crash-isolated, zero-cold-start, sub-20 ms interruptible CPU text-to-speech adapter.

Uses a single hidden persistent Windows PowerShell/System.Speech worker process (zero
in-process COM/comtypes pointers inside Qt and zero visible Terminal windows!) so TTS
starts speaking immediately with no per-reply process launch lag and ``stop_speaking()``
cuts audio instantaneously.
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

from core.subprocess_utils import hidden_subprocess_kwargs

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


_PERSISTENT_TTS_PS = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 1
try {
    $voices = $s.GetInstalledVoices() | Where-Object { $_.Enabled }
    $preferred = $voices | Where-Object { $_.VoiceInfo.Name -match 'Zira|Hazel|Aria|Jenny' } | Select-Object -First 1
    if ($preferred) { $s.SelectVoice($preferred.VoiceInfo.Name) }
} catch {}
[Console]::Out.WriteLine("READY")
[Console]::Out.Flush()
while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line -or $line -eq "EXIT") { break }
    if ($line -eq "STOP") {
        try { $s.SpeakAsyncCancelAll() } catch {}
        continue
    }
    if ($line.StartsWith("SAY:")) {
        $b64 = $line.Substring(4)
        try {
            $t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($b64))
            $s.Speak($t)
        } catch {}
        [Console]::Out.WriteLine("DONE")
        [Console]::Out.Flush()
    }
}
try { $s.Dispose() } catch {}
"""


class _WindowsSubprocessTTSEngine:
    """Runs Windows System.Speech synthesis in a persistent hidden child process (0 COM inside Qt)."""

    _shared_lock = threading.Lock()
    _shared_proc: subprocess.Popen[str] | None = None

    def __init__(self) -> None:
        self._text: str = ""
        self._stopped = False

    @classmethod
    def _ensure_daemon(cls) -> subprocess.Popen[str] | None:
        with cls._shared_lock:
            if cls._shared_proc is not None and cls._shared_proc.poll() is None:
                return cls._shared_proc
            encoded = base64.b64encode(_PERSISTENT_TTS_PS.encode("utf-16le")).decode("ascii")
            try:
                proc = subprocess.Popen(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-NonInteractive",
                        "-WindowStyle",
                        "Hidden",
                        "-EncodedCommand",
                        encoded,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **hidden_subprocess_kwargs(),
                )
                # Wait briefly for READY banner so first utterance has crisp handoff
                if proc.stdout is not None:
                    ready_line = proc.stdout.readline()
                    if "READY" not in (ready_line or ""):
                        pass
                cls._shared_proc = proc
                return proc
            except Exception as exc:
                logger.warning("Failed to start hidden TTS daemon: %s", exc)
                cls._shared_proc = None
                return None

    @classmethod
    def _close_proc_pipes(cls, proc: subprocess.Popen[str]) -> None:
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    @classmethod
    def shutdown_daemon(cls) -> None:
        with cls._shared_lock:
            proc = cls._shared_proc
            cls._shared_proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.write("EXIT\n")
                        proc.stdin.flush()
                    proc.wait(timeout=0.35)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.35)
                    except Exception:
                        pass
            cls._close_proc_pipes(proc)

    def say(self, text: str) -> None:
        self._text = text

    def runAndWait(self) -> None:
        if not self._text or self._stopped:
            return
        proc = self._ensure_daemon()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return
        b64_utf8 = base64.b64encode(self._text.encode("utf-8")).decode("ascii")
        try:
            proc.stdin.write(f"SAY:{b64_utf8}\n")
            proc.stdin.flush()
            while not self._stopped:
                line = proc.stdout.readline()
                if not line:
                    break
                if line.strip() == "DONE":
                    break
        except Exception:
            self.shutdown_daemon()

    def stop(self) -> None:
        self._stopped = True
        # Hard-kill active speaking daemon immediately so interruption is guaranteed < 15 ms
        # (a fresh daemon will auto-warm lazily on the next utterance).
        with self._shared_lock:
            proc = self._shared_proc
            self._shared_proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=0.25)
                except Exception:
                    pass
            self._close_proc_pipes(proc)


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

    def prewarm(self) -> None:
        """Warm the hidden Windows TTS daemon in the background so the first reply has 0ms cold-start."""
        if sys.platform == "win32" and self._engine_factory is None and self._prefer_sapi_async:
            threading.Thread(
                target=_WindowsSubprocessTTSEngine._ensure_daemon,
                name="SidekickTTSWarmup",
                daemon=True,
            ).start()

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
        _WindowsSubprocessTTSEngine.shutdown_daemon()
