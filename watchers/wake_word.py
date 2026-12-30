"""Simple, crash-proof Voice Mode & wake-word listener using blocking WASAPI Shared Mode reads."""

from __future__ import annotations

import collections
import logging
import os
import queue
import re
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.contracts import AgentEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger
from watchers.mic_guard import MicAccessManager, resample_to_16k_mono

logger = logging.getLogger(__name__)

_BUNDLED_OWW_MODELS = frozenset({"alexa", "hey_mycroft", "hey_jarvis", "hey_rhasspy", "timer", "weather"})


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    return " ".join(cleaned.split())


class WakeWordWatcher(BaseTrigger):
    """Simple Voice-to-Text listener: captures speech -> transcribes to text -> executes as text command.

    Uses safe blocking ``stream.read()`` on live Windows WASAPI Shared Mode (no C audio
    callback thread allocations), while retaining ``stream_factory`` callback support for tests.
    """

    trigger_id = "wake_word"

    def __init__(
        self,
        *,
        event_bus: EventBus,
        voice_ptt: Any,
        model_name: str = "hey_sidekick",
        model_path: str = "",
        wake_phrase: str = "hey sidekick",
        threshold: float = 0.55,
        sample_rate: int = 16000,
        frame_samples: int = 1280,
        vad_rms_threshold: float = 0.007,
        vad_silence_sec: float = 0.75,
        vad_max_utterance_sec: float = 8.0,
        direct_voice_mode: bool = False,
        play_chime: bool = True,
        mic_manager: MicAccessManager | None = None,
        is_speaking_fn: Callable[[], bool] | None = None,
        on_audio_level: Callable[[float, str], None] | None = None,
        model_factory: Callable[[], Any] | None = None,
        stream_factory: Callable[..., Any] | None = None,
        foreground_provider: Callable[[], int | None] | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._voice_ptt = voice_ptt
        self._model_name = model_name
        self._model_path = model_path
        self._wake_phrase = " ".join(wake_phrase.lower().split()) or "hey sidekick"
        self._threshold = min(0.99, max(0.05, float(threshold)))
        self._sample_rate = sample_rate
        self._frame_samples = max(1, frame_samples)
        self._vad_rms_threshold = max(0.0015, float(vad_rms_threshold))
        self._vad_silence_sec = max(0.3, float(vad_silence_sec))
        self._vad_max_utterance_sec = max(1.5, float(vad_max_utterance_sec))
        self._direct_voice_mode = bool(direct_voice_mode)
        self._play_chime = bool(play_chime)
        self._mic_manager = mic_manager
        self._is_speaking_fn = is_speaking_fn
        self._on_audio_level = on_audio_level
        self._model_factory = model_factory
        self._stream_factory = stream_factory
        self._foreground_provider = foreground_provider or (lambda: None)
        self._lock = threading.RLock()
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=32)
        self._stop_event = threading.Event()
        self._paused_event = threading.Event()
        self._armed = False
        self._thread: threading.Thread | None = None
        self._last_error: str | None = None
        self._active_backend: str = "dormant"
        self._last_tts_active_at: float = 0.0

    @property
    def is_armed(self) -> bool:
        with self._lock:
            return self._armed

    @property
    def direct_voice_mode(self) -> bool:
        with self._lock:
            return self._direct_voice_mode

    def set_direct_voice_mode(self, enabled: bool) -> None:
        with self._lock:
            self._direct_voice_mode = bool(enabled)

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def active_backend(self) -> str:
        with self._lock:
            return self._active_backend

    def start(self) -> None:
        """Stay dormant at app startup until Voice Mode / Mic is enabled."""

    def pause(self) -> None:
        self._paused_event.set()

    def resume(self) -> None:
        self._paused_event.clear()

    def _is_tts_echo_window(self) -> bool:
        if callable(self._is_speaking_fn):
            try:
                if bool(self._is_speaking_fn()):
                    self._last_tts_active_at = time.monotonic()
                    return True
            except Exception:
                pass
        return (time.monotonic() - self._last_tts_active_at) < 0.35

    def set_armed(self, armed: bool) -> None:
        with self._lock:
            if bool(armed) == self._armed:
                return
            self._armed = bool(armed)
            self._last_error = None
            if armed:
                self._stop_event.clear()
                self._paused_event.clear()
                self._thread = threading.Thread(
                    target=self._listen_loop,
                    name="SidekickVoiceMode",
                    daemon=True,
                )
                self._thread.start()
                return
            self._stop_event.set()
            self._paused_event.clear()
            self._active_backend = "dormant"
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        stopper = getattr(self._voice_ptt, "stop_recording", None)
        if callable(stopper):
            stopper()

    def _create_openwakeword_model(self) -> tuple[Any | None, str]:
        if self._model_factory is not None:
            return self._model_factory(), "custom"
        if self.direct_voice_mode:
            return None, "voice_mode_continuous"
        if self._model_path:
            model_path = Path(self._model_path).expanduser()
            if model_path.is_file():
                from openwakeword.model import Model

                return Model(wakeword_models=[str(model_path)], inference_framework="onnx"), "openwakeword"
            return None, "whisper_keyword"

        if self._model_name not in _BUNDLED_OWW_MODELS:
            return None, "whisper_keyword"

        try:
            import openwakeword
            from openwakeword.model import Model

            bundled = getattr(openwakeword, "MODELS", {}) or {}
            if self._model_name in bundled:
                return Model(wakeword_models=[self._model_name], inference_framework="onnx"), "openwakeword"
        except Exception as exc:
            logger.debug("openWakeWord model check skipped: %s", exc)

        return None, "whisper_keyword"

    def _create_callback_stream(self, callback: Callable[..., None]) -> Any:
        if self._stream_factory is not None:
            return self._stream_factory(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self._frame_samples,
                callback=callback,
            )
        import sounddevice as sd

        return sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self._frame_samples,
            callback=callback,
        )

    def _open_blocking_live_stream(self, block_sec: float) -> tuple[Any, int, int]:
        """Open a simple blocking WASAPI Shared Mode stream (no C callbacks!)."""
        if self._mic_manager is not None:
            stream, native_sr, channels, _api = self._mic_manager.open_shared_input_stream(
                dtype="float32",
                block_duration_sec=block_sec,
                callback=None,
            )
            return stream, native_sr, channels

        import sounddevice as sd

        block_frames = max(256, int(round(self._sample_rate * block_sec)))
        stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_frames,
        )
        return stream, self._sample_rate, 1

    def _on_audio(self, indata: Any, _frames: int, _time: Any, _status: Any) -> None:
        if self._stop_event.is_set() or self._paused_event.is_set() or self._is_tts_echo_window():
            return
        frame = None
        try:
            import numpy as np

            frame = np.asarray(indata, dtype="int16").reshape(-1).copy()
            self._queue.put_nowait(frame)
        except queue.Full:
            if frame is None:
                return
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass
        except Exception as exc:
            logger.debug("Wake-word audio callback error: %s", exc)

    def _is_wake(self, model: Any, frame: Any) -> bool:
        scores = model.predict(frame)
        if not isinstance(scores, dict):
            return False
        return any(float(score) >= self._threshold for score in scores.values())

    def _play_ack_chime(self) -> None:
        if not self._play_chime or sys.platform != "win32":
            return
        if self._model_factory is not None or self._stream_factory is not None:
            return
        try:
            import winsound

            threading.Thread(
                target=lambda: winsound.Beep(880, 55),
                name="SidekickWakeChime",
                daemon=True,
            ).start()
        except Exception:
            pass

    def _publish_wake_state(self, hwnd: int | None) -> None:
        self._play_ack_chime()
        metadata: dict[str, Any] = {
            "wake_word_detected": True,
            "wake_phrase": self._wake_phrase,
            "wake_backend": self.active_backend,
            "mic_state": "listening",
        }
        if hwnd:
            metadata["target_hwnd"] = hwnd
        self._event_bus.publish(
            AgentEvent(
                trigger="system",
                text="wake_word_detected",
                target_hwnd=hwnd,
                metadata=metadata,
            )
        )

    def _publish_voice_command(
        self,
        transcript: str,
        hwnd: int | None,
        *,
        model_name: str = "",
        transcribe_ms: float = 0.0,
    ) -> None:
        clean = transcript.strip()
        if not clean:
            return
        metadata: dict[str, Any] = {
            "wake_word_detected": True,
            "wake_phrase": self._wake_phrase,
            "wake_backend": self.active_backend,
            "interaction_mode": "voice" if self.direct_voice_mode else "wake_word",
            "voice_model": model_name,
            "voice_transcribe_ms": float(transcribe_ms or 0.0),
        }
        if hwnd:
            metadata["target_hwnd"] = hwnd
        self._event_bus.publish(
            AgentEvent(
                trigger="voice",
                text=clean,
                target_hwnd=hwnd,
                metadata=metadata,
            )
        )

    @staticmethod
    def match_wake_phrase(text: str, phrase: str) -> tuple[bool, str]:
        raw = " ".join((text or "").strip().split())
        if not raw:
            return False, ""
        norm_phrase = _normalize_phrase(phrase) or "hey sidekick"
        variants = [norm_phrase]
        if norm_phrase == "hey sidekick":
            variants.extend(
                [
                    "hey side kick",
                    "hi sidekick",
                    "hi side kick",
                    "ok sidekick",
                    "okay sidekick",
                    "a sidekick",
                    "hey psychic",
                    "hey psyche",
                    "sidekick",
                    "side kick",
                ]
            )
        elif "sidekick" in norm_phrase:
            variants.append(norm_phrase.replace("sidekick", "side kick"))

        for variant in variants:
            tokens = variant.split()
            pattern = r"\b" + r"[\s,.:;!?-]*".join(re.escape(tok) for tok in tokens) + r"\b"
            match = re.search(pattern, raw, flags=re.IGNORECASE)
            if match is not None and match.start() <= 20:
                remainder = raw[match.end() :].lstrip(" ,.!?:;-—")
                return True, remainder.strip()
        return False, raw

    @staticmethod
    def strip_wake_prefix(text: str, phrase: str) -> str:
        matched, remainder = WakeWordWatcher.match_wake_phrase(text, phrase)
        if matched:
            return remainder
        clean = " ".join((text or "").strip().split())
        normalized = " ".join(phrase.lower().split())
        if clean.lower().startswith(normalized):
            clean = clean[len(normalized) :].lstrip(" ,.!?:;-—")
        return clean.strip()

    def _capture_command(self, hwnd: int | None) -> None:
        if self._stop_event.is_set() or self._paused_event.is_set():
            return
        recorder = getattr(self._voice_ptt, "record_and_transcribe", None)
        if not callable(recorder):
            return
        try:
            result = recorder()
            transcript = self.strip_wake_prefix(str(getattr(result, "text", "") or ""), self._wake_phrase)
            if not transcript or not bool(getattr(result, "ok", False)):
                return
            self._publish_voice_command(
                transcript,
                hwnd,
                model_name=str(getattr(result, "model_name", "")),
                transcribe_ms=float(getattr(result, "transcribe_ms", 0.0) or 0.0),
            )
        except Exception as exc:
            logger.warning("Wake-word command capture failed: %s", exc)

    def _transcribe_pcm_int16(self, pcm_int16: Any) -> Any:
        transcribe_pcm = getattr(self._voice_ptt, "transcribe_pcm", None)
        if callable(transcribe_pcm):
            return transcribe_pcm(pcm_int16, sample_rate=16000)

        transcribe_file = getattr(self._voice_ptt, "transcribe_file", None)
        if not callable(transcribe_file):
            return None
        fd, raw_path = tempfile.mkstemp(prefix="sidekick_wake_", suffix=".wav")
        try:
            os.close(fd)
        except OSError:
            pass
        wav_path = Path(raw_path)
        try:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm_int16.tobytes())
            return transcribe_file(wav_path)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _wait_while_paused(self) -> bool:
        while self._paused_event.is_set() and self.is_armed and not self._stop_event.is_set():
            time.sleep(0.05)
        return self.is_armed and not self._stop_event.is_set()

    def set_audio_level_callback(self, callback: Callable[[float, str], None] | None) -> None:
        """Attach a thread-safe live audio RMS + voice state callback for the Animated Voice Orb."""
        self._on_audio_level = callback

    def _emit_audio_level(self, rms: float, state: str) -> None:
        cb = self._on_audio_level
        if callable(cb):
            try:
                # Map realistic laptop mic RMS (0.002 .. 0.12) onto smooth 0.0 .. 1.0 visual scale
                norm = max(0.0, min(1.0, (rms - 0.002) / 0.075))
                cb(norm, state)
            except Exception:
                pass

    def _handle_transcribed_utterance(self, captured_pcm: Any) -> None:
        self._emit_audio_level(0.0, "thinking")
        result = self._transcribe_pcm_int16(captured_pcm)
        if result is None or not bool(getattr(result, "ok", False)):
            self._emit_audio_level(0.0, "listening")
            return
        spoken = str(getattr(result, "text", "") or "").strip()
        if not spoken or self._stop_event.is_set():
            return

        matched, remainder = self.match_wake_phrase(spoken, self._wake_phrase)
        try:
            hwnd = self._foreground_provider()
        except Exception:
            hwnd = None

        if self.direct_voice_mode:
            if matched and not remainder:
                self._publish_wake_state(hwnd)
                self._capture_command(hwnd)
            else:
                cmd_to_run = remainder if matched else spoken
                self._publish_voice_command(
                    cmd_to_run,
                    hwnd,
                    model_name=str(getattr(result, "model_name", "")),
                    transcribe_ms=float(getattr(result, "transcribe_ms", 0.0) or 0.0),
                )
            return

        if not matched:
            return
        self._publish_wake_state(hwnd)
        if remainder:
            self._publish_voice_command(
                remainder,
                hwnd,
                model_name=str(getattr(result, "model_name", "")),
                transcribe_ms=float(getattr(result, "transcribe_ms", 0.0) or 0.0),
            )
        else:
            self._capture_command(hwnd)

    def _listen_openwakeword(self, model: Any) -> None:
        import numpy as np

        buffered = np.empty(0, dtype=np.int16)
        detected = False
        while self.is_armed and not self._stop_event.is_set():
            if not self._wait_while_paused():
                break
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            with self._create_callback_stream(self._on_audio):
                while self.is_armed and not self._stop_event.is_set() and not self._paused_event.is_set():
                    try:
                        buffered = np.concatenate((buffered, self._queue.get(timeout=0.15)))
                    except queue.Empty:
                        continue
                    while buffered.size >= self._frame_samples:
                        frame = buffered[: self._frame_samples]
                        buffered = buffered[self._frame_samples :]
                        if self._is_wake(model, frame):
                            detected = True
                            break
                    if detected:
                        break
            if detected and not self._stop_event.is_set() and not self._paused_event.is_set():
                try:
                    hwnd = self._foreground_provider()
                except Exception:
                    hwnd = None
                self._publish_wake_state(hwnd)
                self._capture_command(hwnd)
                detected = False
                buffered = np.empty(0, dtype=np.int16)

    def _listen_via_callback_stream(self) -> None:
        """Test-compatible callback-based stream path when stream_factory is injected."""
        import numpy as np

        frame_sec = max(0.02, float(self._frame_samples) / float(self._sample_rate))
        silence_frames_limit = max(3, int(round(self._vad_silence_sec / frame_sec)))
        max_frames_limit = max(8, int(round(self._vad_max_utterance_sec / frame_sec)))
        min_speech_frames = 3
        noise_floor = 0.0035

        while self.is_armed and not self._stop_event.is_set():
            if not self._wait_while_paused():
                break
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            captured_pcm: Any | None = None
            pre_roll: collections.deque[Any] = collections.deque(maxlen=6)
            speech_chunks: list[Any] = []
            heard_speech = False
            speech_frame_count = 0
            trailing_silence = 0

            with self._create_callback_stream(self._on_audio):
                while self.is_armed and not self._stop_event.is_set() and not self._paused_event.is_set():
                    if self._is_tts_echo_window():
                        heard_speech = False
                        speech_frame_count = 0
                        trailing_silence = 0
                        speech_chunks.clear()
                        pre_roll.clear()
                        time.sleep(0.05)
                        continue
                    try:
                        chunk = self._queue.get(timeout=0.15)
                    except queue.Empty:
                        continue
                    arr = np.asarray(chunk, dtype=np.int16).reshape(-1)
                    if arr.size == 0:
                        continue
                    norm = arr.astype(np.float32) / 32768.0
                    rms = float(np.sqrt(np.mean(norm * norm)))
                    dyn_thresh = min(0.03, max(self._vad_rms_threshold, noise_floor * 2.4))

                    if rms >= dyn_thresh:
                        if not heard_speech and pre_roll:
                            speech_chunks.extend(pre_roll)
                            pre_roll.clear()
                        heard_speech = True
                        speech_frame_count += 1
                        trailing_silence = 0
                        speech_chunks.append(arr)
                    elif heard_speech:
                        speech_chunks.append(arr)
                        trailing_silence += 1
                    else:
                        noise_floor = 0.92 * noise_floor + 0.08 * rms
                        pre_roll.append(arr)

                    if heard_speech and (
                        (trailing_silence >= silence_frames_limit and speech_frame_count >= min_speech_frames)
                        or len(speech_chunks) >= max_frames_limit
                    ):
                        captured_pcm = np.concatenate(speech_chunks)
                        break

            if captured_pcm is None or self._stop_event.is_set() or self._paused_event.is_set():
                continue
            self._handle_transcribed_utterance(captured_pcm)

    def _listen_blocking_live(self) -> None:
        """Simple, crash-proof blocking WASAPI Shared Mode read loop for live Windows Voice Mode."""
        import numpy as np

        prewarm = getattr(self._voice_ptt, "prewarm", None)
        if callable(prewarm):
            prewarm()

        block_sec = 0.08
        silence_frames_limit = max(3, int(round(self._vad_silence_sec / block_sec)))
        max_frames_limit = max(8, int(round(self._vad_max_utterance_sec / block_sec)))
        min_speech_frames = 3
        noise_floor = 0.0035

        while self.is_armed and not self._stop_event.is_set():
            if not self._wait_while_paused():
                break

            stream, native_sr, channels = self._open_blocking_live_stream(block_sec)
            block_frames = max(256, int(round(native_sr * block_sec)))

            pre_roll: collections.deque[Any] = collections.deque(maxlen=6)
            speech_chunks: list[Any] = []
            heard_speech = False
            speech_frame_count = 0
            trailing_silence = 0

            with stream:
                while self.is_armed and not self._stop_event.is_set() and not self._paused_event.is_set():
                    data, _overflow = stream.read(block_frames)
                    if self._is_tts_echo_window():
                        heard_speech = False
                        speech_frame_count = 0
                        trailing_silence = 0
                        speech_chunks.clear()
                        pre_roll.clear()
                        continue

                    mono_16k = resample_to_16k_mono(data, src_rate=native_sr, channels=channels)
                    if mono_16k.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(mono_16k * mono_16k)))
                    dyn_thresh = min(0.03, max(self._vad_rms_threshold, noise_floor * 2.4))
                    arr_i16 = (np.clip(mono_16k, -1.0, 1.0) * 32767.0).astype(np.int16)

                    if rms >= dyn_thresh:
                        if not heard_speech and pre_roll:
                            speech_chunks.extend(pre_roll)
                            pre_roll.clear()
                        heard_speech = True
                        speech_frame_count += 1
                        trailing_silence = 0
                        speech_chunks.append(arr_i16)
                        self._emit_audio_level(rms, "hearing_speech")
                    elif heard_speech:
                        speech_chunks.append(arr_i16)
                        trailing_silence += 1
                        self._emit_audio_level(rms, "hearing_speech")
                    else:
                        noise_floor = 0.92 * noise_floor + 0.08 * rms
                        pre_roll.append(arr_i16)
                        self._emit_audio_level(rms * 0.35, "listening")

                    if heard_speech and (
                        (trailing_silence >= silence_frames_limit and speech_frame_count >= min_speech_frames)
                        or len(speech_chunks) >= max_frames_limit
                    ):
                        captured_pcm = np.concatenate(speech_chunks)
                        heard_speech = False
                        speech_frame_count = 0
                        trailing_silence = 0
                        speech_chunks.clear()
                        pre_roll.clear()
                        self._handle_transcribed_utterance(captured_pcm)

    def _listen_loop(self) -> None:
        try:
            model, backend = self._create_openwakeword_model()
            with self._lock:
                if not self._armed:
                    return
                self._active_backend = backend
                self._last_error = None
            if model is not None:
                self._listen_openwakeword(model)
            elif self._stream_factory is not None:
                self._listen_via_callback_stream()
            else:
                self._listen_blocking_live()
        except Exception as exc:
            with self._lock:
                self._last_error = f"Voice listener unavailable: {exc}"
                self._active_backend = "unavailable"
            logger.warning("Voice listener unavailable: %s", exc)
        finally:
            with self._lock:
                if self._thread is threading.current_thread():
                    self._thread = None

    def stop(self) -> None:
        self.set_armed(False)
