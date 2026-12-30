"""Part 4 Voice capture (WASAPI Shared Mode) & Hybrid Gemini AI / CPU faster-whisper STT."""

from __future__ import annotations

import collections
import io
import logging
import math
import os
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from core.contracts import RoutingMode
from core.event_bus import EventBus
from core.ports import BaseTrigger
from watchers.mic_guard import MicAccessManager, resample_to_16k_mono

logger = logging.getLogger(__name__)

_WHISPER_INITIAL_PROMPT = (
    "Hey Sidekick. Open, show, check git status, folder tree, summarize, "
    "downloads, storage, github, gmail, approve, cancel, stop speaking."
)

_HALLUCINATION_MARKERS = (
    "leave a comment",
    "thanks for watching",
    "thank you for watching",
    "subscribe",
    "like and subscribe",
    "see you in the next",
    "let me know in the comments",
    "www.",
)


def _is_hallucination(text: str) -> bool:
    """Detect classic Whisper hallucinations produced from pure background noise."""
    low = " ".join((text or "").lower().split()).strip(" .!?")
    if not low:
        return True
    if low in {"you", "thank you", "thanks", "bye", "okay", "uh", "um", "hmm"}:
        return True
    return any(marker in low for marker in _HALLUCINATION_MARKERS)


def _normalize_audio_float32(audio: Any) -> Any:
    """Gently gain-boost quiet laptop microphones without amplifying pure silence."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if 0.0025 < peak < 0.6:
        gain = min(20.0, 0.7 / peak)
        arr = np.clip(arr * gain, -1.0, 1.0)
    return arr.astype(np.float32)


def _float32_to_wav_bytes(audio_16k: Any, *, sample_rate: int = 16000) -> bytes:
    """Encode 16kHz mono float32 PCM into in-memory WAV bytes for Gemini AI STT."""
    import numpy as np

    pcm_int16 = (np.clip(audio_16k, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


class VoiceTranscriptResult(BaseModel):
    """Typed output of a hybrid AI / local CPU voice transcription."""

    text: str = ""
    ok: bool = True
    duration_sec: float = 0.0
    transcribe_ms: float = 0.0
    model_name: str = "tiny.en"
    error: str | None = None


class VoicePTTWatcher(BaseTrigger):
    """WASAPI Shared-Mode microphone capture + Gemini AI Audio STT with local faster-whisper fallback."""

    trigger_id = "voice_ptt"

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        model_name: str = "tiny.en",
        compute_type: str = "int8",
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        silence_seconds: float = 1.15,
        silence_rms_threshold: float = 0.007,
        mic_manager: MicAccessManager | None = None,
        cloud_stt_fn: Callable[[bytes], str] | None = None,
        cloud_stt_model_name: str = "gemini-3.5-flash-lite-stt",
        record_fn: Callable[[], tuple[Path, float]] | None = None,
        transcribe_fn: Callable[[str], str] | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._model_name = model_name
        self._compute_type = compute_type
        self._sample_rate = sample_rate
        self._max_seconds = max(2.0, max_seconds)
        self._silence_seconds = max(0.4, silence_seconds)
        self._silence_rms_threshold = max(0.001, silence_rms_threshold)
        self._mic_manager = mic_manager
        self._cloud_stt_fn = cloud_stt_fn
        self._cloud_stt_model_name = cloud_stt_model_name
        self._routing_mode = RoutingMode.AUTO
        self._custom_record_fn = record_fn
        self._custom_transcribe_fn = transcribe_fn

        self._lock = threading.RLock()
        self._on_audio_level: Callable[[float, str], None] | None = None
        self._model: Any | None = None
        self._model_load_error: str | None = None
        self._recording = False
        self._stop_recording_ev = threading.Event()
        self._mic_armed = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def mic_manager(self) -> MicAccessManager | None:
        return self._mic_manager

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    @property
    def mic_armed(self) -> bool:
        return self._mic_armed

    def set_routing_mode(self, mode: RoutingMode) -> None:
        """Sync routing mode so LOCAL_ONLY strictly uses offline faster-whisper."""
        self._routing_mode = mode

    def set_mic_armed(self, armed: bool) -> None:
        """Track explicit user Mic / Voice Mode state."""
        self._mic_armed = bool(armed)
        if not armed:
            self.stop_recording()

    def set_audio_level_callback(self, callback: Callable[[float, str], None] | None) -> None:
        """Attach a live audio RMS + state callback for the Animated Voice Orb during Talk capture."""
        self._on_audio_level = callback

    def _emit_audio_level(self, rms: float, state: str) -> None:
        cb = self._on_audio_level
        if callable(cb):
            try:
                norm = max(0.0, min(1.0, (rms - 0.002) / 0.075))
                cb(norm, state)
            except Exception:
                pass

    def stop_recording(self) -> None:
        """Signal any active recording capture to end early and transcribe immediately."""
        self._stop_recording_ev.set()

    def prewarm(self) -> bool:
        """Warm up audio readiness and local Whisper fallback."""
        if self._mic_manager is not None:
            try:
                self._mic_manager.ensure_mic_access(auto_unmute=True)
            except Exception:
                pass
        if self._custom_transcribe_fn is not None:
            return True
        # If cloud STT is active in AUTO/CLOUD mode, don't block startup loading local Whisper until needed
        if self._cloud_stt_fn is not None and self._routing_mode != RoutingMode.LOCAL_ONLY:
            return True
        try:
            self._get_whisper_model()
            return True
        except Exception as exc:
            logger.warning("Voice prewarm failed: %s", exc)
            return False

    def _can_use_cloud_stt(self) -> bool:
        return (
            self._custom_transcribe_fn is None
            and self._cloud_stt_fn is not None
            and self._routing_mode != RoutingMode.LOCAL_ONLY
        )

    def _get_whisper_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._model_name,
                    device="cpu",
                    compute_type=self._compute_type,
                )
                self._model_load_error = None
                return self._model
            except Exception as exc:
                self._model_load_error = str(exc)
                raise RuntimeError(f"Could not load CPU faster-whisper '{self._model_name}': {exc}") from exc

    def _open_capture_stream(self, block_sec: float) -> tuple[Any, int, int]:
        """Open WASAPI Shared Mode stream (via MicAccessManager) or default sounddevice stream."""
        if self._mic_manager is not None:
            stream, native_sr, channels, _api = self._mic_manager.open_shared_input_stream(
                dtype="float32",
                block_duration_sec=block_sec,
            )
            return stream, native_sr, channels

        import sounddevice as sd

        block_frames = max(256, int(self._sample_rate * block_sec))
        stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_frames,
        )
        return stream, self._sample_rate, 1

    def _record_audio_to_wav(self) -> tuple[Path, float]:
        if self._custom_record_fn is not None:
            return self._custom_record_fn()

        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Voice capture requires 'sounddevice' and 'numpy'.") from exc

        block_sec = 0.08
        max_blocks = max(6, int(math.ceil(self._max_seconds / block_sec)))
        silence_blocks_limit = max(4, int(math.ceil(self._silence_seconds / block_sec)))
        min_speech_blocks = 3

        pre_roll: collections.deque[Any] = collections.deque(maxlen=6)
        chunks: list[Any] = []
        heard_speech = False
        trailing_silence = 0
        noise_floor = 0.0035
        calib_blocks = 0
        self._stop_recording_ev.clear()
        self._recording = True
        t0 = time.monotonic()
        native_sr = self._sample_rate
        channels = 1

        try:
            stream, native_sr, channels = self._open_capture_stream(block_sec)
            block_frames = max(256, int(round(native_sr * block_sec)))
            with stream:
                for block_idx in range(max_blocks):
                    if self._stop_recording_ev.is_set():
                        break
                    if not heard_speech and block_idx * block_sec > 6.5:
                        break
                    data, _overflow = stream.read(block_frames)
                    mono_16k = resample_to_16k_mono(data, src_rate=native_sr, channels=channels)
                    rms = float(np.sqrt(np.mean(mono_16k * mono_16k))) if mono_16k.size else 0.0

                    if calib_blocks < 4:
                        calib_blocks += 1
                        noise_floor = (
                            max(noise_floor * 0.5, rms)
                            if calib_blocks == 1
                            else max(noise_floor, rms * 0.9)
                        )
                        pre_roll.append(mono_16k)
                        continue
                    dyn_thresh = min(0.03, max(self._silence_rms_threshold, noise_floor * 2.4))

                    if rms >= dyn_thresh:
                        if not heard_speech:
                            chunks.extend(pre_roll)
                            pre_roll.clear()
                        heard_speech = True
                        trailing_silence = 0
                        chunks.append(mono_16k)
                        self._emit_audio_level(rms, "hearing_speech")
                    elif heard_speech:
                        chunks.append(mono_16k)
                        trailing_silence += 1
                        self._emit_audio_level(rms, "hearing_speech")
                        if trailing_silence >= silence_blocks_limit and len(chunks) >= min_speech_blocks:
                            break
                    else:
                        noise_floor = 0.9 * noise_floor + 0.1 * rms
                        pre_roll.append(mono_16k)
                        self._emit_audio_level(rms * 0.35, "listening")
        except Exception as exc:
            raise RuntimeError(f"Microphone capture failed: {exc}") from exc
        finally:
            self._recording = False
            self._emit_audio_level(0.0, "thinking")

        duration = max(0.0, time.monotonic() - t0)
        if not heard_speech:
            raise RuntimeError(
                "I didn't hear any speech. Check that your microphone is not muted and speak a little closer."
            )

        pcm = _normalize_audio_float32(np.concatenate(chunks))
        pcm_int16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)

        fd, raw_path = tempfile.mkstemp(prefix="sidekick_ptt_", suffix=".wav")
        try:
            os.close(fd)
        except OSError:
            pass
        wav_path = Path(raw_path)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_int16.tobytes())

        return wav_path, round(duration, 2)

    @staticmethod
    def _load_wav_mono_16k(path: Path) -> tuple[Any, float] | None:
        """Load a WAV file directly into normalized 16kHz mono float32 numpy PCM."""
        if path.suffix.lower() != ".wav":
            return None
        try:
            import numpy as np

            with wave.open(str(path), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            if not raw or rate <= 0:
                return None

            if sampwidth == 2:
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 4:
                audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                return None

            duration = float(audio.shape[0] // max(1, n_channels)) / float(rate)
            mono_16k = resample_to_16k_mono(audio, src_rate=rate, channels=n_channels)
            return _normalize_audio_float32(mono_16k), duration
        except Exception:
            return None

    def _transcribe_audio_array(
        self,
        audio_16k: Any,
        *,
        duration: float,
        t0: float,
    ) -> VoiceTranscriptResult:
        """Run Gemini AI Audio STT first (when enabled/online), falling back to CPU faster-whisper."""
        import numpy as np

        if float(np.sqrt(np.mean(audio_16k * audio_16k))) < 0.002:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return VoiceTranscriptResult(
                text="",
                ok=False,
                duration_sec=round(duration, 2),
                transcribe_ms=round(elapsed_ms, 1),
                model_name=self._model_name,
                error="No speech detected. Try speaking slightly closer to the microphone.",
            )

        # 1. Primary AI Cloud Audio STT (Gemini 3.5 Flash Lite) when in AUTO or CLOUD mode
        if self._can_use_cloud_stt() and self._cloud_stt_fn is not None:
            try:
                wav_bytes = _float32_to_wav_bytes(audio_16k, sample_rate=16000)
                ai_text = str(self._cloud_stt_fn(wav_bytes) or "").strip()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return VoiceTranscriptResult(
                    text=ai_text,
                    ok=bool(ai_text),
                    duration_sec=round(duration, 2),
                    transcribe_ms=round(elapsed_ms, 1),
                    model_name=self._cloud_stt_model_name,
                    error=None if ai_text else "No clear speech detected.",
                )
            except Exception as exc:
                logger.info("Cloud AI STT unavailable (%s); falling back to local faster-whisper.", exc)

        # 2. Automatic Offline / Local CPU faster-whisper fallback (0 GPU VRAM)
        try:
            model = self._get_whisper_model()
            segments, info = model.transcribe(
                audio_16k,
                beam_size=1,
                vad_filter=False,
                language="en",
                condition_on_previous_text=False,
                initial_prompt=_WHISPER_INITIAL_PROMPT,
            )
            transcript = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
            if _is_hallucination(transcript):
                transcript = ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            dur = float(getattr(info, "duration", 0.0) or duration)
            return VoiceTranscriptResult(
                text=transcript,
                ok=bool(transcript),
                duration_sec=round(dur, 2),
                transcribe_ms=round(elapsed_ms, 1),
                model_name=self._model_name,
                error=None if transcript else "No speech detected. Try speaking slightly closer to the microphone.",
            )
        except Exception as exc:
            return VoiceTranscriptResult(ok=False, model_name=self._model_name, error=str(exc))

    def transcribe_pcm(self, pcm_int16: Any, *, sample_rate: int = 16000, channels: int = 1) -> VoiceTranscriptResult:
        """Transcribe an in-memory PCM buffer via Gemini AI STT or local faster-whisper."""
        import numpy as np

        t0 = time.perf_counter()
        arr = np.asarray(pcm_int16)
        if arr.size == 0:
            return VoiceTranscriptResult(ok=False, model_name=self._model_name, error="Empty audio buffer.")

        duration = float(arr.size // max(1, channels)) / float(max(1, sample_rate))
        mono_16k = _normalize_audio_float32(resample_to_16k_mono(arr, src_rate=sample_rate, channels=channels))
        return self._transcribe_audio_array(mono_16k, duration=duration, t0=t0)

    def transcribe_file(self, wav_path: str | Path) -> VoiceTranscriptResult:
        """Transcribe a WAV audio file via custom hook, Gemini AI STT, or CPU faster-whisper."""
        p = Path(wav_path)
        if not p.is_file():
            return VoiceTranscriptResult(
                ok=False,
                model_name=self._model_name,
                error=f"Audio file not found: {p}",
            )

        t0 = time.perf_counter()
        if self._custom_transcribe_fn is not None:
            try:
                text = str(self._custom_transcribe_fn(str(p)) or "").strip()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return VoiceTranscriptResult(
                    text=text,
                    ok=bool(text),
                    transcribe_ms=round(elapsed_ms, 1),
                    model_name=self._model_name,
                    error=None if text else "No speech detected in audio.",
                )
            except Exception as exc:
                return VoiceTranscriptResult(
                    ok=False,
                    model_name=self._model_name,
                    error=str(exc),
                )

        loaded = self._load_wav_mono_16k(p)
        if loaded is not None:
            return self._transcribe_audio_array(loaded[0], duration=loaded[1], t0=t0)

        try:
            model = self._get_whisper_model()
            segments, info = model.transcribe(
                str(p),
                beam_size=1,
                vad_filter=False,
                language="en",
                condition_on_previous_text=False,
                initial_prompt=_WHISPER_INITIAL_PROMPT,
            )
            transcript = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
            if _is_hallucination(transcript):
                transcript = ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            dur = float(getattr(info, "duration", 0.0) or 0.0)
            return VoiceTranscriptResult(
                text=transcript,
                ok=bool(transcript),
                duration_sec=round(dur, 2),
                transcribe_ms=round(elapsed_ms, 1),
                model_name=self._model_name,
                error=None if transcript else "No speech detected.",
            )
        except Exception as exc:
            return VoiceTranscriptResult(ok=False, model_name=self._model_name, error=str(exc))

    def record_and_transcribe(self, *, mode: RoutingMode | None = None) -> VoiceTranscriptResult:
        """Capture one spoken command via WASAPI Shared Mode and transcribe."""
        if self._recording:
            self.stop_recording()
            return VoiceTranscriptResult(
                ok=False,
                model_name=self._model_name,
                error="Stopped active recording.",
            )

        if mode is not None:
            self.set_routing_mode(mode)

        wav_path: Path | None = None
        cleanup_temp = self._custom_record_fn is None
        try:
            wav_path, dur = self._record_audio_to_wav()
            result = self.transcribe_file(wav_path)
            if result.duration_sec <= 0.0:
                result.duration_sec = dur
            return result
        except Exception as exc:
            return VoiceTranscriptResult(
                ok=False,
                model_name=self._model_name,
                error=str(exc),
            )
        finally:
            if cleanup_temp and wav_path is not None:
                try:
                    wav_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def start(self) -> None:
        """Standby start: Push-to-Talk never records continuously in the background."""
        return None

    def stop(self) -> None:
        """Stop any in-progress voice capture cleanly."""
        self.stop_recording()
