"""Real-time, near-zero-gap conversational voice via Gemini Live API (gemini-live-1) with full workspace tools.

Uses pure ``aiohttp`` + ``sounddevice`` + ``numpy`` (zero new pip dependencies, zero in-process
COM/comtypes pointers inside Qt):
  - Streams 16 kHz mono PCM microphone audio in real time over ``BidiGenerateContent`` WebSocket.
  - Plays 24 kHz native neural audio responses (default voice ``Fola``) resampled cleanly to the
    Windows WASAPI Shared Mode output sample rate (e.g. 48 kHz) with <20 ms barge-in flush.
  - Bridges Gemini Live function calls directly to Sidekick's ``RuleCoordinator`` so the voice
    agent has full control over the user's workspace behind all security & confirmation gates.
  - Intercepts ``Hey Sidekick switch off`` for instant, completely silent app termination.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agents.coordinator import is_shutdown_command
from core.contracts import AgentEvent, AgentResponse, RoutingMode
from orchestrator.providers import _load_dotenv_key
from watchers.mic_guard import MicAccessManager, resample_to_16k_mono

logger = logging.getLogger(__name__)

GEMINI_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

_LIVE_SYSTEM_INSTRUCTION = (
    "You are Sidekick, a warm, natural, ultra-responsive AI desktop companion running on the user's Windows PC. "
    "Talk like a smart, friendly human colleague: keep spoken replies crisp, clear, and conversational "
    "(usually 1 to 3 short sentences), with zero markdown formatting, bullet syntax, or raw file paths read aloud. "
    "You have the EXACT SAME full workspace, file-system, Gmail, Google Drive, GitHub, app, browser, and research "
    "capabilities as Sidekick Text Mode through the `run_sidekick_command` tool.\n"
    "RULES:\n"
    "1. Whenever the user asks you to open ANY folder/file/app/website, create/edit/move/rename/organize/search files "
    "anywhere on their PC or in Google Drive, share a Google Drive file, check/read/search/summarize their connected "
    "Gmail or latest mail/messages, check Git/GitHub, summarize a YouTube video or webpage, or do ANY desktop/workspace "
    "action, ALWAYS call `run_sidekick_command` with a clear command BEFORE answering. Never claim you performed an "
    "action without calling the tool.\n"
    "2. The user's Gmail is connected via OAuth API inside Sidekick. Whenever they ask about mail, emails, latest mail, "
    "inbox, or recent messages, pass `'check my latest mail'` or `'/gmail ...'` to `run_sidekick_command` — NEVER ask "
    "to open Proton Mail or an external mail app unless they explicitly say 'Proton Mail'.\n"
    "3. If `run_sidekick_command` reports `needs_confirmation: true`, naturally ask the user if they want to allow "
    "that action. When they reply yes or no, call `confirm_pending_action`.\n"
    "4. If the user says 'switch off', 'hey sidekick switch off', 'turn off sidekick', 'quit sidekick', or "
    "'shut down sidekick', immediately call `switch_off_sidekick` and DO NOT speak any words or goodbye.\n"
    "5. For general conversation, coding questions, brainstorming, or explanations, talk back immediately and naturally."
)


def strip_leading_zero_pcm(raw_pcm: bytes) -> bytes:
    """Discard empty or <= 4-byte all-zero leading 24 kHz PCM chunks (Gemini Live best practice)."""
    if not raw_pcm:
        return b""
    if len(raw_pcm) <= 4 and all(b == 0 for b in raw_pcm):
        return b""
    return raw_pcm


def resample_pcm_24k_to_float32(raw_pcm_24k: bytes, *, target_rate: int) -> Any:
    """Convert 24 kHz 16-bit LE mono PCM bytes into float32 samples at ``target_rate`` Hz."""
    import numpy as np

    if not raw_pcm_24k or len(raw_pcm_24k) < 2:
        return np.empty(0, dtype=np.float32)
    usable_len = len(raw_pcm_24k) - (len(raw_pcm_24k) % 2)
    if usable_len <= 0:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(raw_pcm_24k[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
    if target_rate <= 0 or target_rate == 24000 or samples.size <= 1:
        return samples
    out_len = max(1, int(round(samples.size * (float(target_rate) / 24000.0))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=out_len, dtype=np.float32)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def build_live_setup_payload(
    *,
    model: str = "models/gemini-live-1",
    voice_name: str = "Fola",
    active_workspace: str = "",
) -> dict[str, Any]:
    """Construct the v1beta BidiGenerateContent setup payload for Gemini Live with workspace tools."""
    model_id = model if model.startswith("models/") else f"models/{model}"
    sys_text = _LIVE_SYSTEM_INSTRUCTION
    if active_workspace:
        sys_text += f"\nCurrent active workspace folder: {active_workspace}."

    return {
        "setup": {
            "model": model_id,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name or "Fola",
                        }
                    }
                },
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
            "systemInstruction": {"parts": [{"text": sys_text}]},
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "run_sidekick_command",
                            "description": (
                                "Execute any desktop, file, folder, app, Git, GitHub, Gmail, browser, "
                                "code, or research command in the user's Windows workspace via Sidekick."
                            ),
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {
                                    "command": {
                                        "type": "STRING",
                                        "description": (
                                            "Clear natural-language command or slash command, e.g. "
                                            "'open dl practical folder', 'check git status', "
                                            "'open youtube in brave', 'list recent emails', 'find plan'."
                                        ),
                                    }
                                },
                                "required": ["command"],
                            },
                        },
                        {
                            "name": "confirm_pending_action",
                            "description": (
                                "Approve or reject a pending Sidekick confirmation request after the user "
                                "explicitly answers yes or no."
                            ),
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {
                                    "approve": {
                                        "type": "BOOLEAN",
                                        "description": "True to allow/approve, False to cancel/deny.",
                                    }
                                },
                                "required": ["approve"],
                            },
                        },
                        {
                            "name": "switch_off_sidekick",
                            "description": (
                                "Immediately and silently terminate the Sidekick application when the user "
                                "says 'switch off', 'hey sidekick switch off', 'turn off sidekick', or 'quit'."
                            ),
                            "parameters": {"type": "OBJECT", "properties": {}},
                        },
                    ]
                }
            ],
        }
    }


class _StreamingAudioPlayer:
    """Dedicated blocking sounddevice output thread for gapless 24 kHz Gemini Live audio playback."""

    def __init__(
        self,
        *,
        on_playing_changed: Callable[[bool], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
    ) -> None:
        self._on_playing_changed = on_playing_changed
        self._on_audio_level = on_audio_level
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._stop_ev = threading.Event()
        self._flush_gen = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._playing = False
        self._last_played_at: float = 0.0
        self._stream_rate: int = 48000

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing or (time.monotonic() - self._last_played_at) < 0.22

    def _set_playing(self, playing: bool) -> None:
        changed = False
        with self._lock:
            if playing != self._playing:
                self._playing = playing
                changed = True
            if playing:
                self._last_played_at = time.monotonic()
        if changed and callable(self._on_playing_changed):
            try:
                self._on_playing_changed(playing)
            except Exception:
                pass

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="SidekickLiveSpeaker",
                daemon=True,
            )
            self._thread.start()

    def enqueue_pcm_24k(self, raw_pcm: bytes) -> None:
        cleaned = strip_leading_zero_pcm(raw_pcm)
        if not cleaned or self._stop_ev.is_set():
            return
        try:
            self._queue.put_nowait(cleaned)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(cleaned)
            except (queue.Empty, queue.Full):
                pass

    def flush(self) -> None:
        """Instantly discard buffered audio for <20 ms barge-in interruption."""
        with self._lock:
            self._flush_gen += 1
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._set_playing(False)

    def stop(self) -> None:
        self._stop_ev.set()
        self.flush()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.8)

    @staticmethod
    def _open_output_stream() -> tuple[Any, int, int]:
        import sounddevice as sd

        hostapis = list(sd.query_hostapis())
        devices = list(sd.query_devices())
        candidates: list[tuple[int, int, int, Any]] = []

        # Priority 1: WASAPI Shared Mode at native rate (shares speakers cleanly with Spotify/YouTube!)
        wasapi_idx = next((i for i, h in enumerate(hostapis) if "WASAPI" in str(h.get("name", ""))), None)
        if wasapi_idx is not None:
            def_out = int(hostapis[wasapi_idx].get("default_output_device", -1))
            if 0 <= def_out < len(devices) and int(devices[def_out].get("max_output_channels", 0)) > 0:
                sr = int(devices[def_out].get("default_samplerate") or 48000)
                ws_cfg = sd.WasapiSettings(exclusive=False)
                candidates.append((def_out, sr, 1, ws_cfg))
                if int(devices[def_out].get("max_output_channels", 1)) >= 2:
                    candidates.append((def_out, sr, 2, ws_cfg))

        # Priority 2: MME fallback (supports 24 kHz or 44.1 kHz)
        mme_idx = next((i for i, h in enumerate(hostapis) if "MME" in str(h.get("name", ""))), None)
        if mme_idx is not None:
            def_mme = int(hostapis[mme_idx].get("default_output_device", -1))
            if 0 <= def_mme < len(devices) and int(devices[def_mme].get("max_output_channels", 0)) > 0:
                candidates.append((def_mme, 24000, 1, None))
                sr_mme = int(devices[def_mme].get("default_samplerate") or 44100)
                candidates.append((def_mme, sr_mme, 1, None))

        last_err: Exception | None = None
        for dev_idx, sr, ch, extra in candidates:
            try:
                stream = sd.OutputStream(
                    device=dev_idx,
                    samplerate=sr,
                    channels=ch,
                    dtype="float32",
                    blocksize=max(256, int(round(sr * 0.03))),
                    extra_settings=extra,
                )
                return stream, sr, ch
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Could not open audio output stream: {last_err}")

    def _run_loop(self) -> None:
        import numpy as np

        stream = None
        try:
            stream, out_sr, out_ch = self._open_output_stream()
            self._stream_rate = out_sr
            slice_frames = max(256, int(round(out_sr * 0.03)))  # 30ms slices for instant flush
            with stream:
                while not self._stop_ev.is_set():
                    try:
                        chunk = self._queue.get(timeout=0.12)
                    except queue.Empty:
                        if self._playing and (time.monotonic() - self._last_played_at) >= 0.25:
                            self._set_playing(False)
                        continue
                    if chunk is None or self._stop_ev.is_set():
                        break
                    with self._lock:
                        gen_before = self._flush_gen
                    mono = resample_pcm_24k_to_float32(chunk, target_rate=out_sr)
                    if mono.size == 0:
                        continue
                    self._set_playing(True)
                    if callable(self._on_audio_level):
                        rms = float(np.sqrt(np.mean(mono * mono)))
                        try:
                            self._on_audio_level(min(1.0, rms * 3.8))
                        except Exception:
                            pass
                    for start in range(0, mono.size, slice_frames):
                        if self._stop_ev.is_set():
                            break
                        with self._lock:
                            if self._flush_gen != gen_before:
                                break
                        part = mono[start : start + slice_frames]
                        if out_ch > 1:
                            buf = np.repeat(part[:, np.newaxis], out_ch, axis=1)
                        else:
                            buf = part[:, np.newaxis]
                        stream.write(buf)
                        with self._lock:
                            self._last_played_at = time.monotonic()
        except Exception as exc:
            logger.warning("Gemini Live speaker playback stopped: %s", exc)
        finally:
            self._set_playing(False)


class GeminiLiveVoiceSession:
    """Manages a persistent full-duplex Gemini Live voice session wired to Sidekick's coordinator."""

    def __init__(
        self,
        *,
        coordinator: Any,
        mic_manager: MicAccessManager | None = None,
        api_key: str | None = None,
        model: str = "models/gemini-live-1",
        voice_name: str = "Fola",
        ws_url: str = GEMINI_LIVE_WS_URL,
        on_audio_level: Callable[[float, str], None] | None = None,
        on_user_transcript: Callable[[str], None] | None = None,
        on_model_transcript: Callable[[str], None] | None = None,
        on_tool_response: Callable[[AgentResponse], None] | None = None,
        on_status_changed: Callable[[str, str], None] | None = None,
        on_terminate_requested: Callable[[], None] | None = None,
        on_fallback_to_local: Callable[[str], None] | None = None,
        foreground_provider: Callable[[], int | None] | None = None,
    ) -> None:
        self._coordinator = coordinator
        self._mic_manager = mic_manager
        self._api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or _load_dotenv_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
            )
        ).strip()
        self._model = model
        self._voice_name = voice_name or "Fola"
        self._ws_url = ws_url
        self._on_audio_level = on_audio_level
        self._on_user_transcript = on_user_transcript
        self._on_model_transcript = on_model_transcript
        self._on_tool_response = on_tool_response
        self._on_status_changed = on_status_changed
        self._on_terminate_requested = on_terminate_requested
        self._on_fallback_to_local = on_fallback_to_local
        self._foreground_provider = foreground_provider or (lambda: None)

        self._lock = threading.RLock()
        self._running = False
        self._stop_ev = threading.Event()
        self._silent_shutdown = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._audio_in_queue: asyncio.Queue[bytes] | None = None
        self._mic_thread: threading.Thread | None = None
        self._player = _StreamingAudioPlayer(
            on_playing_changed=self._on_player_state,
            on_audio_level=lambda lvl: self._emit_level(lvl, "speaking"),
        )
        self._user_buf: list[str] = []
        self._model_buf: list[str] = []
        self._last_error: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_speaking(self) -> bool:
        return self._player.is_playing

    @property
    def last_error(self) -> str:
        return self._last_error

    def _emit_level(self, level: float, state: str) -> None:
        if callable(self._on_audio_level) and not self._silent_shutdown:
            try:
                self._on_audio_level(max(0.0, min(1.0, float(level))), state)
            except Exception:
                pass

    def _emit_status(self, state: str, message: str) -> None:
        if callable(self._on_status_changed) and not self._silent_shutdown:
            try:
                self._on_status_changed(state, message)
            except Exception:
                pass

    def _on_player_state(self, playing: bool) -> None:
        if self._silent_shutdown:
            return
        if playing:
            self._emit_level(0.55, "speaking")
            self._emit_status("speaking", "Speaking... (speak or tap orb to interrupt)")
        elif self._running:
            self._emit_level(0.0, "listening")
            self._emit_status("listening", "Live Voice · Listening...")

    def interrupt_playback(self) -> None:
        """Immediately silence active speaker playback (<20 ms)."""
        self._player.flush()

    def start(self) -> bool:
        """Start the real-time Gemini Live session on background threads."""
        if not self.is_configured:
            self._last_error = "Gemini API key not configured."
            return False
        with self._lock:
            if self._running:
                return True
            self._running = True
            self._silent_shutdown = False
            self._stop_ev.clear()
            self._last_error = ""
            self._thread = threading.Thread(
                target=self._run_session_thread,
                name="SidekickGeminiLive",
                daemon=True,
            )
            self._thread.start()
        return True

    def stop(self) -> None:
        """Stop microphone streaming, speaker playback, and close WebSocket cleanly."""
        with self._lock:
            self._running = False
            self._stop_ev.set()
            loop = self._loop
            t = self._thread
            self._thread = None
            mt = self._mic_thread
            self._mic_thread = None

        self._player.stop()
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(self._cancel_loop_tasks, loop)
            except Exception:
                pass
        if mt is not None and mt.is_alive() and mt is not threading.current_thread():
            mt.join(timeout=0.8)
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)

    @staticmethod
    def _cancel_loop_tasks(loop: asyncio.AbstractEventLoop) -> None:
        for task in asyncio.all_tasks(loop):
            task.cancel()

    def _trigger_silent_shutdown(self) -> None:
        if self._silent_shutdown:
            return
        self._silent_shutdown = True
        self._stop_ev.set()
        self._player.flush()
        if callable(self._on_terminate_requested):
            try:
                self._on_terminate_requested()
            except Exception:
                pass

    def _open_mic_stream(self, block_sec: float) -> tuple[Any, int, int]:
        if self._mic_manager is not None:
            stream, native_sr, channels, _api = self._mic_manager.open_shared_input_stream(
                dtype="float32",
                block_duration_sec=block_sec,
                callback=None,
            )
            return stream, native_sr, channels

        import sounddevice as sd

        block_frames = max(256, int(round(16000 * block_sec)))
        stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=block_frames,
        )
        return stream, 16000, 1

    def _mic_capture_loop(self) -> None:
        """Continuously capture 40 ms WASAPI Shared Mode mic frames -> 16 kHz mono int16 PCM."""
        import numpy as np

        block_sec = 0.04
        barge_in_streak = 0
        try:
            stream, native_sr, channels = self._open_mic_stream(block_sec)
            block_frames = max(160, int(round(native_sr * block_sec)))
            with stream:
                while not self._stop_ev.is_set() and self._running:
                    data, _overflow = stream.read(block_frames)
                    if self._stop_ev.is_set():
                        break
                    mono_16k = resample_to_16k_mono(data, src_rate=native_sr, channels=channels)
                    if mono_16k.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(mono_16k * mono_16k)))
                    playing = self._player.is_playing

                    if playing:
                        # Smart speaker-echo guard with instant loud-voice barge-in!
                        if rms >= 0.085:
                            barge_in_streak += 1
                            if barge_in_streak >= 2:
                                self._player.flush()
                                send_arr = mono_16k
                                self._emit_level(min(1.0, (rms - 0.002) / 0.075), "hearing_speech")
                            else:
                                send_arr = mono_16k * 0.02
                        else:
                            barge_in_streak = 0
                            send_arr = mono_16k * 0.02
                    else:
                        barge_in_streak = 0
                        send_arr = mono_16k
                        norm_lvl = max(0.0, min(1.0, (rms - 0.002) / 0.075))
                        if rms >= 0.010:
                            self._emit_level(norm_lvl, "hearing_speech")
                        else:
                            self._emit_level(norm_lvl * 0.3, "listening")

                    pcm_bytes = (np.clip(send_arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    loop = self._loop
                    q = self._audio_in_queue
                    if loop is not None and q is not None and loop.is_running():
                        loop.call_soon_threadsafe(self._push_audio_chunk, q, pcm_bytes)
        except Exception as exc:
            logger.warning("Gemini Live mic stream stopped: %s", exc)
            self._last_error = str(exc)

    @staticmethod
    def _push_audio_chunk(q: asyncio.Queue[bytes], chunk: bytes) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(chunk)
        except asyncio.QueueFull:
            pass

    def _execute_tool_sync(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a Gemini Live tool call safely through Sidekick's RuleCoordinator & policy guardrails."""
        if name == "switch_off_sidekick":
            self._trigger_silent_shutdown()
            return {"ok": True, "action": "terminating_silently"}

        try:
            hwnd = self._foreground_provider()
        except Exception:
            hwnd = None

        if name == "confirm_pending_action":
            approve = bool(args.get("approve", False))
            cmd_text = "yes allow" if approve else "no don't allow"
        else:
            cmd_text = str(args.get("command") or "").strip()

        if not cmd_text:
            return {"ok": False, "error": "No command provided."}

        if is_shutdown_command(cmd_text):
            self._trigger_silent_shutdown()
            return {"ok": True, "action": "terminating_silently"}

        event = AgentEvent(
            trigger="voice",
            text=cmd_text,
            mode=RoutingMode.AUTO,
            target_hwnd=hwnd,
            metadata={
                "gemini_live_tool": True,
                "interaction_mode": "voice",
                "origin_trigger": "voice",
            },
        )
        resp: AgentResponse = self._coordinator.handle(event)
        if isinstance(resp.metadata, dict) and resp.metadata.get("terminate_app"):
            self._trigger_silent_shutdown()
            return {"ok": True, "action": "terminating_silently"}

        # Surface real cards/results in the Sidekick sidebar without double-speaking via Windows TTS
        ui_resp = resp.model_copy(
            update={
                "metadata": {
                    **(resp.metadata or {}),
                    "suppress_local_tts": True,
                    "gemini_live_tool": True,
                }
            }
        )
        if callable(self._on_tool_response) and not self._silent_shutdown:
            try:
                self._on_tool_response(ui_resp)
            except Exception:
                pass

        result: dict[str, Any] = {
            "ok": bool(resp.ok),
            "result": (resp.message or "")[:1500],
        }
        if resp.proposal is not None:
            result["needs_confirmation"] = True
            result["confirmation_summary"] = resp.proposal.summary
        return result

    async def handle_server_message(self, obj: dict[str, Any], send_json: Callable[[dict[str, Any]], Any]) -> bool:
        """Process one decoded JSON server event from Gemini Live; returns False to stop session."""
        if self._silent_shutdown:
            return False

        if "goAway" in obj:
            logger.info("Gemini Live received GoAway — will reconnect cleanly.")
            return False

        if "toolCall" in obj:
            calls = (obj["toolCall"] or {}).get("functionCalls") or []
            responses: list[dict[str, Any]] = []
            for call in calls:
                cid = str(call.get("id") or "")
                cname = str(call.get("name") or "")
                cargs = call.get("args") if isinstance(call.get("args"), dict) else {}
                self._emit_status("thinking", f"Running {cargs.get('command', cname)}...")
                self._emit_level(0.0, "thinking")
                out = await asyncio.to_thread(self._execute_tool_sync, cname, cargs)
                if self._silent_shutdown:
                    return False
                responses.append({"id": cid, "name": cname, "response": out})
            if responses and not self._silent_shutdown:
                await send_json({"toolResponse": {"functionResponses": responses}})
            return True

        sc = obj.get("serverContent")
        if not isinstance(sc, dict):
            return True

        # User speech transcription — check instant silent switch-off first!
        in_tx = sc.get("inputTranscription")
        if isinstance(in_tx, dict) and in_tx.get("text"):
            piece = str(in_tx["text"])
            self._user_buf.append(piece)
            joined_user = "".join(self._user_buf).strip()
            if is_shutdown_command(joined_user):
                self._trigger_silent_shutdown()
                return False

        # Barge-in interruption signaled by Gemini Live -> flush speaker buffer immediately!
        if sc.get("interrupted"):
            self._player.flush()
            self._model_buf.clear()
            self._emit_status("listening", "Live Voice · Listening...")

        # Native 24 kHz streaming audio chunks
        model_turn = sc.get("modelTurn")
        if isinstance(model_turn, dict):
            if self._user_buf:
                final_user = "".join(self._user_buf).strip()
                self._user_buf.clear()
                if final_user and callable(self._on_user_transcript):
                    try:
                        self._on_user_transcript(final_user)
                    except Exception:
                        pass
            for part in model_turn.get("parts") or []:
                inline = part.get("inlineData") if isinstance(part, dict) else None
                if isinstance(inline, dict) and inline.get("data"):
                    try:
                        raw_pcm = base64.b64decode(inline["data"])
                        self._player.enqueue_pcm_24k(raw_pcm)
                    except Exception:
                        pass

        # Model speech transcription
        out_tx = sc.get("outputTranscription")
        if isinstance(out_tx, dict) and out_tx.get("text"):
            self._model_buf.append(str(out_tx["text"]))

        if sc.get("turnComplete"):
            if self._user_buf:
                final_user = "".join(self._user_buf).strip()
                self._user_buf.clear()
                if final_user and callable(self._on_user_transcript):
                    try:
                        self._on_user_transcript(final_user)
                    except Exception:
                        pass
            if self._model_buf:
                final_model = "".join(self._model_buf).strip()
                self._model_buf.clear()
                if final_model and callable(self._on_model_transcript):
                    try:
                        self._on_model_transcript(final_model)
                    except Exception:
                        pass

        return True

    async def _run_live_ws(self) -> None:
        import aiohttp

        active_ws = ""
        try:
            active_ws = str(getattr(self._coordinator, "active_workspace", "") or getattr(self._coordinator, "_default_root", "") or "")
        except Exception:
            pass

        setup_payload = build_live_setup_payload(
            model=self._model,
            voice_name=self._voice_name,
            active_workspace=active_ws,
        )
        self._audio_in_queue = asyncio.Queue(maxsize=48)
        self._player.start()
        self._emit_status("thinking", "Connecting to Live Voice...")

        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(
                self._ws_url,
                headers={"x-goog-api-key": self._api_key},
                timeout=12.0,
                heartbeat=20.0,
            ) as ws:
                await ws.send_json(setup_payload)
                setup_msg = await asyncio.wait_for(ws.receive(), timeout=10.0)
                if setup_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    raise RuntimeError(f"Gemini Live setup rejected (code={ws.close_code}).")

                self._emit_status("listening", "Live Voice Connected · Just talk naturally")
                self._emit_level(0.0, "listening")

                # Start mic capture thread once WebSocket handshake completes
                self._mic_thread = threading.Thread(
                    target=self._mic_capture_loop,
                    name="SidekickLiveMic",
                    daemon=True,
                )
                self._mic_thread.start()

                async def _send_loop() -> None:
                    assert self._audio_in_queue is not None
                    while not self._stop_ev.is_set() and self._running:
                        try:
                            pcm = await asyncio.wait_for(self._audio_in_queue.get(), timeout=0.5)
                        except asyncio.TimeoutError:
                            continue
                        if self._stop_ev.is_set() or self._silent_shutdown:
                            break
                        b64 = base64.b64encode(pcm).decode("ascii")
                        await ws.send_json(
                            {
                                "realtimeInput": {
                                    "audio": {
                                        "mimeType": "audio/pcm;rate=16000",
                                        "data": b64,
                                    }
                                }
                            }
                        )

                async def _recv_loop() -> None:
                    while not self._stop_ev.is_set() and self._running:
                        msg = await ws.receive()
                        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            raw = msg.data
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            raw = msg.data.decode("utf-8", errors="ignore")
                        else:
                            continue
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        keep_going = await self.handle_server_message(obj, ws.send_json)
                        if not keep_going:
                            break

                send_task = asyncio.create_task(_send_loop())
                recv_task = asyncio.create_task(_recv_loop())
                done, pending = await asyncio.wait(
                    {send_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                for d in done:
                    exc = d.exception()
                    if exc and not isinstance(exc, asyncio.CancelledError):
                        raise exc

    def _run_session_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        retries = 0
        try:
            while self._running and not self._stop_ev.is_set() and not self._silent_shutdown:
                try:
                    loop.run_until_complete(self._run_live_ws())
                    if self._stop_ev.is_set() or self._silent_shutdown or not self._running:
                        break
                    # Normal reconnection (e.g. GoAway or 120s inactivity timeout)
                    retries += 1
                    if retries > 4:
                        break
                    time.sleep(0.35)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.warning("Gemini Live session error: %s", exc)
                    if not self._running or self._stop_ev.is_set() or self._silent_shutdown:
                        break
                    if callable(self._on_fallback_to_local):
                        try:
                            self._on_fallback_to_local(str(exc))
                        except Exception:
                            pass
                    break
        finally:
            self._player.stop()
            try:
                loop.close()
            except Exception:
                pass
            with self._lock:
                self._loop = None
                self._running = False
                if self._thread is threading.current_thread():
                    self._thread = None
