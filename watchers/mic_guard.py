"""Crash-free Windows microphone access verifier, WASAPI shared-stream selector, and concurrent mic-app detector.

Intentionally avoids ``comtypes`` / ``pycaw`` COM pointers inside the multi-threaded Qt process
to prevent Windows COM apartment / garbage-collector access violations in ``_ctypes.pyd``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_PROTECTED_PROCESS_NAMES = frozenset(
    {
        "system",
        "idle",
        "svchost.exe",
        "audiodg.exe",
        "csrss.exe",
        "wininit.exe",
        "winlogon.exe",
        "services.exe",
        "lsass.exe",
        "smss.exe",
        "dwm.exe",
        "explorer.exe",
        "sihost.exe",
        "taskhostw.exe",
        "runtimebroker.exe",
        "searchhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "ctfmon.exe",
        "conhost.exe",
    }
)


class ActiveMicApp(BaseModel):
    """Another application currently holding an active Windows microphone session."""

    app_name: str
    exe_path: str = ""
    pids: list[int] = Field(default_factory=list)
    is_packaged: bool = False
    can_release: bool = False


class MicHealthStatus(BaseModel):
    """Live microphone readiness, shared-stream selection, and concurrent app report."""

    ready: bool = False
    privacy_allowed: bool = True
    desktop_apps_allowed: bool = True
    device_index: int | None = None
    device_name: str = ""
    host_api: str = ""
    native_sample_rate: int = 16000
    channels: int = 1
    shared_mode: bool = True
    muted: bool = False
    volume_pct: float = 100.0
    was_auto_unmuted: bool = False
    other_active_apps: list[ActiveMicApp] = Field(default_factory=list)
    exclusive_lock_detected: bool = False
    summary: str = "Microphone standby"
    error: str = ""


def resample_to_16k_mono(frames: Any, *, src_rate: int, channels: int = 1) -> Any:
    """Convert float32 or int16 multi-channel/high-rate PCM cleanly into 16kHz mono float32."""
    import numpy as np

    arr = np.asarray(frames)
    if arr.dtype == np.int16:
        flt = arr.astype(np.float32) / 32768.0
    else:
        flt = arr.astype(np.float32)

    if channels > 1 and flt.ndim == 2 and flt.shape[1] >= channels:
        flt = flt[:, :channels].mean(axis=1)
    elif channels > 1 and flt.ndim == 1 and flt.size % channels == 0:
        flt = flt.reshape(-1, channels).mean(axis=1)
    else:
        flt = flt.reshape(-1)

    if flt.size <= 1 or src_rate <= 0 or src_rate == 16000:
        return flt.astype(np.float32)

    target_len = max(1, int(round(flt.shape[0] * (16000.0 / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=flt.shape[0], dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    return np.interp(x_new, x_old, flt).astype(np.float32)


class MicAccessManager:
    """Ensures Sidekick gets shared Windows microphone access alongside other apps without COM crashes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._probe_lock = threading.Lock()
        self._last_status: MicHealthStatus | None = None
        self._cached_stream_cfg: dict[str, Any] | None = None
        self._active_streams: int = 0

    @property
    def last_status(self) -> MicHealthStatus | None:
        with self._lock:
            return self._last_status

    @staticmethod
    def check_windows_mic_privacy() -> tuple[bool, bool]:
        """Return (global_mic_allowed, desktop_nonpackaged_allowed) from Windows ConsentStore."""
        if sys.platform != "win32":
            return True, True
        import winreg

        def _read_consent(root: Any, subkey: str) -> str | None:
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "Value")
                    return str(val).strip().lower()
            except OSError:
                return None

        base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
        hklm_val = _read_consent(winreg.HKEY_LOCAL_MACHINE, base)
        hkcu_val = _read_consent(winreg.HKEY_CURRENT_USER, base)
        nonpkg_val = _read_consent(winreg.HKEY_CURRENT_USER, base + r"\NonPackaged")

        global_ok = (hklm_val != "deny") and (hkcu_val != "deny")
        desktop_ok = global_ok and (nonpkg_val != "deny")
        return global_ok, desktop_ok

    @staticmethod
    def check_and_fix_endpoint_volume(*, auto_unmute: bool = True) -> tuple[bool, float, bool]:
        """Return safe defaults without touching in-process comtypes COM pointers."""
        _ = auto_unmute
        return False, 100.0, False

    @staticmethod
    def detect_other_mic_apps() -> list[ActiveMicApp]:
        """Detect other currently running applications actively capturing microphone audio."""
        if sys.platform != "win32":
            return []
        import winreg

        own_pids: set[int] = {os.getpid()}
        running_by_exe: dict[str, list[int]] = {}
        running_by_name: dict[str, list[int]] = {}
        try:
            import psutil

            try:
                me = psutil.Process(os.getpid())
                if me.parent():
                    own_pids.add(me.parent().pid)
            except Exception:
                pass

            for proc in psutil.process_iter(["pid", "name", "exe"]):
                try:
                    pid = int(proc.info["pid"])
                    if pid in own_pids:
                        continue
                    pname = str(proc.info.get("name") or "").strip()
                    pexe = str(proc.info.get("exe") or "").strip()
                    if pname:
                        running_by_name.setdefault(pname.lower(), []).append(pid)
                    if pexe:
                        running_by_exe.setdefault(os.path.normcase(pexe), []).append(pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception as exc:
            logger.debug("psutil mic process scan skipped: %s", exc)

        sidekick_venv_norm = os.path.normcase(str(Path(sys.executable).resolve()))
        base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
        detected: dict[str, ActiveMicApp] = {}

        def _scan(subkey: str, *, packaged: bool) -> None:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                    idx = 0
                    while True:
                        try:
                            entry = winreg.EnumKey(key, idx)
                            idx += 1
                        except OSError:
                            break
                        if entry == "NonPackaged":
                            _scan(subkey + r"\NonPackaged", packaged=False)
                            continue
                        try:
                            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey + "\\" + entry) as sk:
                                start_t, _ = winreg.QueryValueEx(sk, "LastUsedTimeStart")
                                stop_t, _ = winreg.QueryValueEx(sk, "LastUsedTimeStop")
                        except OSError:
                            continue
                        if not (int(start_t or 0) > 0 and int(stop_t or 0) == 0):
                            continue

                        if not packaged:
                            exe_path = entry.replace("#", "\\")
                            exe_norm = os.path.normcase(exe_path)
                            if exe_norm == sidekick_venv_norm or "sidekick" in exe_norm:
                                continue
                            app_base = Path(exe_path).name or entry
                            pids = list(running_by_exe.get(exe_norm) or running_by_name.get(app_base.lower()) or [])
                            if running_by_name and not pids:
                                continue
                            can_rel = (
                                bool(pids)
                                and app_base.lower() not in _PROTECTED_PROCESS_NAMES
                                and app_base.lower() not in {"python.exe", "pythonw.exe"}
                            )
                            detected[app_base.lower()] = ActiveMicApp(
                                app_name=app_base,
                                exe_path=exe_path,
                                pids=pids,
                                is_packaged=False,
                                can_release=can_rel,
                            )
                        else:
                            pkg_short = entry.split("_", 1)[0]
                            label = pkg_short.split(".")[-1] or pkg_short
                            matched_pids: list[int] = []
                            for rname, rpids in running_by_name.items():
                                if label.lower() in rname:
                                    matched_pids.extend(rpids)
                            can_rel = bool(matched_pids) and all(
                                label.lower() not in prot for prot in _PROTECTED_PROCESS_NAMES
                            )
                            detected[pkg_short.lower()] = ActiveMicApp(
                                app_name=label,
                                exe_path=entry,
                                pids=matched_pids,
                                is_packaged=True,
                                can_release=can_rel,
                            )
            except OSError:
                pass

        _scan(base, packaged=True)
        return list(detected.values())

    def _probe_best_stream_config(self) -> tuple[dict[str, Any] | None, bool, str]:
        """Select the best shared-mode input configuration (WASAPI Shared Mode first, MME fallback)."""
        with self._probe_lock:
            try:
                import sounddevice as sd
            except ImportError as exc:
                return None, False, f"Audio dependencies unavailable: {exc}"

            hostapis = list(sd.query_hostapis())
            devices = list(sd.query_devices())
            candidates: list[tuple[int, int, int, str, Any, bool]] = []

            # Priority 1: Windows WASAPI Shared Mode (simultaneous multi-app mic sharing!)
            wasapi_idx = next((i for i, h in enumerate(hostapis) if "WASAPI" in str(h.get("name", ""))), None)
            if wasapi_idx is not None:
                ws_settings = sd.WasapiSettings(exclusive=False)
                def_in = int(hostapis[wasapi_idx].get("default_input_device", -1))
                ordered_wasapi: list[int] = []
                if 0 <= def_in < len(devices) and int(devices[def_in].get("max_input_channels", 0)) > 0:
                    ordered_wasapi.append(def_in)
                for idx, dev in enumerate(devices):
                    if (
                        dev.get("hostapi") == wasapi_idx
                        and int(dev.get("max_input_channels", 0)) > 0
                        and idx not in ordered_wasapi
                        and "stereo mix" not in str(dev.get("name", "")).lower()
                    ):
                        ordered_wasapi.append(idx)
                for idx in ordered_wasapi:
                    dev = devices[idx]
                    sr = int(dev.get("default_samplerate") or 48000)
                    max_ch = max(1, min(2, int(dev.get("max_input_channels", 1))))
                    candidates.append((idx, sr, 1, "Windows WASAPI (Shared)", ws_settings, True))
                    if max_ch > 1:
                        candidates.append((idx, sr, max_ch, "Windows WASAPI (Shared)", ws_settings, True))

            # Priority 2: MME shared stream fallback
            mme_idx = next((i for i, h in enumerate(hostapis) if "MME" in str(h.get("name", ""))), None)
            if mme_idx is not None:
                def_mme = int(hostapis[mme_idx].get("default_input_device", -1))
                if 0 <= def_mme < len(devices) and int(devices[def_mme].get("max_input_channels", 0)) > 0:
                    candidates.append((def_mme, 16000, 1, "MME (Shared)", None, True))
                    sr_mme = int(devices[def_mme].get("default_samplerate") or 44100)
                    candidates.append((def_mme, sr_mme, 1, "MME (Shared)", None, True))

            exclusive_error_seen = False
            last_err = "No working microphone input device found."
            for dev_idx, sr, ch, api_label, extra, is_shared in candidates:
                try:
                    sd.check_input_settings(
                        device=dev_idx,
                        samplerate=sr,
                        channels=ch,
                        dtype="float32",
                        extra_settings=extra,
                    )
                    cfg = {
                        "device": dev_idx,
                        "device_name": str(devices[dev_idx].get("name", f"Device {dev_idx}")),
                        "samplerate": sr,
                        "channels": ch,
                        "host_api": api_label,
                        "extra_settings": extra,
                        "shared_mode": is_shared,
                    }
                    return cfg, exclusive_error_seen, ""
                except Exception as exc:
                    msg = str(exc)
                    last_err = msg
                    if any(tok in msg.lower() for tok in ("-9985", "device unavailable", "in use", "exclusive")):
                        exclusive_error_seen = True
                    continue

            return None, exclusive_error_seen, last_err

    def ensure_mic_access(self, *, auto_unmute: bool = True, force_probe: bool = False) -> MicHealthStatus:
        """Verify Windows mic privacy, detect concurrent apps, and validate shared capture."""
        _ = auto_unmute
        global_ok, desktop_ok = self.check_windows_mic_privacy()
        other_apps = self.detect_other_mic_apps()

        if not global_ok or not desktop_ok:
            status = MicHealthStatus(
                ready=False,
                privacy_allowed=global_ok,
                desktop_apps_allowed=desktop_ok,
                other_active_apps=other_apps,
                summary="Windows Microphone Privacy is turned OFF for desktop apps.",
                error="Enable 'Let desktop apps access your microphone' in Windows Privacy Settings.",
            )
            with self._lock:
                self._last_status = status
            return status

        with self._lock:
            cached = None if force_probe else self._cached_stream_cfg

        excl_seen = False
        err_msg = ""
        if cached is None:
            cached, excl_seen, err_msg = self._probe_best_stream_config()
            if cached is not None:
                with self._lock:
                    self._cached_stream_cfg = cached

        if cached is None:
            app_names = ", ".join(a.app_name for a in other_apps)
            if excl_seen or other_apps:
                summary = (
                    f"Microphone locked exclusively by {app_names or 'another application'}. "
                    "Use '/mic release' to free it for Sidekick."
                )
            else:
                summary = f"Microphone unavailable: {err_msg}"
            status = MicHealthStatus(
                ready=False,
                privacy_allowed=global_ok,
                desktop_apps_allowed=desktop_ok,
                other_active_apps=other_apps,
                exclusive_lock_detected=bool(excl_seen or other_apps),
                summary=summary,
                error=err_msg,
            )
            with self._lock:
                self._last_status = status
            return status

        shared_note = ""
        if other_apps:
            names = ", ".join(a.app_name for a in other_apps[:3])
            shared_note = f" · Sharing mic simultaneously with {names}"
        summary = (
            f"Mic Ready · {cached['device_name']} [{cached['host_api']} @ {cached['samplerate']}Hz]"
            f"{shared_note}"
        )
        status = MicHealthStatus(
            ready=True,
            privacy_allowed=True,
            desktop_apps_allowed=True,
            device_index=int(cached["device"]),
            device_name=str(cached["device_name"]),
            host_api=str(cached["host_api"]),
            native_sample_rate=int(cached["samplerate"]),
            channels=int(cached["channels"]),
            shared_mode=bool(cached["shared_mode"]),
            other_active_apps=other_apps,
            exclusive_lock_detected=excl_seen,
            summary=summary,
        )
        with self._lock:
            self._last_status = status
        return status

    def open_shared_input_stream(
        self,
        *,
        dtype: str = "float32",
        block_duration_sec: float = 0.08,
        callback: Callable[..., None] | None = None,
    ) -> tuple[Any, int, int, str]:
        """Open a shared-mode sounddevice.InputStream that coexists simultaneously with other mic apps."""
        import sounddevice as sd

        with self._lock:
            cfg = self._cached_stream_cfg
        if cfg is None:
            st = self.ensure_mic_access(force_probe=True)
            with self._lock:
                cfg = self._cached_stream_cfg
            if cfg is None:
                raise RuntimeError(st.error or st.summary or "Microphone stream could not be opened.")

        sr = int(cfg["samplerate"])
        ch = int(cfg["channels"])
        blocksize = max(256, int(round(sr * block_duration_sec)))
        kwargs: dict[str, Any] = {
            "device": int(cfg["device"]),
            "samplerate": sr,
            "channels": ch,
            "dtype": dtype,
            "blocksize": blocksize,
        }
        if cfg.get("extra_settings") is not None:
            kwargs["extra_settings"] = cfg["extra_settings"]
        if callback is not None:
            kwargs["callback"] = callback

        try:
            return sd.InputStream(**kwargs), sr, ch, str(cfg["host_api"])
        except Exception:
            self.ensure_mic_access(force_probe=True)
            with self._lock:
                cfg = self._cached_stream_cfg
            if cfg is None:
                raise
            sr = int(cfg["samplerate"])
            ch = int(cfg["channels"])
            kwargs = {
                "device": int(cfg["device"]),
                "samplerate": sr,
                "channels": ch,
                "dtype": dtype,
                "blocksize": max(256, int(round(sr * block_duration_sec))),
            }
            if cfg.get("extra_settings") is not None:
                kwargs["extra_settings"] = cfg["extra_settings"]
            if callback is not None:
                kwargs["callback"] = callback
            return sd.InputStream(**kwargs), sr, ch, str(cfg["host_api"])

    def release_conflicting_app(self, target_app: str) -> tuple[bool, str]:
        """Gracefully close a user-owned mic-holding app after explicit user confirmation."""
        clean_target = (target_app or "").strip().lower()
        if not clean_target:
            return False, "No application name specified."
        if clean_target in _PROTECTED_PROCESS_NAMES or clean_target in {"python.exe", "pythonw.exe"}:
            return False, f"Refusing to stop protected or host process `{target_app}`."

        apps = self.detect_other_mic_apps()
        matched: ActiveMicApp | None = None
        for app in apps:
            if app.app_name.lower() == clean_target or clean_target in app.app_name.lower():
                matched = app
                break

        if matched is None:
            return False, f"`{target_app}` is not currently holding the microphone."
        if not matched.can_release or not matched.pids:
            return False, f"`{matched.app_name}` cannot be closed automatically; adjust its mic toggle directly."

        import psutil

        closed = 0
        own_pid = os.getpid()
        for pid in matched.pids:
            if pid == own_pid:
                continue
            try:
                proc = psutil.Process(pid)
                if proc.name().lower() in _PROTECTED_PROCESS_NAMES:
                    continue
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except psutil.TimeoutExpired:
                    pass
                closed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        self.ensure_mic_access(force_probe=True)
        if closed > 0:
            return True, f"Released microphone from `{matched.app_name}` ({closed} process stopped). Sidekick mic is ready."
        return False, f"Could not close `{matched.app_name}` (permission denied or already exited)."

    @staticmethod
    def open_mic_privacy_settings() -> bool:
        if sys.platform != "win32" or not hasattr(os, "startfile"):
            return False
        try:
            os.startfile("ms-settings:privacy-microphone")  # noqa: S606
            return True
        except OSError:
            return False

    @staticmethod
    def open_sound_settings() -> bool:
        if sys.platform != "win32" or not hasattr(os, "startfile"):
            return False
        try:
            os.startfile("ms-settings:sound")  # noqa: S606
            return True
        except OSError:
            return False
