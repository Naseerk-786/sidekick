"""On-demand Snap & Help capture + opt-in Watch Mode (mss + ctypes Win32 + lazy CPU RapidOCR)."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import re
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from core.contracts import AgentEvent
from core.event_bus import EventBus
from core.ports import BaseTrigger

logger = logging.getLogger(__name__)

_ERROR_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Traceback", re.compile(r"traceback\s*\(most recent call last\)", flags=re.I)),
    ("SyntaxError", re.compile(r"\bSyntaxError\b")),
    ("TypeError", re.compile(r"\bTypeError\b")),
    ("ValueError", re.compile(r"\bValueError\b")),
    ("NameError", re.compile(r"\bNameError\b")),
    ("KeyError", re.compile(r"\bKeyError\b")),
    ("IndexError", re.compile(r"\bIndexError\b")),
    ("AttributeError", re.compile(r"\bAttributeError\b")),
    ("ImportError", re.compile(r"\b(?:ModuleNotFoundError|ImportError)\b")),
    ("RuntimeError", re.compile(r"\bRuntimeError\b")),
    ("AssertionError", re.compile(r"\bAssertionError\b")),
    ("ZeroDivisionError", re.compile(r"\bZeroDivisionError\b")),
    ("FileNotFoundError", re.compile(r"\bFileNotFoundError\b")),
    ("CUDA OOM", re.compile(r"CUDA\s+out\s+of\s+memory|OutOfMemoryError", flags=re.I)),
    ("Pytest Failed", re.compile(r"={3,}\s*FAILURES\s*={3,}|\bFAILED\s+tests[\\/]")),
    ("Exception", re.compile(r"\b[A-Z][A-Za-z]+(?:Error|Exception):\s+\S+")),
)

_DEV_WINDOW_KEYWORDS = (
    "visual studio code",
    "antigravity",
    "cursor",
    "jupyter",
    "colab",
    "pycharm",
    "powershell",
    "windows terminal",
    "command prompt",
    "cmd.exe",
    "anaconda",
    "localhost:",
    "127.0.0.1:",
    "python",
    "zed",
)


class WindowInfo(BaseModel):
    """Lightweight Win32 foreground window descriptor."""

    hwnd: int | None = None
    title: str = ""
    rect: tuple[int, int, int, int] | None = None  # (left, top, right, bottom)


class CaptureResult(BaseModel):
    """Metadata and optional OCR extraction for a captured frame."""

    image_path: str
    window_title: str = ""
    hwnd: int | None = None
    width: int = 0
    height: int = 0
    ocr_text: str = ""
    error_cues: list[str] = Field(default_factory=list)
    pixel_diff: float = 1.0
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def get_window_info(hwnd: int | None = None) -> WindowInfo:
    """Query Win32 title and bounding rect for hwnd (or foreground window) via pure ctypes."""
    if sys.platform != "win32":
        return WindowInfo(hwnd=hwnd)
    try:
        user32 = ctypes.windll.user32
        target_hwnd = int(hwnd) if hwnd else int(user32.GetForegroundWindow())
        if not target_hwnd:
            return WindowInfo()

        length = int(user32.GetWindowTextLengthW(target_hwnd))
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(target_hwnd, buf, length + 1)
            title = buf.value.strip()

        rect = wintypes.RECT()
        bounds: tuple[int, int, int, int] | None = None
        if user32.GetWindowRect(target_hwnd, ctypes.byref(rect)):
            if rect.right > rect.left and rect.bottom > rect.top:
                bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))

        return WindowInfo(hwnd=target_hwnd, title=title, rect=bounds)
    except Exception:
        return WindowInfo(hwnd=hwnd)


def detect_error_cues(text: str) -> list[str]:
    """Detect structured coding/runtime error cues in OCR or terminal text."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    for label, pat in _ERROR_CUE_PATTERNS:
        if label == "Exception" and any(h != "Traceback" for h in hits):
            continue
        if pat.search(text):
            hits.append(label)
    return hits


def is_developer_window(title: str) -> bool:
    """Return True if window title looks like an IDE, notebook, or terminal."""
    lower = (title or "").lower()
    if not lower or "sidekick" in lower:
        return False
    return any(kw in lower for kw in _DEV_WINDOW_KEYWORDS)


def compute_pixel_diff(img_a_path: str | Path, img_b_path: str | Path) -> float:
    """Compute fast normalized L1 pixel difference [0.0, 1.0] on 64x36 grayscale thumbnails."""
    try:
        from PIL import Image
    except ImportError:
        return 1.0
    try:
        with Image.open(img_a_path) as im_a, Image.open(img_b_path) as im_b:
            ga = im_a.convert("L").resize((64, 36)).tobytes()
            gb = im_b.convert("L").resize((64, 36)).tobytes()
        if not ga or len(ga) != len(gb):
            return 1.0
        diff_sum = sum(abs(a - b) for a, b in zip(ga, gb))
        return round(diff_sum / (len(ga) * 255.0), 4)
    except Exception:
        return 1.0


class ScreenWatcher(BaseTrigger):
    """Handles on-demand Snap & Help captures and opt-in background Watch Mode (Eye toggle)."""

    trigger_id = "screen_watch"

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        capture_dir: str | Path = "data/visual_kb/captures",
        max_saved_captures: int = 24,
        max_edge_px: int = 1280,
        watch_interval_sec: float = 2.5,
        pixel_diff_threshold: float = 0.015,
        error_cooldown_sec: float = 15.0,
        ocr_fn: Callable[[str], str] | None = None,
        capture_fn: Callable[[int | None], tuple[str, int, int, str]] | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._capture_dir = Path(capture_dir)
        self._max_saved_captures = max(4, max_saved_captures)
        self._max_edge_px = max(320, max_edge_px)
        self._watch_interval_sec = max(0.5, watch_interval_sec)
        self._pixel_diff_threshold = max(0.0, pixel_diff_threshold)
        self._error_cooldown_sec = max(1.0, error_cooldown_sec)
        self._custom_ocr_fn = ocr_fn
        self._custom_capture_fn = capture_fn

        self._rapidocr: Any | None = None
        self._rapidocr_attempted = False
        self._watching = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._last_frame_path: str | None = None
        self._last_error_hash: str = ""
        self._last_error_at: float = 0.0

    @property
    def is_watching(self) -> bool:
        return self._watching

    @property
    def capture_dir(self) -> Path:
        return self._capture_dir

    def _get_ocr_engine(self) -> Any | None:
        if self._rapidocr_attempted:
            return self._rapidocr
        self._rapidocr_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr = RapidOCR()
        except Exception as exc:
            logger.info("RapidOCR unavailable (%s); continuing without local OCR.", exc)
            self._rapidocr = None
        return self._rapidocr

    def extract_ocr_text(self, image_path: str) -> str:
        """Run lazy CPU RapidOCR (or injected ocr_fn) on an image path."""
        if self._custom_ocr_fn is not None:
            try:
                return str(self._custom_ocr_fn(image_path) or "").strip()
            except Exception:
                return ""
        engine = self._get_ocr_engine()
        if engine is None:
            return ""
        try:
            result, _elapse = engine(str(image_path))
            if not result:
                return ""
            lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
            return "\n".join(lines).strip()
        except Exception as exc:
            logger.debug("RapidOCR failed on %s: %s", image_path, exc)
            return ""

    def _prune_old_captures(self) -> None:
        try:
            if not self._capture_dir.is_dir():
                return
            files = sorted(
                [p for p in self._capture_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in files[self._max_saved_captures :]:
                try:
                    stale.unlink()
                except OSError:
                    continue
        except OSError:
            pass

    def _grab_to_png(self, target_hwnd: int | None) -> tuple[str, int, int, str]:
        if self._custom_capture_fn is not None:
            return self._custom_capture_fn(target_hwnd)

        win_info = get_window_info(target_hwnd)
        self._capture_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:21]
        out_path = self._capture_dir / f"snap_{stamp}.png"

        try:
            import mss
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Screen capture requires 'mss' and 'Pillow'.") from exc

        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            # monitors[0] is the virtual bounding box; monitors[1] is primary monitor
            primary = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            virt = sct.monitors[0]
            region = dict(primary)

            if win_info.rect is not None:
                l, t, r, b = win_info.rect
                cl = max(virt["left"], l)
                ct = max(virt["top"], t)
                cr = min(virt["left"] + virt["width"], r)
                cb = min(virt["top"] + virt["height"], b)
                if (cr - cl) >= 200 and (cb - ct) >= 150:
                    region = {"left": cl, "top": ct, "width": cr - cl, "height": cb - ct}

            shot = sct.grab(region)
            img = Image.frombytes("RGB", shot.size, shot.rgb)

        w, h = img.size
        max_dim = max(w, h)
        if max_dim > self._max_edge_px:
            scale = self._max_edge_px / float(max_dim)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            w, h = img.size

        img.save(str(out_path), format="PNG", optimize=True)
        self._prune_old_captures()
        return str(out_path), w, h, win_info.title

    def capture_frame(
        self,
        *,
        target_hwnd: int | None = None,
        run_ocr: bool = True,
        push_to_bus: bool = True,
    ) -> CaptureResult:
        """Capture the target window (or primary monitor), optionally OCR, and push to EventBus ring buffer."""
        image_path, w, h, title = self._grab_to_png(target_hwnd)

        diff = 1.0
        with self._lock:
            prev = self._last_frame_path
            if prev and Path(prev).is_file() and prev != image_path:
                diff = compute_pixel_diff(prev, image_path)
            self._last_frame_path = image_path

        ocr_text = self.extract_ocr_text(image_path) if run_ocr else ""
        cues = detect_error_cues(ocr_text)

        if push_to_bus and self._event_bus is not None:
            self._event_bus.frame_buffer.push(image_path)

        return CaptureResult(
            image_path=image_path,
            window_title=title,
            hwnd=target_hwnd,
            width=w,
            height=h,
            ocr_text=ocr_text,
            error_cues=cues,
            pixel_diff=diff,
        )

    def watch_step(self) -> CaptureResult | None:
        """Execute one opt-in Watch Mode tick (public for deterministic unit testing)."""
        if self._custom_capture_fn is None:
            win = get_window_info()
            if not is_developer_window(win.title):
                return None
            target_hwnd = win.hwnd
        else:
            target_hwnd = None

        cap = self.capture_frame(target_hwnd=target_hwnd, run_ocr=False, push_to_bus=True)
        if cap.pixel_diff < self._pixel_diff_threshold:
            return cap

        ocr_text = self.extract_ocr_text(cap.image_path)
        cues = detect_error_cues(ocr_text)
        cap.ocr_text = ocr_text
        cap.error_cues = cues

        if cues and self._event_bus is not None:
            err_sig = hashlib.sha256(f"{'|'.join(cues)}:{ocr_text[:240]}".encode("utf-8", errors="ignore")).hexdigest()
            now = time.monotonic()
            with self._lock:
                is_dup = err_sig == self._last_error_hash and (now - self._last_error_at) < self._error_cooldown_sec
                if not is_dup:
                    self._last_error_hash = err_sig
                    self._last_error_at = now
            if not is_dup:
                self._event_bus.publish(
                    AgentEvent(
                        trigger="snap",
                        text=f"Watch Mode detected {', '.join(cues[:3])} in {cap.window_title or 'active window'}.",
                        target_hwnd=cap.hwnd,
                        frames=[cap.image_path],
                        metadata={
                            "watch_mode": True,
                            "eye_enabled": True,
                            "error_cues": cues,
                            "ocr_text": ocr_text[:2000],
                            "window_title": cap.window_title,
                        },
                    )
                )
        return cap

    def set_watching(self, enabled: bool) -> None:
        """Arm or disarm opt-in Watch Mode (tied to the sidebar/pill Eye button)."""
        with self._lock:
            if enabled == self._watching:
                return
            self._watching = enabled
            if enabled:
                self._stop_event.clear()
                self._thread = threading.Thread(target=self._watch_loop, name="SidekickWatchMode", daemon=True)
                self._thread.start()
            else:
                self._stop_event.set()
                t = self._thread
                self._thread = None
                if t is not None and t.is_alive():
                    t.join(timeout=1.0)

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.watch_step()
            except Exception as exc:
                logger.debug("Watch Mode tick error: %s", exc)
            self._stop_event.wait(self._watch_interval_sec)

    def start(self) -> None:
        """Start ScreenWatcher in standby (opt-in Watch Mode stays off until Eye is toggled ON)."""
        return None

    def stop(self) -> None:
        """Stop Watch Mode cleanly and release background thread."""
        self.set_watching(False)
