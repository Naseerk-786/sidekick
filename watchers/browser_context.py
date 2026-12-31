"""Crash-isolated active browser URL detection, YouTube transcript fetching, and article extraction.

Uses a hidden PowerShell Windows UI Automation child process so zero ``comtypes``/COM pointers
ever enter Sidekick's multi-threaded Qt process.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'()]+", re.IGNORECASE)
_BARE_YT_RE = re.compile(
    r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s]*v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})",
    re.IGNORECASE,
)


class ActiveBrowserTab(BaseModel):
    """Sanitized metadata for the active browser tab currently open on screen."""

    title: str = ""
    url: str = ""
    hwnd: int | None = None
    browser: str = ""
    is_youtube: bool = False
    video_id: str | None = None


def normalize_url(raw: str) -> str:
    """Normalize display URLs read from Chromium address bars (e.g. 'youtube.com/watch?v=...')."""
    txt = (raw or "").strip().strip("\"'<>")
    if not txt:
        return ""
    if txt.lower().startswith(("http://", "https://")):
        return txt
    if re.match(r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:[/:?#].*)?$", txt):
        return f"https://{txt}"
    return ""


def extract_youtube_video_id(text: str) -> str | None:
    """Extract an 11-character YouTube video ID from any watch/shorts/youtu.be/embed/live URL."""
    if not text:
        return None
    m = _BARE_YT_RE.search(text)
    if m:
        return m.group(1)
    norm = normalize_url(text)
    if norm:
        try:
            parsed = urllib.parse.urlparse(norm)
            host = (parsed.hostname or "").lower()
            if "youtube.com" in host:
                qs = urllib.parse.parse_qs(parsed.query)
                vid = (qs.get("v") or [""])[0].strip()
                if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
                    return vid
            elif host == "youtu.be":
                seg = parsed.path.strip("/").split("/")[0]
                if re.fullmatch(r"[A-Za-z0-9_-]{11}", seg):
                    return seg
        except Exception:
            pass
    return None


def extract_url_from_text(text: str) -> str | None:
    """Find an explicit http(s) or YouTube URL inside a user's prompt."""
    if not text:
        return None
    m = _URL_IN_TEXT_RE.search(text)
    if m:
        return m.group(0).rstrip(".,);!?")
    yt_id = extract_youtube_video_id(text)
    if yt_id:
        return f"https://www.youtube.com/watch?v={yt_id}"
    return None


def _detect_browser_name(title: str) -> str:
    low = (title or "").lower()
    for name in ("Brave", "Chrome", "Edge", "Firefox", "Opera", "Vivaldi", "Arc"):
        if name.lower() in low:
            return name
    return "Browser"


def detect_active_browser_context(
    target_hwnd: int | None = None,
    *,
    prefer_youtube: bool = False,
    timeout_sec: float = 4.0,
) -> ActiveBrowserTab | None:
    """Read the active browser window title & URL via crash-isolated Windows UI Automation."""
    if sys.platform != "win32":
        return None

    ps_script = r"""
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::RootElement
$cond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Window
)
$wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
$out = @()
foreach ($w in $wins) {
    $name = ''
    try { $name = $w.Current.Name } catch { continue }
    if ($name -match 'Brave|Chrome|Edge|Firefox|Opera|Vivaldi|Arc|YouTube') {
        $hwnd = 0
        try { $hwnd = [int]$w.Current.NativeWindowHandle } catch {}
        $url = ''
        try {
            $editCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                [System.Windows.Automation.ControlType]::Edit
            )
            $edits = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $editCond)
            foreach ($e in $edits) {
                $ename = ''
                try { $ename = $e.Current.Name } catch {}
                if ($ename -match 'Address|Search|URL|Location') {
                    $vp = $null
                    if ($e.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vp)) {
                        $val = $vp.Current.Value
                        if ($val) { $url = $val; break }
                    }
                }
            }
        } catch {}
        $out += [PSCustomObject]@{ title=$name; hwnd=$hwnd; url=$url }
    }
}
if ($out.Count -eq 0) { '[]' } else { ConvertTo-Json -InputObject @($out) -Compress }
"""
    try:
        from core.subprocess_utils import hidden_subprocess_kwargs

        enc = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-EncodedCommand",
                enc,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            **hidden_subprocess_kwargs(),
        )
        raw = (proc.stdout or "").strip()
        if not raw:
            return None
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list) or not parsed:
            return None

        tabs: list[ActiveBrowserTab] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = normalize_url(str(item.get("url") or ""))
            hwnd_val = int(item.get("hwnd") or 0) or None
            vid = extract_youtube_video_id(url)
            is_yt = bool(vid or "youtube.com" in url.lower() or "youtube" in title.lower())
            tabs.append(
                ActiveBrowserTab(
                    title=title,
                    url=url,
                    hwnd=hwnd_val,
                    browser=_detect_browser_name(title),
                    is_youtube=is_yt,
                    video_id=vid,
                )
            )

        if not tabs:
            return None

        # Priority 1: If caller wants YouTube specifically, prefer an open tab actively playing a video
        if prefer_youtube:
            yt_playing = [t for t in tabs if t.video_id]
            if yt_playing:
                if target_hwnd:
                    exact = next((t for t in yt_playing if t.hwnd == target_hwnd), None)
                    if exact is not None:
                        return exact
                return yt_playing[0]
            yt_any = [t for t in tabs if t.is_youtube]
            if yt_any:
                return yt_any[0]

        # Priority 2: Exact foreground target HWND match
        if target_hwnd:
            exact = next((t for t in tabs if t.hwnd == target_hwnd), None)
            if exact is not None:
                return exact

        # Priority 3: First open browser tab with a video or valid URL
        with_vid = next((t for t in tabs if t.video_id), None)
        if with_vid is not None:
            return with_vid
        with_url = next((t for t in tabs if t.url), None)
        return with_url or tabs[0]
    except Exception as exc:
        logger.debug("Active browser UIA inspection skipped: %s", exc)
        return None


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def fetch_youtube_oembed(video_id: str, *, timeout_sec: float = 6.0) -> dict[str, str]:
    """Fetch public YouTube video title and channel name via oEmbed (zero API key required)."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(watch_url, safe='')}&format=json"
    try:
        req = urllib.request.Request(
            oembed_url,
            headers={"User-Agent": "SidekickResearch/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "title": str(data.get("title") or "").strip(),
            "author": str(data.get("author_name") or "").strip(),
            "thumbnail_url": str(data.get("thumbnail_url") or "").strip(),
            "url": watch_url,
        }
    except Exception as exc:
        logger.debug("YouTube oEmbed lookup failed for %s: %s", video_id, exc)
        return {"title": "", "author": "", "thumbnail_url": "", "url": watch_url}


def fetch_youtube_transcript(
    video_id: str,
    *,
    max_chars: int = 18000,
) -> dict[str, Any]:
    """Fetch timestamped YouTube transcript using youtube-transcript-api v1+ cleanly."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        return {"ok": False, "text": "", "language": "", "segment_count": 0, "error": str(exc)}

    try:
        api = YouTubeTranscriptApi()
        snippets: list[Any] = []
        lang_code = "en"
        try:
            fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB", "en-IN", "hi"])
            snippets = list(fetched)
            lang_code = str(getattr(fetched, "language_code", "en") or "en")
        except Exception:
            # Fallback: inspect available tracks and fetch/translate the first available caption track
            tlist = api.list(video_id)
            chosen = None
            for tr in tlist:
                chosen = tr
                if getattr(tr, "language_code", "").startswith("en"):
                    break
            if chosen is not None:
                try:
                    if not getattr(chosen, "language_code", "").startswith("en") and getattr(chosen, "is_translatable", False):
                        chosen = chosen.translate("en")
                except Exception:
                    pass
                fetched = chosen.fetch()
                snippets = list(fetched)
                lang_code = str(getattr(chosen, "language_code", "auto") or "auto")

        if not snippets:
            return {
                "ok": False,
                "text": "",
                "language": "",
                "segment_count": 0,
                "error": "No captions/transcript available for this video.",
            }

        lines: list[str] = []
        last_bucket = -1
        for seg in snippets:
            text_val = str(getattr(seg, "text", None) or (seg.get("text") if isinstance(seg, dict) else "") or "").strip()
            start_val = float(getattr(seg, "start", None) or (seg.get("start") if isinstance(seg, dict) else 0.0) or 0.0)
            if not text_val:
                continue
            clean = " ".join(text_val.replace("\n", " ").split())
            # Add compact timestamp anchor every ~25 seconds so detailed notes can cite real timestamps
            bucket = int(start_val // 25)
            if bucket != last_bucket:
                lines.append(f"[{_fmt_ts(start_val)}] {clean}")
                last_bucket = bucket
            else:
                if lines:
                    lines[-1] = f"{lines[-1]} {clean}"
                else:
                    lines.append(f"[{_fmt_ts(start_val)}] {clean}")

        full_text = "\n".join(lines).strip()
        if len(full_text) > max_chars:
            # Keep beginning, middle, and ending evenly so long lectures aren't truncated blindly at start
            head = full_text[: int(max_chars * 0.45)]
            mid_start = max(0, (len(full_text) // 2) - int(max_chars * 0.125))
            mid = full_text[mid_start : mid_start + int(max_chars * 0.25)]
            tail = full_text[-int(max_chars * 0.28) :]
            full_text = f"{head}\n\n[...middle section...]\n{mid}\n\n[...later section...]\n{tail}"

        return {
            "ok": True,
            "text": full_text,
            "language": lang_code,
            "segment_count": len(snippets),
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "language": "",
            "segment_count": 0,
            "error": str(exc)[:220],
        }


def fetch_webpage_article(url: str, *, max_chars: int = 16000) -> dict[str, Any]:
    """Fetch and extract clean main text from any article/docs/research webpage via trafilatura."""
    norm = normalize_url(url)
    if not norm:
        return {"ok": False, "title": "", "text": "", "url": url, "error": "Invalid URL."}
    try:
        import trafilatura

        downloaded = trafilatura.fetch_url(norm)
        if not downloaded:
            return {"ok": False, "title": "", "text": "", "url": norm, "error": "Could not download webpage."}
        extracted = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            output_format="txt",
        )
        title = ""
        try:
            meta = trafilatura.extract_metadata(downloaded)
            if meta is not None and getattr(meta, "title", None):
                title = str(meta.title).strip()
        except Exception:
            pass
        body = (extracted or "").strip()
        if len(body) > max_chars:
            body = body[:max_chars] + "\n...[truncated]..."
        return {
            "ok": bool(body),
            "title": title,
            "text": body,
            "url": norm,
            "error": "" if body else "No readable article text extracted.",
        }
    except Exception as exc:
        return {"ok": False, "title": "", "text": "", "url": norm, "error": str(exc)[:220]}
