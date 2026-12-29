"""Swappable pure-stdlib BaseModelProvider adapters (Ollama, Gemini Cloud, OpenAI-compatible)."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from core.contracts import ModelRequest, ModelResponse
from core.ports import BaseModelProvider

_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", flags=re.I)

_DEFAULT_SYSTEM_PROMPT = (
    "You are Sidekick, a concise, accurate, local-first Windows desktop assistant. "
    "Answer clearly without filler. Never claim to have executed filesystem or shell mutations."
)


def _strip_think_tags(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.I)[-1].strip()
    return cleaned


def _encode_image_b64(image_path: str) -> tuple[str, str] | None:
    try:
        p = Path(image_path)
        if not p.is_file():
            return None
        size = p.stat().st_size
        if size <= 0 or size > _MAX_IMAGE_BYTES:
            return None
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        mime, _ = mimetypes.guess_type(str(p))
        return data, mime or "image/png"
    except OSError:
        return None


def _history_to_messages(history: list[dict[str, Any]], *, limit: int = 6) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    for turn in history[-limit:]:
        user_txt = turn.get("user_text") or turn.get("content")
        role = turn.get("role")
        if role in {"user", "assistant"} and isinstance(turn.get("content"), str) and turn["content"].strip():
            msgs.append({"role": role, "content": turn["content"].strip()})
        elif isinstance(user_txt, str) and user_txt.strip() and not user_txt.startswith(("approve:", "cancel:")):
            msgs.append({"role": "user", "content": user_txt.strip()})
            intent = turn.get("intent")
            if isinstance(intent, str) and intent.strip():
                msgs.append({"role": "assistant", "content": f"[Handled intent: {intent}]"})
    return msgs


class OllamaProvider(BaseModelProvider):
    """Local Ollama REST provider (/api/chat) with Qwen3 fast-mode and single-slot keep_alive."""

    provider_id = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        default_model: str = "qwen3:4b",
        timeout_sec: float = 30.0,
        keep_alive: str = "2m",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._timeout_sec = timeout_sec
        self._keep_alive = keep_alive
        self._models_cache: list[str] | None = None
        self._models_cached_at: float = 0.0

    @property
    def default_model(self) -> str:
        return self._default_model

    def list_installed_models(self, *, force: bool = False) -> list[str]:
        """Return installed Ollama model names (cached 15s), or [] when daemon is unreachable."""
        now = time.monotonic()
        if not force and self._models_cache is not None and (now - self._models_cached_at) < 15.0:
            return list(self._models_cache)
        try:
            req = urllib.request.Request(f"{self._base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=min(2.0, self._timeout_sec)) as resp:
                if resp.status != 200:
                    return []
                data = json.loads(resp.read().decode("utf-8"))
            models = [
                str(m.get("name", "")).strip()
                for m in data.get("models", [])
                if str(m.get("name", "")).strip()
            ]
            self._models_cache = models
            self._models_cached_at = now
            return list(models)
        except Exception:
            self._models_cache = []
            self._models_cached_at = now
            return []

    def is_available(self) -> bool:
        """Return True if the local Ollama daemon responds with HTTP 200."""
        try:
            req = urllib.request.Request(f"{self._base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=min(1.5, self._timeout_sec)) as resp:
                return resp.status == 200
        except Exception:
            return False

    def resolve_model(self, preferred: str, fallbacks: list[str] | None = None) -> str:
        """Pick preferred model if installed, otherwise first installed fallback or non-embed model."""
        installed = self.list_installed_models()
        if not installed:
            return preferred

        def _match(candidate: str) -> str | None:
            cand = candidate.strip()
            if not cand:
                return None
            if cand in installed:
                return cand
            if f"{cand}:latest" in installed:
                return f"{cand}:latest"
            for name in installed:
                if name.lower() == cand.lower():
                    return name
            return None

        hit = _match(preferred)
        if hit:
            return hit
        for fb in fallbacks or []:
            hit = _match(fb)
            if hit:
                return hit
        for name in installed:
            if "embed" not in name.lower():
                return name
        return preferred

    def generate(
        self,
        request: ModelRequest,
        *,
        model_override: str | None = None,
        force_cpu: bool = False,
    ) -> ModelResponse:
        chosen_model = self.resolve_model(model_override or self._default_model)
        system_content = request.system_hint.strip() or _DEFAULT_SYSTEM_PROMPT
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        messages.extend(_history_to_messages(request.history, limit=6))

        user_msg: dict[str, Any] = {"role": "user", "content": request.prompt}
        if request.image_paths:
            encoded_images: list[str] = []
            for img_p in request.image_paths:
                enc = _encode_image_b64(img_p)
                if enc is not None:
                    encoded_images.append(enc[0])
            if encoded_images:
                user_msg["images"] = encoded_images
        messages.append(user_msg)

        options: dict[str, Any] = {
            "temperature": 0.2 if request.task_type == "routing" else 0.4,
        }
        if force_cpu:
            options["num_gpu"] = 0

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": options,
        }
        if "qwen3" in chosen_model.lower():
            payload["think"] = False

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
            raw_data = json.loads(resp.read().decode("utf-8"))

        content = str((raw_data.get("message") or {}).get("content", "")).strip()
        clean_text = _strip_think_tags(content) or content
        return ModelResponse(
            text=clean_text,
            model_used=chosen_model,
            is_local=True,
            confidence=0.90 if clean_text else 0.0,
            routing_reason="local_ollama_cpu" if force_cpu else "local_ollama",
        )


_DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def _load_dotenv_key(keys: tuple[str, ...], env_path: Path = _DEFAULT_ENV_PATH) -> str:
    """Read a key from sidekick/.env without mutating global os.environ or logging values."""
    try:
        if not env_path.is_file():
            return ""
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            if k.strip() in keys:
                val = v.strip().strip("\"'")
                if val:
                    return val
    except OSError:
        return ""
    return ""


class GeminiCloudProvider(BaseModelProvider):
    """Online Gemini REST API provider sending API key strictly in the x-goog-api-key header."""

    provider_id = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        timeout_sec: float = 25.0,
        env_path: Path | None = None,
    ) -> None:
        if api_key is not None:
            resolved_key = api_key
        else:
            resolved_key = (
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or _load_dotenv_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"), env_path or _DEFAULT_ENV_PATH)
            )
        self._api_key = resolved_key.strip()
        self._model = model
        self._timeout_sec = timeout_sec

    @property
    def model_name(self) -> str:
        return self._model

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.is_configured():
            raise RuntimeError(
                "Gemini API key is not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY to enable cloud escalation."
            )

        contents: list[dict[str, Any]] = []
        for turn in _history_to_messages(request.history, limit=6):
            gem_role = "model" if turn["role"] == "assistant" else "user"
            contents.append({"role": gem_role, "parts": [{"text": turn["content"]}]})

        user_parts: list[dict[str, Any]] = [{"text": request.prompt}]
        for img_p in request.image_paths:
            enc = _encode_image_b64(img_p)
            if enc is not None:
                user_parts.append({"inlineData": {"mimeType": enc[1], "data": enc[0]}})
        contents.append({"role": "user", "parts": user_parts})

        system_text = request.system_hint.strip() or _DEFAULT_SYSTEM_PROMPT
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.2 if request.task_type == "routing" else 0.4,
            },
        }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        text_parts: list[str] = []
        candidates = data.get("candidates") or []
        if candidates:
            for part in (candidates[0].get("content") or {}).get("parts") or []:
                if isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        text = "\n".join(text_parts).strip()
        return ModelResponse(
            text=text,
            model_used=self._model,
            is_local=False,
            confidence=0.92 if text else 0.0,
            routing_reason="cloud_gemini",
        )

    def transcribe_audio(
        self,
        wav_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
    ) -> str:
        """Transcribe spoken WAV audio accurately via Gemini multimodal REST API."""
        if not self.is_configured():
            raise RuntimeError("Gemini API key is not configured.")
        if not wav_bytes:
            return ""

        b64 = base64.b64encode(wav_bytes).decode("ascii")
        system_instruction = (
            "You are a precision speech-to-text transcriber for the Sidekick Windows desktop assistant. "
            "Output ONLY the exact words spoken by the user as clean plain text (no quotes, no markdown, no commentary). "
            "Recognize technical terms accurately: Sidekick, GitHub, Gmail, D drive, C drive, Downloads, Desktop, "
            "Documents, VS Code, Antigravity, Python, Jupyter, README, Spotify, Brave, YouTube, approve, cancel, "
            "undo, Text Mode, Voice Mode. "
            "If the audio contains ONLY silence, breathing, static, clicks, or background noise with no clear spoken words, "
            "output the exact token <SILENCE>."
        )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                        {"text": "Transcribe the spoken command:"},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=min(12.0, self._timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        parts_out: list[str] = []
        candidates = data.get("candidates") or []
        if candidates:
            for part in (candidates[0].get("content") or {}).get("parts") or []:
                if isinstance(part.get("text"), str):
                    parts_out.append(part["text"])
        transcript = " ".join(parts_out).strip().strip("\"'")
        if not transcript or "<silence>" in transcript.lower():
            return ""
        return transcript


class OpenAICompatibleCloudProvider(BaseModelProvider):
    """Optional OpenAI-compatible Chat Completions cloud provider."""

    provider_id = "openai_compatible"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_sec: float = 25.0,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else (os.environ.get("OPENAI_API_KEY") or "")
        ).strip()
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self._model = model
        self._timeout_sec = timeout_sec

    @property
    def model_name(self) -> str:
        return self._model

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.is_configured():
            raise RuntimeError(
                "OpenAI-compatible API key is not configured. Set OPENAI_API_KEY to enable cloud escalation."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.system_hint.strip() or _DEFAULT_SYSTEM_PROMPT}
        ]
        messages.extend(_history_to_messages(request.history, limit=6))
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.2 if request.task_type == "routing" else 0.4,
        }
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choices = data.get("choices") or []
        text = str(((choices[0].get("message") or {}).get("content", "")) if choices else "").strip()
        return ModelResponse(
            text=text,
            model_used=self._model,
            is_local=False,
            confidence=0.92 if text else 0.0,
            routing_reason="cloud_openai_compatible",
        )
