"""Universal, capability-driven app and service action parser & registry (Part 1 pure stdlib)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import quote, quote_plus

from pydantic import BaseModel, Field

from agents.app_discovery import AppCatalog, normalize_app_token, score_similarity

# Known browser app IDs & keywords so any discovered browser gains tab/URL/search capabilities.
BROWSER_APP_IDS: set[str] = {
    "brave",
    "chrome",
    "edge",
    "firefox",
    "opera",
    "vivaldi",
    "arc",
    "zen",
    "chromium",
    "waterfox",
    "librewolf",
    "tor",
    "safari",
}

# Named Windows user folders supported in desktop-app commands (e.g. "in explorer, open downloads").
SPECIAL_USER_FOLDERS: dict[str, tuple[str, ...]] = {
    "desktop": ("USERPROFILE", "Desktop"),
    "documents": ("USERPROFILE", "Documents"),
    "docs": ("USERPROFILE", "Documents"),
    "downloads": ("USERPROFILE", "Downloads"),
    "pictures": ("USERPROFILE", "Pictures"),
    "photos": ("USERPROFILE", "Pictures"),
    "videos": ("USERPROFILE", "Videos"),
    "music": ("USERPROFILE", "Music"),
    "home": ("USERPROFILE",),
}

# Safe Windows Settings deep-link subpages (all under ms-settings:).
WINDOWS_SETTINGS_PAGES: dict[str, str] = {
    "": "ms-settings:",
    "home": "ms-settings:",
    "settings": "ms-settings:",
    "display": "ms-settings:display",
    "screen": "ms-settings:display",
    "monitor": "ms-settings:display",
    "sound": "ms-settings:sound",
    "audio": "ms-settings:sound",
    "volume": "ms-settings:sound",
    "bluetooth": "ms-settings:bluetooth",
    "devices": "ms-settings:connecteddevices",
    "wifi": "ms-settings:network-wifi",
    "wi fi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "internet": "ms-settings:network-status",
    "vpn": "ms-settings:network-vpn",
    "apps": "ms-settings:appsfeatures",
    "installed apps": "ms-settings:appsfeatures",
    "default apps": "ms-settings:defaultapps",
    "startup": "ms-settings:startupapps",
    "storage": "ms-settings:storagesense",
    "battery": "ms-settings:powersleep",
    "power": "ms-settings:powersleep",
    "update": "ms-settings:windowsupdate",
    "windows update": "ms-settings:windowsupdate",
    "privacy": "ms-settings:privacy",
    "security": "ms-settings:windowsdefender",
    "personalization": "ms-settings:personalization",
    "wallpaper": "ms-settings:personalization-background",
    "themes": "ms-settings:themes",
    "accounts": "ms-settings:yourinfo",
    "time": "ms-settings:dateandtime",
    "language": "ms-settings:regionlanguage",
    "keyboard": "ms-settings:typing",
    "mouse": "ms-settings:mousetouchpad",
    "notifications": "ms-settings:notifications",
    "about": "ms-settings:about",
    "system": "ms-settings:about",
}

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]{1,20}:")
_LOOPBACK_RE = re.compile(r"^(?:localhost|127\.0\.0\.1)(?::\d{1,5})?(?:/[^\s]*)?$", flags=re.I)
_DOMAIN_LIKE_RE = re.compile(
    r"^(?:www\.)?[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z]{2,12})+(?::\d{1,5})?(?:/[^\s]*)?$",
    flags=re.I,
)
_PC_SEARCH_TARGETS = {
    "pc",
    "my pc",
    "computer",
    "my computer",
    "laptop",
    "my laptop",
    "files",
    "my files",
    "folders",
    "my folders",
    "disk",
    "drive",
    "local files",
}

# Filler wrappers users naturally say around tabs/pages/songs (e.g. "open this tab like youtube").
_TAB_FILLER_RE = re.compile(
    r"^(?:(?:a|the|this|that|my|another)\s+)?"
    r"(?:(?:new\s+)?tab|webpage|web\s+page|page|website|web\s+site|site|link|url)\s*"
    r"(?:(?:like|for|with|to|of|called|named)\s+)?",
    flags=re.I,
)
_SONG_FILLER_RE = re.compile(
    r"^(?:(?:the|this|that|a)\s+)?(?:song|track|music|video|podcast|playlist|album)\s+"
    r"(?:(?:called|named|titled|like)\s+)?",
    flags=re.I,
)


class ServiceProfile(BaseModel):
    """Declarative capability profile for a web service, media app, or OS protocol."""

    service_id: str
    display_name: str
    aliases: list[str] = Field(default_factory=list)
    homepage_url: str | None = None
    search_url_template: str | None = None
    play_url_template: str | None = None
    native_app_id: str | None = None
    native_deep_link_templates: dict[str, str] = Field(default_factory=dict)
    subpages: dict[str, str] = Field(default_factory=dict)
    category: Literal["media", "dev", "web", "productivity", "social", "system"] = "web"


class ParsedUniversalAction(BaseModel):
    """Structured universal command triple extracted from natural language or /in syntax."""

    app_query: str
    verb: Literal["open", "play", "search", "settings", "new_tab"]
    target: str = ""
    via_app: str | None = None
    raw_text: str = ""


DEFAULT_SERVICES: list[ServiceProfile] = [
    ServiceProfile(
        service_id="spotify",
        display_name="Spotify",
        aliases=["spotify", "spotfy", "spotify music"],
        homepage_url="https://open.spotify.com",
        search_url_template="https://open.spotify.com/search/{q_pct}",
        play_url_template="https://open.spotify.com/search/{q_pct}",
        native_app_id="spotify",
        native_deep_link_templates={
            "play": "spotify:search:{q_pct}",
            "search": "spotify:search:{q_pct}",
        },
        category="media",
    ),
    ServiceProfile(
        service_id="youtube",
        display_name="YouTube",
        aliases=["youtube", "yt", "you tube", "youtube video"],
        homepage_url="https://www.youtube.com",
        search_url_template="https://www.youtube.com/results?search_query={q_plus}",
        play_url_template="https://www.youtube.com/results?search_query={q_plus}",
        subpages={
            "shorts": "https://www.youtube.com/shorts",
            "subscriptions": "https://www.youtube.com/feed/subscriptions",
            "history": "https://www.youtube.com/feed/history",
            "music": "https://music.youtube.com",
        },
        category="media",
    ),
    ServiceProfile(
        service_id="youtube_music",
        display_name="YouTube Music",
        aliases=["youtube music", "yt music", "ytm"],
        homepage_url="https://music.youtube.com",
        search_url_template="https://music.youtube.com/search?q={q_plus}",
        play_url_template="https://music.youtube.com/search?q={q_plus}",
        category="media",
    ),
    ServiceProfile(
        service_id="soundcloud",
        display_name="SoundCloud",
        aliases=["soundcloud", "sound cloud"],
        homepage_url="https://soundcloud.com",
        search_url_template="https://soundcloud.com/search?q={q_plus}",
        play_url_template="https://soundcloud.com/search?q={q_plus}",
        category="media",
    ),
    ServiceProfile(
        service_id="netflix",
        display_name="Netflix",
        aliases=["netflix"],
        homepage_url="https://www.netflix.com",
        search_url_template="https://www.netflix.com/search?q={q_plus}",
        play_url_template="https://www.netflix.com/search?q={q_plus}",
        category="media",
    ),
    ServiceProfile(
        service_id="twitch",
        display_name="Twitch",
        aliases=["twitch"],
        homepage_url="https://www.twitch.tv",
        search_url_template="https://www.twitch.tv/search?term={q_plus}",
        play_url_template="https://www.twitch.tv/search?term={q_plus}",
        category="media",
    ),
    ServiceProfile(
        service_id="google",
        display_name="Google",
        aliases=["google", "google search"],
        homepage_url="https://www.google.com",
        search_url_template="https://www.google.com/search?q={q_plus}",
        category="web",
    ),
    ServiceProfile(
        service_id="duckduckgo",
        display_name="DuckDuckGo",
        aliases=["duckduckgo", "ddg"],
        homepage_url="https://duckduckgo.com",
        search_url_template="https://duckduckgo.com/?q={q_plus}",
        category="web",
    ),
    ServiceProfile(
        service_id="github",
        display_name="GitHub",
        aliases=["github", "gh", "git hub"],
        homepage_url="https://github.com",
        search_url_template="https://github.com/search?q={q_plus}",
        subpages={
            "notifications": "https://github.com/notifications",
            "pulls": "https://github.com/pulls",
            "issues": "https://github.com/issues",
            "new": "https://github.com/new",
            "trending": "https://github.com/trending",
        },
        category="dev",
    ),
    ServiceProfile(
        service_id="stackoverflow",
        display_name="Stack Overflow",
        aliases=["stackoverflow", "stack overflow", "so"],
        homepage_url="https://stackoverflow.com",
        search_url_template="https://stackoverflow.com/search?q={q_plus}",
        category="dev",
    ),
    ServiceProfile(
        service_id="huggingface",
        display_name="Hugging Face",
        aliases=["huggingface", "hugging face", "hf"],
        homepage_url="https://huggingface.co",
        search_url_template="https://huggingface.co/search/full-text?q={q_plus}",
        subpages={
            "models": "https://huggingface.co/models",
            "datasets": "https://huggingface.co/datasets",
            "spaces": "https://huggingface.co/spaces",
        },
        category="dev",
    ),
    ServiceProfile(
        service_id="kaggle",
        display_name="Kaggle",
        aliases=["kaggle"],
        homepage_url="https://www.kaggle.com",
        search_url_template="https://www.kaggle.com/search?q={q_plus}",
        subpages={
            "datasets": "https://www.kaggle.com/datasets",
            "competitions": "https://www.kaggle.com/competitions",
        },
        category="dev",
    ),
    ServiceProfile(
        service_id="arxiv",
        display_name="arXiv",
        aliases=["arxiv"],
        homepage_url="https://arxiv.org",
        search_url_template="https://arxiv.org/search/?query={q_plus}&searchtype=all",
        category="dev",
    ),
    ServiceProfile(
        service_id="pypi",
        display_name="PyPI",
        aliases=["pypi", "python packages"],
        homepage_url="https://pypi.org",
        search_url_template="https://pypi.org/search/?q={q_plus}",
        category="dev",
    ),
    ServiceProfile(
        service_id="npm",
        display_name="npm",
        aliases=["npm", "npmjs"],
        homepage_url="https://www.npmjs.com",
        search_url_template="https://www.npmjs.com/search?q={q_plus}",
        category="dev",
    ),
    ServiceProfile(
        service_id="leetcode",
        display_name="LeetCode",
        aliases=["leetcode", "leet code"],
        homepage_url="https://leetcode.com",
        search_url_template="https://leetcode.com/problemset/?search={q_plus}",
        category="dev",
    ),
    ServiceProfile(
        service_id="wikipedia",
        display_name="Wikipedia",
        aliases=["wikipedia", "wiki"],
        homepage_url="https://en.wikipedia.org",
        search_url_template="https://en.wikipedia.org/w/index.php?search={q_plus}",
        category="web",
    ),
    ServiceProfile(
        service_id="reddit",
        display_name="Reddit",
        aliases=["reddit"],
        homepage_url="https://www.reddit.com",
        search_url_template="https://www.reddit.com/search/?q={q_plus}",
        category="social",
    ),
    ServiceProfile(
        service_id="gmail",
        display_name="Gmail",
        aliases=["gmail", "google mail"],
        homepage_url="https://mail.google.com",
        search_url_template="https://mail.google.com/mail/u/0/#search/{q_pct}",
        subpages={
            "inbox": "https://mail.google.com/mail/u/0/#inbox",
            "compose": "https://mail.google.com/mail/u/0/#inbox?compose=new",
            "sent": "https://mail.google.com/mail/u/0/#sent",
        },
        category="productivity",
    ),
    ServiceProfile(
        service_id="drive",
        display_name="Google Drive",
        aliases=["drive", "google drive", "gdrive"],
        homepage_url="https://drive.google.com",
        search_url_template="https://drive.google.com/drive/search?q={q_plus}",
        category="productivity",
    ),
    ServiceProfile(
        service_id="docs",
        display_name="Google Docs",
        aliases=["google docs", "gdocs"],
        homepage_url="https://docs.google.com",
        subpages={"new": "https://docs.new"},
        category="productivity",
    ),
    ServiceProfile(
        service_id="sheets",
        display_name="Google Sheets",
        aliases=["google sheets", "gsheets"],
        homepage_url="https://sheets.google.com",
        subpages={"new": "https://sheets.new"},
        category="productivity",
    ),
    ServiceProfile(
        service_id="calendar",
        display_name="Google Calendar",
        aliases=["google calendar", "gcal"],
        homepage_url="https://calendar.google.com",
        category="productivity",
    ),
    ServiceProfile(
        service_id="maps",
        display_name="Google Maps",
        aliases=["maps", "google maps", "gmaps"],
        homepage_url="https://www.google.com/maps",
        search_url_template="https://www.google.com/maps/search/{q_pct}",
        category="web",
    ),
    ServiceProfile(
        service_id="scholar",
        display_name="Google Scholar",
        aliases=["scholar", "google scholar"],
        homepage_url="https://scholar.google.com",
        search_url_template="https://scholar.google.com/scholar?q={q_plus}",
        category="dev",
    ),
    ServiceProfile(
        service_id="chatgpt",
        display_name="ChatGPT",
        aliases=["chatgpt", "chat gpt", "openai"],
        homepage_url="https://chatgpt.com",
        native_app_id="chatgpt",
        category="productivity",
    ),
    ServiceProfile(
        service_id="claude",
        display_name="Claude",
        aliases=["claude", "claude ai"],
        homepage_url="https://claude.ai",
        native_app_id="claude",
        category="productivity",
    ),
    ServiceProfile(
        service_id="gemini",
        display_name="Google Gemini",
        aliases=["gemini", "google gemini"],
        homepage_url="https://gemini.google.com",
        category="productivity",
    ),
    ServiceProfile(
        service_id="perplexity",
        display_name="Perplexity",
        aliases=["perplexity", "pplx"],
        homepage_url="https://www.perplexity.ai",
        search_url_template="https://www.perplexity.ai/search?q={q_plus}",
        native_app_id="perplexity",
        category="productivity",
    ),
    ServiceProfile(
        service_id="whatsapp",
        display_name="WhatsApp",
        aliases=["whatsapp", "whats app", "whatsapp web"],
        homepage_url="https://web.whatsapp.com",
        native_app_id="whatsapp",
        category="social",
    ),
    ServiceProfile(
        service_id="discord",
        display_name="Discord",
        aliases=["discord"],
        homepage_url="https://discord.com/app",
        native_app_id="discord",
        category="social",
    ),
    ServiceProfile(
        service_id="linkedin",
        display_name="LinkedIn",
        aliases=["linkedin", "linked in"],
        homepage_url="https://www.linkedin.com",
        search_url_template="https://www.linkedin.com/search/results/all/?keywords={q_plus}",
        category="social",
    ),
    ServiceProfile(
        service_id="x",
        display_name="X (Twitter)",
        aliases=["twitter", "x.com"],
        homepage_url="https://x.com",
        search_url_template="https://x.com/search?q={q_plus}",
        category="social",
    ),
    ServiceProfile(
        service_id="instagram",
        display_name="Instagram",
        aliases=["instagram", "insta"],
        homepage_url="https://www.instagram.com",
        category="social",
    ),
    ServiceProfile(
        service_id="amazon",
        display_name="Amazon",
        aliases=["amazon"],
        homepage_url="https://www.amazon.com",
        search_url_template="https://www.amazon.com/s?k={q_plus}",
        category="web",
    ),
    ServiceProfile(
        service_id="notion",
        display_name="Notion",
        aliases=["notion"],
        homepage_url="https://www.notion.so",
        native_app_id="notion",
        category="productivity",
    ),
    ServiceProfile(
        service_id="figma",
        display_name="Figma",
        aliases=["figma"],
        homepage_url="https://www.figma.com",
        native_app_id="figma",
        category="productivity",
    ),
    ServiceProfile(
        service_id="steam",
        display_name="Steam",
        aliases=["steam"],
        homepage_url="https://store.steampowered.com",
        search_url_template="https://store.steampowered.com/search/?term={q_plus}",
        native_app_id="steam",
        category="media",
    ),
    ServiceProfile(
        service_id="settings",
        display_name="Windows Settings",
        aliases=["settings", "windows settings", "win settings", "system settings"],
        subpages=WINDOWS_SETTINGS_PAGES,
        category="system",
    ),
]


_APP_WRAPPER_PREFIX_RE = re.compile(r"^(?:the|my|this|that)\s+", flags=re.I)
_APP_WRAPPER_SUFFIX_RE = re.compile(
    r"\s+(?:app|application|program|software|desktop|client|browser|web|website|site|player)$",
    flags=re.I,
)


def strip_app_wrappers(raw_name: str) -> str:
    """Strip casual wrappers around app/service names ('the spotify app' -> 'spotify')."""
    cleaned = raw_name.strip().strip("\"'").strip()
    if not cleaned:
        return ""
    for _ in range(2):
        nxt = _APP_WRAPPER_PREFIX_RE.sub("", cleaned).strip()
        nxt = _APP_WRAPPER_SUFFIX_RE.sub("", nxt).strip()
        if nxt and nxt != cleaned:
            cleaned = nxt
        else:
            break
    return cleaned


class AppActionRegistry:
    """Data-driven registry mapping apps, browsers, services, and OS protocols to actions."""

    def __init__(self, services: list[ServiceProfile] | None = None) -> None:
        self._services: dict[str, ServiceProfile] = {}
        self._alias_map: dict[str, str] = {}
        for svc in services if services is not None else DEFAULT_SERVICES:
            self.register(svc)

    def register(self, profile: ServiceProfile) -> None:
        """Register or replace a ServiceProfile dynamically (extensible for plugins/Part 2)."""
        self._services[profile.service_id] = profile
        keys = {
            normalize_app_token(profile.service_id.replace("_", " ")),
            normalize_app_token(profile.display_name),
            *(normalize_app_token(a) for a in profile.aliases),
        }
        for key in keys:
            if key:
                self._alias_map[key] = profile.service_id

    def list_services(self) -> list[ServiceProfile]:
        return list(self._services.values())

    def resolve_service(
        self, query: str, *, min_confidence: float = 0.78
    ) -> tuple[ServiceProfile | None, float]:
        """Resolve a web/media/system service by exact alias or similarity score."""
        norm = normalize_app_token(query)
        stripped_norm = normalize_app_token(strip_app_wrappers(query))
        candidates_q = [q for q in (norm, stripped_norm) if q]
        if not candidates_q:
            return None, 0.0

        for q in candidates_q:
            exact_id = self._alias_map.get(q)
            if exact_id and exact_id in self._services:
                return self._services[exact_id], 1.0

        best_svc: ServiceProfile | None = None
        best_score = 0.0
        for svc in self._services.values():
            candidates = {
                svc.service_id.replace("_", " "),
                svc.display_name,
                *svc.aliases,
            }
            sc = max(
                (score_similarity(q, c) for q in candidates_q for c in candidates if c),
                default=0.0,
            )
            if sc > best_score:
                best_score = sc
                best_svc = svc

        if best_svc is not None and best_score >= min_confidence:
            return best_svc, best_score
        return None, best_score

    def search_services(
        self, query: str, *, limit: int = 5, min_score: float = 0.48
    ) -> list[tuple[ServiceProfile, float]]:
        norm = normalize_app_token(query)
        if not norm:
            return []
        scored: list[tuple[float, ServiceProfile]] = []
        for svc in self._services.values():
            candidates = {
                svc.service_id.replace("_", " "),
                svc.display_name,
                *svc.aliases,
            }
            sc = max((score_similarity(norm, c) for c in candidates if c), default=0.0)
            if sc >= min_score:
                scored.append((sc, svc))
        scored.sort(key=lambda item: (item[0], -len(item[1].display_name)), reverse=True)
        return [(svc, sc) for sc, svc in scored[: max(1, limit)]]

    @staticmethod
    def is_browser_app(app_query: str, catalog: AppCatalog | None = None) -> bool:
        """Return True if app_query refers to a web browser (exact, alias, or discovered)."""
        cleaned = strip_app_wrappers(app_query)
        norm = normalize_app_token(app_query)
        clean_norm = normalize_app_token(cleaned)
        if not norm and not clean_norm:
            return False
        if norm in {"google", "google search"} or clean_norm in {"google", "google search"}:
            return False
        for tok_str in (norm, clean_norm):
            tokens = set(tok_str.split())
            if tok_str in BROWSER_APP_IDS or bool(tokens & BROWSER_APP_IDS) or "browser" in tokens:
                return True
        if catalog is not None:
            entry = catalog.resolve(cleaned) or catalog.resolve(app_query)
            if entry is not None:
                ent_norm = normalize_app_token(entry.display_name)
                if (
                    entry.app_id in BROWSER_APP_IDS
                    or "browser" in ent_norm.split()
                    or Path(entry.path).stem.lower() in {"chrome", "brave", "msedge", "firefox", "opera", "vivaldi"}
                ):
                    return True
        return False

    @staticmethod
    def resolve_special_folder(query: str) -> str | None:
        """Resolve friendly OS user folder names like 'downloads', 'desktop', 'documents', 'onedrive'."""
        norm = normalize_app_token(query)
        norm = re.sub(r"^(?:my|the)\s+", "", norm).strip()
        try:
            from agents.pc_search import discover_windows_shell_folders

            shell_map = discover_windows_shell_folders()
            alias_to_key = {
                "desktop": "desktop",
                "documents": "documents",
                "docs": "documents",
                "downloads": "downloads",
                "download": "downloads",
                "pictures": "pictures",
                "photos": "pictures",
                "videos": "videos",
                "music": "music",
                "onedrive": "onedrive",
                "one drive": "onedrive",
            }
            if norm in alias_to_key and alias_to_key[norm] in shell_map:
                return str(shell_map[alias_to_key[norm]])
        except Exception:
            pass
        spec = SPECIAL_USER_FOLDERS.get(norm)
        if not spec:
            return None
        base_env = os.environ.get(spec[0])
        if not base_env:
            return None
        path = Path(base_env)
        for part in spec[1:]:
            path = path / part
        return str(path)

    @staticmethod
    def resolve_settings_uri(subpage_query: str) -> str:
        """Map a settings section name (e.g. 'bluetooth', 'wifi', 'display') to ms-settings: URI."""
        norm = normalize_app_token(subpage_query)
        if not norm:
            return "ms-settings:"
        if norm in WINDOWS_SETTINGS_PAGES:
            return WINDOWS_SETTINGS_PAGES[norm]
        best_uri = "ms-settings:"
        best_score = 0.0
        for key, uri in WINDOWS_SETTINGS_PAGES.items():
            if not key:
                continue
            sc = score_similarity(norm, key)
            if sc > best_score:
                best_score = sc
                best_uri = uri
        return best_uri if best_score >= 0.70 else "ms-settings:"

    @staticmethod
    def render_template(template: str, query: str) -> str:
        """Safely interpolate URL/deep-link templates with percent- and plus-encoded queries."""
        clean = query.strip()
        return template.format(
            q_pct=quote(clean, safe=""),
            q_plus=quote_plus(clean),
        )


def strip_tab_fillers(raw_target: str) -> str:
    """Strip conversational wrappers like 'a new tab for', 'this tab like', 'website'."""
    cleaned = raw_target.strip().strip("\"'").strip()
    if not cleaned:
        return ""
    # Apply up to twice for nested wrappers like "a new tab with website youtube"
    for _ in range(2):
        updated = _TAB_FILLER_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = re.sub(r"^(?:like|for|with|to)\s+", "", cleaned, flags=re.I).strip()
    return cleaned.strip("\"'").strip()


def strip_media_fillers(raw_target: str) -> str:
    """Strip conversational media wrappers like 'the song', 'this track', 'video called'."""
    cleaned = raw_target.strip().strip("\"'").strip()
    updated = _SONG_FILLER_RE.sub("", cleaned).strip()
    return (updated or cleaned).strip("\"'").strip()


def looks_like_url_or_domain(text: str) -> bool:
    """Return True if text is a URI scheme, loopback shorthand, or domain name."""
    cleaned = text.strip().strip("\"'")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    return bool(
        _URI_SCHEME_RE.match(cleaned)
        or _LOOPBACK_RE.match(cleaned)
        or _DOMAIN_LIKE_RE.match(cleaned)
    )


def _normalize_verb(raw_verb: str) -> Literal["open", "play", "search", "new_tab"]:
    v = raw_verb.strip().lower()
    if v in {"play", "playing", "start playing", "watch", "listen", "listen to", "stream", "queue"}:
        return "play"
    if v in {"search", "search for", "google", "look up", "lookup", "find", "query"}:
        return "search"
    return "open"


def parse_universal_command(
    text: str,
    *,
    registry: AppActionRegistry | None = None,
    catalog: AppCatalog | None = None,
) -> ParsedUniversalAction | None:
    """Parse universal '<app>, <verb> <target>' / 'open <app> and <verb> <target>' / '<verb> <target> on <app>' commands."""
    raw = text.strip()
    if not raw:
        return None

    # Explicit slash form: `/in <app> <verb> [target]` or `/do <app> <verb> [target]`
    m_slash = re.match(
        r"^/(?:in|do)\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))\s+"
        r"(open|go\s+to|visit|navigate\s+to|play|playing|watch|listen(?:\s+to)?|search(?:\s+for)?|google|look\s+up|find)\s*(.*)$",
        raw,
        flags=re.I,
    )
    if m_slash:
        app_q = (m_slash.group(1) or m_slash.group(2) or m_slash.group(3) or "").strip()
        verb = _normalize_verb(m_slash.group(4))
        target = (m_slash.group(5) or "").strip()
        if app_q:
            return _post_process_parsed(app_q, verb, target, raw, via_app=None)

    cleaned = re.sub(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+|hey\s+sidekick[,\s]+)+",
        "",
        raw,
        flags=re.I,
    ).strip()
    cleaned = cleaned.rstrip(".!?").strip()
    if not cleaned:
        return None

    # 1. Windows Settings shortcut: "open [windows] settings [subpage]"
    m_win_set = re.match(
        r"^(?:open|launch|start|show|go\s+to)\s+(?:the\s+)?(?:windows\s+|system\s+)?settings(?:\s+(?:for|to|page|panel|menu|->|:)?\s*(.+))?$",
        cleaned,
        flags=re.I,
    )
    if m_win_set:
        sub = re.sub(r"\s+(?:panel|page|menu|window|tab)$", "", (m_win_set.group(1) or "").strip(), flags=re.I).strip()
        return ParsedUniversalAction(
            app_query="settings",
            verb="settings",
            target=sub,
            raw_text=raw,
        )

    # 2. Prepositional prefix: "in/on/using/with <APP>[,] <VERB> [TARGET]"
    # Examples:
    #   "in spotify, play blinding lights"
    #   "in brave, open this tab like youtube"
    #   "in brave, open youtube and play lofi"
    #   "in vscode, open sidekick"
    #   "in settings, open bluetooth"
    m_prefix = re.match(
        r"^(?:in|on|using|with|inside|via)\s+([A-Za-z0-9_.+\- ]+?)"
        r"(?:\s*,\s*|\s+)"
        r"(?:please\s+)?(?:start\s+)?"
        r"(open|launch|go\s+to|visit|navigate\s+to|show|play|playing|watch|listen(?:\s+to)?|search(?:\s+for)?|google|look\s+up|find)\b"
        r"\s*(.*)$",
        cleaned,
        flags=re.I,
    )
    if m_prefix:
        app_q = m_prefix.group(1).strip().strip("\"'")
        verb = _normalize_verb(m_prefix.group(2))
        target = m_prefix.group(3).strip()
        if app_q and app_q.lower() not in _PC_SEARCH_TARGETS:
            return _post_process_parsed(app_q, verb, target, raw, via_app=None)

    # 3. Chained compound: "open/launch/start <APP> and/then/, <VERB> [TARGET]"
    # Examples:
    #   "open spotify and start playing blinding lights"
    #   "open brave and open a new tab for youtube"
    #   "open brave and play lofi on youtube"
    #   "open chrome and go to github.com"
    #   "open vscode and open sidekick"
    m_chain = re.match(
        r"^(?:open|launch|start|use)\s+([A-Za-z0-9_.+\- ]+?)\s*"
        r"(?:\s+(?:and|then)\s+|,\s*)"
        r"(?:start\s+)?"
        r"(open|launch|go\s+to|visit|navigate\s+to|show|play|playing|watch|listen(?:\s+to)?|search(?:\s+for)?|google|look\s+up|find)\b"
        r"\s*(.*)$",
        cleaned,
        flags=re.I,
    )
    if m_chain:
        app_q = m_chain.group(1).strip().strip("\"'")
        verb = _normalize_verb(m_chain.group(2))
        target = m_chain.group(3).strip()
        if app_q:
            return _post_process_parsed(app_q, verb, target, raw, via_app=None)

    # 4. Verb-first media/search with target service or browser:
    #   "play blinding lights on spotify"
    #   "watch lofi hip hop on youtube"
    #   "search python asyncio on brave" / "search pydantic v2 on stackoverflow"
    m_verb_on = re.match(
        r"^(?:start\s+)?"
        r"(playing|play|watch|listen\s+to|search(?:\s+for)?|look\s+up)\s+"
        r"(.+?)\s+(?:on|in|with|using|via)\s+([A-Za-z0-9_.+\- ]+)$",
        cleaned,
        flags=re.I,
    )
    if m_verb_on:
        verb = _normalize_verb(m_verb_on.group(1))
        target = m_verb_on.group(2).strip()
        app_q = m_verb_on.group(3).strip().strip("\"'")
        if app_q and target and app_q.lower() not in _PC_SEARCH_TARGETS:
            return _post_process_parsed(app_q, verb, target, raw, via_app=None)

    # 5. Direct "google <query>" shorthand
    m_google = re.match(r"^google\s+(.+)$", cleaned, flags=re.I)
    if m_google:
        query = m_google.group(1).strip().strip("\"'")
        if query:
            return ParsedUniversalAction(
                app_query="google",
                verb="search",
                target=query,
                raw_text=raw,
            )

    # 6. Verb-first tab/site open in a specific browser:
    #   "open youtube in brave" / "open a new tab for github in chrome" / "open github.com in brave"
    # Guarded so local files/folders ("open plan.md in notepad", "open D:\winterintern in explorer") stay on file/folder routing.
    m_open_in = re.match(
        r"^(?:open|go\s+to|visit)\s+(.+?)\s+(?:in|on|with|using)\s+([A-Za-z0-9_.+\- ]+)$",
        cleaned,
        flags=re.I,
    )
    if m_open_in:
        left_raw = m_open_in.group(1).strip()
        right_app = m_open_in.group(2).strip().strip("\"'")
        reg = registry or AppActionRegistry()
        if right_app and reg.is_browser_app(right_app, catalog=catalog):
            # Do not intercept explicit local drive paths or relative paths containing slashes
            if not re.search(r"[A-Za-z]:[\\/]", left_raw) and "\\" not in left_raw and "/" not in left_raw:
                stripped = strip_tab_fillers(left_raw)
                svc, _sc = reg.resolve_service(stripped, min_confidence=0.78) if stripped else (None, 0.0)
                is_service_subpage = False
                if svc is None and stripped:
                    sp_parts = stripped.split(None, 1)
                    if len(sp_parts) == 2:
                        svc_head, _ = reg.resolve_service(sp_parts[0], min_confidence=0.80)
                        if svc_head is not None and sp_parts[1].strip().lower() in svc_head.subpages:
                            is_service_subpage = True
                explicit_tab_phrase = stripped != left_raw.strip().strip("\"'")
                if not stripped or explicit_tab_phrase or looks_like_url_or_domain(stripped) or svc is not None or is_service_subpage:
                    return _post_process_parsed(right_app, "open", left_raw, raw, via_app=None)

    return None


def _post_process_parsed(
    app_q: str,
    verb: Literal["open", "play", "search", "new_tab"],
    target: str,
    raw: str,
    via_app: str | None,
) -> ParsedUniversalAction:
    """Handle nested browser+service intents like 'in brave, open youtube and play lofi' or 'in brave, play lofi on youtube'."""
    clean_target = target.strip()

    # Nested Form 1: "in brave, open youtube and play/search <query>"
    if verb == "open" and clean_target:
        m_nested_chain = re.match(
            r"^(.+?)\s+(?:and|then)\s+(?:start\s+)?"
            r"(play|playing|watch|listen(?:\s+to)?|search(?:\s+for)?|find)\s+(.+)$",
            clean_target,
            flags=re.I,
        )
        if m_nested_chain:
            inner_svc = strip_tab_fillers(m_nested_chain.group(1))
            inner_verb = _normalize_verb(m_nested_chain.group(2))
            inner_query = m_nested_chain.group(3).strip()
            if inner_svc and inner_query:
                return ParsedUniversalAction(
                    app_query=inner_svc,
                    verb=inner_verb,
                    target=inner_query,
                    via_app=app_q,
                    raw_text=raw,
                )

    # Nested Form 2: "in brave, play <song> on youtube" / "open brave and search <q> on github"
    if verb in {"play", "search"} and clean_target:
        m_nested_on = re.match(
            r"^(.+?)\s+(?:on|in)\s+([A-Za-z0-9_.+\- ]+)$",
            clean_target,
            flags=re.I,
        )
        if m_nested_on:
            inner_query = m_nested_on.group(1).strip()
            inner_svc = m_nested_on.group(2).strip().strip("\"'")
            if inner_query and inner_svc and inner_svc.lower() not in _PC_SEARCH_TARGETS:
                return ParsedUniversalAction(
                    app_query=inner_svc,
                    verb=verb,
                    target=inner_query,
                    via_app=app_q,
                    raw_text=raw,
                )

    # Check if user asked for "new tab" with no target
    if verb == "open" and clean_target and not strip_tab_fillers(clean_target):
        return ParsedUniversalAction(
            app_query=app_q,
            verb="new_tab",
            target="",
            via_app=via_app,
            raw_text=raw,
        )

    return ParsedUniversalAction(
        app_query=app_q,
        verb=verb,
        target=clean_target,
        via_app=via_app,
        raw_text=raw,
    )
