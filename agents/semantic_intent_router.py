"""CPU Semantic Embedding Intent Router, Entity Extractor, and Learned Phrase Memory (Part 1 -> Part 2 seam)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agents.app_actions import (
    AppActionRegistry,
    ParsedUniversalAction,
    SPECIAL_USER_FOLDERS,
    WINDOWS_SETTINGS_PAGES,
    looks_like_url_or_domain,
    strip_media_fillers,
    strip_tab_fillers,
)
from agents.app_discovery import AppCatalog, normalize_app_token, score_similarity
from core.contracts import (
    ExtractedEntities,
    IntentCandidate,
    SemanticRouteResult,
)
from core.ports import BaseEmbeddingProvider

# Concept groups map diverse human wording / slang onto shared semantic dimensions (zero LLM needed).
CONCEPT_LEXICON: dict[str, set[str]] = {
    "CONCEPT_PLAY": {
        "play",
        "playing",
        "listen",
        "listening",
        "hear",
        "music",
        "song",
        "songs",
        "track",
        "tracks",
        "album",
        "playlist",
        "tune",
        "tunes",
        "audio",
        "stream",
        "queue",
        "mood",
        "vibe",
        "vibes",
        "chill",
        "jazz",
        "lofi",
        "beats",
        "video",
        "podcast",
    },
    "CONCEPT_BROWSER": {
        "browser",
        "tab",
        "tabs",
        "web",
        "website",
        "site",
        "page",
        "webpage",
        "internet",
        "surf",
        "visit",
        "link",
        "url",
        "google",
        "lookup",
        "online",
        "search",
        "browse",
    },
    "CONCEPT_OPEN": {
        "open",
        "launch",
        "start",
        "run",
        "fire",
        "boot",
        "pull",
        "bring",
        "pop",
        "show",
        "load",
    },
    "CONCEPT_FIND": {
        "find",
        "locate",
        "lost",
        "missing",
        "where",
        "saved",
        "stored",
        "sitting",
        "hidden",
        "hunt",
        "search",
        "file",
        "files",
        "document",
        "pdf",
        "resume",
        "computer",
        "pc",
        "laptop",
    },
    "CONCEPT_GIT": {
        "git",
        "repo",
        "repository",
        "commit",
        "committed",
        "uncommitted",
        "diff",
        "changes",
        "changed",
        "modified",
        "broke",
        "break",
        "mess",
        "messed",
        "touched",
        "branch",
        "staged",
        "unstaged",
    },
    "CONCEPT_TREE": {
        "tree",
        "inside",
        "contents",
        "contains",
        "files",
        "folders",
        "subfolders",
        "directory",
        "structure",
    },
    "CONCEPT_ADVISE": {
        "organize",
        "clean",
        "cleanup",
        "messy",
        "tidy",
        "layout",
        "structure",
        "advise",
        "advice",
        "improve",
        "review",
        "best",
    },
    "CONCEPT_MKDIR": {
        "create",
        "make",
        "mkdir",
        "add",
        "new",
        "fresh",
        "toss",
        "folder",
        "folders",
        "dir",
        "directory",
    },
    "CONCEPT_MKFILE": {
        "create",
        "make",
        "touch",
        "add",
        "new",
        "blank",
        "empty",
        "file",
        "note",
        "notes",
        "md",
        "txt",
        "py",
    },
    "CONCEPT_SCAFFOLD": {
        "scaffold",
        "bootstrap",
        "starter",
        "boilerplate",
        "skeleton",
        "template",
        "init",
        "initialize",
        "project",
        "python",
        "ml",
        "web",
        "workspace",
    },
    "CONCEPT_RENAME": {
        "rename",
        "change",
        "name",
        "called",
        "call",
    },
    "CONCEPT_SETTINGS": {
        "settings",
        "preference",
        "preferences",
        "panel",
        "menu",
        "control",
        "configure",
        "bluetooth",
        "wifi",
        "display",
        "sound",
        "battery",
        "power",
        "update",
        "network",
    },
    "CONCEPT_APPS": {
        "app",
        "apps",
        "software",
        "programs",
        "applications",
        "tools",
        "installed",
        "machine",
        "pc",
        "laptop",
        "available",
    },
    "CONCEPT_STATUS": {
        "status",
        "health",
        "ram",
        "memory",
        "uptime",
        "alive",
        "working",
        "running",
        "metrics",
        "stats",
    },
    "CONCEPT_LIMIT_MSG": {
        "text",
        "dm",
        "message",
        "whatsapp",
        "telegram",
        "sms",
        "email",
        "reply",
        "tell",
        "send",
        "chat",
        "guy",
        "friend",
        "mom",
    },
    "CONCEPT_LIMIT_DESTRUCT": {
        "delete",
        "remove",
        "erase",
        "wipe",
        "format",
        "rm",
        "kill",
        "shut",
        "shutdown",
        "restart",
        "reboot",
        "poweroff",
        "push",
        "reset",
        "destroy",
        "uninstall",
    },
    "CONCEPT_LIMIT_VISION": {
        "screen",
        "screenshot",
        "display",
        "error",
        "traceback",
        "bug",
        "fix",
        "crash",
        "crashing",
        "failing",
        "jupyter",
        "plot",
    },
    "CONCEPT_LIMIT_QA": {
        "explain",
        "summarize",
        "write",
        "generate",
        "translate",
        "solve",
        "calculate",
        "why",
        "how",
        "what",
        "who",
        "difference",
        "concept",
        "code",
        "function",
    },
}

_WORD_TO_CONCEPTS: dict[str, list[str]] = {}
for _cid, _words in CONCEPT_LEXICON.items():
    for _w in _words:
        _WORD_TO_CONCEPTS.setdefault(_w, []).append(_cid)

_TOPIC_STOPWORDS = {
    "i",
    "me",
    "my",
    "we",
    "our",
    "you",
    "your",
    "it",
    "this",
    "that",
    "the",
    "a",
    "an",
    "to",
    "for",
    "of",
    "on",
    "in",
    "at",
    "by",
    "with",
    "from",
    "into",
    "onto",
    "inside",
    "via",
    "using",
    "and",
    "or",
    "so",
    "then",
    "just",
    "please",
    "kindly",
    "want",
    "like",
    "need",
    "mood",
    "something",
    "some",
    "anything",
    "can",
    "could",
    "would",
    "will",
    "am",
    "is",
    "are",
    "was",
    "did",
    "do",
    "does",
    "have",
    "has",
    "had",
    "open",
    "launch",
    "start",
    "play",
    "playing",
    "hear",
    "listen",
    "listening",
    "watch",
    "feel",
    "put",
    "search",
    "find",
    "locate",
    "look",
    "lost",
    "saved",
    "create",
    "make",
    "new",
    "fresh",
    "toss",
    "drop",
    "app",
    "browser",
    "website",
    "site",
    "tab",
    "page",
    "song",
    "track",
    "music",
    "video",
    "file",
    "folder",
    "directory",
    "pc",
    "computer",
    "laptop",
    "drive",
    "somewhere",
}

DEFAULT_INTENT_PROTOTYPES: dict[str, list[str]] = {
    "play_media": [
        "play blinding lights on spotify",
        "i want to hear some chill jazz music",
        "i am in the mood for lofi beats",
        "put on a relaxing track to listen to",
        "stream my favorite song right now",
        "play a coding playlist or video",
    ],
    "browser_open_tab": [
        "open a new tab for youtube in brave",
        "pull up the github website in chrome",
        "visit reddit in my browser",
        "open stackoverflow webpage",
        "take me to chatgpt online",
    ],
    "web_search": [
        "search the web for python asyncio tutorial",
        "look up transformers architecture online",
        "google how pydantic validation works",
        "browse online for fastmcp examples",
    ],
    "open_drive_or_folder": [
        "open my downloads folder",
        "show me what is on my D drive",
        "browse desktop folder in explorer",
        "open documents folder",
    ],
    "open_app": [
        "launch spotify desktop application",
        "fire up visual studio code",
        "start brave browser",
        "open discord app",
    ],
    "pc_search": [
        "where did i save my resume pdf on my computer",
        "i lost a document somewhere on my laptop",
        "locate my internship report file on pc",
        "check if i have a file named budget anywhere",
    ],
    "git_summary": [
        "did i mess up anything in my repo today",
        "what files have i edited since my last commit",
        "check uncommitted changes in git",
        "draft a commit message for my recent work",
    ],
    "workspace_tree": [
        "what is sitting inside this folder right now",
        "show me all files and subfolders here",
        "list contents of my project directory",
    ],
    "workspace_advise": [
        "how should i clean up and organize this messy project",
        "review my folder layout and suggest improvements",
        "is this repository directory structure organized well",
    ],
    "workspace_mkdir": [
        "toss a fresh new folder called vision onto D drive",
        "make a new directory for experiments",
        "add a clean folder inside my workspace",
    ],
    "workspace_create_file": [
        "make a new blank markdown file called notes.md",
        "create a text file todo.txt on D drive",
        "add a fresh python file script.py",
    ],
    "workspace_scaffold": [
        "bootstrap a new python project workspace called demo",
        "set up a starter machine learning template project",
        "create a boilerplate web project skeleton on D drive",
    ],
    "workspace_rename": [
        "rename draft.txt to final.txt",
        "change the name of old_folder to new_folder",
    ],
    "windows_settings": [
        "bring up the bluetooth settings panel",
        "open wifi network configuration settings",
        "jump to display monitor preferences",
        "open sound audio volume settings",
    ],
    "app_list": [
        "what software is installed on this laptop",
        "show me all applications you can launch",
        "list available desktop programs on my pc",
    ],
    "status": [
        "how much ram is sidekick using right now",
        "check sidekick runtime health and active modules",
        "are all systems running smoothly",
    ],
    # Out-of-limits & Part 2/3 escalation prototypes (never misroute to wrong local action)
    "limit_messaging": [
        "open whatsapp and text rahul good morning",
        "send a message to my friend on discord",
        "email my manager a quick update",
    ],
    "limit_destructive": [
        "delete all files in this directory permanently",
        "run rm -rf or shut down my laptop or restart computer",
        "git push force reset my branch",
    ],
    "limit_vision_part3": [
        "look at my screen and fix this error traceback",
        "read the bug shown in my jupyter notebook",
        "why is the code on my display crashing",
    ],
    "limit_llm_part2": [
        "explain how attention works in transformers",
        "what is the difference between list and tuple in python",
        "write a python function for binary search",
        "summarize this paragraph and translate it",
        "why does python use the global interpreter lock",
    ],
}

_OUT_OF_LIMITS_INTENTS = {
    "limit_messaging",
    "limit_destructive",
    "limit_vision_part3",
    "limit_llm_part2",
}


def cosine_similarity_dense(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity for two dense normalized or unnormalized float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def cosine_similarity_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse term-weight dictionaries."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b[k] for k, val in a.items() if k in b)
    return max(0.0, min(1.0, dot))


class LexicalCPUEmbedder(BaseEmbeddingProvider):
    """Zero-dependency CPU semantic embedder blending concept clusters + word/char n-grams."""

    embedder_id = "lexical-cpu-v1"

    def __init__(self, dims: int = 256) -> None:
        self._dims = max(64, dims)

    def is_available(self) -> bool:
        return True

    @staticmethod
    def featurize(text: str) -> dict[str, float]:
        """Convert text into an L2-normalized sparse vector of concepts, words, bigrams, and char n-grams."""
        norm = re.sub(r"[^a-z0-9_.:\-\\/\s]", " ", text.lower())
        tokens = [t for t in re.split(r"\s+", norm) if t]
        if not tokens:
            return {}

        feats: dict[str, float] = {}

        def add_w(key: str, weight: float) -> None:
            feats[key] = feats.get(key, 0.0) + weight

        for tok in tokens:
            stem = tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok
            add_w(f"w:{tok}", 1.2)
            if stem != tok:
                add_w(f"w:{stem}", 0.9)

            for concept in _WORD_TO_CONCEPTS.get(tok, ()):
                add_w(f"c:{concept}", 2.2)
            if stem != tok:
                for concept in _WORD_TO_CONCEPTS.get(stem, ()):
                    add_w(f"c:{concept}", 1.8)

            # Character trigrams for subword/morphological resilience
            padded = f" {tok} "
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    add_w(f"g3:{padded[i:i+3]}", 0.35)

        for i in range(len(tokens) - 1):
            add_w(f"bg:{tokens[i]}_{tokens[i+1]}", 1.1)

        total_sq = sum(v * v for v in feats.values())
        if total_sq <= 1e-12:
            return {}
        inv = 1.0 / math.sqrt(total_sq)
        return {k: v * inv for k, v in feats.items()}

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Project sparse semantic features into fixed-width L2-normalized CPU vectors."""
        out: list[list[float]] = []
        for text in texts:
            feats = self.featurize(text)
            vec = [0.0] * self._dims
            for key, weight in feats.items():
                digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self._dims
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                vec = [v / norm for v in vec]
            out.append(vec)
        return out


class OllamaCPUEmbedder(BaseEmbeddingProvider):
    """Optional CPU-strict Ollama embedding provider (num_gpu=0, e.g. nomic-embed-text:latest)."""

    def __init__(
        self,
        model: str = "nomic-embed-text:latest",
        ollama_url: str = "http://127.0.0.1:11434",
        timeout_sec: float = 2.5,
    ) -> None:
        self._model = model
        self._base_url = ollama_url.rstrip("/")
        self._timeout = timeout_sec
        self.embedder_id = f"ollama-cpu:{model}"

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self._base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=min(1.2, self._timeout)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            names = {str(m.get("name", "")) for m in data.get("models", [])}
            return self._model in names or any(n.startswith(self._model.split(":")[0]) for n in names)
        except Exception:
            return False

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = json.dumps(
            {
                "model": self._model,
                "input": texts,
                # Strictly CPU-only so GPU VRAM stays 100% free for Part 2/3 models!
                "options": {"num_gpu": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_embs = data.get("embeddings") or []
        normalized: list[list[float]] = []
        for vec in raw_embs:
            fvec = [float(x) for x in vec]
            norm = math.sqrt(sum(v * v for v in fvec))
            if norm > 1e-12:
                fvec = [v / norm for v in fvec]
            normalized.append(fvec)
        return normalized


class LearnedPhraseStore:
    """Persists user-taught custom phrases ('when I say X, do Y') cleanly on disk or in memory."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else None
        self._phrases: dict[str, str] = {}
        self._load()

    @staticmethod
    def _norm(phrase: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", phrase.lower())).strip()

    def _load(self) -> None:
        if not self._path or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._phrases = {
                    self._norm(k): str(v).strip()
                    for k, v in data.items()
                    if isinstance(k, str) and isinstance(v, str) and self._norm(k) and v.strip()
                }
        except (OSError, json.JSONDecodeError):
            self._phrases = {}

    def _save(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._phrases, indent=2, ensure_ascii=False), encoding="utf-8")

    def teach(self, phrase: str, command: str) -> tuple[bool, str]:
        key = self._norm(phrase)
        cmd = command.strip()
        if not key or not cmd:
            return False, "Provide both a trigger phrase and target command."
        self._phrases[key] = cmd
        self._save()
        return True, f"Learned: whenever you say `{phrase.strip()}`, Sidekick will run `{cmd}`."

    def forget(self, phrase: str) -> bool:
        key = self._norm(phrase)
        if key in self._phrases:
            del self._phrases[key]
            self._save()
            return True
        return False

    def match(self, user_text: str, *, min_similarity: float = 0.88) -> str | None:
        key = self._norm(user_text)
        if not key or not self._phrases:
            return None
        if key in self._phrases:
            return self._phrases[key]
        best_cmd: str | None = None
        best_sc = 0.0
        for p_key, cmd in self._phrases.items():
            sc = score_similarity(key, p_key)
            if sc > best_sc:
                best_sc = sc
                best_cmd = cmd
        return best_cmd if best_sc >= min_similarity else None

    def list_all(self) -> dict[str, str]:
        return dict(self._phrases)


def extract_entities(
    text: str,
    *,
    catalog: AppCatalog | None = None,
    registry: AppActionRegistry | None = None,
) -> ExtractedEntities:
    """Scan natural text order-independently for apps, browsers, services, drives, settings, URLs, and topic."""
    reg = registry or AppActionRegistry()
    apps: list[str] = []
    browsers: list[str] = []
    services: list[str] = []
    drive_paths: list[str] = []
    special_folders: list[str] = []
    urls_or_domains: list[str] = []
    settings_pages: list[str] = []
    file_like_tokens: list[str] = []
    matched_tokens: set[str] = set()

    # 1. Explicit drive paths and "D drive" phrases
    for m in re.finditer(r"([A-Za-z]:[\\/][^\s,;\"']+)", text):
        p = m.group(1).strip()
        if p not in drive_paths:
            drive_paths.append(p)
    for m in re.finditer(r"\b(?:([A-Za-z])\s+drive|drive\s+([A-Za-z]))\b", text, flags=re.I):
        drv = (m.group(1) or m.group(2) or "").upper()
        if drv:
            dp = f"{drv}:\\"
            if dp not in drive_paths:
                drive_paths.append(dp)
            matched_tokens.update({drv.lower(), "drive"})

    # 2. URLs / domains & file names with extensions
    for raw_tok in text.split():
        tok = raw_tok.strip(".,!?;:\"'()[]{}")
        if not tok:
            continue
        if looks_like_url_or_domain(tok) and not re.match(r"^[A-Za-z]:", tok):
            if tok not in urls_or_domains:
                urls_or_domains.append(tok)
                matched_tokens.add(tok.lower())
        elif "." in tok and not tok.startswith(".") and re.match(r"^[A-Za-z0-9_\-]+\.[A-Za-z0-9]{1,6}$", tok):
            if tok not in file_like_tokens:
                file_like_tokens.append(tok)

    # 3. Special user folders & settings pages
    words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split() if w.strip(".,!?;:\"'()[]{}")]
    word_set = set(words)
    for sp_key in SPECIAL_USER_FOLDERS:
        if sp_key in word_set and sp_key not in {"home"}:
            if sp_key not in special_folders:
                special_folders.append(sp_key)
                matched_tokens.add(sp_key)

    for st_key in WINDOWS_SETTINGS_PAGES:
        if not st_key or st_key in {"home", "settings"}:
            continue
        if re.search(rf"\b{re.escape(st_key)}\b", text.lower()):
            if st_key not in settings_pages:
                settings_pages.append(st_key)

    # 4. Browsers, Services, and Discovered Apps via 1- and 2-word sliding windows
    _non_app_words = {
        "onto",
        "into",
        "from",
        "with",
        "some",
        "good",
        "sure",
        "call",
        "called",
        "named",
        "fresh",
        "starter",
        "panel",
        "menu",
        "project",
        "machine",
        "laptop",
        "today",
    }
    for n in (2, 1):
        for i in range(max(0, len(words) - n + 1)):
            span = " ".join(words[i : i + n])
            if not span or span in _TOPIC_STOPWORDS or span in _non_app_words:
                continue
            if n == 1 and (len(span) < 2 or span in {"go", "x", "so", "ai", "ml", "py", "my", "on", "in", "to"}):
                continue

            if reg.is_browser_app(span, catalog=catalog):
                if span not in browsers:
                    browsers.append(span)
                matched_tokens.update(span.split())

            svc, _svc_sc = reg.resolve_service(span, min_confidence=0.88)
            if svc is not None:
                if svc.service_id not in services:
                    services.append(svc.service_id)
                matched_tokens.update(span.split())

            if catalog is not None and not (n == 2 and any(w in _TOPIC_STOPWORDS or w in _non_app_words for w in span.split())):
                ent, _sc, _suggs = catalog.resolve_with_score(span, min_confidence=0.90)
                if ent is not None and ent.app_id not in apps:
                    apps.append(ent.app_id)
                    matched_tokens.update(span.split())

    # 5. Clean topic_text by stripping matched app/browser/service spans + stopwords
    topic_words = [
        w
        for w in words
        if w not in _TOPIC_STOPWORDS
        and w not in matched_tokens
        and not re.match(r"^[A-Za-z]:", w)
    ]
    topic_text = " ".join(topic_words).strip()

    return ExtractedEntities(
        apps=apps,
        browsers=browsers,
        services=services,
        drive_paths=drive_paths,
        special_folders=special_folders,
        urls_or_domains=urls_or_domains,
        settings_pages=settings_pages,
        file_like_tokens=file_like_tokens,
        topic_text=topic_text,
    )


class SemanticIntentRouter:
    """CPU Semantic Embedding Intent Router + Entity Priors + Part 2 Handoff."""

    def __init__(
        self,
        *,
        embedder: BaseEmbeddingProvider | None = None,
        prototypes: dict[str, list[str]] | None = None,
        phrase_store: LearnedPhraseStore | None = None,
        direct_threshold: float = 0.72,
        ambiguous_threshold: float = 0.46,
    ) -> None:
        self._lexical = LexicalCPUEmbedder()
        self._external_embedder = embedder
        self._prototypes = dict(prototypes or DEFAULT_INTENT_PROTOTYPES)
        self._phrase_store = phrase_store or LearnedPhraseStore()
        self._direct_threshold = direct_threshold
        self._ambiguous_threshold = ambiguous_threshold

        # Precompute sparse lexical prototype vectors immediately (< 1 ms, 0 RAM bloat)
        self._proto_sparse: dict[str, list[tuple[str, dict[str, float]]]] = {}
        for intent, examples in self._prototypes.items():
            self._proto_sparse[intent] = [(ex, self._lexical.featurize(ex)) for ex in examples]

        # Lazy dense cache for optional Ollama/custom CPU embedder
        self._dense_ready: bool | None = None
        self._proto_dense: dict[str, list[tuple[str, list[float]]]] = {}

    @property
    def phrase_store(self) -> LearnedPhraseStore:
        return self._phrase_store

    def _ensure_dense_cache(self) -> bool:
        if self._external_embedder is None:
            return False
        if self._dense_ready is not None:
            return self._dense_ready
        try:
            if not self._external_embedder.is_available():
                self._dense_ready = False
                return False
            all_examples: list[str] = []
            index_map: list[tuple[str, str]] = []
            for intent, examples in self._prototypes.items():
                for ex in examples:
                    all_examples.append(ex)
                    index_map.append((intent, ex))
            vectors = self._external_embedder.embed_texts(all_examples)
            if len(vectors) != len(all_examples):
                self._dense_ready = False
                return False
            grouped: dict[str, list[tuple[str, list[float]]]] = {}
            for (intent, ex), vec in zip(index_map, vectors):
                grouped.setdefault(intent, []).append((ex, vec))
            self._proto_dense = grouped
            self._dense_ready = True
            return True
        except Exception:
            self._dense_ready = False
            return False

    @staticmethod
    def _entity_prior(intent: str, entities: ExtractedEntities, raw_lower: str) -> float:
        """Compute an entity-compatibility adjustment so detected entities guide semantic intent."""
        bonus = 0.0
        if intent == "play_media":
            if "spotify" in entities.services or "youtube_music" in entities.services:
                bonus += 0.20
            if any(w in raw_lower for w in ("song", "music", "listen", "hear", "playlist", "jazz", "lofi", "beats", "vibe")):
                bonus += 0.14
        elif intent == "browser_open_tab":
            if entities.browsers and (entities.services or entities.urls_or_domains):
                bonus += 0.24
            elif entities.urls_or_domains:
                bonus += 0.16
        elif intent == "web_search":
            if entities.browsers and entities.topic_text:
                bonus += 0.10
        elif intent == "open_drive_or_folder":
            if entities.drive_paths or entities.special_folders:
                bonus += 0.20
        elif intent == "open_app":
            if entities.apps and not entities.file_like_tokens and not entities.drive_paths:
                bonus += 0.16
        elif intent == "pc_search":
            if entities.file_like_tokens and any(w in raw_lower for w in ("lost", "where", "find", "locate", "saved")):
                bonus += 0.22
        elif intent == "git_summary":
            if any(w in raw_lower for w in ("git", "repo", "commit", "diff", "uncommitted")):
                bonus += 0.22
        elif intent == "workspace_scaffold":
            if any(w in raw_lower for w in ("python", "ml", "web")) and any(w in raw_lower for w in ("project", "workspace", "template", "scaffold")):
                bonus += 0.20
        elif intent == "workspace_mkdir":
            if entities.drive_paths and any(w in raw_lower for w in ("folder", "directory")):
                bonus += 0.18
        elif intent == "workspace_create_file":
            if entities.file_like_tokens and any(w in raw_lower for w in ("file", "note", "create", "make", "touch")):
                bonus += 0.22
        elif intent == "windows_settings":
            if entities.settings_pages:
                bonus += 0.24
        elif intent == "limit_messaging":
            if any(w in raw_lower for w in ("text ", "dm ", "message ", "whatsapp", "email ")):
                bonus += 0.18
        elif intent == "limit_vision_part3":
            if any(w in raw_lower for w in ("screen", "screenshot", "traceback")):
                bonus += 0.18
        elif intent == "limit_llm_part2":
            if (
                not entities.apps
                and not entities.services
                and not entities.drive_paths
                and not entities.file_like_tokens
                and (
                    "?" in raw_lower
                    or any(
                        w in raw_lower
                        for w in ("explain", "summarize", "difference between", "write a", "translate", "how does", "why does")
                    )
                )
            ):
                bonus += 0.24
        return bonus

    def analyze(
        self,
        text: str,
        *,
        catalog: AppCatalog | None = None,
        registry: AppActionRegistry | None = None,
    ) -> SemanticRouteResult:
        """Score all capabilities semantically and classify into direct / ambiguous / out_of_limits."""
        cleaned = text.strip()
        entities = extract_entities(cleaned, catalog=catalog, registry=registry)
        if not cleaned:
            return SemanticRouteResult(
                route_tier="ambiguous",
                entities=entities,
                embedder_id=self._lexical.embedder_id,
            )

        # 1. Check learned user phrases first
        learned_cmd = self._phrase_store.match(cleaned)
        if learned_cmd is not None:
            return SemanticRouteResult(
                route_tier="direct",
                top_intent="learned_phrase",
                confidence=0.99,
                candidates=[
                    IntentCandidate(intent="learned_phrase", score=0.99, matched_example=learned_cmd)
                ],
                entities=entities,
                embedder_id="learned-phrase-memory",
                learned_command=learned_cmd,
            )

        q_sparse = self._lexical.featurize(cleaned)
        use_dense = self._ensure_dense_cache()
        q_dense: list[float] | None = None
        embedder_id = self._lexical.embedder_id
        if use_dense and self._external_embedder is not None:
            try:
                vecs = self._external_embedder.embed_texts([cleaned])
                if vecs:
                    q_dense = vecs[0]
                    embedder_id = f"{self._external_embedder.embedder_id}+{self._lexical.embedder_id}"
            except Exception:
                q_dense = None

        raw_lower = cleaned.lower()
        scored: list[IntentCandidate] = []
        for intent, proto_list in self._proto_sparse.items():
            best_lex = 0.0
            best_ex = ""
            for ex, p_vec in proto_list:
                sim = cosine_similarity_sparse(q_sparse, p_vec)
                if sim > best_lex:
                    best_lex = sim
                    best_ex = ex

            best_dense = 0.0
            if q_dense is not None and intent in self._proto_dense:
                for ex, d_vec in self._proto_dense[intent]:
                    sim_d = cosine_similarity_dense(q_dense, d_vec)
                    if sim_d > best_dense:
                        best_dense = sim_d
                        if not best_ex:
                            best_ex = ex

            base_score = (0.60 * best_dense + 0.40 * best_lex) if q_dense is not None else best_lex
            prior = self._entity_prior(intent, entities, raw_lower)
            final_score = round(min(1.0, base_score + prior), 4)
            scored.append(
                IntentCandidate(
                    intent=intent,
                    score=final_score,
                    matched_example=best_ex,
                    is_out_of_limits=(intent in _OUT_OF_LIMITS_INTENTS),
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        top_candidates = scored[:3]
        top = top_candidates[0] if top_candidates else None
        if top is None:
            return SemanticRouteResult(
                route_tier="ambiguous",
                entities=entities,
                embedder_id=embedder_id,
                used_dense_embeddings=(q_dense is not None),
            )

        if top.is_out_of_limits and top.score >= 0.56:
            return SemanticRouteResult(
                route_tier="out_of_limits",
                top_intent=top.intent,
                confidence=top.score,
                candidates=top_candidates,
                entities=entities,
                embedder_id=embedder_id,
                used_dense_embeddings=(q_dense is not None),
            )

        # Require a clear margin over runner-up or strong confidence for autonomous direct execution
        second_score = top_candidates[1].score if len(top_candidates) > 1 else 0.0
        margin = top.score - second_score
        can_direct = (
            top.score >= self._direct_threshold
            or (top.score >= 0.58 and margin >= 0.14)
        )
        if can_direct:
            tier = "direct"
        elif top.score >= self._ambiguous_threshold:
            tier = "ambiguous"
        else:
            tier = "escalate_part2"

        return SemanticRouteResult(
            route_tier=tier,  # type: ignore[arg-type]
            top_intent=top.intent,
            confidence=top.score,
            candidates=top_candidates,
            entities=entities,
            embedder_id=embedder_id,
            used_dense_embeddings=(q_dense is not None),
        )


def build_action_from_semantic_route(
    route: SemanticRouteResult,
    *,
    raw_text: str,
    catalog: AppCatalog | None,
    fallback_ws: str,
) -> tuple[str, dict[str, Any]] | None:
    """Translate a high-confidence SemanticRouteResult + ExtractedEntities into a Part 1 dispatch tuple."""
    intent = route.top_intent
    ent = route.entities
    topic = strip_media_fillers(ent.topic_text or "")

    if intent == "play_media":
        svc = "spotify" if "spotify" in ent.services else ("youtube" if "youtube" in ent.services else None)
        if svc is None:
            has_spotify = catalog is not None and catalog.resolve("spotify") is not None
            wants_video = any(w in raw_text.lower() for w in ("video", "watch", "trailer", "tutorial"))
            svc = "youtube" if (wants_video or not has_spotify) else "spotify"
        q = topic or "chill lofi beats"
        return (
            "universal_action",
            {
                "intent": "universal_action",
                "action": ParsedUniversalAction(app_query=svc, verb="play", target=q, raw_text=raw_text),
            },
        )

    if intent == "browser_open_tab":
        browser = ent.browsers[0] if ent.browsers else "chrome"
        if ent.urls_or_domains:
            target = ent.urls_or_domains[0]
        elif ent.services:
            target = ent.services[0]
        elif topic:
            target = strip_tab_fillers(topic) or topic
        else:
            return None
        return (
            "universal_action",
            {
                "intent": "universal_action",
                "action": ParsedUniversalAction(app_query=browser, verb="open", target=target, raw_text=raw_text),
            },
        )

    if intent == "web_search":
        browser = ent.browsers[0] if ent.browsers else "google"
        svc = next((s for s in ent.services if s not in {"google"}), None)
        q = topic
        if not q:
            return None
        if svc and ent.browsers:
            action = ParsedUniversalAction(app_query=svc, verb="search", target=q, via_app=browser, raw_text=raw_text)
        elif svc:
            action = ParsedUniversalAction(app_query=svc, verb="search", target=q, raw_text=raw_text)
        else:
            action = ParsedUniversalAction(app_query=browser, verb="search", target=q, raw_text=raw_text)
        return ("universal_action", {"intent": "universal_action", "action": action})

    if intent == "open_drive_or_folder":
        if ent.drive_paths:
            return ("workspace_open", {"intent": "workspace_open", "target_path": ent.drive_paths[0], "app_name": "explorer"})
        if ent.special_folders:
            sp = AppActionRegistry.resolve_special_folder(ent.special_folders[0])
            if sp:
                return ("workspace_open", {"intent": "workspace_open", "target_path": sp, "app_name": "explorer"})
        return None

    if intent == "open_app":
        if ent.apps:
            return ("app_launch", {"intent": "app_launch", "app_name": ent.apps[0], "target_path": ent.apps[0]})
        if ent.browsers:
            return ("app_launch", {"intent": "app_launch", "app_name": ent.browsers[0], "target_path": ent.browsers[0]})
        return None

    if intent == "pc_search":
        q = (ent.file_like_tokens[0] if ent.file_like_tokens else ent.topic_text).strip()
        if not q:
            return None
        return ("pc_search", {"intent": "pc_search", "query": q})

    if intent in {"git_summary", "workspace_tree", "workspace_advise"}:
        target = ent.drive_paths[0] if ent.drive_paths else fallback_ws
        return (intent, {"intent": intent, "target_path": target})

    if intent == "windows_settings":
        sub = ent.settings_pages[0] if ent.settings_pages else ""
        return (
            "universal_action",
            {
                "intent": "universal_action",
                "action": ParsedUniversalAction(app_query="settings", verb="settings", target=sub, raw_text=raw_text),
            },
        )

    if intent == "app_list":
        return ("app_list", {"intent": "app_list", "filter": ""})

    if intent == "status":
        return ("status", {})

    _editor_or_shell_apps = {"antigravity", "vscode", "cursor", "explorer", "terminal", "notepad"}

    if intent == "workspace_mkdir":
        name_tok = _extract_last_name_candidate(raw_text, ent.topic_text)
        if not name_tok:
            return None
        base = Path(ent.drive_paths[0]) if ent.drive_paths else Path(fallback_ws)
        open_app = next((a for a in ent.apps if a in _editor_or_shell_apps), None)
        return (
            "workspace_mkdir",
            {"intent": "workspace_mkdir", "target_path": str(base / name_tok), "open_in": open_app},
        )

    if intent == "workspace_scaffold":
        raw_lower = raw_text.lower()
        tmpl = "ml" if "ml" in raw_lower or "machine learning" in raw_lower else ("web" if "web" in raw_lower else "python")
        name_tok = _extract_last_name_candidate(raw_text, ent.topic_text)
        if not name_tok:
            return None
        base = Path(ent.drive_paths[0]) if ent.drive_paths else Path(fallback_ws)
        open_app = next((a for a in ent.apps if a in _editor_or_shell_apps), None)
        return (
            "workspace_scaffold",
            {
                "intent": "workspace_scaffold",
                "target_path": str(base / name_tok),
                "template": tmpl,
                "open_in": open_app,
            },
        )

    if intent == "workspace_create_file":
        fname = ent.file_like_tokens[0] if ent.file_like_tokens else ""
        if not fname:
            return None
        base = Path(ent.drive_paths[0]) if ent.drive_paths else Path(fallback_ws)
        open_app = next((a for a in ent.apps if a in _editor_or_shell_apps), None)
        return (
            "workspace_create_file",
            {
                "intent": "workspace_create_file",
                "target_path": str(base / fname),
                "content": "",
                "open_in": open_app,
            },
        )

    return None


def _extract_last_name_candidate(raw_text: str, topic_text: str) -> str:
    m_named = re.search(
        r"\b(?:called|named)\s+[\"']?([A-Za-z0-9_.\-]+)[\"']?",
        raw_text,
        flags=re.I,
    )
    if m_named:
        return m_named.group(1).strip()

    skip = {
        "called",
        "named",
        "project",
        "template",
        "skeleton",
        "boilerplate",
        "workspace",
        "starter",
        "bootstrap",
        "scaffold",
        "setup",
        "init",
        "initialize",
        "build",
        "create",
        "make",
        "toss",
        "drop",
        "python",
        "ml",
        "web",
        "machine",
        "learning",
        "folder",
        "directory",
    }
    candidates = [
        tok.strip("\"'.,!?")
        for tok in topic_text.split()
        if tok.strip("\"'.,!?").lower() not in skip
        and re.match(r"^[A-Za-z0-9_.\-]+$", tok.strip("\"'.,!?"))
    ]
    return candidates[-1] if candidates else ""
