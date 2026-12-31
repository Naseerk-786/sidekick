"""Order-independent semantic NLU slot & multi-clause parser for Part 1 (pure stdlib, zero LLM)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from agents.app_actions import (
    AppActionRegistry,
    ParsedUniversalAction,
    WINDOWS_SETTINGS_PAGES,
    looks_like_url_or_domain,
    strip_app_wrappers,
    strip_media_fillers,
    strip_tab_fillers,
)
from agents.app_discovery import AppCatalog, normalize_app_token
from agents.nlp_router import normalize_human_input
from agents.workspace_agent import probe_unquoted_windows_path
from security.policy_engine import BLOCKED_APP_NAMES

# Natural drive & location phrases ("on D drive", "in my D drive", "inside projects on D drive").
_DRIVE_PHRASE_RE = re.compile(
    r"\b(?:(?:in|on|to|into|at|under|inside)\s+)?(?:(?:my|the)\s+)?(?:([A-Za-z])\s+drive|drive\s+([A-Za-z]))\b",
    flags=re.I,
)
_PREPOSED_DRIVE_SUBFOLDER_RE = re.compile(
    r"\b(?:in|inside|into|under)\s+(?:the\s+)?([A-Za-z0-9_.\-]+)\s+(?:folder\s+)?(?:on|in)\s+(?:(?:my|the)\s+)?([A-Za-z])\s+drive\b",
    flags=re.I,
)
_PREPOSITION_TAIL_RE = re.compile(
    r"\s+(?:on|in|from|via|using|with|through|inside)\s+([A-Za-z0-9_.+\- ]+)$",
    flags=re.I,
)
_PLAY_VERBS_RE = re.compile(
    r"^(?:start\s+)?(play|playing|listen(?:ing)?\s+to|listen|watch|watching|stream|streaming|put\s+on|queue(?:\s+up)?|hear)\b\s*(.*)$",
    flags=re.I,
)
_SEARCH_VERBS_RE = re.compile(
    r"^(search(?:\s+for)?|look\s+up|lookup|google|browse(?:\s+for)?)\b\s*(.*)$",
    flags=re.I,
)
_OPEN_IN_CLAUSE_RE = re.compile(
    r"^(?:open|launch|start)\s+(?:it|that|this|the\s+(?:folder|file|project|repo|workspace))?\s*(?:in|with|using)\s+([A-Za-z0-9_.+\- ]+)$",
    flags=re.I,
)
_REASON_SPLIT_RE = re.compile(r"\s*(?:,?\s+\b(?:so|therefore|thus)\b|->)\s+", flags=re.I)
_SEQ_SPLIT_RE = re.compile(
    r"\s*(?:;\s*|\s*,?\s+\bthen\b\s+|\s+\band\s+also\b\s+|\s+\balso\b\s+)",
    flags=re.I,
)
_PC_WORDS = {
    "pc",
    "my pc",
    "computer",
    "my computer",
    "laptop",
    "my laptop",
    "files",
    "my files",
    "folders",
    "disk",
    "drive",
    "d drive",
    "my d drive",
}
_SETTINGS_KEYS = {k for k in WINDOWS_SETTINGS_PAGES if k and k not in {"home", "settings"}}


def _is_blocked_token(tok: str) -> bool:
    cleaned = tok.strip().strip("\"'")
    if not cleaned:
        return False
    norm = normalize_app_token(cleaned)
    return (
        cleaned.lower() in BLOCKED_APP_NAMES
        or Path(cleaned).stem.lower() in BLOCKED_APP_NAMES
        or norm in BLOCKED_APP_NAMES
    )


def extract_drive_or_location(
    text: str,
    *,
    fallback_ws: str,
) -> tuple[str | None, str]:
    """Extract human drive/folder phrases ('on D drive', 'inside projects on D drive') and return (path, stripped_text)."""
    # 1. Explicit Windows drive path ("D:\foo\bar")
    probed = probe_unquoted_windows_path(text)
    if probed:
        cleaned = text.replace(f'"{probed}"', "").replace(f"'{probed}'", "").replace(probed, "")
        cleaned = re.sub(r"\b(?:in|on|at|to|into|under|inside)\s*$", "", cleaned.strip(), flags=re.I).strip()
        return probed, re.sub(r"\s+", " ", cleaned).strip()

    # 2. "inside <folder> on D drive" — skip app names preceded by "open/launch in <app> in D drive"
    _APP_WORDS = {
        "vscode",
        "code",
        "antigravity",
        "cursor",
        "notepad",
        "explorer",
        "chrome",
        "brave",
        "edge",
        "firefox",
        "pycharm",
        "zed",
        "terminal",
        "powershell",
        "word",
        "excel",
        "powerpoint",
        "obsidian",
    }
    m_sub = _PREPOSED_DRIVE_SUBFOLDER_RE.search(text)
    if m_sub:
        folder = m_sub.group(1).strip()
        drive = m_sub.group(2).upper()
        prefix_before = text[: m_sub.start()].rstrip().lower()
        preceded_by_open = bool(re.search(r"\b(?:open|launch)(?:ed)?(?:\s+it)?$", prefix_before))
        if folder.lower() not in _APP_WORDS and not preceded_by_open:
            base = f"{drive}:\\{folder}"
            stripped = (text[: m_sub.start()] + " " + text[m_sub.end() :]).strip()
            return base, re.sub(r"\s+", " ", stripped).strip()

    # 3. "on D drive" / "in my D drive" / "drive D"
    m_drv = _DRIVE_PHRASE_RE.search(text)
    if m_drv:
        drive = (m_drv.group(1) or m_drv.group(2) or "").upper()
        if drive:
            stripped = (text[: m_drv.start()] + " " + text[m_drv.end() :]).strip()
            return f"{drive}:\\", re.sub(r"\s+", " ", stripped).strip()

    # 4. "in/on desktop|downloads|documents"
    m_special = re.search(
        r"\b(?:in|on|into|to)\s+(?:my\s+|the\s+)?(desktop|downloads|documents|pictures|videos|music)\b",
        text,
        flags=re.I,
    )
    if m_special:
        resolved = AppActionRegistry.resolve_special_folder(m_special.group(1))
        if resolved:
            stripped = (text[: m_special.start()] + " " + text[m_special.end() :]).strip()
            return resolved, re.sub(r"\s+", " ", stripped).strip()

    return None, text


def extract_reason_and_clauses(raw_text: str) -> tuple[str | None, list[str]]:
    """Split conversational context ('I want to make X, so open Y') and multi-step chains safely."""
    text = raw_text.strip()
    if not text or text.startswith("/"):
        return None, [text]

    # Step 1: Reason / consequence split ("I want to make a web app, so open vscode")
    reason_ctx: str | None = None
    action_text = text
    m_reason = _REASON_SPLIT_RE.search(text)
    if m_reason:
        left = text[: m_reason.start()].strip()
        right = text[m_reason.end() :].strip()
        if left and right:
            left_norm = normalize_human_input(left)
            right_norm = normalize_human_input(right)
            # If right is just "open it in <app>", keep left+right fused as ONE action!
            if _OPEN_IN_CLAUSE_RE.match(right_norm):
                action_text = f"{left} and {right}"
            elif _looks_like_concrete_action(left_norm):
                # Both sides are concrete actions -> sequential chain
                return None, [left, right]
            else:
                # Left is background intent/context ("I want to make a website"), right is the action!
                reason_ctx = left
                action_text = right

    # Step 2: Check sequential separators (';', ', then ', ' then ', ' and also ')
    parts = [p.strip() for p in _SEQ_SPLIT_RE.split(action_text) if p.strip()]
    if len(parts) > 1:
        # Fuse trailing "open it in <app>" back onto the preceding creation clause
        fused: list[str] = []
        for part in parts:
            if fused and _OPEN_IN_CLAUSE_RE.match(normalize_human_input(part)):
                fused[-1] = f"{fused[-1]} and {part}"
            else:
                fused.append(part)
        return reason_ctx, fused[:4]

    # Step 3: Check "open <A> and open <B>" where <A> is NOT a browser and <B> is not a file/path
    # Example: "open notepad and open calculator" -> 2 steps!
    # Counter-example: "open brave and open youtube" (browser) or "open notepad and open plan.md" (file) -> 1 step!
    m_two_opens = re.match(
        r"^((?:open|launch|start)\s+[^,]+?)\s+and\s+((?:open|launch|start)\s+.+)$",
        normalize_human_input(action_text),
        flags=re.I,
    )
    if m_two_opens:
        c1, c2 = m_two_opens.group(1).strip(), m_two_opens.group(2).strip()
        first_target = re.sub(r"^(?:open|launch|start)\s+", "", c1, flags=re.I).strip()
        second_target = re.sub(r"^(?:open|launch|start)\s+", "", c2, flags=re.I).strip()
        second_is_file_or_path = (
            "/" in second_target
            or "\\" in second_target
            or bool(Path(second_target).suffix)
            or second_target.lower() in {"downloads", "desktop", "documents", "sidekick", "winterintern"}
        )
        if not AppActionRegistry.is_browser_app(first_target) and not second_is_file_or_path:
            return reason_ctx, [c1, c2]

    return reason_ctx, [action_text]


def _looks_like_concrete_action(norm_clause: str) -> bool:
    lower = norm_clause.lower()
    if re.match(
        r"^(?:open|launch|start|play|search|find|locate|create|make|scaffold|rename|google|in\s+|on\s+|check\s+git|show\s+)",
        lower,
    ):
        # Distinguish vague goal ("make a website" / "start a new app" / "build a portfolio website")
        # from concrete named creation ("make a folder demo" / "create python project demo")
        if re.match(
            r"^(?:make|build|start|begin|create|develop|write)\s+(?:a|an|some|my)\s+"
            r"(?:(?:new|fresh|simple|small|quick|portfolio|personal|demo)\s+){0,2}"
            r"(?:website|web\s+app|app|application|project|game|script|bot|tool|prototype|portfolio)$",
            lower,
        ):
            return False
        return True
    return False


_FILE_ADJECTIVES = (
    r"(?:(?:new|empty|blank|fresh|markdown|md|text|txt|python|py|json|yaml|yml|html|css|csv|notes?|config|readme)\s+){0,4}"
)


def parse_create_file_intent(
    norm_text: str,
    fallback_ws: str,
    detect_app_fn,
    *,
    pc_search: Any | None = None,
    writable_fallback: str | None = None,
) -> dict[str, Any] | None:
    """Parse natural file-creation commands globally in any word order.

    Handles e.g.:
      - 'create a file notes.md on D drive'
      - 'make a file name python.ipynb and open in vscode in d drive'
      - 'create test.py inside dl practical folder and open in vscode'
      - 'touch app.py'
    """
    lower = norm_text.lower()
    if not re.search(
        rf"\b(?:create|make|new|add|touch)\s+(?:(?:a|an)\s+)?{_FILE_ADJECTIVES}file\b|^touch\s+",
        lower,
    ):
        return None

    open_in = detect_app_fn(norm_text)

    # 1. Extract explicit drive/location FIRST so trailing phrases like
    #    '... and open in vscode in d drive' NEVER swallow 'in d drive'!
    base_text = norm_text.strip().rstrip(".!?")
    loc_path, without_loc = extract_drive_or_location(base_text, fallback_ws=fallback_ws)

    # 2. Strip 'and open [it] in/with <app>' clause cleanly
    cleaned = re.sub(
        r"\s+(?:and\s+)?(?:open|launch)(?:ed)?\s+(?:it\s+)?(?:in|with)\s+[A-Za-z0-9_.+\- ]+?$",
        "",
        without_loc,
        flags=re.I,
    ).strip()

    # 3. Optional inline content: 'with content "..."' or 'saying "..."'
    content = ""
    m_content = re.search(
        r"\s+(?:with\s+content|containing|saying|with\s+text)\s+(?:\"([^\"]*)\"|'([^']*)'|(.+))$",
        cleaned,
        flags=re.I,
    )
    if m_content:
        content = (m_content.group(1) or m_content.group(2) or m_content.group(3) or "").strip()
        cleaned = cleaned[: m_content.start()].strip()

    # 4. If no drive/special folder was matched yet, check for a named PC folder like
    #    'in dl practical folder' or 'inside skycast' and resolve it globally via PCFileSearch!
    if loc_path is None and pc_search is not None:
        m_named_dir = re.search(
            r"\s+(?:in|inside|into|under)\s+(?:(?:my|the)\s+)?(.+?)(?:\s+(?:folder|directory|dir|project))?$",
            cleaned,
            flags=re.I,
        )
        if m_named_dir:
            dir_cand = m_named_dir.group(1).strip().strip("\"'")
            if dir_cand and not Path(dir_cand).suffix:
                hits = pc_search.search(dir_cand, extra_roots=[fallback_ws], limit=5, min_score=0.65, kind_preference="dir")
                dir_hits = [h for h in hits if h.kind == "dir"]
                if dir_hits and dir_hits[0].score >= 0.72:
                    loc_path = dir_hits[0].path
                    cleaned = cleaned[: m_named_dir.start()].strip()

    # 5. Extract filename, cleanly skipping 'name' / 'named' / 'called' / 'titled' / 'with name'
    m_name = re.search(
        rf"(?:(?:create|make|new|add)\s+(?:(?:a|an)\s+)?{_FILE_ADJECTIVES}file|touch)\s+"
        r"(?:(?:(?:with|of)\s+)?(?:called|named|name|titled)\s+)?[\"']?([A-Za-z0-9_.\-]+)[\"']?",
        cleaned,
        flags=re.I,
    )
    filename = m_name.group(1).strip() if m_name else ""
    if filename.lower() in {"in", "on", "at", "into", "inside", "named", "called", "name", "titled", "with", "and", "open"}:
        filename = ""

    # Fallback: scan for an explicit filename token with an extension (e.g. python.ipynb, notes.md)
    if not filename:
        m_ext = re.search(r"\b([A-Za-z0-9_\-]+\.[A-Za-z0-9]{1,8})\b", cleaned)
        if m_ext:
            filename = m_ext.group(1).strip()

    effective_base = writable_fallback or fallback_ws
    if loc_path and Path(loc_path).suffix and not filename:
        target = loc_path
    elif loc_path and filename:
        target = str(Path(loc_path) / filename)
    elif filename:
        target = str(Path(effective_base) / filename)
    else:
        return None

    return {
        "intent": "workspace_create_file",
        "target_path": target,
        "content": content,
        "open_in": open_in,
    }


def parse_rename_intent(norm_text: str, fallback_ws: str) -> dict[str, Any] | None:
    """Parse natural rename commands ('rename old.txt to new.txt', 'rename D:\\foo to bar')."""
    m = re.match(
        r"^rename\s+(?:(?:the\s+)?(?:file|folder|directory)\s+)?(.+?)\s+(?:to|as|into)\s+[\"']?([^\"']+)[\"']?$",
        norm_text.strip().rstrip(".!?"),
        flags=re.I,
    )
    if not m:
        return None
    raw_src = m.group(1).strip().strip("\"'")
    new_name = m.group(2).strip().strip("\"'")
    if not raw_src or not new_name:
        return None

    loc_path, rem = extract_drive_or_location(raw_src, fallback_ws=fallback_ws)
    if loc_path and not rem:
        src_path = loc_path
    elif loc_path and rem:
        src_path = str(Path(loc_path) / rem)
    elif re.match(r"^[A-Za-z]:", raw_src) or raw_src.startswith(("\\\\", "//")):
        src_path = raw_src
    else:
        src_path = str(Path(fallback_ws) / raw_src)

    return {
        "intent": "workspace_rename",
        "target_path": src_path,
        "new_name": new_name,
    }


def parse_order_independent_action(
    norm_text: str,
    *,
    registry: AppActionRegistry,
    catalog: AppCatalog | None,
    fallback_ws: str,
) -> tuple[str, dict[str, Any]] | None:
    """Order-independent semantic slot parser for apps, media, browsers, drives, and settings."""
    cleaned = norm_text.strip().rstrip(".!?").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()

    # 1. Natural Drive Open ("open D drive", "open my D drive", "show D drive", "open C drive")
    m_open_drv = re.match(
        r"^(?:open|show|browse|explore|go\s+to)\s+(?:(?:my|the)\s+)?(?:([A-Za-z])\s+drive|drive\s+([A-Za-z]))$",
        cleaned,
        flags=re.I,
    )
    if m_open_drv:
        drive = (m_open_drv.group(1) or m_open_drv.group(2) or "").upper()
        return (
            "workspace_open",
            {"intent": "workspace_open", "target_path": f"{drive}:\\", "app_name": "explorer"},
        )

    # 2. Natural Special User Folder Open ("open downloads", "open my desktop", "open documents")
    m_open_special = re.match(
        r"^(?:open|show|browse|go\s+to)\s+(?:(?:my|the)\s+)?(desktop|downloads|documents|pictures|videos|music)(?:\s+folder)?$",
        cleaned,
        flags=re.I,
    )
    if m_open_special:
        resolved = registry.resolve_special_folder(m_open_special.group(1))
        if resolved:
            return (
                "workspace_open",
                {"intent": "workspace_open", "target_path": resolved, "app_name": "explorer"},
            )

    # 3. Natural Settings in ANY order ("bluetooth settings", "open the sound settings panel", "settings bluetooth", "wifi settings")
    m_set_any = (
        re.match(
            r"^(?:open|show|go\s+to|launch)?\s*(?:the\s+)?(?:windows\s+|system\s+)?([a-z\- ]+?)\s+settings(?:\s+(?:panel|page|menu|window|tab))?$",
            lower,
        )
        or re.match(r"^(?:windows\s+)?settings\s+([a-z\- ]+)$", lower)
    )
    if m_set_any:
        sub = m_set_any.group(1).strip()
        sub_norm = sub.replace("-", " ")
        if sub in _SETTINGS_KEYS or sub_norm in _SETTINGS_KEYS or sub in {"windows", "win", "system", "wi-fi"}:
            return (
                "universal_action",
                {
                    "intent": "universal_action",
                    "action": ParsedUniversalAction(
                        app_query="settings",
                        verb="settings",
                        target="" if sub in {"windows", "win", "system"} else sub_norm,
                        raw_text=cleaned,
                    ),
                },
            )

    # 4. Play / Listen / Watch in ANY order:
    #    - "play blinding lights in spotify" / "play blinding lights from spotify"
    #    - "play blinding lights spotify" (no preposition!)
    #    - "play blinding lights" (no service named -> smart default: Spotify if song/installed else YouTube!)
    m_play = _PLAY_VERBS_RE.match(cleaned)
    if m_play:
        rest = m_play.group(2).strip()
        if rest:
            # 4a. Explicit preposition tail: "play <query> in/on/from/via/using <app/service>"
            m_tail = _PREPOSITION_TAIL_RE.search(rest)
            if m_tail:
                app_raw = m_tail.group(1).strip().strip("\"'")
                query_raw = rest[: m_tail.start()].strip()
                if app_raw and app_raw.lower() not in _PC_WORDS:
                    if _is_blocked_token(app_raw):
                        return _wrap_universal(app_raw, "play", query_raw, cleaned)
                    return _wrap_universal(strip_app_wrappers(app_raw) or app_raw, "play", query_raw, cleaned)

            # 4b. Trailing app/service with NO preposition ("play blinding lights spotify" / "play lofi youtube")
            words = rest.split()
            if len(words) >= 2:
                for tail_len in (2, 1):
                    if len(words) <= tail_len:
                        continue
                    tail_cand = " ".join(words[-tail_len:])
                    head_query = " ".join(words[:-tail_len]).strip()
                    svc, _sc = registry.resolve_service(tail_cand, min_confidence=0.86)
                    if svc is not None and head_query:
                        return _wrap_universal(svc.service_id, "play", head_query, cleaned)

            # 4c. Standalone "play <song/video>" with NO app named -> smart default!
            # If user says "video"/"trailer"/"tutorial" -> YouTube; if Spotify is installed -> Spotify; else YouTube.
            q_clean = strip_media_fillers(rest)
            if q_clean:
                wants_video = any(w in lower for w in ("video", "trailer", "tutorial", "watch ", "lecture", "podcast"))
                has_spotify = catalog is not None and catalog.resolve("spotify") is not None
                default_svc = "youtube" if (wants_video or not has_spotify) else "spotify"
                return _wrap_universal(default_svc, "play", q_clean, cleaned)

    # 5. Search / Look up in ANY order:
    #    - "search python decorators" (no browser named -> Google in default browser!)
    #    - "search python decorators in/on/from brave" / "search python decorators github"
    m_search = _SEARCH_VERBS_RE.match(cleaned)
    if m_search:
        rest = m_search.group(2).strip()
        # Exclude PC search phrasing ("search my pc for ...", "search files ...", "search d drive for ...")
        if rest and not re.match(
            r"^(?:(?:my|the)\s+)?(?:pc|computer|laptop|files|folders|d\s+drive|drive\s+d)\b",
            rest,
            flags=re.I,
        ):
            m_tail = _PREPOSITION_TAIL_RE.search(rest)
            if m_tail:
                app_raw = m_tail.group(1).strip().strip("\"'")
                query_raw = rest[: m_tail.start()].strip()
                if app_raw and app_raw.lower() not in _PC_WORDS and query_raw:
                    return _wrap_universal(strip_app_wrappers(app_raw) or app_raw, "search", query_raw, cleaned)

            _generic_non_service_tails = {
                "docs",
                "doc",
                "drive",
                "sheets",
                "calendar",
                "maps",
                "mail",
                "video",
                "music",
                "code",
            }
            words = rest.split()
            if len(words) >= 2:
                for tail_len in (2, 1):
                    if len(words) <= tail_len:
                        continue
                    tail_cand = " ".join(words[-tail_len:])
                    head_query = " ".join(words[:-tail_len]).strip()
                    if tail_cand.lower() not in _generic_non_service_tails:
                        svc, _sc = registry.resolve_service(tail_cand, min_confidence=0.86)
                        if svc is not None and svc.search_url_template and head_query:
                            return _wrap_universal(svc.service_id, "search", head_query, cleaned)
                    if registry.is_browser_app(tail_cand, catalog=catalog) and head_query:
                        return _wrap_universal(strip_app_wrappers(tail_cand), "search", head_query, cleaned)

            # Standalone "search <topic>" -> Google search in default browser!
            return _wrap_universal("google", "search", rest.strip("\"'"), cleaned)

    # 6. App/Service-First WITHOUT "in" or comma:
    #    - "spotify play blinding lights"
    #    - "brave open youtube" / "brave search python"
    #    - "youtube play lofi" / "github search langchain"
    #    - "vscode open sidekick" / "explorer open downloads"
    m_app_first = re.match(
        r"^([A-Za-z0-9_.+\- ]+?)\s+(?:,\s*)?"
        r"(open|go\s+to|visit|play|playing|watch|listen\s+to|search(?:\s+for)?|look\s+up)\b\s*(.*)$",
        cleaned,
        flags=re.I,
    )
    if m_app_first:
        raw_head = m_app_first.group(1).strip().strip("\"'")
        raw_verb = m_app_first.group(2).strip().lower()
        rest_target = m_app_first.group(3).strip()
        if raw_head and len(raw_head.split()) <= 3:
            head_clean = strip_app_wrappers(raw_head) or raw_head
            if _is_blocked_token(head_clean):
                verb = "play" if raw_verb.startswith(("play", "watch", "listen")) else ("search" if raw_verb.startswith(("search", "look")) else "open")
                return _wrap_universal(head_clean, verb, rest_target, cleaned)

            is_browser = registry.is_browser_app(head_clean, catalog=catalog)
            svc, _ = registry.resolve_service(head_clean, min_confidence=0.82)
            app_ent = catalog.resolve(head_clean) if catalog is not None else None
            if is_browser or svc is not None or app_ent is not None:
                verb = (
                    "play"
                    if raw_verb.startswith(("play", "watch", "listen"))
                    else ("search" if raw_verb.startswith(("search", "look")) else "open")
                )
                return _wrap_universal(head_clean, verb, rest_target, cleaned)

    # 7. Verbless "<service_or_url> in/on <browser>" (e.g. "youtube in brave", "github.com in chrome")
    m_verbless_browser = re.match(
        r"^(.+?)\s+(?:in|on|with|using)\s+([A-Za-z0-9_.+\- ]+)$",
        cleaned,
        flags=re.I,
    )
    if m_verbless_browser:
        left_raw = m_verbless_browser.group(1).strip()
        right_raw = m_verbless_browser.group(2).strip()
        right_clean = strip_app_wrappers(right_raw) or right_raw
        if registry.is_browser_app(right_clean, catalog=catalog) and len(left_raw.split()) <= 5:
            stripped = strip_tab_fillers(left_raw)
            svc, _ = registry.resolve_service(stripped, min_confidence=0.80) if stripped else (None, 0.0)
            is_subpage = False
            if svc is None and stripped:
                sp_parts = stripped.split(None, 1)
                if len(sp_parts) == 2:
                    svc_head, _ = registry.resolve_service(sp_parts[0], min_confidence=0.80)
                    if svc_head is not None and sp_parts[1].strip().lower() in svc_head.subpages:
                        is_subpage = True
            if stripped and (svc is not None or is_subpage or looks_like_url_or_domain(stripped)):
                return _wrap_universal(right_clean, "open", stripped, cleaned)

    return None


def _wrap_universal(
    app_query: str,
    verb: str,
    target: str,
    raw_text: str,
    via_app: str | None = None,
) -> tuple[str, dict[str, Any]]:
    action = ParsedUniversalAction(
        app_query=app_query,
        verb=verb,  # type: ignore[arg-type]
        target=target.strip(),
        via_app=via_app,
        raw_text=raw_text,
    )
    return ("universal_action", {"intent": "universal_action", "action": action})
