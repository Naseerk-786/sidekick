"""Human-first natural language preprocessor, conversational intent mapper, and limit explainer."""

from __future__ import annotations

import re

# Conversational lead-ins humans naturally type or speak before a request.
_LEADING_FILLER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:hey|hi|hello|yo|ok|okay|alright)\s+sidekick\b[,:\s!\-]*", flags=re.I),
    re.compile(r"^(?:hey|yo|um+|uh+|well|so|actually|basically)\s*[,:\-]\s*", flags=re.I),
    re.compile(r"^(?:please|kindly|plz|pls)\s+", flags=re.I),
    re.compile(r"^(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+)?", flags=re.I),
    re.compile(r"^do\s+you\s+mind\s+", flags=re.I),
    re.compile(r"^i(?:'d|\s+would|\s+just)?\s+(?:like|want|need)\s+(?:you\s+)?to\s+", flags=re.I),
    re.compile(r"^i\s+(?:kind\s+of\s+|kinda\s+|really\s+)?feel\s+like\s+", flags=re.I),
    re.compile(r"^(?:help\s+me\s+(?:to\s+)?|go\s+ahead\s+and\s+|let'?s\s+|just\s+)", flags=re.I),
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:for\s+me|please|plz|pls|right\s+now|rn|thanks|thank\s+you|bro|buddy)[?.!]*$",
    flags=re.I,
)

# Casual spoken action synonyms -> clean canonical action verbs.
_VERB_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:pull\s+up|bring\s+up|fire\s+up|boot\s+up|pop\s+open|load\s+up|take\s+me\s+to|go\s+to|visit|navigate\s+to)\s+", flags=re.I), "open "),
    (re.compile(r"^(?:put\s+on|throw\s+on|queue\s+up|queue|blast)\s+", flags=re.I), "play "),
    (re.compile(r"^(?:look\s+for|search\s+for\s+my\s+file|check\s+if\s+i\s+have)\s+", flags=re.I), "find "),
    (re.compile(r"^where\s+did\s+i\s+(?:put|save|keep|store)\s+", flags=re.I), "find "),
    (re.compile(r"^do\s+i\s+have\s+(?:a\s+)?(?:file|folder|doc|document|pdf)\s+(?:called|named)?\s*", flags=re.I), "find "),
)

# Inline casual verbs inside "in <app>, <casual verb> ..." or "open <app> and <casual verb> ...".
_INLINE_VERB_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:pull\s+up|bring\s+up|pop\s+open)\b", flags=re.I), "open"),
    (re.compile(r"\b(?:put\s+on|throw\s+on|queue\s+up)\b", flags=re.I), "play"),
)

# Common minor spelling mistakes in commands, container words, special folders & voice STT "dot <ext>".
_COMMON_TYPO_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:opne|opn|oepn|opem|openm)\b", flags=re.I), "open"),
    (re.compile(r"^(?:launc|lauch|lanuch|luanch)\b", flags=re.I), "launch"),
    (re.compile(r"\b(?:uplaod|uplod|upoad|uload|uploa)\b", flags=re.I), "upload"),
    (re.compile(r"\b(?:downlaod|downlod|dwonload|donwload)\b", flags=re.I), "download"),
    (re.compile(r"^(?:serch|saerch|seach|sarch)\b", flags=re.I), "search"),
    (re.compile(r"^(?:fnd|fidn)\b", flags=re.I), "find"),
    (re.compile(r"^(?:creat|crate|cerate)\b", flags=re.I), "create"),
    (re.compile(r"^(?:renmae|renam|rname)\b", flags=re.I), "rename"),
    (re.compile(r"\b(?:fodler|floder|foldr|flder)\b", flags=re.I), "folder"),
    (re.compile(r"\b(?:directry|directoy|direcotry)\b", flags=re.I), "directory"),
    (re.compile(r"\bflie\b", flags=re.I), "file"),
    (re.compile(r"\b(?:dowloads|downlaods|downlods|dwonloads)\b", flags=re.I), "downloads"),
    (re.compile(r"\b(?:desktp|dekstop|deskotp|dsktop)\b", flags=re.I), "desktop"),
    (re.compile(r"\b(?:documnts|docuemnts|docments|dcouments)\b", flags=re.I), "documents"),
    (re.compile(r"\b(?:picturs|picutres|pictrues)\b", flags=re.I), "pictures"),
    (
        re.compile(
            r"\s+dot\s+(pdf|pptx?|docx?|xlsx?|csv|txt|md|py|ipynb|js|ts|tsx|jsx|html?|css|json|ya?ml|xml|png|jpe?g|webp|mp4|mp3|wav|zip|rar|7z)\b",
            flags=re.I,
        ),
        r".\1",
    ),
)


def normalize_human_input(raw_text: str) -> str:
    """Strip conversational greetings/politeness/fillers, fix minor command typos, and normalize verb synonyms."""
    text = raw_text.strip()
    if not text or text.startswith("/"):
        return text

    # Iteratively strip stacked natural lead-ins ("hey sidekick, can you please just...")
    for _ in range(5):
        changed = False
        for pat in _LEADING_FILLER_PATTERNS:
            updated = pat.sub("", text).strip()
            if updated and updated != text:
                text = updated
                changed = True
        if not changed:
            break

    # Strip polite tails unless text ends with a closing quote (preserve exact quoted args)
    if not text.endswith(('"', "'")):
        for _ in range(2):
            updated = _TRAILING_FILLER_RE.sub("", text).strip()
            if updated and updated != text:
                text = updated
            else:
                break

    for pat, repl in _COMMON_TYPO_FIXES:
        if pat.search(text):
            text = pat.sub(repl, text)

    for pat, repl in _VERB_SYNONYMS:
        if pat.match(text):
            text = pat.sub(repl, text, count=1).strip()
            break

    for pat, repl in _INLINE_VERB_SYNONYMS:
        if pat.search(text):
            text = pat.sub(repl, text)

    return text.strip()


def match_conversational_smalltalk(raw_text: str) -> tuple[str, str] | None:
    """Handle natural greetings, gratitude, and capability questions warmly."""
    cleaned = raw_text.strip().rstrip(".!?").strip().lower()
    if not cleaned:
        return None

    greetings = {
        "hi",
        "hello",
        "hey",
        "hey there",
        "hi there",
        "hello there",
        "hey sidekick",
        "hi sidekick",
        "hello sidekick",
        "yo",
        "sup",
        "good morning",
        "good afternoon",
        "good evening",
        "howdy",
    }
    if cleaned in greetings:
        return (
            "smalltalk_greeting",
            "Hey! I'm Sidekick — ready whenever you need me. Tell me in plain English what you'd like to open, find on your PC, or check in your workspace (for example: `open youtube in brave`, `play blinding lights on spotify`, `find resume`, or `what changed in git?`).",
        )

    thanks = {
        "thanks",
        "thank you",
        "thank you so much",
        "thanks a lot",
        "thx",
        "ty",
        "appreciate it",
        "awesome",
        "nice",
        "cool",
        "great",
        "perfect",
        "got it",
        "okay thanks",
        "ok thanks",
    }
    if cleaned in thanks:
        return (
            "smalltalk_thanks",
            "Anytime! Just tell me what you'd like to do next.",
        )

    if re.match(
        r"^(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|how\s+can\s+you\s+help|"
        r"what\s+are\s+your\s+(?:capabilities|features|limits)|how\s+do\s+you\s+work)\b",
        cleaned,
    ):
        return (
            "smalltalk_capabilities",
            "I'm **Sidekick**, your local-first desktop assistant.\n\n"
            "**What I can do right now:**\n"
            "• **Apps, browser tabs & media:** `open brave`, `open youtube in brave`, `play blinding lights on spotify`, `search python asyncio on chrome`, `in settings, open bluetooth`\n"
            "• **Find & open PC files:** `where is my resume?`, `find plan`, `in vscode, open sidekick`, `in explorer, open downloads`\n"
            "• **Developer workspace & Git:** `what's inside this folder?`, `check my git changes`, `help me organize this project`, `create a python project called demo`\n\n"
            "**What's intentionally off-limits or coming next:**\n"
            "• I won't delete files, run destructive shell commands, or send texts/emails to people behind your back.\n"
            "• Local LLM chat (`Part 2`), screen-reading Code Buddy (`Part 3`), and voice + AFK digests (`Part 4`) plug in next.",
        )

    return None


def match_natural_developer_intent(normalized_text: str) -> tuple[str, str | None] | None:
    """Map conversational human developer phrasings to existing Part 1 intents."""
    lower = normalized_text.lower().rstrip(".!?").strip()
    if not lower:
        return None

    # Natural Git phrasings ("what changed in git", "any uncommitted changes", "did i change anything in git")
    if re.search(
        r"\b(?:what\s+(?:changed|did\s+i\s+(?:change|modify|edit))(?:\s+in\s+(?:git|my\s+repo|this\s+repo))?|"
        r"any\s+uncommitted\s+changes|check\s+(?:my\s+)?git(?:\s+repo|\s+changes|\s+status)?|"
        r"show\s+(?:my\s+)?(?:git\s+)?(?:changes|diff)|draft\s+(?:a\s+)?commit)\b",
        lower,
    ):
        return ("git_summary", None)

    # Natural Workspace Tree phrasings ("what's inside this folder", "what's on D drive", "show me the files here")
    m_drive_tree = re.search(
        r"\b(?:what(?:'s|\s+is)\s+(?:in|inside|on)\s+(?:(?:my|the)\s+)?([A-Za-z])\s+drive|"
        r"(?:show|list)\s+(?:me\s+)?(?:the\s+)?(?:files|folders|contents)\s+(?:in|on)\s+(?:(?:my|the)\s+)?([A-Za-z])\s+drive)\b",
        lower,
    )
    if m_drive_tree:
        drv = (m_drive_tree.group(1) or m_drive_tree.group(2) or "").upper()
        if drv:
            return ("workspace_tree", f"{drv}:\\")

    if re.search(
        r"\b(?:what(?:'s|\s+is)\s+in(?:side)?\s+(?:this\s+|my\s+)?(?:folder|directory|project|workspace)|"
        r"show\s+(?:me\s+)?(?:the\s+)?(?:files|contents)\s+(?:in|here|of)|"
        r"what\s+files\s+(?:are\s+in|do\s+i\s+have\s+in))\b",
        lower,
    ):
        m_folder = re.search(r"\b(?:in|inside|of)\s+(?:the\s+)?(?:folder\s+|project\s+)?([A-Za-z0-9_.\-\\/: ]+)$", normalized_text.strip().rstrip(".!?"), flags=re.I)
        arg = m_folder.group(1).strip() if m_folder else None
        if arg and arg.lower() in {"this folder", "this directory", "this project", "this workspace", "here", "my workspace", "my project"}:
            arg = None
        return ("workspace_tree", arg)

    m_inside_named = re.match(
        r"^(?:show\s+me\s+|check\s+|see\s+)?what(?:'s|\s+is)\s+inside\s+(?:the\s+)?([A-Za-z0-9_.\-\\/: ]+)$",
        normalized_text.strip().rstrip(".!?"),
        flags=re.I,
    )
    if m_inside_named:
        inside_target = m_inside_named.group(1).strip()
        if inside_target.lower() not in {"my screen", "the screen", "screen", "my pc", "my computer"}:
            return ("workspace_tree", inside_target)

    # Natural Structure Advice phrasings ("is my folder structure good", "how do i clean up this project")
    if re.search(
        r"\b(?:is\s+my\s+(?:folder|project)\s+(?:structure|layout)\s+(?:good|clean|okay)|"
        r"how\s+(?:should|can)\s+i\s+(?:structure|organize|clean\s+up)\s+(?:this|my)\s+(?:folder|project|workspace)|"
        r"review\s+(?:my\s+)?(?:folder|project)\s+(?:structure|layout))\b",
        lower,
    ):
        return ("workspace_advise", None)

    # Natural Workspace Switching ("switch to sidekick", "work in sidekick", "change directory to D:\winterintern")
    m_sw = re.match(
        r"^(?:switch\s+(?:folder|project|dir|directory|to)|change\s+(?:dir|directory|folder|workspace)\s+to|"
        r"cd\s+|work\s+(?:in|inside|on)\s+)(.+)$",
        normalized_text.strip().rstrip(".!?"),
        flags=re.I,
    )
    if m_sw:
        target = m_sw.group(1).strip().strip("\"'")
        if target:
            return ("workspace_use", target)

    # Natural Status / Health phrasings ("how much ram are you using", "are you running ok", "how's sidekick doing")
    if re.search(
        r"\b(?:how\s+much\s+(?:ram|memory)\s+(?:are\s+you\s+using|is\s+sidekick\s+using)|"
        r"are\s+you\s+(?:running|working)\s+(?:ok|okay|fine)|how(?:'s|\s+is)\s+sidekick\s+doing|"
        r"check\s+(?:your\s+)?(?:status|health|memory|ram))\b",
        lower,
    ):
        return ("status", None)

    # Natural App Inventory phrasings ("what apps do i have", "which apps are installed")
    if re.search(
        r"\b(?:what|which)\s+apps\s+(?:do\s+i\s+have|are\s+installed|can\s+i\s+open|are\s+on\s+my\s+pc)\b",
        lower,
    ):
        return ("app_list", None)

    return None


def explain_out_of_limits(raw_text: str) -> tuple[str, str]:
    """Generate a clear, honest, human-friendly explanation when a request is outside Sidekick's limits."""
    text = raw_text.strip()
    lower = text.lower()
    norm_lower = normalize_human_input(text).lower()

    # 1. Sending texts / messages / DMs / emails to people
    if re.search(
        r"\b(?:text|dm|message|send\s+(?:a\s+)?(?:text|message|msg|dm|email|mail)|"
        r"email\s+(?:my|to|\w+)|reply\s+to|call\s+\w+\s+on\s+(?:whatsapp|discord|teams|zoom))\b",
        lower,
    ) or (
        any(app in lower for app in ("whatsapp", "discord", "telegram", "slack", "gmail", "email", "instagram"))
        and any(w in lower for w in ("text ", "send ", "message ", "say ", "tell ", "dm ", "reply "))
    ):
        return (
            "limit_messaging",
            "I can't automatically look up contacts or send messages/emails to people right now — "
            "messaging another person is irreversible, and apps like WhatsApp don't safely expose your contact list to local tools.\n\n"
            "What I *can* do is open the app for you so you can review and send it yourself — try `open whatsapp`, `open discord`, or `in gmail, open compose`.",
        )

    # 2. Destructive / high-risk system or Git mutations
    if re.search(
        r"\b(?:delete|remove|erase|wipe|format|uninstall|rm\s+-rf|del\s+|rmdir|"
        r"shut\s*down|shutdown|restart|reboot|log\s*off|kill\s+(?:process|app|\w+)|"
        r"git\s+(?:push|reset|commit|checkout|clean|rebase|merge)|"
        r"run\s+(?:this\s+)?(?:command|cmd|powershell|script|bash))\b",
        lower,
    ):
        return (
            "limit_destructive",
            "I can't delete files, run raw terminal commands, kill processes, shut down your PC, or mutate Git history — "
            "Sidekick is intentionally sandboxed so it never makes destructive or hard-to-undo changes on your machine.\n\n"
            "If you want to inspect first, I can safely check your folder tree (`show files here`) or review your Git diff (`check my git changes`).",
        )

    # 3. Screen reading / visual debugging / live error fixing (Part 3)
    if re.search(
        r"\b(?:look\s+at\s+my\s+screen|see\s+my\s+screen|read\s+my\s+screen|what(?:'s|\s+is)\s+on\s+my\s+screen|"
        r"fix\s+(?:this|my)\s+(?:error|bug|code|issue)|debug\s+(?:this|my)|"
        r"what(?:'s|\s+is)\s+this\s+error|"
        r"why\s+is\s+(?:this|my)\s+(?:code|jupyter(?:\s+notebook)?|notebook|script|cell|program|python|app)\s+(?:failing|crashing|broken|throwing)|"
        r"jupyter(?:\s+notebook)?\s+(?:error|crash|crashing|failing|traceback|bug)|"
        r"check\s+(?:my\s+)?jupyter\s+error|take\s+a\s+screenshot)\b",
        lower,
    ):
        return (
            "limit_vision_part3",
            "I can't see your screen or inspect live code errors just yet — visual error diagnosis and `Snap & Help` "
            "(powered by `Qwen2.5-VL` + `.ipynb` context) are scheduled for **Part 3**.\n\n"
            "Right now I can still help inspect your workspace folders, check `git diff`, find files on your PC, or open projects in VS Code / Antigravity.",
        )

    # 4. System hardware controls (volume, brightness, timers, reminders)
    if re.search(
        r"\b(?:volume|mute|unmute|louder|quieter|brightness|dim\s+screen|"
        r"set\s+(?:a\s+)?(?:timer|alarm)|remind\s+me|turn\s+(?:on|off)\s+(?:wifi|wi-fi|bluetooth|airplane))\b",
        lower,
    ):
        return (
            "limit_system_control",
            "I don't have direct controls for system volume, brightness, hardware toggles, or timers wired up yet.\n\n"
            "I *can* jump straight to the exact Windows Settings page for you — try `in settings, open sound`, `in settings, open display`, `in settings, open bluetooth`, or `in settings, open wifi`.",
        )

    # 5. In-app UI clicking / playback control inside already-open windows
    if re.search(
        r"\b(?:pause(?:\s+(?:the\s+)?(?:music|song|track|spotify|youtube|video|playback|audio|media))?|"
        r"resume\s+(?:the\s+)?(?:music|song|track|spotify|youtube|video|playback|audio|media|playing)|"
        r"skip\s+(?:the\s+)?(?:song|track|ad|video)|next\s+(?:song|track)|previous\s+(?:song|track)|"
        r"close\s+(?:this\s+|that\s+|the\s+)?(?:browser\s+)?(?:tab|window|app)|minimize|maximize|"
        r"scroll\s+(?:up|down)|click\s+(?:on\s+)?(?:the\s+)?\w+)\b",
        lower,
    ):
        return (
            "limit_in_app_ui",
            "I can launch apps, open new browser tabs, and jump straight to songs or searches, "
            "but I can't click buttons, close tabs, or control playback inside already-open windows yet.\n\n"
            "If you want to safely paste text into whatever app you're currently using, type `/paste <your text>` and confirm.",
        )

    # 6. Open-ended AI reasoning / Q&A / writing / coding / math (Part 2 LLM)
    _llm_qa_re = re.compile(
        r"^(?:what\s+(?:is|are|was|were)|who\s+(?:is|are|was)|why\s+(?:is|are|does|do|did)|"
        r"how\s+(?:do|does|did|to|many|much)|when\s+(?:is|was|did)|"
        r"explain|summarize|write\s+(?:a|an|me|some)|generate|translate|solve|calculate|tell\s+me)\b",
        flags=re.I,
    )
    if _llm_qa_re.search(lower) or _llm_qa_re.search(norm_lower) or "?" in text:
        clean_topic = text.rstrip("?!.").strip()
        short_topic = clean_topic if len(clean_topic) <= 55 else clean_topic[:52] + "..."
        return (
            "limit_llm_part2",
            "My AI language model (`Qwen3 4B` / `Qwen2.5-Coder`) isn't connected yet — right now in **Part 1**, "
            "I run purely on fast local rules with zero AI models, so I can't answer open-ended questions, explain concepts, or write code yet (that connects in **Part 2**).\n\n"
            f"If you'd like to look it up right now, just say `in brave, search {short_topic}`!",
        )

    # 7. Friendly catch-all for anything else unrecognized
    preview = text if len(text) <= 60 else text[:57] + "..."
    return (
        "limit_unrecognized",
        f"I'm not quite sure how to handle *\"{preview}\"* yet — that falls outside what I can do in Part 1.\n\n"
        "Right now I work best with everyday PC & workspace tasks like:\n"
        "• **Open apps, tabs & media:** `open youtube in brave`, `play blinding lights on spotify`, `open brave`\n"
        "• **Find files & folders:** `where is plan?`, `in explorer, open downloads`, `in vscode, open sidekick`\n"
        "• **Workspace & Git:** `what changed in git?`, `what's inside this folder?`, `create a python project called demo`",
    )
