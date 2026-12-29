"""Part 4 AFK & Alert Digest Agent: offline urgency scoring, Discord/webhook buffer, and AFK Q&A."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Literal

from core.contracts import (
    AgentEvent,
    AgentManifest,
    AgentResponse,
    ModelRequest,
    NotificationEvent,
    RiskTier,
)
from core.ports import BaseAgent, BaseModelRouter
from security.audit_log import AuditLogger

_SEVERITY_BASE: dict[str, float] = {
    "critical": 0.92,
    "error": 0.80,
    "warning": 0.62,
    "success": 0.52,
    "info": 0.32,
}

_URGENT_KEYWORDS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(?:crash(?:ed)?|fatal|oom|out\s+of\s+memory|traceback|exception|killed)\b", flags=re.I), 0.22),
    (re.compile(r"\b(?:urgent|asap|deadline|immediately|blocker|emergency|failed|failure|error)\b", flags=re.I), 0.16),
    (re.compile(r"\b(?:finished|completed|done|epoch|val_acc|checkpoint|deployed|passed)\b", flags=re.I), 0.10),
    (re.compile(r"@\w+|\bmention(?:ed)?\b|\bdirect\s+message\b|\bdm\b", flags=re.I), 0.14),
)


def score_notification_urgency(
    notif: NotificationEvent,
) -> tuple[float, Literal["low", "medium", "high", "urgent"]]:
    """Compute a deterministic offline urgency score [0.0, 1.0] and priority tier."""
    base = _SEVERITY_BASE.get(notif.severity, 0.35)
    combined = f"{notif.title}\n{notif.body}\n{notif.channel}".strip()

    boost = 0.0
    for pattern, weight in _URGENT_KEYWORDS:
        if pattern.search(combined):
            boost += weight

    if notif.source.lower() == "discord" and notif.metadata.get("is_mention"):
        boost += 0.18
    if notif.source.lower() in {"jupyter", "script", "training"} and notif.severity in {"error", "critical", "success"}:
        boost += 0.08

    score = round(max(0.05, min(1.0, base + boost)), 3)
    if score >= 0.85:
        priority: Literal["low", "medium", "high", "urgent"] = "urgent"
    elif score >= 0.68:
        priority = "high"
    elif score >= 0.45:
        priority = "medium"
    else:
        priority = "low"
    return score, priority


def _format_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m}m" if rem_m else f"{hrs}h"


class AFKDigestAgent(BaseAgent):
    """Buffers Discord and local script alerts, ranks urgency offline, and renders AFK digests & Q&A."""

    def __init__(
        self,
        audit: AuditLogger,
        *,
        store_path: str | Path = "data/notifications.jsonl",
        model_router: BaseModelRouter | None = None,
        default_root: str = "D:\\",
        max_buffer: int = 200,
    ) -> None:
        self._audit = audit
        self._store_path = Path(store_path)
        self._model_router = model_router
        self._default_root = default_root
        self._max_buffer = max(20, max_buffer)
        self._lock = threading.RLock()
        self._items: list[NotificationEvent] = []
        self._loaded = False

    def bind_model_router(self, model_router: BaseModelRouter | None) -> None:
        self._model_router = model_router

    @property
    def store_path(self) -> Path:
        return self._store_path

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="afk_digest",
            name="AFK & Alert Digest Agent",
            description="Buffers Discord messages and long-running script webhooks, ranks urgency offline, and answers AFK follow-up questions.",
            intents=[
                "afk_return",
                "afk_digest",
                "afk_qa",
                "afk_clear",
                "notification_ingest",
            ],
            required_permissions=["local_webhook_127_0_0_1", "idle_time_read"],
            max_risk_tier=RiskTier.TIER_0_READ_ONLY,
        )

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if not self._store_path.is_file():
                return
            loaded: list[NotificationEvent] = []
            try:
                for line in self._store_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    try:
                        loaded.append(NotificationEvent.model_validate_json(line))
                    except Exception:
                        continue
            except OSError:
                loaded = []
            self._items = loaded[-self._max_buffer :]

    def _flush_store(self) -> None:
        try:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [item.model_dump_json() for item in self._items[-self._max_buffer :]]
            self._store_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        except OSError:
            pass

    def ingest_notification(self, payload: NotificationEvent | dict[str, Any]) -> NotificationEvent:
        """Validate, urgency-score offline, persist, and audit an incoming alert."""
        self._ensure_loaded()
        notif = payload if isinstance(payload, NotificationEvent) else NotificationEvent.model_validate(payload)
        score, priority = score_notification_urgency(notif)
        scored = notif.model_copy(update={"urgency_score": score, "priority": priority})

        with self._lock:
            self._items.append(scored)
            if len(self._items) > self._max_buffer:
                del self._items[: len(self._items) - self._max_buffer]
            self._flush_store()

        self._audit.record(
            action_type="notification_ingest",
            target_path=f"{scored.source}:{scored.notification_id}",
            risk_tier=RiskTier.TIER_0_READ_ONLY.value,
            decision="auto_allowed",
            outcome=f"{scored.priority}:{scored.severity}",
            agent_id=self.manifest.agent_id,
            extra={"title": scored.title[:80], "urgency_score": scored.urgency_score},
        )
        return scored

    def list_notifications(self, *, include_acknowledged: bool = False) -> list[NotificationEvent]:
        self._ensure_loaded()
        with self._lock:
            items = list(self._items)
        if not include_acknowledged:
            items = [i for i in items if not i.acknowledged]
        return sorted(items, key=lambda n: (n.urgency_score, n.timestamp), reverse=True)

    def pending_count(self) -> int:
        return len(self.list_notifications(include_acknowledged=False))

    def acknowledge_all(self) -> int:
        self._ensure_loaded()
        changed = 0
        with self._lock:
            for idx, item in enumerate(self._items):
                if not item.acknowledged:
                    self._items[idx] = item.model_copy(update={"acknowledged": True})
                    changed += 1
            if changed:
                self._flush_store()
        return changed

    @staticmethod
    def _to_digest_card_items(items: list[NotificationEvent]) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for n in items[:8]:
            ts = str(n.timestamp)[11:19] if len(str(n.timestamp)) >= 19 else ""
            src = f"{n.source}/{n.channel}" if n.channel else n.source
            summary_bits = [b for b in (n.title.strip(), n.body.strip()) if b]
            summary = " — ".join(summary_bits) if summary_bits else "(no details)"
            if n.sender:
                summary = f"{n.sender}: {summary}"
            cards.append(
                {
                    "notification_id": n.notification_id,
                    "source": src,
                    "priority": n.priority,
                    "urgency": n.priority,
                    "severity": n.severity,
                    "urgency_score": n.urgency_score,
                    "summary": summary[:220],
                    "timestamp": ts,
                    "image_path": n.image_path,
                }
            )
        return cards

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        intent = str(ctx.get("intent") or "afk_digest")
        active_ws = str(ctx.get("target_path") or event.workspace_path or self._default_root)

        if intent == "notification_ingest":
            raw_notif = ctx.get("notification")
            if not isinstance(raw_notif, (dict, NotificationEvent)):
                return AgentResponse(
                    message="Usage: `/notify [info|success|warning|error] <title> | <body>`",
                    agent_id=self.manifest.agent_id,
                    trace=["AFKDigestAgent: Missing notification payload"],
                    ok=False,
                )
            scored = self.ingest_notification(raw_notif)
            pending = self.pending_count()
            return AgentResponse(
                message=(
                    f"Buffered **{scored.priority.upper()}** alert `{scored.notification_id}` "
                    f"(`{scored.source}` · `{scored.severity}` · score `{scored.urgency_score}`): "
                    f"**{scored.title or scored.body[:60]}**.\n"
                    f"Pending unread notifications: `{pending}`. Run `/digest` anytime to review."
                ),
                agent_id=self.manifest.agent_id,
                trace=[f"AFKDigestAgent: Buffered {scored.source} alert ({scored.priority})"],
                ok=True,
                metadata={
                    "notification": scored.model_dump(),
                    "unread_notifications": pending,
                },
            )

        if intent == "afk_clear":
            cleared = self.acknowledge_all()
            return AgentResponse(
                message=(
                    f"Marked `{cleared}` notification(s) as read. Your AFK inbox is now clear."
                    if cleared
                    else "You already have no unread notifications."
                ),
                agent_id=self.manifest.agent_id,
                trace=[f"AFKDigestAgent: Acknowledged {cleared} alert(s)"],
                ok=True,
                metadata={"cleared_count": cleared, "unread_notifications": 0},
            )

        if intent == "afk_qa":
            return self._handle_qa(event, str(ctx.get("query") or event.text), active_ws)

        # afk_return or afk_digest
        away_sec = float(event.metadata.get("away_seconds") or ctx.get("away_seconds") or 0.0)
        return self._handle_digest(event, active_ws, away_seconds=away_sec, is_return=(intent == "afk_return"))

    def _handle_digest(
        self,
        event: AgentEvent,
        active_ws: str,
        *,
        away_seconds: float,
        is_return: bool,
    ) -> AgentResponse:
        pending = self.list_notifications(include_acknowledged=False)
        if not pending:
            header = (
                f"Welcome back (away `{_format_duration(away_seconds)}`). No missed alerts while you were away."
                if is_return and away_seconds > 0
                else "No unread notifications in your AFK digest right now.\n"
                "Scripts can push alerts to `POST http://127.0.0.1:8765/api/notifications` or test with `/notify error Build failed | CUDA OOM`."
            )
            return AgentResponse(
                message=header,
                agent_id=self.manifest.agent_id,
                trace=["AFKDigestAgent: 0 unread notifications"],
                ok=True,
                metadata={"unread_notifications": 0, "away_seconds": away_seconds},
            )

        digest_cards = self._to_digest_card_items(pending)
        urgent_n = sum(1 for p in pending if p.priority in {"urgent", "high"})

        model_used = "local-rules"
        is_local = True
        routing_reason = "offline_urgency_rank"
        redactions = 0
        summary_lead = ""

        if self._model_router is not None:
            compact_lines = "\n".join(
                f"- [{c['priority'].upper()}] ({c['source']}) {c['summary']}" for c in digest_cards[:6]
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=(
                        f"Summarize these {len(pending)} missed desktop/coding notifications in 2 crisp bullet points, "
                        f"highlighting urgent failures or completed jobs first:\n\n{compact_lines}"
                    ),
                    folder_path=active_ws,
                    mode=event.mode,
                    system_hint="You are Sidekick's AFK Digest Agent. Be concise, direct, and factual.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                summary_lead = m_resp.text.strip()
                model_used = m_resp.model_used
                is_local = m_resp.is_local
                routing_reason = m_resp.routing_reason
                redactions = m_resp.redactions_applied

        away_prefix = f" (away `{_format_duration(away_seconds)}`)" if away_seconds > 0 else ""
        lines = [
            f"**While You Were Away{away_prefix} — {len(pending)} notification(s) ({urgent_n} high/urgent):**"
        ]
        if summary_lead:
            lines.append(summary_lead)
        else:
            for item in digest_cards[:5]:
                lines.append(f"• `[{item['priority'].upper()}]` **{item['source']}** — {item['summary']}")
        lines.append("\nAsk follow-up questions like `did any script fail?` or run `/digest clear` to mark read.")

        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[
                f"AFKDigestAgent: Ranked {len(pending)} notification(s) offline",
                f"ModelRouter (digest): {model_used} ({routing_reason})",
            ],
            digest_items=digest_cards,
            model_used=model_used,
            is_local=is_local,
            routing_reason=routing_reason,
            redactions_applied=redactions,
            ok=True,
            metadata={
                "unread_notifications": len(pending),
                "high_priority_count": urgent_n,
                "away_seconds": away_seconds,
            },
        )

    def _handle_qa(self, event: AgentEvent, query: str, active_ws: str) -> AgentResponse:
        all_items = self.list_notifications(include_acknowledged=True)
        pending = [i for i in all_items if not i.acknowledged]
        pool = pending if pending else all_items[:15]

        if not pool:
            return AgentResponse(
                message="There are no recorded notifications yet to answer questions about.",
                agent_id=self.manifest.agent_id,
                trace=["AFKDigestAgent: Q&A on empty buffer"],
                ok=True,
                metadata={"unread_notifications": 0},
            )

        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))

        def _rel(n: NotificationEvent) -> float:
            blob = f"{n.source} {n.channel} {n.sender} {n.severity} {n.priority} {n.title} {n.body}".lower()
            overlap = sum(1 for tok in q_tokens if len(tok) >= 3 and tok in blob)
            return overlap * 0.35 + n.urgency_score

        ranked = sorted(pool, key=_rel, reverse=True)[:6]
        cards = self._to_digest_card_items(ranked)

        model_used = "local-rules"
        is_local = True
        routing_reason = "offline_digest_qa"
        redactions = 0

        if self._model_router is not None:
            ctx_blob = "\n".join(
                f"- [{n.priority.upper()} | {n.severity} | {n.source}/{n.channel or '-'} | {n.timestamp[:19]}] "
                f"{n.sender + ': ' if n.sender else ''}{n.title} — {n.body}"
                for n in ranked
            )
            m_resp = self._model_router.infer(
                ModelRequest(
                    task_type="digest",
                    prompt=(
                        f"Answer the user's question concisely using ONLY these buffered Sidekick notifications:\n\n"
                        f"{ctx_blob}\n\nQuestion: {query}"
                    ),
                    folder_path=active_ws,
                    mode=event.mode,
                    system_hint="You are Sidekick's AFK Digest Agent. Cite exact sources/titles clearly.",
                )
            )
            if m_resp.model_used != "unavailable" and m_resp.text.strip():
                return AgentResponse(
                    message=m_resp.text.strip(),
                    agent_id=self.manifest.agent_id,
                    trace=[
                        f"AFKDigestAgent: Matched {len(ranked)} notification(s)",
                        f"ModelRouter (digest): {m_resp.model_used} ({m_resp.routing_reason})",
                    ],
                    digest_items=cards[:4],
                    model_used=m_resp.model_used,
                    is_local=m_resp.is_local,
                    routing_reason=m_resp.routing_reason,
                    redactions_applied=m_resp.redactions_applied,
                    ok=True,
                    metadata={"unread_notifications": len(pending)},
                )

        # Deterministic offline answer when ModelRouter is unavailable
        lines = [f"**Matching Notifications ({len(ranked)}):**"]
        for c in cards[:4]:
            lines.append(f"• `[{c['priority'].upper()}]` **{c['source']}** — {c['summary']}")
        return AgentResponse(
            message="\n".join(lines),
            agent_id=self.manifest.agent_id,
            trace=[f"AFKDigestAgent: Offline Q&A matched {len(ranked)} notification(s)"],
            digest_items=cards[:4],
            ok=True,
            metadata={"unread_notifications": len(pending)},
        )
