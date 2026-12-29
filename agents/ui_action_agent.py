"""Supervised UI text-insertion agent (HWND focus restore + Clipboard + Ctrl+V, never auto-Enter)."""

from __future__ import annotations

import ctypes
import sys
import time
from typing import Any

import pyperclip
from pynput.keyboard import Controller, Key

from core.contracts import (
    ActionProposal,
    AgentEvent,
    AgentManifest,
    AgentResponse,
    RiskTier,
)
from core.ports import BaseAgent
from security.audit_log import AuditLogger
from security.policy_engine import PolicyEngine

SW_RESTORE = 9


class UIActionAgent(BaseAgent):
    """Prepares and executes 1-click confirmed text insertion into the target app."""

    def __init__(self, policy: PolicyEngine, audit: AuditLogger) -> None:
        self._policy = policy
        self._audit = audit

    @property
    def manifest(self) -> AgentManifest:
        return AgentManifest(
            agent_id="ui_action",
            name="Supervised UI Action Agent",
            description="Pastes user-approved text into the target application window without submitting.",
            intents=["ui_insert_text"],
            required_permissions=["clipboard_paste_confirm"],
            max_risk_tier=RiskTier.TIER_1_CONFIRM_REQUIRED,
        )

    @staticmethod
    def _coerce_hwnd(raw_hwnd: Any) -> int | None:
        if isinstance(raw_hwnd, bool) or raw_hwnd is None:
            return None
        try:
            hwnd = int(raw_hwnd)
        except (TypeError, ValueError):
            return None
        return hwnd if hwnd > 0 else None

    @staticmethod
    def _restore_window_focus(hwnd: int) -> bool:
        """Restore foreground focus to a captured Windows HWND via user32."""
        if sys.platform != "win32" or not hasattr(ctypes, "windll"):
            return False
        try:
            user32 = ctypes.windll.user32
            if not user32.IsWindow(hwnd):
                return False
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            if user32.SetForegroundWindow(hwnd):
                return True

            # Fallback via AttachThreadInput if Windows foreground lock resists switch
            kernel32 = ctypes.windll.kernel32
            fg_hwnd = user32.GetForegroundWindow()
            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
            target_tid = user32.GetWindowThreadProcessId(hwnd, None)

            attached_fg = False
            attached_target = False
            try:
                if fg_tid and fg_tid != cur_tid:
                    attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
                if target_tid and target_tid != cur_tid:
                    attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))
                user32.BringWindowToTop(hwnd)
                ok = bool(user32.SetForegroundWindow(hwnd))
                return ok
            finally:
                if attached_target:
                    user32.AttachThreadInput(cur_tid, target_tid, False)
                if attached_fg:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
        except Exception:
            return False

    def execute(self, event: AgentEvent, context: dict[str, Any] | None = None) -> AgentResponse:
        """Build a Tier 1 ActionProposal previewing text to paste and preserving target_hwnd."""
        ctx = context or {}
        text_to_paste = (ctx.get("text") or event.text or "").strip()
        if not text_to_paste:
            return AgentResponse(
                message="Provide text to paste, e.g. `/paste Explain this error`.",
                agent_id=self.manifest.agent_id,
                trace=["UIActionAgent", "No text provided"],
                ok=False,
            )

        target_hwnd = self._coerce_hwnd(
            ctx.get("target_hwnd")
            or event.target_hwnd
            or event.metadata.get("target_hwnd")
        )

        decision = self._policy.evaluate_action("insert_text", "focused_window")
        preview = text_to_paste[:80] + ("..." if len(text_to_paste) > 80 else "")
        hwnd_note = f" [HWND {target_hwnd}]" if target_hwnd else ""
        proposal = ActionProposal(
            kind="insert_text",
            risk_tier=decision.tier,
            target_path="focused_window",
            summary=f"Paste into target app{hwnd_note} (no Enter): \"{preview}\"",
            payload={"text": text_to_paste, "target_hwnd": target_hwnd},
        )
        return AgentResponse(
            message=(
                "Ready to paste into the captured target window. Click **Confirm** to insert (Enter will NOT be pressed)."
                if target_hwnd
                else "Focus the target input box (e.g. Antigravity), then click **Confirm** to paste."
            ),
            agent_id=self.manifest.agent_id,
            trace=[
                "PolicyEngine: Tier 1 Confirmation Required",
                f"UIActionAgent: Staged paste proposal ({proposal.action_id})"
                + (f" -> HWND {target_hwnd}" if target_hwnd else ""),
            ],
            proposal=proposal,
        )

    def execute_confirmed(self, proposal: ActionProposal) -> AgentResponse:
        """Restore target_hwnd focus, copy text, send Ctrl+V (never Enter), and restore prior text clipboard."""
        text = proposal.payload.get("text", "")
        if not text:
            return AgentResponse(
                message="Nothing to paste.",
                agent_id=self.manifest.agent_id,
                trace=["UIActionAgent", "Empty paste payload"],
                ok=False,
            )

        target_hwnd = self._coerce_hwnd(proposal.payload.get("target_hwnd"))
        prior_clipboard = ""
        try:
            raw_prior = pyperclip.paste()
            if isinstance(raw_prior, str) and raw_prior:
                prior_clipboard = raw_prior
        except Exception:
            prior_clipboard = ""

        focus_restored = False
        try:
            pyperclip.copy(text)
            if target_hwnd is not None:
                focus_restored = self._restore_window_focus(target_hwnd)
                time.sleep(0.15)
            else:
                time.sleep(0.25)

            kb = Controller()
            with kb.pressed(Key.ctrl):
                kb.press("v")
                kb.release("v")
            # Allow Electron/Qt/Win32 target apps to read clipboard before restoring previous text
            time.sleep(0.22)

            self._audit.record(
                action_type="insert_text",
                target_path="focused_window",
                risk_tier=proposal.risk_tier.value,
                decision="approved",
                outcome=f"pasted_{len(text)}_chars",
                agent_id=self.manifest.agent_id,
                extra={"target_hwnd": target_hwnd, "focus_restored": focus_restored},
            )
            focus_msg = f" (restored HWND {target_hwnd})" if focus_restored else ""
            return AgentResponse(
                message=f"Pasted text into the target window{focus_msg} (Enter was not pressed).",
                agent_id=self.manifest.agent_id,
                trace=[
                    "Supervisor: Approved",
                    f"UIActionAgent: Pasted via Ctrl+V{focus_msg}",
                ],
            )
        except Exception as exc:
            self._audit.record(
                action_type="insert_text",
                target_path="focused_window",
                risk_tier=proposal.risk_tier.value,
                decision="approved",
                outcome=f"paste_failed:{exc}",
                agent_id=self.manifest.agent_id,
                extra={"target_hwnd": target_hwnd, "focus_restored": focus_restored},
            )
            return AgentResponse(
                message=f"Paste failed: {exc}",
                agent_id=self.manifest.agent_id,
                trace=["UIActionAgent", f"Error: {exc}"],
                ok=False,
            )
        finally:
            # Never overwrite non-text (e.g. image/file) clipboards with an empty string
            if prior_clipboard:
                try:
                    pyperclip.copy(prior_clipboard)
                except Exception:
                    pass
