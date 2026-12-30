"""Raycast-inspired dark graphite Qt6 action, prompt-copy, and AFK digest cards."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import html as _html
import re as _re

import pyperclip
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.contracts import ActionProposal
from ui.icons import get_icon, render_pixmap


def _mono_family() -> str:
    fams = set(QFontDatabase.families())
    for name in ("Cascadia Mono", "Cascadia Code", "Consolas", "Courier New"):
        if name in fams:
            return f"font-family: '{name}'; "
    return ""


def _ui_font_rule() -> str:
    fams = set(QFontDatabase.families())
    for name in ("Inter", "Segoe UI Variable", "Segoe UI"):
        if name in fams:
            return f"font-family: '{name}'; "
    return ""


class ActionConfirmationCard(QFrame):
    """Tier 1 human-in-the-loop confirmation card (Confirm / Cancel)."""

    decided = Signal(str, bool)

    def __init__(self, proposal: ActionProposal, parent=None) -> None:
        super().__init__(parent)
        self._action_id = proposal.action_id
        self.setObjectName("ActionCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #ActionCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #4C7DFF;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(7)
        shield_ico = QLabel()
        shield_ico.setFixedSize(14, 14)
        shield_ico.setPixmap(render_pixmap("shield-check", color="#4C7DFF", size=14))
        header_row.addWidget(shield_ico)

        header = QLabel(f"CONFIRM ACTION · {proposal.kind.upper()}")
        header.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px;"
        )
        header_row.addWidget(header)
        header_row.addStretch()

        tier_badge = QLabel("TIER 1 · HITL")
        tier_badge.setStyleSheet(
            "background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 9px; padding: 2px 8px; font-size: 9.5px; font-weight: 600;"
        )
        header_row.addWidget(tier_badge)
        layout.addLayout(header_row)

        summary = QLabel(proposal.summary)
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary.setStyleSheet("font-size: 13px; color: #F3F3F3;")
        layout.addWidget(summary)

        target_parts = [f"Target: {proposal.target_path}"]
        if proposal.app_target:
            target_parts.append(f"App: {proposal.app_target}")
        target_lbl = QLabel(" · ".join(target_parts))
        target_lbl.setWordWrap(True)
        target_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        target_lbl.setStyleSheet(
            f"{mono_font}font-size: 10.5px; color: #A1A1AA; "
            "background: #101112; border: 1px solid #2A2B30; border-radius: 8px; padding: 6px 9px;"
        )
        layout.addWidget(target_lbl)

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        ask_lbl = QLabel("Do you really want to allow this? Say 'Yes, allow' or 'No, don't allow' — or click below:")
        ask_lbl.setWordWrap(True)
        ask_lbl.setStyleSheet("font-size: 11px; color: #FDE68A; font-weight: 500;")
        layout.addWidget(ask_lbl)

        self._confirm_btn = QPushButton("Allow")
        self._confirm_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._confirm_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #16A34A; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 6px 16px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #15803D; }"
            "QPushButton:pressed { background: #166534; }"
            "QPushButton:disabled { background: #292A2D; color: #777982; }"
        )
        self._confirm_btn.clicked.connect(lambda: self._resolve(True))

        self._cancel_btn = QPushButton("Don't Allow")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #2A191D; color: #FCA5A5; border: 1px solid #7F1D1D; "
            "border-radius: 8px; padding: 6px 13px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #3B1E24; color: #FFFFFF; border-color: #F87171; }"
            "QPushButton:disabled { background: #151618; color: #777982; border-color: #26272B; }"
        )
        self._cancel_btn.clicked.connect(lambda: self._resolve(False))

        btn_row.addWidget(self._confirm_btn)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._status = QLabel("")
        self._status.setVisible(False)
        self._status.setStyleSheet("font-size: 11px; color: #A1A1AA;")
        layout.addWidget(self._status)

    def set_resolved(self, approved: bool) -> None:
        """Visually mark this card resolved when confirmed/denied via voice or keyboard."""
        self._confirm_btn.setEnabled(False)
        self._cancel_btn.setEnabled(False)
        self._status.setText("Allowed — executed." if approved else "Not allowed — cancelled.")
        self._status.setVisible(True)

    def _resolve(self, approved: bool) -> None:
        self._confirm_btn.setEnabled(False)
        self._cancel_btn.setEnabled(False)
        self._status.setText("Allowed — executing..." if approved else "Not allowed — cancelled.")
        self._status.setVisible(True)
        self.decided.emit(self._action_id, approved)


class PromptCopyCard(QFrame):
    """Card presenting a generated Antigravity prompt with Copy, Stage Paste, and optional Save-to-KB actions."""

    insert_requested = Signal(str)
    save_to_kb_requested = Signal(dict)

    def __init__(
        self,
        prompt_text: str,
        title: str = "PROMPT FOR ANTIGRAVITY",
        kb_candidate: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._prompt_text = prompt_text
        self._kb_candidate = dict(kb_candidate) if isinstance(kb_candidate, dict) else None
        self.setObjectName("PromptCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #PromptCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(7)
        spark_ico = QLabel()
        spark_ico.setFixedSize(14, 14)
        spark_ico.setPixmap(render_pixmap("sparkles", color="#4C7DFF", size=14))
        hdr_row.addWidget(spark_ico)

        header = QLabel(title)
        header.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px;"
        )
        hdr_row.addWidget(header)
        hdr_row.addStretch()
        layout.addLayout(hdr_row)

        body = QLabel(prompt_text)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(
            f"{mono_font}font-size: 11px; color: #E4E4E7; "
            "background: #101112; border: 1px solid #2A2B30; border-radius: 8px; padding: 8px 10px;"
        )
        layout.addWidget(body)

        row = QHBoxLayout()
        row.setSpacing(6)
        copy_btn = QPushButton("Copy Prompt")
        copy_btn.setIcon(get_icon("copy", color="#FFFFFF", size=13))
        copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        copy_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        copy_btn.clicked.connect(self._copy_text)

        paste_btn = QPushButton("Stage Paste")
        paste_btn.setIcon(get_icon("clipboard", color="#A1A1AA", size=13))
        paste_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        paste_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 8px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; }"
        )
        paste_btn.clicked.connect(lambda: self.insert_requested.emit(self._prompt_text))

        self._copied_label = QLabel("")
        self._copied_label.setStyleSheet("font-size: 11px; color: #A1A1AA;")

        row.addWidget(copy_btn)
        row.addWidget(paste_btn)

        self._save_kb_btn: QPushButton | None = None
        if self._kb_candidate is not None:
            save_kb_btn = QPushButton("Mark Solved → Save to KB")
            save_kb_btn.setIcon(get_icon("sparkles", color="#4C7DFF", size=13))
            save_kb_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            save_kb_btn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #F3F3F3; border: 1px solid #303135; "
                "border-radius: 8px; padding: 5px 9px; font-size: 11px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                "QPushButton:disabled { background: #151618; color: #777982; border-color: #26272B; }"
            )
            save_kb_btn.clicked.connect(self._on_save_kb)
            row.addWidget(save_kb_btn)
            self._save_kb_btn = save_kb_btn

        row.addWidget(self._copied_label)
        row.addStretch()
        layout.addLayout(row)

    def _on_save_kb(self) -> None:
        if self._kb_candidate is None:
            return
        if self._save_kb_btn is not None:
            self._save_kb_btn.setEnabled(False)
            self._save_kb_btn.setText("Saved to KB")
        self.save_to_kb_requested.emit(self._kb_candidate)

    def _copy_text(self) -> None:
        try:
            pyperclip.copy(self._prompt_text)
            self._copied_label.setStyleSheet("font-size: 11px; color: #F3F3F3;")
            self._copied_label.setText("Copied")
        except Exception:
            self._copied_label.setStyleSheet("font-size: 11px; color: #F87171;")
            self._copied_label.setText("Copy failed")


class DigestCard(QFrame):
    """Reusable AFK summary card reserved for Part 4 notification digests."""

    def __init__(self, items: list[dict[str, Any]], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DigestCard")
        ui_font = _ui_font_rule()
        self.setStyleSheet(
            f"""
            #DigestCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(7)

        header_row = QHBoxLayout()
        header_row.setSpacing(7)
        bell_ico = QLabel()
        bell_ico.setFixedSize(14, 14)
        bell_ico.setPixmap(render_pixmap("bell", color="#4C7DFF", size=14))
        header_row.addWidget(bell_ico)

        title = QLabel("WHILE YOU WERE AWAY")
        title.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px;"
        )
        header_row.addWidget(title)
        header_row.addStretch()

        count_badge = QLabel(str(len(items)))
        count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        count_badge.setStyleSheet(
            "background: #4C7DFF; color: #FFFFFF; border-radius: 9px; "
            "padding: 1px 7px; font-size: 10px; font-weight: 700; min-width: 18px;"
        )
        header_row.addWidget(count_badge)
        layout.addLayout(header_row)

        if not items:
            empty = QLabel("No missed notifications.")
            empty.setStyleSheet("font-size: 12px; color: #777982;")
            layout.addWidget(empty)
            return

        for item in items[:6]:
            source = str(item.get("source", "alert"))
            summary = str(item.get("summary", ""))
            priority = str(item.get("priority") or item.get("urgency") or "").upper()
            ts = str(item.get("timestamp", ""))
            prefix = f"[{source}]"
            if priority:
                prefix = f"[{source} · {priority}]"
            if ts:
                prefix = f"{ts} {prefix}"
            lbl = QLabel(f"• {prefix} {summary}")
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setStyleSheet("font-size: 12.5px; color: #A1A1AA;")
            layout.addWidget(lbl)


class VisualSnipCard(QFrame):
    """Part 3 card for captured clipboard snips offering 1-click Explain This & Save to Visual KB."""

    explain_requested = Signal(str)
    save_requested = Signal(dict)

    def __init__(self, snip_info: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._snip_info = dict(snip_info)
        self._image_path = str(snip_info.get("image_path") or "")
        self.setObjectName("VisualSnipCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #VisualSnipCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #4C7DFF;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(7)
        cam_ico = QLabel()
        cam_ico.setFixedSize(14, 14)
        cam_ico.setPixmap(render_pixmap("camera", color="#4C7DFF", size=14))
        hdr.addWidget(cam_ico)

        title = QLabel("VISUAL CLIPBOARD SNIP")
        title.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px;"
        )
        hdr.addWidget(title)
        hdr.addStretch()

        w = int(snip_info.get("width") or 0)
        h = int(snip_info.get("height") or 0)
        if w and h:
            dims = QLabel(f"{w}×{h}")
            dims.setStyleSheet(
                f"{mono_font}background: #1C1D20; color: #777982; border: 1px solid #303135; "
                "border-radius: 8px; padding: 1px 7px; font-size: 9.5px;"
            )
            hdr.addWidget(dims)
        layout.addLayout(hdr)

        if self._image_path and Path(self._image_path).is_file():
            pix = QPixmap(self._image_path)
            if not pix.isNull():
                thumb = QLabel()
                thumb.setPixmap(
                    pix.scaled(260, 120, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                thumb.setStyleSheet("background: #101112; border: 1px solid #2A2B30; border-radius: 8px; padding: 4px;")
                layout.addWidget(thumb)

        ocr_preview = str(snip_info.get("ocr_text") or "").strip()
        if ocr_preview:
            ocr_lbl = QLabel(ocr_preview[:180] + ("..." if len(ocr_preview) > 180 else ""))
            ocr_lbl.setWordWrap(True)
            ocr_lbl.setStyleSheet(f"{mono_font}font-size: 10.5px; color: #A1A1AA;")
            layout.addWidget(ocr_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._explain_btn = QPushButton("Explain This")
        self._explain_btn.setIcon(get_icon("sparkles", color="#FFFFFF", size=14))
        self._explain_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._explain_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 6px 13px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._explain_btn.clicked.connect(lambda: self.explain_requested.emit(self._image_path))

        self._save_btn = QPushButton("Save to Visual KB")
        self._save_btn.setIcon(get_icon("layers", color="#A1A1AA", size=14))
        self._save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
            "QPushButton:disabled { background: #151618; color: #777982; }"
        )
        self._save_btn.clicked.connect(self._on_save)

        btn_row.addWidget(self._explain_btn)
        btn_row.addWidget(self._save_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    def _on_save(self) -> None:
        self._save_btn.setEnabled(False)
        self._save_btn.setText("Saved to KB")
        cand = self._snip_info.get("candidate") or {"image_path": self._image_path, "kind": "clipboard_snip"}
        self.save_requested.emit(dict(cand))


class GmailEmailListCard(QFrame):
    """Read-only Gmail message list card showing Sender, Subject, Date, and Read/Summarize actions."""

    read_requested = Signal(str)
    summarize_requested = Signal(str)
    summarize_all_requested = Signal()

    def __init__(
        self,
        messages: list[dict[str, Any]],
        *,
        query: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._messages = list(messages)
        self.setObjectName("GmailListCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #GmailListCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #4C7DFF;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(7)
        mail_ico = QLabel()
        mail_ico.setFixedSize(14, 14)
        mail_ico.setPixmap(render_pixmap("mail", color="#4C7DFF", size=14))
        hdr.addWidget(mail_ico)

        title_txt = f"GMAIL SEARCH · {query.upper()[:24]}" if query else "GMAIL INBOX (READ-ONLY)"
        title = QLabel(title_txt)
        title.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px;"
        )
        hdr.addWidget(title)
        hdr.addStretch()

        badge = QLabel(str(len(self._messages)))
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(
            "background: #4C7DFF; color: #FFFFFF; border-radius: 9px; "
            "padding: 1px 7px; font-size: 10px; font-weight: 700; min-width: 18px;"
        )
        hdr.addWidget(badge)
        layout.addLayout(hdr)

        if not self._messages:
            empty = QLabel("No matching emails.")
            empty.setStyleSheet("font-size: 12px; color: #777982;")
            layout.addWidget(empty)
            return

        for em in self._messages[:6]:
            msg_id = str(em.get("message_id") or "")
            sender = str(em.get("sender") or "(Unknown sender)")
            subject = str(em.get("subject") or "(No subject)")
            date_str = str(em.get("date") or "")
            snippet = str(em.get("snippet") or "").strip()

            row_card = QFrame()
            row_card.setObjectName("GmailRowCard")
            row_card.setStyleSheet(
                "#GmailRowCard { background: #101112; border: 1px solid #26272B; border-radius: 8px; }"
                "#GmailRowCard QLabel { border: none; background: transparent; }"
            )
            rbox = QVBoxLayout(row_card)
            rbox.setContentsMargins(10, 8, 10, 8)
            rbox.setSpacing(4)

            subj_lbl = QLabel(subject)
            subj_lbl.setWordWrap(True)
            subj_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            subj_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #F3F3F3;")
            rbox.addWidget(subj_lbl)

            meta_lbl = QLabel(f"{sender}  ·  {date_str}" if date_str else sender)
            meta_lbl.setWordWrap(True)
            meta_lbl.setStyleSheet(f"{mono_font}font-size: 10px; color: #A1A1AA;")
            rbox.addWidget(meta_lbl)

            if snippet:
                snip_lbl = QLabel(snippet[:140] + ("..." if len(snippet) > 140 else ""))
                snip_lbl.setWordWrap(True)
                snip_lbl.setStyleSheet("font-size: 11px; color: #777982;")
                rbox.addWidget(snip_lbl)

            act_row = QHBoxLayout()
            act_row.setSpacing(6)
            read_btn = QPushButton("Read")
            read_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            read_btn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #F3F3F3; border: 1px solid #303135; "
                "border-radius: 6px; padding: 3px 9px; font-size: 10.5px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
            )
            read_btn.clicked.connect(lambda _c=False, mid=msg_id: self.read_requested.emit(mid))

            sum_btn = QPushButton("Summarize")
            sum_btn.setIcon(get_icon("sparkles", color="#4C7DFF", size=12))
            sum_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            sum_btn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                "border-radius: 6px; padding: 3px 9px; font-size: 10.5px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
            )
            sum_btn.clicked.connect(lambda _c=False, mid=msg_id: self.summarize_requested.emit(mid))

            act_row.addWidget(read_btn)
            act_row.addWidget(sum_btn)
            act_row.addStretch()
            rbox.addLayout(act_row)
            layout.addWidget(row_card)

        sum_all_btn = QPushButton("Summarize Shown Emails with AI")
        sum_all_btn.setIcon(get_icon("sparkles", color="#FFFFFF", size=13))
        sum_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sum_all_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 6px 12px; font-size: 11.5px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        sum_all_btn.clicked.connect(self.summarize_all_requested.emit)
        layout.addWidget(sum_all_btn)


class GmailEmailDetailCard(QFrame):
    """Read-only Gmail full message viewer with 1-click AI Summarizer button."""

    summarize_requested = Signal(str)

    def __init__(self, detail: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._message_id = str(detail.get("message_id") or "")
        self.setObjectName("GmailDetailCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #GmailDetailCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-radius: 12px;
            }}
            QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setSpacing(7)
        mail_ico = QLabel()
        mail_ico.setFixedSize(14, 14)
        mail_ico.setPixmap(render_pixmap("mail", color="#4C7DFF", size=14))
        hdr.addWidget(mail_ico)

        title = QLabel("GMAIL MESSAGE (READ-ONLY)")
        title.setStyleSheet(
            "color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px;"
        )
        hdr.addWidget(title)
        hdr.addStretch()

        self._sum_btn = QPushButton("Summarize with AI")
        self._sum_btn.setIcon(get_icon("sparkles", color="#FFFFFF", size=13))
        self._sum_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sum_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._sum_btn.clicked.connect(lambda: self.summarize_requested.emit(self._message_id))
        hdr.addWidget(self._sum_btn)
        layout.addLayout(hdr)

        subj = QLabel(str(detail.get("subject") or "(No subject)"))
        subj.setWordWrap(True)
        subj.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        subj.setStyleSheet("font-size: 13px; font-weight: 600; color: #F3F3F3;")
        layout.addWidget(subj)

        meta = QLabel(
            f"From: {detail.get('sender', '(Unknown)')}\n"
            + (f"To: {detail['to']}\n" if detail.get("to") else "")
            + f"Date: {detail.get('date', '')}"
        )
        meta.setWordWrap(True)
        meta.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        meta.setStyleSheet(f"{mono_font}font-size: 10px; color: #A1A1AA;")
        layout.addWidget(meta)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(220)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(
            "QScrollArea { background: #101112; border: 1px solid #2A2B30; border-radius: 8px; }"
        )
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        ib = QVBoxLayout(inner)
        ib.setContentsMargins(10, 8, 10, 8)
        body_lbl = QLabel(str(detail.get("body_text") or detail.get("snippet") or "(Empty message)"))
        body_lbl.setWordWrap(True)
        body_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body_lbl.setStyleSheet("font-size: 11.5px; color: #E4E4E7;")
        ib.addWidget(body_lbl)
        ib.addStretch()
        scroll.setWidget(inner)
        layout.addWidget(scroll)


class GitHubDashboardCard(QFrame):
    """Interactive tabbed GitHub Dashboard (Repositories, Issues, Pull Requests) for the sidebar."""

    command_requested = Signal(str)

    def __init__(self, snapshot: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._snapshot = dict(snapshot)
        self._active_repo = str(snapshot.get("active_repo") or "")
        self.setObjectName("GitHubDashboardCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #GitHubDashboardCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #4C7DFF;
                border-radius: 12px;
            }}
            #GitHubDashboardCard QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(8)

        status = snapshot.get("status") or {}
        acct = str(status.get("account") or "Not signed in")
        repos = list(snapshot.get("repos") or [])
        issues = list(snapshot.get("issues") or [])
        prs = list(snapshot.get("prs") or [])

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(7)
        gh_ico = QLabel()
        gh_ico.setFixedSize(14, 14)
        gh_ico.setPixmap(render_pixmap("github", color="#4C7DFF", size=14))
        hdr.addWidget(gh_ico)

        title = QLabel(f"GITHUB DASHBOARD · {acct}")
        title.setStyleSheet("color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px;")
        hdr.addWidget(title)
        hdr.addStretch()

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 6px; padding: 2px 8px; font-size: 10px; font-weight: 600; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        refresh_btn.clicked.connect(
            lambda: self.command_requested.emit(
                f"/gh dashboard {self._active_repo}".strip()
            )
        )
        hdr.addWidget(refresh_btn)
        layout.addLayout(hdr)

        # Repo Selector Row
        if repos:
            repo_row = QHBoxLayout()
            repo_row.setSpacing(6)
            sel_lbl = QLabel("Repo:")
            sel_lbl.setStyleSheet("font-size: 10.5px; color: #777982;")
            repo_row.addWidget(sel_lbl)

            self._repo_combo = QComboBox()
            for r in repos[:20]:
                full = str(r.get("full_name") or "")
                if full:
                    self._repo_combo.addItem(full)
            if self._active_repo:
                idx = self._repo_combo.findText(self._active_repo)
                if idx >= 0:
                    self._repo_combo.setCurrentIndex(idx)
            self._repo_combo.setStyleSheet(
                f"QComboBox {{ {mono_font}background: #101112; color: #F3F3F3; border: 1px solid #303135; "
                "border-radius: 6px; padding: 2px 8px; font-size: 10.5px; }"
                "QComboBox QAbstractItemView { background: #1C1D20; color: #F3F3F3; border: 1px solid #303135; }"
            )
            self._repo_combo.currentTextChanged.connect(self._on_repo_changed)
            repo_row.addWidget(self._repo_combo, 1)

            act_btn = QPushButton("Activity")
            act_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            act_btn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                "border-radius: 6px; padding: 3px 8px; font-size: 10px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
            )
            act_btn.clicked.connect(
                lambda: self.command_requested.emit(f"/gh activity {self._active_repo}".strip())
            )
            repo_row.addWidget(act_btn)
            layout.addLayout(repo_row)

        # Tab Buttons: Repos / Issues / PRs
        tab_row = QHBoxLayout()
        tab_row.setSpacing(6)
        self._tab_btns: list[QPushButton] = []
        tab_specs = [
            (f"Repos ({len(repos)})", 0),
            (f"Issues ({len(issues)})", 1),
            (f"PRs ({len(prs)})", 2),
        ]
        for lbl, idx in tab_specs:
            btn = QPushButton(lbl)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self.select_tab(i))
            self._tab_btns.append(btn)
            tab_row.addWidget(btn)
        tab_row.addStretch()
        layout.addLayout(tab_row)

        # Stacked Tab Pages
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_repos_page(repos, ui_font, mono_font))
        self._stack.addWidget(self._build_issues_page(issues, ui_font, mono_font))
        self._stack.addWidget(self._build_prs_page(prs, ui_font, mono_font))
        layout.addWidget(self._stack)
        self.select_tab(0)

    def _on_repo_changed(self, repo_name: str) -> None:
        if repo_name and repo_name != self._active_repo:
            self._active_repo = repo_name
            self.command_requested.emit(f"/gh dashboard {repo_name}")

    def select_tab(self, index: int) -> None:
        for idx in range(self._stack.count()):
            w = self._stack.widget(idx)
            if w is not None:
                if idx == index:
                    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                else:
                    w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._stack.setCurrentIndex(index)
        self._stack.adjustSize()
        self.adjustSize()
        ui_font = _ui_font_rule()
        for idx, btn in enumerate(self._tab_btns):
            if idx == index:
                btn.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
                    "border-radius: 7px; padding: 4px 10px; font-size: 10.5px; font-weight: 600; }"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                    "border-radius: 7px; padding: 4px 10px; font-size: 10.5px; font-weight: 500; }"
                    "QPushButton:hover { background: #292A2D; color: #F3F3F3; }"
                )

    def _build_repos_page(self, repos: list[dict[str, Any]], ui_font: str, mono_font: str) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        vb = QVBoxLayout(page)
        vb.setContentsMargins(0, 2, 0, 0)
        vb.setSpacing(6)
        if not repos:
            lbl = QLabel("No repositories loaded.")
            lbl.setStyleSheet("font-size: 11px; color: #777982;")
            vb.addWidget(lbl)
            return page

        for r in repos[:6]:
            full = str(r.get("full_name") or "")
            vis = "PRIVATE" if r.get("is_private") else "PUBLIC"
            lang = str(r.get("language") or "")
            desc = str(r.get("description") or "").strip()

            row = QFrame()
            row.setObjectName("GHItemRow")
            row.setStyleSheet(
                "#GHItemRow { background: #101112; border: 1px solid #26272B; border-radius: 8px; }"
                "#GHItemRow QLabel { border: none; background: transparent; }"
            )
            rb = QVBoxLayout(row)
            rb.setContentsMargins(9, 7, 9, 7)
            rb.setSpacing(4)

            top = QHBoxLayout()
            name_lbl = QLabel(full)
            name_lbl.setStyleSheet(f"{mono_font}font-size: 11px; font-weight: 600; color: #F3F3F3;")
            top.addWidget(name_lbl)
            top.addStretch()
            tag = QLabel(f"{vis}" + (f" · {lang}" if lang else ""))
            tag.setStyleSheet(f"{mono_font}font-size: 9.5px; color: #777982;")
            top.addWidget(tag)
            rb.addLayout(top)

            if desc:
                dl = QLabel(desc[:110] + ("..." if len(desc) > 110 else ""))
                dl.setWordWrap(True)
                dl.setStyleSheet("font-size: 10.5px; color: #A1A1AA;")
                rb.addWidget(dl)

            btns = QHBoxLayout()
            btns.setSpacing(5)
            for b_lbl, cmd in (
                ("Files", f"/gh files {full}"),
                ("Issues", f"/gh issues {full}"),
                ("PRs", f"/gh prs {full}"),
                ("Commits", f"/gh commits {full}"),
            ):
                b = QPushButton(b_lbl)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                    "border-radius: 6px; padding: 2px 8px; font-size: 10px; font-weight: 600; }"
                    "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
                )
                b.clicked.connect(lambda _c=False, c=cmd: self.command_requested.emit(c))
                btns.addWidget(b)
            btns.addStretch()
            rb.addLayout(btns)
            vb.addWidget(row)
        vb.addStretch()
        return page

    def _build_issues_page(self, issues: list[dict[str, Any]], ui_font: str, mono_font: str) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        vb = QVBoxLayout(page)
        vb.setContentsMargins(0, 2, 0, 0)
        vb.setSpacing(6)
        if not issues:
            lbl = QLabel(f"No open issues in {self._active_repo or 'selected repo'}.")
            lbl.setStyleSheet("font-size: 11px; color: #777982;")
            vb.addWidget(lbl)
            return page

        for it in issues[:6]:
            num = int(it.get("number") or 0)
            repo = str(it.get("repo") or self._active_repo)
            row = QFrame()
            row.setObjectName("GHItemRow")
            row.setStyleSheet(
                "#GHItemRow { background: #101112; border: 1px solid #26272B; border-radius: 8px; }"
                "#GHItemRow QLabel { border: none; background: transparent; }"
            )
            rb = QHBoxLayout(row)
            rb.setContentsMargins(9, 6, 9, 6)
            rb.setSpacing(6)

            txt = QLabel(f"#{num}  {it.get('title', '')}")
            txt.setWordWrap(True)
            txt.setStyleSheet("font-size: 11px; color: #F3F3F3;")
            rb.addWidget(txt, 1)

            vbtn = QPushButton("View")
            vbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            vbtn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                "border-radius: 6px; padding: 2px 8px; font-size: 10px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
            )
            vbtn.clicked.connect(lambda _c=False, r=repo, n=num: self.command_requested.emit(f"/gh issue {n} {r}".strip()))
            rb.addWidget(vbtn)
            vb.addWidget(row)
        vb.addStretch()
        return page

    def _build_prs_page(self, prs: list[dict[str, Any]], ui_font: str, mono_font: str) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        vb = QVBoxLayout(page)
        vb.setContentsMargins(0, 2, 0, 0)
        vb.setSpacing(6)
        if not prs:
            lbl = QLabel(f"No open pull requests in {self._active_repo or 'selected repo'}.")
            lbl.setStyleSheet("font-size: 11px; color: #777982;")
            vb.addWidget(lbl)
            return page

        for pr in prs[:6]:
            num = int(pr.get("number") or 0)
            repo = str(pr.get("repo") or self._active_repo)
            row = QFrame()
            row.setObjectName("GHItemRow")
            row.setStyleSheet(
                "#GHItemRow { background: #101112; border: 1px solid #26272B; border-radius: 8px; }"
                "#GHItemRow QLabel { border: none; background: transparent; }"
            )
            rb = QVBoxLayout(row)
            rb.setContentsMargins(9, 6, 9, 6)
            rb.setSpacing(4)

            txt = QLabel(f"#{num}  {pr.get('title', '')}")
            txt.setWordWrap(True)
            txt.setStyleSheet("font-size: 11px; font-weight: 600; color: #F3F3F3;")
            rb.addWidget(txt)

            meta = QLabel(
                f"{pr.get('head_branch', '')} → {pr.get('base_branch', '')} · +{pr.get('additions', 0)}/-{pr.get('deletions', 0)}"
            )
            meta.setStyleSheet(f"{mono_font}font-size: 9.5px; color: #777982;")
            rb.addWidget(meta)

            act = QHBoxLayout()
            act.setSpacing(5)
            for b_lbl, cmd in (
                ("Inspect", f"/gh pr {num} {repo}".strip()),
                ("AI Review", f"/gh review-pr {num} {repo}".strip()),
            ):
                b = QPushButton(b_lbl)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                    "border-radius: 6px; padding: 2px 8px; font-size: 10px; font-weight: 600; }"
                    "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                )
                b.clicked.connect(lambda _c=False, c=cmd: self.command_requested.emit(c))
                act.addWidget(b)
            act.addStretch()
            rb.addLayout(act)
            vb.addWidget(row)
        vb.addStretch()
        return page


class GitHubFileBrowserCard(QFrame):
    """Repository directory browser card with 1-click Open, Read, and Explain Code actions."""

    command_requested = Signal(str)

    def __init__(self, repo: str, path: str, entries: list[dict[str, Any]], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("GitHubFilesCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #GitHubFilesCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-radius: 12px;
            }}
            #GitHubFilesCard QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(6)

        hdr = QLabel(f"FILES · {repo}" + (f"/{path}" if path else ""))
        hdr.setStyleSheet("color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;")
        layout.addWidget(hdr)

        for entry in entries[:12]:
            ep = str(entry.get("path") or "")
            etype = str(entry.get("entry_type") or "file")
            row = QFrame()
            row.setObjectName("GHFileRow")
            row.setStyleSheet(
                "#GHFileRow { background: #101112; border: 1px solid #26272B; border-radius: 7px; }"
                "#GHFileRow QLabel { border: none; background: transparent; }"
            )
            rl = QHBoxLayout(row)
            rl.setContentsMargins(8, 5, 8, 5)
            rl.setSpacing(6)

            tag = "[DIR]" if etype == "dir" else "[FILE]"
            lbl = QLabel(f"{tag}  {entry.get('name', ep)}")
            lbl.setStyleSheet(f"{mono_font}font-size: 10.5px; color: {'#93B4FF' if etype == 'dir' else '#E4E4E7'};")
            rl.addWidget(lbl, 1)

            if etype == "dir":
                ob = QPushButton("Open")
                ob.setCursor(Qt.CursorShape.PointingHandCursor)
                ob.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                    "border-radius: 5px; padding: 2px 8px; font-size: 10px; }}"
                    "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                )
                ob.clicked.connect(lambda _c=False, r=repo, p=ep: self.command_requested.emit(f"/gh files {r} {p}"))
                rl.addWidget(ob)
            else:
                for b_lbl, cmd in (
                    ("Read", f"/gh read {repo} {ep}"),
                    ("Explain", f"/gh explain {repo} {ep}"),
                ):
                    fb = QPushButton(b_lbl)
                    fb.setCursor(Qt.CursorShape.PointingHandCursor)
                    fb.setStyleSheet(
                        f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                        "border-radius: 5px; padding: 2px 7px; font-size: 10px; }}"
                        "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
                    )
                    fb.clicked.connect(lambda _c=False, c=cmd: self.command_requested.emit(c))
                    rl.addWidget(fb)
            layout.addWidget(row)


class FileExplorerCard(QFrame):
    """Interactive File Explorer card with Back/Up/Explorer/Terminal buttons and Access Level badge."""

    command_requested = Signal(str)

    def __init__(self, listing: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("FileExplorerCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        cur_path = str(listing.get("path") or "")
        level = str(listing.get("access_level") or "level_1_allowed")
        lvl_badge_txt = "L1 ALLOWED" if level == "level_1_allowed" else "L2 APPROVAL"
        lvl_color = "#22C55E" if level == "level_1_allowed" else "#F59E0B"

        self.setStyleSheet(
            f"""
            #FileExplorerCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid {lvl_color};
                border-radius: 12px;
            }}
            #FileExplorerCard QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(7)

        # Header + Access Level Badge
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        ico = QLabel()
        ico.setFixedSize(14, 14)
        ico.setPixmap(render_pixmap("folder-tree", color=lvl_color, size=14))
        hdr.addWidget(ico)

        path_lbl = QLabel(cur_path)
        path_lbl.setWordWrap(True)
        path_lbl.setStyleSheet(f"{mono_font}font-size: 11px; font-weight: 600; color: #F3F3F3;")
        hdr.addWidget(path_lbl, 1)

        badge = QLabel(lvl_badge_txt)
        badge.setStyleSheet(
            f"{mono_font}font-size: 9px; font-weight: 700; color: {lvl_color}; "
            f"background: #101112; border: 1px solid {lvl_color}; border-radius: 6px; padding: 1px 6px;"
        )
        hdr.addWidget(badge)
        layout.addLayout(hdr)

        # Toolbar: Back / Up / Explorer / Terminal / Organize / Backup
        tb = QHBoxLayout()
        tb.setSpacing(5)
        for lbl, cmd in (
            ("Back", "/fs back"),
            ("Up", "/fs up"),
            ("Explorer", f'/fs explorer "{cur_path}"'),
            ("Terminal", f'/fs terminal "{cur_path}"'),
            ("Organize", f'/fs organize "{cur_path}"'),
            ("Backup", f'/fs backup "{cur_path}"'),
        ):
            b = QPushButton(lbl)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                "border-radius: 6px; padding: 2px 7px; font-size: 10px; font-weight: 600; }"
                "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
            )
            b.clicked.connect(lambda _c=False, c=cmd: self.command_requested.emit(c))
            tb.addWidget(b)
        tb.addStretch()
        layout.addLayout(tb)

        entries = list(listing.get("entries") or [])
        if not entries:
            empty = QLabel("(Empty directory)")
            empty.setStyleSheet("font-size: 11px; color: #777982;")
            layout.addWidget(empty)
            return

        for entry in entries[:12]:
            ep = str(entry.get("path") or "")
            is_dir = bool(entry.get("is_dir"))
            row = QFrame()
            row.setObjectName("FSItemRow")
            row.setStyleSheet(
                "#FSItemRow { background: #101112; border: 1px solid #26272B; border-radius: 7px; }"
                "#FSItemRow QLabel { border: none; background: transparent; }"
            )
            rl = QHBoxLayout(row)
            rl.setContentsMargins(8, 5, 8, 5)
            rl.setSpacing(6)

            tag = "[DIR]" if is_dir else "[FILE]"
            name_lbl = QLabel(f"{tag}  {entry.get('name', '')}")
            name_lbl.setStyleSheet(f"{mono_font}font-size: 10.5px; color: {'#93B4FF' if is_dir else '#E4E4E7'};")
            rl.addWidget(name_lbl, 1)

            sz_lbl = QLabel(str(entry.get("size_human") or ""))
            sz_lbl.setStyleSheet(f"{mono_font}font-size: 9.5px; color: #777982;")
            rl.addWidget(sz_lbl)

            if is_dir:
                b = QPushButton("Open")
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                    "border-radius: 5px; padding: 2px 8px; font-size: 10px; }"
                    "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                )
                b.clicked.connect(lambda _c=False, p=ep: self.command_requested.emit(f'/fs ls "{p}"'))
                rl.addWidget(b)
            else:
                for b_lbl, cmd in (
                    ("Preview", f'/fs preview "{ep}"'),
                    ("Info", f'/fs info "{ep}"'),
                    ("Open", f'/fs open "{ep}"'),
                ):
                    fb = QPushButton(b_lbl)
                    fb.setCursor(Qt.CursorShape.PointingHandCursor)
                    fb.setStyleSheet(
                        f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
                        "border-radius: 5px; padding: 2px 6px; font-size: 9.5px; }"
                        "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
                    )
                    fb.clicked.connect(lambda _c=False, c=cmd: self.command_requested.emit(c))
                    rl.addWidget(fb)
            layout.addWidget(row)


class StorageReportCard(QFrame):
    """Visual drive usage & largest-folders storage dashboard card."""

    command_requested = Signal(str)

    def __init__(self, report: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StorageReportCard")
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #StorageReportCard {{
                background-color: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #4C7DFF;
                border-radius: 12px;
            }}
            #StorageReportCard QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(6)

        hdr = QLabel(f"STORAGE & DRIVES · {report.get('scope', '')}")
        hdr.setStyleSheet("color: #A1A1AA; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;")
        layout.addWidget(hdr)

        for d in (report.get("drives") or [])[:6]:
            row = QFrame()
            row.setObjectName("FSDriveRow")
            row.setStyleSheet(
                "#FSDriveRow { background: #101112; border: 1px solid #26272B; border-radius: 7px; }"
                "#FSDriveRow QLabel { border: none; background: transparent; }"
            )
            rl = QHBoxLayout(row)
            rl.setContentsMargins(9, 6, 9, 6)
            rl.setSpacing(8)

            drv = str(d.get("drive") or "")
            warn_col = "#F87171" if d.get("low_storage") else "#4C7DFF"
            lbl = QLabel(f"{drv}  ({d.get('drive_type', '')})")
            lbl.setStyleSheet(f"{mono_font}font-size: 11px; font-weight: 600; color: #F3F3F3;")
            rl.addWidget(lbl, 1)

            stat_lbl = QLabel(f"{d.get('free_gb', 0)} GB free / {d.get('total_gb', 0)} GB ({d.get('used_pct', 0)}%)")
            stat_lbl.setStyleSheet(f"{mono_font}font-size: 10px; color: {warn_col};")
            rl.addWidget(stat_lbl)

            if d.get("access_level") != "level_3_blocked":
                b = QPushButton("Browse")
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                    "border-radius: 5px; padding: 2px 8px; font-size: 10px; }"
                    "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                )
                b.clicked.connect(lambda _c=False, p=drv: self.command_requested.emit(f'/fs ls "{p}"'))
                rl.addWidget(b)
            layout.addWidget(row)


class TaskProgressCard(QFrame):
    """Compact progress/checkpoint view for bounded task plans."""

    task_action_requested = Signal(str, str)
    command_requested = Signal(str)

    def __init__(self, progress: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._progress = dict(progress)
        self._plan_id = str(progress.get("plan_id") or "")
        self.setObjectName("TaskProgressCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        plan_status = str(progress.get("status") or "pending")
        accent = (
            "#22C55E"
            if plan_status == "completed"
            else "#F87171"
            if plan_status == "failed"
            else "#F59E0B"
            if plan_status == "awaiting_approval"
            else "#4C7DFF"
        )
        self.setStyleSheet(
            f"""
            #TaskProgressCard {{ background: #18191C; border: 1px solid #303135;
                border-left: 3px solid {accent}; border-radius: 12px; }}
            #TaskProgressCard QLabel {{ {ui_font} color: #F3F3F3; background: transparent; border: none; }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(7)

        workspace = progress.get("workspace") or {}
        path = str(workspace.get("directory_path") or "Workspace")
        level = str(workspace.get("access_level") or "L1")

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        hdr = QLabel(f"TASK · {plan_status.replace('_', ' ').upper()}")
        hdr.setStyleSheet(f"color: {accent}; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;")
        top_row.addWidget(hdr)
        top_row.addStretch()

        model_used = str(progress.get("model_used") or "").strip()
        if model_used:
            m_pill = QLabel(model_used)
            m_pill.setStyleSheet(
                f"{mono_font}background: #101112; color: #777982; border: 1px solid #2A2B30; "
                "border-radius: 6px; padding: 1px 6px; font-size: 9.5px;"
            )
            top_row.addWidget(m_pill)
        redactions = int(progress.get("redactions_applied") or 0)
        if redactions > 0:
            r_pill = QLabel(f"REDACTED: {redactions}")
            r_pill.setStyleSheet(
                f"{mono_font}background: #292A2D; color: #F3F3F3; border: 1px solid #4C7DFF; "
                "border-radius: 6px; padding: 1px 6px; font-size: 9.5px; font-weight: 600;"
            )
            top_row.addWidget(r_pill)
        layout.addLayout(top_row)

        context = QLabel(f"{level}  ·  {path}")
        context.setWordWrap(True)
        context.setStyleSheet(
            f"{mono_font}font-size: 10px; color: #A1A1AA; background: #101112; "
            "border: 1px solid #2A2B30; border-radius: 7px; padding: 5px 7px;"
        )
        layout.addWidget(context)

        for index, step in enumerate(progress.get("steps") or []):
            status = str(step.get("status") or "pending")
            icon = {"verified": "✓", "failed": "!", "cancelled": "—", "running": "●", "awaiting_approval": "◇"}.get(status, "○")
            color = "#4C7DFF" if status in {"running", "awaiting_approval"} else "#86EFAC" if status == "verified" else "#F87171" if status == "failed" else "#777982"
            row = QLabel(f"{icon}  {index + 1}. {step.get('summary') or step.get('tool_intent') or 'Task step'}  ·  {status.replace('_', ' ')}")
            row.setWordWrap(True)
            row.setStyleSheet(f"font-size: 11px; color: {color}; padding: 1px 2px;")
            layout.addWidget(row)

        message = str(progress.get("message") or "")
        if message:
            status_label = QLabel(message)
            status_label.setWordWrap(True)
            status_label.setStyleSheet("font-size: 10.5px; color: #A1A1AA;")
            layout.addWidget(status_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(7)
        pending_tool_confirmation = any(
            bool(step.get("approval_action_pending")) for step in (progress.get("steps") or [])
        )
        if plan_status == "awaiting_approval" and not pending_tool_confirmation:
            approve = QPushButton("Approve Step")
            approve.setCursor(Qt.CursorShape.PointingHandCursor)
            approve.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
                "border-radius: 7px; padding: 5px 10px; font-size: 10.5px; font-weight: 600; }"
                "QPushButton:hover { background: #3D6CEB; }"
            )
            approve.clicked.connect(lambda: self.task_action_requested.emit(self._plan_id, "approve"))
            buttons.addWidget(approve)
        if plan_status in {"pending", "running", "awaiting_approval"}:
            cancel = QPushButton("Cancel Task")
            cancel.setCursor(Qt.CursorShape.PointingHandCursor)
            cancel.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #FCA5A5; border: 1px solid #4B282E; "
                "border-radius: 7px; padding: 5px 10px; font-size: 10.5px; font-weight: 600; }"
                "QPushButton:hover { background: #2A191D; border-color: #F87171; }"
            )
            cancel.clicked.connect(lambda: self.task_action_requested.emit(self._plan_id, "cancel"))
            buttons.addWidget(cancel)
        if bool(progress.get("can_undo")) and plan_status in {"failed", "cancelled"}:
            undo_btn = QPushButton("Undo Changes")
            undo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            undo_btn.setStyleSheet(
                f"QPushButton {{ {ui_font}background: #1C1D20; color: #FDE68A; border: 1px solid #78350F; "
                "border-radius: 7px; padding: 5px 10px; font-size: 10.5px; font-weight: 600; }"
                "QPushButton:hover { background: #292114; border-color: #F59E0B; }"
            )
            undo_btn.clicked.connect(lambda: self.command_requested.emit("/fs undo"))
            buttons.addWidget(undo_btn)
        buttons.addStretch()
        layout.addLayout(buttons)


class VisualKBCard(QFrame):
    """Multimodal Visual RAG card rendering retrieved screenshot thumbnails, similarity score & saved fixes."""

    command_requested = Signal(str)

    def __init__(self, matches: list[dict[str, Any]], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VisualKBCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        self.setStyleSheet(
            f"""
            #VisualKBCard {{
                background: #18191C;
                border: 1px solid #303135;
                border-left: 3px solid #8B5CF6;
                border-radius: 12px;
            }}
            #VisualKBCard QLabel {{ {ui_font} color: #F3F3F3; background: transparent; border: none; }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 11, 13, 11)
        layout.setSpacing(8)

        hdr = QLabel(f"VISUAL RAG KNOWLEDGE BASE · {len(matches)} MATCH(ES)")
        hdr.setStyleSheet("color: #C4B5FD; font-size: 10.5px; font-weight: 700; letter-spacing: 0.6px;")
        layout.addWidget(hdr)

        for item in matches[:4]:
            row_frame = QFrame()
            row_frame.setStyleSheet(
                "QFrame { background: #121316; border: 1px solid #26272B; border-radius: 9px; }"
            )
            r_lay = QHBoxLayout(row_frame)
            r_lay.setContentsMargins(8, 7, 8, 7)
            r_lay.setSpacing(9)

            img_path = str(item.get("image_path") or "")
            if img_path and Path(img_path).is_file():
                pix = QPixmap(img_path)
                if not pix.isNull():
                    thumb = QLabel()
                    thumb.setFixedSize(78, 52)
                    thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    thumb.setPixmap(
                        pix.scaled(78, 52, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                    thumb.setStyleSheet("background: #0B0C0E; border: 1px solid #2A2B30; border-radius: 6px;")
                    r_lay.addWidget(thumb)

            info_col = QVBoxLayout()
            info_col.setSpacing(3)
            title = str(item.get("title") or "Visual Memory")
            score_pct = int(round(float(item.get("score") or 0.0) * 100))
            kind = str(item.get("kind") or "visual")
            t_lbl = QLabel(f"{title}  ·  {score_pct}% match ({kind})")
            t_lbl.setWordWrap(True)
            t_lbl.setStyleSheet("font-size: 11.5px; font-weight: 600; color: #F3F3F3;")
            info_col.addWidget(t_lbl)

            sol = str(item.get("solution") or item.get("summary") or "").strip()
            if sol:
                s_lbl = QLabel(sol if len(sol) <= 130 else sol[:127] + "...")
                s_lbl.setWordWrap(True)
                s_lbl.setStyleSheet("font-size: 10.5px; color: #A1A1AA;")
                info_col.addWidget(s_lbl)

            act_row = QHBoxLayout()
            act_row.setSpacing(6)
            if img_path and Path(img_path).is_file():
                exp_b = QPushButton("Explain Image")
                exp_b.setCursor(Qt.CursorShape.PointingHandCursor)
                exp_b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #C4B5FD; border: 1px solid #3B2F63; "
                    "border-radius: 6px; padding: 2px 8px; font-size: 10px; font-weight: 500; }"
                    "QPushButton:hover { background: #26203B; border-color: #8B5CF6; }"
                )
                exp_b.clicked.connect(lambda _c=False, p=img_path: self.command_requested.emit(f'/explain "{p}"'))
                act_row.addWidget(exp_b)
            if sol:
                cp_b = QPushButton("Copy Fix")
                cp_b.setCursor(Qt.CursorShape.PointingHandCursor)
                cp_b.setStyleSheet(
                    f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
                    "border-radius: 6px; padding: 2px 8px; font-size: 10px; }"
                    "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
                )
                cp_b.clicked.connect(lambda _c=False, txt=sol: pyperclip.copy(txt))
                act_row.addWidget(cp_b)
            act_row.addStretch()
            info_col.addLayout(act_row)

            r_lay.addLayout(info_col, 1)
            layout.addWidget(row_frame)


def _format_research_markdown_html(md_text: str) -> str:
    """Render clean Markdown summaries/study notes safely as RichText HTML with highlighted timestamps."""
    lines = (md_text or "").splitlines()
    if not lines:
        return "<div style='color:#777982;'>No notes available.</div>"

    mono = _mono_family()
    inline_code_css = (
        f"{mono}font-size:11px; color:#F3F3F3; background:#24262B; "
        "padding:1px 5px; border-radius:4px;"
    )
    ts_css = (
        f"{mono}font-size:10.5px; color:#93C5FD; background:#1A2438; "
        "padding:1px 5px; border-radius:4px; font-weight:600;"
    )

    def _inline(raw: str) -> str:
        esc = _html.escape(raw)
        esc = _re.sub(
            r"`([^`]+)`",
            lambda m: f'<code style="{inline_code_css}">{m.group(1)}</code>',
            esc,
        )
        esc = _re.sub(r"\*\*([^*]+)\*\*", r"<b style='color:#FFFFFF;'>\1</b>", esc)
        esc = _re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", esc)
        esc = _re.sub(
            r"\[(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[–\-]\s*\d{1,2}:\d{2}(?::\d{2})?)?)\]",
            lambda m: f'<span style="{ts_css}">[{m.group(1)}]</span>',
            esc,
        )
        return esc

    blocks: list[str] = []
    code_buf: list[str] = []
    in_code = False

    def _flush_code() -> None:
        if code_buf:
            body = "\n".join(_html.escape(ln) for ln in code_buf)
            blocks.append(
                f"<pre style='{mono}font-size:10.5px; color:#E4E4E7; background:#0D0E11; "
                f"border:1px solid #2A2B30; border-radius:7px; padding:7px 9px; "
                f"margin:5px 0; white-space:pre-wrap;'>{body}</pre>"
            )
            code_buf.clear()

    for line in lines:
        s = line.strip()
        if s.startswith("```"):
            if in_code:
                _flush_code()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue
        if not s:
            blocks.append("<div style='height:5px;'></div>")
            continue

        m_hdr = _re.match(r"^(#{1,4})\s+(.+)$", s)
        if m_hdr:
            lvl = len(m_hdr.group(1))
            sz = "14px" if lvl == 1 else ("13px" if lvl == 2 else "12px")
            col = "#FFFFFF" if lvl <= 2 else "#93C5FD"
            blocks.append(
                f"<div style='font-size:{sz}; font-weight:700; color:{col}; "
                f"margin:7px 0 3px 0;'>{_inline(m_hdr.group(2))}</div>"
            )
            continue

        if s.startswith(("> ", "&gt; ")):
            q_body = s[2:] if s.startswith("> ") else s[5:]
            blocks.append(
                f"<div style='border-left:2px solid #4C7DFF; padding-left:8px; "
                f"color:#A1A1AA; margin:3px 0; font-style:italic;'>{_inline(q_body)}</div>"
            )
            continue

        m_bul = _re.match(r"^[-*•]\s+(.+)$", s)
        if m_bul:
            blocks.append(
                f"<div style='margin:2px 0 2px 8px; line-height:1.48; color:#E4E4E7;'>"
                f"<span style='color:#60A5FA; font-weight:700;'>•</span>&nbsp;&nbsp;{_inline(m_bul.group(1))}</div>"
            )
            continue

        m_num = _re.match(r"^(\d+)[.)]\s+(.+)$", s)
        if m_num:
            blocks.append(
                f"<div style='margin:2px 0 2px 8px; line-height:1.48; color:#E4E4E7;'>"
                f"<span style='color:#93C5FD; font-weight:600;'>{m_num.group(1)}.</span>&nbsp;&nbsp;{_inline(m_num.group(2))}</div>"
            )
            continue

        blocks.append(
            f"<div style='line-height:1.5; margin-bottom:3px; color:#E4E4E7;'>{_inline(s)}</div>"
        )

    _flush_code()
    return "".join(blocks)


class ResearchSummaryCard(QFrame):
    """Compact eye-level Visual RAG card showing the short summary plus 1-click Open in Notes & NotebookLM export."""

    command_requested = Signal(str)
    followup_requested = Signal(str)
    save_notes_requested = Signal(str, str)
    open_notes_requested = Signal(str, str, str)
    open_platform_requested = Signal(str, str, str, str, str)

    def __init__(self, research: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._research = dict(research)
        self._title = str(research.get("title") or "Research Notes")
        self._source_url = str(research.get("source_url") or "")
        self._content_md = str(research.get("content_markdown") or "")
        self._short_summary = str(research.get("short_summary") or "").strip() or self._derive_short_preview(self._content_md)
        self._note_file_path = str(research.get("note_file_path") or "")
        self._source_type = str(research.get("source_type") or "screen").lower()
        self._full_expanded = False
        self.setObjectName("ResearchSummaryCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        ui_font = _ui_font_rule()
        mono_font = _mono_family()
        accent = "#F87171" if self._source_type == "youtube" else ("#38BDF8" if self._source_type == "webpage" else "#8B5CF6")

        self.setStyleSheet(
            f"""
            #ResearchSummaryCard {{
                background-color: #16171C;
                border: 1px solid #30323C;
                border-left: 3px solid {accent};
                border-radius: 12px;
            }}
            #ResearchSummaryCard QLabel {{
                {ui_font}
                color: #F3F3F3;
                background: transparent;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 10, 13, 10)
        layout.setSpacing(8)

        # Row 1: Compact Source & Status Header (always fits <= 420px without horizontal overflow)
        hdr = QHBoxLayout()
        hdr.setSpacing(5)
        ico_name = "play-circle" if self._source_type == "youtube" else ("globe" if self._source_type == "webpage" else "sparkles")
        src_ico = QLabel()
        src_ico.setFixedSize(14, 14)
        src_ico.setPixmap(render_pixmap(ico_name, color=accent, size=14))
        hdr.addWidget(src_ico)

        src_lbl = {
            "youtube": "YOUTUBE RESEARCH",
            "webpage": "WEB RESEARCH",
            "screen": "SCREEN RESEARCH",
        }.get(self._source_type, "VISUAL RAG")
        hdr_title = QLabel(src_lbl)
        hdr_title.setStyleSheet("color: #C4B5FD; font-size: 9.5px; font-weight: 700; letter-spacing: 0.6px;")
        hdr.addWidget(hdr_title)
        hdr.addStretch()

        if research.get("transcript_available"):
            tr_pill = QLabel("Transcript ✓")
            tr_pill.setStyleSheet(
                f"{mono_font}background: #13251D; color: #86EFAC; border: 1px solid #1E4D35; "
                "border-radius: 7px; padding: 1px 6px; font-size: 9px; font-weight: 600;"
            )
            hdr.addWidget(tr_pill)

        model_used = str(research.get("model_used") or "")
        if model_used:
            short_model = model_used if len(model_used) <= 22 else (model_used[:19] + "...")
            m_pill = QLabel(short_model)
            m_pill.setToolTip(f"Synthesized by {model_used}")
            m_pill.setStyleSheet(
                f"{mono_font}background: #101112; color: #A1A1AA; border: 1px solid #2A2B30; "
                "border-radius: 7px; padding: 1px 6px; font-size: 9px;"
            )
            hdr.addWidget(m_pill)
        layout.addLayout(hdr)

        # Row 2: Compact Source Strip (Thumbnail + Title + Creator + URL)
        hero = QFrame()
        hero.setStyleSheet(
            "QFrame { background: #111216; border: 1px solid #262830; border-radius: 9px; }"
            "QFrame QLabel { border: none; background: transparent; }"
        )
        hero_row = QHBoxLayout(hero)
        hero_row.setContentsMargins(8, 7, 8, 7)
        hero_row.setSpacing(9)

        img_path = str(research.get("image_path") or "")
        if img_path and Path(img_path).is_file():
            pix = QPixmap(img_path)
            if not pix.isNull():
                thumb = QLabel()
                thumb.setFixedSize(84, 50)
                thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
                thumb.setPixmap(
                    pix.scaled(80, 46, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                thumb.setStyleSheet("background: #0A0B0E; border: 1px solid #2A2C34; border-radius: 6px;")
                hero_row.addWidget(thumb, 0, Qt.AlignmentFlag.AlignVCenter)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(2)

        title_lbl = QLabel(self._title)
        title_lbl.setWordWrap(True)
        title_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        title_lbl.setStyleSheet("font-size: 12.5px; font-weight: 700; color: #FFFFFF;")
        meta_col.addWidget(title_lbl)

        author = str(research.get("author") or "").strip()
        kb_id = str(research.get("kb_entry_id") or "")
        sub_parts: list[str] = []
        if author:
            sub_parts.append(author)
        if kb_id:
            sub_parts.append("Visual RAG Saved")
        if self._note_file_path:
            sub_parts.append("Notes .md Ready")
        if sub_parts:
            sub_lbl = QLabel("  ·  ".join(sub_parts))
            sub_lbl.setWordWrap(True)
            sub_lbl.setStyleSheet("font-size: 10px; color: #A1A1AA;")
            meta_col.addWidget(sub_lbl)

        if self._source_url:
            short_url = self._source_url if len(self._source_url) <= 44 else self._source_url[:41] + "..."
            url_btn = QPushButton(short_url)
            url_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            url_btn.setToolTip(f"Open {self._source_url}")
            url_btn.setStyleSheet(
                f"QPushButton {{ {mono_font}background: transparent; color: #60A5FA; border: none; "
                "padding: 0; text-align: left; font-size: 9.5px; }}"
                "QPushButton:hover { color: #93C5FD; text-decoration: underline; }"
            )
            url_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._source_url)))
            meta_col.addWidget(url_btn, 0, Qt.AlignmentFlag.AlignLeft)

        hero_row.addLayout(meta_col, 1)
        layout.addWidget(hero)

        # Row 3: Crisp Short Summary (Always Visible Right at Eye Level!)
        short_box = QFrame()
        short_box.setStyleSheet(
            "QFrame { background: #101114; border: 1px solid #26272E; border-radius: 9px; }"
            "QFrame QLabel { border: none; background: transparent; }"
        )
        sb_lay = QVBoxLayout(short_box)
        sb_lay.setContentsMargins(10, 8, 10, 8)
        sb_lay.setSpacing(4)

        short_hdr = QLabel("SHORT SUMMARY")
        short_hdr.setStyleSheet("color: #93C5FD; font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px;")
        sb_lay.addWidget(short_hdr)

        self._short_lbl = QLabel()
        self._short_lbl.setWordWrap(True)
        self._short_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._short_lbl.setText(_format_research_markdown_html(self._short_summary))
        self._short_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._short_lbl.setStyleSheet("font-size: 12px; color: #E4E4E7;")
        sb_lay.addWidget(self._short_lbl)
        layout.addWidget(short_box)

        # Row 4: Optional Collapsible Inline Full Notes (Kept Collapsed by Default for Zero Clutter)
        self._toggle_full_btn = QPushButton("Show full notes inline ▾")
        self._toggle_full_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_full_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: transparent; color: #8E95A8; border: none; "
            "padding: 1px 2px; text-align: left; font-size: 10.5px; font-weight: 500; }}"
            "QPushButton:hover { color: #93C5FD; }"
        )
        self._toggle_full_btn.clicked.connect(self._toggle_full_notes)

        self._full_scroll = QScrollArea()
        self._full_scroll.setWidgetResizable(True)
        self._full_scroll.setMaximumHeight(260)
        self._full_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._full_scroll.setVisible(False)
        self._full_scroll.setStyleSheet(
            "QScrollArea { background: #0E0F12; border: 1px solid #26272E; border-radius: 9px; }"
        )
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        ib = QVBoxLayout(inner)
        ib.setContentsMargins(10, 8, 10, 8)
        ib.setSpacing(0)

        full_lbl = QLabel()
        full_lbl.setWordWrap(True)
        full_lbl.setTextFormat(Qt.TextFormat.RichText)
        full_lbl.setText(_format_research_markdown_html(self._content_md or self._short_summary))
        full_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        full_lbl.setStyleSheet("font-size: 11.5px; color: #E4E4E7;")
        ib.addWidget(full_lbl)
        ib.addStretch()
        self._full_scroll.setWidget(inner)

        has_longer_full = bool(self._content_md and self._content_md.strip() != self._short_summary.strip())
        self._toggle_full_btn.setVisible(has_longer_full)
        layout.addWidget(self._toggle_full_btn)
        layout.addWidget(self._full_scroll)

        # Row 5: Primary Notes & Platform Export Action Bar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self._open_notes_btn = QPushButton("Open in Notes")
        self._open_notes_btn.setIcon(get_icon("file-text", color="#FFFFFF", size=13))
        self._open_notes_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_notes_btn.setToolTip("Open full detailed summary in your Notes / Markdown app")
        self._open_notes_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #4C7DFF; color: #FFFFFF; border: none; "
            "border-radius: 7px; padding: 5px 11px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #3D6CEB; }"
        )
        self._open_notes_btn.clicked.connect(self._on_open_in_notes)
        btn_row.addWidget(self._open_notes_btn)

        self._notebooklm_btn = QPushButton("NotebookLM")
        self._notebooklm_btn.setIcon(get_icon("sparkles", color="#C4B5FD", size=12))
        self._notebooklm_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._notebooklm_btn.setToolTip("Copy full notes & source URL to clipboard and open Google NotebookLM")
        self._notebooklm_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #201C30; color: #DDD6FE; border: 1px solid #4C3F7A; "
            "border-radius: 7px; padding: 5px 10px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #2A2442; border-color: #8B5CF6; color: #FFFFFF; }"
        )
        self._notebooklm_btn.clicked.connect(lambda: self._emit_platform("notebooklm"))
        btn_row.addWidget(self._notebooklm_btn)

        self._more_open_btn = QPushButton("Open in ▾")
        self._more_open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._more_open_btn.setToolTip("Send full notes to Notepad, VS Code, Google Docs, Notion, or save .md")
        self._more_open_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #1C1D20; color: #E4E4E7; border: 1px solid #303135; "
            "border-radius: 7px; padding: 5px 9px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; border-color: #4C7DFF; }"
        )
        self._more_open_btn.clicked.connect(self._show_open_platform_menu)
        btn_row.addWidget(self._more_open_btn)

        self._copy_btn = QPushButton("Copy")
        self._copy_btn.setIcon(get_icon("copy", color="#A1A1AA", size=12))
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.setToolTip("Copy full Markdown notes to clipboard")
        self._copy_btn.setStyleSheet(
            f"QPushButton {{ {ui_font}background: #1C1D20; color: #A1A1AA; border: 1px solid #303135; "
            "border-radius: 7px; padding: 5px 9px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { background: #292A2D; color: #F3F3F3; border-color: #4C7DFF; }"
        )
        self._copy_btn.clicked.connect(self._on_copy)
        btn_row.addWidget(self._copy_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._export_status_lbl = QLabel("")
        self._export_status_lbl.setWordWrap(True)
        self._export_status_lbl.setVisible(False)
        self._export_status_lbl.setStyleSheet("font-size: 10.5px; color: #86EFAC;")
        layout.addWidget(self._export_status_lbl)

    @staticmethod
    def _derive_short_preview(md_text: str) -> str:
        lines = [ln.strip() for ln in (md_text or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            return "Summary ready — click Open in Notes to view the full write-up."
        picked = [ln if len(ln) <= 130 else ln[:127] + "..." for ln in lines[:4]]
        return "\n".join(picked)

    def _full_export_markdown(self) -> str:
        header = f"# {self._title}\n" + (f"Source: {self._source_url}\n\n" if self._source_url else "\n")
        return header + (self._content_md or self._short_summary)

    def _toggle_full_notes(self) -> None:
        self._full_expanded = not self._full_expanded
        self._full_scroll.setVisible(self._full_expanded)
        self._toggle_full_btn.setText("Hide full notes inline ▴" if self._full_expanded else "Show full notes inline ▾")

    def _on_open_in_notes(self) -> None:
        self._export_status_lbl.setText("Opening full notes in your Notes app...")
        self._export_status_lbl.setVisible(True)
        self.open_notes_requested.emit(self._note_file_path, self._title, self._full_export_markdown())

    def _emit_platform(self, platform: str) -> None:
        status_map = {
            "notebooklm": "Copied full notes & URL — paste straight into NotebookLM!",
            "google_docs": "Copied full notes — opening a fresh Google Doc (Ctrl+V to paste).",
            "notion": "Copied full notes — opening Notion (Ctrl+V to paste).",
            "notepad": "Opened full notes in Windows Notepad.",
            "vscode": "Opened full notes in VS Code.",
            "reveal": "Revealed saved Markdown file in File Explorer.",
        }
        self._export_status_lbl.setText(status_map.get(platform, f"Opened in {platform}."))
        self._export_status_lbl.setVisible(True)
        self.open_platform_requested.emit(
            platform,
            self._note_file_path,
            self._source_url,
            self._title,
            self._full_export_markdown(),
        )

    def _show_open_platform_menu(self) -> None:
        ui_font = _ui_font_rule()
        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu {{ {ui_font} background: #1C1D20; color: #F3F3F3; "
            "border: 1px solid #303135; border-radius: 9px; padding: 5px; }}"
            "QMenu::item { padding: 6px 14px; border-radius: 6px; }"
            "QMenu::item:selected { background: #292A2D; }"
            "QMenu::separator { height: 1px; background: #303135; margin: 4px 8px; }"
        )
        actions: list[tuple[str, Any]] = [
            ("Open in Default Notes App", self._on_open_in_notes),
            ("Open in Notepad", lambda: self._emit_platform("notepad")),
            ("Open in VS Code", lambda: self._emit_platform("vscode")),
            ("---", None),
            ("Open in Google NotebookLM", lambda: self._emit_platform("notebooklm")),
            ("Open in Google Docs", lambda: self._emit_platform("google_docs")),
            ("Open in Notion", lambda: self._emit_platform("notion")),
            ("---", None),
            ("Reveal Notes File in Explorer", lambda: self._emit_platform("reveal")),
            ("Save Copy As .md...", self._on_save_md),
            ("Make More Detailed Notes", self._on_more_detailed),
            ("Ask Follow-Up Question...", lambda: self.followup_requested.emit(f'/research About "{self._title[:40]}": ')),
        ]
        for label, cb in actions:
            if label == "---":
                menu.addSeparator()
                continue
            act = QAction(label, menu)
            act.triggered.connect(cb)
            menu.addAction(act)
        menu.exec(self._more_open_btn.mapToGlobal(self._more_open_btn.rect().bottomLeft()))

    def _on_more_detailed(self) -> None:
        target_ref = self._source_url or self._title
        self.command_requested.emit(
            f"/research Give me comprehensive, detailed structured study notes with timestamps, key concepts, and examples from {target_ref}"
        )

    def _on_copy(self) -> None:
        try:
            pyperclip.copy(self._full_export_markdown())
            self._copy_btn.setText("Copied ✓")
            self._export_status_lbl.setText("Copied full detailed notes to clipboard.")
            self._export_status_lbl.setVisible(True)
        except Exception:
            self._copy_btn.setText("Failed")

    def _on_save_md(self) -> None:
        self.save_notes_requested.emit(self._title, self._full_export_markdown())
