"""Renderers for 80% ASD-STE100 5-bullet approval cards and 5-Swipe-Card Radar cards."""

from __future__ import annotations

import html
import re
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskTier(StrEnum):
    """Risk classification for approval and radar cards."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SwipeDirection(StrEnum):
    """Supported 5-card Radar swipe actions."""

    RIGHT = "right"
    UP = "up"
    LEFT = "left"


class CardOutputFormat(StrEnum):
    """Supported rendering output targets."""

    MARKDOWN = "markdown"
    SLACK_BLOCKS = "slack_blocks"
    HTML = "html"


class BulletKind(StrEnum):
    """Five canonical bullet roles for ASD-STE100 approval cards."""

    ACTION = "action"
    TARGET = "target"
    IMPACT = "impact"
    RISK = "risk"
    FALLBACK = "fallback"


_PASSIVE_PHRASE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:executed|performed|modified|deleted|updated|sent|triggered)\b",
    re.IGNORECASE,
)


class ApprovalBullet(BaseModel):
    """Single ASD-STE100 simplified technical bullet."""

    model_config = ConfigDict(extra="forbid")

    kind: BulletKind
    label: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=160)


def is_ste100_bullet(bullet: ApprovalBullet) -> bool:
    """Check whether a bullet meets ASD-STE100 conciseness and active-voice rules."""
    words = bullet.text.strip().split()
    if not words or len(words) > 20:
        return False
    if len(bullet.text.strip()) > 140:
        return False
    if _PASSIVE_PHRASE_RE.search(bullet.text):
        return False
    return True


def compute_ste100_score(bullets: list[ApprovalBullet]) -> float:
    """Return fraction [0.0, 1.0] of bullets satisfying ASD-STE100 rules."""
    if not bullets:
        return 0.0
    passing = sum(1 for bullet in bullets if is_ste100_bullet(bullet))
    return passing / len(bullets)


class ApprovalCard(BaseModel):
    """5-bullet ASD-STE100 human approval card."""

    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    request_id: str
    tenant_id: str = "default"
    session_id: str
    tool_name: str
    title: str
    risk_tier: RiskTier = RiskTier.HIGH
    bullets: list[ApprovalBullet] = Field(min_length=5, max_length=5)
    expires_at_epoch: int | None = None
    ste100_score: float | None = None

    @model_validator(mode="after")
    def _populate_ste100_score(self) -> ApprovalCard:
        if self.ste100_score is None:
            self.ste100_score = compute_ste100_score(self.bullets)
        return self

    def meets_ste100_threshold(self, threshold: float = 0.80) -> bool:
        """Return True when the card meets or exceeds the ASD-STE100 ratio threshold."""
        score = self.ste100_score if self.ste100_score is not None else compute_ste100_score(self.bullets)
        return score >= threshold


class RadarCard(BaseModel):
    """Single card in the weekly 5-Swipe-Card Radar deck."""

    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    week_id: str
    position: int = Field(ge=1, le=5)
    title: str
    summary: str = Field(min_length=1, max_length=200)
    category: str
    risk_tier: RiskTier = RiskTier.MEDIUM
    recommended_swipe: SwipeDirection = SwipeDirection.UP
    bullets: list[ApprovalBullet] = Field(default_factory=list, max_length=5)
    metadata: dict[str, str] = Field(default_factory=dict)


class RadarDeck(BaseModel):
    """Weekly deck capped at 5 Radar cards."""

    model_config = ConfigDict(extra="forbid")

    week_id: str
    cards: list[RadarCard] = Field(default_factory=list, max_length=5)


def render_approval_markdown(card: ApprovalCard) -> str:
    """Render an ApprovalCard as clean Markdown with 5 ASD-STE100 bullets."""
    score_pct = int(round((card.ste100_score or 0.0) * 100))
    lines: list[str] = [
        f"### Approval Required: {card.title}",
        f"- **Tool:** `{card.tool_name}` | **Risk:** `{card.risk_tier.value}` | **ASD-STE100:** `{score_pct}%`",
        f"- **Request ID:** `{card.request_id}` | **Tenant:** `{card.tenant_id}`",
        "",
    ]
    for bullet in card.bullets:
        lines.append(f"- **{bullet.label}:** {bullet.text}")
    return "\n".join(lines)


def render_approval_slack_blocks(card: ApprovalCard) -> dict[str, Any]:
    """Render an ApprovalCard as a Slack Block Kit JSON payload."""
    score_pct = int(round((card.ste100_score or 0.0) * 100))
    bullet_lines = "\n".join(f"• *{bullet.label}:* {bullet.text}" for bullet in card.bullets)
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"Approval: {card.title}"[:150],
                "emoji": True,
            },
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Tool:*\n`{card.tool_name}`"},
                {"type": "mrkdwn", "text": f"*Risk Tier:*\n`{card.risk_tier.value}`"},
                {"type": "mrkdwn", "text": f"*Request ID:*\n`{card.request_id}`"},
                {"type": "mrkdwn", "text": f"*ASD-STE100:*\n`{score_pct}%`"},
            ],
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": bullet_lines},
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": f"Tenant: `{card.tenant_id}` | Session: `{card.session_id}`",
                }
            ],
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve", "emoji": True},
                    "style": "primary",
                    "action_id": "hitl_approve",
                    "value": card.request_id,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Reject", "emoji": True},
                    "style": "danger",
                    "action_id": "hitl_reject",
                    "value": card.request_id,
                },
            ],
        },
    ]
    return {"blocks": blocks}


def render_approval_html(card: ApprovalCard) -> str:
    """Render an ApprovalCard as XSS-safe semantic HTML."""
    score_pct = int(round((card.ste100_score or 0.0) * 100))
    title = html.escape(card.title, quote=True)
    tool = html.escape(card.tool_name, quote=True)
    risk = html.escape(card.risk_tier.value, quote=True)
    req_id = html.escape(card.request_id, quote=True)
    tenant_id = html.escape(card.tenant_id, quote=True)

    bullet_items = "".join(
        f"<li><strong>{html.escape(b.label, quote=True)}:</strong> "
        f"{html.escape(b.text, quote=True)}</li>"
        for b in card.bullets
    )
    return (
        f'<article class="approval-card" data-request-id="{req_id}" data-risk="{risk}">'
        f"<header><h3>{title}</h3>"
        f'<div class="meta"><span>Tool: <code>{tool}</code></span> '
        f'<span>Risk: <strong>{risk}</strong></span> '
        f"<span>ASD-STE100: {score_pct}%</span> "
        f"<span>Tenant: <code>{tenant_id}</code></span></div></header>"
        f'<ul class="ste100-bullets">{bullet_items}</ul>'
        f"</article>"
    )


def render_radar_markdown(card: RadarCard) -> str:
    """Render a 5-Swipe-Card Radar card as Markdown."""
    lines: list[str] = [
        f"### Radar Card {card.position}/5: {card.title}",
        f"- **Week:** `{card.week_id}` | **Category:** `{card.category}` | **Risk:** `{card.risk_tier.value}` | **Recommended:** `{card.recommended_swipe.value}`",
        f"- **Summary:** {card.summary}",
    ]
    if card.bullets:
        lines.append("")
        for bullet in card.bullets:
            lines.append(f"- **{bullet.label}:** {bullet.text}")
    lines.append("")
    lines.append("Swipe actions: `right` (Approve) | `up` (Escalate/Inspect) | `left` (Reject)")
    return "\n".join(lines)


def render_radar_slack_blocks(card: RadarCard) -> dict[str, Any]:
    """Render a 5-Swipe-Card Radar card as a Slack Block Kit JSON payload."""
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"Radar {card.position}/5: {card.title}"[:150],
                "emoji": True,
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": card.summary},
            "fields": [
                {"type": "mrkdwn", "text": f"*Category:*\n`{card.category}`"},
                {"type": "mrkdwn", "text": f"*Risk:*\n`{card.risk_tier.value}`"},
                {"type": "mrkdwn", "text": f"*Week:*\n`{card.week_id}`"},
                {"type": "mrkdwn", "text": f"*Recommended:*\n`{card.recommended_swipe.value}`"},
            ],
        },
    ]
    if card.bullets:
        bullet_lines = "\n".join(f"• *{b.label}:* {b.text}" for b in card.bullets)
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": bullet_lines}})
    blocks.append(
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Swipe Right (Approve)", "emoji": True},
                    "style": "primary",
                    "action_id": "radar_swipe_right",
                    "value": card.card_id,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Swipe Up (Escalate)", "emoji": True},
                    "action_id": "radar_swipe_up",
                    "value": card.card_id,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Swipe Left (Reject)", "emoji": True},
                    "style": "danger",
                    "action_id": "radar_swipe_left",
                    "value": card.card_id,
                },
            ],
        }
    )
    return {"blocks": blocks}


def render_radar_html(card: RadarCard) -> str:
    """Render a 5-Swipe-Card Radar card as XSS-safe HTML."""
    card_id = html.escape(card.card_id, quote=True)
    title = html.escape(card.title, quote=True)
    summary = html.escape(card.summary, quote=True)
    category = html.escape(card.category, quote=True)
    risk = html.escape(card.risk_tier.value, quote=True)
    week = html.escape(card.week_id, quote=True)
    rec = html.escape(card.recommended_swipe.value, quote=True)
    bullets_html = "".join(
        f"<li><strong>{html.escape(b.label, quote=True)}:</strong> "
        f"{html.escape(b.text, quote=True)}</li>"
        for b in card.bullets
    )
    list_block = f"<ul>{bullets_html}</ul>" if bullets_html else ""
    return (
        f'<article class="radar-card" data-card-id="{card_id}" data-position="{card.position}" data-risk="{risk}">'
        f"<header><h3>Radar {card.position}/5: {title}</h3>"
        f'<div class="meta"><span>Week: <code>{week}</code></span> '
        f"<span>Category: <code>{category}</code></span> "
        f"<span>Recommended: <strong>{rec}</strong></span></div></header>"
        f"<p>{summary}</p>"
        f"{list_block}"
        f"</article>"
    )


def render_approval_card(
    card: ApprovalCard,
    output_format: CardOutputFormat,
) -> str | dict[str, Any]:
    """Dispatch ApprovalCard rendering to Markdown, Slack Block Kit JSON, or HTML."""
    if output_format == CardOutputFormat.MARKDOWN:
        return render_approval_markdown(card)
    if output_format == CardOutputFormat.SLACK_BLOCKS:
        return render_approval_slack_blocks(card)
    return render_approval_html(card)


def render_radar_card(
    card: RadarCard,
    output_format: CardOutputFormat,
) -> str | dict[str, Any]:
    """Dispatch RadarCard rendering to Markdown, Slack Block Kit JSON, or HTML."""
    if output_format == CardOutputFormat.MARKDOWN:
        return render_radar_markdown(card)
    if output_format == CardOutputFormat.SLACK_BLOCKS:
        return render_radar_slack_blocks(card)
    return render_radar_html(card)


def render_radar_deck_markdown(deck: RadarDeck) -> str:
    """Render all cards in a weekly RadarDeck as Markdown."""
    sections = [render_radar_markdown(card) for card in deck.cards]
    return "\n\n---\n\n".join(sections)


def render_radar_deck_slack_blocks(deck: RadarDeck) -> dict[str, Any]:
    """Render all cards in a weekly RadarDeck as combined Slack Block Kit JSON."""
    combined_blocks: list[dict[str, Any]] = []
    for idx, card in enumerate(deck.cards):
        if idx > 0:
            combined_blocks.append({"type": "divider"})
        card_payload = render_radar_slack_blocks(card)
        card_blocks = card_payload["blocks"]
        if isinstance(card_blocks, list):
            combined_blocks.extend(card_blocks)
    return {"blocks": combined_blocks}


def render_radar_deck_html(deck: RadarDeck) -> str:
    """Render all cards in a weekly RadarDeck as an HTML section."""
    week = html.escape(deck.week_id, quote=True)
    inner = "".join(render_radar_html(card) for card in deck.cards)
    return f'<section class="radar-deck" data-week="{week}">{inner}</section>'
