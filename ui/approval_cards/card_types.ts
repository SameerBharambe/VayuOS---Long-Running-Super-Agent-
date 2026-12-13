/**
 * Strict TypeScript contracts for 80% ASD-STE100 5-bullet approval cards
 * and 5-Swipe-Card Radar cards across Markdown, Slack Block Kit, and HTML.
 */

export type RiskTier = "low" | "medium" | "high" | "critical";

export type SwipeDirection = "right" | "up" | "left";

export type CardOutputFormat = "markdown" | "slack_blocks" | "html";

export type BulletKind = "action" | "target" | "impact" | "risk" | "fallback";

export interface ApprovalBullet {
  readonly kind: BulletKind;
  readonly label: string;
  readonly text: string;
}

export type FiveBullets = readonly [
  ApprovalBullet,
  ApprovalBullet,
  ApprovalBullet,
  ApprovalBullet,
  ApprovalBullet,
];

export interface ApprovalCard {
  readonly cardId: string;
  readonly requestId: string;
  readonly tenantId: string;
  readonly sessionId: string;
  readonly toolName: string;
  readonly title: string;
  readonly riskTier: RiskTier;
  readonly bullets: FiveBullets;
  readonly ste100Score: number;
  readonly expiresAtEpoch?: number;
}

export interface RadarCard {
  readonly cardId: string;
  readonly weekId: string;
  readonly position: 1 | 2 | 3 | 4 | 5;
  readonly title: string;
  readonly summary: string;
  readonly category: string;
  readonly riskTier: RiskTier;
  readonly recommendedSwipe: SwipeDirection;
  readonly bullets: readonly ApprovalBullet[];
  readonly metadata?: Readonly<Record<string, string>>;
}

export interface RadarDeck {
  readonly weekId: string;
  readonly maxCards: 5;
  readonly cards: readonly RadarCard[];
}

export interface SwipeDecision {
  readonly cardId: string;
  readonly direction: SwipeDirection;
  readonly operatorId: string;
  readonly weekId: string;
  readonly note?: string;
  readonly swipedAtIso: string;
}

export interface SlackTextObject {
  readonly type: "plain_text" | "mrkdwn";
  readonly text: string;
  readonly emoji?: boolean;
}

export interface SlackButtonElement {
  readonly type: "button";
  readonly text: SlackTextObject;
  readonly action_id: string;
  readonly value: string;
  readonly style?: "primary" | "danger";
}

export interface SlackHeaderBlock {
  readonly type: "header";
  readonly text: SlackTextObject;
}

export interface SlackSectionBlock {
  readonly type: "section";
  readonly text?: SlackTextObject;
  readonly fields?: readonly SlackTextObject[];
}

export interface SlackContextBlock {
  readonly type: "context";
  readonly elements: readonly SlackTextObject[];
}

export interface SlackActionsBlock {
  readonly type: "actions";
  readonly elements: readonly SlackButtonElement[];
}

export interface SlackDividerBlock {
  readonly type: "divider";
}

export type SlackBlock =
  | SlackHeaderBlock
  | SlackSectionBlock
  | SlackContextBlock
  | SlackActionsBlock
  | SlackDividerBlock;

export interface SlackBlockKitPayload {
  readonly blocks: readonly SlackBlock[];
}

export interface RenderedCardOutput {
  readonly format: CardOutputFormat;
  readonly markdown?: string;
  readonly html?: string;
  readonly slackBlocks?: SlackBlockKitPayload;
}
