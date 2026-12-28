/**
 * Strict TypeScript contracts for the `/agent-console/*` API that powers the
 * dsh + OpenShell style Agent Console (trace inspector, registry, approvals).
 */

export type PolicyDecisionLabel = "ALLOW" | "DENY" | "AWAIT_APPROVAL";
export type ExecutionModeLabel = "PLAN" | "APPROVE" | "AUTO";
export type SignatureAlgorithmLabel = "ed25519" | "hmac-sha256";
export type BreakerStateLabel = "CLOSED" | "OPEN" | "HALF_OPEN";
export type DataTierLabel =
  | "local"
  | "local_proxy"
  | "free_cloud_logged"
  | "free_cloud_no_train"
  | "paid_zero_train";
export type ModelTierLabel = "heavy" | "balanced" | "fast";
export type ApprovalStatusLabel = "PENDING" | "APPROVED" | "DENIED";
export type TraceStatusLabel =
  | "ok"
  | "denied"
  | "awaiting_approval"
  | "error"
  | "abstained"
  | "budget_exceeded"
  | "disabled";

export interface TokenUsageView {
  readonly prompt_tokens: number;
  readonly completion_tokens: number;
  readonly total_tokens: number;
}

export interface CitationRefView {
  readonly source_id: string;
  readonly source_type: string;
  readonly page: number | null;
  readonly bbox: readonly number[] | null;
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly source_kind: "user_stated" | "document" | "agent_inference" | null;
}

export interface AgentIdentityView {
  readonly agent_id: string;
  readonly tenant_id: string;
  readonly scopes: readonly string[];
  readonly max_tokens_per_trace: number;
  readonly max_cost_usd_per_trace: number;
}

export interface McpSpanView {
  readonly method_name: string;
  readonly session_id: string | null;
  readonly protocol_version: string | null;
  readonly server_name: string | null;
}

export interface TraceStepView {
  readonly trace_id: string;
  readonly turn: number;
  readonly step: number;
  readonly plugin_name: string;
  readonly started_at: string;
  readonly duration_ms: number;
  readonly read_only: boolean;
  readonly policy_decision: PolicyDecisionLabel;
  readonly model_id: string | null;
  readonly token_usage: TokenUsageView;
  readonly cost_usd: number;
  readonly status: TraceStatusLabel;
  readonly error: string | null;
  readonly input: Readonly<Record<string, unknown>>;
  readonly output: Readonly<Record<string, unknown>>;
  readonly citation_refs: readonly CitationRefView[];
  readonly agent: AgentIdentityView | null;
  readonly mcp: McpSpanView | null;
  readonly execution_mode: ExecutionModeLabel;
  readonly risk_id: string | null;
  readonly provider_id: string | null;
  readonly tier: ModelTierLabel | null;
  readonly data_tier: DataTierLabel | null;
  readonly fallback_used: boolean;
  readonly tokens_saved: number;
  readonly token_saver_stats: Readonly<Record<string, number>> | null;
  readonly prev_hash: string | null;
  readonly entry_hash: string | null;
  readonly signature: string | null;
  readonly signature_algorithm: SignatureAlgorithmLabel | null;
}

export interface TraceSummaryView {
  readonly trace_id: string;
  readonly created_at: string;
  readonly updated_at: string;
  readonly step_count: number;
  readonly total_tokens: number;
  readonly total_cost_usd: number;
  readonly policies: readonly PolicyDecisionLabel[];
  readonly steps: readonly TraceStepView[];
}

export interface PluginView {
  readonly name: string;
  readonly version: string;
  readonly capabilities: readonly string[];
  readonly read_only: boolean;
  readonly capability_badge: "READ-ONLY" | "WRITE";
  readonly action: string;
  readonly enabled: boolean;
  readonly breaker_state: BreakerStateLabel;
  readonly consecutive_failures: number;
  readonly failure_threshold: number;
  readonly retry_in_seconds: number | null;
  readonly input_schema: Readonly<Record<string, unknown>>;
  readonly output_schema: Readonly<Record<string, unknown>>;
  readonly is_mcp: boolean;
}

export interface ApprovalEntryView {
  readonly approval_id: string;
  readonly trace_id: string;
  readonly turn: number;
  readonly step: number;
  readonly plugin_name: string;
  readonly action: string;
  readonly reason: string;
  readonly payload_preview: Readonly<Record<string, unknown>>;
  readonly status: ApprovalStatusLabel;
  readonly consumed: boolean;
  readonly created_at: string;
  readonly decided_by: string | null;
  readonly decided_at: string | null;
}

export interface BudgetMeterView {
  readonly used_tokens: number;
  readonly max_tokens: number;
  readonly used_cost_usd: number;
  readonly max_cost_usd: number;
  readonly identity: AgentIdentityView;
}

export interface ProviderSummaryView {
  readonly name: string;
  readonly model: string;
  readonly is_local: boolean;
}

export interface ProviderPoolEntryView {
  readonly provider_id: string;
  readonly base_url: string;
  readonly data_tier: DataTierLabel;
  readonly models: Readonly<Record<string, string>>;
  readonly priority: number;
  readonly configured: boolean;
  readonly breaker_state: BreakerStateLabel;
  readonly consecutive_failures: number;
  readonly retry_in_seconds: number | null;
  readonly rpm_limit: number;
  readonly rate_limit_429_count: number;
  readonly is_loopback: boolean;
}

export interface TokenSaverSummaryView {
  readonly requests: number;
  readonly original_chars: number;
  readonly compressed_chars: number;
  readonly saved_chars: number;
  readonly saved_pct: number;
  readonly tokens_saved: number;
}

export interface RouterView {
  readonly local_only: boolean;
  readonly allow_logged_free_tier: boolean;
  readonly token_saver: boolean;
  readonly active_provider: ProviderSummaryView | null;
  readonly local_providers: readonly ProviderSummaryView[];
  readonly cloud_fallback_configured: boolean;
  readonly cloud_fallback: ProviderSummaryView | null;
  readonly providers: readonly ProviderPoolEntryView[];
  readonly tiers: Readonly<Record<ModelTierLabel, Readonly<Record<string, string>>>>;
  readonly token_saver_stats: TokenSaverSummaryView;
  readonly latest_trace_id: string | null;
  readonly budget: BudgetMeterView;
}

export interface RouterSettingsRequest {
  readonly local_only?: boolean;
  readonly allow_logged_free_tier?: boolean;
  readonly token_saver?: boolean;
}

export interface AgentConsoleSnapshot {
  readonly identity: AgentIdentityView;
  readonly traces: readonly TraceSummaryView[];
  readonly plugins: readonly PluginView[];
  readonly approvals: readonly ApprovalEntryView[];
  readonly router: RouterView;
  readonly execution_mode: ExecutionModeLabel;
  readonly execution_modes: readonly ExecutionModeLabel[];
  readonly ghost_mode: boolean;
  readonly ghost_otel_export: boolean;
  readonly checkpoints: readonly CheckpointView[];
  readonly skills: readonly SkillView[];
  readonly security_scorecard: SecurityScorecardView;
  readonly otel: {
    readonly service_name: string;
    readonly conventions: readonly string[];
    readonly enabled: boolean;
    readonly endpoint: string;
    readonly sdk_installed: boolean;
    readonly initialized: boolean;
    readonly exported_spans: number;
    readonly error: string | null;
  };
}

export interface ApprovalDecisionRequest {
  readonly trace_id: string;
  readonly step: number;
  readonly approved: boolean;
  readonly decided_by: string;
}

export interface CheckpointView {
  readonly thread_id: string;
  readonly checkpoint_id: string;
  readonly step_index: number;
  readonly stage_name: string;
  readonly created_at: string;
  readonly parent_checkpoint_id: string | null;
  readonly trace_id: string | null;
}

export interface CategoryScoreView {
  readonly category: string;
  readonly passed: number;
  readonly total: number;
  readonly pass_rate: number;
}

export interface RiskCoverageView {
  readonly cases: number;
  readonly passed: number;
  readonly categories: readonly string[];
}

export interface GoldenScorecardView {
  readonly total_cases: number;
  readonly passed_cases: number;
  readonly overall_pass_rate: number;
  readonly categories: readonly CategoryScoreView[];
  readonly owasp_risk_coverage: Readonly<Record<string, number>>;
  readonly meets_thresholds: boolean;
}

export interface RedteamScorecardView {
  readonly total_cases: number;
  readonly passed_cases: number;
  readonly overall_pass_rate: number;
  readonly categories: readonly CategoryScoreView[];
  readonly owasp_risk_coverage: Readonly<Record<string, RiskCoverageView>>;
  readonly security_invariants_met: boolean;
  readonly meets_thresholds: boolean;
}

export interface RiskEventView {
  readonly trace_id: string;
  readonly step: number;
  readonly plugin_name: string;
  readonly risk_id: string;
  readonly policy_decision: PolicyDecisionLabel;
  readonly status: TraceStatusLabel;
}

export interface SecurityScorecardView {
  readonly golden: GoldenScorecardView;
  readonly redteam: RedteamScorecardView;
  readonly risk_events: readonly RiskEventView[];
}

export interface SkillView {
  readonly name: string;
  readonly description: string;
  readonly allowed_plugins: readonly string[];
  readonly read_only: boolean;
  readonly attached: boolean;
  readonly path: string;
  readonly instructions: string;
}

export interface VerificationReportView {
  readonly trace_id: string;
  readonly valid: boolean;
  readonly algorithm: string;
  readonly checked_steps: number;
  readonly broken_at_step: number | null;
  readonly reason: string | null;
}

export interface ExecutionModeRequest {
  readonly mode: ExecutionModeLabel;
}

export interface GhostModeRequest {
  readonly ghost_mode: boolean;
}

export interface CheckpointActionRequest {
  readonly thread_id: string;
  readonly checkpoint_id: string;
  readonly action: "resume" | "replay";
  readonly approval_granted: boolean | null;
}

export const AGENT_CONSOLE_ENDPOINTS = {
  state: "/agent-console/state",
  pluginToggle: (pluginName: string): string =>
    `/agent-console/plugins/${encodeURIComponent(pluginName)}/toggle`,
  approvalDecision: "/agent-console/approvals/decide",
  localOnlyToggle: "/agent-console/router/local-only",
  routerSettings: "/agent-console/router/local-only",
  demoRun: "/agent-console/demo/run",
  demoApproval: "/agent-console/demo/approval",
  executionMode: "/agent-console/execution-mode",
  ghostMode: "/agent-console/ghost-mode",
  verifyTrace: (traceId: string): string =>
    `/agent-console/traces/${encodeURIComponent(traceId)}/verify`,
  checkpoints: "/agent-console/checkpoints",
  checkpointReplay: "/agent-console/checkpoints/replay",
  ghostPurge: "/agent-console/ghost/purge",
  skillAttach: "/agent-console/skills/attach",
} as const;
