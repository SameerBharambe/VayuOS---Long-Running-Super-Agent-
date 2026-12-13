"""Unified FastAPI `/api/v1/*` router exposing all runtime, policy, eval, compliance, and billing engines."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from billing.outcome_ledger import OutcomeEvent, OutcomeLedger, QuotaExceededError
from compliance.erasure_manager import CascadingErasureManager, InMemoryStoreAdapter
from eval.harness_benchmark import (
    HarnessComparisonReport,
    HarnessProfile,
    HarnessRunResult,
    evaluate_harness_matrix,
)
from eval.ope_and_tree_distiller import EpisodeRecord, OPEReport, verify_three_estimator_ope_gate
from gateway.invite_auth import create_invite_token
from ontology.taint_tracker import ProvenanceEnvelope, TaintLevel, TaintViolationError
from runtime.agent_factory import (
    AgentFactory,
    AgentSpawnRequest,
    CreatorSession,
    PrivilegeEscalationError,
    SpawnedAgentSpec,
)
from runtime.spec_compiler import SpecCompiler
from runtime.verified_router import RoutingDecision, TaskSignals, VerifiedRouter

REPO_ROOT_DIR: Final[Path] = Path(__file__).resolve().parent.parent


class SpawnAgentPayload(BaseModel):
    """Request body for spawning an OAuth-scoped ephemeral agent."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    oauth_scopes: list[str] = Field(default_factory=list)
    hawcx_device_verified: bool = False
    agent_name: str = Field(min_length=1)
    requested_tools: list[str] = Field(default_factory=list)
    ttl_hours: float = Field(default=24.0, gt=0.0)
    max_depth: int = Field(default=1, ge=0, le=2)
    dollar_ceiling: float = Field(default=50.0, ge=0.0)


class CompileSpecPayload(BaseModel):
    """Request body for Intent-to-Pack 4-file compilation."""

    model_config = ConfigDict(extra="forbid")

    domain_id: str = Field(min_length=1)
    plain_english_goal: str = Field(min_length=1)
    connected_tools: list[str] = Field(default_factory=list)
    owner_handle: str = Field(min_length=1)
    max_auto_dollar_limit: float = Field(default=50.0, ge=0.0)


class PolicyEvaluatePayload(BaseModel):
    """Request body verifying IFC taint separation before privileged tool execution."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    privileged_fields: list[str] = Field(default_factory=list)
    trusted_args: dict[str, Any] = Field(default_factory=dict)
    external_args: dict[str, Any] = Field(default_factory=dict)
    human_approved: bool = False


class EraseTenantPayload(BaseModel):
    """Request body triggering 5-store cascading tenant erasure."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)


class RecordBillingPayload(BaseModel):
    """Request body recording verified outcome billing events."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    outcome_type: str = Field(min_length=1)
    verified: bool = True
    tokens_used: int = Field(default=0, ge=0)
    usd_cost: float = Field(default=0.0, ge=0.0)
    outcome_value_usd: float = Field(default=0.0, ge=0.0)


class OPEEvaluatePayload(BaseModel):
    """Request body evaluating candidate policy via DM, DR, and SNIPS estimators."""

    model_config = ConfigDict(extra="forbid")

    episodes: list[dict[str, Any]]
    baseline_value: float | None = None
    legacy_recovery_error: float | None = Field(default=None, ge=0.0, le=1.0)


class HarnessBenchmarkPayload(BaseModel):
    """Request body evaluating cross-model and cross-harness pass@1 lift."""

    model_config = ConfigDict(extra="forbid")

    runs: list[HarnessRunResult] | None = None


class CreateInvitePayload(BaseModel):
    """Request body generating a signed `/portal?invite=...` link scoped to one org."""

    model_config = ConfigDict(extra="forbid")

    org_id: str = Field(min_length=1, max_length=64)
    ttl_hours: float = Field(default=24.0, gt=0.0, le=720.0)
    label: str = Field(default="client-preview", min_length=1, max_length=80)


def _discover_local_skills() -> dict[str, list[str]]:
    ecc_dir = REPO_ROOT_DIR / "vendor" / "ecc"
    agents_dir = REPO_ROOT_DIR / ".agents" / "skills"
    ecc_files = (
        sorted(p.relative_to(REPO_ROOT_DIR).as_posix() for p in ecc_dir.rglob("*") if p.is_file())
        if ecc_dir.is_dir()
        else []
    )
    agent_skills = (
        sorted(p.relative_to(REPO_ROOT_DIR).as_posix() for p in agents_dir.rglob("SKILL.md"))
        if agents_dir.is_dir()
        else []
    )
    return {"vendor_ecc": ecc_files, "workspace_skills": agent_skills}


def create_api_v1_router(*, signing_secret: str | None = None) -> APIRouter:
    """Create the `/api/v1` router binding all core VayuOS subsystems cleanly."""
    resolved_secret = signing_secret or os.environ.get(
        "HITL_SIGNING_SECRET",
        "dev-change-in-prod-32bytes-minimum",
    )
    router = APIRouter(prefix="/api/v1", tags=["v1"])
    factory = AgentFactory()
    verified_router = VerifiedRouter()
    erasure_manager = CascadingErasureManager(
        adapters={
            name: InMemoryStoreAdapter(name)
            for name in ("supermemory", "graphiti", "wiki", "langfuse", "mooncake_kv")
        }
    )
    outcome_ledger = OutcomeLedger()

    @router.get("/directory")
    async def get_system_directory() -> dict[str, Any]:
        skills = _discover_local_skills()
        return {
            "brand": "VayuOS",
            "version": "0.7.0",
            "endpoints": [
                "GET /api/v1/directory",
                "POST /api/v1/agents/spawn",
                "POST /api/v1/specs/compile",
                "POST /api/v1/router/evaluate",
                "POST /api/v1/policy/evaluate",
                "POST /api/v1/compliance/erase",
                "POST /api/v1/billing/record",
                "POST /api/v1/eval/ope",
                "POST /api/v1/harness/benchmark",
                "POST /api/v1/invites/create",
                "GET /org/profiles",
                "GET /workspace/state",
                "POST /workspace/mcps/auth",
                "GET /workspace/files",
                "GET /workspace/file/read",
                "GET /workspace/reviews",
                "POST /workspace/terminal/exec",
                "POST /workspace/side/ask",
                "POST /approvals/request",
                "POST /approvals/decide",
                "POST /radar/swipe",
                "GET /.well-known/agent.json",
                "POST /a2a/tasks",
                "POST /webhooks/github",
                "POST /webhooks/slack",
                "POST /webhooks/stripe",
                "POST /webhooks/twilio",
                "GET /healthz",
            ],
            "skills": skills,
            "harness_profiles": [p.value for p in HarnessProfile],
        }

    @router.post("/agents/spawn", response_model=SpawnedAgentSpec)
    async def spawn_scoped_agent(payload: SpawnAgentPayload) -> SpawnedAgentSpec:
        creator = CreatorSession(
            tenant_id=payload.tenant_id,
            user_id=payload.user_id,
            session_id=payload.session_id,
            oauth_scopes=frozenset(payload.oauth_scopes),
            hawcx_device_verified=payload.hawcx_device_verified,
        )
        req = AgentSpawnRequest(
            agent_name=payload.agent_name,
            requested_tools=payload.requested_tools,
            ttl_hours=payload.ttl_hours,
            max_depth=payload.max_depth,
            dollar_ceiling=payload.dollar_ceiling,
        )
        try:
            return factory.spawn(creator, req)
        except PrivilegeEscalationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @router.post("/specs/compile")
    async def compile_domain_spec(payload: CompileSpecPayload) -> dict[str, Any]:
        compiled = SpecCompiler.compile_intent(
            domain_id=payload.domain_id,
            plain_english_goal=payload.plain_english_goal,
            connected_tools=payload.connected_tools,
            owner_handle=payload.owner_handle,
            max_auto_dollar_limit=payload.max_auto_dollar_limit,
        )
        return {
            "domain_id": compiled.domain_id,
            "ste100_contract_bullets": compiled.ste100_contract_bullets,
            "files": compiled.to_files_dict(),
        }

    @router.post("/router/evaluate", response_model=RoutingDecision)
    async def evaluate_router(signals: TaskSignals) -> RoutingDecision:
        return verified_router.route(signals)

    @router.post("/policy/evaluate")
    async def evaluate_taint_policy(payload: PolicyEvaluatePayload) -> dict[str, Any]:
        trusted_env = ProvenanceEnvelope.tag_internal(payload.trusted_args)
        external_env = ProvenanceEnvelope.tag_external(payload.external_args)
        merged_payload = {**trusted_env.payload, **external_env.payload}
        merged_taint = {
            **{k: TaintLevel.TRUSTED_INTERNAL for k in trusted_env.payload},
            **{k: TaintLevel.UNTRUSTED_EXTERNAL for k in external_env.payload},
        }
        merged = ProvenanceEnvelope(payload=merged_payload, field_taint=merged_taint)
        try:
            merged.assert_clean_args(
                set(payload.privileged_fields),
                human_approved=payload.human_approved,
            )
        except TaintViolationError as exc:
            return {
                "tool_name": payload.tool_name,
                "allowed": False,
                "status": "blocked_by_policy",
                "tainted_fields": exc.tainted_fields,
                "reason": str(exc),
            }
        return {
            "tool_name": payload.tool_name,
            "allowed": True,
            "status": "allowed",
            "tainted_fields": [],
            "reason": "Clean TRUSTED_INTERNAL or human-approved arguments.",
        }

    @router.post("/compliance/erase")
    async def erase_tenant_data(payload: EraseTenantPayload) -> dict[str, Any]:
        receipt = erasure_manager.purge_tenant(payload.tenant_id)
        return receipt.model_dump(mode="json")

    @router.post("/billing/record")
    async def record_billing_outcome(payload: RecordBillingPayload) -> dict[str, Any]:
        event = OutcomeEvent(
            tenant_id=payload.tenant_id,
            agent_id=payload.agent_id,
            run_id=payload.run_id,
            outcome_type=payload.outcome_type,
            verified=payload.verified,
            tokens_used=payload.tokens_used,
            usd_cost=payload.usd_cost,
            outcome_value_usd=payload.outcome_value_usd,
        )
        try:
            saved = outcome_ledger.record_outcome(event)
        except QuotaExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=str(exc),
            ) from exc
        return saved.model_dump(mode="json")

    @router.post("/eval/ope", response_model=OPEReport)
    async def evaluate_ope_gate(payload: OPEEvaluatePayload) -> OPEReport:
        episodes = [EpisodeRecord(**ep) for ep in payload.episodes]
        return verify_three_estimator_ope_gate(
            episodes,
            baseline_value=payload.baseline_value,
            legacy_recovery_error=payload.legacy_recovery_error,
        )

    @router.post("/harness/benchmark", response_model=HarnessComparisonReport)
    async def run_harness_benchmark(payload: HarnessBenchmarkPayload) -> HarnessComparisonReport:
        runs = payload.runs or [
            HarnessRunResult(
                task_id="tbench-01",
                model_alias="gemini/gemini-2.5-pro",
                harness_profile=HarnessProfile.BARE_MODEL,
                passed=False,
                tokens_used=18400,
                latency_ms=4200.0,
                cost_usd=0.052,
            ),
            HarnessRunResult(
                task_id="tbench-02",
                model_alias="gemini/gemini-2.5-pro",
                harness_profile=HarnessProfile.BARE_MODEL,
                passed=True,
                tokens_used=14200,
                latency_ms=3600.0,
                cost_usd=0.041,
            ),
            HarnessRunResult(
                task_id="tbench-01",
                model_alias="gemini/gemini-2.5-pro",
                harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
                passed=True,
                tokens_used=7100,
                latency_ms=2150.0,
                cost_usd=0.019,
                used_lsp_semantics=True,
                used_headroom_compression=True,
                used_ecc_subagents=True,
                used_reflexion_loop_breaker=True,
            ),
            HarnessRunResult(
                task_id="tbench-02",
                model_alias="gemini/gemini-2.5-pro",
                harness_profile=HarnessProfile.FULL_VAYUOS_HARNESS,
                passed=True,
                tokens_used=6400,
                latency_ms=1900.0,
                cost_usd=0.017,
                used_lsp_semantics=True,
                used_headroom_compression=True,
                used_ecc_subagents=True,
                used_reflexion_loop_breaker=True,
            ),
        ]
        return evaluate_harness_matrix(runs)

    @router.post("/invites/create")
    async def issue_client_invite(payload: CreateInvitePayload) -> dict[str, Any]:
        token, claims = create_invite_token(
            payload.org_id,
            resolved_secret,
            ttl_hours=payload.ttl_hours,
            label=payload.label,
        )
        return {
            "org_id": claims.org_id,
            "invite_token": token,
            "portal_path": f"/portal?invite={token}",
            "expires_at": claims.exp,
            "label": claims.label,
        }

    return router
