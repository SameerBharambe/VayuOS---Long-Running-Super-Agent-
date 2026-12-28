"""Agent Console API: trace inspector, plugin registry, approval queue, and router bar."""

from __future__ import annotations

import copy
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from memory.quarantine_manager import QuarantineManager
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.approval_queue import ApprovalQueue
from runtime.builtin_plugins import build_default_registry
from runtime.checkpoint_store import CheckpointStore
from runtime.identity import AgentIdentity
from runtime.model_router import UnifiedModelRouter
from runtime.otel_exporter import OtelExporter
from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import (
    EXECUTION_MODES,
    ExecutionMode,
    PolicyGuard,
    SandboxConfig,
)
from runtime.skills_loader import (
    SkillDefinition,
    SkillLoadError,
    default_skills_dir,
    discover_skills,
    load_skill,
)
from runtime.trace_store import TraceStep, TraceStore
from runtime.trace_verifier import VerificationReport, verify_trace_chain


class TraceStepView(BaseModel):
    """Trace step with rendered policy badge, usage, citations, and MCP metadata."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    turn: int
    step: int
    plugin_name: str
    started_at: datetime
    duration_ms: float
    read_only: bool
    policy_decision: str
    model_id: str | None = None
    token_usage: dict[str, int]
    cost_usd: float = 0.0
    status: str
    error: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    citation_refs: list[dict[str, Any]] = Field(default_factory=list)
    agent: dict[str, Any] | None = None
    mcp: dict[str, Any] | None = None
    execution_mode: str = "APPROVE"
    risk_id: str | None = None
    provider_id: str | None = None
    tier: str | None = None
    data_tier: str | None = None
    fallback_used: bool = False
    tokens_saved: int = 0
    token_saver_stats: dict[str, Any] | None = None
    prev_hash: str | None = None
    entry_hash: str | None = None
    signature: str | None = None
    signature_algorithm: str | None = None


class TraceSummary(BaseModel):
    """Trace-level summary rendered in the console timeline."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    created_at: datetime
    updated_at: datetime
    step_count: int
    total_tokens: int
    total_cost_usd: float
    policies: list[str]
    steps: list[TraceStepView]


_EVAL_SCORECARD_CACHE: dict[str, Any] | None = None


def _cached_eval_scorecards() -> dict[str, Any]:
    """Run the real local golden and red-team evals once per process and cache them."""
    global _EVAL_SCORECARD_CACHE
    if _EVAL_SCORECARD_CACHE is None:
        from eval.agent_golden_eval import run_golden_eval
        from eval.redteam_asi_eval import run_redteam_eval

        golden = run_golden_eval().model_dump(mode="json")
        redteam = run_redteam_eval().model_dump(mode="json")
        _EVAL_SCORECARD_CACHE = {
            "golden": {
                "total_cases": golden["total_cases"],
                "passed_cases": golden["passed_cases"],
                "overall_pass_rate": golden["overall_pass_rate"],
                "categories": golden["categories"],
                "owasp_risk_coverage": golden["owasp_risk_coverage"],
                "meets_thresholds": golden["meets_thresholds"],
            },
            "redteam": {
                "total_cases": redteam["total_cases"],
                "passed_cases": redteam["passed_cases"],
                "overall_pass_rate": redteam["overall_pass_rate"],
                "categories": redteam["categories"],
                "owasp_risk_coverage": redteam["owasp_risk_coverage"],
                "security_invariants_met": redteam["security_invariants_met"],
                "meets_thresholds": redteam["meets_thresholds"],
            },
        }
    return _EVAL_SCORECARD_CACHE


class AgentConsoleState:
    """In-memory Agent Console backend wired to the real registry and trace store."""

    def __init__(
        self,
        *,
        registry: PluginRegistry | None = None,
        trace_store: TraceStore | None = None,
        policy_guard: PolicyGuard | None = None,
        approval_queue: ApprovalQueue | None = None,
        router: UnifiedModelRouter | None = None,
        identity: AgentIdentity | None = None,
        local_only: bool | None = None,
        ghost_mode: bool = False,
        execution_mode: ExecutionMode | None = None,
        skills_dir: str | Path | None = None,
        allow_logged_free_tier: bool = False,
        token_saver: bool = True,
    ) -> None:
        self.approval_queue = approval_queue if approval_queue is not None else ApprovalQueue()
        self.trace_store = trace_store if trace_store is not None else TraceStore()
        self.identity = (
            identity
            if identity is not None
            else AgentIdentity(
                agent_id="console-operator",
                tenant_id="acme",
                scopes=["*"],
                max_tokens_per_trace=20_000,
                max_cost_usd_per_trace=2.0,
            )
        )
        if registry is None:
            supermemory = SupermemoryStore()
            graphiti = GraphitiTemporalStore()
            quarantine = QuarantineManager()
            supermemory.add_memory(
                self.identity.tenant_id,
                "Hybrid retrieval uses BM25 with reciprocal rank fusion and Graphiti as_of edges.",
                kind="note",
            )
            self.registry = build_default_registry(
                supermemory=supermemory,
                graphiti=graphiti,
                quarantine_manager=quarantine,
            )
            self.registry.approval_queue = self.approval_queue
        else:
            self.registry = registry
            if self.registry.approval_queue is None:
                self.registry.approval_queue = self.approval_queue
        self.skills_dir = Path(skills_dir) if skills_dir is not None else default_skills_dir()
        self.available_skills: list[SkillDefinition] = discover_skills(self.skills_dir)
        self.policy_guard = (
            policy_guard
            if policy_guard is not None
            else PolicyGuard(
                SandboxConfig(
                    allowed_egress_hosts=["api.example.com", "localhost", "127.0.0.1"],
                )
            )
        )
        self.execution_mode: ExecutionMode = (
            execution_mode if execution_mode is not None else self.policy_guard.execution_mode
        )
        self.policy_guard.execution_mode = self.execution_mode
        self.checkpoint_store = CheckpointStore.in_memory()
        self.router = router if router is not None else UnifiedModelRouter.from_env()
        self.otel_exporter = OtelExporter()
        self._exported_steps: set[tuple[str, int]] = set()
        env_ghost_otel = os.environ.get("VAYUOS_GHOST_OTEL_EXPORT", "0").strip().lower()
        self.ghost_otel_export: bool = env_ghost_otel in {"1", "true", "yes"}
        self._base_emit_via_sdk: bool = bool(self.otel_exporter.emit_via_sdk)
        if local_only is None:
            env_flag = os.environ.get("VAYUOS_LOCAL_ONLY", "1").strip().lower()
            self.local_only = env_flag not in {"0", "false", "no"}
        else:
            self.local_only = local_only
        self.allow_logged_free_tier = bool(allow_logged_free_tier)
        self.token_saver = bool(token_saver)
        self.ghost_mode = False
        if ghost_mode:
            self.set_ghost_mode(True)

    def set_execution_mode(self, mode: ExecutionMode) -> None:
        """Switch PLAN / APPROVE / AUTO for the policy guard and future runs."""
        if mode not in EXECUTION_MODES:
            raise ValueError(f"Invalid execution mode {mode!r}")
        self.execution_mode = mode
        self.policy_guard.execution_mode = mode

    def set_router_settings(
        self,
        *,
        local_only: bool | None = None,
        allow_logged_free_tier: bool | None = None,
        token_saver: bool | None = None,
    ) -> None:
        """Update the console router toggles without restarting the state object."""
        if local_only is not None:
            self.local_only = bool(local_only)
        if allow_logged_free_tier is not None:
            self.allow_logged_free_tier = bool(allow_logged_free_tier)
        if token_saver is not None:
            self.token_saver = bool(token_saver)

    def set_ghost_mode(self, enabled: bool) -> None:
        """Toggle zero-disk Ghost Mode; OTel outbound export is skipped unless opted in."""
        self.ghost_mode = bool(enabled)
        self.trace_store.set_ghost_mode(self.ghost_mode)
        self.otel_exporter.emit_via_sdk = self._base_emit_via_sdk and (
            not self.ghost_mode or self.ghost_otel_export
        )

    def purge_ghost_session(self, trace_id: str) -> bool:
        """Wipe an ephemeral ghost session from traces, approvals, OTel, checkpoints."""
        removed = self.trace_store.purge(trace_id)
        self.approval_queue.purge_trace(trace_id)
        self.otel_exporter.purge_trace(trace_id)
        self.checkpoint_store.purge_thread(trace_id)
        self._exported_steps = {
            key for key in self._exported_steps if key[0] != trace_id
        }
        return removed

    def verify_trace(self, trace_id: str) -> VerificationReport:
        """Verify the hash chain and signatures of one in-memory trace."""
        steps = self.trace_store.steps(trace_id)
        if not steps:
            raise KeyError(f"Unknown trace_id: {trace_id!r}")
        if self.trace_store.signer is None:
            return VerificationReport(
                valid=False,
                algorithm="unknown",
                checked_steps=0,
                broken_at_step=None,
                reason="Trace store signing is disabled.",
            )
        return verify_trace_chain(steps, signer=self.trace_store.signer)

    def checkpoint_list(self) -> list[dict[str, Any]]:
        """Return every checkpoint known to the console with stage and trace ids."""
        items: list[dict[str, Any]] = []
        for thread_id in self.checkpoint_store.thread_ids():
            for checkpoint in self.checkpoint_store.list_checkpoints(thread_id):
                items.append(
                    {
                        "thread_id": checkpoint.thread_id,
                        "checkpoint_id": checkpoint.checkpoint_id,
                        "step_index": checkpoint.step_index,
                        "stage_name": checkpoint.stage_name,
                        "created_at": checkpoint.created_at.isoformat(),
                        "parent_checkpoint_id": checkpoint.parent_checkpoint_id,
                        "trace_id": checkpoint.state.get("trace_id"),
                    }
                )
        return items

    def attach_skill(self, name: str) -> SkillDefinition:
        """Load a skill from disk and attach it to the registry (idempotent)."""
        for skill in self.registry.skills():
            if skill.name == name:
                return skill
        skill = load_skill(name, self.skills_dir)
        self.registry.attach_skill(skill)
        if all(existing.name != skill.name for existing in self.available_skills):
            self.available_skills.append(skill)
        return skill

    def skill_views(self) -> list[dict[str, Any]]:
        """Return discovered and attached skills with real attachment state."""
        attached = {skill.name for skill in self.registry.skills()}
        views: list[dict[str, Any]] = []
        seen: set[str] = set()
        for skill in [*self.available_skills, *self.registry.skills()]:
            if skill.name in seen:
                continue
            seen.add(skill.name)
            views.append(
                {
                    "name": skill.name,
                    "description": skill.description,
                    "allowed_plugins": skill.allowed_plugins,
                    "read_only": skill.read_only,
                    "attached": skill.name in attached,
                    "path": skill.path,
                    "instructions": skill.instructions,
                }
            )
        return views

    def run_checkpoint_action(
        self,
        *,
        thread_id: str,
        checkpoint_id: str,
        action: Literal["resume", "replay"] = "replay",
        approval_granted: bool | None = None,
    ) -> dict[str, Any]:
        """Resume or replay a MemoryLoop thread from a saved checkpoint."""
        from runtime.memory_loop import MemoryLoop

        loop = MemoryLoop(
            registry=self.registry,
            trace_store=self.trace_store,
            policy_guard=self.policy_guard,
            checkpoint_store=self.checkpoint_store,
            ghost_mode=self.ghost_mode,
            execution_mode=self.execution_mode,
        )
        if action == "resume":
            result = loop.resume(
                thread_id, checkpoint_id, approval_granted=approval_granted
            )
        else:
            result = loop.replay_from(
                thread_id, checkpoint_id, approval_granted=approval_granted
            )
        new_trace_id = result.trace_id
        if self.trace_store.steps(new_trace_id):
            self._export_trace(new_trace_id)
        return {
            "trace_id": result.trace_id,
            "status": result.status,
            "answer": result.answer,
            "abstained": result.abstained,
            "grounded": result.grounded,
            "persisted": result.persisted,
            "execution_mode": result.execution_mode,
            "ghost_mode": result.ghost_mode,
            "thread_id": result.thread_id,
            "checkpoint_ids": result.checkpoint_ids,
        }

    def _export_trace(self, trace_id: str) -> None:
        """Mirror new trace steps to OTel spans once (no-op duplicates skipped)."""
        for step in self.trace_store.steps(trace_id):
            key = (trace_id, step.step)
            if key in self._exported_steps:
                continue
            self.otel_exporter.export_step(step)
            self._exported_steps.add(key)

    def record_demo_results(self) -> PluginExecution:
        """Run the real memory loop to seed the trace inspector with a completed trace."""
        from runtime.memory_loop import MemoryLoop

        loop = MemoryLoop(
            registry=self.registry,
            trace_store=self.trace_store,
            policy_guard=self.policy_guard,
            checkpoint_store=self.checkpoint_store,
            ghost_mode=self.ghost_mode,
            execution_mode=self.execution_mode,
        )
        trace_id = f"console-{int(datetime.now(UTC).timestamp() * 1000)}"
        result = loop.run(
            query="BM25 RRF Graphiti",
            trace_id=trace_id,
            approval_granted=True,
            identity=self.identity,
        )
        self._export_trace(trace_id)
        return result.executions[-1]

    def request_demo_approval(self) -> PluginExecution:
        """Trigger a real paused Skyvern write action that lands in the approval queue."""
        trace_id = f"approval-{int(datetime.now(UTC).timestamp() * 1000)}"
        execution = self.registry.execute(
            "browser_automation",
            {
                "action": "act",
                "url": "https://api.example.com/checkout",
                "prompt": "Submit the staged vendor payment form.",
            },
            trace_store=self.trace_store,
            policy_guard=self.policy_guard,
            trace_id=trace_id,
            identity=self.identity,
            execution_mode=self.execution_mode,
        )
        self._export_trace(trace_id)
        return execution

    def trace_views(self) -> list[TraceSummary]:
        summaries: list[TraceSummary] = []
        for trace_id in reversed(self.trace_store.trace_ids()):
            trace = self.trace_store.get_trace(trace_id)
            usage = self.trace_store.usage(trace_id)
            summaries.append(
                TraceSummary(
                    trace_id=trace.trace_id,
                    created_at=trace.created_at,
                    updated_at=trace.updated_at,
                    step_count=len(trace.steps),
                    total_tokens=usage.total_tokens,
                    total_cost_usd=usage.cost_usd,
                    policies=list(dict.fromkeys(step.policy_decision for step in trace.steps)),
                    steps=[_step_view(step) for step in trace.steps],
                )
            )
        return summaries

    def plugin_views(self) -> list[dict[str, Any]]:
        views: list[dict[str, Any]] = []
        for runtime_status in self.registry.runtime_status():
            descriptor = runtime_status.descriptor
            views.append(
                {
                    "name": descriptor.name,
                    "version": descriptor.version,
                    "capabilities": descriptor.capabilities,
                    "read_only": descriptor.read_only,
                    "capability_badge": "READ-ONLY" if descriptor.read_only else "WRITE",
                    "action": descriptor.action,
                    "enabled": runtime_status.enabled,
                    "breaker_state": runtime_status.breaker.state.value,
                    "consecutive_failures": runtime_status.breaker.consecutive_failures,
                    "failure_threshold": runtime_status.breaker.failure_threshold,
                    "retry_in_seconds": runtime_status.breaker.retry_in_seconds,
                    "input_schema": descriptor.input_schema,
                    "output_schema": descriptor.output_schema,
                    "is_mcp": any(cap == "mcp" for cap in descriptor.capabilities),
                }
            )
        return views

    def approval_views(self) -> list[dict[str, Any]]:
        return [entry.model_dump(mode="json") for entry in self.approval_queue.list_all()]

    def router_view(self) -> dict[str, Any]:
        latest_trace_id = self.trace_store.trace_ids()[-1] if self.trace_store.trace_ids() else None
        usage = (
            self.trace_store.usage(latest_trace_id)
            if latest_trace_id is not None
            else None
        )
        used_tokens = usage.total_tokens if usage is not None else 0
        used_cost = usage.cost_usd if usage is not None else 0.0
        description = self.router.describe()
        active_local = description["local_providers"][0] if description["local_providers"] else None
        cloud = description["cloud_fallback"]
        return {
            "local_only": self.local_only,
            "allow_logged_free_tier": self.allow_logged_free_tier,
            "token_saver": self.token_saver,
            "active_provider": (
                {"name": active_local["name"], "model": active_local["model"], "is_local": True}
                if active_local is not None
                else None
            ),
            "local_providers": description["local_providers"],
            "cloud_fallback_configured": cloud is not None,
            "cloud_fallback": cloud,
            "providers": description.get("providers", []),
            "tiers": description.get("tiers", {}),
            "token_saver_stats": description.get("token_saver", {}),
            "latest_trace_id": latest_trace_id,
            "budget": {
                "used_tokens": used_tokens,
                "max_tokens": self.identity.max_tokens_per_trace,
                "used_cost_usd": used_cost,
                "max_cost_usd": self.identity.max_cost_usd_per_trace,
                "identity": self.identity.model_dump(mode="json"),
            },
        }

    def security_scorecard(self) -> dict[str, Any]:
        """Return real local golden/red-team eval scores plus tagged risk trace events."""
        cards = copy.deepcopy(_cached_eval_scorecards())
        risk_events: list[dict[str, Any]] = []
        for trace_id in self.trace_store.trace_ids():
            for step in self.trace_store.steps(trace_id):
                if step.risk_id is None:
                    continue
                risk_events.append(
                    {
                        "trace_id": trace_id,
                        "step": step.step,
                        "plugin_name": step.plugin_name,
                        "risk_id": step.risk_id,
                        "policy_decision": step.policy_decision,
                        "status": step.status,
                    }
                )
        return {**cards, "risk_events": risk_events}

    def snapshot(self) -> dict[str, Any]:
        return {
            "identity": self.identity.model_dump(mode="json"),
            "traces": [summary.model_dump(mode="json") for summary in self.trace_views()],
            "plugins": self.plugin_views(),
            "approvals": self.approval_views(),
            "router": self.router_view(),
            "execution_mode": self.execution_mode,
            "execution_modes": list(EXECUTION_MODES),
            "ghost_mode": self.ghost_mode,
            "ghost_otel_export": self.ghost_otel_export,
            "checkpoints": self.checkpoint_list(),
            "skills": self.skill_views(),
            "security_scorecard": self.security_scorecard(),
            "otel": {
                "service_name": self.otel_exporter.service_name,
                "conventions": ["gen_ai.*", "mcp.*", "vayu.*"],
                **self.otel_exporter.sdk_status(),
            },
        }


def _step_view(step: TraceStep) -> TraceStepView:
    return TraceStepView(
        trace_id=step.trace_id,
        turn=step.turn,
        step=step.step,
        plugin_name=step.plugin_name,
        started_at=step.started_at,
        duration_ms=step.duration_ms,
        read_only=step.read_only,
        policy_decision=step.policy_decision,
        model_id=step.model_id,
        token_usage=step.token_usage.model_dump(mode="json"),
        cost_usd=step.cost_usd,
        status=step.status,
        error=step.error,
        input=step.input,
        output=step.output,
        citation_refs=[ref.model_dump(mode="json") for ref in step.citation_refs],
        agent=step.agent.model_dump(mode="json") if step.agent is not None else None,
        mcp=step.mcp.model_dump(mode="json") if step.mcp is not None else None,
        execution_mode=step.execution_mode,
        risk_id=step.risk_id,
        provider_id=step.provider_id,
        tier=step.tier,
        data_tier=step.data_tier,
        fallback_used=step.fallback_used,
        tokens_saved=step.tokens_saved,
        token_saver_stats=step.token_saver_stats,
        prev_hash=step.prev_hash,
        entry_hash=step.entry_hash,
        signature=step.signature,
        signature_algorithm=step.signature_algorithm,
    )


class PluginToggleRequest(BaseModel):
    """Enable or disable one plugin in the registry."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool


class ApprovalDecisionRequest(BaseModel):
    """Approve-once or deny one paused AWAIT_APPROVAL action."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)
    step: int = Field(ge=1)
    approved: bool
    decided_by: str = Field(default="console-operator", min_length=1, max_length=120)


class LocalOnlyToggleRequest(BaseModel):
    """Update one or more console router toggles (local_only, logged tier, token saver)."""

    model_config = ConfigDict(extra="forbid")

    local_only: bool | None = None
    allow_logged_free_tier: bool | None = None
    token_saver: bool | None = None


class ExecutionModeRequest(BaseModel):
    """Switch the console execution mode between PLAN, APPROVE, and AUTO."""

    model_config = ConfigDict(extra="forbid")

    mode: ExecutionMode


class GhostModeRequest(BaseModel):
    """Toggle zero-disk Ghost Mode for the console."""

    model_config = ConfigDict(extra="forbid")

    ghost_mode: bool


class CheckpointActionRequest(BaseModel):
    """Resume or replay a MemoryLoop thread from a saved checkpoint."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1)
    checkpoint_id: str = Field(min_length=1)
    action: Literal["resume", "replay"] = "replay"
    approval_granted: bool | None = None


class GhostPurgeRequest(BaseModel):
    """Wipe one ghost session from all in-memory console buffers."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)


class SkillAttachRequest(BaseModel):
    """Attach one discovered Markdown skill to the console registry."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)


def create_agent_console_router(state: AgentConsoleState | None = None) -> APIRouter:
    """Create `/agent-console/*` endpoints for the operator console UI."""
    console_state = state if state is not None else AgentConsoleState()
    router = APIRouter(prefix="/agent-console", tags=["agent-console"])

    @router.get("/state")
    async def get_console_state() -> dict[str, Any]:
        return console_state.snapshot()

    @router.post("/plugins/{plugin_name}/toggle")
    async def toggle_plugin(plugin_name: str, payload: PluginToggleRequest) -> dict[str, Any]:
        try:
            console_state.registry.set_enabled(plugin_name, payload.enabled)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown plugin: {plugin_name}",
            ) from exc
        return console_state.snapshot()

    @router.post("/approvals/decide")
    async def decide_approval(payload: ApprovalDecisionRequest) -> dict[str, Any]:
        try:
            entry = console_state.approval_queue.decide(
                payload.trace_id,
                payload.step,
                approved=payload.approved,
                decided_by=payload.decided_by,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        return {"approval": entry.model_dump(mode="json"), **console_state.snapshot()}

    @router.post("/router/local-only")
    async def toggle_local_only(payload: LocalOnlyToggleRequest) -> dict[str, Any]:
        console_state.set_router_settings(
            local_only=payload.local_only,
            allow_logged_free_tier=payload.allow_logged_free_tier,
            token_saver=payload.token_saver,
        )
        return console_state.router_view()

    @router.post("/demo/run")
    async def run_demo_trace() -> dict[str, Any]:
        console_state.record_demo_results()
        return console_state.snapshot()

    @router.post("/demo/approval")
    async def run_demo_approval() -> dict[str, Any]:
        console_state.request_demo_approval()
        return console_state.snapshot()

    @router.post("/execution-mode")
    async def set_execution_mode(payload: ExecutionModeRequest) -> dict[str, Any]:
        console_state.set_execution_mode(payload.mode)
        return console_state.snapshot()

    @router.post("/ghost-mode")
    async def set_ghost_mode(payload: GhostModeRequest) -> dict[str, Any]:
        console_state.set_ghost_mode(payload.ghost_mode)
        return console_state.snapshot()

    @router.post("/traces/{trace_id}/verify")
    async def verify_trace(trace_id: str) -> dict[str, Any]:
        try:
            report = console_state.verify_trace(trace_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return {"trace_id": trace_id, **report.model_dump(mode="json")}

    @router.get("/checkpoints")
    async def list_checkpoints() -> dict[str, Any]:
        return {"checkpoints": console_state.checkpoint_list()}

    @router.post("/checkpoints/replay")
    async def replay_checkpoint(payload: CheckpointActionRequest) -> dict[str, Any]:
        try:
            result = console_state.run_checkpoint_action(
                thread_id=payload.thread_id,
                checkpoint_id=payload.checkpoint_id,
                action=payload.action,
                approval_granted=payload.approval_granted,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return {"result": result, **console_state.snapshot()}

    @router.post("/ghost/purge")
    async def purge_ghost(payload: GhostPurgeRequest) -> dict[str, Any]:
        purged = console_state.purge_ghost_session(payload.trace_id)
        return {"purged": purged, **console_state.snapshot()}

    @router.post("/skills/attach")
    async def attach_skill(payload: SkillAttachRequest) -> dict[str, Any]:
        try:
            console_state.attach_skill(payload.name)
        except SkillLoadError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return console_state.snapshot()

    return router
