"""Agent Console API: trace inspector, plugin registry, approval queue, and router bar."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from memory.quarantine_manager import QuarantineManager
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from runtime.approval_queue import ApprovalQueue
from runtime.builtin_plugins import build_default_registry
from runtime.identity import AgentIdentity
from runtime.model_router import UnifiedModelRouter
from runtime.otel_exporter import OtelExporter
from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import PolicyGuard, SandboxConfig
from runtime.trace_store import TraceStep, TraceStore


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
        self.policy_guard = (
            policy_guard
            if policy_guard is not None
            else PolicyGuard(
                SandboxConfig(
                    allowed_egress_hosts=["api.example.com", "localhost", "127.0.0.1"],
                )
            )
        )
        self.router = router if router is not None else UnifiedModelRouter.from_env()
        self.otel_exporter = OtelExporter()
        self._exported_steps: set[tuple[str, int]] = set()
        if local_only is None:
            env_flag = os.environ.get("VAYUOS_LOCAL_ONLY", "1").strip().lower()
            self.local_only = env_flag not in {"0", "false", "no"}
        else:
            self.local_only = local_only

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
            "active_provider": (
                {"name": active_local["name"], "model": active_local["model"], "is_local": True}
                if active_local is not None
                else None
            ),
            "local_providers": description["local_providers"],
            "cloud_fallback_configured": cloud is not None,
            "cloud_fallback": cloud,
            "latest_trace_id": latest_trace_id,
            "budget": {
                "used_tokens": used_tokens,
                "max_tokens": self.identity.max_tokens_per_trace,
                "used_cost_usd": used_cost,
                "max_cost_usd": self.identity.max_cost_usd_per_trace,
                "identity": self.identity.model_dump(mode="json"),
            },
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "identity": self.identity.model_dump(mode="json"),
            "traces": [summary.model_dump(mode="json") for summary in self.trace_views()],
            "plugins": self.plugin_views(),
            "approvals": self.approval_views(),
            "router": self.router_view(),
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
    """Update the console local_only privacy indicator."""

    model_config = ConfigDict(extra="forbid")

    local_only: bool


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
        console_state.local_only = payload.local_only
        return console_state.router_view()

    @router.post("/demo/run")
    async def run_demo_trace() -> dict[str, Any]:
        console_state.record_demo_results()
        return console_state.snapshot()

    @router.post("/demo/approval")
    async def run_demo_approval() -> dict[str, Any]:
        console_state.request_demo_approval()
        return console_state.snapshot()

    return router
