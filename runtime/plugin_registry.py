"""Plugin contract, registry, resilience, budgets, and policy-wrapped trace execution."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from runtime.approval_queue import ApprovalQueue
from runtime.identity import AgentIdentity
from runtime.policy_guard import (
    EXECUTION_MODES,
    ExecutionMode,
    PolicyDecision,
    PolicyGuard,
)
from runtime.resilience import (
    BreakerSnapshot,
    BreakerState,
    CircuitBreaker,
    StepTimeoutError,
    run_with_timeout,
)
from runtime.skills_loader import SkillDefinition
from runtime.trace_store import (
    CitationRef,
    McpSpanContext,
    TokenUsage,
    TraceStatus,
    TraceStep,
    TraceStore,
    redact_dict,
)


class PluginNotFoundError(KeyError):
    """Raised when a plugin name is not registered."""


class PluginResult(BaseModel):
    """Return value of a plugin execute call."""

    output: dict[str, Any] = Field(default_factory=dict)
    citation_refs: list[CitationRef] = Field(default_factory=list)
    status: Literal["ok", "abstained"] = "ok"
    risk_id: str | None = None


class PluginContext(BaseModel):
    """Execution context passed to every plugin."""

    trace_id: str
    turn: int = 1
    step: int = 1
    tenant_id: str = "default"
    model_id: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    metadata: dict[str, Any] = Field(default_factory=dict)
    identity: AgentIdentity | None = None


class VayuPlugin(ABC):
    """Minimal plugin contract shared by every VayuOS capability."""

    name: str
    version: str
    capabilities: tuple[str, ...]
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    read_only: bool = True
    action: str = "read"

    @abstractmethod
    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        """Run the plugin on a schema-validated payload."""
        ...

    def trace_context(self) -> McpSpanContext | None:
        """Optional MCP span context attached to trace steps for this plugin."""
        return None

    def unload(self) -> None:
        """Optional cleanup hook called when this plugin is unregistered."""
        return None


class PluginDescriptor(BaseModel):
    """Inspection descriptor for a registered plugin, including JSON schemas."""

    name: str
    version: str
    capabilities: list[str]
    read_only: bool
    action: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class PluginRuntimeStatus(BaseModel):
    """Live registry state for one plugin: enablement and circuit breaker."""

    descriptor: PluginDescriptor
    enabled: bool = True
    breaker: BreakerSnapshot


class PluginExecution(BaseModel):
    """Result and trace step produced by one registry-wrapped plugin execution."""

    trace_id: str
    plugin_name: str
    status: TraceStatus
    policy_decision: Literal["ALLOW", "DENY", "AWAIT_APPROVAL"]
    output: dict[str, Any] | None = None
    citation_refs: list[CitationRef] = Field(default_factory=list)
    error: str | None = None
    step: TraceStep


@dataclass
class _PluginEntry:
    plugin: VayuPlugin
    breaker: CircuitBreaker
    enabled: bool = True
    timeout_seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class PluginRegistry:
    """Single registry that policy-checks, validates, and traces every plugin call."""

    def __init__(
        self,
        *,
        approval_queue: ApprovalQueue | None = None,
        default_step_timeout_seconds: float = 30.0,
        breaker_failure_threshold: int = 3,
        breaker_cooldown_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if default_step_timeout_seconds <= 0:
            raise ValueError("default_step_timeout_seconds must be > 0")
        self.approval_queue = approval_queue
        self.default_step_timeout_seconds = default_step_timeout_seconds
        self.breaker_failure_threshold = breaker_failure_threshold
        self.breaker_cooldown_seconds = breaker_cooldown_seconds
        self._clock = clock
        self._entries: dict[str, _PluginEntry] = {}
        self._skills: dict[str, SkillDefinition] = {}

    def register(
        self, plugin: VayuPlugin, *, step_timeout_seconds: float | None = None
    ) -> PluginDescriptor:
        """Register a plugin, rejecting duplicate names or empty contracts."""
        name = plugin.name.strip()
        if not name:
            raise ValueError("Plugin name must not be empty.")
        if name in self._entries:
            raise ValueError(f"Plugin {name!r} is already registered.")
        if not plugin.capabilities:
            raise ValueError(f"Plugin {name!r} must declare at least one capability.")
        if not plugin.version.strip():
            raise ValueError(f"Plugin {name!r} must declare a version.")
        if step_timeout_seconds is not None and step_timeout_seconds <= 0:
            raise ValueError("step_timeout_seconds must be > 0")
        self._entries[name] = _PluginEntry(
            plugin=plugin,
            breaker=CircuitBreaker(
                name,
                failure_threshold=self.breaker_failure_threshold,
                cooldown_seconds=self.breaker_cooldown_seconds,
                clock=self._clock,
            ),
            timeout_seconds=step_timeout_seconds,
        )
        return self._descriptor(plugin)

    def unregister(self, name: str) -> bool:
        """Remove a plugin and all per-plugin state (schema, breaker, enablement)."""
        entry = self._entries.pop(name, None)
        if entry is None:
            return False
        try:
            entry.plugin.unload()
        finally:
            entry.extra.clear()
        return True

    def set_enabled(self, name: str, enabled: bool) -> PluginDescriptor:
        """Enable or disable a registered plugin for future executions."""
        entry = self._entries.get(name)
        if entry is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        entry.enabled = enabled
        return self._descriptor(entry.plugin)

    def is_enabled(self, name: str) -> bool:
        """Return True if a registered plugin is enabled."""
        entry = self._entries.get(name)
        if entry is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        return entry.enabled

    def breaker_state(self, name: str) -> BreakerState:
        """Return the live circuit breaker state for a registered plugin."""
        entry = self._entries.get(name)
        if entry is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        return entry.breaker.state

    def breaker_snapshot(self, name: str) -> BreakerSnapshot:
        """Return the circuit breaker snapshot for a registered plugin."""
        entry = self._entries.get(name)
        if entry is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        return entry.breaker.snapshot()

    def runtime_status(self) -> list[PluginRuntimeStatus]:
        """Return descriptor, enablement, and breaker state for every plugin."""
        return [
            PluginRuntimeStatus(
                descriptor=self._descriptor(entry.plugin),
                enabled=entry.enabled,
                breaker=entry.breaker.snapshot(),
            )
            for entry in self._entries.values()
        ]

    @staticmethod
    def _descriptor(plugin: VayuPlugin) -> PluginDescriptor:
        return PluginDescriptor(
            name=plugin.name,
            version=plugin.version,
            capabilities=list(plugin.capabilities),
            read_only=plugin.read_only,
            action=plugin.action,
            input_schema=plugin.input_schema.model_json_schema(),
            output_schema=plugin.output_schema.model_json_schema(),
        )

    def get(self, name: str) -> VayuPlugin:
        """Return a registered plugin or raise PluginNotFoundError."""
        entry = self._entries.get(name)
        if entry is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        return entry.plugin

    def names(self) -> list[str]:
        """Return registered plugin names in registration order."""
        return list(self._entries)

    def describe(self) -> list[PluginDescriptor]:
        """Return inspection descriptors for every registered plugin."""
        return [self._descriptor(entry.plugin) for entry in self._entries.values()]

    def attach_skill(self, skill: SkillDefinition) -> SkillDefinition:
        """Attach a Markdown skill whose allowed plugins are all registered."""
        if skill.name in self._skills:
            raise ValueError(f"Skill {skill.name!r} is already attached.")
        unknown = [name for name in skill.allowed_plugins if name not in self._entries]
        if unknown:
            raise ValueError(f"Skill {skill.name!r} references unknown plugins: {unknown}")
        self._skills[skill.name] = skill
        return skill

    def has_skill(self, name: str) -> bool:
        """Return True when a skill with this name is attached."""
        return name in self._skills

    def skills(self) -> list[SkillDefinition]:
        """Return attached skills in attachment order."""
        return list(self._skills.values())

    def execute(
        self,
        plugin_name: str,
        payload: Mapping[str, Any],
        *,
        trace_store: TraceStore,
        policy_guard: PolicyGuard,
        trace_id: str | None = None,
        turn: int = 1,
        approval_granted: bool = False,
        model_id: str | None = None,
        token_usage: TokenUsage | None = None,
        cost_usd: float = 0.0,
        tenant_id: str | None = None,
        identity: AgentIdentity | None = None,
        context_metadata: Mapping[str, Any] | None = None,
        timeout_seconds: float | None = None,
        execution_mode: ExecutionMode | None = None,
        router_meta: Mapping[str, Any] | None = None,
        drift_meta: Mapping[str, Any] | None = None,
    ) -> PluginExecution:
        """Check enablement, budgets, breaker, and policy, then execute and trace."""
        entry = _require_entry(self._entries, plugin_name)
        plugin = entry.plugin
        mode: ExecutionMode = (
            execution_mode if execution_mode is not None else policy_guard.execution_mode
        )
        if mode not in EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_mode {mode!r}; expected one of {EXECUTION_MODES}"
            )
        tid = trace_id or uuid4().hex
        step_number = trace_store.next_step(tid)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        usage = token_usage if token_usage is not None else TokenUsage()
        effective_tenant = (
            identity.tenant_id if identity is not None else (tenant_id or "default")
        )
        input_snapshot = redact_dict(payload)
        mcp_context = plugin.trace_context()

        def _finish(
            *,
            status: TraceStatus,
            decision: Literal["ALLOW", "DENY", "AWAIT_APPROVAL"],
            output: dict[str, Any] | None = None,
            citation_refs: list[CitationRef] | None = None,
            error: str | None = None,
            read_only: bool = plugin.read_only,
            risk_id: str | None = None,
        ) -> PluginExecution:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            meta = dict(router_meta or {})
            saver_stats = meta.get("token_saver_stats")
            drift = dict(drift_meta or {})
            raw_milestones = drift.get("milestones")
            drift_milestones = (
                {str(key): bool(value) for key, value in raw_milestones.items()}
                if isinstance(raw_milestones, Mapping)
                else {}
            )
            raw_stability = drift.get("stability_score")
            step = TraceStep(
                trace_id=tid,
                turn=turn,
                step=step_number,
                plugin_name=plugin.name,
                started_at=started_at,
                duration_ms=duration_ms,
                read_only=read_only,
                policy_decision=decision,
                model_id=model_id,
                token_usage=usage,
                cost_usd=max(cost_usd, 0.0),
                input=input_snapshot,
                output=redact_dict(output) if output is not None else {},
                citation_refs=list(citation_refs or []),
                status=status,
                error=error,
                agent=identity,
                mcp=mcp_context,
                execution_mode=mode,
                risk_id=risk_id,
                provider_id=str(meta["provider_id"]) if meta.get("provider_id") else None,
                tier=str(meta["tier"]) if meta.get("tier") else None,
                data_tier=str(meta["data_tier"]) if meta.get("data_tier") else None,
                fallback_used=bool(meta.get("fallback_used", False)),
                tokens_saved=int(meta.get("tokens_saved", 0) or 0),
                token_saver_stats=(
                    redact_dict(saver_stats)
                    if isinstance(saver_stats, Mapping)
                    else None
                ),
                drift_type=drift.get("drift_type"),
                drift_action=drift.get("drift_action"),
                stability_score=(
                    float(raw_stability) if raw_stability is not None else None
                ),
                drift_anchor=(
                    str(drift["drift_anchor"]) if drift.get("drift_anchor") else None
                ),
                milestones=drift_milestones,
            )
            trace_store.append(step)
            return PluginExecution(
                trace_id=tid,
                plugin_name=plugin.name,
                status=status,
                policy_decision=decision,
                output=output,
                citation_refs=list(citation_refs or []),
                error=error,
                step=step,
            )

        if not entry.enabled:
            return _finish(
                status="disabled",
                decision="DENY",
                error=f"Plugin {plugin.name!r} is disabled.",
            )

        prior_usage = trace_store.usage(tid)
        if identity is not None:
            projected_tokens = prior_usage.total_tokens + usage.total_tokens
            projected_cost = round(prior_usage.cost_usd + max(cost_usd, 0.0), 8)
            if (
                projected_tokens > identity.max_tokens_per_trace
                or projected_cost > identity.max_cost_usd_per_trace
            ):
                return _finish(
                    status="budget_exceeded",
                    decision="DENY",
                    error=(
                        "Trace budget exceeded: "
                        f"tokens {projected_tokens}/{identity.max_tokens_per_trace}, "
                        f"cost ${projected_cost:.6f}/${identity.max_cost_usd_per_trace:.6f}."
                    ),
                    risk_id="ASI08",
                )

        if not entry.breaker.allow():
            snapshot = entry.breaker.snapshot()
            return _finish(
                status="error",
                decision="DENY",
                error=(
                    f"Circuit breaker OPEN for plugin {plugin.name!r}; "
                    f"retry in {snapshot.retry_in_seconds or 0.0:.2f}s."
                ),
            )

        verdict = policy_guard.evaluate(
            plugin.name,
            read_only=plugin.read_only,
            action=plugin.action,
            payload=payload,
            approval_granted=approval_granted,
            trace_id=tid,
            identity=identity,
            execution_mode=mode,
        )
        if verdict.decision is PolicyDecision.DENY:
            return _finish(
                status="denied",
                decision="DENY",
                error=verdict.reason,
                read_only=verdict.read_only,
                risk_id=verdict.risk_id,
            )
        if verdict.decision is PolicyDecision.AWAIT_APPROVAL:
            if self.approval_queue is not None:
                self.approval_queue.enqueue(
                    trace_id=tid,
                    turn=turn,
                    step=step_number,
                    plugin_name=plugin.name,
                    action=verdict.action,
                    reason=verdict.reason,
                    payload_preview=input_snapshot,
                )
            return _finish(
                status="awaiting_approval",
                decision="AWAIT_APPROVAL",
                error=verdict.reason,
                read_only=verdict.read_only,
                risk_id=verdict.risk_id,
            )

        try:
            validated_input = plugin.input_schema.model_validate(dict(payload))
        except ValidationError as exc:
            return _finish(
                status="error",
                decision="ALLOW",
                error=f"Input schema validation failed: {exc}",
            )

        ctx = PluginContext(
            trace_id=tid,
            turn=turn,
            step=step_number,
            tenant_id=effective_tenant,
            model_id=model_id,
            token_usage=usage,
            metadata=dict(context_metadata or {}),
            identity=identity,
        )
        step_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else (entry.timeout_seconds or self.default_step_timeout_seconds)
        )
        try:
            result = run_with_timeout(
                lambda: plugin.execute(ctx, validated_input), step_timeout
            )
        except StepTimeoutError as exc:
            entry.breaker.record_failure()
            return _finish(status="error", decision="ALLOW", error=str(exc))
        except Exception as exc:  # noqa: BLE001
            entry.breaker.record_failure()
            return _finish(
                status="error",
                decision="ALLOW",
                error=f"{type(exc).__name__}: {exc}",
            )

        try:
            validated_output = plugin.output_schema.model_validate(result.output)
        except ValidationError as exc:
            entry.breaker.record_failure()
            return _finish(
                status="error",
                decision="ALLOW",
                error=f"Output schema validation failed: {exc}",
            )

        entry.breaker.record_success()
        output_dict = validated_output.model_dump(mode="json")
        status: TraceStatus = "abstained" if result.status == "abstained" else "ok"
        return _finish(
            status=status,
            decision="ALLOW",
            output=output_dict,
            citation_refs=result.citation_refs,
            risk_id=result.risk_id,
        )


def _require_entry(entries: dict[str, _PluginEntry], name: str) -> _PluginEntry:
    entry = entries.get(name)
    if entry is None:
        raise PluginNotFoundError(f"Unknown plugin: {name!r}")
    return entry
