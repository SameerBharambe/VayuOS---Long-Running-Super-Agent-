"""Minimal plugin contract, registry, and policy-wrapped trace-emitting execution."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from runtime.policy_guard import PolicyDecision, PolicyGuard
from runtime.trace_store import (
    CitationRef,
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


class PluginContext(BaseModel):
    """Execution context passed to every plugin."""

    trace_id: str
    turn: int = 1
    step: int = 1
    tenant_id: str = "default"
    model_id: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    metadata: dict[str, Any] = Field(default_factory=dict)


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


class PluginDescriptor(BaseModel):
    """Inspection descriptor for a registered plugin, including JSON schemas."""

    name: str
    version: str
    capabilities: list[str]
    read_only: bool
    action: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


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


class PluginRegistry:
    """Single registry that policy-checks, validates, and traces every plugin call."""

    def __init__(self) -> None:
        self._plugins: dict[str, VayuPlugin] = {}

    def register(self, plugin: VayuPlugin) -> PluginDescriptor:
        """Register a plugin, rejecting duplicate names or empty contracts."""
        name = plugin.name.strip()
        if not name:
            raise ValueError("Plugin name must not be empty.")
        if name in self._plugins:
            raise ValueError(f"Plugin {name!r} is already registered.")
        if not plugin.capabilities:
            raise ValueError(f"Plugin {name!r} must declare at least one capability.")
        if not plugin.version.strip():
            raise ValueError(f"Plugin {name!r} must declare a version.")
        self._plugins[name] = plugin
        return self._descriptor(plugin)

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
        plugin = self._plugins.get(name)
        if plugin is None:
            raise PluginNotFoundError(f"Unknown plugin: {name!r}")
        return plugin

    def names(self) -> list[str]:
        """Return registered plugin names in registration order."""
        return list(self._plugins)

    def describe(self) -> list[PluginDescriptor]:
        """Return inspection descriptors for every registered plugin."""
        return [self._descriptor(plugin) for plugin in self._plugins.values()]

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
        tenant_id: str = "default",
        context_metadata: Mapping[str, Any] | None = None,
    ) -> PluginExecution:
        """Policy-check, execute, validate, and trace one plugin call."""
        plugin = self.get(plugin_name)
        tid = trace_id or uuid4().hex
        step_number = trace_store.next_step(tid)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        usage = token_usage if token_usage is not None else TokenUsage()
        input_snapshot = redact_dict(payload)

        def _finish(
            *,
            status: TraceStatus,
            decision: Literal["ALLOW", "DENY", "AWAIT_APPROVAL"],
            output: dict[str, Any] | None = None,
            citation_refs: list[CitationRef] | None = None,
            error: str | None = None,
            read_only: bool = plugin.read_only,
        ) -> PluginExecution:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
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
                input=input_snapshot,
                output=redact_dict(output) if output is not None else {},
                citation_refs=list(citation_refs or []),
                status=status,
                error=error,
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

        verdict = policy_guard.evaluate(
            plugin.name,
            read_only=plugin.read_only,
            action=plugin.action,
            payload=payload,
            approval_granted=approval_granted,
            trace_id=tid,
        )
        if verdict.decision is PolicyDecision.DENY:
            return _finish(
                status="denied",
                decision="DENY",
                error=verdict.reason,
                read_only=verdict.read_only,
            )
        if verdict.decision is PolicyDecision.AWAIT_APPROVAL:
            return _finish(
                status="awaiting_approval",
                decision="AWAIT_APPROVAL",
                error=verdict.reason,
                read_only=verdict.read_only,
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
            tenant_id=tenant_id,
            model_id=model_id,
            token_usage=usage,
            metadata=dict(context_metadata or {}),
        )
        try:
            result = plugin.execute(ctx, validated_input)
        except Exception as exc:  # noqa: BLE001
            return _finish(
                status="error",
                decision="ALLOW",
                error=f"{type(exc).__name__}: {exc}",
            )

        try:
            validated_output = plugin.output_schema.model_validate(result.output)
        except ValidationError as exc:
            return _finish(
                status="error",
                decision="ALLOW",
                error=f"Output schema validation failed: {exc}",
            )

        output_dict = validated_output.model_dump(mode="json")
        status: TraceStatus = "abstained" if result.status == "abstained" else "ok"
        return _finish(
            status=status,
            decision="ALLOW",
            output=output_dict,
            citation_refs=result.citation_refs,
        )
