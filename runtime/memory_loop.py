"""Four-stage MemoryLoop: retrieve -> act/abstain -> reflect -> maintain with traces."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import PolicyGuard
from runtime.trace_store import ExecutionTrace, TraceStep, TraceStore


class MemoryLoopResult(BaseModel):
    """Outcome of one four-stage memory loop run."""

    trace_id: str
    answer: str = ""
    abstained: bool = False
    grounded: bool = False
    persisted: bool = False
    executions: list[PluginExecution] = Field(default_factory=list)
    steps: list[TraceStep] = Field(default_factory=list)
    trace: ExecutionTrace


class MemoryLoop:
    """Orchestrates the four plugin-backed stages and records one complete trace."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        trace_store: TraceStore,
        policy_guard: PolicyGuard,
    ) -> None:
        self.registry = registry
        self.trace_store = trace_store
        self.policy_guard = policy_guard

    def run(
        self,
        *,
        query: str,
        tenant_id: str = "default",
        as_of: datetime | None = None,
        trace_id: str | None = None,
        turn: int = 1,
        approval_granted: bool = False,
        limit: int = 5,
    ) -> MemoryLoopResult:
        """Run retrieve -> act/abstain -> reflect -> maintain and return the full trace."""
        tid = trace_id or uuid4().hex
        executions: list[PluginExecution] = []

        def _run(plugin_name: str, payload: dict[str, object], *, approve: bool = False) -> PluginExecution:
            execution = self.registry.execute(
                plugin_name,
                payload,
                trace_store=self.trace_store,
                policy_guard=self.policy_guard,
                trace_id=tid,
                turn=turn,
                approval_granted=approve,
                tenant_id=tenant_id,
            )
            executions.append(execution)
            return execution

        retrieve = _run(
            "as_of_retrieval",
            {
                "query": query,
                "tenant_id": tenant_id,
                "as_of": as_of,
                "limit": limit,
            },
        )
        if retrieve.status != "ok":
            return self._result(tid, executions, answer="", abstained=True)

        retrieve_out = retrieve.output or {}
        citations_json = [
            citation.model_dump(mode="json") for citation in retrieve.citation_refs
        ]
        act = _run(
            "memory_act",
            {
                "query": query,
                "entries": retrieve_out.get("entries", []),
                "edges": retrieve_out.get("edges", []),
                "citations": citations_json,
            },
        )
        act_out = act.output or {}
        answer = str(act_out.get("answer", ""))
        abstained = bool(act_out.get("abstained", True))

        reflect = _run(
            "memory_reflect",
            {
                "answer": answer,
                "abstained": abstained,
                "used_citation_ids": act_out.get("used_citation_ids", []),
                "citations": citations_json,
            },
        )
        reflect_out = reflect.output or {}
        grounded = bool(reflect_out.get("grounded", False))

        maintain = _run(
            "memory_maintain",
            {
                "tenant_id": tenant_id,
                "query": query,
                "answer": answer,
                "abstained": abstained,
                "grounded": grounded,
                "trace_id": tid,
                "citations": citations_json,
            },
            approve=approval_granted,
        )
        maintain_out = maintain.output or {}
        persisted = bool(maintain_out.get("persisted", False))
        return self._result(
            tid,
            executions,
            answer=answer,
            abstained=abstained,
            grounded=grounded,
            persisted=persisted,
        )

    def _result(
        self,
        trace_id: str,
        executions: list[PluginExecution],
        *,
        answer: str,
        abstained: bool,
        grounded: bool = False,
        persisted: bool = False,
    ) -> MemoryLoopResult:
        return MemoryLoopResult(
            trace_id=trace_id,
            answer=answer,
            abstained=abstained,
            grounded=grounded,
            persisted=persisted,
            executions=executions,
            steps=[execution.step for execution in executions],
            trace=self.trace_store.get_trace(trace_id),
        )
