"""Four-stage MemoryLoop: retrieve -> act/abstain -> reflect -> maintain with traces."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from runtime.identity import AgentIdentity
from runtime.model_router import (
    BudgetExceededError,
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    UnifiedModelRouter,
)
from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import PolicyGuard
from runtime.trace_store import (
    ExecutionTrace,
    TokenUsage,
    TraceStatus,
    TraceStep,
    TraceStore,
)

MemoryLoopStatus = Literal[
    "ok", "abstained", "budget_exceeded", "denied", "awaiting_approval", "error"
]


class MemoryLoopResult(BaseModel):
    """Outcome of one four-stage memory loop run."""

    trace_id: str
    status: MemoryLoopStatus = "ok"
    answer: str = ""
    abstained: bool = False
    grounded: bool = False
    persisted: bool = False
    model_id: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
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
        router: UnifiedModelRouter | None = None,
    ) -> None:
        self.registry = registry
        self.trace_store = trace_store
        self.policy_guard = policy_guard
        self.router = router

    def _generate_answer(
        self,
        *,
        query: str,
        entries: list[dict[str, Any]],
        trace_id: str,
        identity: AgentIdentity | None,
    ) -> tuple[str | None, TokenUsage, float, str | None, BudgetExceededError | None]:
        """Optionally synthesize via the local-first router; returns model fields."""
        if self.router is None:
            return None, TokenUsage(), 0.0, None, None
        prior = self.trace_store.usage(trace_id)
        context_lines = [
            str(entry.get("content", ""))[:400] for entry in entries[:4] if entry.get("content")
        ]
        prompt = f"Answer only from this context.\n{chr(10).join(context_lines)}\nQuestion: {query}"
        try:
            response = self.router.complete(
                CompletionRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    local_only=True,
                ),
                identity=identity,
                prior_tokens=prior.total_tokens,
                prior_cost_usd=prior.cost_usd,
            )
        except BudgetExceededError as exc:
            return None, exc.token_usage, exc.cost_usd, None, exc
        except ModelUnavailableError:
            return None, TokenUsage(), 0.0, None, None
        return (
            response.content,
            response.token_usage,
            response.cost_usd,
            response.model_id,
            None,
        )

    def run(
        self,
        *,
        query: str,
        tenant_id: str | None = None,
        as_of: datetime | None = None,
        trace_id: str | None = None,
        turn: int = 1,
        approval_granted: bool = False,
        limit: int = 5,
        identity: AgentIdentity | None = None,
    ) -> MemoryLoopResult:
        """Run retrieve -> act/abstain -> reflect -> maintain and return the full trace."""
        tid = trace_id or uuid4().hex
        executions: list[PluginExecution] = []
        effective_tenant = (
            identity.tenant_id if identity is not None else (tenant_id or "default")
        )

        def _run(
            plugin_name: str,
            payload: dict[str, Any],
            *,
            approve: bool = False,
            token_usage: TokenUsage | None = None,
            cost_usd: float = 0.0,
            model_id: str | None = None,
        ) -> PluginExecution:
            execution = self.registry.execute(
                plugin_name,
                payload,
                trace_store=self.trace_store,
                policy_guard=self.policy_guard,
                trace_id=tid,
                turn=turn,
                approval_granted=approve,
                token_usage=token_usage,
                cost_usd=cost_usd,
                model_id=model_id,
                tenant_id=effective_tenant,
                identity=identity,
            )
            executions.append(execution)
            return execution

        retrieve = _run(
            "as_of_retrieval",
            {
                "query": query,
                "tenant_id": effective_tenant,
                "as_of": as_of,
                "limit": limit,
            },
        )
        if retrieve.status != "ok":
            return self._result(
                tid,
                executions,
                status=_stop_status(retrieve.status),
                answer="",
                abstained=True,
            )

        retrieve_out = retrieve.output or {}
        entries = list(retrieve_out.get("entries", []))
        citations_json = [
            citation.model_dump(mode="json") for citation in retrieve.citation_refs
        ]
        model_answer, usage, cost_usd, model_id, budget_error = self._generate_answer(
            query=query, entries=entries, trace_id=tid, identity=identity
        )

        act_payload: dict[str, Any] = {
            "query": query,
            "entries": entries,
            "edges": retrieve_out.get("edges", []),
            "citations": citations_json,
        }
        if model_answer is not None:
            act_payload["model_answer"] = model_answer
        act = _run(
            "memory_act",
            act_payload,
            token_usage=usage,
            cost_usd=cost_usd,
            model_id=model_id,
        )
        if budget_error is not None or act.status == "budget_exceeded":
            return self._result(
                tid,
                executions,
                status="budget_exceeded",
                answer="",
                abstained=False,
                model_id=model_id,
                token_usage=usage,
                cost_usd=cost_usd,
            )
        if act.status != "ok" and act.status != "abstained":
            return self._result(
                tid,
                executions,
                status=_stop_status(act.status),
                answer="",
                abstained=False,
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
                "tenant_id": effective_tenant,
                "query": query,
                "answer": answer,
                "abstained": abstained,
                "grounded": grounded,
                "trace_id": tid,
                "citations": citations_json,
            },
            approve=approval_granted,
        )
        if maintain.status == "budget_exceeded":
            return self._result(
                tid,
                executions,
                status="budget_exceeded",
                answer=answer,
                abstained=abstained,
                grounded=grounded,
                model_id=model_id,
                token_usage=usage,
                cost_usd=cost_usd,
            )
        maintain_out = maintain.output or {}
        persisted = bool(maintain_out.get("persisted", False))
        status: MemoryLoopStatus
        if maintain.status == "awaiting_approval":
            status = "awaiting_approval"
        elif maintain.status == "denied":
            status = "denied"
        elif maintain.status == "error" or maintain.status == "disabled":
            status = "error"
        elif abstained:
            status = "abstained"
        else:
            status = "ok"
        return self._result(
            tid,
            executions,
            status=status,
            answer=answer,
            abstained=abstained,
            grounded=grounded,
            persisted=persisted,
            model_id=model_id,
            token_usage=usage,
            cost_usd=cost_usd,
        )

    def _result(
        self,
        trace_id: str,
        executions: list[PluginExecution],
        *,
        status: MemoryLoopStatus,
        answer: str,
        abstained: bool,
        grounded: bool = False,
        persisted: bool = False,
        model_id: str | None = None,
        token_usage: TokenUsage | None = None,
        cost_usd: float = 0.0,
    ) -> MemoryLoopResult:
        return MemoryLoopResult(
            trace_id=trace_id,
            status=status,
            answer=answer,
            abstained=abstained,
            grounded=grounded,
            persisted=persisted,
            model_id=model_id,
            token_usage=token_usage if token_usage is not None else TokenUsage(),
            cost_usd=cost_usd,
            executions=executions,
            steps=[execution.step for execution in executions],
            trace=self.trace_store.get_trace(trace_id),
        )


def _stop_status(status: TraceStatus) -> MemoryLoopStatus:
    if status == "budget_exceeded":
        return "budget_exceeded"
    if status == "awaiting_approval":
        return "awaiting_approval"
    if status == "error":
        return "error"
    return "denied"
