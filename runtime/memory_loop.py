"""Four-stage MemoryLoop: retrieve -> act/abstain -> reflect -> maintain with traces.

Supports Ghost Mode (zero-disk), PLAN/APPROVE/AUTO execution modes, and durable
checkpoints with `resume` / `replay_from` from any saved stage.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from runtime.checkpoint_store import Checkpoint, CheckpointStore
from runtime.identity import AgentIdentity
from runtime.model_router import (
    BudgetExceededError,
    ChatMessage,
    CompletionRequest,
    ModelUnavailableError,
    UnifiedModelRouter,
)
from runtime.plugin_registry import PluginExecution, PluginRegistry
from runtime.policy_guard import ExecutionMode, PolicyGuard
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

STAGE_NAMES: tuple[str, ...] = (
    "as_of_retrieval",
    "memory_act",
    "memory_reflect",
    "memory_maintain",
)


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
    execution_mode: ExecutionMode = "APPROVE"
    ghost_mode: bool = False
    thread_id: str = ""
    checkpoint_ids: list[str] = Field(default_factory=list)


class MemoryLoop:
    """Orchestrates the four plugin-backed stages with traces and checkpoints."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        trace_store: TraceStore,
        policy_guard: PolicyGuard,
        router: UnifiedModelRouter | None = None,
        checkpoint_store: CheckpointStore | None = None,
        ghost_mode: bool = False,
        execution_mode: ExecutionMode | None = None,
        request_local_only: bool = True,
        allow_logged_free_tier: bool = False,
        token_saver: bool = True,
    ) -> None:
        self.registry = registry
        self.policy_guard = policy_guard
        self.router = router
        self.ghost_mode = bool(ghost_mode)
        self.trace_store = trace_store
        if self.ghost_mode:
            # Ghost Mode appends stay strictly in memory even on a disk-backed store.
            self.trace_store.set_ghost_mode(True)
        if checkpoint_store is not None and (
            not self.ghost_mode or checkpoint_store.is_memory_only
        ):
            self.checkpoint_store = checkpoint_store
        else:
            self.checkpoint_store = (
                CheckpointStore.in_memory() if self.ghost_mode else CheckpointStore()
            )
        self.execution_mode: ExecutionMode = (
            execution_mode if execution_mode is not None else policy_guard.execution_mode
        )
        self.request_local_only = bool(request_local_only)
        self.allow_logged_free_tier = bool(allow_logged_free_tier)
        self.token_saver = bool(token_saver)

    # -- model answer --------------------------------------------------------
    def _generate_answer(
        self,
        *,
        query: str,
        entries: list[dict[str, Any]],
        trace_id: str,
        identity: AgentIdentity | None,
    ) -> tuple[
        str | None,
        TokenUsage,
        float,
        str | None,
        BudgetExceededError | None,
        dict[str, Any] | None,
    ]:
        """Optionally synthesize via the local-first router; returns model fields."""
        if self.router is None:
            return None, TokenUsage(), 0.0, None, None, None
        prior = self.trace_store.usage(trace_id)
        context_lines = [
            str(entry.get("content", ""))[:400] for entry in entries[:4] if entry.get("content")
        ]
        prompt = f"Answer only from this context.\n{chr(10).join(context_lines)}\nQuestion: {query}"
        try:
            response = self.router.complete(
                CompletionRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    local_only=self.request_local_only,
                    allow_logged_free_tier=self.allow_logged_free_tier,
                    token_saver=self.token_saver,
                ),
                identity=identity,
                prior_tokens=prior.total_tokens,
                prior_cost_usd=prior.cost_usd,
            )
        except BudgetExceededError as exc:
            return None, exc.token_usage, exc.cost_usd, None, exc, None
        except ModelUnavailableError:
            return None, TokenUsage(), 0.0, None, None, None
        router_meta = {
            "provider_id": response.provider_id or response.provider,
            "tier": response.tier,
            "data_tier": response.data_tier,
            "fallback_used": response.fallback_used,
            "tokens_saved": response.tokens_saved,
            "token_saver_stats": response.token_saver_stats,
        }
        return (
            response.content,
            response.token_usage,
            response.cost_usd,
            response.model_id,
            None,
            router_meta,
        )

    # -- public API ----------------------------------------------------------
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
        thread_id: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> MemoryLoopResult:
        """Run retrieve -> act/abstain -> reflect -> maintain and return the full trace."""
        tid = trace_id or uuid4().hex
        mode: ExecutionMode = execution_mode if execution_mode is not None else self.execution_mode
        effective_tenant = (
            identity.tenant_id if identity is not None else (tenant_id or "default")
        )
        state: dict[str, Any] = {
            "query": query,
            "tenant_id": effective_tenant,
            "as_of": as_of.isoformat() if as_of is not None else None,
            "turn": turn,
            "limit": limit,
            "approval_granted": approval_granted,
            "trace_id": tid,
            "identity": identity.model_dump(mode="json") if identity is not None else None,
        }
        return self._execute(
            state=state,
            trace_id=tid,
            thread_id=thread_id or tid,
            identity=identity,
            execution_mode=mode,
            start_index=1,
            prior_checkpoints=[],
            approval_granted=approval_granted,
        )

    def resume(
        self,
        thread_id: str,
        checkpoint_id: str | None = None,
        *,
        approval_granted: bool | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> MemoryLoopResult:
        """Resume a thread after a checkpoint, skipping completed stages before it."""
        checkpoint = (
            self.checkpoint_store.get_checkpoint(thread_id, checkpoint_id)
            if checkpoint_id is not None
            else self.checkpoint_store.latest(thread_id)
        )
        if checkpoint is None:
            raise KeyError(f"No checkpoint found for thread {thread_id!r}")
        state = dict(checkpoint.state)
        return self._execute_from_checkpoint(
            thread_id=thread_id,
            state=state,
            trace_id=str(state.get("trace_id", thread_id)),
            start_index=checkpoint.step_index + 1,
            approval_granted=(
                approval_granted
                if approval_granted is not None
                else bool(state.get("approval_granted", False))
            ),
            execution_mode=execution_mode,
        )

    def replay_from(
        self,
        thread_id: str,
        checkpoint_id: str,
        *,
        approval_granted: bool | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> MemoryLoopResult:
        """Replay downstream from a checkpoint in a fresh trace, re-running its stage."""
        checkpoint = self.checkpoint_store.get_checkpoint(thread_id, checkpoint_id)
        if checkpoint is None:
            raise KeyError(
                f"No checkpoint {checkpoint_id!r} found for thread {thread_id!r}"
            )
        state = dict(checkpoint.state)
        original_trace_id = str(state.get("trace_id", thread_id))
        replay_trace_id = f"{original_trace_id}-replay-{uuid4().hex[:6]}"
        return self._execute_from_checkpoint(
            thread_id=thread_id,
            state=state,
            trace_id=replay_trace_id,
            start_index=checkpoint.step_index,
            approval_granted=(
                approval_granted
                if approval_granted is not None
                else bool(state.get("approval_granted", False))
            ),
            execution_mode=execution_mode,
        )

    def purge_ghost_session(self, trace_id: str) -> bool:
        """Wipe an in-memory ghost session's trace, checkpoints, and approvals."""
        removed = self.trace_store.purge(trace_id)
        self.checkpoint_store.purge_thread(trace_id)
        if self.registry.approval_queue is not None:
            self.registry.approval_queue.purge_trace(trace_id)
        return removed

    # -- internals -----------------------------------------------------------
    def _execute_from_checkpoint(
        self,
        *,
        thread_id: str,
        state: dict[str, Any],
        trace_id: str,
        start_index: int,
        approval_granted: bool,
        execution_mode: ExecutionMode | None,
    ) -> MemoryLoopResult:
        state["approval_granted"] = approval_granted
        state["trace_id"] = trace_id
        raw_identity = state.get("identity")
        identity = (
            AgentIdentity.model_validate(dict(raw_identity))
            if isinstance(raw_identity, Mapping)
            else None
        )
        return self._execute(
            state=state,
            trace_id=trace_id,
            thread_id=thread_id,
            identity=identity,
            execution_mode=(
                execution_mode if execution_mode is not None else self.execution_mode
            ),
            start_index=start_index,
            prior_checkpoints=self.checkpoint_store.list_checkpoints(thread_id),
            approval_granted=approval_granted,
        )

    def _execute(
        self,
        *,
        state: dict[str, Any],
        trace_id: str,
        thread_id: str,
        identity: AgentIdentity | None,
        execution_mode: ExecutionMode,
        start_index: int,
        prior_checkpoints: list[Checkpoint],
        approval_granted: bool,
    ) -> MemoryLoopResult:
        tid = trace_id
        mode = execution_mode
        query = str(state.get("query", ""))
        effective_tenant = str(state.get("tenant_id", "default"))
        turn = int(state.get("turn", 1))
        limit = int(state.get("limit", 5))
        raw_as_of = state.get("as_of")
        as_of: datetime | None = None
        if isinstance(raw_as_of, str) and raw_as_of:
            try:
                as_of = datetime.fromisoformat(raw_as_of)
            except ValueError:
                as_of = None

        executions: list[PluginExecution] = []
        checkpoint_ids: list[str] = [cp.checkpoint_id for cp in prior_checkpoints]
        parent_id: str | None = (
            prior_checkpoints[-1].checkpoint_id if prior_checkpoints else None
        )

        def _run(
            plugin_name: str,
            payload: dict[str, Any],
            *,
            approve: bool = False,
            token_usage: TokenUsage | None = None,
            cost_usd: float = 0.0,
            model_id: str | None = None,
            router_meta: dict[str, Any] | None = None,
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
                execution_mode=mode,
                router_meta=router_meta,
            )
            executions.append(execution)
            return execution

        def _save(stage_index: int, stage_name: str) -> None:
            nonlocal parent_id
            checkpoint = self.checkpoint_store.record(
                thread_id=thread_id,
                step_index=stage_index,
                stage_name=stage_name,
                state=dict(state),
                parent_checkpoint_id=parent_id,
            )
            parent_id = checkpoint.checkpoint_id
            checkpoint_ids.append(checkpoint.checkpoint_id)

        def _done(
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
            return self._result(
                tid,
                executions,
                status=status,
                answer=answer,
                abstained=abstained,
                grounded=grounded,
                persisted=persisted,
                model_id=model_id,
                token_usage=token_usage,
                cost_usd=cost_usd,
                execution_mode=mode,
                thread_id=thread_id,
                checkpoint_ids=checkpoint_ids,
            )

        # Stage 1: as_of_retrieval
        retrieve_out: dict[str, Any] = {}
        if start_index <= 1:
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
                return _done(
                    status=_stop_status(retrieve.status),
                    answer="",
                    abstained=True,
                )
            retrieve_out = dict(retrieve.output or {})
            citations_json = [
                citation.model_dump(mode="json") for citation in retrieve.citation_refs
            ]
            state["retrieve_output"] = retrieve_out
            state["citations_json"] = citations_json
            _save(1, STAGE_NAMES[0])
        else:
            retrieve_out = dict(state.get("retrieve_output") or {})
            citations_json = list(state.get("citations_json") or [])
        entries = list(retrieve_out.get("entries", []))

        # Stage 2: memory_act
        answer = str(state.get("answer", ""))
        abstained = bool(state.get("abstained", True))
        used_citation_ids = list(state.get("used_citation_ids", []))
        model_id: str | None = state.get("model_id")
        raw_router_meta = state.get("router_meta")
        router_meta: dict[str, Any] | None = (
            dict(raw_router_meta) if isinstance(raw_router_meta, Mapping) else None
        )
        usage = TokenUsage.model_validate(state.get("token_usage") or {})
        cost_usd = float(state.get("cost_usd", 0.0))
        if start_index <= 2:
            (
                model_answer,
                usage,
                cost_usd,
                model_id,
                budget_error,
                router_meta,
            ) = self._generate_answer(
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
                router_meta=router_meta,
            )
            if budget_error is not None or act.status == "budget_exceeded":
                return _done(
                    status="budget_exceeded",
                    answer="",
                    abstained=False,
                    model_id=model_id,
                    token_usage=usage,
                    cost_usd=cost_usd,
                )
            if act.status != "ok" and act.status != "abstained":
                return _done(
                    status=_stop_status(act.status),
                    answer="",
                    abstained=False,
                )
            act_out = dict(act.output or {})
            answer = str(act_out.get("answer", ""))
            abstained = bool(act_out.get("abstained", True))
            used_citation_ids = list(act_out.get("used_citation_ids", []))
            state["model_id"] = model_id
            if router_meta is not None:
                state["router_meta"] = router_meta
            state["token_usage"] = usage.model_dump(mode="json")
            state["cost_usd"] = cost_usd
            state["answer"] = answer
            state["abstained"] = abstained
            state["used_citation_ids"] = used_citation_ids
            _save(2, STAGE_NAMES[1])

        # Stage 3: memory_reflect
        grounded = bool(state.get("grounded", False))
        if start_index <= 3:
            reflect = _run(
                "memory_reflect",
                {
                    "answer": answer,
                    "abstained": abstained,
                    "used_citation_ids": used_citation_ids,
                    "citations": citations_json,
                },
            )
            reflect_out = reflect.output or {}
            grounded = bool(reflect_out.get("grounded", False))
            state["grounded"] = grounded
            if reflect.status == "ok":
                _save(3, STAGE_NAMES[2])

        # Stage 4: memory_maintain
        persisted = bool(state.get("persisted", False))
        maintain_status: TraceStatus = state.get("maintain_status", "ok")
        if start_index <= 4:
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
                return _done(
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
            maintain_status = maintain.status
            state["persisted"] = persisted
            state["maintain_status"] = maintain_status
            if maintain_status in {"ok", "awaiting_approval", "denied"}:
                _save(4, STAGE_NAMES[3])

        status: MemoryLoopStatus
        if maintain_status == "awaiting_approval":
            status = "awaiting_approval"
        elif maintain_status == "denied":
            status = "denied"
        elif maintain_status == "error" or maintain_status == "disabled":
            status = "error"
        elif maintain_status == "abstained" or abstained:
            status = "abstained"
        else:
            status = "ok"
        return _done(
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
        execution_mode: ExecutionMode = "APPROVE",
        thread_id: str = "",
        checkpoint_ids: list[str] | None = None,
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
            execution_mode=execution_mode,
            ghost_mode=self.ghost_mode,
            thread_id=thread_id,
            checkpoint_ids=list(checkpoint_ids or []),
        )


def _stop_status(status: TraceStatus) -> MemoryLoopStatus:
    if status == "budget_exceeded":
        return "budget_exceeded"
    if status == "awaiting_approval":
        return "awaiting_approval"
    if status == "error":
        return "error"
    return "denied"
