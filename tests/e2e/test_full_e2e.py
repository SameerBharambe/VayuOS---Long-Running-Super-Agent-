"""End-to-end integration tests spanning Waves 1, 2, and 3 of the Verifiable Agent OS (v7)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from compliance.erasure_manager import CascadingErasureManager
from eval.langfuse_exporter import (
    LangfuseExporter,
    OverrideOutcome,
    OverrideRecord,
    PropensityLogRecord,
    TraceSpan,
)
from eval.multi_modal_distiller import MultiModalDistiller
from eval.ope_and_tree_distiller import EpisodeRecord, verify_three_estimator_ope_gate
from eval.polaris_rubric_distiller import EventSource, HumanOverrideEvent, PolarisRubricDistiller
from memory.cartridge_compiler import CartridgeCompiler
from memory.temporal_store import GraphitiTemporalStore, SupermemoryStore
from memory.wiki_compiler import KarpathyWikiCompiler
from ontology.policy_engine import PolicyEngine, ReversibilityClass
from ontology.tenant_pack_gate import TenantPackGate
from runtime.confidence_gate import ConfidenceGate
from runtime.idempotency_guard import IdempotencyGuard
from runtime.saga_compensator import ExecutedStep, SagaCompensator
from runtime.temporal_workflows import (
    DurableWorkflowRunner,
    InMemoryCheckpointStore,
    VerifiableAgentWorkflow,
    WorkflowStatus,
    WorkflowStep,
)


class _SupermemoryErasureAdapter:
    store_name = "supermemory"

    def __init__(self, store: SupermemoryStore) -> None:
        self._store = store

    def purge_tenant(self, tenant_id: str) -> int:
        return self._store.purge_tenant(f"tenant:{tenant_id}")

    def count_tenant_records(self, tenant_id: str) -> int:
        return len(self._store.list_entries(container_tag=f"tenant:{tenant_id}"))


class _GraphitiErasureAdapter:
    store_name = "graphiti"

    def __init__(self, store: GraphitiTemporalStore) -> None:
        self._store = store
        self._now = datetime.now(UTC)

    def purge_tenant(self, tenant_id: str) -> int:
        return self._store.purge_tenant(tenant_id)

    def count_tenant_records(self, tenant_id: str) -> int:
        return len(self._store.query_as_of(self._now + timedelta(days=3650), tenant_id=tenant_id))


class _WikiErasureAdapter:
    store_name = "wiki"

    def __init__(self, compiler: KarpathyWikiCompiler) -> None:
        self._compiler = compiler

    def purge_tenant(self, tenant_id: str) -> int:
        return self._compiler.purge_tenant(tenant_id)

    def count_tenant_records(self, tenant_id: str) -> int:
        return len(self._compiler.list_documents(tenant_id=tenant_id))


class _LangfuseErasureAdapter:
    store_name = "langfuse"

    def __init__(self, exporter: LangfuseExporter) -> None:
        self._exporter = exporter

    def purge_tenant(self, tenant_id: str) -> int:
        before = self.count_tenant_records(tenant_id)
        self._exporter.spans = [s for s in self._exporter.spans if s.tenant_id != tenant_id]
        self._exporter.propensity_logs = [
            p for p in self._exporter.propensity_logs if p.tenant_id != tenant_id
        ]
        self._exporter.overrides = [o for o in self._exporter.overrides if o.tenant_id != tenant_id]
        return before - self.count_tenant_records(tenant_id)

    def count_tenant_records(self, tenant_id: str) -> int:
        return (
            sum(1 for s in self._exporter.spans if s.tenant_id == tenant_id)
            + sum(1 for p in self._exporter.propensity_logs if p.tenant_id == tenant_id)
            + sum(1 for o in self._exporter.overrides if o.tenant_id == tenant_id)
        )


class _MooncakeErasureAdapter:
    store_name = "mooncake_kv"

    def __init__(self, compiler: CartridgeCompiler) -> None:
        self._compiler = compiler

    def purge_tenant(self, tenant_id: str) -> int:
        return self._compiler.invalidate_tenant(tenant_id)

    def count_tenant_records(self, tenant_id: str) -> int:
        return len(self._compiler.list_cartridges(tenant_id=tenant_id))


def test_e2e_midflight_failure_triggers_reverse_saga_rollback() -> None:
    """E2E 1: Mid-flight failure triggers SagaCompensator reverse rollback cleanly."""
    rollback_trace: list[str] = []

    compensator = SagaCompensator()
    compensator.register("destroy_e2b", lambda step: rollback_trace.append(f"undo:{step.step_id}"))
    compensator.register("delete_branch", lambda step: rollback_trace.append(f"undo:{step.step_id}"))

    policy_engine = PolicyEngine(
        manifest={
            "tools": {
                "provision_e2b": {
                    "reversibility": "compensable",
                    "enforcement": "allow",
                },
                "create_branch": {
                    "reversibility": "compensable",
                    "enforcement": "allow",
                },
                "run_deploy": {
                    "reversibility": "compensable",
                    "enforcement": "allow",
                },
            }
        },
        secret_key=b"e2e-test-secret-key",
    )

    def exec_provision(args: dict[str, Any]) -> dict[str, Any]:
        return {"vm_id": "vm-e2e-1", "args": args}

    def exec_branch(args: dict[str, Any]) -> dict[str, Any]:
        return {"branch": "fix/e2e", "args": args}

    def exec_deploy_fail(_args: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("Simulated downstream deploy failure")

    runner = DurableWorkflowRunner(
        policy_engine=policy_engine,
        confidence_gate=ConfidenceGate(threshold=0.80),
        idempotency_guard=IdempotencyGuard(),
        saga_compensator=compensator,
        checkpoint_store=InMemoryCheckpointStore(),
        tool_handlers={
            "provision_e2b": exec_provision,
            "create_branch": exec_branch,
            "run_deploy": exec_deploy_fail,
        },
    )

    workflow = VerifiableAgentWorkflow(
        workflow_id="wf-e2e-saga-01",
        tenant_id="tenant-alpha",
        session_id="sess-e2e-01",
        steps=[
            WorkflowStep(
                step_id="step-1",
                tool_name="provision_e2b",
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="destroy_e2b",
                args={"template": "python-3.12"},
                calibrated_confidence=0.95,
            ),
            WorkflowStep(
                step_id="step-2",
                tool_name="create_branch",
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="delete_branch",
                args={"branch": "fix/e2e"},
                calibrated_confidence=0.92,
            ),
            WorkflowStep(
                step_id="step-3",
                tool_name="run_deploy",
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="rollback_deploy",
                args={"env": "staging"},
                calibrated_confidence=0.90,
            ),
        ],
    )

    state = runner.run(workflow)
    assert state.status == WorkflowStatus.COMPENSATED
    assert rollback_trace == ["undo:step-2", "undo:step-1"]
    assert state.compensation_result is not None
    assert state.compensation_result.compensated_step_ids == ["step-2", "step-1"]

    # Also verify standalone SagaCompensator skips irreversible_draft_first cleanly.
    irrev_result = compensator.compensate(
        [
            ExecutedStep(
                step_id="s1",
                tool_name="provision_e2b",
                reversibility=ReversibilityClass.COMPENSABLE,
                compensate_tool="destroy_e2b",
            ),
            ExecutedStep(
                step_id="s2",
                tool_name="send_email",
                reversibility=ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST,
            ),
        ]
    )
    assert irrev_result.skipped_step_ids == ["s2"]
    assert irrev_result.compensated_step_ids == ["s1"]


def test_e2e_langfuse_override_distills_unseen_conformance_test(tmp_path: Path) -> None:
    """E2E 2: Langfuse human override automatically appends unseen conformance test."""
    conformance_path = tmp_path / "conformance_evals.json"
    baseline_data = Path("domain_pack/conformance_evals.json").read_text(encoding="utf-8")
    # Start with clean distilled file seeded with schema version.
    assert json.loads(baseline_data)

    exporter = LangfuseExporter()
    override = exporter.record_override(
        OverrideRecord(
            episode_id="ep-override-101",
            tenant_id="tenant-alpha",
            actor_id="staff-sec",
            domain="devops",
            original_action="deploy_prod_unverified",
            override_action="block_deploy",
            outcome=OverrideOutcome.REJECTED,
            reason="Blocked unverified direct production deployment.",
        )
    )

    distiller = PolarisRubricDistiller()
    added = distiller.write_conformance_evals(
        [
            HumanOverrideEvent(
                event_id=override.override_id,
                trace_id="trace-e2e-101",
                domain=override.domain,
                source=EventSource.LANGFUSE_OVERRIDE,
                actor_action=override.original_action,
                actor_payload={"env": "prod", "verified": False},
                human_decision="block",
                reason=override.reason,
                code_snippet="deploy_to_prod(verified=False)",
            )
        ],
        target_path=conformance_path,
    )

    assert len(added) == 1
    assert added[0].test_type.value == "BLOCKED_BY_POLICY"
    loaded = distiller.load_conformance_evals(conformance_path)
    assert len(loaded) == 1
    assert loaded[0].input_action == "deploy_prod_unverified"


def test_e2e_repeated_runs_synthesize_zero_cost_skill_and_ope_gate(tmp_path: Path) -> None:
    """E2E 3: >= 3 verified runs synthesize $0 Python skill + OPE rejects <3% violation."""
    skills_dir = tmp_path / "skills"
    distiller = MultiModalDistiller(skills_dir=skills_dir, min_repeats=3)

    repeated_episodes = [
        EpisodeRecord(
            domain="devops",
            slice_name="pr_triage",
            state_features={"confidence": 0.94, "risk_score": 0.1, "policy_violation": 0.0},
            action="tier1a_fast",
            candidate_action="tier1a_fast",
            propensity=0.85,
            resolved=True,
            human_pings=0,
            human_overrode_or_opted_out=False,
            tool_trace=[
                {"tool": "lsp_diagnostics", "args": {"file_path": "app.py"}},
                {"tool": "ast_chunk", "args": {"symbol": "handle_event"}},
            ],
        )
        for _ in range(3)
    ]

    synthesized = distiller.synthesize_repeated_skills(repeated_episodes)
    assert len(synthesized) == 1
    skill = synthesized[0]
    assert skill.cost_usd == 0.0
    assert skill.latency_ms == 0.0
    skill_path = Path(skill.file_path)
    assert skill_path.exists()

    # Verify TenantPackGate AST scanner accepts the synthesized skill.
    gate = TenantPackGate()
    violations = gate.scan_skill_ast(skill_path, skills_dir)
    assert violations == []

    # Execute the synthesized $0 Python skill dynamically.
    spec = importlib.util.spec_from_file_location(skill.function_name, skill_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[skill.function_name] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, skill.function_name)
    out = fn({"file_path": "app.py", "symbol": "handle_event"})
    assert out["status"] == "ok"
    assert out["cost_usd"] == 0.0
    assert out["latency_ms"] == 0.0

    # Verify OPE gate rejects any candidate failing the < 3% legacy recovery error bound.
    bad_ope = verify_three_estimator_ope_gate(
        repeated_episodes,
        baseline_value=0.2,
        legacy_recovery_error=0.045,
    )
    assert not bad_ope.passed
    assert not bad_ope.recovery_gate_passed


def test_e2e_cascading_erasure_purges_all_five_stores(tmp_path: Path) -> None:
    """E2E 4: CascadingErasureManager purges target tenant across all 5 canonical stores."""
    target_tenant = "tenant-purge-me"
    other_tenant = "tenant-keep-me"

    supermemory = SupermemoryStore()
    supermemory.add_memory(container_tag=f"tenant:{target_tenant}", content="secret A")
    supermemory.add_memory(container_tag=f"tenant:{other_tenant}", content="keep B")

    now = datetime.now(UTC)
    graphiti = GraphitiTemporalStore()
    graphiti.add_edge(
        "svc:auth",
        "OWNED_BY",
        "team-x",
        valid_at=now - timedelta(days=1),
        tenant_id=target_tenant,
    )
    graphiti.add_edge(
        "svc:pay",
        "OWNED_BY",
        "team-y",
        valid_at=now - timedelta(days=1),
        tenant_id=other_tenant,
    )

    wiki = KarpathyWikiCompiler(raw_dir=tmp_path / "raw", wiki_dir=tmp_path / "wiki")
    wiki.add_raw_note(title="T1 Note", content="Agent verifies logs.", tenant_id=target_tenant)
    wiki.add_raw_note(title="T2 Note", content="Agent builds packs.", tenant_id=other_tenant)
    wiki.compile()

    exporter = LangfuseExporter()
    exporter.export_span(TraceSpan(trace_id="tr-1", span_id="sp-1", name="route", tenant_id=target_tenant))
    exporter.log_propensity(
        PropensityLogRecord(
            episode_id="ep-1",
            tenant_id=target_tenant,
            domain="devops",
            slice_name="pr",
            action="tier1a",
            propensity=0.8,
            resolved=True,
        )
    )
    exporter.export_span(TraceSpan(trace_id="tr-2", span_id="sp-2", name="route", tenant_id=other_tenant))

    cartridges = CartridgeCompiler(nvme_pool_dir=tmp_path / "nvme")
    cartridges.compile_cartridge(
        "Verify all actions before execution.",
        tenant_id=target_tenant,
    )
    cartridges.compile_cartridge(
        "Verify all actions before execution.",
        tenant_id=other_tenant,
    )

    manager = CascadingErasureManager(
        adapters={
            "supermemory": _SupermemoryErasureAdapter(supermemory),
            "graphiti": _GraphitiErasureAdapter(graphiti),
            "wiki": _WikiErasureAdapter(wiki),
            "langfuse": _LangfuseErasureAdapter(exporter),
            "mooncake_kv": _MooncakeErasureAdapter(cartridges),
        }
    )

    receipt = manager.purge_tenant(target_tenant)
    assert receipt.status == "completed", f"failed={receipt.failed_stores} errors={receipt.errors}"
    assert receipt.verified_zero_remaining is True
    assert set(receipt.stores_purged) == {"supermemory", "graphiti", "wiki", "langfuse", "mooncake_kv"}
    assert receipt.total_records_deleted >= 6

    # Confirm second tenant remains completely intact.
    assert len(supermemory.list_entries(container_tag=f"tenant:{other_tenant}")) == 1
    assert len(graphiti.query_as_of(now, tenant_id=other_tenant)) == 1
    assert len(wiki.list_documents(tenant_id=other_tenant)) == 1
    assert len(cartridges.list_cartridges(tenant_id=other_tenant)) == 1


def test_e2e_unified_os_app_serves_all_planes() -> None:
    """E2E 5: Unified FastAPI OS app serves UI, HITL, Webhook Ingest, and A2A routes."""
    from fastapi.testclient import TestClient

    from gateway.main import create_os_app

    client = TestClient(create_os_app(signing_secret="e2e-unified-secret-key-32bytes"))
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    assert client.get("/portal").status_code == 200
    assert client.get("/admin").status_code == 200
    assert client.get("/.well-known/agent.json").status_code == 200
    assert client.get("/webhooks/health").status_code == 200

    req_resp = client.post(
        "/approvals/request",
        json={
            "request_id": "req-unified-1",
            "tenant_id": "tenant-alpha",
            "session_id": "sess-1",
            "workflow_id": "wf-unified-1",
            "tool_name": "merge_pr",
            "args": {"pr": 42},
        },
    )
    assert req_resp.status_code == 201
    decide_resp = client.post(
        "/approvals/decide",
        json={"request_id": "req-unified-1", "approved": True, "decided_by": "owner@corp"},
    )
    assert decide_resp.status_code == 200
    assert decide_resp.json()["approval_token"]

