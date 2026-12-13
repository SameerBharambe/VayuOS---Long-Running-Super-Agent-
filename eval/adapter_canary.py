"""5% adapter canary controller gated by TenantPackGate, ecc-agentshield, and 3-estimator OPE."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from eval.ope_and_tree_distiller import OPEReport


class CanaryAction(StrEnum):
    """Automated rollout or rollback decision for a 5% adapter canary slice."""

    PROCEED_CANARY = "proceed_canary"
    ROLLBACK = "rollback"
    REJECT_PREFLIGHT = "reject_preflight"


class SecurityGateStatus(BaseModel):
    """Preflight TenantPackGate and ecc-agentshield verification results."""

    tenant_pack_gate_passed: bool = True
    ecc_agentshield_passed: bool = True
    tenant_id: str = "default"
    findings: list[str] = Field(default_factory=list)


class CanaryMetrics(BaseModel):
    """Observed canary slice metrics compared against baseline rates."""

    opt_out_rate: float = Field(ge=0.0, le=1.0)
    baseline_opt_out_rate: float = Field(ge=0.0, le=1.0)
    override_rate: float = Field(ge=0.0, le=1.0)
    baseline_override_rate: float = Field(ge=0.0, le=1.0)
    escalation_rate: float = Field(ge=0.0, le=1.0)
    baseline_escalation_rate: float = Field(ge=0.0, le=1.0)
    traffic_percentage: float = Field(default=5.0, gt=0.0, le=100.0)
    sample_size: int = Field(default=0, ge=0)


class CanaryDecision(BaseModel):
    """Canary gate outcome with rollback triggers and approved traffic slice."""

    action: CanaryAction
    approved_traffic_percentage: float = Field(ge=0.0, le=5.0)
    should_rollback: bool
    preflight_passed: bool
    rollback_reasons: list[str] = Field(default_factory=list)
    preflight_failures: list[str] = Field(default_factory=list)


class AdapterCanary:
    """Enforces TenantPackGate, ecc-agentshield, 3-estimator OPE, and 5% canary rollback."""

    CANARY_SLICE_PERCENT: float = 5.0
    DEFAULT_MAX_OPT_OUT_SPIKE: float = 0.01
    DEFAULT_MAX_OVERRIDE_SPIKE: float = 0.03
    DEFAULT_MAX_ESCALATION_SPIKE: float = 0.05

    def __init__(
        self,
        *,
        canary_percentage: float = CANARY_SLICE_PERCENT,
        max_opt_out_spike: float = DEFAULT_MAX_OPT_OUT_SPIKE,
        max_override_spike: float = DEFAULT_MAX_OVERRIDE_SPIKE,
        max_escalation_spike: float = DEFAULT_MAX_ESCALATION_SPIKE,
    ) -> None:
        if not 0.0 < canary_percentage <= self.CANARY_SLICE_PERCENT:
            raise ValueError(
                f"canary_percentage must be in (0.0, {self.CANARY_SLICE_PERCENT}]."
            )
        if max_opt_out_spike < 0.0 or max_override_spike < 0.0 or max_escalation_spike < 0.0:
            raise ValueError("Spike thresholds must be non-negative.")
        self.canary_percentage = canary_percentage
        self.max_opt_out_spike = max_opt_out_spike
        self.max_override_spike = max_override_spike
        self.max_escalation_spike = max_escalation_spike

    def evaluate(
        self,
        metrics: CanaryMetrics,
        ope_report: OPEReport,
        security_status: SecurityGateStatus | None = None,
        *,
        tenant_pack_gate_passed: bool | None = None,
        ecc_agentshield_passed: bool | None = None,
    ) -> CanaryDecision:
        """Validate preflight security/OPE gates and check 5% canary rollback triggers."""
        preflight_failures: list[str] = []

        effective_tenant_gate = (
            tenant_pack_gate_passed
            if tenant_pack_gate_passed is not None
            else (
                security_status.tenant_pack_gate_passed
                if security_status is not None
                else True
            )
        )
        effective_agentshield = (
            ecc_agentshield_passed
            if ecc_agentshield_passed is not None
            else (
                security_status.ecc_agentshield_passed
                if security_status is not None
                else True
            )
        )

        if not effective_tenant_gate:
            preflight_failures.append("TenantPackGate_failed")
        if not effective_agentshield:
            preflight_failures.append("ecc-agentshield_failed")
        if not ope_report.passed:
            preflight_failures.append("three_estimator_ope_gate_failed")
            preflight_failures.extend(ope_report.reasons)

        if preflight_failures:
            return CanaryDecision(
                action=CanaryAction.REJECT_PREFLIGHT,
                approved_traffic_percentage=0.0,
                should_rollback=True,
                preflight_passed=False,
                preflight_failures=preflight_failures,
            )

        rollback_reasons: list[str] = []
        if metrics.traffic_percentage > self.canary_percentage:
            rollback_reasons.append(
                f"canary_slice_exceeded ({metrics.traffic_percentage:.2f}% > {self.canary_percentage:.2f}%)"
            )

        opt_out_delta = metrics.opt_out_rate - metrics.baseline_opt_out_rate
        if opt_out_delta > self.max_opt_out_spike:
            rollback_reasons.append(
                f"opt_out_spike (+{opt_out_delta:.4f} > +{self.max_opt_out_spike:.4f})"
            )

        override_delta = metrics.override_rate - metrics.baseline_override_rate
        if override_delta > self.max_override_spike:
            rollback_reasons.append(
                f"override_spike (+{override_delta:.4f} > +{self.max_override_spike:.4f})"
            )

        escalation_delta = metrics.escalation_rate - metrics.baseline_escalation_rate
        if escalation_delta > self.max_escalation_spike:
            rollback_reasons.append(
                f"escalation_spike (+{escalation_delta:.4f} > +{self.max_escalation_spike:.4f})"
            )

        if rollback_reasons:
            return CanaryDecision(
                action=CanaryAction.ROLLBACK,
                approved_traffic_percentage=0.0,
                should_rollback=True,
                preflight_passed=True,
                rollback_reasons=rollback_reasons,
            )

        return CanaryDecision(
            action=CanaryAction.PROCEED_CANARY,
            approved_traffic_percentage=min(metrics.traffic_percentage, self.canary_percentage),
            should_rollback=False,
            preflight_passed=True,
        )
