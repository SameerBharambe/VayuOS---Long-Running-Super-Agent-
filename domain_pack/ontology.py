"""Bi-temporal domain ontology models for Verifiable Agent OS (v7)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetadataValue = str | int | float | bool


def _require_tz_aware(dt: datetime, field_name: str) -> datetime:
    """Ensure a datetime carries explicit timezone information."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended)")
    return dt


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BiTemporalEntity(BaseModel):
    """Base entity tracking both domain validity time and system creation time."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    entity_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    valid_at: datetime
    invalid_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    source: str = Field(default="system", min_length=1)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bitemporal_window(self) -> Self:
        _require_tz_aware(self.valid_at, "valid_at")
        _require_tz_aware(self.created_at, "created_at")
        if self.invalid_at is not None:
            _require_tz_aware(self.invalid_at, "invalid_at")
            if self.invalid_at < self.valid_at:
                raise ValueError("invalid_at must be greater than or equal to valid_at")
        return self

    def is_valid_at(self, as_of: datetime) -> bool:
        """Return True if this entity is active at the given point-in-time timestamp."""
        _require_tz_aware(as_of, "as_of")
        if as_of < self.valid_at:
            return False
        if self.invalid_at is not None and as_of >= self.invalid_at:
            return False
        return True


class BiTemporalEdge(BaseModel):
    """Base directed graph edge with bi-temporal validity bounds."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    edge_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    edge_type: str = Field(min_length=1)
    source_entity_id: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    valid_at: datetime
    invalid_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bitemporal_window(self) -> Self:
        _require_tz_aware(self.valid_at, "valid_at")
        _require_tz_aware(self.created_at, "created_at")
        if self.invalid_at is not None:
            _require_tz_aware(self.invalid_at, "invalid_at")
            if self.invalid_at < self.valid_at:
                raise ValueError("invalid_at must be greater than or equal to valid_at")
        return self

    def is_valid_at(self, as_of: datetime) -> bool:
        """Return True if this edge is active at the given point-in-time timestamp."""
        _require_tz_aware(as_of, "as_of")
        if as_of < self.valid_at:
            return False
        if self.invalid_at is not None and as_of >= self.invalid_at:
            return False
        return True


class ServiceEntity(BiTemporalEntity):
    """Production service catalog entity."""

    entity_type: Literal["service"] = "service"
    service_name: str = Field(min_length=1)
    tier: Literal["tier0", "tier1", "tier2", "tier3"] = "tier1"
    owner_team: str = Field(min_length=1)
    repository: str = Field(min_length=1)
    slo_target: float = Field(default=0.999, gt=0.0, le=1.0)


class PullRequestEntity(BiTemporalEntity):
    """Source-control pull request tracked for policy and risk verification."""

    entity_type: Literal["pull_request"] = "pull_request"
    pr_number: int = Field(ge=1)
    repository: str = Field(min_length=1)
    author: str = Field(min_length=1)
    title: str = Field(min_length=1)
    status: Literal["open", "draft", "merged", "closed"] = "open"
    base_branch: str = Field(default="main", min_length=1)
    head_sha: str = Field(min_length=7)
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)


class IncidentEntity(BiTemporalEntity):
    """Operational incident record with severity and lifecycle state."""

    entity_type: Literal["incident"] = "incident"
    incident_key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    status: Literal["triggered", "acknowledged", "mitigated", "resolved"] = "triggered"
    service_name: str = Field(min_length=1)
    commander: str | None = None


class OwnsServiceEdge(BiTemporalEdge):
    """Ownership relation binding a team or on-call rotation to a service."""

    edge_type: Literal["owns_service"] = "owns_service"
    ownership_role: Literal["primary", "secondary", "escalation"] = "primary"
    oncall_rotation: str | None = None


class SecurityEntity(BiTemporalEntity):
    """Security advisory, secret exposure, or policy-violation finding."""

    entity_type: Literal["security"] = "security"
    finding_id: str = Field(min_length=1)
    category: Literal["cve", "secret_leak", "iam_drift", "policy_violation", "taint_alert"]
    severity: Literal["critical", "high", "medium", "low"]
    affected_asset: str = Field(min_length=1)
    remediated: bool = False
    cve_id: str | None = None


class FactorSignalEntity(BiTemporalEntity):
    """Point-in-time quantitative alpha factor signal with lookahead bias guard.

    Enforces ``available_at <= as_of_timestamp`` and ``valid_at <= as_of_timestamp``
    so signals cannot incorporate future market data relative to the evaluation cutoff.
    """

    entity_type: Literal["factor_signal"] = "factor_signal"
    symbol: str = Field(min_length=1)
    factor_name: str = Field(min_length=1)
    signal_value: float
    as_of_timestamp: datetime
    available_at: datetime
    universe: str = Field(default="US_EQUITIES", min_length=1)
    expected_slippage_bps: float = Field(default=0.0, ge=0.0)
    transaction_cost_bps: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_no_lookahead_bias(self) -> Self:
        _require_tz_aware(self.as_of_timestamp, "as_of_timestamp")
        _require_tz_aware(self.available_at, "available_at")
        if self.available_at > self.as_of_timestamp:
            raise ValueError(
                "Lookahead bias detected: available_at cannot exceed as_of_timestamp"
            )
        if self.valid_at > self.as_of_timestamp:
            raise ValueError(
                "Lookahead bias detected: valid_at cannot exceed as_of_timestamp"
            )
        return self


__all__ = [
    "BiTemporalEdge",
    "BiTemporalEntity",
    "FactorSignalEntity",
    "IncidentEntity",
    "MetadataValue",
    "OwnsServiceEdge",
    "PullRequestEntity",
    "SecurityEntity",
    "ServiceEntity",
]
