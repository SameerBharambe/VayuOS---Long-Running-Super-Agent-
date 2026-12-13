"""Verified outcome billing ledger and hard tenant USD/token quota enforcement."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetadataValue = str | int | float | bool


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_tz_aware(dt: datetime, field_name: str) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return dt


class OutcomeEvent(BaseModel):
    """Recorded agent execution event capturing verified outcomes and resource spend."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: f"evt-{uuid4().hex[:12]}")
    tenant_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    outcome_type: str = Field(min_length=1)
    verified: bool = False
    tokens_used: int = Field(default=0, ge=0)
    usd_cost: float = Field(default=0.0, ge=0.0)
    outcome_value_usd: float = Field(default=0.0, ge=0.0)
    timestamp: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_timestamp(self) -> Self:
        _require_tz_aware(self.timestamp, "timestamp")
        return self


class TenantQuota(BaseModel):
    """Per-tenant dollar and token spend limits."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    max_usd: float = Field(ge=0.0)
    max_tokens: int = Field(ge=0)
    hard_cap: bool = True
    period_start: datetime | None = None
    period_end: datetime | None = None

    @model_validator(mode="after")
    def _validate_period(self) -> Self:
        if self.period_start is not None:
            _require_tz_aware(self.period_start, "period_start")
        if self.period_end is not None:
            _require_tz_aware(self.period_end, "period_end")
        if (
            self.period_start is not None
            and self.period_end is not None
            and self.period_end < self.period_start
        ):
            raise ValueError("period_end must be greater than or equal to period_start")
        return self


class QuotaCheckResult(BaseModel):
    """Result of evaluating current and projected spend against a tenant quota."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    tenant_id: str = Field(min_length=1)
    current_usd: float = Field(ge=0.0)
    current_tokens: int = Field(ge=0)
    projected_usd: float = Field(ge=0.0)
    projected_tokens: int = Field(ge=0)
    remaining_usd: float | None = None
    remaining_tokens: int | None = None
    hard_cap_enforced: bool = False
    reason: str


class TenantSpendSummary(BaseModel):
    """Aggregated spend and verified outcome metrics for a tenant."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    total_usd: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    total_events: int = Field(ge=0)
    verified_outcomes: int = Field(ge=0)
    total_verified_value_usd: float = Field(ge=0.0)


class QuotaExceededError(RuntimeError):
    """Raised when an operation would breach a tenant's hard dollar or token cap."""

    def __init__(self, check_result: QuotaCheckResult) -> None:
        self.check_result = check_result
        super().__init__(check_result.reason)


class OutcomeLedger:
    """In-memory outcome ledger enforcing hard tenant USD and token caps."""

    def __init__(self) -> None:
        self._quotas: dict[str, TenantQuota] = {}
        self._events: list[OutcomeEvent] = []
        self._events_by_id: dict[str, OutcomeEvent] = {}

    def set_quota(self, quota: TenantQuota) -> None:
        """Configure or update a tenant's USD and token quota."""
        self._quotas[quota.tenant_id] = quota

    def get_quota(self, tenant_id: str) -> TenantQuota | None:
        """Return the active quota for ``tenant_id``, if configured."""
        return self._quotas.get(tenant_id)

    def _current_usage(self, tenant_id: str, quota: TenantQuota | None) -> tuple[float, int]:
        total_usd = 0.0
        total_tokens = 0
        for event in self._events:
            if event.tenant_id != tenant_id:
                continue
            if quota is not None:
                if quota.period_start is not None and event.timestamp < quota.period_start:
                    continue
                if quota.period_end is not None and event.timestamp > quota.period_end:
                    continue
            total_usd += event.usd_cost
            total_tokens += event.tokens_used
        return round(total_usd, 9), total_tokens

    def check_quota(
        self,
        tenant_id: str,
        estimated_usd: float = 0.0,
        estimated_tokens: int = 0,
    ) -> QuotaCheckResult:
        """Evaluate whether projected spend stays within the tenant's configured caps."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        if estimated_usd < 0.0:
            raise ValueError("estimated_usd must be >= 0")
        if estimated_tokens < 0:
            raise ValueError("estimated_tokens must be >= 0")

        quota = self._quotas.get(tenant_id)
        current_usd, current_tokens = self._current_usage(tenant_id, quota)
        projected_usd = round(current_usd + estimated_usd, 9)
        projected_tokens = current_tokens + estimated_tokens

        if quota is None:
            return QuotaCheckResult(
                allowed=True,
                tenant_id=tenant_id,
                current_usd=current_usd,
                current_tokens=current_tokens,
                projected_usd=projected_usd,
                projected_tokens=projected_tokens,
                remaining_usd=None,
                remaining_tokens=None,
                hard_cap_enforced=False,
                reason="No quota configured for tenant",
            )

        remaining_usd = max(0.0, round(quota.max_usd - current_usd, 9))
        remaining_tokens = max(0, quota.max_tokens - current_tokens)

        usd_breach = projected_usd > quota.max_usd
        token_breach = projected_tokens > quota.max_tokens

        if usd_breach or token_breach:
            breaches: list[str] = []
            if usd_breach:
                breaches.append(
                    f"projected USD ${projected_usd:.4f} exceeds cap ${quota.max_usd:.4f}"
                )
            if token_breach:
                breaches.append(
                    f"projected tokens {projected_tokens} exceed cap {quota.max_tokens}"
                )
            breach_summary = "; ".join(breaches)
            if quota.hard_cap:
                return QuotaCheckResult(
                    allowed=False,
                    tenant_id=tenant_id,
                    current_usd=current_usd,
                    current_tokens=current_tokens,
                    projected_usd=projected_usd,
                    projected_tokens=projected_tokens,
                    remaining_usd=remaining_usd,
                    remaining_tokens=remaining_tokens,
                    hard_cap_enforced=True,
                    reason=f"Hard tenant cap exceeded for '{tenant_id}': {breach_summary}",
                )
            return QuotaCheckResult(
                allowed=True,
                tenant_id=tenant_id,
                current_usd=current_usd,
                current_tokens=current_tokens,
                projected_usd=projected_usd,
                projected_tokens=projected_tokens,
                remaining_usd=remaining_usd,
                remaining_tokens=remaining_tokens,
                hard_cap_enforced=False,
                reason=f"Soft quota exceeded for '{tenant_id}': {breach_summary}",
            )

        return QuotaCheckResult(
            allowed=True,
            tenant_id=tenant_id,
            current_usd=current_usd,
            current_tokens=current_tokens,
            projected_usd=projected_usd,
            projected_tokens=projected_tokens,
            remaining_usd=remaining_usd,
            remaining_tokens=remaining_tokens,
            hard_cap_enforced=False,
            reason="Within tenant quota",
        )

    def record_outcome(self, event: OutcomeEvent) -> OutcomeEvent:
        """Record an outcome event after enforcing any hard tenant USD/token caps."""
        if event.event_id in self._events_by_id:
            raise ValueError(f"Duplicate event_id '{event.event_id}'")

        quota = self._quotas.get(event.tenant_id)
        in_period = True
        if quota is not None:
            if quota.period_start is not None and event.timestamp < quota.period_start:
                in_period = False
            if quota.period_end is not None and event.timestamp > quota.period_end:
                in_period = False

        if in_period:
            check = self.check_quota(
                event.tenant_id,
                estimated_usd=event.usd_cost,
                estimated_tokens=event.tokens_used,
            )
            if not check.allowed:
                raise QuotaExceededError(check)

        self._events.append(event)
        self._events_by_id[event.event_id] = event
        return event

    def verify_outcome(
        self,
        event_id: str,
        *,
        outcome_value_usd: float | None = None,
    ) -> OutcomeEvent:
        """Mark an existing recorded outcome event as verified."""
        existing = self._events_by_id.get(event_id)
        if existing is None:
            raise KeyError(f"Unknown event_id '{event_id}'")
        update_fields: dict[str, object] = {"verified": True}
        if outcome_value_usd is not None:
            if outcome_value_usd < 0.0:
                raise ValueError("outcome_value_usd must be >= 0")
            update_fields["outcome_value_usd"] = outcome_value_usd
        updated = existing.model_copy(update=update_fields)
        self._events_by_id[event_id] = updated
        for idx, item in enumerate(self._events):
            if item.event_id == event_id:
                self._events[idx] = updated
                break
        return updated

    def get_tenant_summary(self, tenant_id: str) -> TenantSpendSummary:
        """Return total spend, token consumption, and verified outcome counts for a tenant."""
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        tenant_events = [e for e in self._events if e.tenant_id == tenant_id]
        verified_events = [e for e in tenant_events if e.verified]
        return TenantSpendSummary(
            tenant_id=tenant_id,
            total_usd=round(sum(e.usd_cost for e in tenant_events), 9),
            total_tokens=sum(e.tokens_used for e in tenant_events),
            total_events=len(tenant_events),
            verified_outcomes=len(verified_events),
            total_verified_value_usd=round(
                sum(e.outcome_value_usd for e in verified_events), 9
            ),
        )

    def list_events(
        self,
        tenant_id: str | None = None,
        *,
        verified_only: bool = False,
    ) -> list[OutcomeEvent]:
        """List recorded outcome events filtered by tenant and verification state."""
        result: list[OutcomeEvent] = []
        for event in self._events:
            if tenant_id is not None and event.tenant_id != tenant_id:
                continue
            if verified_only and not event.verified:
                continue
            result.append(event)
        return result


__all__ = [
    "MetadataValue",
    "OutcomeEvent",
    "OutcomeLedger",
    "QuotaCheckResult",
    "QuotaExceededError",
    "TenantQuota",
    "TenantSpendSummary",
]
