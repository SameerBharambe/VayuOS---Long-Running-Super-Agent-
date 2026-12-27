"""Enterprise agent identity and per-trace budget limits."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AgentIdentity(BaseModel):
    """Tenant-scoped agent identity propagated through policy checks and traces."""

    agent_id: str = "agent-local"
    tenant_id: str = "default"
    scopes: list[str] = Field(default_factory=list)
    max_tokens_per_trace: int = Field(default=50_000, ge=0)
    max_cost_usd_per_trace: float = Field(default=1.0, ge=0.0)

    @field_validator("agent_id", "tenant_id")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("agent_id and tenant_id must not be empty.")
        return cleaned

    @field_validator("scopes")
    @classmethod
    def _dedupe_scopes(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(scope.strip() for scope in value if scope.strip()))

    def has_scope(self, scope: str) -> bool:
        """Return True if the identity holds the scope or the wildcard '*' scope."""
        cleaned = scope.strip()
        return cleaned in self.scopes or "*" in self.scopes
