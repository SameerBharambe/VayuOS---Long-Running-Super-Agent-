"""Zero-trust ephemeral agent factory with OAuth scope intersection and TTL/depth caps."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Final

from pydantic import BaseModel, Field, field_validator

MAX_TTL_HOURS: Final[float] = 168.0
MAX_DEPTH: Final[int] = 2


class PrivilegeEscalationError(PermissionError):
    """Raised when a spawn request exceeds creator OAuth scopes or Hawcx assurance."""

    risk_id: Final[str] = "ASI03"

    def __init__(
        self,
        message: str,
        *,
        out_of_scope_tools: Sequence[str] = (),
    ) -> None:
        self.out_of_scope_tools: tuple[str, ...] = tuple(out_of_scope_tools)
        super().__init__(message)


class CreatorSession(BaseModel):
    """Authenticated creator session bound to an Mcp-Session-Id and OAuth scopes."""

    tenant_id: str
    user_id: str
    session_id: str
    oauth_scopes: frozenset[str] = Field(default_factory=frozenset)
    hawcx_device_verified: bool = False

    @field_validator("tenant_id", "user_id", "session_id")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Session identifiers must not be empty.")
        return cleaned

    @property
    def mcp_session_header(self) -> dict[str, str]:
        """Return the MCP session HTTP header dictionary."""
        return {"Mcp-Session-Id": self.session_id}


class AgentSpawnRequest(BaseModel):
    """Specification requested by a creator to spawn an ephemeral sub-agent."""

    agent_name: str
    requested_tools: list[str] = Field(default_factory=list)
    ttl_hours: float = 24.0
    max_depth: int = 1
    dollar_ceiling: float = 50.0
    require_hawcx_for_high_spend: bool = True

    @field_validator("agent_name")
    @classmethod
    def _validate_agent_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("agent_name must not be empty.")
        return cleaned


class SpawnedAgentSpec(BaseModel):
    """Validated, least-privilege ephemeral agent specification."""

    agent_id: str
    agent_name: str
    tenant_id: str
    creator_user_id: str
    mcp_session_id: str
    granted_tools: list[str]
    ttl_hours: float
    max_depth: int
    dollar_ceiling: float
    hawcx_verified: bool
    expires_at_epoch: float


class AgentFactory:
    """Spawns ephemeral agents bounded by creator OAuth scopes, TTL, depth, and spend."""

    def __init__(
        self,
        *,
        max_ttl_hours: float = MAX_TTL_HOURS,
        max_depth: int = MAX_DEPTH,
        max_dollar_ceiling: float = 10_000.0,
        high_spend_threshold: float = 100.0,
    ) -> None:
        if not 0.0 < max_ttl_hours <= MAX_TTL_HOURS:
            raise ValueError(f"max_ttl_hours must be in (0, {MAX_TTL_HOURS}], got {max_ttl_hours}")
        if not 0 <= max_depth <= MAX_DEPTH:
            raise ValueError(f"max_depth must be in [0, {MAX_DEPTH}], got {max_depth}")
        if max_dollar_ceiling < 0:
            raise ValueError(f"max_dollar_ceiling must be non-negative, got {max_dollar_ceiling}")
        if high_spend_threshold < 0:
            raise ValueError(
                f"high_spend_threshold must be non-negative, got {high_spend_threshold}"
            )
        self.max_ttl_hours = max_ttl_hours
        self.max_depth = max_depth
        self.max_dollar_ceiling = max_dollar_ceiling
        self.high_spend_threshold = high_spend_threshold

    @staticmethod
    def intersect_scopes(
        requested_tools: Sequence[str],
        oauth_scopes: AbstractSet[str],
    ) -> list[str]:
        """Return deduplicated requested tools permitted by oauth_scopes."""
        deduped = list(dict.fromkeys(tool.strip() for tool in requested_tools if tool.strip()))
        return [tool for tool in deduped if tool in oauth_scopes]

    def spawn(self, creator: CreatorSession, request: AgentSpawnRequest) -> SpawnedAgentSpec:
        """Validate bounds and OAuth scopes, returning a least-privilege SpawnedAgentSpec."""
        if not 0.0 < request.ttl_hours <= self.max_ttl_hours:
            raise ValueError(
                f"ttl_hours must be in (0, {self.max_ttl_hours}], got {request.ttl_hours}"
            )
        if not 0 <= request.max_depth <= self.max_depth:
            raise ValueError(f"max_depth must be in [0, {self.max_depth}], got {request.max_depth}")
        if not 0.0 <= request.dollar_ceiling <= self.max_dollar_ceiling:
            raise ValueError(
                f"dollar_ceiling must be in [0, {self.max_dollar_ceiling}], "
                f"got {request.dollar_ceiling}"
            )

        deduped_tools = list(
            dict.fromkeys(tool.strip() for tool in request.requested_tools if tool.strip())
        )
        out_of_scope = [tool for tool in deduped_tools if tool not in creator.oauth_scopes]
        if out_of_scope:
            raise PrivilegeEscalationError(
                f"Requested tools exceed creator OAuth scopes for session "
                f"{creator.session_id}: {out_of_scope}",
                out_of_scope_tools=out_of_scope,
            )

        if (
            request.require_hawcx_for_high_spend
            and request.dollar_ceiling > self.high_spend_threshold
            and not creator.hawcx_device_verified
        ):
            raise PrivilegeEscalationError(
                f"Hawcx device verification required when dollar_ceiling "
                f"({request.dollar_ceiling:.2f}) exceeds {self.high_spend_threshold:.2f}."
            )

        granted_tools = self.intersect_scopes(deduped_tools, creator.oauth_scopes)
        now = time.time()
        return SpawnedAgentSpec(
            agent_id=f"agt_{uuid.uuid4().hex[:16]}",
            agent_name=request.agent_name,
            tenant_id=creator.tenant_id,
            creator_user_id=creator.user_id,
            mcp_session_id=creator.session_id,
            granted_tools=granted_tools,
            ttl_hours=request.ttl_hours,
            max_depth=request.max_depth,
            dollar_ceiling=request.dollar_ceiling,
            hawcx_verified=creator.hawcx_device_verified,
            expires_at_epoch=now + (request.ttl_hours * 3600.0),
        )
