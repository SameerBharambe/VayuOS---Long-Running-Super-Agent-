"""Policy-controlled sandbox runtime wrapping every plugin and tool execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from runtime.identity import AgentIdentity

_DEFAULT_DESTRUCTIVE_ACTIONS: frozenset[str] = frozenset(
    {"shell_exec", "form_submit", "email_send", "db_mutation", "mcp_write"}
)
_PATH_KEYS: tuple[str, ...] = ("path", "file_path", "target_path", "source_path", "paths")
_NETWORK_KEYS: tuple[str, ...] = ("url", "urls", "endpoint", "base_url", "host")
_COMMAND_KEYS: tuple[str, ...] = ("command", "cmd", "shell_command")
_NESTED_ARG_KEYS: tuple[str, ...] = ("arguments", "args", "payload")


ExecutionMode = Literal["PLAN", "APPROVE", "AUTO"]
EXECUTION_MODES: tuple[ExecutionMode, ...] = ("PLAN", "APPROVE", "AUTO")
DEFAULT_EXECUTION_MODE: ExecutionMode = "APPROVE"


class PolicyDecision(StrEnum):
    """Policy gate outcome recorded in execution traces."""

    ALLOW = "ALLOW"
    DENY = "DENY"
    AWAIT_APPROVAL = "AWAIT_APPROVAL"


class PolicyVerdict(BaseModel):
    """Result of evaluating one tool call against the sandbox policy."""

    decision: PolicyDecision
    reason: str
    tool_name: str
    action: str
    read_only: bool
    violations: list[str] = Field(default_factory=list)
    agent_id: str | None = None
    tenant_id: str | None = None
    execution_mode: ExecutionMode = DEFAULT_EXECUTION_MODE


class VerificationOutcome(BaseModel):
    """Verdict returned by an optional runtime verification hook."""

    allowed: bool
    reason: str = ""


@runtime_checkable
class VerificationHook(Protocol):
    """Hook interface for external runtime checks (for example aegis-trust / STREL)."""

    def verify(
        self,
        *,
        tool_name: str,
        action: str,
        read_only: bool,
        payload: Mapping[str, Any],
        trace_id: str | None,
    ) -> VerificationOutcome | None:
        """Return a denial outcome to block, or None/allow to continue."""
        ...


class SandboxConfig(BaseModel):
    """Explicit file, network, and capability policy for tool execution."""

    allowed_read_paths: list[Path] = Field(default_factory=list)
    allowed_write_paths: list[Path] = Field(default_factory=list)
    allowed_egress_hosts: list[str] = Field(default_factory=list)
    allowed_shell_commands: set[str] = Field(default_factory=set)
    tool_read_only_overrides: dict[str, bool] = Field(default_factory=dict)
    tool_scopes: dict[str, str] = Field(default_factory=dict)
    destructive_actions: set[str] = Field(
        default_factory=lambda: set(_DEFAULT_DESTRUCTIVE_ACTIONS)
    )
    require_approval_for_writes: bool = True
    auto_approved_plugins: set[str] = Field(default_factory=set)
    workspace_root: Path | None = None


def _as_items(value: Any) -> list[Any]:
    """Normalize a scalar or container payload value into a list."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


def _extract_host(value: str) -> str | None:
    """Extract a lowercased hostname from a URL, host:port, or bare host string."""
    candidate = value.strip()
    if not candidate:
        return None
    parsed = urlsplit(candidate) if "://" in candidate else urlsplit(f"//{candidate}")
    host = parsed.hostname
    return host.lower() if host else None


def _scope_mappings(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the top-level payload plus nested MCP/tool argument mappings."""
    mappings: list[Mapping[str, Any]] = [payload]
    for key in _NESTED_ARG_KEYS:
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            mappings.append(nested)
    return mappings


class PolicyGuard:
    """Evaluates file paths, network egress, writes, scopes, and hooks per tool call."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        hooks: Sequence[VerificationHook] | None = None,
        execution_mode: ExecutionMode = DEFAULT_EXECUTION_MODE,
    ) -> None:
        if execution_mode not in EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_mode {execution_mode!r}; expected one of {EXECUTION_MODES}"
            )
        self.config = config if config is not None else SandboxConfig()
        self.hooks: tuple[VerificationHook, ...] = tuple(hooks or ())
        self.execution_mode: ExecutionMode = execution_mode

    def _resolve(self, raw: str | Path) -> Path:
        path = Path(raw)
        if not path.is_absolute() and self.config.workspace_root is not None:
            path = self.config.workspace_root / path
        return path.resolve(strict=False)

    @staticmethod
    def _is_within(path: Path, roots: Sequence[Path]) -> bool:
        for root in roots:
            try:
                path.relative_to(root.resolve(strict=False))
            except ValueError:
                continue
            return True
        return False

    def _check_paths(self, payload: Mapping[str, Any], *, write: bool) -> list[str]:
        violations: list[str] = []
        roots = (
            self.config.allowed_write_paths if write else self.config.allowed_read_paths
        )
        mode = "write" if write else "read"
        for mapping in _scope_mappings(payload):
            for key in _PATH_KEYS:
                if key not in mapping:
                    continue
                for raw in _as_items(mapping[key]):
                    if not isinstance(raw, (str, Path)):
                        violations.append(f"{key}: path value must be a string")
                        continue
                    resolved = self._resolve(raw)
                    if not self._is_within(resolved, roots):
                        violations.append(
                            f"{mode} path not allowed by sandbox allowlist: {resolved}"
                        )
        return violations

    def _check_network(self, payload: Mapping[str, Any]) -> list[str]:
        violations: list[str] = []
        allowed = {host.strip().lower() for host in self.config.allowed_egress_hosts}
        for mapping in _scope_mappings(payload):
            for key in _NETWORK_KEYS:
                if key not in mapping:
                    continue
                for raw in _as_items(mapping[key]):
                    if not isinstance(raw, str):
                        violations.append(f"{key}: network target must be a string")
                        continue
                    host = _extract_host(raw)
                    if host is None or host not in allowed:
                        violations.append(
                            f"network egress host not allowed by sandbox allowlist: {raw}"
                        )
        return violations

    def _check_shell(self, payload: Mapping[str, Any]) -> list[str]:
        if not self.config.allowed_shell_commands:
            return []
        violations: list[str] = []
        for mapping in _scope_mappings(payload):
            for key in _COMMAND_KEYS:
                if key not in mapping:
                    continue
                for raw in _as_items(mapping[key]):
                    tokens = str(raw).strip().split()
                    executable = Path(tokens[0]).name if tokens else ""
                    if executable not in self.config.allowed_shell_commands:
                        violations.append(
                            f"shell command not allowed by sandbox allowlist: {raw}"
                        )
        return violations

    def evaluate(
        self,
        tool_name: str,
        *,
        read_only: bool,
        action: str,
        payload: Mapping[str, Any],
        approval_granted: bool = False,
        trace_id: str | None = None,
        identity: AgentIdentity | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> PolicyVerdict:
        """Return ALLOW, DENY, or AWAIT_APPROVAL for one tool invocation under the mode."""
        mode: ExecutionMode = (
            self.execution_mode if execution_mode is None else execution_mode
        )
        if mode not in EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution_mode {mode!r}; expected one of {EXECUTION_MODES}"
            )
        effective_read_only = self.config.tool_read_only_overrides.get(tool_name, read_only)
        is_destructive = action in self.config.destructive_actions
        if is_destructive:
            effective_read_only = False

        violations: list[str] = []
        violations.extend(self._check_paths(payload, write=not effective_read_only))
        violations.extend(self._check_network(payload))
        violations.extend(self._check_shell(payload))

        required_scope = self.config.tool_scopes.get(tool_name)
        if required_scope is not None and identity is not None:
            if not identity.has_scope(required_scope):
                violations.append(
                    f"agent {identity.agent_id!r} lacks required scope {required_scope!r} "
                    f"for tool {tool_name!r}"
                )

        agent_id = identity.agent_id if identity is not None else None
        tenant_id = identity.tenant_id if identity is not None else None

        if violations:
            return PolicyVerdict(
                decision=PolicyDecision.DENY,
                reason="; ".join(violations),
                tool_name=tool_name,
                action=action,
                read_only=effective_read_only,
                violations=violations,
                agent_id=agent_id,
                tenant_id=tenant_id,
                execution_mode=mode,
            )

        for hook in self.hooks:
            try:
                outcome = hook.verify(
                    tool_name=tool_name,
                    action=action,
                    read_only=effective_read_only,
                    payload=payload,
                    trace_id=trace_id,
                )
            except Exception as exc:  # noqa: BLE001
                violations.append(f"verification hook error: {type(exc).__name__}: {exc}")
                continue
            if outcome is not None and not outcome.allowed:
                violations.append(outcome.reason or "denied by verification hook")

        if violations:
            return PolicyVerdict(
                decision=PolicyDecision.DENY,
                reason="; ".join(violations),
                tool_name=tool_name,
                action=action,
                read_only=effective_read_only,
                violations=violations,
                agent_id=agent_id,
                tenant_id=tenant_id,
                execution_mode=mode,
            )

        if not effective_read_only:
            if mode == "PLAN":
                return PolicyVerdict(
                    decision=PolicyDecision.DENY,
                    reason=(
                        "Execution mode PLAN is strictly read-only; "
                        f"write action '{action}' for tool '{tool_name}' is blocked."
                    ),
                    tool_name=tool_name,
                    action=action,
                    read_only=effective_read_only,
                    agent_id=agent_id,
                    tenant_id=tenant_id,
                    execution_mode=mode,
                )
            if (
                mode == "AUTO"
                and not is_destructive
                and tool_name in self.config.auto_approved_plugins
            ):
                return PolicyVerdict(
                    decision=PolicyDecision.ALLOW,
                    reason=(
                        "Execution mode AUTO auto-approved non-destructive write for "
                        f"pre-scoped plugin '{tool_name}'."
                    ),
                    tool_name=tool_name,
                    action=action,
                    read_only=effective_read_only,
                    agent_id=agent_id,
                    tenant_id=tenant_id,
                    execution_mode=mode,
                )

        if not effective_read_only and self.config.require_approval_for_writes:
            if not approval_granted:
                return PolicyVerdict(
                    decision=PolicyDecision.AWAIT_APPROVAL,
                    reason=(
                        f"Write action '{action}' for tool '{tool_name}' requires human "
                        f"approval (mode {mode})."
                    ),
                    tool_name=tool_name,
                    action=action,
                    read_only=effective_read_only,
                    agent_id=agent_id,
                    tenant_id=tenant_id,
                    execution_mode=mode,
                )
            return PolicyVerdict(
                decision=PolicyDecision.ALLOW,
                reason="Human approval granted for write action.",
                tool_name=tool_name,
                action=action,
                read_only=effective_read_only,
                agent_id=agent_id,
                tenant_id=tenant_id,
                execution_mode=mode,
            )

        return PolicyVerdict(
            decision=PolicyDecision.ALLOW,
            reason="Allowed by sandbox policy.",
            tool_name=tool_name,
            action=action,
            read_only=effective_read_only,
            agent_id=agent_id,
            tenant_id=tenant_id,
            execution_mode=mode,
        )
