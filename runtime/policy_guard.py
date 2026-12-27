"""Policy-controlled sandbox runtime wrapping every plugin and tool execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

_DEFAULT_DESTRUCTIVE_ACTIONS: frozenset[str] = frozenset(
    {"shell_exec", "form_submit", "email_send", "db_mutation"}
)
_PATH_KEYS: tuple[str, ...] = ("path", "file_path", "target_path", "source_path", "paths")
_NETWORK_KEYS: tuple[str, ...] = ("url", "urls", "endpoint", "base_url", "host")
_COMMAND_KEYS: tuple[str, ...] = ("command", "cmd", "shell_command")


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
    destructive_actions: set[str] = Field(
        default_factory=lambda: set(_DEFAULT_DESTRUCTIVE_ACTIONS)
    )
    require_approval_for_writes: bool = True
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


class PolicyGuard:
    """Evaluates file paths, network egress, writes, and hooks before tool execution."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        hooks: Sequence[VerificationHook] | None = None,
    ) -> None:
        self.config = config if config is not None else SandboxConfig()
        self.hooks: tuple[VerificationHook, ...] = tuple(hooks or ())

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
        for key in _PATH_KEYS:
            if key not in payload:
                continue
            for raw in _as_items(payload[key]):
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
        for key in _NETWORK_KEYS:
            if key not in payload:
                continue
            for raw in _as_items(payload[key]):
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
        for key in _COMMAND_KEYS:
            if key not in payload:
                continue
            for raw in _as_items(payload[key]):
                tokens = str(raw).strip().split()
                executable = Path(tokens[0]).name if tokens else ""
                if executable not in self.config.allowed_shell_commands:
                    violations.append(f"shell command not allowed by sandbox allowlist: {raw}")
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
    ) -> PolicyVerdict:
        """Return ALLOW, DENY, or AWAIT_APPROVAL for one tool invocation."""
        effective_read_only = self.config.tool_read_only_overrides.get(tool_name, read_only)
        if action in self.config.destructive_actions:
            effective_read_only = False

        violations: list[str] = []
        violations.extend(self._check_paths(payload, write=not effective_read_only))
        violations.extend(self._check_network(payload))
        violations.extend(self._check_shell(payload))

        if violations:
            return PolicyVerdict(
                decision=PolicyDecision.DENY,
                reason="; ".join(violations),
                tool_name=tool_name,
                action=action,
                read_only=effective_read_only,
                violations=violations,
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
            )

        if not effective_read_only and self.config.require_approval_for_writes:
            if not approval_granted:
                return PolicyVerdict(
                    decision=PolicyDecision.AWAIT_APPROVAL,
                    reason=(
                        f"Write action '{action}' for tool '{tool_name}' requires human approval."
                    ),
                    tool_name=tool_name,
                    action=action,
                    read_only=effective_read_only,
                )
            return PolicyVerdict(
                decision=PolicyDecision.ALLOW,
                reason="Human approval granted for write action.",
                tool_name=tool_name,
                action=action,
                read_only=effective_read_only,
            )

        return PolicyVerdict(
            decision=PolicyDecision.ALLOW,
            reason="Allowed by sandbox policy.",
            tool_name=tool_name,
            action=action,
            read_only=effective_read_only,
        )
