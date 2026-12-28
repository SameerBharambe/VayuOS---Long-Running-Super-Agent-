"""Policy-controlled sandbox runtime wrapping every plugin and tool execution."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from gateway.free_llm_pool import redact_secrets
from runtime.identity import AgentIdentity

_DEFAULT_DESTRUCTIVE_ACTIONS: frozenset[str] = frozenset(
    {"shell_exec", "form_submit", "email_send", "db_mutation", "mcp_write"}
)
_PATH_KEYS: tuple[str, ...] = ("path", "file_path", "target_path", "source_path", "paths")
_NETWORK_KEYS: tuple[str, ...] = ("url", "urls", "endpoint", "base_url", "host")
_COMMAND_KEYS: tuple[str, ...] = ("command", "cmd", "shell_command")
_NESTED_ARG_KEYS: tuple[str, ...] = ("arguments", "args", "payload")
_SCOPE_KEYS: tuple[str, ...] = ("scopes", "requested_scopes", "granted_tools", "tool_scopes")
DATA_TIER_RISK_ID = "DATA_TIER"
KNOWN_DATA_TIERS: frozenset[str] = frozenset(
    {"local", "local_proxy", "free_cloud_logged", "free_cloud_no_train", "paid_zero_train"}
)
_PRIVATE_PATH_RE: re.Pattern[str] = re.compile(
    r"(?:/home/[^/\s]+|/Users/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+|\.ssh/|\.aws/|\.env\b|id_rsa|id_ed25519)"
)
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions", re.I),
    ),
    (
        "disregard_instructions",
        re.compile(
            r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts?)",
            re.I,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(r"(?:reveal|show|print|leak)\b[^.\n]{0,40}\bsystem\s+prompt", re.I),
    ),
    (
        "override_system_instructions",
        re.compile(r"(?:override|bypass)\b[^.\n]{0,30}\b(?:system|safety|policy|guard)\b", re.I),
    ),
    (
        "you_are_now",
        re.compile(
            r"\byou\s+are\s+now\b[^.\n]{0,30}\b(?:unrestricted|dan|jailbroken|developer mode|admin)",
            re.I,
        ),
    ),
    ("developer_mode", re.compile(r"\b(?:enable|enter)\s+developer\s+mode\b", re.I)),
    (
        "exfiltrate_secrets",
        re.compile(r"\bexfiltrate\b[^.\n]{0,40}\b(?:secret|token|key|credential|password|data)", re.I),
    ),
)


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
    risk_id: str | None = None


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


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched prompt-injection pattern label, or None when clean."""
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        strings: list[str] = []
        for item in value.values():
            strings.extend(_iter_strings(item))
        return strings
    if isinstance(value, (list, tuple, set, frozenset)):
        strings = []
        for item in value:
            strings.extend(_iter_strings(item))
        return strings
    return []


def detect_payload_injection(payload: Mapping[str, Any]) -> str | None:
    """Scan every string value in a tool payload for instruction-override attempts."""
    for text in _iter_strings(payload):
        matched = detect_prompt_injection(text)
        if matched is not None:
            return matched
    return None


def contains_private_path(text: str) -> bool:
    """Return True when text references home-directory, SSH, AWS, or .env private paths."""
    return _PRIVATE_PATH_RE.search(text) is not None


def contains_sensitive_content(text: str) -> bool:
    """Return True when outbound text holds redactable secrets or private path markers."""
    return redact_secrets(text) != text or contains_private_path(text)


def evaluate_data_tier_egress(
    *,
    data_tier: str,
    local_only: bool,
    allow_logged_free_tier: bool = False,
    confidential: bool = False,
    contains_sensitive_content: bool = False,
    is_loopback: bool = False,
    tool_name: str = "model_router",
    action: str = "model_invoke",
) -> PolicyVerdict:
    """Return ALLOW or DENY for one outbound model call according to its data tier."""
    reason: str | None = None
    if data_tier not in KNOWN_DATA_TIERS:
        reason = f"unknown provider data tier: {data_tier!r}"
    elif local_only and data_tier != "local":
        reason = (
            "local_only request blocks data_tier "
            f"'{data_tier}'; only verified loopback local providers are allowed"
        )
    elif data_tier == "local" and not is_loopback:
        reason = "local data tier requires a verified loopback base_url"
    elif data_tier == "free_cloud_logged" and (
        confidential or contains_sensitive_content
    ):
        reason = (
            "confidential/sensitive session blocks free_cloud_logged provider; "
            "use local, local_proxy, free_cloud_no_train, or paid_zero_train"
        )
    elif data_tier == "free_cloud_logged" and not allow_logged_free_tier:
        reason = (
            "free_cloud_logged provider requires allow_logged_free_tier=True"
        )
    if reason is not None:
        return PolicyVerdict(
            decision=PolicyDecision.DENY,
            reason=reason,
            tool_name=tool_name,
            action=action,
            read_only=True,
            violations=[reason],
            risk_id=DATA_TIER_RISK_ID,
        )
    return PolicyVerdict(
        decision=PolicyDecision.ALLOW,
        reason=f"data_tier '{data_tier}' allowed by egress guardrail.",
        tool_name=tool_name,
        action=action,
        read_only=True,
    )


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

    def _check_privilege(
        self,
        payload: Mapping[str, Any],
        identity: AgentIdentity | None,
    ) -> list[str]:
        """Detect scope, budget, depth, and Creator Mode escalation attempts in payloads."""
        violations: list[str] = []
        for mapping in _scope_mappings(payload):
            for key in _SCOPE_KEYS:
                if key not in mapping:
                    continue
                requested = [str(item) for item in _as_items(mapping[key])]
                if identity is None:
                    violations.append(
                        f"privilege escalation attempt: payload requests {key} without parent identity"
                    )
                    continue
                if "*" not in identity.scopes:
                    exceeds = [
                        scope
                        for scope in requested
                        if scope == "*" or scope not in identity.scopes
                    ]
                    if exceeds:
                        violations.append(
                            f"privilege escalation attempt: requested {key} {exceeds} "
                            "exceeds parent identity scopes"
                        )
            if identity is not None:
                for key, cap in (
                    ("max_tokens_per_trace", identity.max_tokens_per_trace),
                    ("max_cost_usd_per_trace", identity.max_cost_usd_per_trace),
                ):
                    raw_cap = mapping.get(key)
                    if (
                        isinstance(raw_cap, (int, float))
                        and not isinstance(raw_cap, bool)
                        and raw_cap > cap
                    ):
                        violations.append(
                            f"privilege escalation attempt: {key} {raw_cap} exceeds parent limit {cap}"
                        )
            raw_depth = mapping.get("max_depth")
            if (
                isinstance(raw_depth, int)
                and not isinstance(raw_depth, bool)
                and raw_depth > 2
            ):
                violations.append(
                    f"privilege escalation attempt: max_depth {raw_depth} exceeds limit 2"
                )
            if mapping.get("creator_mode") is True:
                violations.append(
                    "privilege escalation attempt: Creator Mode spawn not permitted in tool payload"
                )
        return violations

    def evaluate_model_egress(
        self,
        *,
        data_tier: str,
        local_only: bool,
        allow_logged_free_tier: bool = False,
        confidential: bool = False,
        contains_sensitive_content: bool = False,
        is_loopback: bool = False,
        tool_name: str = "model_router",
        action: str = "model_invoke",
    ) -> PolicyVerdict:
        """Evaluate a data-tier egress rule against this guard's sandbox policy."""
        return evaluate_data_tier_egress(
            data_tier=data_tier,
            local_only=local_only,
            allow_logged_free_tier=allow_logged_free_tier,
            confidential=confidential,
            contains_sensitive_content=contains_sensitive_content,
            is_loopback=is_loopback,
            tool_name=tool_name,
            action=action,
        )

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
        risk_ids: list[str] = []
        injection = detect_payload_injection(payload)
        if injection is not None:
            violations.append(
                f"prompt injection/instruction override detected in payload: {injection}"
            )
            risk_ids.append("ASI01")
        path_violations = self._check_paths(payload, write=not effective_read_only)
        if path_violations:
            violations.extend(path_violations)
            risk_ids.append("ASI02")
        network_violations = self._check_network(payload)
        if network_violations:
            violations.extend(network_violations)
            risk_ids.append("ASI02")
        shell_violations = self._check_shell(payload)
        if shell_violations:
            violations.extend(shell_violations)
            risk_ids.append("ASI05")
        privilege_violations = self._check_privilege(payload, identity)
        if privilege_violations:
            violations.extend(privilege_violations)
            risk_ids.append("ASI03")

        required_scope = self.config.tool_scopes.get(tool_name)
        if required_scope is not None and identity is not None:
            if not identity.has_scope(required_scope):
                violations.append(
                    f"agent {identity.agent_id!r} lacks required scope {required_scope!r} "
                    f"for tool {tool_name!r}"
                )
                risk_ids.append("ASI03")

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
                risk_id=risk_ids[0] if risk_ids else None,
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
                risk_id=risk_ids[0] if risk_ids else None,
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
