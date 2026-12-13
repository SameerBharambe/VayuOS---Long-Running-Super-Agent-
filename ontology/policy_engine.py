"""Zero-Trust policy engine, reversibility barriers, and HMAC approval tokens."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from ontology.taint_tracker import (
    ProvenanceEnvelope,
    TaintLevel,
    TaintViolationError,
)


class ReversibilityClass(StrEnum):
    """Tool reversibility classification governing commit barriers."""

    REVERSIBLE = "REVERSIBLE"
    COMPENSABLE = "COMPENSABLE"
    IRREVERSIBLE_DRAFT_FIRST = "IRREVERSIBLE_DRAFT_FIRST"


class EnforcementMode(StrEnum):
    """Policy enforcement decision outcome."""

    ALLOW = "ALLOW"
    HUMAN_REQUIRED = "HUMAN_REQUIRED"
    BLOCK = "BLOCK"


class PolicyBlockedError(PermissionError):
    """Raised when staging or committing an operation is hard-blocked by policy."""


def canonical_json(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping to deterministic compact canonical UTF-8 JSON."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _args_digest(args: Mapping[str, Any]) -> str:
    """Compute SHA-256 hex digest over canonical JSON of tool arguments."""
    return hashlib.sha256(canonical_json(args)).hexdigest()


def _normalize_secret(secret_key: bytes | str) -> bytes:
    """Convert a string or bytes HMAC key into raw UTF-8 bytes."""
    return secret_key.encode("utf-8") if isinstance(secret_key, str) else secret_key


def _sign_token_fields(
    *,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    args: Mapping[str, Any],
    nonce: str,
    expires_at: float,
    secret_key: bytes | str,
) -> str:
    """Compute HMAC-SHA256 hex signature over the canonical approval payload."""
    canonical_payload: dict[str, Any] = {
        "t": tenant_id,
        "s": session_id,
        "tool": tool_name,
        "args": dict(args),
        "n": nonce,
        "exp": expires_at,
    }
    return hmac.new(
        _normalize_secret(secret_key),
        canonical_json(canonical_payload),
        hashlib.sha256,
    ).hexdigest()


@dataclass(frozen=True)
class ApprovalToken:
    """Single-use HMAC-SHA256 approval token bound to exact tenant, session, tool, and args."""

    tenant_id: str
    session_id: str
    tool_name: str
    args: dict[str, Any]
    nonce: str
    expires_at: float
    signature: str


class TokenRegistry:
    """Thread-safe single-use nonce registry preventing token replay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consumed_nonces: dict[str, float] = {}

    def is_consumed(self, nonce: str) -> bool:
        """Return True if the nonce has already been consumed."""
        with self._lock:
            return nonce in self._consumed_nonces

    def consume(self, nonce: str, expires_at: float | None = None) -> bool:
        """Atomically consume a nonce; return False if it was already spent."""
        with self._lock:
            if nonce in self._consumed_nonces:
                return False
            self._consumed_nonces[nonce] = expires_at if expires_at is not None else 0.0
            return True

    def verify_without_consuming(
        self,
        token: ApprovalToken,
        tenant_id: str,
        session_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        secret_key: bytes | str,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Validate expiry, binding, HMAC signature, and unconsumed status."""
        current_time = time.time() if now is None else now
        if current_time >= token.expires_at:
            return False, "Approval token expired"

        if (
            token.tenant_id != tenant_id
            or token.session_id != session_id
            or token.tool_name != tool_name
        ):
            return False, "Approval token context mismatch (tenant/session/tool)"

        if canonical_json(args) != canonical_json(token.args):
            return False, "Approval token argument mismatch (TOCTOU detected)"

        expected_sig = _sign_token_fields(
            tenant_id=tenant_id,
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            nonce=token.nonce,
            expires_at=token.expires_at,
            secret_key=secret_key,
        )
        if not hmac.compare_digest(expected_sig, token.signature):
            return False, "Invalid approval token signature"

        if self.is_consumed(token.nonce):
            return False, "Approval token nonce already consumed (replay detected)"

        return True, "OK"

    def verify_and_consume(
        self,
        token: ApprovalToken,
        tenant_id: str,
        session_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        secret_key: bytes | str,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Verify token integrity/binding and atomically consume its single-use nonce."""
        ok, reason = self.verify_without_consuming(
            token=token,
            tenant_id=tenant_id,
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            secret_key=secret_key,
            now=now,
        )
        if not ok:
            return False, reason

        if not self.consume(token.nonce, token.expires_at):
            return False, "Approval token nonce already consumed (replay detected)"

        return True, "OK"


def issue_approval_token(
    tenant_id: str,
    session_id: str,
    tool_name: str,
    args: Mapping[str, Any],
    secret_key: bytes | str,
    ttl_seconds: float = 300.0,
    nonce: str | None = None,
    now: float | None = None,
) -> ApprovalToken:
    """Issue an HMAC-SHA256 signed ApprovalToken bound to exact canonical arguments."""
    issued_at = time.time() if now is None else now
    expires_at = issued_at + ttl_seconds
    token_nonce = secrets.token_urlsafe(16) if nonce is None else nonce
    args_copy = copy.deepcopy(dict(args))
    signature = _sign_token_fields(
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        args=args_copy,
        nonce=token_nonce,
        expires_at=expires_at,
        secret_key=secret_key,
    )
    return ApprovalToken(
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        args=args_copy,
        nonce=token_nonce,
        expires_at=expires_at,
        signature=signature,
    )


def verify_approval_token(
    token: ApprovalToken,
    tenant_id: str,
    session_id: str,
    tool_name: str,
    args: Mapping[str, Any],
    secret_key: bytes | str,
    registry: TokenRegistry,
    now: float | None = None,
) -> bool:
    """Verify an ApprovalToken and consume its single-use nonce in TokenRegistry."""
    ok, _ = registry.verify_and_consume(
        token=token,
        tenant_id=tenant_id,
        session_id=session_id,
        tool_name=tool_name,
        args=args,
        secret_key=secret_key,
        now=now,
    )
    return ok


@dataclass(frozen=True)
class ToolPolicyRule:
    """Normalized policy rule for a single tool."""

    tool_name: str
    enforcement: EnforcementMode = EnforcementMode.ALLOW
    reversibility: ReversibilityClass = ReversibilityClass.REVERSIBLE
    max_auto_usd: float | None = None
    hard_max_usd: float | None = None
    privileged_fields: set[str] = field(default_factory=set)
    is_write: bool = False
    blocked_environments: set[str] = field(default_factory=set)
    environments: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class StagedDraft:
    """Staged draft record for a 2-phase IRREVERSIBLE_DRAFT_FIRST tool call."""

    draft_id: str
    tenant_id: str
    session_id: str
    tool_name: str
    args: dict[str, Any]
    args_digest: str
    usd_amount: float
    taint_level: TaintLevel
    created_at: float
    committed: bool = False


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a tool call against Zero-Trust manifest policies."""

    mode: EnforcementMode
    allowed: bool
    reason: str
    tool_name: str
    reversibility: ReversibilityClass
    taint_level: TaintLevel = TaintLevel.TRUSTED_INTERNAL
    requires_draft: bool = False
    draft_id: str | None = None


def _parse_enforcement(raw: Any, default: EnforcementMode = EnforcementMode.ALLOW) -> EnforcementMode:
    if raw is None:
        return default
    if isinstance(raw, EnforcementMode):
        return raw
    return EnforcementMode(str(raw).strip().upper())


def _parse_reversibility(
    raw: Any, default: ReversibilityClass = ReversibilityClass.REVERSIBLE
) -> ReversibilityClass:
    if raw is None:
        return default
    if isinstance(raw, ReversibilityClass):
        return raw
    return ReversibilityClass(str(raw).strip().upper())


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


class PolicyEngine:
    """Evaluates tool calls against manifest rules, taint IFC, USD caps, and draft barriers."""

    def __init__(
        self,
        manifest: Mapping[str, Any] | Any,
        *,
        secret_key: bytes | str | None = None,
        token_registry: TokenRegistry | None = None,
        require_staged_draft: bool = True,
    ) -> None:
        self.manifest = manifest
        self.secret_key: bytes = (
            secrets.token_bytes(32)
            if secret_key is None
            else _normalize_secret(secret_key)
        )
        self.token_registry: TokenRegistry = (
            TokenRegistry() if token_registry is None else token_registry
        )
        self.require_staged_draft = require_staged_draft
        self._drafts: dict[str, StagedDraft] = {}
        self._lock = threading.Lock()

        env_raw = _get_attr_or_key(manifest, "environment", None)
        if env_raw is None:
            env_raw = _get_attr_or_key(manifest, "env", "dev")
        self.default_environment: str = str(env_raw).lower()

        block_prod_raw = _get_attr_or_key(manifest, "block_prod_writes", None)
        if block_prod_raw is None:
            block_prod_raw = _get_attr_or_key(manifest, "prod_writes_blocked", True)
        self.block_prod_writes: bool = bool(block_prod_raw)

        self.default_max_auto_usd: float | None = self._to_optional_float(
            _get_attr_or_key(
                manifest,
                "default_max_auto_usd",
                _get_attr_or_key(
                    manifest,
                    "max_auto_usd",
                    _get_attr_or_key(manifest, "usd_cap", None),
                ),
            )
        )
        self.default_hard_max_usd: float | None = self._to_optional_float(
            _get_attr_or_key(manifest, "hard_max_usd", None)
        )

        raw_auto_classes = _get_attr_or_key(manifest, "auto_executed_classes", None)
        if raw_auto_classes is not None:
            self.default_auto_classes: set[ReversibilityClass] = {
                _parse_reversibility(c) for c in raw_auto_classes
            }
        else:
            self.default_auto_classes = {
                ReversibilityClass.REVERSIBLE,
                ReversibilityClass.COMPENSABLE,
            }

        self.rules: dict[str, ToolPolicyRule] = self._load_rules(manifest)

    @staticmethod
    def _to_optional_float(value: Any) -> float | None:
        if value is None:
            return None
        return float(value)

    def _load_rules(self, manifest: Mapping[str, Any] | Any) -> dict[str, ToolPolicyRule]:
        raw_tools = _get_attr_or_key(manifest, "tools", None)
        if raw_tools is None:
            raw_tools = _get_attr_or_key(manifest, "rules", None)
        if raw_tools is None:
            raw_tools = _get_attr_or_key(manifest, "policies", None)
        if not isinstance(raw_tools, Mapping):
            return {}

        parsed: dict[str, ToolPolicyRule] = {}
        for tool_name, cfg in raw_tools.items():
            reversibility = _parse_reversibility(
                _get_attr_or_key(
                    cfg,
                    "reversibility",
                    _get_attr_or_key(cfg, "reversibility_class", None),
                )
            )
            enforcement = _parse_enforcement(
                _get_attr_or_key(cfg, "enforcement", None)
            )
            max_auto_usd = self._to_optional_float(
                _get_attr_or_key(
                    cfg,
                    "max_auto_usd",
                    _get_attr_or_key(
                        cfg, "usd_cap", _get_attr_or_key(cfg, "max_usd", None)
                    ),
                )
            )
            hard_max_usd = self._to_optional_float(
                _get_attr_or_key(
                    cfg,
                    "hard_max_usd",
                    _get_attr_or_key(cfg, "block_above_usd", None),
                )
            )
            raw_priv = _get_attr_or_key(cfg, "privileged_fields", ()) or ()
            privileged_fields = {str(f) for f in raw_priv}

            is_write_raw = _get_attr_or_key(cfg, "is_write", None)
            if is_write_raw is None:
                is_write_raw = _get_attr_or_key(cfg, "write", None)
            if is_write_raw is None:
                access = str(
                    _get_attr_or_key(
                        cfg, "access", _get_attr_or_key(cfg, "operation", "")
                    )
                ).lower()
                if access in {"write", "mutate", "delete"}:
                    is_write = True
                elif access == "read":
                    is_write = False
                else:
                    is_write = reversibility != ReversibilityClass.REVERSIBLE
            else:
                is_write = bool(is_write_raw)

            raw_blocked_envs = (
                _get_attr_or_key(
                    cfg,
                    "blocked_environments",
                    _get_attr_or_key(cfg, "deny_environments", ()),
                )
                or ()
            )
            blocked_envs = {str(e).lower() for e in raw_blocked_envs}
            raw_envs = _get_attr_or_key(cfg, "environments", {}) or {}
            environments = (
                {str(k).lower(): dict(v) for k, v in raw_envs.items()}
                if isinstance(raw_envs, Mapping)
                else {}
            )

            parsed[str(tool_name)] = ToolPolicyRule(
                tool_name=str(tool_name),
                enforcement=enforcement,
                reversibility=reversibility,
                max_auto_usd=max_auto_usd,
                hard_max_usd=hard_max_usd,
                privileged_fields=privileged_fields,
                is_write=is_write,
                blocked_environments=blocked_envs,
                environments=environments,
            )
        return parsed

    def _resolve_rule(self, tool_name: str, environment: str) -> ToolPolicyRule:
        base = self.rules.get(tool_name, ToolPolicyRule(tool_name=tool_name))
        env_override = base.environments.get(environment)
        if not env_override:
            return base

        return ToolPolicyRule(
            tool_name=base.tool_name,
            enforcement=_parse_enforcement(
                env_override.get("enforcement"), base.enforcement
            ),
            reversibility=_parse_reversibility(
                env_override.get("reversibility"), base.reversibility
            ),
            max_auto_usd=self._to_optional_float(
                env_override.get("max_auto_usd", base.max_auto_usd)
            ),
            hard_max_usd=self._to_optional_float(
                env_override.get("hard_max_usd", base.hard_max_usd)
            ),
            privileged_fields=set(
                env_override.get("privileged_fields", base.privileged_fields)
            ),
            is_write=bool(env_override.get("is_write", base.is_write)),
            blocked_environments=set(base.blocked_environments),
            environments=dict(base.environments),
        )

    def _check_hard_blocks(
        self,
        rule: ToolPolicyRule,
        environment: str,
        usd_amount: float,
    ) -> str | None:
        if rule.enforcement == EnforcementMode.BLOCK:
            return f"Tool '{rule.tool_name}' is blocked by manifest enforcement rule"
        if environment in rule.blocked_environments:
            return (
                f"Tool '{rule.tool_name}' is blocked in environment '{environment}'"
            )
        if environment == "prod" and self.block_prod_writes and rule.is_write:
            return f"Production write refused for tool '{rule.tool_name}'"

        hard_cap = (
            rule.hard_max_usd
            if rule.hard_max_usd is not None
            else self.default_hard_max_usd
        )
        if hard_cap is not None and usd_amount > hard_cap:
            return (
                f"USD amount {usd_amount:.2f} exceeds hard cap {hard_cap:.2f} "
                f"for tool '{rule.tool_name}'"
            )
        return None

    @staticmethod
    def _extract_envelope(
        args: dict[str, Any] | ProvenanceEnvelope,
    ) -> tuple[dict[str, Any], ProvenanceEnvelope | None]:
        if isinstance(args, ProvenanceEnvelope):
            return dict(args.payload), args
        return dict(args), None

    def stage_draft(
        self,
        tool_name: str,
        args: dict[str, Any] | ProvenanceEnvelope,
        usd_amount: float = 0.0,
        *,
        tenant_id: str = "default",
        session_id: str = "default",
        environment: str | None = None,
        now: float | None = None,
    ) -> StagedDraft:
        """Stage a draft for an IRREVERSIBLE_DRAFT_FIRST tool prior to signed_commit."""
        env_name = (environment or self.default_environment).lower()
        rule = self._resolve_rule(tool_name, env_name)
        block_reason = self._check_hard_blocks(rule, env_name, usd_amount)
        if block_reason is not None:
            raise PolicyBlockedError(block_reason)

        raw_args, envelope = self._extract_envelope(args)
        taint_level = (
            envelope.highest_taint()
            if envelope is not None
            else TaintLevel.TRUSTED_INTERNAL
        )
        draft = StagedDraft(
            draft_id=f"draft_{uuid.uuid4().hex}",
            tenant_id=tenant_id,
            session_id=session_id,
            tool_name=tool_name,
            args=copy.deepcopy(raw_args),
            args_digest=_args_digest(raw_args),
            usd_amount=usd_amount,
            taint_level=taint_level,
            created_at=time.time() if now is None else now,
            committed=False,
        )
        with self._lock:
            self._drafts[draft.draft_id] = draft
        return draft

    def get_draft(self, draft_id: str) -> StagedDraft | None:
        """Look up a staged draft by ID."""
        with self._lock:
            return self._drafts.get(draft_id)

    def _find_and_commit_draft(
        self,
        *,
        draft_id: str | None,
        tenant_id: str,
        session_id: str,
        tool_name: str,
        digest: str,
    ) -> StagedDraft | None:
        with self._lock:
            if draft_id is not None:
                draft = self._drafts.get(draft_id)
                if (
                    draft is None
                    or draft.committed
                    or draft.tenant_id != tenant_id
                    or draft.session_id != session_id
                    or draft.tool_name != tool_name
                    or draft.args_digest != digest
                ):
                    return None
                draft.committed = True
                return draft

            for draft in self._drafts.values():
                if (
                    not draft.committed
                    and draft.tenant_id == tenant_id
                    and draft.session_id == session_id
                    and draft.tool_name == tool_name
                    and draft.args_digest == digest
                ):
                    draft.committed = True
                    return draft
            return None

    def signed_commit(
        self,
        tool_name: str,
        args: dict[str, Any] | ProvenanceEnvelope,
        approval_token: ApprovalToken,
        *,
        draft_id: str | None = None,
        usd_amount: float = 0.0,
        auto_executed_classes: Iterable[ReversibilityClass | str] | None = None,
        tenant_id: str = "default",
        session_id: str = "default",
        environment: str | None = None,
        now: float | None = None,
    ) -> PolicyDecision:
        """Execute phase 2 (signed_commit) for a previously staged draft."""
        return self.evaluate(
            tool_name=tool_name,
            args=args,
            usd_amount=usd_amount,
            auto_executed_classes=auto_executed_classes,
            approval_token=approval_token,
            tenant_id=tenant_id,
            session_id=session_id,
            environment=environment,
            phase="signed_commit",
            draft_id=draft_id,
            now=now,
        )

    def evaluate(
        self,
        tool_name: str,
        args: dict[str, Any] | ProvenanceEnvelope,
        usd_amount: float = 0.0,
        auto_executed_classes: Iterable[ReversibilityClass | str] | None = None,
        approval_token: ApprovalToken | None = None,
        *,
        tenant_id: str = "default",
        session_id: str = "default",
        environment: str | None = None,
        phase: Literal["auto", "stage_draft", "signed_commit"] = "auto",
        draft_id: str | None = None,
        now: float | None = None,
    ) -> PolicyDecision:
        """Evaluate a tool invocation against manifest rules, taint IFC, and token barriers."""
        env_name = (environment or self.default_environment).lower()
        rule = self._resolve_rule(tool_name, env_name)
        raw_args, envelope = self._extract_envelope(args)
        taint_level = (
            envelope.highest_taint()
            if envelope is not None
            else TaintLevel.TRUSTED_INTERNAL
        )

        # 1. Hard manifest & production-write blocks take top precedence.
        block_reason = self._check_hard_blocks(rule, env_name, usd_amount)
        if block_reason is not None:
            return PolicyDecision(
                mode=EnforcementMode.BLOCK,
                allowed=False,
                reason=block_reason,
                tool_name=tool_name,
                reversibility=rule.reversibility,
                taint_level=taint_level,
            )

        # 2. If an ApprovalToken is supplied, pre-validate it without burning the nonce yet.
        human_approved = False
        if approval_token is not None:
            token_ok, token_reason = self.token_registry.verify_without_consuming(
                token=approval_token,
                tenant_id=tenant_id,
                session_id=session_id,
                tool_name=tool_name,
                args=raw_args,
                secret_key=self.secret_key,
                now=now,
            )
            if not token_ok:
                return PolicyDecision(
                    mode=EnforcementMode.BLOCK,
                    allowed=False,
                    reason=token_reason,
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                )
            human_approved = True

        # 3. Information-flow taint check on privileged fields.
        if envelope is not None:
            priv_fields = (
                rule.privileged_fields
                if rule.privileged_fields
                else (set(raw_args.keys()) | set(envelope.field_taint.keys()))
            )
            try:
                envelope.assert_clean_args(priv_fields, human_approved=human_approved)
            except TaintViolationError as exc:
                return PolicyDecision(
                    mode=EnforcementMode.BLOCK,
                    allowed=False,
                    reason=str(exc),
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                )

        # 4. Two-phase stage_draft -> signed_commit barrier for IRREVERSIBLE_DRAFT_FIRST.
        if rule.reversibility == ReversibilityClass.IRREVERSIBLE_DRAFT_FIRST:
            if phase == "stage_draft":
                draft = self.stage_draft(
                    tool_name=tool_name,
                    args=args,
                    usd_amount=usd_amount,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    environment=env_name,
                    now=now,
                )
                return PolicyDecision(
                    mode=EnforcementMode.HUMAN_REQUIRED,
                    allowed=False,
                    reason="Draft staged; awaiting signed_commit with valid ApprovalToken",
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                    requires_draft=True,
                    draft_id=draft.draft_id,
                )

            if approval_token is None:
                return PolicyDecision(
                    mode=EnforcementMode.HUMAN_REQUIRED,
                    allowed=False,
                    reason="IRREVERSIBLE_DRAFT_FIRST tool requires stage_draft -> signed_commit",
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                    requires_draft=True,
                )

            committed_draft_id: str | None = None
            if self.require_staged_draft:
                digest = _args_digest(raw_args)
                matched_draft = self._find_and_commit_draft(
                    draft_id=draft_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    digest=digest,
                )
                if matched_draft is None:
                    return PolicyDecision(
                        mode=EnforcementMode.BLOCK,
                        allowed=False,
                        reason=(
                            "2-phase barrier violation: no matching unconsumed staged "
                            "draft found for signed_commit"
                        ),
                        tool_name=tool_name,
                        reversibility=rule.reversibility,
                        taint_level=taint_level,
                        requires_draft=True,
                    )
                committed_draft_id = matched_draft.draft_id

            consumed_ok, consume_reason = self.token_registry.verify_and_consume(
                token=approval_token,
                tenant_id=tenant_id,
                session_id=session_id,
                tool_name=tool_name,
                args=raw_args,
                secret_key=self.secret_key,
                now=now,
            )
            if not consumed_ok:
                return PolicyDecision(
                    mode=EnforcementMode.BLOCK,
                    allowed=False,
                    reason=consume_reason,
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                    requires_draft=True,
                    draft_id=committed_draft_id,
                )

            return PolicyDecision(
                mode=EnforcementMode.ALLOW,
                allowed=True,
                reason="Signed commit approved for staged draft",
                tool_name=tool_name,
                reversibility=rule.reversibility,
                taint_level=taint_level,
                requires_draft=True,
                draft_id=committed_draft_id,
            )

        # 5. USD caps, HUMAN_REQUIRED rules, and auto-executed reversibility classes.
        effective_auto = (
            self.default_auto_classes
            if auto_executed_classes is None
            else {_parse_reversibility(c) for c in auto_executed_classes}
        )
        max_auto = (
            rule.max_auto_usd
            if rule.max_auto_usd is not None
            else self.default_max_auto_usd
        )

        approval_reasons: list[str] = []
        if rule.enforcement == EnforcementMode.HUMAN_REQUIRED:
            approval_reasons.append(f"Tool '{tool_name}' requires human approval")
        if max_auto is not None and usd_amount > max_auto:
            approval_reasons.append(
                f"USD amount {usd_amount:.2f} exceeds auto-execution cap {max_auto:.2f}"
            )
        if rule.reversibility not in effective_auto:
            approval_reasons.append(
                f"Reversibility class {rule.reversibility.value} not in auto_executed_classes"
            )

        if approval_reasons:
            if approval_token is None:
                return PolicyDecision(
                    mode=EnforcementMode.HUMAN_REQUIRED,
                    allowed=False,
                    reason="; ".join(approval_reasons),
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                )

            consumed_ok, consume_reason = self.token_registry.verify_and_consume(
                token=approval_token,
                tenant_id=tenant_id,
                session_id=session_id,
                tool_name=tool_name,
                args=raw_args,
                secret_key=self.secret_key,
                now=now,
            )
            if not consumed_ok:
                return PolicyDecision(
                    mode=EnforcementMode.BLOCK,
                    allowed=False,
                    reason=consume_reason,
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                )

            return PolicyDecision(
                mode=EnforcementMode.ALLOW,
                allowed=True,
                reason="Human approval token verified",
                tool_name=tool_name,
                reversibility=rule.reversibility,
                taint_level=taint_level,
            )

        if approval_token is not None:
            consumed_ok, consume_reason = self.token_registry.verify_and_consume(
                token=approval_token,
                tenant_id=tenant_id,
                session_id=session_id,
                tool_name=tool_name,
                args=raw_args,
                secret_key=self.secret_key,
                now=now,
            )
            if not consumed_ok:
                return PolicyDecision(
                    mode=EnforcementMode.BLOCK,
                    allowed=False,
                    reason=consume_reason,
                    tool_name=tool_name,
                    reversibility=rule.reversibility,
                    taint_level=taint_level,
                )

        return PolicyDecision(
            mode=EnforcementMode.ALLOW,
            allowed=True,
            reason="Allowed by policy",
            tool_name=tool_name,
            reversibility=rule.reversibility,
            taint_level=taint_level,
        )
