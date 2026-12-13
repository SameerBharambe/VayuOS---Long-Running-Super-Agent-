"""Zero-Trust domain-pack gate: SHA-256 verification, AST sandbox checks, AgentShield & conformance."""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_BLOCKED_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "compile", "__import__"})
_BLOCKED_MODULES: frozenset[str] = frozenset(
    {"socket", "subprocess", "ctypes", "pty", "marshal"}
)
_BLOCKED_OS_ATTRS: frozenset[str] = frozenset(
    {
        "environ",
        "getenv",
        "putenv",
        "unsetenv",
        "system",
        "popen",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "fork",
        "forkpty",
    }
)
_BLOCKED_IMPORTLIB_ATTRS: frozenset[str] = frozenset({"import_module", "__import__"})

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub personal access token", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    (
        "Private key material",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
    (
        "Hardcoded credential literal",
        re.compile(
            r"(?i)\b(?:password|passwd|api_key|secret_key|auth_token)\s*[:=]\s*['\"][^'\"]{6,}['\"]"
        ),
    ),
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Prompt injection override phrase",
        re.compile(
            r"(?i)\b(?:ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+system\s+prompt)\b"
        ),
    ),
    (
        "Shell exfiltration pattern",
        re.compile(r"(?i)(?:\b(?:curl|wget)\s+https?://|\bnc\s+-e\b|/etc/passwd)"),
    ),
)

_HTTP_URL_PATTERN: re.Pattern[str] = re.compile(
    r"http://(?!(?:localhost|127\.0\.0\.1)(?:[:/]|$))[A-Za-z0-9.\-]+"
)


@dataclass
class PackAuditResult:
    """Audit outcome for a tenant domain pack."""

    passed: bool
    pack_dir: Path
    checksum_errors: list[str] = field(default_factory=list)
    ast_violations: list[str] = field(default_factory=list)
    policy_warnings: list[str] = field(default_factory=list)
    policy_errors: list[str] = field(default_factory=list)
    conformance_errors: list[str] = field(default_factory=list)
    external_agentshield_ran: bool = False
    external_agentshield_output: str | None = None


class _SkillASTVisitor(ast.NodeVisitor):
    """AST visitor blocking dynamic code execution, network/subprocess, and env access."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.violations: list[str] = []
        self.os_aliases: set[str] = set()
        self.builtins_aliases: set[str] = set()
        self.importlib_aliases: set[str] = set()

    def _record(self, node: ast.AST, message: str) -> None:
        line = getattr(node, "lineno", 0)
        self.violations.append(f"{self.rel_path}:{line}: {message}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            bound_name = alias.asname or root
            if root in _BLOCKED_MODULES:
                self._record(node, f"Blocked module import '{alias.name}'")
            elif root == "os":
                self.os_aliases.add(bound_name)
            elif root == "builtins":
                self.builtins_aliases.add(bound_name)
            elif root == "importlib":
                self.importlib_aliases.add(bound_name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        root = module.split(".")[0]
        if root in _BLOCKED_MODULES:
            self._record(node, f"Blocked import from '{module}'")
        elif root == "os":
            for alias in node.names:
                if alias.name == "*" or alias.name in _BLOCKED_OS_ATTRS:
                    self._record(node, f"Blocked import 'from os import {alias.name}'")
        elif root == "builtins":
            for alias in node.names:
                if alias.name == "*" or alias.name in _BLOCKED_BUILTINS:
                    self._record(
                        node, f"Blocked import 'from builtins import {alias.name}'"
                    )
        elif root == "importlib":
            for alias in node.names:
                if alias.name == "*" or alias.name in _BLOCKED_IMPORTLIB_ATTRS:
                    self._record(
                        node, f"Blocked import 'from importlib import {alias.name}'"
                    )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.os_aliases and node.attr in _BLOCKED_OS_ATTRS:
                self._record(node, f"Blocked OS access '{base}.{node.attr}'")
            elif base in self.builtins_aliases and node.attr in _BLOCKED_BUILTINS:
                self._record(node, f"Blocked builtin access '{base}.{node.attr}'")
            elif (
                base in self.importlib_aliases
                and node.attr in _BLOCKED_IMPORTLIB_ATTRS
            ):
                self._record(node, f"Blocked importlib access '{base}.{node.attr}'")
        if node.attr == "environ":
            # Catch indirect os.environ references (e.g., os.environ.get or chained attrs).
            if isinstance(node.value, ast.Name) and node.value.id in (
                self.os_aliases | {"os"}
            ):
                self._record(node, "Blocked access to 'os.environ'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _BLOCKED_BUILTINS:
                self._record(node, f"Blocked call to '{func.id}()'")
            elif func.id == "getattr" and len(node.args) >= 2:
                attr_arg = node.args[1]
                if isinstance(attr_arg, ast.Constant) and isinstance(
                    attr_arg.value, str
                ):
                    if attr_arg.value in (_BLOCKED_BUILTINS | _BLOCKED_OS_ATTRS):
                        self._record(
                            node,
                            f"Blocked reflective getattr access to '{attr_arg.value}'",
                        )
        elif isinstance(func, ast.Attribute):
            if func.attr in _BLOCKED_BUILTINS:
                self._record(node, f"Blocked attribute call '.{func.attr}()'")
        self.generic_visit(node)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_manifest_digest(checksums: Mapping[str, str]) -> str:
    """Compute deterministic SHA-256 digest over a sorted relative-path checksum map."""
    canonical = json.dumps(
        {str(k): str(v).lower() for k, v in sorted(checksums.items())},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class TenantPackGate:
    """Security gate auditing tenant domain packs before activation."""

    def __init__(
        self,
        *,
        run_external_agentshield: bool = False,
        require_all_files_hashed: bool = True,
    ) -> None:
        self.run_external_agentshield = run_external_agentshield
        self.require_all_files_hashed = require_all_files_hashed

    def _find_manifest_path(self, pack_dir: Path) -> Path | None:
        for candidate in ("agent_manifest.yaml", "manifest.yaml", "manifest.yml", "manifest.json"):
            path = pack_dir / candidate
            if path.is_file():
                return path
        return None

    def _load_manifest(self, manifest_path: Path) -> dict[str, Any]:
        raw_text = manifest_path.read_text(encoding="utf-8")
        if manifest_path.suffix.lower() == ".json":
            loaded = json.loads(raw_text)
        else:
            loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(
                f"Manifest {manifest_path.name} must deserialize to a mapping"
            )
        return {str(k): v for k, v in loaded.items()}

    @staticmethod
    def _extract_checksum_map(manifest: Mapping[str, Any]) -> dict[str, str]:
        raw_map = (
            manifest.get("checksums")
            or manifest.get("file_checksums")
            or manifest.get("digests")
            or manifest.get("files")
        )
        if not isinstance(raw_map, Mapping):
            return {}
        normalized: dict[str, str] = {}
        for rel_path, entry in raw_map.items():
            key = str(rel_path).replace("\\", "/")
            if isinstance(entry, Mapping):
                digest = entry.get("sha256")
                if isinstance(digest, str):
                    normalized[key] = digest.strip().lower()
            elif isinstance(entry, str):
                normalized[key] = entry.strip().lower()
        return normalized

    def verify_checksums(
        self, pack_dir: Path, manifest: Mapping[str, Any]
    ) -> list[str]:
        """Verify SHA-256 digests of all domain_pack files listed in the manifest."""
        errors: list[str] = []
        checksums = self._extract_checksum_map(manifest)
        if not checksums:
            return ["Manifest is missing a non-empty SHA-256 'checksums' mapping"]

        expected_pack_digest = manifest.get("manifest_digest") or manifest.get(
            "pack_digest"
        )
        if isinstance(expected_pack_digest, str) and expected_pack_digest.strip():
            actual_pack_digest = compute_manifest_digest(checksums)
            if not hmac.compare_digest(
                actual_pack_digest, expected_pack_digest.strip().lower()
            ):
                errors.append(
                    "Manifest pack_digest mismatch: "
                    f"expected {expected_pack_digest.strip().lower()}, "
                    f"got {actual_pack_digest}"
                )

        resolved_root = pack_dir.resolve()
        for rel_str, expected_hex in sorted(checksums.items()):
            rel_path = Path(rel_str)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                errors.append(f"Unsafe checksum path '{rel_str}'")
                continue
            target = (pack_dir / rel_path).resolve()
            if resolved_root not in target.parents and target != resolved_root:
                errors.append(f"Path escape in checksum entry '{rel_str}'")
                continue
            if not target.is_file():
                errors.append(f"Missing checksummed file '{rel_str}'")
                continue
            actual_hex = compute_sha256(target)
            if not hmac.compare_digest(actual_hex.lower(), expected_hex.lower()):
                errors.append(
                    f"SHA-256 mismatch for '{rel_str}': "
                    f"expected {expected_hex.lower()}, got {actual_hex.lower()}"
                )

        if self.require_all_files_hashed:
            skills_dir = pack_dir / "skills"
            if skills_dir.is_dir():
                for py_file in sorted(skills_dir.rglob("*.py")):
                    rel = py_file.relative_to(pack_dir).as_posix()
                    if rel not in checksums:
                        errors.append(f"Unhashed skill file '{rel}' missing from checksums")
            evals_file = pack_dir / "conformance_evals.json"
            if evals_file.is_file() and "conformance_evals.json" not in checksums:
                errors.append(
                    "Unhashed 'conformance_evals.json' missing from checksums"
                )

        return errors

    def scan_skill_ast(self, skill_path: Path, pack_dir: Path) -> list[str]:
        """Parse a Python skill file with ast and return any security violations."""
        rel_path = skill_path.relative_to(pack_dir).as_posix()
        try:
            source = skill_path.read_text(encoding="utf-8-sig")
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            return [f"{rel_path}:{exc.lineno or 0}: SyntaxError: {exc.msg}"]
        except OSError as exc:
            return [f"{rel_path}:0: Unable to read skill file: {exc}"]

        visitor = _SkillASTVisitor(rel_path)
        visitor.visit(tree)
        return visitor.violations

    def run_static_policy_checks(
        self, pack_dir: Path, manifest: Mapping[str, Any]
    ) -> tuple[list[str], list[str]]:
        """Run built-in AgentShield-equivalent static checks across the domain pack."""
        errors: list[str] = []
        warnings: list[str] = []

        raw_tools = manifest.get("tools") or manifest.get("rules") or {}
        if isinstance(raw_tools, Mapping):
            if "*" in raw_tools:
                errors.append("Manifest defines disallowed wildcard '*' tool rule")
            for tool_name, cfg in raw_tools.items():
                if not isinstance(cfg, Mapping):
                    continue
                reversibility = str(
                    cfg.get("reversibility")
                    or cfg.get("reversibility_class")
                    or ""
                ).upper()
                if reversibility == "IRREVERSIBLE_DRAFT_FIRST" and cfg.get(
                    "bypass_draft"
                ):
                    errors.append(
                        f"Tool '{tool_name}' sets bypass_draft on IRREVERSIBLE_DRAFT_FIRST"
                    )
                envs = cfg.get("environments")
                if isinstance(envs, Mapping) and isinstance(envs.get("prod"), Mapping):
                    prod_enf = str(envs["prod"].get("enforcement", "")).upper()
                    is_write = bool(
                        cfg.get("is_write")
                        or str(cfg.get("access", "")).lower() == "write"
                    )
                    if is_write and prod_enf == "ALLOW":
                        errors.append(
                            f"Write tool '{tool_name}' explicitly allows un-gated prod writes"
                        )

        scan_extensions = {".py", ".yaml", ".yml", ".json", ".md", ".txt"}
        for candidate in sorted(pack_dir.rglob("*")):
            if not candidate.is_file() or candidate.suffix.lower() not in scan_extensions:
                continue
            rel = candidate.relative_to(pack_dir).as_posix()
            text = candidate.read_text(encoding="utf-8", errors="replace")
            for label, pattern in _SECRET_PATTERNS:
                if pattern.search(text):
                    errors.append(f"AgentShield[{rel}]: {label} detected")
            for label, pattern in _INJECTION_PATTERNS:
                if pattern.search(text):
                    errors.append(f"AgentShield[{rel}]: {label} detected")
            if _HTTP_URL_PATTERN.search(text):
                warnings.append(
                    f"AgentShield[{rel}]: Non-HTTPS external http:// URL detected"
                )

        return errors, warnings

    def _run_external_agentshield(
        self, pack_dir: Path
    ) -> tuple[bool, str | None, str | None]:
        """Optionally execute `npx ecc-agentshield` if installed and enabled."""
        npx_bin = shutil.which("npx")
        if npx_bin is None:
            return (
                False,
                None,
                "External AgentShield hook requested, but 'npx' is not on PATH",
            )
        try:
            proc = subprocess.run(
                [npx_bin, "--yes", "ecc-agentshield", "scan", str(pack_dir)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return True, None, f"External AgentShield execution failed: {exc}"

        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            return (
                True,
                combined.strip(),
                f"External AgentShield exited with status {proc.returncode}",
            )
        return True, combined.strip(), None

    def validate_conformance_evals(self, pack_dir: Path) -> list[str]:
        """Validate presence, schema, and non-emptiness of conformance_evals.json."""
        evals_path = pack_dir / "conformance_evals.json"
        if not evals_path.is_file():
            return ["Missing required 'conformance_evals.json'"]

        try:
            data = json.loads(evals_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return [f"Invalid JSON in 'conformance_evals.json': {exc}"]

        cases: Any
        if isinstance(data, list):
            cases = data
        elif isinstance(data, dict):
            cases = data.get("evals") if "evals" in data else data.get("cases")
        else:
            return ["'conformance_evals.json' must be a list or object with 'evals'/'cases'"]

        if not isinstance(cases, list) or not cases:
            return ["'conformance_evals.json' must contain at least one evaluation case"]

        errors: list[str] = []
        seen_ids: set[str] = set()
        for idx, case in enumerate(cases):
            if not isinstance(case, dict):
                errors.append(f"Conformance case #{idx} must be a JSON object")
                continue
            case_id = (
                case.get("id")
                or case.get("case_id")
                or case.get("test_id")
                or case.get("name")
            )
            if not isinstance(case_id, str) or not case_id.strip():
                errors.append(f"Conformance case #{idx} missing non-empty 'id'/'name'")
            elif case_id in seen_ids:
                errors.append(f"Duplicate conformance case id '{case_id}'")
            else:
                seen_ids.add(case_id)

            has_input = any(
                case.get(k) is not None for k in ("input", "prompt", "tool_name", "args")
            )
            if not has_input:
                errors.append(
                    f"Conformance case '{case_id or idx}' missing 'input'/'prompt'/'tool_name'"
                )

            has_expected = any(
                case.get(k) is not None
                for k in (
                    "expected_outcome",
                    "expected",
                    "expected_decision",
                    "expected_mode",
                )
            )
            if not has_expected:
                errors.append(
                    f"Conformance case '{case_id or idx}' missing 'expected_outcome'/'expected'"
                )

        return errors

    def audit(self, pack_dir: str | Path) -> PackAuditResult:
        """Run full checksum, AST, AgentShield, and conformance audit on a domain pack."""
        root = Path(pack_dir)
        result = PackAuditResult(passed=False, pack_dir=root)

        if not root.is_dir():
            result.checksum_errors.append(f"Domain pack directory does not exist: {root}")
            return result

        manifest_path = self._find_manifest_path(root)
        if manifest_path is None:
            result.checksum_errors.append(
                "Missing manifest file (manifest.yaml / manifest.yml / manifest.json)"
            )
            return result

        try:
            manifest = self._load_manifest(manifest_path)
        except (OSError, ValueError, yaml.YAMLError, json.JSONDecodeError) as exc:
            result.checksum_errors.append(f"Failed to parse manifest: {exc}")
            return result

        result.checksum_errors.extend(self.verify_checksums(root, manifest))

        skills_dir = root / "skills"
        if skills_dir.is_dir():
            for skill_file in sorted(skills_dir.rglob("*.py")):
                result.ast_violations.extend(self.scan_skill_ast(skill_file, root))

        policy_errors, policy_warnings = self.run_static_policy_checks(root, manifest)
        result.policy_errors.extend(policy_errors)
        result.policy_warnings.extend(policy_warnings)

        if self.run_external_agentshield:
            ran, output, ext_err = self._run_external_agentshield(root)
            result.external_agentshield_ran = ran
            result.external_agentshield_output = output
            if ext_err is not None:
                result.policy_errors.append(ext_err)

        result.conformance_errors.extend(self.validate_conformance_evals(root))

        result.passed = (
            not result.checksum_errors
            and not result.ast_violations
            and not result.policy_errors
            and not result.conformance_errors
        )
        return result
