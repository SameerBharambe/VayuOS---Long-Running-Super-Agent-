"""Tamper-evident trace chain signing and verification (`lumo verify` style).

Every `TraceStep` is hash-linked to the previous step (`prev_hash` -> `entry_hash`) and
signed by a local device key. Ed25519 is used when `cryptography` is installed; otherwise
the signer falls back to local HMAC-SHA256. Keys live outside the repository (default:
`~/.vayuos/signing_key.json`, chmod 0600 on POSIX) or in memory for tests and Ghost Mode.

CLI:

    python -m runtime.trace_verifier <trace_file_or_id> [--json] [--key-file PATH]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from runtime.trace_store import TraceStep, TraceStore

GENESIS_HASH = "GENESIS"
SignatureAlgorithm = Literal["ed25519", "hmac-sha256"]
_EXCLUDED_CHAIN_FIELDS: frozenset[str] = frozenset(
    {"prev_hash", "entry_hash", "signature", "signature_algorithm"}
)


def default_key_path() -> Path:
    """Return the local device signing key path (outside the repository by default)."""
    raw = os.environ.get("VAYUOS_SIGNING_KEY_PATH", "").strip()
    if raw:
        return Path(raw)
    return Path.home() / ".vayuos" / "signing_key.json"


def default_trace_dir() -> Path:
    """Return the directory scanned when the CLI resolves a trace id instead of a file."""
    raw = os.environ.get("VAYUOS_TRACE_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path.home() / ".vayuos" / "traces"


def _new_ed25519_key() -> Any | None:
    """Return a new Ed25519 private key, or None when `cryptography` is unavailable."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except Exception:  # noqa: BLE001
        return None
    return Ed25519PrivateKey.generate()


def _ed25519_private_key_b64(key: Any) -> str:
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
    )

    return _b64e(key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()))


def compute_entry_hash(prev_hash: str, step: TraceStep) -> str:
    """Compute SHA-256 over `prev_hash` and the canonical step payload."""
    payload = step.model_dump(mode="json", exclude=set(_EXCLUDED_CHAIN_FIELDS))
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode()).hexdigest()


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _write_private_key_file(path: Path, data: dict[str, Any]) -> None:
    """Create a key file once with 0600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _tighten_key_permissions(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        if path.stat().st_mode & 0o077:
            os.chmod(path, 0o600)
    except OSError:
        pass


class TraceChainSigner:
    """Signs and verifies hash-chained trace steps with Ed25519 or HMAC-SHA256."""

    def __init__(
        self,
        *,
        algorithm: SignatureAlgorithm,
        hmac_secret: bytes | None = None,
        ed25519_private_key: Any | None = None,
    ) -> None:
        self.algorithm: SignatureAlgorithm = algorithm
        self._hmac_secret = hmac_secret
        self._ed25519_private_key = ed25519_private_key
        if algorithm == "hmac-sha256" and not hmac_secret:
            raise ValueError("HMAC-SHA256 signer requires a secret.")
        if algorithm == "ed25519" and ed25519_private_key is None:
            raise ValueError("Ed25519 signer requires a private key.")

    # -- constructors -------------------------------------------------------
    @classmethod
    def in_memory(
        cls, *, algorithm: Literal["auto", "ed25519", "hmac-sha256"] = "auto"
    ) -> TraceChainSigner:
        """Build an ephemeral in-memory signer (tests, memory stores, Ghost Mode)."""
        if algorithm in {"auto", "ed25519"}:
            key = _new_ed25519_key()
            if key is not None:
                return cls(algorithm="ed25519", ed25519_private_key=key)
        return cls(algorithm="hmac-sha256", hmac_secret=secrets.token_bytes(32))

    @classmethod
    def device(
        cls,
        key_path: str | Path | None = None,
        *,
        algorithm: Literal["auto", "ed25519", "hmac-sha256"] = "auto",
    ) -> TraceChainSigner:
        """Load the local device key, creating it (chmod 0600) when absent."""
        path = Path(key_path) if key_path is not None else default_key_path()
        if path.is_file():
            _tighten_key_permissions(path)
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return cls.from_key_data(data)

        now = datetime.now(UTC).isoformat()
        if algorithm in {"auto", "ed25519"}:
            key = _new_ed25519_key()
            if key is not None:
                _write_private_key_file(
                    path,
                    {
                        "algorithm": "ed25519",
                        "private_key": _ed25519_private_key_b64(key),
                        "created_at": now,
                    },
                )
                return cls(algorithm="ed25519", ed25519_private_key=key)
        secret = secrets.token_bytes(32)
        _write_private_key_file(
            path,
            {"algorithm": "hmac-sha256", "secret": _b64e(secret), "created_at": now},
        )
        return cls(algorithm="hmac-sha256", hmac_secret=secret)

    @classmethod
    def from_key_data(cls, data: dict[str, Any]) -> TraceChainSigner:
        """Reconstruct a signer from key-file JSON data."""
        algorithm = str(data.get("algorithm", ""))
        if algorithm == "ed25519":
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

            key = Ed25519PrivateKey.from_private_bytes(_b64d(str(data["private_key"])))
            return cls(algorithm="ed25519", ed25519_private_key=key)
        if algorithm == "hmac-sha256":
            return cls(
                algorithm="hmac-sha256",
                hmac_secret=_b64d(str(data["secret"])),
            )
        raise ValueError(f"Unsupported signing key algorithm: {algorithm!r}")

    # -- signing ------------------------------------------------------------
    def sign_entry_hash(self, entry_hash: str) -> str:
        """Sign an entry hash and return an ASCII signature (base64 or hex)."""
        message = entry_hash.encode("utf-8")
        if self.algorithm == "ed25519":
            signer_key = self._ed25519_private_key
            if signer_key is None:
                raise ValueError("Ed25519 signer has no private key.")
            raw_sig = signer_key.sign(message)
            assert isinstance(raw_sig, bytes)
            return _b64e(raw_sig)
        assert self._hmac_secret is not None
        return hmac.new(self._hmac_secret, message, hashlib.sha256).hexdigest()

    def verify_entry_hash(self, entry_hash: str, signature: str) -> bool:
        """Return True when `signature` is valid for `entry_hash` under this key."""
        message = entry_hash.encode("utf-8")
        try:
            if self.algorithm == "ed25519":
                key = self._ed25519_private_key
                if key is None:
                    return False
                key.public_key().verify(_b64d(signature), message)
                return True
            assert self._hmac_secret is not None
            expected = hmac.new(self._hmac_secret, message, hashlib.sha256).hexdigest()
            return hmac.compare_digest(expected, signature)
        except Exception:  # noqa: BLE001
            return False

    def sign_step(self, step: TraceStep, prev_hash: str) -> TraceStep:
        """Return a copy of `step` with `prev_hash`, `entry_hash`, and signature populated."""
        entry_hash = compute_entry_hash(prev_hash, step)
        signature = self.sign_entry_hash(entry_hash)
        return step.model_copy(
            update={
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "signature": signature,
                "signature_algorithm": self.algorithm,
            }
        )


class VerificationReport(BaseModel):
    """Structured result of verifying a hash-chained trace."""

    valid: bool
    algorithm: str
    checked_steps: int
    broken_at_step: int | None = None
    reason: str | None = None


def _load_steps_from_source(
    source: str | Path | Sequence[TraceStep], *, trace_dir: str | Path | None = None
) -> list[TraceStep]:
    if not isinstance(source, (str, Path)):
        return list(source)
    path = Path(source)
    if path.is_file():
        return TraceStore.load_jsonl(path)
    trace_id = str(source)
    directory = Path(trace_dir) if trace_dir is not None else default_trace_dir()
    if not directory.is_dir():
        return []
    for candidate in sorted(directory.glob("*.jsonl")):
        matched: list[TraceStep] = []
        try:
            for line in candidate.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if not cleaned:
                    continue
                raw = json.loads(cleaned)
                if isinstance(raw, dict) and raw.get("trace_id") == trace_id:
                    matched.append(TraceStep.model_validate(raw))
        except (OSError, ValueError):
            continue
        if matched:
            return matched
    return []


def _resolve_signer(
    signer: TraceChainSigner | None, key_path: str | Path | None
) -> TraceChainSigner | None:
    if signer is not None:
        return signer
    path = Path(key_path) if key_path is not None else default_key_path()
    if not path.is_file():
        return None
    try:
        return TraceChainSigner.from_key_data(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None


def verify_trace_chain(
    trace_path_or_steps: str | Path | Sequence[TraceStep],
    *,
    signer: TraceChainSigner | None = None,
    key_path: str | Path | None = None,
    trace_dir: str | Path | None = None,
) -> VerificationReport:
    """Verify hash links, step order, payload hashes, and signatures of a trace chain."""
    resolved_signer = _resolve_signer(signer, key_path)
    if resolved_signer is None:
        return VerificationReport(
            valid=False,
            algorithm="unknown",
            checked_steps=0,
            broken_at_step=None,
            reason="Signing key not found; pass key_path/signer or set VAYUOS_SIGNING_KEY_PATH.",
        )
    algorithm = resolved_signer.algorithm
    try:
        steps = _load_steps_from_source(trace_path_or_steps, trace_dir=trace_dir)
    except (OSError, ValueError) as exc:
        return VerificationReport(
            valid=False,
            algorithm=algorithm,
            checked_steps=0,
            broken_at_step=None,
            reason=f"Unable to load trace: {type(exc).__name__}: {exc}",
        )
    if not steps:
        return VerificationReport(
            valid=False,
            algorithm=algorithm,
            checked_steps=0,
            broken_at_step=None,
            reason="No trace steps found to verify.",
        )

    def _fail(step_number: int, reason: str) -> VerificationReport:
        return VerificationReport(
            valid=False,
            algorithm=algorithm,
            checked_steps=step_number,
            broken_at_step=step_number,
            reason=reason,
        )

    prev_hash = GENESIS_HASH
    trace_id = steps[0].trace_id
    for index, step in enumerate(steps):
        expected_step = index + 1
        if step.trace_id != trace_id:
            return _fail(
                expected_step,
                f"trace_id mismatch at step {expected_step}: expected {trace_id!r}, "
                f"got {step.trace_id!r}",
            )
        if step.step != expected_step:
            return _fail(
                expected_step,
                f"missing or reordered step: expected step {expected_step}, got {step.step}",
            )
        if (
            step.prev_hash is None
            or step.entry_hash is None
            or step.signature is None
            or step.signature_algorithm is None
        ):
            return _fail(
                expected_step,
                f"missing chain metadata at step {expected_step} (unsigned or stripped step)",
            )
        if step.signature_algorithm != algorithm:
            return _fail(
                expected_step,
                f"signature algorithm mismatch at step {expected_step}: "
                f"expected {algorithm}, got {step.signature_algorithm}",
            )
        if step.prev_hash != prev_hash:
            return _fail(
                expected_step,
                f"prev_hash mismatch at step {expected_step} "
                "(deleted, reordered, or inserted step)",
            )
        if compute_entry_hash(prev_hash, step) != step.entry_hash:
            return _fail(
                expected_step,
                f"entry_hash mismatch at step {expected_step}: payload was modified",
            )
        if not resolved_signer.verify_entry_hash(step.entry_hash, step.signature):
            return _fail(expected_step, f"invalid signature at step {expected_step}")
        prev_hash = step.entry_hash

    return VerificationReport(
        valid=True,
        algorithm=algorithm,
        checked_steps=len(steps),
        broken_at_step=None,
        reason=None,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: exit 0 when the chain verifies, exit 1 when tampered or missing."""
    parser = argparse.ArgumentParser(
        prog="python -m runtime.trace_verifier",
        description="Verify a signed, hash-chained VayuOS trace JSONL file or trace id.",
    )
    parser.add_argument("source", help="Trace JSONL file path or trace id in the local trace dir")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report")
    parser.add_argument("--key-file", default=None, help="Path to the local signing key file")
    parser.add_argument("--trace-dir", default=None, help="Directory searched for trace ids")
    args = parser.parse_args(argv)
    report = verify_trace_chain(args.source, key_path=args.key_file, trace_dir=args.trace_dir)
    if args.as_json:
        print(report.model_dump_json(indent=2))
    else:
        verdict = "VERIFIED" if report.valid else "TAMPERED"
        print(f"{verdict} algorithm={report.algorithm} checked_steps={report.checked_steps}")
        if report.broken_at_step is not None:
            print(f"broken_at_step={report.broken_at_step}")
        if report.reason:
            print(f"reason: {report.reason}")
    return 0 if report.valid else 1


if __name__ == "__main__":
    sys.exit(main())
