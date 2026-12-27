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
_KEY_FILE_VERSION = 1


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


def ed25519_available() -> bool:
    """Return True when the `cryptography` Ed25519 backend can be imported."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: F401
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except Exception:  # noqa: BLE001
        return False
    return True


def canonical_step_payload(step: TraceStep) -> dict[str, Any]:
    """Return the canonical JSON-safe step payload that is covered by the hash chain."""
    return step.model_dump(mode="json", exclude=set(_EXCLUDED_CHAIN_FIELDS))


def compute_entry_hash(prev_hash: str, step: TraceStep) -> str:
    """Compute SHA-256 over `prev_hash` and the canonical step payload."""
    payload = canonical_step_payload(step)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode()).hexdigest()


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _write_private_key_file(path: Path, data: dict[str, Any]) -> None:
    """Atomically create a key file with 0600 permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    lines = json.dumps(data, indent=2, sort_keys=True) + "\n"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(lines)
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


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
        public_key_b64: str | None = None,
        key_path: Path | None = None,
    ) -> None:
        self.algorithm: SignatureAlgorithm = algorithm
        self._hmac_secret = hmac_secret
        self._ed25519_private_key = ed25519_private_key
        self._public_key_b64 = public_key_b64
        self.key_path: Path | None = key_path
        if algorithm == "hmac-sha256" and not hmac_secret:
            raise ValueError("HMAC-SHA256 signer requires a secret.")
        if algorithm == "ed25519" and ed25519_private_key is None and not public_key_b64:
            raise ValueError("Ed25519 signer requires a private key.")

    # -- constructors -------------------------------------------------------
    @classmethod
    def hmac(cls, secret: str | bytes) -> TraceChainSigner:
        """Build a deterministic HMAC-SHA256 signer (in-memory key)."""
        raw = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        if not raw:
            raise ValueError("HMAC secret must not be empty.")
        return cls(algorithm="hmac-sha256", hmac_secret=raw)

    @classmethod
    def in_memory(cls, *, algorithm: Literal["auto", "ed25519", "hmac-sha256"] = "auto") -> TraceChainSigner:
        """Build an ephemeral in-memory signer (used by tests, memory stores, Ghost Mode)."""
        chosen = algorithm
        if chosen == "auto":
            chosen = "ed25519" if ed25519_available() else "hmac-sha256"
        if chosen == "ed25519":
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
                from cryptography.hazmat.primitives.serialization import (
                    Encoding,
                    PublicFormat,
                )

                key = Ed25519PrivateKey.generate()
                public_b64 = _b64e(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
                return cls(
                    algorithm="ed25519",
                    ed25519_private_key=key,
                    public_key_b64=public_b64,
                )
            except Exception:  # noqa: BLE001
                chosen = "hmac-sha256"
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
            return cls.from_key_data(data, key_path=path)

        chosen = algorithm
        if chosen == "auto":
            chosen = "ed25519" if ed25519_available() else "hmac-sha256"
        now = datetime.now(UTC).isoformat()
        if chosen == "ed25519":
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
                from cryptography.hazmat.primitives.serialization import (
                    Encoding,
                    NoEncryption,
                    PrivateFormat,
                    PublicFormat,
                )

                key = Ed25519PrivateKey.generate()
                private_b64 = _b64e(
                    key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
                )
                public_b64 = _b64e(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
                key_data: dict[str, Any] = {
                    "version": _KEY_FILE_VERSION,
                    "algorithm": "ed25519",
                    "private_key": private_b64,
                    "public_key": public_b64,
                    "created_at": now,
                }
                _write_private_key_file(path, key_data)
                return cls(
                    algorithm="ed25519",
                    ed25519_private_key=key,
                    public_key_b64=public_b64,
                    key_path=path,
                )
            except Exception:  # noqa: BLE001
                chosen = "hmac-sha256"
        secret = secrets.token_bytes(32)
        key_data = {
            "version": _KEY_FILE_VERSION,
            "algorithm": "hmac-sha256",
            "secret": _b64e(secret),
            "created_at": now,
        }
        _write_private_key_file(path, key_data)
        return cls(algorithm="hmac-sha256", hmac_secret=secret, key_path=path)

    @classmethod
    def from_key_data(
        cls, data: dict[str, Any], *, key_path: Path | None = None
    ) -> TraceChainSigner:
        """Reconstruct a signer from key-file JSON data."""
        algorithm = str(data.get("algorithm", ""))
        if algorithm == "ed25519":
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

            private_b64 = str(data["private_key"])
            key = Ed25519PrivateKey.from_private_bytes(_b64d(private_b64))
            public_b64 = data.get("public_key")
            if not isinstance(public_b64, str) or not public_b64:
                from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

                public_b64 = _b64e(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
            return cls(
                algorithm="ed25519",
                ed25519_private_key=key,
                public_key_b64=public_b64,
                key_path=key_path,
            )
        if algorithm == "hmac-sha256":
            return cls(
                algorithm="hmac-sha256",
                hmac_secret=_b64d(str(data["secret"])),
                key_path=key_path,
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
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

                if self._ed25519_private_key is not None:
                    public_key = self._ed25519_private_key.public_key()
                elif self._public_key_b64:
                    public_key = Ed25519PublicKey.from_public_bytes(_b64d(self._public_key_b64))
                else:
                    return False
                public_key.verify(_b64d(signature), message)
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
    signer: TraceChainSigner | None,
    key_path: str | Path | None,
    hmac_key: str | bytes | None,
) -> TraceChainSigner | None:
    if signer is not None:
        return signer
    if hmac_key is not None:
        return TraceChainSigner.hmac(hmac_key)
    env_hmac = os.environ.get("VAYUOS_TRACE_HMAC_KEY", "").strip()
    if env_hmac and key_path is None and not default_key_path().is_file():
        return TraceChainSigner.hmac(env_hmac)
    path = Path(key_path) if key_path is not None else default_key_path()
    if not path.is_file():
        return None
    try:
        return TraceChainSigner.from_key_data(
            json.loads(path.read_text(encoding="utf-8")), key_path=path
        )
    except (OSError, ValueError, KeyError):
        return None


def verify_trace_chain(
    trace_path_or_steps: str | Path | Sequence[TraceStep],
    *,
    signer: TraceChainSigner | None = None,
    key_path: str | Path | None = None,
    hmac_key: str | bytes | None = None,
    trace_dir: str | Path | None = None,
) -> VerificationReport:
    """Verify hash links, step order, payload hashes, and signatures of a trace chain."""
    resolved_signer = _resolve_signer(signer, key_path, hmac_key)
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

    prev_hash = GENESIS_HASH
    trace_id = steps[0].trace_id
    for index, step in enumerate(steps):
        expected_step = index + 1
        checked = expected_step
        if step.trace_id != trace_id:
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=(
                    f"trace_id mismatch at step {expected_step}: expected {trace_id!r}, "
                    f"got {step.trace_id!r}"
                ),
            )
        if step.step != expected_step:
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=(
                    f"missing or reordered step: expected step {expected_step}, "
                    f"got {step.step}"
                ),
            )
        if (
            step.prev_hash is None
            or step.entry_hash is None
            or step.signature is None
            or step.signature_algorithm is None
        ):
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=f"missing chain metadata at step {expected_step} (unsigned or stripped step)",
            )
        if step.signature_algorithm != algorithm:
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=(
                    f"signature algorithm mismatch at step {expected_step}: "
                    f"expected {algorithm}, got {step.signature_algorithm}"
                ),
            )
        if step.prev_hash != prev_hash:
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=(
                    f"prev_hash mismatch at step {expected_step} "
                    "(deleted, reordered, or inserted step)"
                ),
            )
        recomputed = compute_entry_hash(prev_hash, step)
        if recomputed != step.entry_hash:
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=f"entry_hash mismatch at step {expected_step}: payload was modified",
            )
        if not resolved_signer.verify_entry_hash(step.entry_hash, step.signature):
            return VerificationReport(
                valid=False,
                algorithm=algorithm,
                checked_steps=checked,
                broken_at_step=expected_step,
                reason=f"invalid signature at step {expected_step}",
            )
        prev_hash = step.entry_hash

    return VerificationReport(
        valid=True,
        algorithm=algorithm,
        checked_steps=len(steps),
        broken_at_step=None,
        reason=None,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for `python -m runtime.trace_verifier`."""
    parser = argparse.ArgumentParser(
        prog="python -m runtime.trace_verifier",
        description="Verify a signed, hash-chained VayuOS trace JSONL file or trace id.",
    )
    parser.add_argument("source", help="Trace JSONL file path or trace id in the local trace dir")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report")
    parser.add_argument("--key-file", default=None, help="Path to the local signing key file")
    parser.add_argument("--trace-dir", default=None, help="Directory searched for trace ids")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: exit 0 when the chain verifies, exit 1 when tampered or missing."""
    args = build_parser().parse_args(argv)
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
