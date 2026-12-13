"""CI/CD configuration and domain-pack security gate checks."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from ontology.tenant_pack_gate import TenantPackGate, compute_manifest_digest, compute_sha256


def test_ci_and_cd_workflows_and_dockerfile_are_valid() -> None:
    """Verify CI, reusable workflow_call support, CD pipeline, and Dockerfile exist and parse cleanly."""
    ci_path = Path(".github/workflows/ci.yml")
    cd_path = Path(".github/workflows/cd.yml")
    dockerfile_path = Path("Dockerfile")

    assert ci_path.is_file()
    assert cd_path.is_file()
    assert dockerfile_path.is_file()

    ci_doc = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    cd_doc = yaml.safe_load(cd_path.read_text(encoding="utf-8"))

    # Note: PyYAML parses bare `on:` key as True under YAML 1.1 unless quoted.
    ci_triggers = ci_doc.get("on") or ci_doc.get(True)
    assert isinstance(ci_triggers, dict)
    assert "workflow_call" in ci_triggers
    assert set(ci_doc["jobs"].keys()) == {
        "python-gates",
        "typescript-and-ui-gates",
        "compose-validation",
    }

    assert set(cd_doc["jobs"].keys()) == {
        "pre-release-gates",
        "build-and-push-image",
        "deploy-staging",
        "deploy-production",
    }
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    assert "gateway.main:create_os_app" in dockerfile_text
    assert "/healthz" in dockerfile_text


def test_domain_pack_passes_tenant_pack_gate_static_audit(tmp_path: Path) -> None:
    """Verify the default domain_pack passes AST, AgentShield, checksum, and conformance audits."""
    gate = TenantPackGate(require_all_files_hashed=True)
    pack_copy = tmp_path / "domain_pack"
    shutil.copytree("domain_pack", pack_copy)

    manifest_path = pack_copy / "agent_manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    checksums = {
        file_path.relative_to(pack_copy).as_posix(): compute_sha256(file_path)
        for file_path in sorted(pack_copy.rglob("*"))
        if file_path.is_file() and file_path.name != "agent_manifest.yaml"
    }
    manifest["checksums"] = checksums
    manifest["pack_digest"] = compute_manifest_digest(checksums)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    result = gate.audit(pack_copy)
    assert result.passed, result
