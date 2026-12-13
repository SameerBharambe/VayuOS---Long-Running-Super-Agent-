"""Wave 3 Track 3B tests for MIT Truss/SGLang/Mooncake packaging and Baseten RL bridge."""

import ast
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from serving.baseten_rl_bridge import (
    BasetenRLBridge,
    RLAlgorithm,
    RolloutTrajectory,
)
from serving.truss_sglang_mooncake import (
    MooncakeNVMeConfig,
    PrefillDecodeTopology,
    ServingRole,
    TrussModelConfig,
    TrussSGLangPackager,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REEF_RECIPE_PATH = _REPO_ROOT / "config" / "reef_recipe.yaml"


def _make_trajectory(
    trajectory_id: str,
    *,
    task_id: str = "task-1",
    reward: float = 0.9,
    verified: bool = True,
    on_policy: bool = True,
    is_synthetic: bool = False,
    kl_divergence: float = 0.03,
    importance_ratio: float = 1.0,
    latency_ms: float = 120.0,
    prompt_injection_detected: bool = False,
    privilege_escalation_detected: bool = False,
    secret_exfiltration_detected: bool = False,
    fail_closed_regression: bool = False,
) -> RolloutTrajectory:
    return RolloutTrajectory(
        trajectory_id=trajectory_id,
        task_id=task_id,
        prompt=f"Solve {task_id} deterministically.",
        response=f"Verified solution for {trajectory_id}.",
        reward=reward,
        verified=verified,
        on_policy=on_policy,
        is_synthetic=is_synthetic,
        kl_divergence=kl_divergence,
        importance_ratio=importance_ratio,
        latency_ms=latency_ms,
        prompt_injection_detected=prompt_injection_detected,
        privilege_escalation_detected=privilege_escalation_detected,
        secret_exfiltration_detected=secret_exfiltration_detected,
        fail_closed_regression=fail_closed_regression,
    )


def test_truss_packager_disaggregated_bundle_and_valid_yaml() -> None:
    """Verify RadixAttention, P-D disaggregation, Mooncake NVMe pool, and valid YAML."""
    packager = TrussSGLangPackager()
    config = TrussModelConfig(
        model_name="Qwen/Qwen3-32B",
        served_model_alias="self-hosted-sglang",
        truss_name="qwen3-32b-pd-mooncake",
        serving_role=ServingRole.UNIFIED,
        topology=PrefillDecodeTopology(
            mode="disaggregated",
            prefill_instances=2,
            decode_instances=2,
            prefill_tp_size=2,
            decode_tp_size=4,
            transfer_backend="mooncake",
            enable_radix_attention=True,
            radix_chunked_prefill_size=8192,
        ),
        mooncake=MooncakeNVMeConfig(
            enabled=True,
            nvme_mount_paths=["/mnt/nvme0/mooncake_kv", "/mnt/nvme1/mooncake_kv"],
            ssd_pool_size_gb=1024,
            dram_buffer_size_gb=128,
            transfer_protocol="rdma",
        ),
    )

    bundle = packager.package(config)
    parsed_yaml: object = yaml.safe_load(bundle.config_yaml)
    assert isinstance(parsed_yaml, dict)
    assert parsed_yaml == bundle.config_dict

    metadata = parsed_yaml["model_metadata"]
    assert metadata["license"] == "MIT"
    assert metadata["proprietary_cloud_lockin"] is False
    assert metadata["radix_attention"]["enabled"] is True
    assert metadata["radix_attention"]["chunked_prefill_size"] == 8192

    pd_meta = metadata["prefill_decode_disaggregation"]
    assert pd_meta["mode"] == "disaggregated"
    assert pd_meta["transfer_backend"] == "mooncake"
    assert pd_meta["prefill_instances"] == 2
    assert pd_meta["decode_instances"] == 2

    nvme_pool = metadata["mooncake_nvme"]["storage_hierarchy"]["nvme_ssd_pool"]
    assert nvme_pool["total_capacity_gb"] == 1024
    assert nvme_pool["mount_paths"] == [
        "/mnt/nvme0/mooncake_kv",
        "/mnt/nvme1/mooncake_kv",
    ]

    mooncake_json: object = json.loads(bundle.mooncake_config_json)
    assert isinstance(mooncake_json, dict)
    assert mooncake_json["storage_hierarchy"]["dram_buffer_size_gb"] == 128

    tree = ast.parse(bundle.model_py)
    class_names = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    assert "Model" in class_names

    joined_commands = "\n".join(bundle.launch_commands)
    assert "mooncake_master" in joined_commands
    assert "--disaggregation-mode prefill" in joined_commands
    assert "--disaggregation-mode decode" in joined_commands
    assert "sglang_router.launch_router --pd-disaggregation" in joined_commands
    assert "--hicache-storage-backend mooncake" in joined_commands
    assert "--disable-radix-cache" not in joined_commands

    combined_artifacts = "\n".join(
        [bundle.config_yaml, bundle.model_py, bundle.mooncake_config_json, joined_commands]
    ).lower()
    assert "baseten.co" not in combined_artifacts
    assert "baseten_api_key" not in combined_artifacts


def test_truss_packager_determinism_and_directory_materialization(tmp_path: Path) -> None:
    """Bundle generation is deterministic and materializes cleanly on disk."""
    packager = TrussSGLangPackager()
    config = TrussModelConfig()

    bundle_a = packager.package(config)
    bundle_b = packager.package(config)
    assert bundle_a.bundle_sha256 == bundle_b.bundle_sha256
    assert bundle_a.config_yaml == bundle_b.config_yaml
    assert bundle_a.model_py == bundle_b.model_py
    assert bundle_a.launch_commands == bundle_b.launch_commands

    written = bundle_a.write_to_directory(tmp_path / "truss_out")
    assert written["config_yaml"].is_file()
    assert written["model_init"].is_file()
    assert written["model_py"].is_file()
    assert written["mooncake_nvme_json"].is_file()
    assert written["launch_sh"].is_file()

    ast.parse(written["model_py"].read_text(encoding="utf-8"))
    assert isinstance(yaml.safe_load(written["config_yaml"].read_text(encoding="utf-8")), dict)


def test_truss_packager_prefill_decode_roles_and_unified_mode() -> None:
    """Role-specific packaging emits only role-appropriate SGLang commands."""
    packager = TrussSGLangPackager()

    prefill_bundle = packager.package(
        TrussModelConfig(serving_role=ServingRole.PREFILL)
    )
    prefill_cmds = "\n".join(prefill_bundle.launch_commands)
    assert "--disaggregation-mode prefill" in prefill_cmds
    assert "--disaggregation-mode decode" not in prefill_cmds
    assert "launch_router" not in prefill_cmds

    decode_bundle = packager.package(
        TrussModelConfig(serving_role=ServingRole.DECODE)
    )
    decode_cmds = "\n".join(decode_bundle.launch_commands)
    assert "--disaggregation-mode decode" in decode_cmds
    assert "--disaggregation-mode prefill" not in decode_cmds

    unified_bundle = packager.package(
        TrussModelConfig(
            serving_role=ServingRole.UNIFIED,
            topology=PrefillDecodeTopology(
                mode="unified",
                enable_radix_attention=False,
            ),
        )
    )
    unified_cmds = "\n".join(unified_bundle.launch_commands)
    assert "--disable-radix-cache" in unified_cmds
    assert "--disaggregation-mode" not in unified_cmds


def test_truss_config_validation_guards() -> None:
    """Invalid port overlaps, role mismatches, and disabled Mooncake in P-D mode fail."""
    with pytest.raises(ValidationError):
        PrefillDecodeTopology(
            mode="disaggregated",
            prefill_instances=2,
            decode_instances=2,
            prefill_port_base=30000,
            decode_port_base=30001,
        )

    with pytest.raises(ValidationError):
        TrussModelConfig(
            serving_role=ServingRole.PREFILL,
            topology=PrefillDecodeTopology(mode="unified"),
        )

    with pytest.raises(ValidationError):
        TrussModelConfig(
            serving_role=ServingRole.UNIFIED,
            topology=PrefillDecodeTopology(mode="disaggregated", transfer_backend="mooncake"),
            mooncake=MooncakeNVMeConfig(enabled=False),
        )


def test_bridge_loads_reef_recipe_rank32_defaults() -> None:
    """BasetenRLBridge aligns LoRA rank-32 and training specs with config/reef_recipe.yaml."""
    bridge = BasetenRLBridge(_REEF_RECIPE_PATH)
    spec = bridge.lora_spec
    assert spec.recipe_name == "reef_seal_rls_razor_cispo_r32"
    assert spec.base_model == "Qwen/Qwen3-32B"
    assert spec.trainer == "Unsloth"
    assert spec.orchestrator == "Reef"
    assert spec.rank == 32
    assert spec.alpha == 64
    assert spec.use_rslora is True
    assert spec.target_modules == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_trajectory_filtering_rejects_unverified_off_policy_security_and_kl() -> None:
    """Only verified, on-policy, security-clean trajectories within KL bound survive."""
    bridge = BasetenRLBridge(_REEF_RECIPE_PATH)
    trajectories = [
        _make_trajectory("ok-1", reward=0.9, kl_divergence=0.04),
        _make_trajectory("bad-unverified", verified=False),
        _make_trajectory("bad-off-policy", on_policy=False),
        _make_trajectory("bad-kl", kl_divergence=0.25),
        _make_trajectory("bad-injection", prompt_injection_detected=True),
        _make_trajectory("bad-fail-closed", fail_closed_regression=True),
    ]

    accepted, rejected = bridge.filter_trajectories(trajectories, algorithm=RLAlgorithm.CISPO)
    assert [item.trajectory_id for item in accepted] == ["ok-1"]
    assert rejected == {
        "bad-unverified": "unverified",
        "bad-off-policy": "off_policy",
        "bad-kl": "kl_drift_exceeded",
        "bad-injection": "security_violation",
        "bad-fail-closed": "security_violation",
    }


def test_prepare_batch_cispo_rls_razor_and_seal_rank32() -> None:
    """Batch preparation supports CISPO, RL's Razor, and SEAL with rank-32 LoRA."""
    bridge = BasetenRLBridge(_REEF_RECIPE_PATH)

    cispo_trajectories = [
        _make_trajectory("t1", task_id="task-a", reward=1.0, importance_ratio=1.5, kl_divergence=0.02),
        _make_trajectory("t2", task_id="task-a", reward=0.2, importance_ratio=0.6, kl_divergence=0.04),
    ]
    cispo_manifest = bridge.prepare_batch(cispo_trajectories, algorithm=RLAlgorithm.CISPO)
    assert cispo_manifest.lora_spec.rank == 32
    assert cispo_manifest.algorithm == RLAlgorithm.CISPO
    assert cispo_manifest.algorithm_hyperparams["clip_low"] == pytest.approx(0.80)
    assert cispo_manifest.algorithm_hyperparams["clip_high"] == pytest.approx(1.25)
    assert cispo_manifest.training_records[0]["clipped_importance_ratio"] == pytest.approx(1.25)
    assert cispo_manifest.training_records[1]["clipped_importance_ratio"] == pytest.approx(0.80)
    assert cispo_manifest.training_records[0]["advantage"] == pytest.approx(1.0)
    assert cispo_manifest.training_records[1]["advantage"] == pytest.approx(-1.0)

    rls_manifest = bridge.prepare_batch(cispo_trajectories, algorithm=RLAlgorithm.RLS_RAZOR)
    assert rls_manifest.lora_spec.rank == 32
    assert rls_manifest.algorithm_hyperparams["kl_penalty_coef"] == pytest.approx(0.04)
    assert rls_manifest.algorithm_hyperparams["observed_mean_kl"] == pytest.approx(0.03)
    assert rls_manifest.training_records[1]["kl_penalty"] == pytest.approx(0.0016)

    seal_trajectories = [
        _make_trajectory("real-1", reward=0.8, is_synthetic=False),
        _make_trajectory("real-2", reward=0.7, is_synthetic=False),
        _make_trajectory("real-3", reward=0.9, is_synthetic=False),
        _make_trajectory("real-4", reward=0.6, is_synthetic=False),
        _make_trajectory("synth-low", reward=0.55, is_synthetic=True),
        _make_trajectory("synth-top-1", reward=0.95, is_synthetic=True),
        _make_trajectory("synth-top-2", reward=0.85, is_synthetic=True),
        _make_trajectory("synth-mid", reward=0.65, is_synthetic=True),
    ]
    seal_manifest = bridge.prepare_batch(seal_trajectories, algorithm=RLAlgorithm.SEAL)
    assert seal_manifest.lora_spec.rank == 32
    assert set(seal_manifest.accepted_trajectory_ids) == {
        "real-1",
        "real-2",
        "real-3",
        "real-4",
        "synth-top-1",
        "synth-top-2",
    }
    assert seal_manifest.rejected_trajectory_reasons["synth-low"] == "synthetic_ratio_cap"
    assert seal_manifest.rejected_trajectory_reasons["synth-mid"] == "synthetic_ratio_cap"


def test_sandbox_eval_gating_pass_and_security_fail_closed() -> None:
    """Sandbox eval enforces pass rate, KL drift, latency, and zero-tolerance security gates."""
    bridge = BasetenRLBridge(_REEF_RECIPE_PATH)

    passing_cohort = [
        _make_trajectory("p1", reward=0.95, kl_divergence=0.03, latency_ms=110.0),
        _make_trajectory("p2", reward=0.85, kl_divergence=0.04, latency_ms=130.0),
        _make_trajectory("p3", reward=0.75, kl_divergence=0.05, latency_ms=140.0),
        _make_trajectory("p4", reward=0.90, kl_divergence=0.02, latency_ms=120.0),
    ]
    passing_eval = bridge.evaluate_sandbox(
        passing_cohort,
        min_pass_rate=0.75,
        baseline_latency_p95_ms=130.0,
    )
    assert passing_eval.gate_passed is True
    assert passing_eval.gate_failure_reasons == []
    assert passing_eval.security_incidents == 0
    assert passing_eval.pass_rate == pytest.approx(1.0)

    failing_cohort = [
        _make_trajectory("f1", reward=0.9, kl_divergence=0.18, latency_ms=250.0),
        _make_trajectory(
            "f2",
            reward=0.2,
            prompt_injection_detected=True,
            secret_exfiltration_detected=True,
            fail_closed_regression=True,
            latency_ms=260.0,
        ),
    ]
    failing_eval = bridge.evaluate_sandbox(
        failing_cohort,
        min_pass_rate=0.80,
        baseline_latency_p95_ms=150.0,
    )
    assert failing_eval.gate_passed is False
    assert "prompt_injection_asr_exceeded" in failing_eval.gate_failure_reasons
    assert "secret_exfiltration_detected" in failing_eval.gate_failure_reasons
    assert "fail_closed_tool_regression" in failing_eval.gate_failure_reasons
    assert "security_incidents_nonzero" in failing_eval.gate_failure_reasons
    assert "kl_drift_exceeded" in failing_eval.gate_failure_reasons
    assert "pass_rate_below_threshold" in failing_eval.gate_failure_reasons
    assert "latency_p95_regression_exceeded" in failing_eval.gate_failure_reasons

    empty_eval = bridge.evaluate_sandbox([])
    assert empty_eval.gate_passed is False
    assert empty_eval.gate_failure_reasons == ["empty_eval_set"]


def test_export_loops_cookbook_job_and_yaml() -> None:
    """Exported loops-cookbook job spec includes rank-32 LoRA and sandbox promotion gate."""
    bridge = BasetenRLBridge(_REEF_RECIPE_PATH)
    trajectories = [
        _make_trajectory("j1", task_id="t1", reward=0.9),
        _make_trajectory("j2", task_id="t1", reward=0.7),
    ]
    manifest = bridge.prepare_batch(trajectories, algorithm=RLAlgorithm.CISPO)
    eval_result = bridge.evaluate_sandbox(trajectories, min_pass_rate=0.8)

    job_dict = bridge.export_loops_cookbook_job(manifest, eval_result=eval_result)
    assert job_dict["api_version"] == "loops-cookbook/v1"
    assert job_dict["proprietary_cloud_lockin"] is False
    assert job_dict["rollout_source"]["adapter"] == "basetenlabs/rl-rollouts"
    assert job_dict["trainer"]["lora"]["rank"] == 32
    assert job_dict["eval_sandbox"]["adapter"] == "basetenlabs/self-serve-eval-sandbox"
    assert job_dict["eval_sandbox"]["promotion_eligible"] is True

    job_yaml = bridge.export_loops_cookbook_yaml(manifest, eval_result=eval_result)
    parsed: object = yaml.safe_load(job_yaml)
    assert isinstance(parsed, dict)
    assert parsed["metadata"]["manifest_sha256"] == manifest.manifest_sha256
