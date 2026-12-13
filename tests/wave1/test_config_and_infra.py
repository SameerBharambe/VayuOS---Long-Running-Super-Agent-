"""Validation tests for Wave 1 Track 1A infrastructure and configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(relative_path: str) -> dict[str, Any]:
    """Load and parse a YAML file relative to the repository root."""
    target = REPO_ROOT / relative_path
    assert target.is_file(), f"Missing required config file: {target}"
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected YAML mapping at root of {relative_path}"
    return cast(dict[str, Any], raw)


def _litellm_aliases(litellm_cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Map each LiteLLM model_name alias to its configured provider model strings."""
    aliases: dict[str, list[str]] = {}
    model_list = litellm_cfg.get("model_list", [])
    assert isinstance(model_list, list)
    for entry in model_list:
        assert isinstance(entry, dict)
        name = entry["model_name"]
        params = entry["litellm_params"]
        assert isinstance(name, str)
        assert isinstance(params, dict)
        aliases.setdefault(name, []).append(str(params["model"]))
    return aliases


@pytest.mark.parametrize(
    "relative_path",
    [
        "infra/docker-compose.yml",
        "infra/circuit_breakers.yaml",
        "config/litellm_config.yaml",
        "config/router_policy.yaml",
        "config/budget_policy.yaml",
        "config/reef_recipe.yaml",
    ],
)
def test_yaml_files_parse_cleanly(relative_path: str) -> None:
    """Every YAML file in Wave 1 Track 1A must exist and parse into a non-empty dict."""
    data = _load_yaml(relative_path)
    assert len(data) > 0


def test_docker_compose_services_healthchecks_networks_and_volumes() -> None:
    """Verify required Docker Compose services, healthchecks, networks, and mounts."""
    compose = _load_yaml("infra/docker-compose.yml")
    services = cast(dict[str, Any], compose["services"])

    expected_services = {
        "temporal",
        "postgres",
        "redis",
        "neo4j",
        "langfuse",
        "litellm",
        "infisical",
    }
    assert expected_services.issubset(services.keys())

    networks = cast(dict[str, Any], compose["networks"])
    assert "agent_os_net" in networks

    declared_volumes = set(cast(dict[str, Any], compose["volumes"]).keys())
    assert {"postgres_data", "redis_data", "neo4j_data", "neo4j_logs"}.issubset(declared_volumes)

    for name in expected_services:
        svc = cast(dict[str, Any], services[name])
        assert "healthcheck" in svc, f"{name} is missing a healthcheck"
        assert "agent_os_net" in svc.get("networks", []), f"{name} missing agent_os_net"
        for mount in svc.get("volumes", []):
            spec = str(mount).split(":", 1)[0]
            if not spec.startswith(".") and not spec.startswith("/"):
                assert spec in declared_volumes, f"Undeclared volume {spec} in {name}"

    temporal = cast(dict[str, Any], services["temporal"])
    assert "auto-setup" in str(temporal["image"])

    litellm = cast(dict[str, Any], services["litellm"])
    litellm_volumes = [str(v) for v in litellm.get("volumes", [])]
    assert any("../config/litellm_config.yaml:" in v for v in litellm_volumes)


def test_circuit_breakers_fail_closed_and_fail_open_rules() -> None:
    """Verify mutating/payment/shell fail closed and Tier 0 / edge-offline fail open."""
    cb = _load_yaml("infra/circuit_breakers.yaml")
    tool_classes = cast(dict[str, Any], cb["tool_classes"])

    for critical_tool in ("mutating", "payment", "shell"):
        rule = cast(dict[str, Any], tool_classes[critical_tool])
        assert rule["mode"] == "fail_closed"
        assert rule["allowed_fallback"] is None
        assert rule["on_dependency_failure"] == "reject_and_halt"

    deps = cast(dict[str, Any], cb["dependencies"])
    for dep_name in ("Temporal", "Infisical", "Supermemory", "Langfuse"):
        dep = cast(dict[str, Any], deps[dep_name])
        assert dep["mutating_tools_mode"] == "fail_closed"
        assert dep["non_mutating_mode"] == "fail_open"
        on_open = cast(dict[str, Any], dep["on_open"])
        assert on_open["tier0_action"] == "Silent Pass"
        assert on_open["llm_fallback_alias"] == "edge-offline"
        assert on_open["llm_fallback_provider"] == "Ollama"

    offline = cast(dict[str, Any], cb["offline_fallbacks"])
    silent_pass = cast(dict[str, Any], offline["tier0_silent_pass"])
    assert silent_pass["mode"] == "fail_open"
    assert silent_pass["action"] == "Silent Pass"

    edge = cast(dict[str, Any], offline["edge_offline"])
    assert edge["mode"] == "fail_open"
    assert edge["model_alias"] == "edge-offline"
    assert edge["provider"] == "Ollama"
    assert edge["litellm_model"] == "ollama/qwen3:4b"
    assert edge["permit_mutating_tools"] is False


def test_litellm_config_aliases_models_and_fallbacks() -> None:
    """Verify all required LiteLLM model aliases, providers, and fallback chains."""
    cfg = _load_yaml("config/litellm_config.yaml")
    aliases = _litellm_aliases(cfg)

    expected_models: dict[str, set[str]] = {
        "router-fast": {
            "groq/qwen-qwq-32b",
            "cerebras/qwen-3-32b",
            "openrouter/minimax/minimax-m2.5:nitro",
            "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
        },
        "multimodal-vision": {"gemini/gemini-2.5-flash"},
        "swe-long-horizon": {
            "bedrock/amazon.ergo-v1:0",
            "openrouter/qwen/qwen3-coder:free",
        },
        "frontier-reasoner": {"openrouter/deepseek/deepseek-v4"},
        "judge-cross-family": {
            "gemini/gemini-2.5-pro",
            "anthropic/claude-sonnet-4-6",
        },
        "edge-offline": {"ollama/qwen3:4b"},
    }

    for alias, required_models in expected_models.items():
        assert alias in aliases
        assert required_models.issubset(set(aliases[alias]))

    assert "self-hosted-sglang" in aliases
    assert "candidate-eval" in aliases

    router_settings = cast(dict[str, Any], cfg["router_settings"])
    fallbacks = cast(list[dict[str, list[str]]], router_settings["fallbacks"])
    assert len(fallbacks) >= 5
    for mapping in fallbacks:
        for source_alias, targets in mapping.items():
            assert source_alias in aliases
            assert len(targets) >= 1
            for target_alias in targets:
                assert target_alias in aliases


def test_router_policy_tiers_thresholds_weights_and_slices() -> None:
    """Verify 4-tier routing policy, fatigue weights, shadow audit, and slice fallbacks."""
    policy = _load_yaml("config/router_policy.yaml")
    litellm_aliases = _litellm_aliases(_load_yaml("config/litellm_config.yaml"))

    tiers = cast(dict[str, Any], policy["tiers"])
    assert set(tiers.keys()) == {"tier0", "tier1a", "tier1b", "tier2"}

    tier0 = cast(dict[str, Any], tiers["tier0"])
    assert tier0["name"] == "Silent Pass"
    assert tier0["max_latency_ms"] <= 5
    assert tier0["regex_enabled"] is True
    assert tier0["cosine_threshold"] == pytest.approx(0.25)
    assert tier0["cosine_operator"] == "lt"
    assert tier0["action"] == "silent_pass"

    tier2 = cast(dict[str, Any], tiers["tier2"])
    triggers = cast(dict[str, Any], tier2["escalation_triggers"])
    assert triggers["logprob_margin_threshold"] == pytest.approx(0.35)
    assert triggers["confidence_threshold"] == pytest.approx(0.80)

    weights = cast(dict[str, Any], policy["fatigue_penalty_weights"])
    assert weights["w_resolved"] == pytest.approx(100.0)
    assert weights["w_fatigue"] == pytest.approx(5.0)
    assert weights["w_override"] == pytest.approx(60.0)

    shadow = cast(dict[str, Any], policy["shadow_audit"])
    assert shadow["enabled"] is True
    assert shadow["sample_rate"] == pytest.approx(0.10)
    assert shadow["judge_alias"] in litellm_aliases
    assert shadow["candidate_alias"] in litellm_aliases

    slices = cast(dict[str, Any], policy["slice_fallbacks"])
    assert slices["deterministic"] is True
    rules = cast(list[dict[str, Any]], slices["rules"])
    assert len(rules) >= 4
    for rule in rules:
        assert rule["primary_alias"] in litellm_aliases
        for fallback_alias in rule["fallback_chain"]:
            assert fallback_alias in litellm_aliases


def test_budget_policy_ceilings_ttl_depth_and_virtual_cards() -> None:
    """Verify max_depth == 2, ttl_hours, USD/token ceilings, and virtual card caps."""
    budget = _load_yaml("config/budget_policy.yaml")

    global_cfg = cast(dict[str, Any], budget["global"])
    assert global_cfg["max_depth"] == 2
    assert global_cfg["default_ttl_hours"] > 0

    per_task = cast(dict[str, Any], budget["per_task"])
    assert per_task["max_depth"] == 2
    assert per_task["ttl_hours"] > 0
    assert per_task["subagent_ttl_hours"] > 0
    assert per_task["max_usd"] > 0
    assert per_task["max_total_tokens"] >= per_task["max_input_tokens"]

    per_tenant = cast(dict[str, Any], budget["per_tenant"])
    assert per_tenant["ttl_hours"] > 0
    assert per_tenant["max_usd_monthly"] >= per_tenant["max_usd_daily"] > 0
    assert per_tenant["max_tokens_monthly"] >= per_tenant["max_tokens_daily"] > 0

    vc = cast(dict[str, Any], budget["virtual_card_defaults"])
    assert vc["enabled"] is True
    assert vc["default_ttl_hours"] > 0
    assert vc["default_single_tx_cap_usd"] > 0
    assert vc["default_per_merchant_daily_cap_usd"] >= vc["default_single_tx_cap_usd"]
    assert vc["default_per_merchant_monthly_cap_usd"] >= vc["default_per_merchant_daily_cap_usd"]
    merchant_caps = cast(dict[str, Any], vc["merchant_caps"])
    assert "default" in merchant_caps


def test_reef_recipe_continual_adaptation_and_canary_thresholds() -> None:
    """Verify SEAL, RL's Razor, CISPO rank-32 LoRA recipe, agentshield, and 5% canary."""
    recipe = _load_yaml("config/reef_recipe.yaml")
    litellm_aliases = _litellm_aliases(_load_yaml("config/litellm_config.yaml"))

    assert recipe["phase"] == "phase_3_continual_adaptation"

    runtime = cast(dict[str, Any], recipe["runtime"])
    assert runtime["trainer"] == "Unsloth"
    assert runtime["orchestrator"] == "Reef"
    assert runtime["serving_alias"] in litellm_aliases
    assert runtime["candidate_alias"] in litellm_aliases

    lora = cast(dict[str, Any], recipe["lora"])
    assert lora["rank"] == 32

    algorithms = cast(dict[str, Any], recipe["algorithms"])
    assert algorithms["seal"]["enabled"] is True
    assert algorithms["seal"]["name"] == "SEAL"
    assert algorithms["rls_razor"]["enabled"] is True
    assert algorithms["rls_razor"]["name"] == "RL's Razor"
    assert algorithms["cispo"]["enabled"] is True
    assert algorithms["cispo"]["name"] == "CISPO"

    gate = cast(dict[str, Any], recipe["security_gate"])
    assert gate["gate_name"] == "ecc-agentshield"
    assert gate["enabled"] is True
    assert gate["mandatory_before_canary"] is True

    canary = cast(dict[str, Any], recipe["canary"])
    assert canary["enabled"] is True
    assert canary["initial_traffic_percent"] == 5
    assert canary["auto_rollback"] is True
    thresholds = cast(dict[str, Any], canary["rollback_thresholds"])
    assert thresholds["max_security_incidents"] == 0
    assert thresholds["max_error_rate_delta"] > 0
    assert thresholds["max_latency_p95_regression_pct"] > 0
    assert thresholds["max_judge_score_drop"] > 0
