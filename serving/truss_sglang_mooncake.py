"""MIT Truss + SGLang (RadixAttention & P-D disaggregation) + Mooncake NVMe packager."""

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "GeneratedTrussBundle",
    "MooncakeNVMeConfig",
    "PrefillDecodeTopology",
    "ServingRole",
    "TrussModelConfig",
    "TrussSGLangPackager",
]


class ServingRole(StrEnum):
    """Execution role for an SGLang Truss deployment unit."""

    PREFILL = "prefill"
    DECODE = "decode"
    UNIFIED = "unified"


class MooncakeNVMeConfig(BaseModel):
    """Mooncake NVMe SSD-as-HBM KV-cache offloading and RDMA/TCP transfer configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    nvme_mount_paths: list[str] = Field(default_factory=lambda: ["/mnt/nvme0/mooncake_kv"])
    ssd_pool_size_gb: int = Field(default=512, ge=1)
    dram_buffer_size_gb: int = Field(default=64, ge=1)
    segment_size_mb: int = Field(default=64, ge=1)
    transfer_protocol: Literal["rdma", "tcp"] = "rdma"
    metadata_server_url: str = "http://127.0.0.1:8080/metadata"
    master_server_address: str = "127.0.0.1:50051"
    local_hostname: str = "127.0.0.1"
    device_names: list[str] = Field(default_factory=lambda: ["mlx5_0"])
    eviction_policy: Literal["lru", "lfu", "fifo"] = "lru"
    enable_nvme_direct_io: bool = True

    @field_validator("nvme_mount_paths")
    @classmethod
    def _validate_nvme_paths(cls, value: list[str]) -> list[str]:
        cleaned = [path.strip() for path in value if path.strip()]
        if not cleaned:
            raise ValueError("nvme_mount_paths must contain at least one non-empty path.")
        return cleaned

    @field_validator("device_names")
    @classmethod
    def _validate_device_names(cls, value: list[str]) -> list[str]:
        return [name.strip() for name in value if name.strip()]

    @model_validator(mode="after")
    def _validate_endpoints(self) -> Self:
        if self.enabled and self.transfer_protocol == "rdma" and not self.device_names:
            raise ValueError("RDMA transfer protocol requires at least one device name.")
        if not self.metadata_server_url.strip():
            raise ValueError("metadata_server_url must be non-empty.")
        if not self.master_server_address.strip():
            raise ValueError("master_server_address must be non-empty.")
        return self

    def to_mooncake_env(self) -> dict[str, str]:
        """Build deterministic Mooncake environment variables for SGLang processes."""
        if not self.enabled:
            return {"MOONCAKE_ENABLED": "false"}
        return {
            "MOONCAKE_ENABLED": "true",
            "MOONCAKE_LOCAL_HOSTNAME": self.local_hostname,
            "MOONCAKE_METADATA_SERVER": self.metadata_server_url,
            "MOONCAKE_MASTER_ADDR": self.master_server_address,
            "MOONCAKE_PROTOCOL": self.transfer_protocol,
            "MOONCAKE_DEVICE_NAMES": ",".join(self.device_names),
            "MOONCAKE_NVME_PATHS": ",".join(self.nvme_mount_paths),
            "MOONCAKE_SSD_POOL_GB": str(self.ssd_pool_size_gb),
            "MOONCAKE_DRAM_BUFFER_GB": str(self.dram_buffer_size_gb),
            "MOONCAKE_SEGMENT_SIZE_MB": str(self.segment_size_mb),
            "MOONCAKE_EVICTION_POLICY": self.eviction_policy,
            "MOONCAKE_DIRECT_IO": "true" if self.enable_nvme_direct_io else "false",
        }

    def to_mooncake_store_config(self) -> dict[str, Any]:
        """Build structured Mooncake Store NVMe SSD-as-HBM pool configuration."""
        return {
            "enabled": self.enabled,
            "local_hostname": self.local_hostname,
            "metadata_server": self.metadata_server_url,
            "master_server_address": self.master_server_address,
            "protocol": self.transfer_protocol,
            "device_names": list(self.device_names),
            "storage_hierarchy": {
                "dram_buffer_size_gb": self.dram_buffer_size_gb,
                "nvme_ssd_pool": {
                    "mount_paths": list(self.nvme_mount_paths),
                    "total_capacity_gb": self.ssd_pool_size_gb,
                    "segment_size_mb": self.segment_size_mb,
                    "direct_io": self.enable_nvme_direct_io,
                    "eviction_policy": self.eviction_policy,
                },
            },
        }


class PrefillDecodeTopology(BaseModel):
    """SGLang RadixAttention and Prefill-Decode disaggregation topology."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["disaggregated", "unified"] = "disaggregated"
    prefill_instances: int = Field(default=2, ge=0)
    decode_instances: int = Field(default=2, ge=0)
    prefill_tp_size: int = Field(default=2, ge=1)
    decode_tp_size: int = Field(default=4, ge=1)
    prefill_port_base: int = Field(default=30000, ge=1024, le=65535)
    decode_port_base: int = Field(default=31000, ge=1024, le=65535)
    bootstrap_port: int = Field(default=8998, ge=1024, le=65535)
    router_port: int = Field(default=8000, ge=1024, le=65535)
    transfer_backend: Literal["mooncake", "nixl"] = "mooncake"
    enable_radix_attention: bool = True
    radix_chunked_prefill_size: int = Field(default=8192, ge=256)
    kv_cache_dtype: Literal["auto", "fp8_e5m2", "fp8_e4m3"] = "auto"

    @model_validator(mode="after")
    def _validate_topology(self) -> Self:
        if self.mode == "disaggregated":
            if self.prefill_instances < 1 or self.decode_instances < 1:
                raise ValueError(
                    "Disaggregated mode requires at least 1 prefill and 1 decode instance."
                )
            prefill_ports = set(
                range(self.prefill_port_base, self.prefill_port_base + self.prefill_instances)
            )
            decode_ports = set(
                range(self.decode_port_base, self.decode_port_base + self.decode_instances)
            )
            if max(prefill_ports) > 65535 or max(decode_ports) > 65535:
                raise ValueError("Instance port range exceeds TCP port maximum (65535).")
            if prefill_ports & decode_ports:
                raise ValueError("Prefill and decode port ranges must not overlap.")
            if self.bootstrap_port in prefill_ports or self.bootstrap_port in decode_ports:
                raise ValueError("bootstrap_port must not collide with prefill or decode ports.")
            if self.router_port in prefill_ports or self.router_port in decode_ports:
                raise ValueError("router_port must not collide with prefill or decode ports.")
            if self.router_port == self.bootstrap_port:
                raise ValueError("router_port and bootstrap_port must be distinct.")
        return self


class TrussModelConfig(BaseModel):
    """Input specification for generating a zero-lock-in MIT Truss + SGLang bundle."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "Qwen/Qwen3-32B"
    served_model_alias: str = "self-hosted-sglang"
    truss_name: str = "sglang-mooncake-radix"
    serving_role: ServingRole = ServingRole.UNIFIED
    python_version: str = "py312"
    base_image: str = "lmsysorg/sglang:v0.4.6.post1-cu124"
    accelerator: str = "H100"
    accelerator_count: int = Field(default=4, ge=1)
    cpu_count: int = Field(default=32, ge=1)
    memory: str = "256Gi"
    max_seq_len: int = Field(default=32768, ge=512)
    mem_fraction_static: float = Field(default=0.88, gt=0.1, le=0.98)
    host: str = "0.0.0.0"
    http_port: int = Field(default=8080, ge=1024, le=65535)
    enable_openai_api: bool = True
    proprietary_cloud_lockin: Literal[False] = False
    topology: PrefillDecodeTopology = Field(default_factory=PrefillDecodeTopology)
    mooncake: MooncakeNVMeConfig = Field(default_factory=MooncakeNVMeConfig)
    extra_pip_requirements: list[str] = Field(
        default_factory=lambda: [
            "sglang[all]>=0.4.6",
            "mooncake-transfer-engine>=0.3.2",
            "pydantic>=2.7",
        ]
    )
    environment_variables: dict[str, str] = Field(default_factory=dict)

    @field_validator("model_name", "served_model_alias", "truss_name", "base_image")
    @classmethod
    def _validate_non_empty_strings(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration string fields must not be empty.")
        return stripped

    @model_validator(mode="after")
    def _validate_role_and_topology(self) -> Self:
        if (
            self.serving_role in (ServingRole.PREFILL, ServingRole.DECODE)
            and self.topology.mode != "disaggregated"
        ):
            raise ValueError(
                "PREFILL and DECODE serving roles require topology.mode == 'disaggregated'."
            )
        if self.topology.transfer_backend == "mooncake" and self.topology.mode == "disaggregated":
            if not self.mooncake.enabled:
                raise ValueError(
                    "Mooncake transfer backend in disaggregated mode requires mooncake.enabled=True."
                )
        return self


class GeneratedTrussBundle(BaseModel):
    """Deterministic MIT Truss package contents and CLI launch commands."""

    model_config = ConfigDict(extra="forbid")

    truss_name: str
    serving_role: ServingRole
    config_yaml: str
    config_dict: dict[str, Any]
    model_py: str
    mooncake_config_json: str
    launch_commands: list[str]
    bundle_sha256: str

    def write_to_directory(self, target_dir: Path) -> dict[str, Path]:
        """Materialize the Truss bundle directory tree on local disk."""
        model_dir = target_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        config_path = target_dir / "config.yaml"
        init_path = model_dir / "__init__.py"
        model_path = model_dir / "model.py"
        mooncake_path = target_dir / "mooncake_nvme.json"
        launch_path = target_dir / "launch.sh"

        config_path.write_text(self.config_yaml, encoding="utf-8")
        init_path.write_text('"""Generated MIT Truss model package."""\n', encoding="utf-8")
        model_path.write_text(self.model_py, encoding="utf-8")
        mooncake_path.write_text(self.mooncake_config_json, encoding="utf-8")
        launch_script = "#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(
            self.launch_commands
        ) + "\n"
        launch_path.write_text(launch_script, encoding="utf-8")

        return {
            "config_yaml": config_path,
            "model_init": init_path,
            "model_py": model_path,
            "mooncake_nvme_json": mooncake_path,
            "launch_sh": launch_path,
        }


class TrussSGLangPackager:
    """Builds MIT Truss bundles for self-hosted SGLang + Mooncake NVMe deployments."""

    def build_config_dict(self, config: TrussModelConfig) -> dict[str, Any]:
        """Construct the deterministic MIT Truss config.yaml dictionary."""
        merged_env: dict[str, str] = {
            "TRUSS_LICENSE": "MIT",
            "TRUSS_SELF_HOSTED": "true",
            "TRUSS_SERVING_ROLE": config.serving_role.value,
            "SGLANG_MODEL_PATH": config.model_name,
            "SGLANG_SERVED_MODEL_ALIAS": config.served_model_alias,
            "SGLANG_RADIX_ATTENTION": "true" if config.topology.enable_radix_attention else "false",
            "SGLANG_DISAGGREGATION_MODE": config.topology.mode,
        }
        merged_env.update(config.mooncake.to_mooncake_env())
        for key in sorted(config.environment_variables):
            merged_env[key] = config.environment_variables[key]

        requirements = sorted(set(config.extra_pip_requirements))

        return {
            "model_name": config.truss_name,
            "python_version": config.python_version,
            "base_image": {
                "image": config.base_image,
            },
            "requirements": requirements,
            "resources": {
                "accelerator": f"{config.accelerator}:{config.accelerator_count}",
                "cpu": str(config.cpu_count),
                "memory": config.memory,
                "use_gpu": True,
            },
            "environment_variables": merged_env,
            "runtime": {
                "predict_concurrency": 64,
                "is_websocket_endpoint": False,
            },
            "model_metadata": {
                "license": "MIT",
                "proprietary_cloud_lockin": False,
                "serving_role": config.serving_role.value,
                "base_model": config.model_name,
                "served_model_alias": config.served_model_alias,
                "radix_attention": {
                    "enabled": config.topology.enable_radix_attention,
                    "chunked_prefill_size": config.topology.radix_chunked_prefill_size,
                    "kv_cache_dtype": config.topology.kv_cache_dtype,
                },
                "prefill_decode_disaggregation": {
                    "mode": config.topology.mode,
                    "transfer_backend": config.topology.transfer_backend,
                    "prefill_instances": config.topology.prefill_instances,
                    "decode_instances": config.topology.decode_instances,
                    "prefill_tp_size": config.topology.prefill_tp_size,
                    "decode_tp_size": config.topology.decode_tp_size,
                    "bootstrap_port": config.topology.bootstrap_port,
                    "router_port": config.topology.router_port,
                },
                "mooncake_nvme": config.mooncake.to_mooncake_store_config(),
            },
        }

    def render_config_yaml(self, config: TrussModelConfig) -> str:
        """Render deterministic MIT Truss config.yaml text."""
        config_dict = self.build_config_dict(config)
        return str(yaml.safe_dump(config_dict, sort_keys=False, default_flow_style=False))

    def render_model_py(self, config: TrussModelConfig) -> str:
        """Generate self-contained MIT Truss model/model.py wrapping SGLang + Mooncake."""
        tp_size = self._effective_tp_size(config)
        mooncake_flag = "True" if config.mooncake.enabled else "False"
        radix_flag = "True" if config.topology.enable_radix_attention else "False"
        disagg_mode = (
            config.serving_role.value
            if config.topology.mode == "disaggregated"
            and config.serving_role in (ServingRole.PREFILL, ServingRole.DECODE)
            else config.topology.mode
        )
        nvme_paths_repr = json.dumps(config.mooncake.nvme_mount_paths)

        lines = [
            '"""Self-hosted MIT Truss wrapper for SGLang RadixAttention + Mooncake NVMe."""',
            "",
            "from __future__ import annotations",
            "",
            "import os",
            "from typing import Any",
            "",
            "",
            "class Model:",
            '    """MIT Truss Model entrypoint with zero proprietary cloud dependencies."""',
            "",
            "    def __init__(self, **kwargs: Any) -> None:",
            "        self._kwargs = kwargs",
            f"        self.model_path: str = os.environ.get('SGLANG_MODEL_PATH', {config.model_name!r})",
            f"        self.served_model_alias: str = {config.served_model_alias!r}",
            f"        self.serving_role: str = {config.serving_role.value!r}",
            f"        self.disaggregation_mode: str = {disagg_mode!r}",
            f"        self.enable_radix_attention: bool = {radix_flag}",
            f"        self.mooncake_enabled: bool = {mooncake_flag}",
            f"        self.nvme_mount_paths: list[str] = {nvme_paths_repr}",
            f"        self.tp_size: int = {tp_size}",
            f"        self.max_seq_len: int = {config.max_seq_len}",
            f"        self.mem_fraction_static: float = {config.mem_fraction_static}",
            "        self._engine: Any = None",
            "",
            "    def build_engine_kwargs(self) -> dict[str, Any]:",
            '        """Build deterministic SGLang Engine configuration."""',
            "        engine_kwargs: dict[str, Any] = {",
            '            "model_path": self.model_path,',
            '            "tp_size": self.tp_size,',
            '            "context_length": self.max_seq_len,',
            '            "mem_fraction_static": self.mem_fraction_static,',
            f'            "chunked_prefill_size": {config.topology.radix_chunked_prefill_size},',
            f'            "kv_cache_dtype": {config.topology.kv_cache_dtype!r},',
            '            "disable_radix_cache": not self.enable_radix_attention,',
            "        }",
            '        if self.disaggregation_mode in ("prefill", "decode"):',
            '            engine_kwargs["disaggregation_mode"] = self.disaggregation_mode',
            "            engine_kwargs[\"disaggregation_transfer_backend\"] = (",
            f"                {config.topology.transfer_backend!r}",
            "            )",
            "            engine_kwargs[\"disaggregation_bootstrap_port\"] = (",
            f"                {config.topology.bootstrap_port}",
            "            )",
            "        if self.mooncake_enabled:",
            '            engine_kwargs["enable_hierarchical_cache"] = True',
            '            engine_kwargs["hicache_storage_backend"] = "mooncake"',
            "        return engine_kwargs",
            "",
            "    def load(self) -> None:",
            '        """Initialize the local SGLang runtime engine."""',
            "        import sglang as sgl  # type: ignore[import-not-found]",
            "",
            "        self._engine = sgl.Engine(**self.build_engine_kwargs())",
            "",
            "    def preprocess(self, model_input: dict[str, Any]) -> dict[str, Any]:",
            '        """Normalize OpenAI-compatible or direct prompt payloads."""',
            '        if "messages" in model_input:',
            '            messages = model_input["messages"]',
            '            prompt = "\\n".join(',
            '                f"{msg.get(\'role\', \'user\')}: {msg.get(\'content\', \'\')}"',
            "                for msg in messages",
            "            )",
            "        else:",
            '            prompt = str(model_input.get("prompt", ""))',
            '        sampling_params = dict(model_input.get("sampling_params", {}))',
            '        sampling_params.setdefault("max_new_tokens", int(model_input.get("max_tokens", 1024)))',
            '        sampling_params.setdefault("temperature", float(model_input.get("temperature", 0.0)))',
            '        return {"prompt": prompt, "sampling_params": sampling_params}',
            "",
            "    def predict(self, model_input: dict[str, Any]) -> dict[str, Any]:",
            '        """Run inference through SGLang with RadixAttention KV reuse."""',
            "        if self._engine is None:",
            '            raise RuntimeError("SGLang engine is not loaded; call load() first.")',
            "        normalized = self.preprocess(model_input)",
            "        result = self._engine.generate(",
            '            normalized["prompt"],',
            '            sampling_params=normalized["sampling_params"],',
            "        )",
            "        return self.postprocess(result)",
            "",
            "    def postprocess(self, model_output: Any) -> dict[str, Any]:",
            '        """Return structured response metadata without proprietary wrappers."""',
            "        if isinstance(model_output, dict):",
            "            text = str(model_output.get(\"text\", \"\"))",
            '            meta = model_output.get("meta_info", {})',
            "        else:",
            "            text = str(model_output)",
            "            meta = {}",
            "        return {",
            '            "model": self.served_model_alias,',
            '            "serving_role": self.serving_role,',
            '            "text": text,',
            '            "meta_info": meta,',
            "        }",
            "",
        ]
        return "\n".join(lines)

    def build_launch_commands(self, config: TrussModelConfig) -> list[str]:
        """Build deterministic CLI commands for Mooncake NVMe + SGLang servers."""
        commands: list[str] = []

        if config.mooncake.enabled:
            master_host, _, master_port = config.mooncake.master_server_address.partition(":")
            port_value = master_port or "50051"
            nvme_paths_csv = ",".join(config.mooncake.nvme_mount_paths)
            commands.append(
                "mooncake_master"
                f" --host={master_host or '127.0.0.1'}"
                f" --port={port_value}"
                f" --protocol={config.mooncake.transfer_protocol}"
                f" --eviction-policy={config.mooncake.eviction_policy}"
                f" --dram-buffer-gb={config.mooncake.dram_buffer_size_gb}"
                f" --ssd-pool-gb={config.mooncake.ssd_pool_size_gb}"
                f" --nvme-paths={nvme_paths_csv}"
            )

        if config.topology.mode == "unified":
            commands.append(
                self._format_sglang_server_cmd(
                    config=config,
                    port=config.http_port,
                    tp_size=config.accelerator_count,
                    disagg_mode=None,
                )
            )
            return commands

        prefill_urls: list[str] = []
        decode_urls: list[str] = []

        for idx in range(config.topology.prefill_instances):
            port = config.topology.prefill_port_base + idx
            prefill_urls.append(f"http://127.0.0.1:{port}")
            if config.serving_role in (ServingRole.PREFILL, ServingRole.UNIFIED):
                commands.append(
                    self._format_sglang_server_cmd(
                        config=config,
                        port=port,
                        tp_size=config.topology.prefill_tp_size,
                        disagg_mode="prefill",
                    )
                )

        for idx in range(config.topology.decode_instances):
            port = config.topology.decode_port_base + idx
            decode_urls.append(f"http://127.0.0.1:{port}")
            if config.serving_role in (ServingRole.DECODE, ServingRole.UNIFIED):
                commands.append(
                    self._format_sglang_server_cmd(
                        config=config,
                        port=port,
                        tp_size=config.topology.decode_tp_size,
                        disagg_mode="decode",
                    )
                )

        if config.serving_role == ServingRole.UNIFIED:
            prefill_args = " ".join(f"--prefill {url}" for url in prefill_urls)
            decode_args = " ".join(f"--decode {url}" for url in decode_urls)
            commands.append(
                "python3 -m sglang_router.launch_router"
                " --pd-disaggregation"
                f" {prefill_args}"
                f" {decode_args}"
                f" --host {config.host}"
                f" --port {config.topology.router_port}"
            )

        return commands

    def package(self, config: TrussModelConfig) -> GeneratedTrussBundle:
        """Assemble a complete, deterministic MIT Truss + SGLang + Mooncake bundle."""
        config_dict = self.build_config_dict(config)
        config_yaml = yaml.safe_dump(config_dict, sort_keys=False, default_flow_style=False)
        model_py = self.render_model_py(config)
        mooncake_config_json = json.dumps(
            config.mooncake.to_mooncake_store_config(),
            indent=2,
            sort_keys=True,
        )
        launch_commands = self.build_launch_commands(config)

        digest_payload = json.dumps(
            {
                "config_yaml": config_yaml,
                "model_py": model_py,
                "mooncake_config_json": mooncake_config_json,
                "launch_commands": launch_commands,
            },
            sort_keys=True,
        )
        bundle_sha256 = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()

        return GeneratedTrussBundle(
            truss_name=config.truss_name,
            serving_role=config.serving_role,
            config_yaml=config_yaml,
            config_dict=config_dict,
            model_py=model_py,
            mooncake_config_json=mooncake_config_json,
            launch_commands=launch_commands,
            bundle_sha256=bundle_sha256,
        )

    def _effective_tp_size(self, config: TrussModelConfig) -> int:
        if config.serving_role == ServingRole.PREFILL:
            return config.topology.prefill_tp_size
        if config.serving_role == ServingRole.DECODE:
            return config.topology.decode_tp_size
        return config.accelerator_count

    def _format_sglang_server_cmd(
        self,
        *,
        config: TrussModelConfig,
        port: int,
        tp_size: int,
        disagg_mode: Literal["prefill", "decode"] | None,
    ) -> str:
        parts = [
            "python3 -m sglang.launch_server",
            f"--model-path {config.model_name}",
            f"--served-model-name {config.served_model_alias}",
            f"--host {config.host}",
            f"--port {port}",
            f"--tp {tp_size}",
            f"--context-length {config.max_seq_len}",
            f"--mem-fraction-static {config.mem_fraction_static}",
            f"--chunked-prefill-size {config.topology.radix_chunked_prefill_size}",
            f"--kv-cache-dtype {config.topology.kv_cache_dtype}",
        ]
        if not config.topology.enable_radix_attention:
            parts.append("--disable-radix-cache")
        if disagg_mode is not None:
            parts.extend(
                [
                    f"--disaggregation-mode {disagg_mode}",
                    f"--disaggregation-transfer-backend {config.topology.transfer_backend}",
                    f"--disaggregation-bootstrap-port {config.topology.bootstrap_port}",
                ]
            )
        if config.mooncake.enabled:
            parts.extend(
                [
                    "--enable-hierarchical-cache",
                    "--hicache-storage-backend mooncake",
                ]
            )
        return " ".join(parts)
