"""Built-in provider catalog, data tiers, and typed ProviderSpec model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

from runtime.local_server_guard import LOOPBACK_HOSTS

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_MODEL = "deepseek-r1:7b"

DataTier = Literal[
    "local", "local_proxy", "free_cloud_logged", "free_cloud_no_train", "paid_zero_train"
]
ModelTier = Literal["heavy", "balanced", "fast"]
DATA_TIERS: tuple[DataTier, ...] = (
    "local",
    "local_proxy",
    "free_cloud_logged",
    "free_cloud_no_train",
    "paid_zero_train",
)
MODEL_TIERS: tuple[ModelTier, ...] = ("heavy", "balanced", "fast")


def _is_loopback_url(url: str) -> bool:
    host = urlsplit(url).hostname
    return host is not None and host.lower() in LOOPBACK_HOSTS


class ProviderSpec(BaseModel):
    """Typed provider endpoint with data-tier, model-tier, quota, and cost metadata."""

    provider_id: str = ""
    base_url: str
    api_key_env: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    priority: int = 100
    rpm_limit: int = Field(default=0, ge=0)
    cost_per_1k_input: float = Field(default=0.0, ge=0.0)
    cost_per_1k_output: float = Field(default=0.0, ge=0.0)
    data_tier: DataTier | None = None
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    api_key: str = Field(default="", repr=False)
    configured: bool = True

    # Backward-compatible aliases used by ProviderConfig callers and describe().
    name: str = ""
    model: str = ""
    is_local: bool = False
    input_cost_per_1k_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1k_usd: float = Field(default=0.0, ge=0.0)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlsplit(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid provider base_url: {value!r}")
        return cleaned

    def model_post_init(self, __context: Any) -> None:
        """Derive legacy aliases, validate tiers, and enforce loopback for local tiers."""
        legacy_name = self.name.strip()
        provider_id = self.provider_id.strip() or legacy_name
        if not provider_id:
            raise ValueError("Provider provider_id and name must not be empty.")
        self.provider_id = provider_id
        self.name = legacy_name or provider_id

        legacy_model = self.model.strip()
        cleaned_models = {
            str(key).strip(): str(value).strip()
            for key, value in self.models.items()
            if str(value).strip()
        }
        unknown_tiers = set(cleaned_models) - set(MODEL_TIERS)
        if unknown_tiers:
            raise ValueError(
                f"Unknown model tier keys {sorted(unknown_tiers)}; expected {MODEL_TIERS}"
            )
        if not cleaned_models and legacy_model:
            cleaned_models = {tier: legacy_model for tier in MODEL_TIERS}
        if not cleaned_models:
            raise ValueError("Provider must define `model` or `models` for a model tier.")
        self.models = cleaned_models
        self.model = legacy_model or cleaned_models.get("balanced") or next(
            iter(cleaned_models.values())
        )

        if self.cost_per_1k_input == 0.0 and self.input_cost_per_1k_usd > 0.0:
            self.cost_per_1k_input = self.input_cost_per_1k_usd
        else:
            self.input_cost_per_1k_usd = self.cost_per_1k_input
        if self.cost_per_1k_output == 0.0 and self.output_cost_per_1k_usd > 0.0:
            self.cost_per_1k_output = self.output_cost_per_1k_usd
        else:
            self.output_cost_per_1k_usd = self.cost_per_1k_output

        if self.data_tier is not None and self.data_tier not in DATA_TIERS:
            raise ValueError(f"Unknown data tier: {self.data_tier!r}")
        if self.is_local:
            if self.data_tier is None:
                self.data_tier = "local"
            elif self.data_tier not in {"local", "local_proxy"}:
                raise ValueError(
                    "Providers marked is_local=True must use data_tier 'local' or 'local_proxy'."
                )
        elif self.data_tier is None:
            self.data_tier = "paid_zero_train"
        if self.data_tier == "local":
            self.is_local = True
        if self.data_tier in {"local", "local_proxy"} and not _is_loopback_url(self.base_url):
            raise ValueError(
                "Local data tier providers must use a loopback base_url "
                f"(127.0.0.1, localhost, ::1), got {self.base_url!r}"
            )

    def model_for_tier(self, tier: ModelTier) -> str:
        """Return the configured model for a tier, falling back to balanced."""
        return self.models.get(tier) or self.models.get("balanced") or self.model

    def is_loopback(self) -> bool:
        """Return True when the provider endpoint is bound to a loopback host."""
        return _is_loopback_url(self.base_url)


class ProviderConfig(ProviderSpec):
    """Backward-compatible provider config; the unified contract is `ProviderSpec`."""


def _normalize_openai_base(base_url: str) -> str:
    """Ensure an Ollama/LM Studio/proxy base URL ends with /v1."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def _env_get(source: Mapping[str, str], *names: str, default: str = "") -> str:
    for name in names:
        value = source.get(name, "").strip()
        if value:
            return value
    return default


def _env_float(source: Mapping[str, str], name: str, default: float = 0.0) -> float:
    raw = source.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _tier_models(
    source: Mapping[str, str],
    prefix: str,
    defaults: Mapping[str, str],
) -> dict[str, str]:
    """Resolve `<prefix>_HEAVY|BALANCED|FAST` overrides with sane defaults per tier."""
    models: dict[str, str] = {}
    for tier in MODEL_TIERS:
        override = source.get(f"{prefix}_{tier.upper()}", "").strip()
        models[tier] = override or defaults.get(tier, defaults.get("balanced", ""))
    return models


CatalogRow = tuple[
    str, str, tuple[str, ...], DataTier, int, int, dict[str, str], str
]

# provider_id, base_url, key env names, data_tier, priority, rpm_limit, default models, env prefix
_CLOUD_CATALOG_ROWS: tuple[CatalogRow, ...] = (
    (
        "groq",
        "https://api.groq.com/openai/v1",
        ("GROQ_API_KEY",),
        "free_cloud_no_train",
        20,
        30,
        {
            "heavy": "llama-3.3-70b-versatile",
            "balanced": "llama-3.3-70b-versatile",
            "fast": "llama-3.1-8b-instant",
        },
        "VAYUOS_GROQ_MODEL",
    ),
    (
        "cerebras",
        "https://api.cerebras.ai/v1",
        ("CEREBRAS_API_KEY",),
        "free_cloud_no_train",
        21,
        30,
        {"heavy": "qwen-3-32b", "balanced": "qwen-3-32b", "fast": "llama3.1-8b"},
        "VAYUOS_CEREBRAS_MODEL",
    ),
    (
        "openrouter",
        "https://openrouter.ai/api/v1",
        ("OPENROUTER_API_KEY",),
        "free_cloud_no_train",
        22,
        20,
        {
            "heavy": "deepseek/deepseek-r1:free",
            "balanced": "qwen/qwen3-coder:free",
            "fast": "meta-llama/llama-3.3-70b-instruct:free",
        },
        "VAYUOS_OPENROUTER_MODEL",
    ),
    (
        "nvidia_nim",
        "https://integrate.api.nvidia.com/v1",
        ("NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"),
        "free_cloud_logged",
        23,
        40,
        {
            "heavy": "nvidia/nemotron-3-ultra-550b-a55b",
            "balanced": "nvidia/nemotron-3-ultra-550b-a55b",
            "fast": "meta/llama-3.3-70b-instruct",
        },
        "VAYUOS_NVIDIA_NIM_MODEL",
    ),
    (
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ("GEMINI_API_KEY",),
        "free_cloud_logged",
        24,
        15,
        {
            "heavy": "gemini-2.5-pro",
            "balanced": "gemini-2.5-flash",
            "fast": "gemini-2.5-flash-lite",
        },
        "VAYUOS_GEMINI_MODEL",
    ),
    (
        "sambanova",
        "https://api.sambanova.ai/v1",
        ("SAMBANOVA_API_KEY",),
        "free_cloud_no_train",
        25,
        20,
        {
            "heavy": "Meta-Llama-3.3-70B-Instruct",
            "balanced": "Meta-Llama-3.3-70B-Instruct",
            "fast": "Meta-Llama-3.1-8B-Instruct",
        },
        "VAYUOS_SAMBANOVA_MODEL",
    ),
    (
        "huggingface",
        "https://router.huggingface.co/v1",
        ("HF_TOKEN",),
        "free_cloud_no_train",
        26,
        30,
        {
            "heavy": "Qwen/Qwen2.5-72B-Instruct",
            "balanced": "Qwen/Qwen2.5-72B-Instruct",
            "fast": "Qwen/Qwen2.5-Coder-32B-Instruct",
        },
        "VAYUOS_HF_MODEL",
    ),
    (
        "github_models",
        "https://models.inference.ai.azure.com",
        ("GITHUB_MODELS_TOKEN",),
        "free_cloud_logged",
        27,
        15,
        {
            "heavy": "gpt-4o",
            "balanced": "gpt-4o-mini",
            "fast": "gpt-4o-mini",
        },
        "VAYUOS_GITHUB_MODEL",
    ),
    (
        "cohere",
        "https://api.cohere.com/compatibility/v1",
        ("COHERE_API_KEY",),
        "free_cloud_logged",
        28,
        20,
        {
            "heavy": "command-a-03-2025",
            "balanced": "command-r-plus-08-2024",
            "fast": "command-r-08-2024",
        },
        "VAYUOS_COHERE_MODEL",
    ),
)


def _legacy_cloud_spec(source: Mapping[str, str]) -> ProviderSpec | None:
    cloud_base = _env_get(
        source, "VAYUOS_CLOUD_BASE_URL", "OPENROUTER_BASE_URL", "DEEPSEEK_BASE_URL"
    )
    cloud_key = _env_get(
        source, "VAYUOS_CLOUD_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"
    )
    if not (cloud_base and cloud_key):
        return None
    provider_name = _env_get(
        source,
        "VAYUOS_CLOUD_PROVIDER",
        default="openrouter" if "openrouter" in cloud_base.lower() else "cloud",
    )
    cloud_model = _env_get(
        source, "VAYUOS_CLOUD_MODEL", "OPENROUTER_MODEL", default="deepseek-chat"
    )
    cloud_tier: DataTier = (
        "free_cloud_no_train"
        if provider_name == "openrouter" and ":free" in cloud_model
        else "paid_zero_train"
    )
    return ProviderSpec(
        provider_id=provider_name,
        name=provider_name,
        base_url=cloud_base,
        api_key=cloud_key,
        api_key_env="OPENROUTER_API_KEY" if provider_name == "openrouter" else "",
        data_tier=cloud_tier,
        priority=50,
        models={tier: cloud_model for tier in MODEL_TIERS},
        input_cost_per_1k_usd=_env_float(source, "VAYUOS_CLOUD_INPUT_COST_PER_1K_USD"),
        output_cost_per_1k_usd=_env_float(source, "VAYUOS_CLOUD_OUTPUT_COST_PER_1K_USD"),
    )


def catalog_specs(source: Mapping[str, str]) -> tuple[list[ProviderSpec], ProviderSpec | None]:
    """Build the built-in configurable provider catalog from env without secrets."""
    specs: list[ProviderSpec] = []

    local_base = _normalize_openai_base(
        _env_get(
            source,
            "VAYUOS_LOCAL_BASE_URL",
            "OLLAMA_API_BASE",
            default=DEFAULT_OLLAMA_BASE_URL,
        )
    )
    local_model = _env_get(
        source, "VAYUOS_LOCAL_MODEL", "OLLAMA_MODEL", default=DEFAULT_LOCAL_MODEL
    )
    specs.append(
        ProviderSpec(
            provider_id="ollama",
            name="ollama",
            base_url=local_base,
            api_key=_env_get(source, "VAYUOS_LOCAL_API_KEY", default="ollama-local"),
            data_tier="local",
            priority=0,
            models=_tier_models(
                source,
                "VAYUOS_OLLAMA_MODEL",
                {tier: local_model for tier in MODEL_TIERS},
            ),
        )
    )

    lmstudio_base = _env_get(source, "VAYUOS_LMSTUDIO_BASE_URL", "LMSTUDIO_BASE_URL")
    lmstudio_model = _env_get(source, "VAYUOS_LMSTUDIO_MODEL", default=local_model)
    specs.append(
        ProviderSpec(
            provider_id="lmstudio",
            name="lmstudio",
            base_url=_normalize_openai_base(lmstudio_base or "http://127.0.0.1:1234/v1"),
            api_key=_env_get(source, "VAYUOS_LMSTUDIO_API_KEY", default="lmstudio-local"),
            data_tier="local",
            priority=5,
            configured=bool(lmstudio_base),
            models=_tier_models(
                source,
                "VAYUOS_LMSTUDIO_MODEL",
                {tier: lmstudio_model for tier in MODEL_TIERS},
            ),
        )
    )

    router_url = _env_get(source, "VAYUOS_LOCAL_ROUTER_URL")
    specs.append(
        ProviderSpec(
            provider_id="local_proxy",
            name="local_proxy",
            base_url=_normalize_openai_base(router_url or "http://127.0.0.1:20128/v1"),
            api_key=_env_get(source, "VAYUOS_LOCAL_ROUTER_API_KEY"),
            api_key_env="VAYUOS_LOCAL_ROUTER_API_KEY",
            data_tier="local_proxy",
            priority=10,
            configured=bool(router_url),
            rpm_limit=60,
            models=_tier_models(
                source,
                "VAYUOS_LOCAL_ROUTER_MODEL",
                {tier: "local-proxy" for tier in MODEL_TIERS},
            ),
        )
    )

    legacy_cloud = _legacy_cloud_spec(source)
    paid_base = _env_get(source, "VAYUOS_PAID_BASE_URL")
    paid_key = _env_get(source, "VAYUOS_PAID_API_KEY")
    paid_provider = _env_get(source, "VAYUOS_PAID_PROVIDER", default="paid_endpoint")
    paid_configured = bool(paid_base and paid_key)

    reserved_ids: set[str] = set()
    if legacy_cloud is not None and paid_configured and legacy_cloud.provider_id == paid_provider:
        legacy_cloud = None
    if legacy_cloud is not None:
        reserved_ids.add(legacy_cloud.provider_id)
        specs.append(legacy_cloud)
    reserved_ids.add(paid_provider)

    for (
        provider_id,
        base_url,
        key_envs,
        data_tier,
        priority,
        rpm_limit,
        defaults,
        env_prefix,
    ) in _CLOUD_CATALOG_ROWS:
        if provider_id in reserved_ids:
            continue
        api_key = _env_get(source, *key_envs)
        specs.append(
            ProviderSpec(
                provider_id=provider_id,
                name=provider_id,
                base_url=base_url,
                api_key=api_key,
                api_key_env=key_envs[0],
                data_tier=data_tier,
                priority=priority,
                rpm_limit=rpm_limit,
                configured=bool(api_key),
                models=_tier_models(source, env_prefix, defaults),
            )
        )

    cf_token = _env_get(source, "CLOUDFLARE_API_TOKEN")
    cf_account = _env_get(source, "CLOUDFLARE_ACCOUNT_ID")
    if "cloudflare" not in reserved_ids:
        specs.append(
            ProviderSpec(
                provider_id="cloudflare",
                name="cloudflare",
                base_url=(
                    f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/v1"
                    if cf_account
                    else "https://api.cloudflare.com/client/v4/accounts/unconfigured/ai/v1"
                ),
                api_key=cf_token,
                api_key_env="CLOUDFLARE_API_TOKEN",
                data_tier="free_cloud_no_train",
                priority=29,
                rpm_limit=300,
                configured=bool(cf_token and cf_account),
                models=_tier_models(
                    source,
                    "VAYUOS_CLOUDFLARE_MODEL",
                    {
                        "heavy": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                        "balanced": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                        "fast": "@cf/meta/llama-3.1-8b-instruct-fast",
                    },
                ),
            )
        )

    if paid_provider in {row[0] for row in _CLOUD_CATALOG_ROWS} and not paid_configured:
        paid_provider = "paid_endpoint"
    if all(provider.provider_id != paid_provider for provider in specs) or paid_configured:
        specs.append(
            ProviderSpec(
                provider_id=paid_provider,
                name=paid_provider,
                base_url=paid_base or "https://api.openai.com/v1",
                api_key=paid_key,
                api_key_env="VAYUOS_PAID_API_KEY",
                data_tier="paid_zero_train",
                priority=90,
                configured=paid_configured,
                cost_per_1k_input=_env_float(source, "VAYUOS_PAID_COST_PER_1K_INPUT"),
                cost_per_1k_output=_env_float(source, "VAYUOS_PAID_COST_PER_1K_OUTPUT"),
                models=_tier_models(
                    source,
                    "VAYUOS_PAID_MODEL",
                    {"heavy": "gpt-4.1", "balanced": "gpt-4.1-mini", "fast": "gpt-4.1-nano"},
                ),
            )
        )

    # Keep insertion order stable while removing any accidental duplicate IDs.
    seen: set[str] = set()
    deduped: list[ProviderSpec] = []
    for provider in specs:
        if provider.provider_id in seen:
            continue
        seen.add(provider.provider_id)
        deduped.append(provider)
    return deduped, legacy_cloud


# Backward-compatible private alias used by tests and earlier imports.
_catalog_specs = catalog_specs
