"""Server-side free developer API key pool with 429 cooldown rotation and zero client exposure."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field

FREE_PORTAL_CATALOG: Final[tuple[dict[str, str], ...]] = (
    {
        "provider": "groq",
        "portal_name": "Groq Console",
        "portal_url": "https://console.groq.com",
        "env_var": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "qwen-qwq-32b",
    },
    {
        "provider": "cerebras",
        "portal_name": "Cerebras Cloud",
        "portal_url": "https://cloud.cerebras.ai",
        "env_var": "CEREBRAS_API_KEY",
        "base_url": "https://api.cerebras.ai/v1",
        "default_model": "qwen-3-32b",
    },
    {
        "provider": "gemini",
        "portal_name": "Google AI Studio",
        "portal_url": "https://aistudio.google.com",
        "env_var": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
    },
    {
        "provider": "openrouter",
        "portal_name": "OpenRouter (:free)",
        "portal_url": "https://openrouter.ai/keys",
        "env_var": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "qwen/qwen3-coder:free",
    },
    {
        "provider": "nvidia_nim",
        "portal_name": "NVIDIA NIM",
        "portal_url": "https://build.nvidia.com",
        "env_var": "NVIDIA_NIM_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "default_model": "nvidia/nemotron-3-ultra-550b-a55b",
    },
    {
        "provider": "mistral",
        "portal_name": "Mistral La Plateforme",
        "portal_url": "https://console.mistral.ai",
        "env_var": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "devstral-small-latest",
    },
)

_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{12,}"),
    re.compile(r"gsk_[0-9A-Za-z]{12,}"),
    re.compile(r"nvapi-[0-9A-Za-z_\-]{12,}"),
    re.compile(r"sk-or-v1-[0-9A-Za-z]{12,}"),
    re.compile(r"csk-[0-9A-Za-z_\-]{12,}"),
    re.compile(r"hf_[0-9A-Za-z]{12,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{12,}"),
    re.compile(r"gh[pousr]_[0-9A-Za-z]{12,}"),
    re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*[\"']?[A-Za-z0-9._\-]{6,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub raw provider keys and Bearer tokens so secrets never leak to UI or logs."""
    cleaned = text
    for secret in extra_secrets:
        tok = secret.strip()
        if len(tok) >= 6 and tok in cleaned:
            cleaned = cleaned.replace(tok, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


@dataclass(slots=True)
class PoolSlot:
    """Single server-side credential slot with per-slot rate-limit cooldown."""

    provider: str
    env_var: str
    base_url: str
    model: str
    api_key: str
    cooldown_until: float = 0.0


class SafePortalLLMStatus(BaseModel):
    """Client-safe inference status containing zero raw keys or internal env names."""

    model_config = ConfigDict(extra="forbid")

    live_inference_ready: bool
    healthy_free_pools: int = Field(ge=0)
    cost_mode: str = "$0 free tier"
    keys_exposed: bool = False


class PoolCompletionResult(BaseModel):
    """Sanitized result returned by server-side free-tier inference execution."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    provider_used: str | None = None
    model_used: str | None = None
    content: str = ""
    cost_usd: float = 0.0
    error: str | None = None


class FreeLLMPool:
    """Server-side free API key pool supporting multi-key rotation and 429 cooldowns."""

    def __init__(self, *, cooldown_seconds: float = 60.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._slots: list[PoolSlot] = self._load_slots_from_env()
        self._cursor = 0

    def _load_slots_from_env(self) -> list[PoolSlot]:
        slots: list[PoolSlot] = []
        for entry in FREE_PORTAL_CATALOG:
            raw_val = os.environ.get(entry["env_var"], "").strip()
            if not raw_val:
                continue
            for token in raw_val.split(","):
                key = token.strip()
                if key:
                    slots.append(
                        PoolSlot(
                            provider=entry["provider"],
                            env_var=entry["env_var"],
                            base_url=entry["base_url"],
                            model=entry["default_model"],
                            api_key=key,
                        )
                    )
        ollama_base = os.environ.get("OLLAMA_API_BASE", "").strip()
        if ollama_base:
            slots.append(
                PoolSlot(
                    provider="ollama",
                    env_var="OLLAMA_API_BASE",
                    base_url=ollama_base.rstrip("/") + "/v1",
                    model=os.environ.get("OLLAMA_MODEL", "qwen3:4b"),
                    api_key="ollama-local",
                )
            )
        return slots

    def reload(self) -> None:
        """Reload available server-side API slots from current environment variables."""
        self._slots = self._load_slots_from_env()
        self._cursor = 0

    def active_slot_count(self, *, now: float | None = None) -> int:
        """Return count of uncooled slots available right now."""
        ts = time.monotonic() if now is None else now
        return sum(1 for s in self._slots if s.cooldown_until <= ts)

    def safe_portal_status(self) -> SafePortalLLMStatus:
        """Return safe status metadata without revealing keys, URLs, or internal vendors."""
        ready_count = self.active_slot_count()
        return SafePortalLLMStatus(
            live_inference_ready=ready_count > 0,
            healthy_free_pools=ready_count,
            cost_mode="$0 free tier",
            keys_exposed=False,
        )

    def _next_ready_slot(self, now: float) -> PoolSlot | None:
        if not self._slots:
            return None
        total = len(self._slots)
        for offset in range(total):
            idx = (self._cursor + offset) % total
            slot = self._slots[idx]
            if slot.cooldown_until <= now:
                self._cursor = (idx + 1) % total
                return slot
        return None

    def _raw_secrets(self) -> tuple[str, ...]:
        return tuple(slot.api_key for slot in self._slots)

    def complete_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 320,
        timeout_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> PoolCompletionResult:
        """Execute a prompt against configured free server pools with automatic 429 failover."""
        secrets = self._raw_secrets()
        tried = 0
        max_attempts = max(len(self._slots), 1)
        last_error: str | None = None

        while tried < max_attempts:
            now = time.monotonic()
            slot = self._next_ready_slot(now)
            if slot is None:
                break
            tried += 1
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if slot.api_key and slot.provider != "ollama":
                headers["Authorization"] = f"Bearer {slot.api_key}"

            payload: dict[str, Any] = {
                "model": slot.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }

            try:
                with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
                    resp = client.post(
                        f"{slot.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                if resp.status_code in {401, 403, 429} or resp.status_code >= 500:
                    slot.cooldown_until = time.monotonic() + self.cooldown_seconds
                    last_error = f"HTTP {resp.status_code} on pool slot"
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                return PoolCompletionResult(
                    ok=True,
                    provider_used=slot.provider,
                    model_used=slot.model,
                    content=redact_secrets(text, secrets),
                    cost_usd=0.0,
                )
            except Exception as exc:  # noqa: BLE001
                slot.cooldown_until = time.monotonic() + min(self.cooldown_seconds, 15.0)
                last_error = redact_secrets(str(exc), secrets)

        return PoolCompletionResult(
            ok=False,
            content="",
            cost_usd=0.0,
            error=redact_secrets(last_error or "No live server-side free API keys configured.", secrets),
        )
