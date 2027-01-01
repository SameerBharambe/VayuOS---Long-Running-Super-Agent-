"""Server-side free developer API key pool with 429 cooldown rotation and zero client exposure."""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field

from runtime.token_saver import compress_tool_output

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
        "provider": "sambanova",
        "portal_name": "SambaNova Cloud",
        "portal_url": "https://cloud.sambanova.ai",
        "env_var": "SAMBANOVA_API_KEY",
        "base_url": "https://api.sambanova.ai/v1",
        "default_model": "Meta-Llama-3.3-70B-Instruct",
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
        "provider": "github_models",
        "portal_name": "GitHub Models",
        "portal_url": "https://github.com/marketplace/models",
        "env_var": "GITHUB_MODELS_TOKEN",
        "base_url": "https://models.inference.ai.azure.com",
        "default_model": "gpt-4o-mini",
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
        "provider": "huggingface",
        "portal_name": "Hugging Face Inference Router",
        "portal_url": "https://huggingface.co/settings/tokens",
        "env_var": "HF_TOKEN",
        "base_url": "https://router.huggingface.co/v1",
        "default_model": "Qwen/Qwen2.5-72B-Instruct",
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
    {
        "provider": "cohere",
        "portal_name": "Cohere Developer",
        "portal_url": "https://dashboard.cohere.com/api-keys",
        "env_var": "COHERE_API_KEY",
        "base_url": "https://api.cohere.com/compatibility/v1",
        "default_model": "command-a-03-2025",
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


_DURATION_PART_RE: Final[re.Pattern[str]] = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)\b", re.IGNORECASE
)
_WORD_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9_]{2,}")


def _parse_duration_seconds(raw: str) -> float | None:
    """Parse HTTP Retry-After or OpenAI/Groq reset durations (e.g. '12s', '1m30s', '450ms')."""
    text = raw.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = _DURATION_PART_RE.findall(text)
    if not parts:
        return None
    total = 0.0
    for amount, unit in parts:
        val = float(amount)
        u = unit.lower()
        if u == "ms":
            total += val / 1000.0
        elif u == "s":
            total += val
        elif u == "m":
            total += val * 60.0
        elif u == "h":
            total += val * 3600.0
    return total if total > 0.0 else None


def inspect_rate_limit_headers(
    headers: Mapping[str, str],
    *,
    default_cooldown: float = 60.0,
    min_remaining_tokens: int = 256,
) -> tuple[bool, float]:
    """Return `(should_cooldown, cooldown_seconds)` from standard LLM rate-limit headers."""
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    parsed_durations = [
        d
        for key in (
            "retry-after",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
        )
        if (d := _parse_duration_seconds(lowered.get(key, ""))) is not None
    ]
    cooldown = (
        max(1.0, min(300.0, max(parsed_durations)))
        if parsed_durations
        else default_cooldown
    )

    rem_req_raw = lowered.get("x-ratelimit-remaining-requests", "")
    rem_tok_raw = lowered.get("x-ratelimit-remaining-tokens", "")
    exhausted = False
    if rem_req_raw:
        try:
            if int(float(rem_req_raw)) <= 0:
                exhausted = True
        except ValueError:
            pass
    if rem_tok_raw:
        try:
            if int(float(rem_tok_raw)) < min_remaining_tokens:
                exhausted = True
        except ValueError:
            pass
    return exhausted, cooldown


def _normalize_cache_tokens(text: str) -> frozenset[str]:
    return frozenset(_WORD_TOKEN_RE.findall(text.lower()))


@dataclass(slots=True)
class _CacheEntry:
    """Cached sanitized response for exact or high-similarity prompt reuse."""

    exact_key: str
    sys_hash: str
    tokens: frozenset[str]
    content: str
    provider_used: str
    model_used: str
    estimated_tokens_saved: int
    expires_at: float


class QuotaPreservingCache:
    """Thread-safe exact + high-overlap semantic response cache saving RPD/TPM quota."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        similarity_threshold: float = 0.88,
        max_entries: int = 256,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0

    @staticmethod
    def _exact_key(system_prompt: str, user_prompt: str) -> tuple[str, str]:
        sys_norm = " ".join(system_prompt.split())
        usr_norm = " ".join(user_prompt.split())
        sys_hash = hashlib.sha256(sys_norm.encode()).hexdigest()
        full_hash = hashlib.sha256(f"{sys_hash}:{usr_norm}".encode()).hexdigest()
        return full_hash, sys_hash

    def lookup(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        now: float | None = None,
    ) -> _CacheEntry | None:
        if self.ttl_seconds <= 0.0:
            return None
        ts = time.monotonic() if now is None else now
        exact_key, sys_hash = self._exact_key(system_prompt, user_prompt)
        query_tokens = _normalize_cache_tokens(user_prompt)

        with self._lock:
            expired = [k for k, v in self._entries.items() if v.expires_at <= ts]
            for k in expired:
                del self._entries[k]

            exact = self._entries.get(exact_key)
            if exact is not None:
                self._entries.move_to_end(exact_key)
                self.hits += 1
                return exact

            if len(query_tokens) < 4:
                return None

            best_entry: _CacheEntry | None = None
            best_score = 0.0
            for entry in reversed(self._entries.values()):
                if entry.sys_hash != sys_hash or len(entry.tokens) < 4:
                    continue
                union = len(query_tokens | entry.tokens)
                if union == 0:
                    continue
                score = len(query_tokens & entry.tokens) / union
                if score >= self.similarity_threshold and score > best_score:
                    best_score = score
                    best_entry = entry

            if best_entry is not None:
                self._entries.move_to_end(best_entry.exact_key)
                self.hits += 1
            return best_entry

    def store(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        content: str,
        provider_used: str,
        model_used: str,
        now: float | None = None,
    ) -> None:
        if self.ttl_seconds <= 0.0 or not content.strip():
            return
        if redact_secrets(user_prompt) != user_prompt or redact_secrets(content) != content:
            return
        ts = time.monotonic() if now is None else now
        exact_key, sys_hash = self._exact_key(system_prompt, user_prompt)
        est_tokens = max(1, (len(system_prompt) + len(user_prompt) + len(content)) // 4)
        entry = _CacheEntry(
            exact_key=exact_key,
            sys_hash=sys_hash,
            tokens=_normalize_cache_tokens(user_prompt),
            content=content,
            provider_used=provider_used,
            model_used=model_used,
            estimated_tokens_saved=est_tokens,
            expires_at=ts + self.ttl_seconds,
        )
        with self._lock:
            self._entries[exact_key] = entry
            self._entries.move_to_end(exact_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)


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
    cached_responses_served: int = Field(default=0, ge=0)


class PoolCompletionResult(BaseModel):
    """Sanitized result returned by server-side free-tier inference execution."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    provider_used: str | None = None
    model_used: str | None = None
    content: str = ""
    cost_usd: float = 0.0
    error: str | None = None
    cached: bool = False
    tokens_saved: int = Field(default=0, ge=0)
    proactive_cooldown_triggered: bool = False


class FreeLLMPool:
    """Server-side free API key pool supporting multi-key rotation, header backoff, and response caching."""

    def __init__(
        self,
        *,
        cooldown_seconds: float = 60.0,
        cache_ttl_seconds: float = 300.0,
        cache_similarity_threshold: float = 0.88,
    ) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._slots: list[PoolSlot] = self._load_slots_from_env()
        self._cursor = 0
        self._cache = QuotaPreservingCache(
            ttl_seconds=cache_ttl_seconds,
            similarity_threshold=cache_similarity_threshold,
        )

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
        cf_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if cf_token and cf_account:
            for key in (t.strip() for t in cf_token.split(",") if t.strip()):
                slots.append(
                    PoolSlot(
                        provider="cloudflare",
                        env_var="CLOUDFLARE_API_TOKEN",
                        base_url=f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/v1",
                        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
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
            cached_responses_served=self._cache.hits,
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
        use_cache: bool = True,
        compress_large_prompt: bool = True,
    ) -> PoolCompletionResult:
        """Execute a prompt against free server pools with cache reuse, compression, and header backoff."""
        if use_cache:
            cached_entry = self._cache.lookup(system_prompt, user_prompt)
            if cached_entry is not None:
                return PoolCompletionResult(
                    ok=True,
                    provider_used=cached_entry.provider_used,
                    model_used=cached_entry.model_used,
                    content=cached_entry.content,
                    cost_usd=0.0,
                    cached=True,
                    tokens_saved=cached_entry.estimated_tokens_saved,
                )

        effective_prompt = user_prompt
        tokens_saved = 0
        if compress_large_prompt and len(user_prompt) > 4000:
            compressed_prompt, stats = compress_tool_output(user_prompt, max_chars=4000)
            if stats.compressed_chars < stats.original_chars:
                effective_prompt = compressed_prompt
                tokens_saved = max(0, (stats.original_chars - stats.compressed_chars) // 4)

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
                    {"role": "user", "content": effective_prompt},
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
                exhausted, header_cooldown = inspect_rate_limit_headers(
                    resp.headers,
                    default_cooldown=self.cooldown_seconds,
                    min_remaining_tokens=max(128, max_tokens),
                )
                if resp.status_code in {401, 403, 429} or resp.status_code >= 500:
                    wait_seconds = (
                        header_cooldown
                        if resp.status_code == 429
                        else self.cooldown_seconds
                    )
                    slot.cooldown_until = time.monotonic() + wait_seconds
                    last_error = f"HTTP {resp.status_code} on pool slot"
                    continue
                resp.raise_for_status()
                proactive_parked = False
                if exhausted:
                    slot.cooldown_until = time.monotonic() + header_cooldown
                    proactive_parked = True
                data = resp.json()
                text = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                cleaned = redact_secrets(text, secrets)
                if use_cache:
                    self._cache.store(
                        system_prompt,
                        user_prompt,
                        content=cleaned,
                        provider_used=slot.provider,
                        model_used=slot.model,
                    )
                return PoolCompletionResult(
                    ok=True,
                    provider_used=slot.provider,
                    model_used=slot.model,
                    content=cleaned,
                    cost_usd=0.0,
                    cached=False,
                    tokens_saved=tokens_saved,
                    proactive_cooldown_triggered=proactive_parked,
                )
            except Exception as exc:  # noqa: BLE001
                slot.cooldown_until = time.monotonic() + min(self.cooldown_seconds, 15.0)
                last_error = redact_secrets(str(exc), secrets)

        return PoolCompletionResult(
            ok=False,
            content="",
            cost_usd=0.0,
            error=redact_secrets(
                last_error or "No live server-side free API keys configured.", secrets
            ),
        )
