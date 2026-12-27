# Hot Operational Topics

- **ConfidenceGate Threshold:** Agents pause and ask clarifying questions when `confidence < 0.80` or blast radius is `high`.
- **Silent Pass Filtering:** Tier 0 drops repetitive or `< 0.25` similarity events in `< 5 ms` before burning model tokens.
- **Multi-Key LiteLLM Failover:** Rotates `antigravity-fast` and `antigravity-architect` across providers with `cooldown_time: 60`.
- **v1.0-rc1 Release (2026-12-27):** Local-first OpenAI serving (`/v1/chat/completions`), `LocalServerGuard` loopback + bearer enforcement (+ one-time `/admin?token=` HttpOnly cookie browser sign-in), Agent Console clickable citations and responsive polish, non-root `Dockerfile` (LICENSE + THIRD_PARTY_NOTICES + optional OTel SDK) + `docker-compose.yml` profiles (`local-llm`, `observability`), env-wired OTLP/HTTP span export (`VAYUOS_OTEL_SDK_EXPORT=1`), six-gate CI, README verified-vs-optional and ecosystem matrix. Gates: `198 passed`, `ruff 0`, `mypy 0 (81 files)`, `tsc 0`, `node 3/3`, golden `25/25`.
