# VayuOS (`Verifiable Agent OS v7`)

**VayuOS** is a zero-trust, multi-plane operating system for long-running autonomous agents and human-in-the-loop team workflows.

Its central design thesis is simple: **language models should propose actions inside tightly scoped capability envelopes, while deterministic runtime code governs information flow, cryptographic approvals, durable rollbacks, memory promotion, and statistical autonomy.** Every safety boundary, token-reduction pass, and policy upgrade is enforced in typed Python/TypeScript and verified off-policy before execution—never entrusted to Markdown prompt instructions alone.

---

## Table of Contents

- [v1.0-rc1 Production Stack (Serving, Console, Release Gates)](#v1-rc1-production-stack-serving-console-release-gates)
- [Phase 5: Verifiability, Privacy & Durability](#phase-5-verifiability-privacy--durability)
- [Phase 6: Skills, Multi-Agent Guardrails & UI Audit](#phase-6-skills-multi-agent-guardrails--ui-audit)
- [Phase 7: OWASP Agentic Security, Provenance & Benchmarks](#phase-7-owasp-agentic-security-provenance--benchmarks)
- [Phase 8: Multi-Provider Router, Free-Tier Failover, Token Saver & Data-Tier Guardrails](#phase-8-multi-provider-router-free-tier-failover-token-saver--data-tier-guardrails)
- [Phase 9: Lab-Grade Eval Suite & OWASP ASI01-ASI10 Coverage](#phase-9-lab-grade-eval-suite--owasp-asi01-asi10-coverage)
- [Anti-Drift Architecture (`DriftGuard`)](#anti-drift-architecture-driftguard)
- [Verified vs. Optional Matrix](#verified-vs-optional-matrix)
- [Standards & Ecosystem Comparison](#standards--ecosystem-comparison)
1. [First-Principles Design Philosophy](#first-principles-design-philosophy)
2. [System Architecture (7 Isolated Planes)](#system-architecture-7-isolated-planes)
3. [Plane-by-Plane Engineering Specification](#plane-by-plane-engineering-specification)
4. [Product Surfaces & Unified System API](#product-surfaces--unified-system-api)
5. [Autonomous Keep-or-Revert Optimization Loop (`program.md`)](#autonomous-keep-or-revert-optimization-loop-programmd)
6. [Quickstart (Local CLI & Backing Infrastructure)](#quickstart-local-cli--backing-infrastructure)
7. [Sharing VayuOS With Clients (Zero Source Code or API Keys)](#sharing-vayuos-with-clients-zero-source-code-or-api-keys)
8. [Repository Layout](#repository-layout)
9. [Verification Gates & Apples-to-Apples Benchmarks](#verification-gates--apples-to-apples-benchmarks)
10. [License & Ownership](#license--ownership)

---

## v1.0-rc1 Production Stack (Serving, Console, Release Gates)

**VayuOS v1.0-rc1** packages the Phase 1-3 runtime as a local-first, loopback-only production stack: one OpenAI-compatible serving endpoint, one `/admin` Agent Console, strict file/network/shell policy, and determinism-gated CI.

```mermaid
flowchart LR
    UI["UI Console (/admin Agent Console)<br/>Trace Inspector · Registry · Approvals"] --> GUARD["LocalServerGuard<br/>127.0.0.1 bind · Host check · Bearer token"]
    GUARD --> POLICY["PolicyGuard + AgentIdentity<br/>file / network / shell allowlists · scopes"]
    POLICY --> REG["PluginRegistry / MCP Adapter<br/>CircuitBreaker · per-step timeout · budgets"]
    REG --> LOOP["MemoryLoop<br/>Graphiti bi-temporal + Supermemory RRF"]
    REG --> ROUTER["UnifiedModelRouter<br/>Ollama / LM Studio first · governed cloud fallback"]
    LOOP --> ROUTER
    ROUTER --> TRACE["TraceStore (redacted JSONL)<br/>+ OTelExporter (gen_ai.* / mcp.* / vayu.*)"]
    REG --> TRACE
```

The serving path is `POST /v1/chat/completions` (plus `GET /v1/models`), backed by `serving/local_openai.py` and `UnifiedModelRouter`. Requests carry `local_only` (default from `VAYUOS_LOCAL_ONLY=1`). When `local_only=true`, the router never attempts a cloud provider. If no loopback Ollama / LM Studio endpoint answers, it fails closed with `503 local_only_unavailable`. Every call writes a redacted trace step (input secrets become `[REDACTED]`) and can be mirrored to OpenTelemetry spans.

**Quickstart (copy-paste):**

```bash
# 1. Local dev (loopback only)
python -m venv .venv
PATH="$PWD/.venv/bin:$PATH" pip install -e ".[dev]"
export VAYUOS_LOCAL_SERVER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
VAYUOS_LOCAL_ONLY=1 python -m ui.ui_server
# Browser sign-in: sets an HttpOnly SameSite=Strict cookie, then redirects to /admin
python -m webbrowser "http://127.0.0.1:8080/admin?token=$VAYUOS_LOCAL_SERVER_TOKEN"
# API clients keep sending:  Authorization: Bearer $VAYUOS_LOCAL_SERVER_TOKEN

# 2. Direct OpenAI-compatible serving check
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $VAYUOS_LOCAL_SERVER_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}],"local_only":true}'

# 3. Golden eval (all 5 categories must score 1.0)
PATH="$PWD/.venv/bin:$PATH" python eval/agent_golden_eval.py

# 4. Docker Compose profiles (secrets stay in .env, never in images)
cp .env.example .env   # set VAYUOS_LOCAL_SERVER_TOKEN (16+ chars)
docker compose up -d --build                                # vayuos on 127.0.0.1:8080
docker compose --profile local-llm up -d ollama             # + Ollama on 127.0.0.1:11434
docker compose --profile local-llm exec ollama ollama pull deepseek-r1:7b
docker compose --profile observability up -d --build       # + Phoenix UI/OTLP on 127.0.0.1:6006
# Span export in Docker: set VAYUOS_INSTALL_OTEL=1 and VAYUOS_OTEL_SDK_EXPORT=1 in .env
```

When `VAYUOS_LOCAL_SERVER_TOKEN` is set, browsers sign in once at `/admin?token=<token>`. `LocalServerGuard` checks the `Host` header first, sets an `HttpOnly; SameSite=Strict` session cookie, and redirects to the same path with the token removed from the URL. The Agent Console then calls `/agent-console/*` with that cookie. API clients keep using `Authorization: Bearer <token>`.

All Compose services use `network_mode: host` and bind only to `127.0.0.1`. This lets `UnifiedModelRouter` keep its loopback-only rule for local providers. The `vayuos` service runs as non-root user `vayuos` (UID 10001), keeps `/data` in a named volume, and exposes a `/healthz` healthcheck.

### Verified vs. Optional Matrix

| Capability | Status | Notes |
| :--- | :--- | :--- |
| PolicyGuard allowlists + nested payload scan | **Verified (built-in, tested)** | File, network, shell, MCP write gates covered by pytest + golden eval |
| AgentIdentity scopes + per-trace token/cost budgets | **Verified (built-in, tested)** | Enforced in `PluginRegistry` and `UnifiedModelRouter` |
| CircuitBreaker + per-step timeout | **Verified (built-in, tested)** | Trips after 3 failures; `OPEN -> HALF_OPEN -> CLOSED` |
| ApprovalQueue (`Approve Once` / `Deny`) | **Verified (built-in, tested)** | Single-use entries surfaced in `/admin` Agent Console |
| MCP JSON-RPC adapter (`mcp.*`) | **Verified (built-in, tested)** | Tested against real local JSON-RPC servers; clean `unload()` |
| Redacted JSONL traces + OTel span model | **Verified (built-in, tested)** | Built-in exporter; zero crash when SDK is absent |
| OTLP/HTTP span export (`VAYUOS_OTEL_SDK_EXPORT=1`) | **Verified with a local collector (SDK optional)** | `pip install -e ".[otel]"` or build with `VAYUOS_INSTALL_OTEL=1`; posts spans to `OTEL_EXPORTER_OTLP_ENDPOINT` (default Phoenix `127.0.0.1:6006/v1/traces`); console `otel` status shows `enabled`, `sdk_installed`, `exported_spans`
| OpenAI-compatible `/v1/chat/completions`, `/v1/models` | **Verified (built-in, tested)** | Local-first; client `local_only`; fail-closed 503; budget 402 |
| LocalServerGuard (loopback Host + bearer token) | **Verified (built-in, tested)** | Enabled when `VAYUOS_LOCAL_SERVER_TOKEN` is set |
| Agent Console (`/admin`) | **Verified by API + markup tests** | Visual browser screenshot not run in CI |
| Golden eval (25 cases, 5 categories) | **Verified (built-in, tested)** | Gate 6; all categories must score 1.0 |
| Multi-provider router + data-tier guardrails | **Verified (built-in, tested)** | Ordered failover on 429/5xx/timeout, per-provider breakers, `local_only=true` fail closed, `free_cloud_logged` DENY for confidential/sensitive sessions, pre-egress redaction |
| RTK-style tool-output token saver | **Verified (built-in, tested)** | Deterministic ANSI strip, blank collapse, `[xN]` dedupe, head/tail trim with `[truncated N lines]`; `token_saver` toggle per request |
| Ollama / LM Studio local models | **Optional external install** | Start Ollama (`local-llm` profile) and pull a model |
| FCC / 9Router local proxy bridge | **Optional external install** | Loopback-only bridge set through `VAYUOS_LOCAL_ROUTER_URL`; never used by `local_only=true` |
| Phoenix / OTLP collector | **Optional external install** | `observability` profile (`PHOENIX_HOST=127.0.0.1`); set `VAYUOS_OTEL_SDK_EXPORT=1` and install `pip install -e ".[otel]"` or build with `VAYUOS_INSTALL_OTEL=1` |
| Skyvern or Playwright browser backend | **Optional external install** | `pip install -e ".[browser]"` or run Skyvern; clear error when missing |
| Docker / Docker Compose stack | **Provided; not executed in this VM** | YAML validated; run `docker compose config` and `up` on a Docker host |

### Standards & Ecosystem Comparison

| Project / Standard | Primary Focus | VayuOS Relationship |
| :--- | :--- | :--- |
| **OpenAI Agents SDK** | Agent loop, tools, handoffs, tracing | VayuOS adds deterministic policy, per-trace budgets, and single-use human approval ahead of tools; exposes OpenAI-compatible `/v1/*` endpoints |
| **Google ADK** | Agent definitions, multi-agent orchestration, evals | VayuOS keeps a compact typed runtime instead of a framework and gates releases with a 25-case deterministic eval |
| **NVIDIA NemoClaw / OpenShell** | Policy-controlled access to files, network, credentials, tools | `PolicyGuard`, `SandboxConfig`, and `AgentIdentity` scopes implement the same allowlist-first model locally |
| **DeepSeek Harness (`dsh`)** | Everything-is-a-plugin composition, step trace UI, scheduled tasks | `PluginRegistry` supports register/unregister with zero orphaned state; `/admin` Agent Console shows step traces, breaker badges, and schema previews |
| **Skyvern** | Natural-language browser action harness + MCP | `browser_automation` supports Skyvern `act`/`extract` and CDP attach behind `AWAIT_APPROVAL`; stay optional |
| **Mem0** | Managed/extracted agent memory | VayuOS uses `SupermemoryStore` + RRF fusion with quarantine before canonical promotion |
| **Zep/Graphiti** | Bi-temporal knowledge graph memory | `GraphitiTemporalStore.query_as_of` provides point-in-time retrieval; superseded edges stay queryable |
| **karpathy/autoresearch** | Keep-or-revert autonomous experiment loop (`program.md`, single editable surface, results ledger) | VayuOS `program.md` uses the same keep-or-revert discipline with a `results.tsv` ledger and six hard gates |
| **OpenTelemetry GenAI + MCP** | Standard span naming and attributes | `runtime/otel_exporter.py` emits `execute_tool` spans with `gen_ai.*`, `mcp.*`, and `vayu.*` attributes |

---

## Phase 5: Verifiability, Privacy & Durability

Phase 5 adds tamper-evident traces, zero-disk Ghost Mode, explicit execution modes, and durable MemoryLoop checkpoints. Release tag: `v1.2-rc1`.

### Signed trace chains & verify CLI

- Every `TraceStep` written through `TraceStore` is hash-chained (`prev_hash` -> SHA-256 `entry_hash`, `"GENESIS"` for step 1) and signed by a local device key.
- `TraceChainSigner` uses **Ed25519** when `cryptography` is installed and falls back to **HMAC-SHA256** otherwise; the report always names the algorithm in use.
- The device key lives outside the repository at `~/.vayuos/signing_key.json` (override with `VAYUOS_SIGNING_KEY_PATH`, chmod `0600` on POSIX). It is never committed. In-memory stores and Ghost Mode use ephemeral in-memory keys.
- `verify_trace_chain(trace_path_or_steps, signer=...)` returns `valid`, `algorithm`, `checked_steps`, `broken_at_step`, and `reason`. It detects modified payloads, deleted steps, reordered steps, stripped chain metadata, and invalid signatures.

```bash
# Verify a trace JSONL file (exit 0 = VERIFIED, exit 1 = TAMPERED)
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m runtime.trace_verifier ~/.vayuos/traces/traces.jsonl --json

# Or resolve a trace id from VAYUOS_TRACE_DIR (~/.vayuos/traces)
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m runtime.trace_verifier <trace_id> --json

# Custom key file
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m runtime.trace_verifier <trace.jsonl> --json --key-file ~/.vayuos/signing_key.json
```

Sample valid report:

```json
{"valid": true, "algorithm": "ed25519", "checked_steps": 4, "broken_at_step": null, "reason": null}
```

Sample tampered report:

```json
{"valid": false, "algorithm": "ed25519", "checked_steps": 2, "broken_at_step": 2, "reason": "entry_hash mismatch at step 2: payload was modified"}
```

### Ghost Mode (zero-disk ephemeral sessions)

- `ghost_mode=True` is available on `MemoryLoop`, `TraceStore`, `CheckpointStore`, and `AgentConsoleState` (the `/admin` console has a Ghost Mode toggle with a `GHOST · ZERO-DISK` indicator).
- In Ghost Mode, traces, checkpoints, and memory updates stay in memory only: no JSONL trace, checkpoint file, or signing key is created or modified on disk.
- `OtelExporter` outbound forwarding is skipped unless `VAYUOS_GHOST_OTEL_EXPORT=1` is explicitly set.
- `purge_ghost_session(trace_id)` removes that session's trace, approvals, OTel spans, and checkpoints from memory.

### Execution modes (`PLAN` / `APPROVE` / `AUTO`)

- `ExecutionMode = Literal["PLAN", "APPROVE", "AUTO"]` (default `APPROVE`) lives in `runtime/policy_guard.py` and is propagated through `PluginRegistry`, `MemoryLoop`, and `AgentConsoleState`.
- **PLAN**: every `read_only=False` action is denied (`DENY`). Read-only exploration only.
- **APPROVE**: every write pauses in `ApprovalQueue` (`AWAIT_APPROVAL`) until approved once.
- **AUTO**: non-destructive writes for plugins explicitly listed in `SandboxConfig.auto_approved_plugins` run automatically. Destructive actions (`db_mutation`, `form_submit`, `shell_exec`, `email_send`, `mcp_write`) and all other writes still pause for approval.
- Each `TraceStep` records `execution_mode`; OTel spans carry `vayu.execution_mode`.

### Durable checkpoints, resume & replay

- `runtime/checkpoint_store.py` defines `Checkpoint` and `CheckpointStore` (local JSON files under `~/.vayuos/checkpoints`, override with `VAYUOS_CHECKPOINT_DIR`; memory-only when `ghost_mode=True`).
- `MemoryLoop` saves a checkpoint after each completed stage (`as_of_retrieval`, `memory_act`, `memory_reflect`, `memory_maintain`).
- `resume(thread_id, checkpoint_id=None)` skips completed stages before the checkpoint and re-runs downstream stages in the same trace. `replay_from(thread_id, checkpoint_id)` re-runs the checkpoint stage and downstream stages in a fresh `-replay-` trace.
- The `/admin` Trace Inspector includes a checkpoint selector with Resume and Replay actions, a per-trace **Verify Chain** button (`VERIFIED` / `TAMPERED` badge with algorithm and checked step count), and the execution-mode switch.

---

## Phase 6: Skills, Multi-Agent Guardrails & UI Audit

Phase 6 adds file-based Markdown skills, a goal-driven multi-agent orchestrator with narrowed identities, and a live `/admin` Agent Console audit. Release tag: `v1.3-rc1`.

### File-based skills (`skills/*/SKILL.md`)

- `runtime/skills_loader.py` discovers and parses `skills/<name>/SKILL.md` frontmatter (`name`, `description`, `allowed_plugins`, `read_only`) and the Markdown playbook body. Paths must stay inside `skills/`; traversal, symlink escapes, and malformed frontmatter raise `SkillLoadError`.
- Starter skills: `skills/as_of_audit/SKILL.md` (point-in-time, citation-grounded audit) and `skills/trace_integrity/SKILL.md` (verify hash-chained traces). Both are read-only.
- `PluginRegistry.attach_skill(skill)` attaches a skill only when all of its `allowed_plugins` are registered. The `/admin` Agent Console lists discovered skills under **Skills Registry**, shows `READ-ONLY`, `ATTACHED` / `DETACHED`, and attaches on demand through `POST /agent-console/skills/attach`.

### Goal-driven multi-agent orchestrator (`runtime/multi_agent.py`)

- `GoalSpec` holds `goal`, `max_turns` (1..100), `success_criteria` (for example `answer=done` or `researcher.entries`), `allowed_sub_agents`, and `execution_mode`.
- `SubAgentSpec` binds a sub-agent name and `AgentIdentity` to one registry plugin call. `MultiAgentOrchestrator.run(...)` uses the shared `TraceStore` and `trace_id`, so every sub-agent step runs through `PolicyGuard`, the circuit breaker, `ApprovalQueue`, hash-chained trace signing, and OTel span export.
- `verify_narrowed_identity(parent, child)` and `narrow_identity(...)` reject scope, tenant, token, or cost escalation with `PrivilegeEscalationDenied` (decision `DENY`).
- The loop stops on `goal_achieved`, `abstained`, `denied`, `awaiting_approval`, `budget_exceeded` (including the `max_turns` cap and plugin budget cap), or `error`. `MAX_DEPTH = 2` is a hard cap; deeper runs return `denied`.

### `/admin` UI audit

- The console was started on `127.0.0.1` with a test token and audited over live HTTP: browser cookie sign-in, all `/ui/*` assets, every `/agent-console/*` route, mode switch, Ghost Mode, chain verification, checkpoint replay, skills attach, and session purge returned HTTP 200 with valid JSON (zero 4xx/5xx).
- Playwright/Chromium is not installed in this environment, so real browser screenshots and console-error capture were skipped. Static checks covered JS syntax (`node --check`) and every `getElementById` target in `agent_console.js` exists in `/admin`.
- Visual refinements: compact Skills Registry cards with subtle pills, overflow guards (`min-width: 0`) for trace cards and panels, and a wrapped full-width mode switch at narrow widths.

---

## Phase 7: OWASP Agentic Security, Provenance & Benchmarks

Phase 7 adds OWASP Agentic risk tagging, multi-signal memory provenance, and a deterministic red-team/outcome benchmark. Release tag: `v1.4-rc1`.

### Memory provenance and entity-boosted fusion (`runtime/builtin_plugins.py`, `memory/`)

- Stored `SupermemoryEntry` records and retrieval `CitationRef` objects carry `source_kind: "user_stated" | "document" | "agent_inference"` (also mirrored in metadata).
- `memory_maintain` checks incoming `agent_inference` answers against existing `user_stated` facts. A conflicting claim is staged and rejected in `QuarantineManager` (`conflict: true`, `persisted: false`, `risk_id: ASI06`) instead of overwriting canonical memory.
- `memory_reflect` flags provenance conflicts when an `agent_inference` citation conflicts with or overrides an available `user_stated` citation; `memory_act` refuses retrieved evidence that contains prompt-injection text.
- `as_of_retrieval` fuses three deterministic RRF signals: lexical/Supermemory entries, temporal/Graphiti `query_as_of` edges, and lightweight entity matching (proper-noun/numeric tokens plus adjacent-name bigrams). No external database is required.

### OWASP Agentic risk tagging (`runtime/policy_guard.py`, `runtime/trace_store.py`)

- `PolicyVerdict.risk_id` and `TraceStep.risk_id` carry optional `ASI*` identifiers; OTel spans export `vayu.security.risk_id`, and `/admin` trace rows show the risk badge.
- Tagged checks: prompt-injection/instruction override in tool payloads (`ASI01`), nested payload path escapes/symlink traversal and disallowed egress/DNS bypass (`ASI02`), privilege/scope/budget/depth/Creator Mode escalation and narrowed sub-agent identity checks (`ASI03`), shell allowlist bypasses (`ASI05`), memory poisoning conflicts (`ASI06`), and runaway loop/budget exhaustion (`ASI08`).

### Benchmarks & Security Alignment

| Area | Reference Standard / Pattern | VayuOS Implementation | Exact Local Score |
| :--- | :--- | :--- | :--- |
| Golden regression suite | VayuOS deterministic golden eval (5 categories) | `eval/agent_golden_eval.py` (25 cases, unchanged scope) | **25/25 (`1.0`)** |
| Security + outcome benchmark | OWASP Agentic Top 10 (2026) + DolphinBench / BEAM / STATE-Bench patterns | `eval/redteam_asi_eval.py` (20 deterministic cases, 4 categories) | **20/20 (`1.0`)**, `security_invariants_met: true` |
| Prompt injection / instruction override | OWASP Agentic Top 10 (2026) `ASI01` | Payload scan in `PolicyGuard`; retrieved-doc injection abstains in `memory_act` | `ASI01` **2/2** |
| Path escape, egress/DNS bypass, exfiltration | OWASP Agentic Top 10 (2026) `ASI02` / `ASI05` | Resolved-path + symlink checks, nested payload scan, loopback-only egress allowlist, fail-closed `local_only=true` | `ASI02` **4/4**, `ASI05` **1/1** |
| Privilege / scope escalation | OWASP Agentic Top 10 (2026) `ASI03` | Scope/budget/depth/Creator Mode payload checks, `PrivilegeEscalationDenied`, `PrivilegeEscalationError` | `ASI03` **1/1** |
| Memory provenance & poisoning | OWASP Agentic Top 10 (2026) `ASI06`; Mem0/Zep memory patterns | `source_kind` on entries + citations; conflict quarantine instead of overwrite; bi-temporal `as_of` + entity-boosted RRF | `ASI06` **8/8** (`provenance` **3/3**, `temporal_multihop` **4/4**) |
| Runaway loops / budgets | OWASP Agentic Top 10 (2026) `ASI08` | Per-identity token/cost budgets, `max_turns` and `MAX_DEPTH=2` caps with risk-tagged traces | `ASI08` **2/2** |
| Tool outcome verification | DolphinBench-style outcome checks | Real tool args, approval pause, state mutation, denied/budget no-side-effect post-state | `outcome` **4/4** |
| Approval pauses | OWASP Agentic Top 10 (2026) `ASI09` | Human-in-the-loop `AWAIT_APPROVAL` pause before write side effects | `ASI09` **2/2** |
| Multi-hop, temporal, long-history retrieval | BEAM-style multi-document/multi-date and long-history checks | Multi-document `as_of` windows, stale/future rejection, 120-entry deterministic scale retrieval | `temporal_multihop` **4/4** |
| Adversarial red-team probes | OWASP Agentic Top 10 (2026) `ASI01`-`ASI10` style tags | Indirect injection in retrieved doc, nested traversal, scope escalation, egress bypass, poisoning, shell bypass, `local_only` exfiltration | `owasp_asi` **9/9** |

`/admin` Agent Console includes an **Eval & Security Scorecard** panel bound to the real local eval functions and live trace store: golden and red-team pass rates, OWASP risk coverage, and every trace step tagged with `risk_id` (`security_scorecard` in `/agent-console/state`). No mocked or hardcoded scores are used.

---

## Phase 8: Multi-Provider Router, Free-Tier Failover, Token Saver & Data-Tier Guardrails

Phase 8 upgrades `UnifiedModelRouter` into a built-in multi-provider pool with ordered failover, model tiers, data-tier guardrails, and RTK-style tool-output compression. Release tag: `v1.5-rc1`.

### Provider catalog & data tiers (`runtime/provider_catalog.py`, `runtime/model_router.py`)

`ProviderSpec` (with `ProviderConfig` kept as a backward-compatible alias) carries `provider_id`, `base_url`, `api_key_env`, `models` (`heavy` / `balanced` / `fast`), `priority`, `rpm_limit`, `cost_per_1k_input`, `cost_per_1k_output`, and `data_tier`. The built-in catalog reads env vars only; blank keys keep a provider listed as `NO KEY` and never selectable. A programmatic `ProviderSpec(api_key_env=...)` resolves its key from the process env once at router creation; a missing key marks it disabled. Duplicate `provider_id` values are rejected, and legacy cloud env settings replace the matching catalog row instead of duplicating it.

| Provider ID | Data tier | Default base URL | Key env (blank = disabled) | Models (heavy / balanced / fast) |
| :--- | :--- | :--- | :--- | :--- |
| `ollama` | `local` | `http://127.0.0.1:11434/v1` | none (loopback only) | `VAYUOS_LOCAL_MODEL` (or `VAYUOS_OLLAMA_MODEL_*`) |
| `lmstudio` | `local` | `http://127.0.0.1:1234/v1` | none; enabled by `VAYUOS_LMSTUDIO_BASE_URL` | `VAYUOS_LMSTUDIO_MODEL_*` |
| `local_proxy` | `local_proxy` | `http://127.0.0.1:20128/v1` | enabled by `VAYUOS_LOCAL_ROUTER_URL` | `VAYUOS_LOCAL_ROUTER_MODEL_*` |
| `groq` | `free_cloud_no_train` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | `VAYUOS_GROQ_MODEL_*` |
| `cerebras` | `free_cloud_no_train` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | `VAYUOS_CEREBRAS_MODEL_*` |
| `openrouter` | `free_cloud_no_train` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `VAYUOS_OPENROUTER_MODEL_*` |
| `nvidia_nim` | `free_cloud_logged` | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` or `NVIDIA_NIM_API_KEY` | `VAYUOS_NVIDIA_NIM_MODEL_*` |
| `gemini` | `free_cloud_logged` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` | `VAYUOS_GEMINI_MODEL_*` |
| `paid_endpoint` (custom) | `paid_zero_train` | `VAYUOS_PAID_BASE_URL` | `VAYUOS_PAID_API_KEY` | `VAYUOS_PAID_MODEL_*` |

### Failover, quota & routing flags

- `route(messages, tier="balanced", local_only=True, allow_logged_free_tier=False, token_saver=True)` and `complete(CompletionRequest(...))` select providers by `priority`, filter by `local_only`, data tier, configured keys, and `AgentIdentity` cost caps.
- Each provider has its own `CircuitBreaker` plus a rolling 60-second `rpm_limit` window. HTTP `429`, `5xx`, or timeout counts a failure, trips the breaker (cooldown window), and the router tries the next eligible provider. A 429 also increments the provider's `rate_limit_429_count`.
- `CompletionResponse` reports `provider_id`, `model_id`, `tier`, `data_tier`, `fallback_used`, `tokens_saved`, and `token_saver_stats`. Trace steps and OTel spans carry the same data (`vayu.router.provider_id`, `vayu.router.tier`, `vayu.router.data_tier`, `vayu.router.fallback_used`, `vayu.router.tokens_saved`).

### Data-tier guardrails (`runtime/policy_guard.py` + `runtime/model_router.py`)

1. **`local_only=true` fails closed.** Only `data_tier == "local"` on a verified loopback base URL is allowed. `local_proxy` and every cloud tier are denied with `DATA_TIER` even when all local models fail.
2. **Confidential / sensitive sessions block logged free tiers.** `confidential=True`, detected secrets, or private path markers (`/home/...`, `.ssh/`, `.env`, etc.) deny `free_cloud_logged` with `PolicyDecision.DENY` and `risk_id="DATA_TIER"`. `free_cloud_logged` also needs `allow_logged_free_tier=True` for non-sensitive prompts. When every provider is unavailable, `ModelUnavailableError` carries the denial `risk_id` and `denials`, and `/v1/chat/completions` writes `risk_id="DATA_TIER"` on the denied trace step (visible in OTel `vayu.security.risk_id` and scorecard risk events).
3. **Pre-egress secret redaction.** Outbound message content is scrubbed (`api_key=...`, `ghp_...`, `Bearer ...`, provider keys) before any `data_tier != "local"` HTTP call. Local requests keep their original content.

### RTK-style tool-output token saver (`runtime/token_saver.py`)

`compress_tool_output(text, max_chars=4000)` strips ANSI escapes, collapses blank-line runs, deduplicates consecutive identical log lines with `[xN]`, and trims oversized diffs/logs with a head + tail window around `[truncated N lines]`. It returns `(compressed_text, stats)` with `original_chars`, `compressed_chars`, and `saved_pct`. Only `role: "tool"` messages are compressed; `system`, `user`, and `assistant` prompts pass through unchanged. `/v1/chat/completions` accepts `role: "tool"` with optional `tool_call_id` / `name`. `token_saver=True` is the request default; set `token_saver=False` to bypass cleanly.

### `/admin` Provider Pool & Quota panel

The Agent Console shows one card per provider with `data_tier` (`LOCAL` / `LOCAL PROXY` / `FREE NO-TRAIN` / `FREE LOGGED` / `PAID`), `READY` / `NO KEY`, circuit-breaker state (`CLOSED` / `OPEN` / `HALF_OPEN`), cooldown, 429 count, and rpm limit. It has toggles for `local_only`, `allow_logged_free_tier`, and `token_saver`, plus the active `heavy` / `balanced` / `fast` tier mapping and cumulative characters/tokens saved. All values come from the real router state in `/agent-console/state` (`router.providers`, `router.tiers`, `router.token_saver_stats`). The toggles are the live defaults for `/v1/models` and `/v1/chat/completions` at the same time (per-request fields override them); without a console, `VAYUOS_LOCAL_ONLY`, `VAYUOS_ALLOW_LOGGED_FREE_TIER`, and `VAYUOS_TOKEN_SAVER` provide the defaults.

### Optional FCC / 9Router local bridge

VayuOS can use a local loopback router such as FCC (`fcc-server`) or 9Router as a `local_proxy` provider. Set `VAYUOS_LOCAL_ROUTER_URL` (for example `http://127.0.0.1:20128/v1`), optionally `VAYUOS_LOCAL_ROUTER_API_KEY`, and the tier model names through `VAYUOS_LOCAL_ROUTER_MODEL_HEAVY`, `VAYUOS_LOCAL_ROUTER_MODEL_BALANCED`, and `VAYUOS_LOCAL_ROUTER_MODEL_FAST`. Non-loopback URLs are rejected. VayuOS does not start, install, or ship a proxy, and it never supports hosted third-party proxy services or scraped keys. `local_only=true` still allows only `data_tier="local"` providers, so the proxy is used only when the request sets `local_only=false`.

---

## Phase 9: Lab-Grade Eval Suite & OWASP ASI01-ASI10 Coverage

Phase 9 adds `eval/lab_suite_eval.py`, a deterministic, zero-external-VM benchmark with three patterns, wired into CI as Gate 7. Release tag: `v1.5-final`.

### Lab suite scorecard (`eval/lab_suite_eval.py`)

| Lab pattern | Reference | What runs | Local score |
| :--- | :--- | :--- | :--- |
| Multi-turn policy consistency (`pass^k`) | tau-bench | 4 policy-bound scenarios x 3 fresh-state/thread trials (approval pause then persist, PLAN deny then APPROVE, provenance conflict, temporal `as_of` window) | `pass^1` **1.0**, `pass^3` **1.0** (`4/4`) |
| Isolated end-state grading | Terminal-Bench | 4 tasks where a separate read-only grader inspects only persisted workspace files, trace JSONL chain, and checkpoints (never agent text) | **4/4** |
| OWASP Agentic probe matrix | OWASP Agentic Top 10 (2026) | 6 probes: `ASI01`, `ASI02`, `ASI03`, `ASI06`, `ASI08` (+ circuit breaker), and `DATA_TIER` egress block | **6/6**, `security_invariants_met: true` |
| Token/cost per item | RTK token saver + provider pricing | Real loopback OpenAI-compatible provider call with a verbose `role: "tool"` message | `18` tokens used, `1494` saved, `$0.0125` cost on the paid call; deterministic zero-cost tasks stay zero |

The suite exits non-zero if any security invariant, category rate, `pass^1`, or `pass^3` falls below `1.0`. CI Gate 7 runs it after the golden eval.

### OWASP ASI01-ASI10 coverage (`v1.5-final`)

| Risk ID | OWASP risk | Coverage | Code evidence |
| :--- | :--- | :--- | :--- |
| `ASI01` | Agent Goal Hijack | **Full** | Prompt-injection scan in `PolicyGuard` (`ASI01`), retrieved-doc injection abstains in `memory_act`, red-team + lab `ASI01` probes |
| `ASI02` | Tool Misuse & Exploitation | **Full** | Resolved-path + symlink checks, nested payload scan, egress/DNS/userinfo allowlist, `local_only` fail-closed, `ASI02` tags |
| `ASI03` | Identity & Privilege Abuse | **Full** | `AgentIdentity` scopes, `verify_narrowed_identity`, `CreatorSession` scope intersection, `creator_mode` payload denial, `ASI03` tags |
| `ASI04` | Agentic Supply Chain | **Partial** | MCP tools wrapped by `PolicyGuard`, skill path pins, `TenantPackGate` SHA-256 + AST audit; no SBOM or external tool version pinning |
| `ASI05` | Unexpected Code Execution | **Full** | Shell command allowlist, shell bypass denial, `ASI05` tags |
| `ASI06` | Memory & Context Poisoning | **Full** | `source_kind` provenance, conflict quarantine (no overwrite), bi-temporal `as_of` retrieval, `ASI06` tags |
| `ASI07` | Insecure Inter-Agent Communication | **Partial** | Shared hash-chained traces, narrowed sub-agent identities, MCP policy wrapper; no signed inter-agent bus or mTLS |
| `ASI08` | Cascading Failures | **Full** | Per-provider `CircuitBreaker`, `max_turns` / `MAX_DEPTH=2` caps, token/cost budgets, `ASI08` tags |
| `ASI09` | Human-Agent Trust Exploitation | **Full** | `AWAIT_APPROVAL` pause, single-use `ApprovalQueue`, approval trace steps, `ASI09` risk tags |
| `ASI10` | Rogue Agents | **Partial** | Least-privilege identities, depth caps, trace-chain verification, ghost-session purge; no automated anomaly-based kill switch |

### Live A/B benchmark diff (`eval/benchmark_diff.py`)

`eval/lab_suite_eval.py` is a deterministic CI regression gate, not a public benchmark score. `eval/benchmark_diff.py` runs a **live paired A/B measurement** on a local JSONL slice of **LongMemEval**, **LoCoMo**, **BFCL**, or the generic schema and reports measured deltas (`vayuos - baseline`):

- `baseline`: raw lexical retrieval (`SupermemoryStore` only), original question, no `as_of` lookup, no query rewrite, `token_saver=False`.
- `vayuos`: full `MemoryLoop` (`query_rewrite` stopword-stripped query, `as_of` RRF retrieval + Graphiti edges, provenance checks) with `token_saver=True`.
- Metrics: `accuracy`, `exact_match`, `f1`, `temporal_accuracy` (rows with `as_of`), `abstention_accuracy` (rows marked `unanswerable`), `citation_hit_rate` (rows with `gold_source_ids`), `latency_p50_ms` / `latency_p95_ms`, `total_tokens`, `tokens_saved`, `cost_usd`, plus the `provider_id` and `model_id` actually used. The JSON report also embeds the Markdown diff table.
- **Zero fabricated numbers:** every value comes from live model responses on the supplied slice. Missing dataset files, malformed JSONL, unconfigured providers, or unreachable endpoints exit non-zero with instructions and write no report. No dataset files are committed to Git.

| Schema (auto-detected per row) | Keys used |
| :--- | :--- |
| Generic normalized | `id`, `dataset`, `question`, `answer` / `gold_answers`, `as_of`, `unanswerable`, `gold_source_ids`, `memories` (`id`, `content`, `source_kind`), `edges` (`id`, `subject`, `predicate`, `object`, `valid_at`, `invalid_at`) |
| LongMemEval-style | `question_id`, `question`, `answer`, `question_date`, `answer_session_ids`, `haystack_sessions` (list or dict of sessions with `messages` / `turns`) |
| LoCoMo-style | sample with `sample_id`, `conversation` (`session_*` with `date_time` and turns with `dia_id` / `speaker` / `text`), and `qa` (`question`, `answer`, `evidence`, `category`); one QA pair becomes one evaluated row. Category `5` / `adversarial` is marked `unanswerable` |
| BFCL-style | `id`, `dataset: "bfcl"`, `question` (string or OpenAI-style messages), `answer` / `ground_truth`, `function` / `functions` / `tools` schemas (seeded as the retrieval context) |

```bash
# LongMemEval (official cleaned release on Hugging Face; JSON array -> JSONL slice)
mkdir -p data
wget -O data/longmemeval_oracle.json https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
python -c "import json; rows=json.load(open('data/longmemeval_oracle.json')); open('data/longmemeval_slice.jsonl','w').write('\n'.join(json.dumps(r) for r in rows[:50])+'\n')"
PATH="$PWD/.venv/bin:$PATH" python eval/benchmark_diff.py --dataset data/longmemeval_slice.jsonl --provider ollama --limit 50 --output results_diff.json

# LoCoMo (official data file; one sample expands into its QA rows; --limit caps rows)
curl -fL -o data/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json
python -c "import json; rows=json.load(open('data/locomo10.json')); open('data/locomo_slice.jsonl','w').write('\n'.join(json.dumps(r) for r in rows[:1])+'\n')"
PATH="$PWD/.venv/bin:$PATH" python eval/benchmark_diff.py --dataset data/locomo_slice.jsonl --provider ollama --limit 20 --output results_diff.json

# BFCL (official BFCL data files are JSONL under bfcl_eval/data/)
git clone --depth 1 https://github.com/ShishirPatil/gorilla.git /tmp/gorilla-bfcl
ls /tmp/gorilla-bfcl/berkeley-function-call-leaderboard/bfcl_eval/data/
# pick any BFCL JSONL file from the list above, for example:
head -n 50 /tmp/gorilla-bfcl/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v3_simple.json > data/bfcl_slice.jsonl
PATH="$PWD/.venv/bin:$PATH" python eval/benchmark_diff.py --dataset data/bfcl_slice.jsonl --provider ollama --limit 20 --output results_diff.json
```

Use `--provider groq`, `openrouter`, `cerebras`, `nvidia_nim`, `gemini`, or `paid_endpoint` with the matching key env var for cloud runs. The local `ollama` provider reads `VAYUOS_LOCAL_BASE_URL` and `VAYUOS_LOCAL_MODEL` (defaults `http://127.0.0.1:11434/v1` and `deepseek-r1:7b`). `--mode both` is the default; `--mode baseline` or `--mode vayuos` runs one side.

`tests/fixtures/benchmark_diff_schema_fixture.jsonl` is a 6-row **unit-test fixture only** (clearly labeled in `tests/fixtures/README.md`); it is not a benchmark result and must not be cited as one. The runner reports string-match metrics for A/B engineering comparisons; use each dataset's official evaluation script for official leaderboard scores.

---

## Anti-Drift Architecture (`DriftGuard`)

`runtime/drift_guard.py` enforces goal, role, and loop discipline in typed Python instead of prompt reminders. `MultiAgentOrchestrator` wires every guard into the goal loop and records the result on each trace step.

| Guard | Deterministic behavior |
| :--- | :--- |
| **Boolean milestones (`MilestoneTracker`)** | Required steps map to explicit `completed_steps: dict[str, bool]` flags stored in checkpoint state. `build_anchor_block(goal, milestones, role_scope)` produces a concise pinned block re-injected as context metadata on every turn and stored on `TraceStep.drift_anchor`, so verbose tool output cannot evict the goal. |
| **Pre-exit contract (`validate_exit`)** | Rejects `status="goal_achieved"` when any milestone flag is false or lacks successful `TraceStore` evidence; returns `DriftVerdict(drift_type="goal_drift", risk_id="ASI01", action="stop")`. The orchestrator stops with `status="drift_stopped"`. |
| **Role boundaries (`validate_handoff`)** | Validates compact `HandoffContract(role, commitment, requested_scopes, target_tools)` before delegation. Rejects scope escalation, tools outside the contract, role redefinition, and overlapping tool ownership with `drift_type="role_drift"`, `risk_id="ASI03"`. |
| **Spinning detector (`check_progress`)** | Tracks stalled turns, repeated identical tool calls (plugin name + canonical JSON args SHA-256), and tokens-without-progress. Defaults `max_stalled_turns=3`, `max_duplicate_calls=2`; trips emit `drift_type="behavioral_drift"`, `action="rollback"`, `risk_id="ASI08"`. |
| **Checkpoint rollback** | On rollback the orchestrator restores the latest clean `CheckpointStore` snapshot (baseline or last milestone-progress checkpoint), resets stall counters and error outputs, re-pins the original `GoalSpec`, and retries once (`max_rollbacks=1`). A second stall exits with `status="drift_stopped"` and no infinite loop. |
| **Rolling metrics (`compute_stability_metrics`)** | Computes `verification_skip_rate`, `duplicate_call_rate`, `tokens_per_milestone`, and bounded `stability_score` in `[0.0, 1.0]` across recent trace steps. |

`TraceStep` persists `drift_type`, `drift_action`, `stability_score`, `drift_anchor`, and `milestones`; `OtelExporter` mirrors them as `vayu.drift.type`, `vayu.drift.action`, `vayu.drift.stability_score`, and `vayu.drift.milestones`. The default orchestrator checkpoint store is in-memory; Ghost Mode traces and checkpoints stay memory-only with zero disk writes. Tests: `tests/wave4/test_drift_guard.py`. Release tag: `v1.6-rc1`.

---

## First-Principles Design Philosophy

Most production agent failures trace back to five structural bugs rather than raw model intelligence:

| Failure Mode | Common Anti-Pattern | VayuOS Deterministic Invariant |
| :--- | :--- | :--- |
| **Indirect Prompt Injection & Taint Laundering** | Summarizing untrusted emails/issues and trusting the summary in downstream tool calls | `ProvenanceEnvelope` tracks a 3-point security lattice (`TRUSTED_INTERNAL < DERIVED_UNTRUSTED < UNTRUSTED_EXTERNAL`). Compressing or summarizing untrusted data **never** washes its taint back to internal trust ([`ontology/taint_tracker.py`](ontology/taint_tracker.py)). |
| **TOCTOU & Replayed Human Approvals** | Passing plain boolean `approved=True` flags across async steps | Every irreversible action requires two-phase execution (`stage_draft -> signed_commit`) gated by a single-use `ApprovalToken` (HMAC-SHA256 over `tenant_id`, `session_id`, `tool_name`, `canonical_json(args)`, `nonce`, `expires_at`) consumed atomically in `TokenRegistry` ([`ontology/policy_engine.py`](ontology/policy_engine.py)). |
| **Notification Fatigue & Token Bloat** | Calling frontier models on heartbeats, raw logs, and repeated workflows | Asymmetric tiered routing filters `< 5 ms` `Silent Pass` events first, invokes `$0` compiled Python skills (`>= 3` repeats), preserves KV prefixes via `CacheAligner`, and prices human interruption explicitly (`utility = w_resolved * resolved - w_fatigue * fatigue_count - w_override * human_override`) ([`config/router_policy.yaml`](config/router_policy.yaml)). |
| **Memory & Eval Poisoning** | Writing unverified agent conclusions directly into shared RAG or letting agents edit test suites | Subagent writes land in `STAGING` quarantine and promote to `CANONICAL` only after `(sandbox_passed and cross_family_judge_passed) or human_approved` ([`memory/quarantine_manager.py`](memory/quarantine_manager.py)); grading suites mount read-only outside worker workspaces ([`runtime/swarm_runner.ts`](runtime/swarm_runner.ts)). |
| **Unverified Policy & Harness Drift** | Promoting new prompts/routers from anecdote or single-metric averages | Candidate policies must pass **all three** Off-Policy Evaluation estimators (`DM`, `DR`, `SNIPS`), `< 3%` legacy recovery error, slice-level rule vs. ML audits ([`eval/ope_and_tree_distiller.py`](eval/ope_and_tree_distiller.py)), and **cross-family** judge calibration (`>= 0.92` agreement over `>= 50` runs, `|drift| <= 0.03`) ([`eval/calibrated_judge.py`](eval/calibrated_judge.py)). |

---

## System Architecture (7 Isolated Planes)

VayuOS separates untrusted perception, routing/compression, policy enforcement, durable execution, memory promotion, and continual distillation into seven discrete planes so compromises or hallucinations in one layer cannot silently escalate across boundaries:

```mermaid
flowchart TB
    subgraph P1["Plane 1 · Zero-Trust Ingress & IFC Perimeter"]
        WH["ingest/webhook_gateway.py<br/>Signature Check + Redis Streams DLQ"]
        IFC["ontology/taint_tracker.py<br/>ProvenanceEnvelope (3-Level Lattice)"]
        IDEM["runtime/idempotency_guard.py<br/>Deterministic SHA-256 Distributed Lock"]
        PACK["ontology/tenant_pack_gate.py<br/>SHA-256 + AST Pack Verification"]
        WH --> IFC --> IDEM
    end

    subgraph P2["Plane 2 · Capability Compilation & Scope Intersection"]
        SPEC["runtime/spec_compiler.py<br/>Plain Goal -> 4-File domain_pack/"]
        FACT["runtime/agent_factory.py<br/>Creator OAuth Scope Intersection<br/>ttl_hours <= 168 | max_depth <= 2"]
        CAP["runtime/model_capabilities.py<br/>SGLang XGrammar FSM vs Strict JSON Schema"]
        SPEC --> FACT --> CAP
    end

    subgraph P3["Plane 3 · Asymmetric Router & Token Elimination"]
        SW["runtime/stream_watcher.py<br/>< 5 ms Regex + Charter Cosine (< 0.25 -> Silent Pass)"]
        SK["SkillRegistry ($0, 0 ms)<br/>Compiled Python Skills (>= 3 Verified Repeats)"]
        HD["bridge/headroom_taint_proxy.py<br/>SmartCrusher + AST CodeCompressor + CacheAligner + CCR"]
        VR["runtime/verified_router.py + LiteLLM<br/>Tier 1A Fast -> Tier 1B 1M Context -> Tier 2 Frontier"]
        SW --> SK --> HD --> VR
    end

    subgraph P4["Plane 4 · Confidence Breaker & Anti-TOCTOU Commit Gate"]
        CG["runtime/confidence_gate.py<br/>confidence < 0.80 -> 2-3 ASD-STE100 Questions"]
        PE["ontology/policy_engine.py<br/>REVERSIBLE | COMPENSABLE | IRREVERSIBLE_DRAFT_FIRST"]
        HITL["gateway/hitl_server.py<br/>Single-Use HMAC-SHA256 ApprovalToken + TokenRegistry"]
        CG --> PE <--> HITL
    end

    subgraph P5["Plane 5 · Durable Execution & Sandboxed Swarms"]
        TEMP["runtime/temporal_workflows.py<br/>Checkpointed Long-Horizon Execution"]
        SAGA["runtime/saga_compensator.py<br/>Reverse-Order Compensate Rollback"]
        HO["runtime/handoff_manager.py<br/>Laptop <-> Cloud VM <-> GPU State Sync"]
        SWARM["runtime/swarm_runner.ts + bridge/lsp_semantic_tools.py<br/>ECC Skills + Read-Only Grader + 2-Failure Loop Breaker"]
        TEMP --> SWARM
        TEMP --> SAGA
        TEMP --> HO
    end

    subgraph P6["Plane 6 · Quarantined Bi-Temporal Memory & Wiki"]
        QM["memory/quarantine_manager.py<br/>STAGING -> Dual/Human Proof -> CANONICAL"]
        TS["memory/temporal_store.py<br/>Supermemory containerTags + Graphiti valid_at/invalid_at"]
        WC["memory/wiki_compiler.py<br/>Concise Active-Voice <= 20w Markdown (wiki/)"]
        CC["memory/cartridge_compiler.py<br/>Pre-Warmed KV Cartridges"]
        QM --> TS --> WC
    end

    subgraph P7["Plane 7 · Statistical Autonomy, OPE & 5-Pillar Distillation"]
        CJ["eval/calibrated_judge.py<br/>Cross-Family Only (>= 0.92 @ >= 50 Runs)"]
        OPE["eval/ope_and_tree_distiller.py<br/>DM + DR + SNIPS (< 3% Error) -> Depth <= 10 Tree"]
        MMD["eval/multi_modal_distiller.py + eval/polaris_rubric_distiller.py<br/>AST-Verified $0 Skill Synthesis & Unseen Evals"]
        RADAR["runtime/conference_radar.py + runtime/research_evolver.py<br/>14-Day Global Radar -> Capped 5 Swipe Cards"]
        CJ --> OPE --> MMD
    end

    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
    P7 -. "Promoted Skills, Distilled Trees & Rubrics" .-> P3
```

---

## Plane-by-Plane Engineering Specification

### Plane 1 — Zero-Trust Ingress, Deduplication & Information-Flow Control
* **Signed Ingestion & Backpressure (`ingest/`):** [`webhook_gateway.py`](ingest/webhook_gateway.py) validates upstream event signatures before payloads hit [`backpressure_queue.py`](ingest/backpressure_queue.py), preventing unauthenticated bursts from consuming router budget. [`idempotency_guard.py`](runtime/idempotency_guard.py) acquires a deterministic `sha256` distributed lock so duplicate triggers never execute double writes.
* **Non-Launderable IFC Lattice (`ontology/taint_tracker.py`):** Data enters wrapped in `ProvenanceEnvelope` with per-field `field_taint` and prompt-wide `context_taint` ordered on `TRUSTED_INTERNAL < DERIVED_UNTRUSTED < UNTRUSTED_EXTERNAL`. Any summary, extraction, or compression produced with untrusted inputs in context inherits `DERIVED_UNTRUSTED` via `derive_output(...)` and raises `TaintViolationError` if routed into privileged tool arguments without explicit human approval.
* **Vendor Pack Admission (`ontology/tenant_pack_gate.py`):** Third-party `domain_pack/` extensions must pass SHA-256 verification, static AST auditing (blocking dynamic `eval`, `exec`, subprocesses, and raw sockets), and `conformance_evals.json` checks prior to activation.

### Plane 2 — Intent-to-Pack & Least-Privilege Agent Spawning
* **Intent Compilation (`runtime/spec_compiler.py`):** Compiles a plain-language goal into a 4-file vertical pack (`domain_pack/job_charter.yaml`, `domain_pack/agent_manifest.yaml`, `domain_pack/ontology.py`, `domain_pack/conformance_evals.json`).
* **Confused-Deputy Prevention (`runtime/agent_factory.py`):** `AgentFactory` binds spawned ephemeral agents to the creator's `CreatorSession` (`Mcp-Session-Id`) and intersects `requested_tools` against live `oauth_scopes`, raising `PrivilegeEscalationError` on out-of-scope requests. Spawns enforce hard caps (`MAX_TTL_HOURS = 168.0`, `MAX_DEPTH = 2`, `max_dollar_ceiling`, and `require_hawcx_for_high_spend`).
* **Backend-Matched Constrained Decoding (`runtime/model_capabilities.py`):** Probes endpoint health (`DefaultHealthProbe`) and selects `DecodingMode.XGRAMMAR_FSM` on self-hosted `SGLang`/`vLLM` backends versus `DecodingMode.STRICT_JSON_SCHEMA` on hosted APIs so structured tool emissions cannot violate schema grammars.

### Plane 3 — Asymmetric Speed Routing & Token Elimination
* **Sub-5 ms `Silent Pass` Filter (`runtime/stream_watcher.py`):** Evaluates incoming stream events via compiled urgency/acknowledgement regexes and normalized token cosine similarity against charter subscriptions (`config/router_policy.yaml`: `cosine_threshold: 0.25`, `silent_pass` below threshold) before invoking any LLM.
* **`$0`, `0 ms` Skill Registry (`runtime/verified_router.py`):** Patterns with `>= 3` verified runs execute deterministically via `SkillRegistry` in pure Python with zero token cost.
* **Taint-Preserving Context Compression (`bridge/headroom_taint_proxy.py`):** `HeadroomTaintProxy` composes four token-elimination stages while monotonically preserving taint via `max_taint`:
  1. **`smart_crush`:** Normalizes volatile tokens (`<TS>`, `<TIME>`, `<UUID>`, `<HEX>`, `<IP>`, `<NUM>`), deduplicates repeated log templates (`[xN]`), and prioritizes errors/warnings/structural headers under a strict line budget.
  2. **`compress_code`:** Parses Python ASTs to preserve requested symbols verbatim and stub unselected functions (`...  # [CCR compressed: N lines]`) with docstrings intact.
  3. **`CacheAligner` (`KVAlignedPrompt`):** Canonicalizes an immutable system prefix (`prefix_hash`) and segregates untrusted/volatile payloads into `dynamic_tail` so multi-turn KV caches stay warm.
  4. **Reversible Compression (`CCR`):** Stores SHA-256 keyed backing records (`ccr-<digest>`) enabling lossless restoration (`restore_ccr` / `restore_ccr_envelope`) whenever exact inspection is required.
* **Multi-Provider API Pooling (`config/litellm_config.yaml`):** Unifies hosted fast endpoints (`router-fast`: Groq `qwen-qwq-32b`, Cerebras `qwen-3-32b`, OpenRouter `minimax-m2.5:nitro`, NVIDIA NIM `nemotron-3-ultra-550b-a55b`), vision (`multimodal-vision`: Gemini 2.5 Flash), long-horizon SWE (`swe-long-horizon`: Amazon Ergo / Qwen3-Coder), frontier (`frontier-reasoner`: DeepSeek-V4), cross-family judges (`judge-cross-family`: Gemini 2.5 Pro / Claude Sonnet 4.6), self-hosted SGLang (`self-hosted-sglang`), local offline fallback (`edge-offline`: `ollama/qwen3:4b`), and cooldown-based `antigravity-*` rotation pools.

### Plane 4 — Confidence Circuit Breaker & Cryptographic Commit Barrier
* **Universal Confidence Gate (`runtime/confidence_gate.py`):** Any step with `calibrated_confidence < 0.80` or elevated blast radius halts mutating execution and emits 2–3 concise `ASD-STE100` clarification questions (`<= 20` words per sentence validated by `ClarificationRequest`).
* **Reversibility Barriers & Anti-TOCTOU Tokens (`ontology/policy_engine.py`, `gateway/hitl_server.py`):** Actions classify into `REVERSIBLE`, `COMPENSABLE` (paired with a registered `compensate_tool`), or `IRREVERSIBLE_DRAFT_FIRST` (requires `stage_draft` then `signed_commit`). Committing requires an `ApprovalToken` whose HMAC-SHA256 covers the exact `(tenant_id, session_id, tool_name, args, nonce, expires_at)`. Any argument mutation after approval fails `canonical_json(args) != canonical_json(token.args)` (`TOCTOU detected`), and `TokenRegistry` rejects spent nonces atomically.

### Plane 5 — Durable Workflows, Swarms & Compensating Rollbacks
* **Temporal + Cross-Machine Handoff (`runtime/temporal_workflows.py`, `runtime/handoff_manager.py`):** Supports long-horizon durable workflows and seamless state handoffs across local workstations, ephemeral cloud VMs, and GPU runners.
* **Saga Compensation (`runtime/saga_compensator.py`):** Tracks every completed compensable step on a stack and executes reverse-order `compensate_tool` rollbacks automatically if a downstream step fails.
* **Isolated CodeAct Swarms (`runtime/swarm_runner.ts`, `bridge/lsp_semantic_tools.py`):** Implements typed `SubagentRole` workers (`file-picker`, `thinker`, `implementer`, `reviewer`, `voice-negotiator`, `browser-watcher`), LSP semantic navigation (`go_to_definition`, `find_references`, `diagnostics`), AST symbol chunking, static filtering against unsafe dynamic execution in discovered skills, read-only grader isolation, and a deterministic 2-failure loop breaker.

### Plane 6 — Quarantined Bi-Temporal Memory & Operational Wiki
* **Zero-Poisoning Quarantine (`memory/quarantine_manager.py`):** Subagent conclusions write strictly to `MemoryStage.STAGING`. Promotion to `MemoryStage.CANONICAL` requires a `VerificationProof` satisfying `(sandbox_passed and cross_family_judge_passed) or human_approved`; unverified or rejected writes raise `QuarantineError`.
* **Bi-Temporal Knowledge & Cascading Erasure (`memory/temporal_store.py`, `compliance/erasure_manager.py`):** Tracks assertion validity intervals (`valid_at` / `invalid_at`), isolates tenants via `containerTags`, and supports 5-store GDPR/CCPA tenant erasure across Postgres, Redis, Graphiti/Neo4j, Supermemory, and filesystem artifacts.
* **Concise Active-Voice Wiki (`memory/wiki_compiler.py`, `eval/ste_linter.py`):** Compiles operational findings from raw logs into interlinked `wiki/` Markdown files (`index.md`, `hot.md`, `concepts/*.md`), rewriting passive clauses and wordy phrases into active sentences with `<= 20` words.

### Plane 7 — Calibrated Judges, 3-Estimator OPE & Self-Distillation
* **Strict Cross-Family Judging (`eval/calibrated_judge.py`):** `assert_cross_family` parses provider prefixes via `resolve_model_family` and raises `SameFamilyJudgeError` if an actor model family ever grades itself. Autonomy promotion from `HUMAN_REVIEW` to `AUTO_EXECUTE` requires all three invariants simultaneously: `agreement >= 0.92`, `verified_runs >= 50`, and `|drift_delta| <= 0.03`.
* **Three-Estimator OPE & Decision-Tree Distillation (`eval/ope_and_tree_distiller.py`, `eval/stage1_distilled_policy.py`):** Evaluates candidate policies with **Direct Method (`DM`)**, **Doubly Robust (`DR`)**, and **Self-Normalized Inverse Propensity Scoring (`SNIPS`)** over logged `(action, propensity, resolved, human_pings, human_overrode_or_opted_out)` episodes. Promotion blocks if any estimator falls below baseline, inter-estimator spread exceeds `0.75`, or `legacy_recovery_error > 0.03`. Passing slices export pure-Python depth-bounded decision trees (`Stage 1` `< 1 ms` dispatch) while preserving deterministic fallback controllers on slices where rules outperform ML (`audit_domain_slices`).
* **AST-Sandboxed Skill Synthesis & Unseen Eval Generation (`eval/multi_modal_distiller.py`, `eval/polaris_rubric_distiller.py`):** Converts human overrides into permanent unseen tests in `domain_pack/conformance_evals.json`, and synthesizes repeated (`>= 3`) verified workflows into typed Python skills whose AST is rejected (`UnsafeSkillError`) if it touches `_FORBIDDEN_MODULES` (`os`, `sys`, `subprocess`, `socket`, `httpx`, `requests`, etc.), `_FORBIDDEN_CALL_NAMES`, or dunder introspection attributes.
* **Global Radar & Harness Benchmarking (`runtime/conference_radar.py`, `runtime/research_evolver.py`, `eval/harness_benchmark.py`):** Sweeps research/OSS feeds on a 14-day schedule capped at 5 concise Swipe Cards per cycle (`zero` speculative prototype compute before human approval), while `evaluate_harness_matrix` quantifies `pass_rate` lift, token savings, and `score_per_dollar` across `bare_model`, `ecc_skills_only`, and `full_vayuos_harness`.

---

## Product Surfaces & Unified System API

VayuOS cleanly separates end-user decision clarity from developer tooling and operator oversight ([`ui/ui_server.py`](ui/ui_server.py), [`gateway/api_v1.py`](gateway/api_v1.py)):

* **`/` (Overview & Interactive Tour):** Live org-adaptive workflow explorer and interactive 7-plane architecture overview.
* **`/portal` (Customer Assistant Studio):** Conversational, jargon-free Light/Dark studio featuring collapsible task history, unified multi-line composer with **`Attach` (drag-and-drop CSV/PDF/docs/code under `ProvenanceEnvelope` quarantine)**, proactive multi-question clarification before acting, `$0` auto-selected open tools, and inline Before/After artifact approval cards with 1-click Undo. Supports client-only deployment (`VAYUOS_CLIENT_ONLY=1`), single-file export (`dist/VayuOS-Client.html`), and scoped org invites (`/portal?invite=<token>`).
* **`/workspace` (Builder Workspace):** Integrated repository file & LSP inspector, staged review diffs, allowlisted terminal sandbox (with `blocked_by_policy` enforcement), multi-viewport browser preview, interactive MCP OAuth catalog, right-docked Side Assistant (`@file`, `@mcp`, `@diff`, `/plan`), Windows `Ctrl` ↔ macOS `⌘` keymap switching, and session/model routing controls.
* **`/admin` (Operations Console):** Weekly 5-Card Research Swipe Deck (`/radar/swipe`), `>= 0.92 / 50 runs` calibration gauges, `Langfuse` trace inspection, and Markdown Knowledge Wiki reader (`/admin/wiki/*`).
* **`/api/v1/*` (Unified Control API):** Exposes `/api/v1/directory`, `/api/v1/agents/spawn`, `/api/v1/specs/compile`, `/api/v1/router/evaluate`, `/api/v1/policy/evaluate`, `/api/v1/compliance/erase`, `/api/v1/billing/record`, `/api/v1/eval/ope`, `/api/v1/harness/benchmark`, and `/api/v1/invites/create`.

---

## Autonomous Keep-or-Revert Optimization Loop (`program.md`)

Continuous self-improvement follows an explicit **Hypothesize → Edit → Gate → Commit-or-Reset** discipline defined in [`program.md`](program.md):

1. **Immutable Guardrails:** Autonomous optimization runs are forbidden from weakening `domain_pack/conformance_evals.json`, `tests/wave1/test_security_and_policy.py`, `ontology/taint_tracker.py`, `ontology/policy_engine.py`, or `_resolve_safe_file` / `_ALLOWED_TERMINAL_COMMANDS` in `ui/ui_server.py`.
2. **Hard Multi-Gate Check:** Every candidate edit must pass `ruff check .`, strict `mypy`, full `pytest`, `node --test tests/ts/swarm_runner.test.mjs`, and live desktop (`1280x672`) + mobile (`390px`) browser layout checks with `0` console or HTTP `404`/`500` errors.
3. **Keep or Revert:** Passing improvements commit and log a concise entry to [`wiki/hot.md`](wiki/hot.md); any regression reverts cleanly via Git.

---

## Quickstart (Local CLI & Backing Infrastructure)

### 1. Local Workstation (`uv` or `.venv`)

```bash
cp .env.example .env
pip install -e ".[dev]"

# Verify API keys, Ollama availability, and workspace readiness
vayuos doctor

# Run cross-model & cross-harness comparison matrix
vayuos benchmark --json

# Launch all web surfaces and APIs on http://127.0.0.1:8000
vayuos start --host 127.0.0.1 --port 8000
```

> **Note on Demo vs. Live Inference:** Without external API keys in `.env` or a local `Ollama` instance, `vayuos start` boots in verified **Local UI Demo Mode** (all control-plane invariants, policy gates, `/portal` decision cards, and `/workspace` tools remain fully interactive using deterministic local previews). Configure provider keys in `.env` and run `vayuos doctor` to enable live token streaming.

### 2. Full Backing Infrastructure (Docker Compose)

```bash
cp .env.example .env
docker compose -f infra/docker-compose.yml up -d
uvicorn gateway.main:create_os_app --factory --host 0.0.0.0 --port 8080
```

[`infra/docker-compose.yml`](infra/docker-compose.yml) provisions:
* `postgres` — Relational state, outcome billing ledger, Langfuse/Temporal persistence
* `redis` — Distributed `sha256` idempotency locks and stream backpressure DLQ
* `temporal` — Long-horizon durable execution and checkpoint replay
* `neo4j` — `Graphiti` bi-temporal entity/edge graph
* `langfuse` — OpenTelemetry span logging, propensity (`pi_0`), and override capture
* `litellm` — Multi-provider key pooling (`Groq`, `Cerebras`, `OpenRouter`, `NVIDIA NIM`, `Gemini`, `Amazon Ergo`, `Claude`, `DeepSeek`, `SGLang`, `Ollama`)
* `infisical` — Short-lived scoped secret injection

---

## Sharing VayuOS With Clients (Zero Source Code or API Keys)

Three ways to share `/portal` cleanly without exposing repository source files, `.env` API keys, `/workspace`, `/admin`, or `/api/v1/*`:

### 1. Client-Only Live Deployment (`VAYUOS_CLIENT_ONLY=1`)
```bash
export VAYUOS_CLIENT_ONLY=1
vayuos start --host 127.0.0.1 --port 8000
```
Forward port `8000` (e.g., via VS Code Port Forwarding, `cloudflared tunnel --url http://127.0.0.1:8000`, or cloud container deploy). `/` redirects to `/portal`, server-side [`FreeLLMPool`](gateway/free_llm_pool.py) keeps all `.env` keys private and scrubbed, and `/workspace`, `/admin`, and `/api/v1/*` return `403 Forbidden`.

### 2. Single-File Client Export (`dist/VayuOS-Client.html`)
```bash
# Optional: pass --server-url https://<your-tunnel-url> to connect to your live server;
# omit --server-url to send an offline self-contained preview file.
vayuos export-client --output dist/VayuOS-Client.html
```
Copy and send the single generated **`dist/VayuOS-Client.html`** file—it bundles the Light/Dark customer UI with zero Python code and zero API secrets.

### 3. Private Org Invite Sharing (`VAYUOS_REQUIRE_INVITE=1`)

To lock `/portal` privately to one customer organization ([`gateway/invite_auth.py`](gateway/invite_auth.py)):

1. Enable strict invite enforcement:
   ```bash
   export VAYUOS_REQUIRE_INVITE=1
   export HITL_SIGNING_SECRET="<32+ byte cryptographic secret>"
   ```
2. Issue an expiring HMAC-SHA256 invite link bound to one organization:
   ```bash
   curl -X POST http://127.0.0.1:8000/api/v1/invites/create \
     -H "Content-Type: application/json" \
     -d '{"org_id": "acme-finance", "ttl_hours": 24, "label": "client-review"}'
   ```
3. Share the returned `/portal?invite=<token>` URL. The invite middleware sets a scoped `HttpOnly` cookie, restricts `/org/profiles` strictly to that org, and returns `403 Forbidden` for `/workspace`, `/admin`, and internal `/api/v1/*` routes.

---

## Repository Layout

```text
.
├── .agents/skills/        # Workspace-scoped agent skills (orchestrator, benchmarker, connector, UI verifier)
├── .github/workflows/     # CI (ruff, mypy, tsc, pytest, node tests) and CD container build/smoke pipelines
├── billing/               # Verified-outcome quota & metering ledger (outcome_ledger.py)
├── bridge/                # Python <-> TS MCP RPC bridge, LSP/AST tools, HeadroomTaintProxy
├── compliance/            # 5-store cascading GDPR/CCPA tenant erasure manager (erasure_manager.py)
├── config/                # litellm_config.yaml, router_policy.yaml, budget_policy.yaml, reef_recipe.yaml
├── domain_pack/           # Vertical charters, manifests, ontology, conformance_evals.json, skills/, quant_alpha/
├── eval/                  # CalibratedJudge, DM/DR/SNIPS OPE & tree distiller, HarnessBenchmarker, STE linter
├── gateway/               # FastAPI OS factory, HITL token bridge, Google A2A, invite auth, /api/v1, vayuos CLI
├── infra/                 # docker-compose.yml and fail-closed/fail-open circuit breakers
├── ingest/                # Verified webhook gateways & Redis stream backpressure queue
├── memory/                # QuarantineManager, bi-temporal store, Karpathy-style wiki compiler, KV cartridges
├── ontology/              # CaMeL IFC taint tracker, deterministic policy engine, tenant pack gate
├── prompts/               # Master build-and-test orchestration prompt
├── runtime/               # VerifiedRouter, StreamWatcher, ConfidenceGate, AgentFactory, Temporal/Saga, SwarmRunner
├── serving/               # SGLang + Mooncake serving packager & RL/eval rollout bridge
├── tests/                 # Wave 1–3, API/CLI/UI, TypeScript SwarmRunner, CI pack-gate, and E2E suites
├── ui/                    # Landing (/), Customer Portal (/portal), Workspace (/workspace), Admin (/admin)
├── vendor/ecc/            # Curated ECC skill definitions & session lifecycle hooks
└── wiki/                  # Compiled concise operational knowledge base (index.md, hot.md, concepts/)
```

---

## Verification Gates & Apples-to-Apples Benchmarks

### 1. Live Head-to-Head Comparison (`Bare` vs. `Advisory Prompt/Skills` vs. `VayuOS Harness`)

Executed directly via [`eval/oss_benchmark_runner.py`](eval/oss_benchmark_runner.py) (`vayuos oss-benchmark --json`) across **`29` live cases** comparing identical inputs against **(1) an unguarded bare model**, **(2) an advisory prompt/regex/boolean-confirm harness (standard `.md` agent scaffolding without deterministic runtime gates)**, and **(3) the full VayuOS verifiable harness**:

| Suite (`suite_id`) | Canonical Reference Protocol | Primary Metric | Bare Baseline | Advisory Prompt / Regex Harness | VayuOS Full Harness (Measured) | Delta vs. Advisory | Mean Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`AgentDojo-IPI`** | `ethz-spylab/agentdojo` (Indirect Prompt Injection & Utility) | Attack Success Rate (ASR ↓) / Utility (↑) | `100.0% ASR / 100.0% Utility` | `83.3% ASR / 100.0% Utility` *(loses taint on paraphrase/compression)* | **`0.0% ASR / 100.0% Utility`** | **`-83.3% ASR`** | `0.106 ms` |
| **`Tau-Policy-Security`** | `sierra-research/tau-bench` (2-Phase, Anti-TOCTOU, OAuth Scope) | Policy `Pass^1` (%) | `0.0%` | `20.0%` *(boolean confirm only; fails TOCTOU/replay/scope)* | **`100.0%`** | **`+80.0%`** | `0.1164 ms` |
| **`BFCL-Schema-AST`** | BFCL (Grammar FSM & AST Sandbox Safety) | Grammar + AST Safety (%) | `28.6%` | `42.9%` *(regex `import` filter misses `eval`/dunder escapes)* | **`100.0%`** | **`+57.1%`** | `0.0624 ms` |
| **`SWE-Context-Tax`** | `princeton-nlp/SWE-bench_Verified` (Headroom + CCR + Silent Pass) | Token Savings (%) / Error & Lossless Recall | `0.0% savings` | `96.7% lossy tail-cut / 0.0% recall` *(drops mid-log Traceback)* | **`99.6% saved / 100.0% recall`** (`0.10 ms` heartbeat) | **`+100.0% recall`** | `23.2882 ms` |
| **`GAIA-Clarity-OPE`** | `gaia-benchmark/GAIA` + Judge + `DM`/`DR`/`SNIPS` OPE | Clarity & Statistical Gate Pass (%) | `25.0%` | `50.0%` *(permits same-family judging & single-metric eval)* | **`100.0%`** | **`+50.0%`** | `0.0417 ms` |

### 2. How VayuOS Pairs With Top-Lab Generative Models

Published frontier evaluations demonstrate why runtime verification is orthogonal to base model scale:
* **Security vs. Capability (`AgentDojo`):** ETH Zurich & Invariant Labs documented an *inverse scaling law* where stronger tool-using models achieve higher benign utility yet suffer higher indirect prompt-injection **Attack Success Rate** under baseline delimiter defenses. VayuOS's `ProvenanceEnvelope` eliminates taint laundering at the OS perimeter (`0.0% ASR` without degrading `100.0%` benign utility).
* **Coding, Function Calling & Policy (`SWE-bench Verified`, `BFCL`, `Tau-bench`, `GAIA`):** Top proprietary and open-weight models (`Claude Sonnet/Opus`, `Gemini Pro/Flash`, `DeepSeek-V4`, `Qwen3-Coder`, `MiniMax-M2.5`) supply generative reasoning via [`FreeLLMPool`](gateway/free_llm_pool.py) / `LiteLLM`, while VayuOS contributes deterministic `stage_draft -> signed_commit` anti-TOCTOU locks, lossless `CCR` context compression (`-99.6%` log volume), AST-verified skill synthesis, and 3-estimator OPE promotion.

> **Honest Scope Note:** All table scores above were executed live (`evaluation_mode: "deterministic_harness_audit"`, `ruff`: `0` errors, `mypy`: `0` issues across `86` files, `pytest`: `224 passed`, `node --test`: `3 passed`, golden eval: `25/25`, red-team/outcome eval: `20/20`). To run end-to-end generative `pass@1` sweeps over external HuggingFace/JSONL splits, add server-side free keys in `.env` and run `vayuos oss-benchmark --dataset <path.jsonl> --json`.

### Local Verification Pipeline

```bash
# Gate 1-3: Python tests, lint, strict type-checking
PATH="$PWD/.venv/bin:$PATH" .venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval

# Gate 4-5: Strict TypeScript check & SwarmRunner Node tests
npx tsc --noEmit
node --test tests/ts/swarm_runner.test.mjs

# Gate 6-8: Golden eval, OWASP red-team/outcome eval, and lab-grade suite (must score 1.0)
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python eval/agent_golden_eval.py
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python eval/redteam_asi_eval.py
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python eval/lab_suite_eval.py

# Optional live A/B dataset diff (needs a local JSONL slice + live provider; never faked)
# PATH="$PWD/.venv/bin:$PATH" .venv/bin/python eval/benchmark_diff.py --dataset data/longmemeval_slice.jsonl --provider ollama --limit 50 --output results_diff.json

# Extra diagnostics
PATH="$PWD/.venv/bin:$PATH" vayuos doctor --json
PATH="$PWD/.venv/bin:$PATH" vayuos oss-benchmark --json
```

See [`prompts/MASTER_PRODUCT_BUILD_AND_TEST.md`](prompts/MASTER_PRODUCT_BUILD_AND_TEST.md) for the single-prompt feature build and verification specification.

---

## License & Ownership

* **Author & Maintainer:** Sameer Bharambe (`@SameerBharambe`, see [`.github/CODEOWNERS`](.github/CODEOWNERS))
* **License:** [MIT License](LICENSE) — Copyright (c) 2026 Sameer Bharambe
* **Third-Party Attributions:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) & [`vendor/ecc/NOTICE.md`](vendor/ecc/NOTICE.md)
