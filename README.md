# VayuOS (`Verifiable Agent OS v7`)

A zero-trust, multi-plane autonomous agent runtime and unified builder workspace. **VayuOS** pairs calm, jargon-free customer decision flows with deterministic Information-Flow Control (`CaMeL` IFC), cryptographic two-phase approvals, durable workflow execution, and three-estimator Off-Policy Evaluation (`DM`, `DR`, `SNIPS`).

---

## Core Architecture (7 Isolated Planes)

```mermaid
flowchart TB
    P1["Plane 1 · Zero-Trust Perimeter & CaMeL IFC (taint_tracker.py, webhook_gateway.py)"]
    P2["Plane 2 · Intent-to-Pack, OAuth Scope Intersection & XGrammar FSM (agent_factory.py, spec_compiler.py)"]
    P3["Plane 3 · Asymmetric Router (<5 ms Silent Pass) + Headroom + Multi-Key LiteLLM (verified_router.py)"]
    P4["Plane 4 · Anti-TOCTOU Cryptographic HITL Gate & Policy Engine (hitl_server.py, policy_engine.py)"]
    P5["Plane 5 · Temporal Durability, Sandboxed Execution & Saga Rollbacks (swarm_runner.ts, saga_compensator.py)"]
    P6["Plane 6 · Quarantined Bi-Temporal Memory & Knowledge Wiki (quarantine_manager.py, wiki_compiler.py)"]
    P7["Plane 7 · Multi-Modal Distillation ($0 Python Skills), SEAL LoRA & 3-Estimator OPE (ope_and_tree_distiller.py)"]
    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
```

---

## Surfaces & API Capabilities

* **`/` (Overview & Interactive Tour):** Live org-adaptive scenario explorer and architectural breakdown.
* **`/portal` (Team Assistant — Customer Portal):** Jargon-free workspace adapting dynamically to connected org tools (`Acme Ledger`, `Nova Cloud`, `Beacon Studio`), displaying Before/After diffs, plain reasoning summaries, tiered approvals, and 1-click Undo. Supports isolated client links via `/portal?invite=<token>`.
* **`/workspace` (Builder Workspace):** Integrated file & LSP inspector, staged git reviews & implementation plans, allowlisted terminal sandbox (`blocked_by_policy` enforcement), multi-viewport browser preview, interactive MCP OAuth directory, right-docked Side Assistant (`@file`, `@mcp`, `@diff`, `/plan`), Windows `Ctrl` ↔ macOS `⌘` keymap switching, and session/model controls.
* **`/admin` (Operations Console):** Weekly 5-Card Research Swipe Deck (`/radar/swipe`), `>= 0.92 / 50 runs` OPE promotion meters, `Langfuse` span table, and Markdown Knowledge Wiki reader (`/admin/wiki/*`).
* **`/api/v1/*` (Unified System API):** Exposes `/api/v1/directory`, `/api/v1/agents/spawn`, `/api/v1/specs/compile`, `/api/v1/router/evaluate`, `/api/v1/policy/evaluate`, `/api/v1/compliance/erase`, `/api/v1/billing/record`, `/api/v1/eval/ope`, `/api/v1/harness/benchmark`, and `/api/v1/invites/create`.

---

## Quickstart (Tester Workstation, Cloud GPU, or Docker)

### 1. Local / Self-Hosted CLI (`uv` or `.venv`)

```bash
cp .env.example .env
pip install -e ".[dev]"

# Verify API keys, Ollama, and runtime readiness
vayuos doctor

# Run cross-model & cross-harness benchmark comparison
vayuos benchmark --json

# Launch all web surfaces and APIs on http://127.0.0.1:8000
vayuos start --host 127.0.0.1 --port 8000
```

### 2. Full Backing Infrastructure (Docker Compose)

```bash
cp .env.example .env
docker compose -f infra/docker-compose.yml up -d
uvicorn gateway.main:create_os_app --factory --host 0.0.0.0 --port 8080
```

Services provisioned by `infra/docker-compose.yml`:
* `postgres` — Relational state, outcome billing ledger, Langfuse/Temporal persistence
* `redis` — Distributed `sha256` idempotency locks and stream backpressure DLQ
* `temporal` — Long-horizon durable execution and checkpoint replay
* `neo4j` — `Graphiti` bi-temporal entity/edge graph
* `langfuse` — OpenTelemetry span logging, propensity (`pi_0`), and override capture
* `litellm` — Multi-provider key pooling (`Groq`, `Cerebras`, `OpenRouter`, `NVIDIA NIM`, `Gemini`, `Amazon Ergo`, `Claude`, `DeepSeek`, `SGLang`, `Ollama`)
* `infisical` — Short-lived scoped secret injection

---

## Private Client Invite Sharing

To share `/portal` privately with a specific customer organization on a cloud deployment without exposing developer tools:

1. Enable strict invite enforcement in production environments:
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
3. Share the returned `/portal?invite=<token>` URL. The invite middleware sets a scoped `HttpOnly` cookie, locks `/org/profiles` strictly to that org, and returns `403 Forbidden` for `/workspace`, `/admin`, and internal `/api/v1/*` routes.

---

## Repository Structure

```text
.
├── .agents/skills/        # Workspace-scoped Antigravity agent skills
├── .github/workflows/     # CI lint/typecheck/tests and CD container build/smoke pipelines
├── billing/               # Verified-outcome quota & metering ledger
├── bridge/                # Python <-> TS MCP RPC bridge, LSP/AST tools, Headroom + IFC proxy
├── compliance/            # 5-store cascading GDPR/CCPA tenant erasure manager
├── config/                # litellm_config.yaml, router_policy.yaml, budget_policy.yaml, reef_recipe.yaml
├── domain_pack/           # Vertical charters, manifests, ontology, conformance_evals.json, skills/
├── eval/                  # Cross-family judge, OPE & tree distiller, harness benchmark, STE linter
├── gateway/               # FastAPI OS factory, HITL, Google A2A, invite auth, `/api/v1`, and `vayuos` CLI
├── infra/                 # docker-compose.yml and fail-closed/fail-open circuit breakers
├── ingest/                # Verified webhook gateways (GitHub/Slack/Stripe/Twilio) & backpressure queue
├── memory/                # Staging -> canonical quarantine, Graphiti/Supermemory, Wiki, KV cartridges
├── ontology/              # CaMeL IFC taint tracker, deterministic policy engine, tenant pack gate
├── prompts/               # Master build-and-test orchestration prompt
├── runtime/               # VerifiedRouter, ConfidenceGate, AgentFactory, Temporal/Saga, SwarmRunner
├── serving/               # SGLang + Mooncake serving packager & RL/eval bridge
├── tests/                 # Wave 1–3, CI/CD, API, CLI, UI, TypeScript, and E2E suites
├── ui/                    # Landing (/), Customer Portal (/portal), Workspace (/workspace), Admin (/admin)
├── vendor/ecc/            # Curated ECC skills & session lifecycle hooks
└── wiki/                  # Compiled Karpathy-style markdown operational knowledge base
```

---

## Autonomous Loops & Verification Gates

```bash
# Python lint, strict type-checking, CLI health, and all test waves
ruff check .
mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval
vayuos doctor --json
vayuos benchmark --json
pytest

# TypeScript strict check & SwarmRunner Node tests
npx tsc --noEmit
node --test tests/ts/swarm_runner.test.mjs
```

See [program.md](program.md) for the autonomous keep-or-revert verification protocol and [prompts/MASTER_PRODUCT_BUILD_AND_TEST.md](prompts/MASTER_PRODUCT_BUILD_AND_TEST.md) for single-prompt feature builds.

---

## License & Ownership

* **Author & Maintainer:** Sameer Bharambe (`@SameerBharambe`, see [.github/CODEOWNERS](.github/CODEOWNERS))
* **License:** [MIT License](LICENSE) — Copyright (c) 2026 Sameer Bharambe
* **Third-Party Attributions:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) & [vendor/ecc/NOTICE.md](vendor/ecc/NOTICE.md)
