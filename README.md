# Verifiable Long-Running Agent OS (`v7` — Final Canonical Production Build)

A zero-trust, multi-plane, self-evolving Agent OS featuring field-level Information-Flow Control (`CaMeL` + IFC anti-taint-laundering), cryptographic HITL approval tokens, 2-phase draft-before-commit barriers, 3-estimator Off-Policy Evaluation (`DM` + `DR` + `SNIPS`), 5-pillar multi-modal distillation (`$0`, `0 ms` Python skills), `Headroom` reversible log/code compression, `SGLang` + `Mooncake` self-hosted serving, a bi-weekly global conference/model radar, and a 3-surface anti-slop UI.

---

## Single-Command Local Infrastructure Startup

```bash
cp .env.example .env
docker compose -f infra/docker-compose.yml up -d
uvicorn gateway.main:create_os_app --factory --host 0.0.0.0 --port 8080
```

Surfaces served by `gateway.main:create_os_app`:
* `/` (`ui/landing/`), `/portal` (`ui/customer_portal/`), `/admin` (`ui/operator_console/`)
* `/approvals/*` & `/radar/swipe` (HITL signed token gateway)
* `/webhooks/*` (verified GitHub/Slack/Stripe/Twilio ingestion)
* `/.well-known/agent.json` & `/a2a/tasks` (Google A2A zero-trust endpoint)
* `/healthz` (unified liveness check)

Services started by `infra/docker-compose.yml`:
* `postgres` (relational state, outcome billing ledger, Langfuse/Temporal backing store)
* `redis` (`idempotency_guard` distributed `sha256` locks & `backpressure_queue` streams)
* `temporal` (multi-day durable workflows & cross-machine checkpoints)
* `neo4j` (`Graphiti` bi-temporal entity/edge store)
* `langfuse` (OTel trace, Day-1 `pi_0` propensity, and human-override capture)
* `litellm` (pooled `Groq`, `Cerebras`, `OpenRouter :nitro`, `NVIDIA NIM`, `Gemini 2.5`, `Amazon Ergo`, `Claude Sonnet 4.6`, `DeepSeek-V4`, `self-hosted-sglang`, `edge-offline`, and `candidate-eval`)
* `infisical` (ephemeral scoped secret injection)

---

## Architecture & Directory Map

```text
verifiable-long-running-agent/
├── domain_pack/           # Swappable vertical charters, manifests, bi-temporal ontology, skills/, quant_alpha/
├── config/                # litellm_config.yaml, router_policy.yaml, budget_policy.yaml, reef_recipe.yaml
├── ingest/                # Verified webhook signatures (GitHub/Slack/Stripe/Twilio) & Redis backpressure DLQ
├── gateway/               # FastAPI HITL approval token server + Google A2A server
├── ui/                    # Anti-slop 3-surface UI: ui/landing (/), ui/customer_portal (/portal), ui/operator_console (/admin)
├── bridge/                # Python<->TypeScript MCP RPC + OTel, LSP/AST semantic tools, Headroom + IFC taint proxy
├── ontology/              # CaMeL IFC taint_tracker, 2-phase + HMAC policy_engine, AST/SHA-256 tenant_pack_gate
├── runtime/               # confidence_gate, idempotency_guard, spec_compiler, agent_factory, stream_watcher,
│                          # verified_router, model_capabilities, temporal_workflows, handoff_manager,
│                          # saga_compensator, impact_simulator, conference_radar, research_evolver, swarm_runner.ts
├── memory/                # Staging->Canonical quarantine, Supermemory+Graphiti+Letta MemFS, Karpathy Wiki, KV Cartridges
├── serving/               # MIT Truss + SGLang RadixAttention/P-D + Mooncake NVMe packager & RL/eval bridge
├── eval/                  # calibrated_judge, ope_and_tree_distiller, stage1_distilled_policy, polaris_rubric_distiller,
│                          # multi_modal_distiller, adapter_canary, ste_linter, langfuse_exporter
├── compliance/            # 5-store cascading GDPR/CCPA erasure_manager
├── billing/               # Verified-outcome quota & metering ledger
└── infra/                 # docker-compose.yml & fail-closed/fail-open circuit_breakers.yaml
```

---

## Running Verification Gates Locally

```bash
# Python lint, strict type-checking, and all Wave 1-3 + E2E tests
ruff check .
mypy domain_pack compliance billing ontology ingest gateway bridge runtime memory serving eval ui
pytest

# TypeScript Polaris Swarm Runner tests (Node 24+ native TS stripping)
node --test tests/ts/swarm_runner.test.mjs
```
