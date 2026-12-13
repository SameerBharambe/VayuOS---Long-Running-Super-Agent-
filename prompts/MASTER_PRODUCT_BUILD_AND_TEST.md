# Vouchhelm Master Product Creation & End-to-End Test Prompt

Copy and paste this single master prompt into **Antigravity** whenever you want to create, extend, and end-to-end verify a new vertical workflow, client organization workspace, or product surface inside **Vouchhelm (`Verifiable Agent OS v7`)**.

---

```markdown
# GOAL
Build and end-to-end verify a new production capability inside Vouchhelm (`verifiable-long-running-agent`):
> **[INSERT 1-SENTENCE PRODUCT OR ORG WORKFLOW REQUEST HERE — e.g., "Add an onboarding & invoice verification assistant for Acme Legal using ONLY Google Drive and Stripe Drafts."]**

# CONTEXT & HARD ARCHITECTURAL INVARIANTS
- **Repository Root:** `C:\Users\Admin\.gemini\antigravity\scratch\verifiable-long-running-agent`
- **Brand & Tokens:** Follow `ui/brand.json` (`Vouchhelm`) and `ui/figma.tokens.json` (`#F6F4EF` alabaster, `#FFFFFF` paper, `#141619` obsidian, `#525B66` slate, `#0E7490` teal, `#B45309` amber; `Instrument Serif`, `IBM Plex Sans`, `JetBrains Mono`). **ZERO** purple gradients or AI-slop cards/fake testimonials.
- **Strict Separation of Audiences:**
  1. `/portal` (**Customer Portal**): **ZERO internal jargon** (`TOCTOU`, `ASD-STE100`, `nonce`, `CaMeL`, `OPE` must NEVER appear in customer-facing text). Show **ONLY** connectors authenticated for the selected organization (never show Slack, GitHub, etc. to orgs that did not enable them). Every decision must include a plain **Before / Planned Change** diff, plain *"Why we prepared this"* reasoning, tiered choices (`Approve once`, `Always allow drafts`, `Decline`), and 1-click `Undo`.
  2. `/workspace` (**Builder Workspace**): Interactive Antigravity workbench (`Open File & LSP`, `Reviews & Diffs`, allowlisted `Terminal Sandbox`, `Built-in Browser`, `Plugins & MCP Auth` with OAuth scope toggles, `Side Assistant` `@file`/`@mcp`/`/plan`, `Win Ctrl` ↔ `macOS ⌘` keymap, live model switcher).
  3. `/admin` (**Operator Console**): `5-Card Radar Deck`, `>= 0.92 / 50` OPE promotion meters, `Langfuse` traces, and real `wiki/*.md` files served via `/admin/wiki/read`.
- **Zero-Trust Security By Construction:**
  - Preserve `CaMeL` IFC taint levels (`untrusted_external` -> `derived_untrusted`) in `ontology/taint_tracker.py`.
  - Keep `ontology/policy_engine.py`, `_ALLOWED_TERMINAL_COMMANDS`, and `_resolve_safe_file` path-traversal guards airtight.
  - Keep customer `conformance_evals.json` and security tests read-only and never weaken existing assertions.

# 5-PHASE ANTIGRAVITY EXECUTION PROTOCOL

## Phase 1 — Explore & Implementation Plan Artifact
1. Inspect affected files concisely (target line ranges only) without guessing APIs.
2. Output a concise **Implementation Plan** covering:
   - Domain pack / ontology / org profile additions
   - Backend API routes in `ui/ui_server.py` or `gateway/`
   - UI updates across `/portal`, `/workspace`, `/admin`, or `/`
   - Exact unit, security, and browser assertions to run
   - If confidence < 0.80 or OAuth scope boundaries are ambiguous, ask <= 3 short active-voice clarifying questions first.

## Phase 2 — Parallel Multi-Track Build
Spawn parallel subagents across disjoint file tracks where independent:
- **Track A (Backend & Policy):** `domain_pack/`, `ontology/`, `runtime/`, `ui/ui_server.py`, `config/litellm_config.yaml`.
- **Track B (Frontend Surfaces):** `ui/customer_portal/`, `ui/workspace/`, `ui/operator_console/`, `ui/landing/`.
- **Track C (Tests & Wiki):** `tests/`, `wiki/`.

## Phase 3 — Static, Security & Unit Verification Gate (Mandatory)
Run locally inside `.venv` before starting any browser check:
1. `.\.venv\Scripts\ruff.exe check .` (0 errors)
2. `.\.venv\Scripts\mypy.exe domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval` (0 issues)
3. `.\.venv\Scripts\pytest.exe` (100% pass, zero skipped security gates)
4. `node --test tests\ts\swarm_runner.test.mjs` (100% pass)

## Phase 4 — Live Server + Closed-Loop Browser QA Verification (Mandatory)
1. Start the FastAPI factory app (`uvicorn gateway.main:create_os_app --factory --host 127.0.0.1 --port 8000`).
2. Launch a real Chromium browser agent to test **every** route at both desktop (`1280x672` / `1440px`) and mobile (`390px`):
   - Assert **0 console errors** and **0 failed network requests (`404`/`500`)**.
   - Switch org workspaces on `/portal` and confirm zero jargon, org-exclusive connectors, expandable reasoning, `Approve once`, and `Undo`.
   - Test `/workspace`: `Open File & LSP`, `Terminal Sandbox` (`ok` + `blocked_by_policy`), `Plugins & MCP Auth` scope toggle + live `/portal` sync, and right-docked `Side Assistant` (no layout overlap).
   - Test `/admin`: Radar swipe + real `200 OK` `/admin/wiki/read` loads.
   - Inspect final screenshot visually for contrast, text clipping, and overflow. Fix and re-verify any failure before finishing.

## Phase 5 — Figma Sync, Walkthrough & Git Commit
1. If design tokens/components changed, sync the live Figma file (`sjaUU18qsKs83Vu1NwHOzQ`) sequentially via `use_figma` and verify with `get_screenshot`.
2. Commit cleanly on `main` and deliver a strict factual **Walkthrough** citing only observed files, commit hashes, test counts, and browser QA findings.
```
