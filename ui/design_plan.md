# Verifiable Agent OS (v7) — Anti-Slop 3-Surface Design Specification

## 1. Visual System & Anti-Slop Invariants

This specification enforces Joanna Stoffregen's non-AI-slop discipline across every public, customer, and operator surface:

- **Zero purple/violet gradients**: No `#7c3aed`, `#8b5cf6`, `#a855f7`, or neon glow washes anywhere in HTML, CSS, or JS.
- **Zero generic identical 3-card grids**: All layouts use editorial asymmetry (`1.35fr 0.85fr`, `1.6fr 1fr`, vertical layered bands, or single-column workspaces) rather than uniform 3-column feature boxes.
- **Zero fabricated customer logos or fake reviews**: No invented enterprise logo walls, synthetic testimonials, or star ratings. Only verifiable system primitives, deterministic metrics, and live API contracts.
- **1px architectural hairlines**: Depth is communicated through surface contrast and `1px` borders rather than heavy blurred drop shadows.

## 2. Color Tokens (5 Cohesive Colors)

| Token | Hex | Semantic Role |
| :--- | :--- | :--- |
| `--color-alabaster` | `#F6F4EF` | Primary warm paper canvas and reading surface |
| `--color-obsidian` | `#141619` | Primary ink, high-contrast ledger panels, typographic anchor |
| `--color-slate` | `#525B66` | Secondary metadata, hairline rules, axis labels |
| `--color-teal` | `#0E7490` | Precision primary action, verified/approved state, OPE pass |
| `--color-amber` | `#B45309` | HITL gated caution, escalation state, threshold hold |

## 3. Typography System

- **Display Font**: `Instrument Serif` (editorial headlines, plane titles, calm section anchors)
- **Body Font**: `IBM Plex Sans` (workspace copy, `ASD-STE100` simplified bullets, controls)
- **Monospace Font**: `JetBrains Mono` (HMAC nonces, workflow IDs, OPE estimators, trace IDs, file paths)

## 4. Surface Architecture & Single Focal Interaction

### Surface 1: Public Landing (`/` — `ui/landing/`)
- **Aesthetic Reference**: `premotio.com` kinetic display typography paired with `seasats.com` calm autonomous-systems layered scroll bands.
- **Single Focal Interaction**: Stepping/scrolling through the **7-Plane Verifiable Agent OS Architecture** rail (`01 Zero-Trust Gateway` through `07 Karpathy LLM Wiki & Radar`) with an `IntersectionObserver`-driven layer inspector.
- **Motion Gate**: Kinetic headline cycling and scroll reveals are strictly gated by `window.matchMedia('(prefers-reduced-motion: reduce)')` and CSS `@media (prefers-reduced-motion: reduce)`.

### Surface 2: Customer Portal (`/portal` — `ui/customer_portal/`)
- **Aesthetic Reference**: Minimalist Linear / Super-Brain workspace with low visual noise.
- **Single Focal Interaction**: **5-Bullet `80% ASD-STE100` 1-Tap Approval Cards** bound to `/approvals/request` and `/approvals/decide` anti-TOCTOU HMAC-SHA256 tokens.
- **Supporting Elements**:
  - Single-sentence coworker goal bar that stages gated execution requests.
  - 1-click OAuth least-privilege scope pills (`read:ledger`, `write:drafts`, `exec:sandbox`, `hitl:remittance`).
  - Calm verified outcome feed using crisp Kowalski-style micro-interactions (`120ms` state border and badge transitions; zero heavy scroll choreography).

### Surface 3: Operator Console (`/admin` — `ui/operator_console/`)
- **Aesthetic Reference**: High-density mission control for policy verification and research triage.
- **Single Focal Interaction**: **Weekly 5-Card Research Swipe Deck** wired to `/radar/swipe` (`right` = approve, `up` = escalate, `left` = reject, max 5 cards per week).
- **Supporting Elements**:
  - **Autonomy Promotion Meters**: Dual-gate verification requiring `>= 0.92` success rate over `>= 50` runs AND 3-estimator OPE pass (`IPS`, `DR`, `DM`).
  - **`Langfuse` Trace Inspector Links**: Direct deep-links to execution spans, token cost, and verification status.
  - **`Karpathy LLM Wiki` Browser**: Structured reader for `wiki/index.md`, `wiki/hot.md`, and `wiki/concepts/`.

## 5. Responsive Breakpoints & Accessibility

- **Mobile (`390px` / `<= 640px`)**: Single-column vertical flow, 44px minimum tap targets, condensed mono metadata, sticky top navigation bar.
- **Desktop (`>= 1440px`)**: `1320px` centered measure with asymmetric `1.35fr / 0.85fr` and `1.55fr / 1fr` editorial splits and generous breathing room.
- **Reduced Motion**: `@media (prefers-reduced-motion: reduce)` suppresses all CSS transitions/animations, and JS checks `window.matchMedia('(prefers-reduced-motion: reduce)').matches` before initializing kinetic timers or scroll observers.
