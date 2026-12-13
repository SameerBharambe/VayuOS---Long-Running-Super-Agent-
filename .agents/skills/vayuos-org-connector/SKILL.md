---
name: vayuos-org-connector
description: Scopes VayuOS Customer Portal (`/portal`) apps and MCP auth dynamically per organization so customers never see unused tools or internal protocol jargon.
---

# VayuOS Org-Adaptive Connector Skill

1. Keep `/portal` completely free of internal terminology (`TOCTOU`, `ASD-STE100`, `nonce`, `OPE`, `CaMeL`).
2. Render only MCP apps connected to the active organization (`GET /org/profiles`) and display clear `Read-Only` vs `Drafts allowed` trust labels.
3. Require interactive OAuth connect (`POST /workspace/mcps/auth`) when an org app shows `Sign in required`.
4. Pair every decision card with Before/After diffs, *"Why we prepared this"* reasoning, and 1-click Undo.
