# Contributing to VayuOS

## Engineering Standards

1. **Typed & Checked Across Both Runtimes:**
   * Python (`>= 3.12`) code must use strict Pydantic v2 models (`ConfigDict(extra="forbid")` on request/response payloads) and explicit type annotations.
   * TypeScript code in `runtime/` and `ui/` must pass strict `tsc --noEmit` without non-erasable syntax.
2. **UI & Design Hygiene:**
   * Keep the customer-facing `/portal` surface free of internal cryptographic or protocol jargon.
   * Preserve the token system defined in [ui/figma.tokens.json](ui/figma.tokens.json) and zero-slop rules in [ui/design_plan.md](ui/design_plan.md).
3. **Immutable Guardrails:**
   * Never weaken policy refusal tests, `taint_tracker.py` IFC invariants, `_resolve_safe_file` path-traversal guards, or `domain_pack/conformance_evals.json` checks.

## Mandatory Pre-PR Verification Gates

Every pull request must pass all checks locally before pushing:

```bash
ruff check .
mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval
pytest
npx tsc --noEmit
node --test tests/ts/swarm_runner.test.mjs
```
