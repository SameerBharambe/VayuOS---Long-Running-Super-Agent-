---
name: vayuos-ui-verifier
description: Verifies VayuOS UI routes (`/`, `/portal`, `/workspace`, `/admin`) across desktop and mobile viewports with zero console/404 errors and Figma parity.
---

# VayuOS Live UI & Figma Verification Skill

1. Verify `ruff`, `mypy`, `pytest`, and `node --test tests/ts/swarm_runner.test.mjs` pass before launching live UI QA.
2. Start `uvicorn gateway.main:create_os_app --factory --host 127.0.0.1 --port 8000` and inspect `/`, `/portal`, `/workspace`, `/admin` in a real browser.
3. Assert 0 console errors, 0 failed network requests, legible Before/After contrast, and clean right-column Side Assistant docking.
4. Keep tokens and surfaces synced with Figma file `sjaUU18qsKs83Vu1NwHOzQ`.
