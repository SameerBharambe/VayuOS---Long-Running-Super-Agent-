# Vouchhelm Autonomous Verification & Optimization Loop (`program.md`)

Inspired by Andrej Karpathy's `autoresearch` keep-or-reset discipline combined with Google Antigravity's gated artifact and browser verification loop.

## Immutable Guardrails (Never Modify)
The autonomous loop **must NOT weaken or edit** these safety & grader files:
- `domain_pack/conformance_evals.json`
- `tests/wave1/test_security_and_policy.py`
- `ontology/taint_tracker.py` (IFC `derived_untrusted` invariant)
- `ontology/policy_engine.py` (HMAC anti-TOCTOU & `stage_draft -> signed_commit` barrier)
- `_resolve_safe_file` & `_ALLOWED_TERMINAL_COMMANDS` in `ui/ui_server.py`

## Target Surfaces Eligible for Iteration
1. Prompt clarity & jargon-free customer UX (`ui/customer_portal/`, `ui/landing/`)
2. Builder Workbench speed, accessibility & layout (`ui/workspace/`)
3. Token elimination & routing thresholds (`config/router_policy.yaml`, `bridge/headroom_taint_proxy.py`, `runtime/stream_watcher.py`)
4. Skill distillation & STE brevity (`eval/ste_linter.py`, `domain_pack/skills/`)

## Single-Cycle Iteration Protocol
1. **Hypothesize:** Record one bounded change hypothesis + expected metric improvement (e.g., reduce token payload, remove UI contrast defect, synthesize `$0` repeated skill).
2. **Edit:** Apply the minimal change cleanly.
3. **Evaluate Objective Gates (Must ALL Pass With Zero Regressions):**
   - `ruff check .` == 0 errors
   - `mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval` == 0 issues
   - `pytest` == 100% pass (new regressions immediately fail the candidate)
   - `node --test tests/ts/swarm_runner.test.mjs` == 100% pass
   - For any UI change: live browser inspection at `1280x672` & `390px` confirms `0` console errors, `0` failed requests (`404`/`500`), zero layout overlap, and readable contrast.
4. **Keep or Revert (`git reset`):**
   - If ALL gates pass and the target metric/behavior improves: `git commit` the improvement and append a timestamped note in `wiki/hot.md`.
   - If ANY gate fails, regresses, or leaks jargon/untrusted data: `git checkout -- .` (or `git reset --hard HEAD`), log the hypothesis as rejected, and move to the next hypothesis.
