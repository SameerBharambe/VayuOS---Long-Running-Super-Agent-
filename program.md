# VayuOS Autonomous Verification & Optimization Loop (`program.md`)

Inspired by Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) keep-or-revert discipline (fixed budget, one editable surface, append-only results ledger, keep only what the measurement proves) combined with Google Antigravity's gated artifact and browser verification loop.

Adopted autoresearch patterns (no external framework):
- **One fixed oracle:** the six verification gates below. A change stays only if every gate passes with the same or better score.
- **Append-only ledger:** every cycle appends one row to [`results.tsv`](results.tsv): `cycle`, `commit`, `decision` (`keep` / `revert`), `pytest`, `ruff`, `mypy`, `tsc`, `node`, `golden`, `note`. Never edit or delete earlier rows.
- **Bounded experiment:** one hypothesis, one minimal edit set, one full gate run, then commit or revert.
- **Human edits the loop, not the code:** change this file to steer future cycles instead of steering each edit by hand.

## Immutable Guardrails (Never Modify)
The autonomous loop **must NOT weaken or edit** these safety & grader files:
- `domain_pack/conformance_evals.json`
- `tests/wave1/test_security_and_policy.py`
- `ontology/taint_tracker.py` (IFC `derived_untrusted` invariant)
- `ontology/policy_engine.py` (HMAC anti-TOCTOU & `stage_draft -> signed_commit` barrier)
- `eval/agent_golden_eval.py` thresholds (`1.0` for overall and each category)
- `_resolve_safe_file` & `_ALLOWED_TERMINAL_COMMANDS` in `ui/ui_server.py`
- `LocalServerGuard` loopback bind, Host check, and bearer-token rules

## Target Surfaces Eligible for Iteration
1. Prompt clarity & jargon-free customer UX (`ui/customer_portal/`, `ui/landing/`)
2. Agent Console and Builder Workbench speed, accessibility & layout (`ui/operator_console/`, `ui/agent_console/`, `ui/workspace/`)
3. Token elimination & routing thresholds (`config/router_policy.yaml`, `serving/local_openai.py`, `runtime/model_router.py`, `runtime/stream_watcher.py`)
4. Skill distillation & STE brevity (`eval/ste_linter.py`, `domain_pack/skills/`)
5. Local-first serving and privacy hardening (`serving/`, `runtime/local_server_guard.py`, `Dockerfile`, `docker-compose.yml`)

## Single-Cycle Iteration Protocol
1. **Hypothesize:** Record one bounded change hypothesis + expected metric improvement (e.g., remove a UI contrast defect, lower trace payload size, shorten a slow path).
2. **Edit:** Apply the minimal change cleanly on a branch or the working tree.
3. **Evaluate Objective Gates (Must ALL Pass With Zero Regressions):**
   - Gate 1: `PATH="$PWD/.venv/bin:$PATH" .venv/bin/pytest -q` == 0 failures
   - Gate 2: `.venv/bin/ruff check .` == 0 errors
   - Gate 3: `.venv/bin/mypy domain_pack compliance billing ontology ingest gateway ui bridge runtime memory serving eval` == 0 issues
   - Gate 4: `npx tsc --noEmit` == 0 errors
   - Gate 5: `node --test tests/ts/swarm_runner.test.mjs` == 3/3 pass
   - Gate 6: `PATH="$PWD/.venv/bin:$PATH" .venv/bin/python eval/agent_golden_eval.py` == exit 0 with every category at `1.0`
   - For any UI change: live browser inspection at `1280x672` & `390px` confirms `0` console errors, `0` failed requests (`404`/`500`), zero layout overlap, and readable contrast. If no browser is available, record `skipped` in the ledger note.
4. **Keep or Revert:**
   - If ALL gates pass and the target metric/behavior improves: `git commit` the improvement, append a `keep` row to `results.tsv`, and append a timestamped note in `wiki/hot.md`.
   - If ANY gate fails, regresses, or leaks jargon/untrusted data: `git checkout -- .` (or `git reset --hard HEAD`), append a `revert` row with the exact failing gate, and move to the next hypothesis.

## 3-Strike Rule
If one subtask fails three consecutive cycles, stop that subtask, revert only its uncommitted edits, record the exact error in the ledger note, and move to the next hypothesis.
