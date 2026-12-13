---
name: vayuos-harness-benchmarker
description: Evaluates `(model_alias, harness_profile)` combinations cleanly via `eval/harness_benchmark.py` and `POST /api/v1/harness/benchmark` to maximize pass@1 while lowering token cost.
---

# VayuOS Harness Benchmarker

1. Evaluate identical benchmark tasks across `bare_model`, `ecc_skills_only`, and `full_vayuos_harness`.
2. Track `pass_rate`, `avg_tokens`, `avg_latency_ms`, and `score_per_dollar`.
3. Compute `harness_lift_pct` and `token_reduction_pct` against bare model baselines before promoting any router or model winner.
