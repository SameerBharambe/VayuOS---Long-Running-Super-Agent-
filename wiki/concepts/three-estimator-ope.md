# Three-Estimator Off-Policy Evaluation (`DM + DR + SNIPS`)

Policies promote from human-reviewed drafts to autonomous execution only when:

1. Cross-family judge agreement reaches `>= 0.92` across `>= 50` verified runs.
2. Direct Method (`DM`), Doubly Robust (`DR`), and Self-Normalized IPS (`SNIPS`) all stay within `< 3%` error against legacy ground truth.
3. Repeated `>= 3`-run trajectories distill into `$0`, `0 ms` deterministic Python skills inside `domain_pack/skills/`.
