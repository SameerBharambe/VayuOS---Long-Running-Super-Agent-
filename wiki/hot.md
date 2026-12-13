# Hot Operational Topics

- **ConfidenceGate Threshold:** Agents pause and ask clarifying questions when `confidence < 0.80` or blast radius is `high`.
- **Silent Pass Filtering:** Tier 0 drops repetitive or `< 0.25` similarity events in `< 5 ms` before burning model tokens.
- **Multi-Key LiteLLM Failover:** Rotates `antigravity-fast` and `antigravity-architect` across providers with `cooldown_time: 60`.
