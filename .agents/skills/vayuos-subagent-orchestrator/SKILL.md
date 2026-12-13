---
name: vayuos-subagent-orchestrator
description: Orchestrates least-privilege subagents in VayuOS using AgentFactory OAuth scope intersection, ECC skill caps (k <= 5), and 2-failure Saga rollbacks.
---

# VayuOS Subagent Orchestrator

1. Spawn workers strictly via `AgentFactory.spawn` or `POST /api/v1/agents/spawn` intersecting requested tools with the creator's OAuth scopes.
2. Cap recursion at `max_depth <= 2` and enforce `ttl_hours <= 168.0`.
3. Select at most 5 verified skills per role from `ECCSkillRegistry` (`vendor/ecc/` + builtin skills).
4. Isolate grading suites read-only via `PolarisSandboxRunner` and break loops after 2 consecutive failures with `ReflexionNote` + Saga rollback.
