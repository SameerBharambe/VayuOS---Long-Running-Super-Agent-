# Security Architecture & Policy

**VayuOS** enforces defense-in-depth across untrusted inputs, model tool generation, subagent workspaces, and multi-tenant APIs:

1. **Information-Flow Control (`ontology/taint_tracker.py`):** External payloads are tagged `UNTRUSTED_EXTERNAL`; LLM summaries and staging artifacts conditioned on external data retain `DERIVED_UNTRUSTED` taint and cannot populate privileged write arguments without explicit human sign-off.
2. **Two-Phase Cryptographic Approvals (`ontology/policy_engine.py`, `gateway/hitl_server.py`):** High-risk operations enforce `stage_draft -> signed_commit` bound via single-use HMAC-SHA256 tokens over canonical `(tenant_id, session_id, tool_name, sha256(args), nonce, expires_at)`.
3. **Least-Privilege Scope Intersection (`runtime/agent_factory.py`):** Ephemeral workers intersect requested tools strictly with the creator's OAuth scopes and respect `max_depth <= 2` and bounded TTLs.
4. **Scoped Client Invites (`gateway/invite_auth.py`):** External customer links (`/portal?invite=...`) are HMAC-signed, bound to one `org_id`, stored in `HttpOnly` cookies, and denied access (`403`) to `/workspace`, `/admin`, and internal `/api/v1/*` routes.
5. **Path-Traversal & Terminal Allowlists (`ui/ui_server.py`):** File reads validate canonical resolution strictly within repository roots, and the workspace sandbox executes only explicitly allowlisted diagnostic commands (`blocked_by_policy` for all others).
6. **Quarantined Memory & Read-Only Graders (`memory/quarantine_manager.py`, `runtime/swarm_runner.ts`):** Subagent outputs cannot enter canonical knowledge stores until verification passes, and conformance test directories remain strictly read-only to workers.

## Reporting Vulnerabilities

Please do **not** open public issues for security vulnerabilities or leaked credentials. Contact the repository maintainer directly with reproduction steps, affected component paths, and impact assessment.
