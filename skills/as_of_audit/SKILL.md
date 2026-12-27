---
name: as_of_audit
description: Point-in-time citation-grounded audit checklist for memory answers.
allowed_plugins: [as_of_retrieval, memory_act, memory_reflect]
read_only: true
---

# As-Of Audit

Use this playbook to audit an answer against the evidence that existed at a fixed point in time.

1. Run `as_of_retrieval` with an explicit `as_of` timestamp, the tenant id, and a small `limit`.
2. Confirm every returned entry or edge has a `citation_ref` with a stable `source_id`.
3. Run `memory_act` with the retrieved entries and citations. Do not add facts from outside the payload.
4. Run `memory_reflect` and require `grounded: true` before treating the answer as final.
5. If the answer abstains, keep the abstention. Do not retry with a wider time window without noting the change.
6. Report the trace id, the `as_of` timestamp, and the citation ids that support each claim.
7. Never run write plugins during an audit. This skill is read-only.
