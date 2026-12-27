---
name: trace_integrity
description: Verify hash-chained VayuOS traces with runtime.trace_verifier.
allowed_plugins: [as_of_retrieval, memory_reflect]
read_only: true
---

# Trace Integrity

Use this playbook to confirm that an execution trace was not changed after it was recorded.

1. Locate the trace JSONL file, or resolve the trace id from `VAYUOS_TRACE_DIR` (`~/.vayuos/traces`).
2. Run the verifier:

   ```bash
   python -m runtime.trace_verifier <trace_file_or_id> --json
   ```

3. Exit code `0` means every step hash and signature is valid. Exit code `1` means tampering or missing data.
4. If the report is invalid, record `broken_at_step` and `reason` before taking any other action.
5. Do not edit, reorder, or rewrite trace JSONL lines. Signing keys stay on local disk with mode `0600` and are never committed.
6. For Ghost Mode sessions, verify the trace from memory with `verify_trace_chain(steps, signer=...)` because nothing is written to disk.
