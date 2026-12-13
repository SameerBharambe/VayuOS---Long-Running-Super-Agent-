# Anti-TOCTOU Approval Tokens

Every mutating or financial action binds a single-use HMAC-SHA256 commit token directly over `(tenant_id, session_id, tool_name, sha256(canonical_args), nonce, expires_at)`.

1. Stage the draft payload cleanly and display a plain Before/After diff to the user.
2. Verify token signature, expiry, and argument digest atomically before commit.
3. Dispatch a Temporal `approval_decision` signal and log immutable proof for 1-click Undo.
