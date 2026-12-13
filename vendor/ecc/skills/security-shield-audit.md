# Security Shield & CaMeL IFC Audit
tags: security, agentshield, camel, taint, reviewer

Audit third-party domain packs, tool schemas, and skills before promotion.
Reject untrusted_external and derived_untrusted arguments from privileged write sinks unless human-signed.
Verify single-use HMAC-SHA256 commit tokens bind canonical tool arguments and nonce cleanly.
