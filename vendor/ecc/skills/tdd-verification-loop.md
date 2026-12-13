# TDD Verification Loop
tags: pytest, uv, verification, tdd, reviewer, implementer

Never claim completion until ruff, mypy, pytest, and native TypeScript tests pass after the final edit.
Keep grading and conformance test mounts strictly read-only outside worker write paths.
Trigger the 2-failure Saga rollback and emit a root-cause Reflexion note upon repeated assertion failure.
