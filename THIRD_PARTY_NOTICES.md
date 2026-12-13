# Third-Party Notices & Attributions

**VayuOS** (`Copyright (c) 2026 Sameer Bharambe`, licensed under [MIT](LICENSE)) incorporates or depends on the following open-source libraries, typography, and protocol specifications:

## Python Runtime & Tooling Dependencies

| Package | License / SPDX | Usage in VayuOS |
| :--- | :--- | :--- |
| `fastapi` | `MIT` | Unified ASGI web & API gateway (`gateway/`, `ui/`) |
| `pydantic` | `MIT` | Typed schema validation (`extra="forbid"`, ontology models) |
| `pyyaml` | `MIT` | Domain charter, manifest, router & budget configuration parsing |
| `uvicorn` | `BSD-3-Clause` | Local and container ASGI HTTP server |
| `httpx` | `BSD-3-Clause` | HTTP client & ASGI `TestClient` transport |
| `cryptography` | `Apache-2.0 OR BSD-3-Clause` | Cryptographic primitives & signing helpers |
| `opentelemetry-api` | `Apache-2.0` | OTel trace span propagation across MCP & gateway |
| `pytest` (dev) | `MIT` | Automated verification waves and E2E conformance tests |
| `ruff` (dev) | `MIT` | Python linter and style verification |
| `mypy` (dev) | `MIT` | Static type checking across all Python packages |

## TypeScript / Node Tooling Dependencies

| Package | License / SPDX | Usage in VayuOS |
| :--- | :--- | :--- |
| `typescript` | `Apache-2.0` | Strict TypeScript type checking (`tsc --noEmit`) |
| `@types/node` | `MIT` | Node.js standard library type definitions |

## UI Typography (Google Fonts CDN)

* **Instrument Serif** — SIL Open Font License 1.1 (`OFL-1.1`)
* **IBM Plex Sans** — SIL Open Font License 1.1 (`OFL-1.1`)
* **JetBrains Mono** — SIL Open Font License 1.1 (`OFL-1.1`)

## External Protocol & Pattern Attributions

* **Model Context Protocol (MCP):** Open specification for tool & resource integration (`.mcp.json`, `bridge/mcp_rpc_server.py`).
* **Curated ECC Skill & Hook Format:** Structured role skills and session-cap hook format in [vendor/ecc/](vendor/ecc/NOTICE.md).
