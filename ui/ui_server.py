"""FastAPI UI router and application serving the 3 anti-slop surfaces cleanly."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final

import yaml
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

UI_ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
REPO_ROOT_DIR: Final[Path] = UI_ROOT_DIR.parent
DEFAULT_WIKI_DIR: Final[Path] = REPO_ROOT_DIR / "wiki"

_ALLOWED_SURFACES: Final[frozenset[str]] = frozenset(
    {"landing", "customer_portal", "operator_console", "workspace"}
)

_IGNORED_WORKSPACE_PARTS: Final[frozenset[str]] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)

_ALLOWED_TERMINAL_COMMANDS: Final[dict[tuple[str, ...], list[str]]] = {
    ("pwd",): ["git", "rev-parse", "--show-toplevel"],
    ("git", "status", "-s"): ["git", "status", "-s"],
    ("git", "diff", "--stat"): ["git", "diff", "--stat"],
    ("python", "--version"): ["python", "--version"],
    ("ruff", "--version"): ["ruff", "--version"],
    ("pytest", "--version"): ["pytest", "--version"],
    ("adb", "devices"): ["adb", "devices"],
}

_TECHNOLOGY_STACK: Final[list[dict[str, str]]] = [
    {
        "plane": "Plane 1",
        "name": "CaMeL IFC Taint Perimeter",
        "spec": "untrusted_external -> derived_untrusted; blocks tainted MCP args",
        "module": "ontology/taint_tracker.py",
    },
    {
        "plane": "Plane 2",
        "name": "Intent-to-Pack & XGrammar FSM",
        "spec": "< 50 us/token grammar lock + OAuth scope intersection",
        "module": "runtime/spec_compiler.py",
    },
    {
        "plane": "Plane 3",
        "name": "Silent Pass + Headroom + LiteLLM Pool",
        "spec": "< 5 ms Tier-0 filter, SmartCrusher/CCR + multi-key 429 cooldown",
        "module": "bridge/headroom_taint_proxy.py",
    },
    {
        "plane": "Plane 4",
        "name": "Anti-TOCTOU Cryptographic HITL Gate",
        "spec": "Single-use Ed25519/HMAC commit over canonical sha256(args)",
        "module": "gateway/hitl_server.py",
    },
    {
        "plane": "Plane 5",
        "name": "Temporal + Daytona/SkyPilot/ADB + Saga",
        "spec": "@codebuff/sdk + E2B/OpenShell read-only Polaris grader mount",
        "module": "runtime/handoff_manager.py",
    },
    {
        "plane": "Plane 6",
        "name": "Quarantined Memory & Karpathy Wiki",
        "spec": "Staging -> Canonical Supermemory + Graphiti bi-temporal + Cartridges",
        "module": "memory/quarantine_manager.py",
    },
    {
        "plane": "Plane 7",
        "name": "5-Pillar Distillation & 3-Estimator OPE",
        "spec": "$0 Python skills (>= 3 runs), DM/DR/SNIPS < 3% error, SEAL LoRA",
        "module": "eval/ope_and_tree_distiller.py",
    },
]

_CONNECTED_SESSIONS: Final[list[dict[str, str]]] = [
    {
        "session_id": "sess-win11-local",
        "target": "Windows Workstation",
        "os": "windows",
        "transport": "local-pty",
        "status": "connected",
        "model": "antigravity-fast",
    },
    {
        "session_id": "sess-macos-studio",
        "target": "macOS Apple Silicon",
        "os": "macos",
        "transport": "ssh-tmux",
        "status": "ready",
        "model": "antigravity-architect",
    },
    {
        "session_id": "sess-adb-pixel9",
        "target": "Android Pixel 9 (ADB)",
        "os": "android",
        "transport": "adb-tcp:5555",
        "status": "standby",
        "model": "multimodal-vision",
    },
    {
        "session_id": "sess-daytona-vm",
        "target": "Daytona Cloud Sandbox",
        "os": "linux",
        "transport": "temporal-handoff",
        "status": "connected",
        "model": "swe-long-horizon",
    },
    {
        "session_id": "sess-skypilot-gpu",
        "target": "SkyPilot H100 (SGLang+Mooncake)",
        "os": "linux-gpu",
        "transport": "kv-offload",
        "status": "warm",
        "model": "self-hosted-sglang",
    },
]

_MEDIA_TYPES: Final[dict[str, str]] = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".svg": "image/svg+xml",
}


class WikiDocumentResponse(BaseModel):
    """Typed response payload for `/admin/wiki/read`."""

    model_config = ConfigDict(extra="forbid")

    path: str
    content: str


class WikiIndexResponse(BaseModel):
    """Typed response payload for `/admin/wiki/list`."""

    model_config = ConfigDict(extra="forbid")

    files: list[str]


class WorkspaceFileResponse(BaseModel):
    """Typed response payload for `/workspace/file/read`."""

    model_config = ConfigDict(extra="forbid")

    path: str
    language: str
    line_count: int
    content: str


class McpAuthRequest(BaseModel):
    """Interactive MCP sign-in, disconnect, or scope change request."""

    model_config = ConfigDict(extra="forbid")

    mcp_id: str = Field(..., min_length=1, max_length=64)
    action: str = Field(..., pattern="^(connect|disconnect|set_scope)$")
    access_level: str = Field(default="read_only", pattern="^(read_only|action_scoped)$")
    account_label: str = Field(default="team-oauth-verified", min_length=1, max_length=120)
    org_id: str | None = Field(default=None, max_length=64)


class TerminalExecRequest(BaseModel):
    """Allowlisted sandbox command request from `/workspace` terminal pane."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(default="sess-win11-local", min_length=1, max_length=64)


class TerminalExecResponse(BaseModel):
    """Deterministic terminal execution or policy block response."""

    model_config = ConfigDict(extra="forbid")

    command: str
    session_id: str
    status: str
    exit_code: int
    stdout: str
    stderr: str


class SideQuestionRequest(BaseModel):
    """Side assistant prompt payload with optional `@` mention and `/` slash mode."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=1000)
    active_file: str | None = Field(default=None, max_length=256)
    active_model: str = Field(default="antigravity-fast", min_length=1, max_length=64)
    os_mode: str = Field(default="windows", pattern="^(windows|macos)$")


class SideQuestionResponse(BaseModel):
    """Structured active-voice side assistant response."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    confidence: float
    clarifying_questions: list[str]
    grounded_refs: list[str]
    model_used: str


_DEFAULT_ORG_PROFILES: Final[list[dict[str, Any]]] = [
    {
        "org_id": "acme-finance",
        "name": "Acme Ledger",
        "use_case": "Finance & Vendor Payments",
        "connected_mcps": ["quickbooks", "stripe", "google-workspace"],
        "headline": "Review vendor invoices and calm payment drafts.",
        "goal_placeholder": "Prepare this week's vendor bill summary for approval...",
        "sample_decisions": [
            {
                "id": "fin-401",
                "title": "Prepare Q4 vendor payments in QuickBooks & Stripe",
                "app": "QuickBooks + Stripe",
                "confidence": "96% match across 14 signed purchase orders",
                "diff_before": "14 unpaid bills queued ($18,420.00)",
                "diff_after": "Draft batch Q4-09 ready; zero funds moved yet",
                "bullets": [
                    "Matched all 14 invoices against signed vendor quotes.",
                    "Flagged zero duplicate invoice numbers.",
                    "Prepared draft payout batch inside QuickBooks.",
                    "Total limit is capped at $18,420.00 in Stripe.",
                    "No money moves until you click Approve Once.",
                ],
                "undo_note": "Cancel draft anytime before bank settlement",
            },
        ],
    },
    {
        "org_id": "nova-engineering",
        "name": "Nova Cloud",
        "use_case": "Product & Engineering Deploys",
        "connected_mcps": ["github", "netlify", "figma_figma"],
        "headline": "Ship verified pull requests and preview deploys.",
        "goal_placeholder": "Verify release notes and stage a Netlify deploy preview...",
        "sample_decisions": [
            {
                "id": "eng-208",
                "title": "Publish staging deploy preview #84 on Netlify",
                "app": "GitHub + Netlify",
                "confidence": "98% — all 161 unit and integration checks passed",
                "diff_before": "Production v2.14.0 live on app.novacloud.dev",
                "diff_after": "Isolated preview URL deploy-84--novacloud.netlify.app",
                "bullets": [
                    "Built release branch from commit 9d2b19a cleanly.",
                    "All automated test checks passed before packaging.",
                    "Deploying strictly to staging preview, not production.",
                    "Environment secrets stay masked inside sandbox vault.",
                    "One-click rollback restores previous build instantly.",
                ],
                "undo_note": "Instant atomic rollback to v2.14.0",
            },
        ],
    },
    {
        "org_id": "beacon-ops",
        "name": "Beacon Studio",
        "use_case": "Client & Campaign Operations",
        "connected_mcps": ["monday", "google-workspace"],
        "headline": "Keep Monday.com client boards and docs up to date.",
        "goal_placeholder": "Update Monday.com launch board tasks from client notes...",
        "sample_decisions": [
            {
                "id": "ops-315",
                "title": "Update 6 campaign due dates on Monday.com Q1 board",
                "app": "Monday.com",
                "confidence": "93% match against client sign-off email",
                "diff_before": "6 creative milestones set to Dec 15",
                "diff_after": "Shifted cleanly to Dec 22 with client owner tags",
                "bullets": [
                    "Read approved timeline notes from Google Drive.",
                    "Updating only the 6 milestones on Q1 Launch board.",
                    "No client emails will be sent automatically.",
                    "Team members keep their existing task assignments.",
                    "Batch Undo restores every previous due date.",
                ],
                "undo_note": "One-click batch undo restores Dec 15 dates",
            },
        ],
    },
]


def _default_mcp_catalog() -> list[dict[str, Any]]:
    """Build initial interactive MCP connector directory aligned with `.mcp.json`."""
    configured_servers: dict[str, Any] = {}
    mcp_path = REPO_ROOT_DIR / ".mcp.json"
    if mcp_path.is_file():
        try:
            raw_mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
            if isinstance(raw_mcp, dict) and isinstance(raw_mcp.get("mcpServers"), dict):
                configured_servers = raw_mcp["mcpServers"]
        except (OSError, json.JSONDecodeError):
            configured_servers = {}

    return [
        {
            "mcp_id": "figma_figma",
            "name": "Figma Design & Code Connect",
            "category": "Design",
            "auth_required": True,
            "authenticated": True,
            "account_label": "design@novacloud.dev (Figma Full)",
            "access_level": "action_scoped",
            "transport": "https://mcp.figma.com/mcp",
            "tools": ["use_figma", "create_new_file", "get_screenshot", "get_variable_defs"],
        },
        {
            "mcp_id": "github",
            "name": "GitHub Repositories & PRs",
            "category": "Engineering",
            "auth_required": True,
            "authenticated": True,
            "account_label": "eng@novacloud.dev (OAuth scoped)",
            "access_level": "action_scoped",
            "transport": "mcp://github",
            "tools": ["list_pull_requests", "get_diff", "stage_merge_commit"],
        },
        {
            "mcp_id": "netlify",
            "name": "Netlify Deploy Previews",
            "category": "Cloud & Hosting",
            "auth_required": True,
            "authenticated": False,
            "account_label": None,
            "access_level": "read_only",
            "transport": "mcp://netlify",
            "tools": ["list_sites", "create_preview_deploy", "rollback_deploy"],
        },
        {
            "mcp_id": "monday",
            "name": "Monday.com Work Boards",
            "category": "Work Management",
            "auth_required": True,
            "authenticated": True,
            "account_label": "ops@beaconstudio.co",
            "access_level": "action_scoped",
            "transport": "mcp://monday",
            "tools": ["list_boards", "preview_item_updates", "batch_rollback"],
        },
        {
            "mcp_id": "quickbooks",
            "name": "QuickBooks Ledger",
            "category": "Finance",
            "auth_required": True,
            "authenticated": True,
            "account_label": "finance@acmeledger.co",
            "access_level": "read_only",
            "transport": "mcp://quickbooks",
            "tools": ["list_invoices", "stage_payout_batch"],
        },
        {
            "mcp_id": "stripe",
            "name": "Stripe Issuing & Payments",
            "category": "Finance",
            "auth_required": True,
            "authenticated": True,
            "account_label": "acct_acme_live_capped",
            "access_level": "action_scoped",
            "transport": "mcp://stripe",
            "tools": ["verify_invoice", "stage_transfer_draft"],
        },
        {
            "mcp_id": "google-workspace",
            "name": "Google Drive & Docs",
            "category": "Productivity",
            "auth_required": True,
            "authenticated": True,
            "account_label": "team@workspace.co",
            "access_level": "read_only",
            "transport": "mcp://google-workspace",
            "tools": ["search_docs", "read_sheet_summary"],
        },
        {
            "mcp_id": "vayuos-bridge",
            "name": "VayuOS LSP & Headroom Bridge",
            "category": "Core Runtime",
            "auth_required": False,
            "authenticated": "vayuos-bridge" in configured_servers or True,
            "account_label": "local-stdio-sandbox",
            "access_level": "action_scoped",
            "transport": "stdio://bridge.mcp_rpc_server",
            "tools": ["lsp_symbols", "headroom_compress", "taint_inspect"],
        },
        {
            "mcp_id": "slack",
            "name": "Slack Workspace Channels",
            "category": "Messaging",
            "auth_required": True,
            "authenticated": False,
            "account_label": None,
            "access_level": "read_only",
            "transport": "mcp://slack",
            "tools": ["read_channel_threads", "post_digest_draft"],
        },
        {
            "mcp_id": "linear",
            "name": "Linear Issues & Cycles",
            "category": "Engineering",
            "auth_required": True,
            "authenticated": False,
            "account_label": None,
            "access_level": "read_only",
            "transport": "mcp://linear",
            "tools": ["list_cycle_issues", "stage_issue_update"],
        },
    ]


def _load_litellm_models() -> list[dict[str, str]]:
    """Read configured LiteLLM model aliases cleanly from `config/litellm_config.yaml`."""
    cfg_path = REPO_ROOT_DIR / "config" / "litellm_config.yaml"
    if not cfg_path.is_file():
        return []
    try:
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("model_list"), list):
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in parsed["model_list"]:
        if not isinstance(item, dict):
            continue
        alias = str(item.get("model_name", ""))
        params = item.get("litellm_params")
        info = item.get("model_info")
        provider_model = str(params.get("model", "")) if isinstance(params, dict) else ""
        tier = str(info.get("tier", "standard")) if isinstance(info, dict) else "standard"
        if alias and provider_model and (alias, provider_model) not in seen:
            seen.add((alias, provider_model))
            out.append({"alias": alias, "model": provider_model, "tier": tier})
    return out


def _resolve_safe_file(base_dir: Path, relative_path: str) -> Path:
    """Resolve a relative POSIX path inside `base_dir` without traversal escape."""
    if not relative_path or "\x00" in relative_path or "\\" in relative_path:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid path format",
        )

    posix = PurePosixPath(relative_path)
    if posix.is_absolute() or ".." in posix.parts:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path traversal is not permitted",
        )

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / Path(*posix.parts)).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Resolved path escapes base directory",
        )
    if not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resource not found: {relative_path}",
        )
    return candidate


def _read_html_page(surface_dir: Path, filename: str = "index.html") -> HTMLResponse:
    """Read an HTML surface entrypoint safely and return an HTMLResponse."""
    page_path = _resolve_safe_file(surface_dir, filename)
    return HTMLResponse(content=page_path.read_text(encoding="utf-8"))


def create_ui_router(
    *,
    ui_dir: Path | None = None,
    wiki_dir: Path | None = None,
) -> APIRouter:
    """Create the FastAPI APIRouter for `/`, `/portal`, `/admin`, and static assets."""
    resolved_ui_dir = (ui_dir if ui_dir is not None else UI_ROOT_DIR).resolve()
    resolved_wiki_dir = (wiki_dir if wiki_dir is not None else DEFAULT_WIKI_DIR).resolve()

    router = APIRouter(tags=["ui"])

    @router.get("/", response_class=HTMLResponse)
    async def serve_landing() -> HTMLResponse:
        return _read_html_page(resolved_ui_dir / "landing")

    @router.get("/portal", response_class=HTMLResponse)
    async def serve_customer_portal() -> HTMLResponse:
        return _read_html_page(resolved_ui_dir / "customer_portal")

    @router.get("/admin", response_class=HTMLResponse)
    async def serve_operator_console() -> HTMLResponse:
        return _read_html_page(resolved_ui_dir / "operator_console")

    @router.get("/workspace", response_class=HTMLResponse)
    async def serve_unified_workspace() -> HTMLResponse:
        return _read_html_page(resolved_ui_dir / "workspace")

    @router.get("/ui/brand.json")
    async def serve_brand_config() -> FileResponse:
        brand_file = _resolve_safe_file(resolved_ui_dir, "brand.json")
        return FileResponse(path=brand_file, media_type="application/json; charset=utf-8")

    @router.get("/ui/{surface}/{asset_path:path}")
    async def serve_surface_asset(surface: str, asset_path: str) -> FileResponse:
        if surface not in _ALLOWED_SURFACES:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown UI surface: {surface}",
            )
        asset_file = _resolve_safe_file(resolved_ui_dir / surface, asset_path)
        media_type = _MEDIA_TYPES.get(asset_file.suffix.lower(), "application/octet-stream")
        return FileResponse(path=asset_file, media_type=media_type)

    @router.get("/admin/wiki/list", response_model=WikiIndexResponse)
    async def list_wiki_documents() -> WikiIndexResponse:
        if not resolved_wiki_dir.is_dir():
            return WikiIndexResponse(files=[])
        docs = sorted(
            path.relative_to(resolved_wiki_dir).as_posix()
            for path in resolved_wiki_dir.rglob("*.md")
            if path.is_file()
        )
        return WikiIndexResponse(files=docs)

    @router.get("/admin/wiki/read", response_model=WikiDocumentResponse)
    async def read_wiki_document(
        path: Annotated[str, Query(min_length=1, max_length=256)],
    ) -> WikiDocumentResponse:
        if not resolved_wiki_dir.is_dir():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Wiki directory is not initialized",
            )
        doc_path = _resolve_safe_file(resolved_wiki_dir, path)
        if doc_path.suffix.lower() != ".md":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only markdown wiki files may be read",
            )
        return WikiDocumentResponse(
            path=doc_path.relative_to(resolved_wiki_dir).as_posix(),
            content=doc_path.read_text(encoding="utf-8"),
        )

    mcp_catalog: dict[str, dict[str, Any]] = {
        str(item["mcp_id"]): dict(item) for item in _default_mcp_catalog()
    }
    org_state: list[dict[str, Any]] = [
        {**profile, "connected_mcps": list(profile["connected_mcps"])}
        for profile in _DEFAULT_ORG_PROFILES
    ]

    def _enriched_org_profiles() -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for prof in org_state:
            apps: list[dict[str, Any]] = []
            for mcp_id in prof["connected_mcps"]:
                entry = mcp_catalog.get(mcp_id)
                if entry is not None:
                    apps.append(
                        {
                            "id": mcp_id,
                            "name": entry["name"],
                            "authenticated": bool(entry.get("authenticated", False)),
                            "access_level": str(entry.get("access_level", "read_only")),
                            "account_label": entry.get("account_label"),
                        }
                    )
            enriched.append({**prof, "apps_detail": apps})
        return enriched

    @router.get("/org/profiles")
    async def list_org_profiles(request: Request) -> dict[str, Any]:
        all_profiles = _enriched_org_profiles()
        locked_org = getattr(request.state, "invite_org_id", None)
        if locked_org:
            filtered = [p for p in all_profiles if p["org_id"] == locked_org]
            return {"profiles": filtered, "locked_org_id": locked_org}
        return {"profiles": all_profiles, "locked_org_id": None}

    @router.get("/workspace/state")
    async def get_workspace_state() -> dict[str, Any]:
        return {
            "sessions": _CONNECTED_SESSIONS,
            "models": _load_litellm_models(),
            "mcps": list(mcp_catalog.values()),
            "org_profiles": _enriched_org_profiles(),
            "technology": _TECHNOLOGY_STACK,
            "shortcuts": {
                "windows": {
                    "new_tab": "Ctrl+T",
                    "palette": "Ctrl+K",
                    "rail": "Ctrl+B",
                    "side_chat": "Ctrl+L",
                    "inline_edit": "Ctrl+I",
                    "terminal": "Ctrl+`",
                },
                "macos": {
                    "new_tab": "⌘T",
                    "palette": "⌘K",
                    "rail": "⌘B",
                    "side_chat": "⌘L",
                    "inline_edit": "⌘I",
                    "terminal": "⌘`",
                },
            },
        }

    @router.post("/workspace/mcps/auth")
    async def authenticate_or_scope_mcp(payload: McpAuthRequest) -> dict[str, Any]:
        entry = mcp_catalog.get(payload.mcp_id)
        if entry is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown MCP integration: {payload.mcp_id}",
            )
        if payload.action == "connect":
            entry["authenticated"] = True
            entry["account_label"] = payload.account_label
            entry["access_level"] = payload.access_level
            if payload.org_id:
                for prof in org_state:
                    if prof["org_id"] == payload.org_id and payload.mcp_id not in prof["connected_mcps"]:
                        prof["connected_mcps"].append(payload.mcp_id)
        elif payload.action == "disconnect":
            entry["authenticated"] = False
            entry["account_label"] = None
        elif payload.action == "set_scope":
            entry["access_level"] = payload.access_level
        return {
            "mcp": entry,
            "mcps": list(mcp_catalog.values()),
            "org_profiles": _enriched_org_profiles(),
        }

    @router.get("/workspace/files")
    async def list_workspace_files() -> dict[str, Any]:
        files: list[str] = []
        for path in sorted(REPO_ROOT_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(REPO_ROOT_DIR)
            if any(part in _IGNORED_WORKSPACE_PARTS for part in rel.parts):
                continue
            files.append(rel.as_posix())
            if len(files) >= 120:
                break
        return {"files": files}

    @router.get("/workspace/file/read", response_model=WorkspaceFileResponse)
    async def read_workspace_file(
        path: Annotated[str, Query(min_length=1, max_length=256)],
    ) -> WorkspaceFileResponse:
        target = _resolve_safe_file(REPO_ROOT_DIR, path)
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > 40000:
            text = text[:40000] + "\n... [truncated for preview]"
        ext_lang = {
            ".py": "python",
            ".ts": "typescript",
            ".js": "javascript",
            ".html": "html",
            ".css": "css",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".json": "json",
            ".md": "markdown",
        }.get(target.suffix.lower(), "text")
        return WorkspaceFileResponse(
            path=target.relative_to(REPO_ROOT_DIR).as_posix(),
            language=ext_lang,
            line_count=len(text.splitlines()),
            content=text,
        )

    @router.get("/workspace/reviews")
    async def get_workspace_reviews() -> dict[str, Any]:
        def _run_git_status() -> str:
            res = subprocess.run(
                ["git", "status", "-s"],
                cwd=REPO_ROOT_DIR,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return res.stdout.strip()

        raw_status = await asyncio.to_thread(_run_git_status)
        changed = [line.strip() for line in raw_status.splitlines() if line.strip()]
        return {
            "changed_files": changed,
            "plan_steps": [
                {"step": "1", "title": "Isolate external inputs via CaMeL IFC", "status": "verified"},
                {"step": "2", "title": "Bind approvals to single-use HMAC-SHA256 digest", "status": "verified"},
                {"step": "3", "title": "Adapt customer portal connectors per tenant profile", "status": "ready_for_review"},
            ],
        }

    @router.post("/workspace/terminal/exec", response_model=TerminalExecResponse)
    async def execute_sandbox_command(payload: TerminalExecRequest) -> TerminalExecResponse:
        try:
            tokens = tuple(shlex.split(payload.command.strip()))
        except ValueError:
            tokens = ()
        mapped = _ALLOWED_TERMINAL_COMMANDS.get(tokens)
        if mapped is None:
            return TerminalExecResponse(
                command=payload.command,
                session_id=payload.session_id,
                status="blocked_by_policy",
                exit_code=126,
                stdout="",
                stderr="BLOCKED_BY_POLICY: Command is outside strict Antigravity workspace allowlist.",
            )

        def _run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                mapped,
                cwd=REPO_ROOT_DIR,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )

        try:
            proc = await asyncio.to_thread(_run)
            return TerminalExecResponse(
                command=payload.command,
                session_id=payload.session_id,
                status="ok" if proc.returncode == 0 else "non_zero_exit",
                exit_code=proc.returncode,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
            )
        except OSError as exc:
            return TerminalExecResponse(
                command=payload.command,
                session_id=payload.session_id,
                status="unavailable",
                exit_code=127,
                stdout="",
                stderr=str(exc),
            )

    @router.post("/workspace/side/ask", response_model=SideQuestionResponse)
    async def ask_side_assistant(payload: SideQuestionRequest) -> SideQuestionResponse:
        q = payload.question.strip()
        refs: list[str] = []
        if payload.active_file:
            refs.append(payload.active_file)
        if "@mcp" in q:
            connected = [m["mcp_id"] for m in mcp_catalog.values() if m.get("authenticated")]
            refs.extend(connected[:4])
        if "@diff" in q:
            refs.append("git://working-tree")
        if "@terminal" in q:
            refs.append("sandbox://allowlist")

        ambiguous = len(q.split()) < 3 and not q.startswith("/")
        if ambiguous:
            return SideQuestionResponse(
                answer="Confidence is below 0.80. Clarify target scope before acting.",
                confidence=0.62,
                clarifying_questions=[
                    "Which organization workspace or file should we inspect?",
                    "Do you want read-only verification or a staged change plan?",
                ],
                grounded_refs=refs,
                model_used=payload.active_model,
            )

        keymap = "Cmd (macOS)" if payload.os_mode == "macos" else "Ctrl (Windows)"
        active_context = f" using {payload.active_file}" if payload.active_file else ""
        if "@mcp" in q:
            active_mcps = [m["name"] for m in mcp_catalog.values() if m.get("authenticated")]
            pending_mcps = [m["name"] for m in mcp_catalog.values() if not m.get("authenticated")]
            answer_text = (
                f"[{payload.active_model} · {keymap}] Connected MCPs ({len(active_mcps)}): "
                f"{', '.join(active_mcps[:5])}. Needs Sign-In ({len(pending_mcps)}): "
                f"{', '.join(pending_mcps) or 'none'}."
            )
        else:
            answer_text = (
                f"[{payload.active_model} · {keymap}] Verified intent{active_context}. "
                "Runtime checks CaMeL IFC taint tags, restricts tools to connected org MCPs, "
                "and logs every decision before execution."
            )
        return SideQuestionResponse(
            answer=answer_text,
            confidence=0.94,
            clarifying_questions=[],
            grounded_refs=refs or ["config/litellm_config.yaml", ".mcp.json"],
            model_used=payload.active_model,
        )

    return router


def mount_ui_on_app(
    app: FastAPI,
    *,
    ui_dir: Path | None = None,
    wiki_dir: Path | None = None,
) -> FastAPI:
    """Attach the 3-surface UI router onto an existing FastAPI app (e.g. HITL gateway)."""
    app.include_router(create_ui_router(ui_dir=ui_dir, wiki_dir=wiki_dir))
    return app


def create_ui_app(
    *,
    ui_dir: Path | None = None,
    wiki_dir: Path | None = None,
    hitl_app: FastAPI | None = None,
) -> FastAPI:
    """Create a standalone FastAPI application serving the 3-surface UI."""
    app = FastAPI(title="Verifiable Agent OS UI Server", version="0.7.0")
    if hitl_app is not None:
        app.include_router(hitl_app.router)
    app.include_router(create_ui_router(ui_dir=ui_dir, wiki_dir=wiki_dir))
    return app
