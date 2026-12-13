"""FastAPI UI router and application serving the 3 anti-slop surfaces cleanly."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated, Final

from fastapi import APIRouter, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict

UI_ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
DEFAULT_WIKI_DIR: Final[Path] = UI_ROOT_DIR.parent / "wiki"

_ALLOWED_SURFACES: Final[frozenset[str]] = frozenset(
    {"landing", "customer_portal", "operator_console", "workspace"}
)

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
