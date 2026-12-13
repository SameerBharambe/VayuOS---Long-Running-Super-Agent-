"""Single-file portable Customer Portal exporter containing zero backend code or secrets."""

from __future__ import annotations

import json
from pathlib import Path

from ui.ui_server import UI_ROOT_DIR


def export_client_portal_html(
    output_path: Path,
    *,
    server_url: str = "",
    ui_dir: Path | None = None,
) -> Path:
    """Bundle `ui/customer_portal` into a standalone HTML file with zero server secrets."""
    portal_dir = (ui_dir or UI_ROOT_DIR) / "customer_portal"
    html = (portal_dir / "index.html").read_text(encoding="utf-8")
    css = (portal_dir / "portal.css").read_text(encoding="utf-8")
    js = (portal_dir / "portal.js").read_text(encoding="utf-8")

    clean_server = server_url.strip().rstrip("/")
    boot_script = (
        f"<script>window.__VAYUOS_SERVER_URL__ = {json.dumps(clean_server)};</script>\n"
        if clean_server
        else ""
    )

    bundled = html.replace(
        '<link rel="stylesheet" href="/ui/customer_portal/portal.css">',
        f"<style>\n{css}\n  </style>",
    ).replace(
        '<script src="/ui/customer_portal/portal.js" defer></script>',
        f"{boot_script}  <script>\n{js}\n  </script>",
    )

    resolved_out = output_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(bundled, encoding="utf-8")
    return resolved_out
