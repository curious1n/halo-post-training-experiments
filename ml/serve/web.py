"""Lightweight CPU-only Modal ASGI host serving the static ClearMed Companion web app.

Builds from `apps/web/dist/` (Vite + React + TypeScript + Tailwind production bundle)
and serves the elderly-first SPA over HTTPS on Modal without touching GPU containers.

Build & deploy:
    pnpm --dir apps/web run build
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal deploy ml/serve/web.py
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Ensure modern web asset extensions resolve cleanly even on minimal Debian images.
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("application/manifest+json", ".webmanifest")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_DIST_DIR = REPO_ROOT / "apps" / "web" / "dist"
REMOTE_DIST_DIR = Path("/app/dist")

WEB_APP_NAME = "elderly-medical-agent-web"

app = modal.App(WEB_APP_NAME)


def _build_web_image() -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "fastapi>=0.115.0,<1.0.0"
    )
    if not os.environ.get("MODAL_IS_REMOTE") and LOCAL_DIST_DIR.is_dir():
        image = image.add_local_dir(
            LOCAL_DIST_DIR,
            remote_path=str(REMOTE_DIST_DIR),
            ignore=["*.map"],
        )
    return image


web_static_image = _build_web_image()


def create_static_app(dist_dir: Path = REMOTE_DIST_DIR) -> FastAPI:
    """Create a FastAPI app serving the Vite static bundle with SPA fallback & caching."""
    resolved_dist = dist_dir.resolve()
    index_html = resolved_dist / "index.html"
    if not index_html.is_file():
        raise RuntimeError(
            f"Built web bundle not found at {index_html}. "
            "Run `pnpm --dir apps/web run build` before deploying `ml/serve/web.py`."
        )

    api = FastAPI(title="ClearMed Companion Web App", docs_url=None, redoc_url=None)

    @api.middleware("http")
    async def add_security_and_cache_headers(
        request: Request, call_next
    ) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        if request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = (
                "public, max-age=31536000, immutable"
            )
        return response

    assets_dir = resolved_dist / "assets"
    if assets_dir.is_dir():
        api.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @api.api_route("/healthz", methods=["GET", "HEAD"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": WEB_APP_NAME}

    @api.api_route("/{full_path:path}", methods=["GET", "HEAD"])
    async def serve_spa(full_path: str) -> FileResponse:
        # Serve exact root-level static files (icon.svg, manifest.webmanifest, etc.) safely.
        if full_path:
            candidate = (resolved_dist / full_path).resolve()
            if (
                candidate.is_file()
                and resolved_dist in candidate.parents
                and candidate.suffix.lower() != ".map"
            ):
                return FileResponse(
                    candidate,
                    headers={"Cache-Control": "public, max-age=3600"},
                )
        return FileResponse(
            index_html,
            headers={"Cache-Control": "no-cache"},
        )

    return api


@app.function(
    image=web_static_image,
    cpu=0.5,
    memory=512,
    scaledown_window=300,
    max_containers=2,
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app(label=WEB_APP_NAME)
def web_frontend() -> FastAPI:
    """Modal ASGI entrypoint serving ClearMed Companion over HTTPS."""
    return create_static_app(REMOTE_DIST_DIR)
