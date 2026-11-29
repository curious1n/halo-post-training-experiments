"""Unit tests for the Modal static web host (`ml/serve/web.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml.serve.web import create_static_app


def _make_sample_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><body>ClearMed</body></html>", encoding="utf-8"
    )
    (dist / "icon.svg").write_text("<svg></svg>", encoding="utf-8")
    (assets / "app-abc123.js").write_text("console.log('ok');", encoding="utf-8")
    (assets / "app-abc123.js.map").write_text("{}", encoding="utf-8")
    return dist


def test_missing_index_html_raises_clear_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty_dist"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="pnpm --dir apps/web run build"):
        create_static_app(empty)


def test_healthz_spa_assets_headers_and_traversal_blocked(tmp_path: Path) -> None:
    dist = _make_sample_dist(tmp_path)
    secret_outside = tmp_path / "secret.txt"
    secret_outside.write_text("TOP_SECRET", encoding="utf-8")

    client = TestClient(create_static_app(dist))

    # Health check supports GET and HEAD
    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.headers["x-content-type-options"] == "nosniff"
    assert client.head("/healthz").status_code == 200

    # Root HTML serves with no-cache
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ClearMed" in r_root.text
    assert r_root.headers["cache-control"] == "no-cache"
    assert client.head("/").status_code == 200

    # Content-hashed assets receive immutable caching
    r_asset = client.get("/assets/app-abc123.js")
    assert r_asset.status_code == 200
    assert "immutable" in r_asset.headers["cache-control"]

    # Root static file serves cleanly
    r_icon = client.get("/icon.svg")
    assert r_icon.status_code == 200
    assert "<svg>" in r_icon.text

    # Path traversal outside dist falls back to index.html and never leaks outside files
    r_trav = client.get("/../secret.txt")
    assert r_trav.status_code == 200
    assert "TOP_SECRET" not in r_trav.text
    assert "ClearMed" in r_trav.text


def test_web_frontend_container_cap_is_bounded() -> None:
    web_src = (Path(__file__).resolve().parent.parent / "serve" / "web.py").read_text(
        encoding="utf-8"
    )
    assert "max_containers=2" in web_src
