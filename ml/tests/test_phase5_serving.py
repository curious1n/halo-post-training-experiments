"""Unit and FastAPI contract tests for Phase 5 Modal serving API (`ml/serve/api.py`)."""

from __future__ import annotations

import concurrent.futures
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ml.modal_common import BASE_MODEL_ID, DEFAULT_FINETUNED_CHECKPOINT_PATH
from ml.serve.api import (
    DEFAULT_CORS_ALLOW_ORIGINS,
    MAX_UPLOAD_BYTES,
    ImageValidationError,
    ModelVariant,
    build_analyze_response,
    create_fastapi_app,
    is_checkpoint_ready,
    parse_cors_origins,
    prepare_uploaded_image,
    resolve_model_source,
)
from ml.serve.verify_live_api import _check_case_contract

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN_DIR = REPO_ROOT / "shared" / "schema" / "examples"


@pytest.fixture(autouse=True)
def _isolate_serving_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic regardless of local `.env` serving overrides."""
    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)


def _make_image_bytes(
    width: int = 320,
    height: int = 240,
    *,
    mode: str = "RGB",
    fmt: str = "PNG",
    color: Any = (240, 240, 240),
) -> bytes:
    img = Image.new(mode, (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _load_golden(name: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Pure Helper Tests
# ---------------------------------------------------------------------------


def test_prepare_uploaded_image_passthrough_and_resize() -> None:
    small_png = _make_image_bytes(400, 300)
    prep = prepare_uploaded_image(small_png)
    assert prep.width == 400
    assert prep.height == 300
    assert prep.original_format == "PNG"
    assert prep.image_bytes == small_png
    assert len(prep.image_sha256) == 64

    large_png = _make_image_bytes(2400, 1800)
    prep_large = prepare_uploaded_image(large_png, max_edge=1200)
    assert max(prep_large.width, prep_large.height) == 1200
    assert prep_large.width == 1200
    assert prep_large.height == 900
    assert prep_large.image_bytes != large_png


def test_prepare_uploaded_image_exif_transpose() -> None:
    # Build a 200x100 JPEG with EXIF Orientation=6 (90 deg CW rotation -> becomes 100x200).
    img = Image.new("RGB", (200, 100), color=(100, 150, 200))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    raw = buf.getvalue()

    prep = prepare_uploaded_image(raw)
    assert (prep.width, prep.height) == (100, 200)
    assert prep.image_bytes != raw


def test_prepare_uploaded_image_flattens_rgba_to_white_and_handles_webp_and_grayscale() -> None:
    # Transparent RGBA PNG with black text pixel in center and fully transparent corner
    rgba = Image.new("RGBA", (80, 60), color=(0, 0, 0, 0))
    rgba.putpixel((40, 30), (10, 10, 10, 255))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    prep_rgba = prepare_uploaded_image(buf.getvalue())
    with Image.open(io.BytesIO(prep_rgba.image_bytes)) as out_im:
        assert out_im.mode == "RGB"
        # Transparent corner must composite onto white (~255), NOT black (~0)
        r, g, b = out_im.getpixel((0, 0))
        assert min(r, g, b) >= 245

    # WEBP and grayscale L inputs convert cleanly to RGB JPEG
    webp_bytes = _make_image_bytes(160, 120, fmt="WEBP")
    prep_webp = prepare_uploaded_image(webp_bytes)
    assert (prep_webp.width, prep_webp.height) == (160, 120)
    assert prep_webp.original_format == "WEBP"

    gray_bytes = _make_image_bytes(140, 100, mode="L", color=180)
    prep_gray = prepare_uploaded_image(gray_bytes)
    assert (prep_gray.width, prep_gray.height) == (140, 100)
    with Image.open(io.BytesIO(prep_gray.image_bytes)) as out_gray:
        assert out_gray.mode == "RGB"


def test_prepare_uploaded_image_rejects_invalid_and_oversized_inputs() -> None:
    with pytest.raises(ImageValidationError) as exc_empty:
        prepare_uploaded_image(b"")
    assert exc_empty.value.status_code == 400

    with pytest.raises(ImageValidationError) as exc_big:
        prepare_uploaded_image(b"x" * 2048, max_bytes=1024)
    assert exc_big.value.status_code == 413

    with pytest.raises(ImageValidationError) as exc_corrupt:
        prepare_uploaded_image(b"this is definitely not an image")
    assert exc_corrupt.value.status_code == 415

    # Pixel-count ceiling rejects high-MP image even when compressed byte size is tiny
    high_mp_png = _make_image_bytes(1000, 1000)
    with pytest.raises(ImageValidationError) as exc_pixels:
        prepare_uploaded_image(high_mp_png, max_pixels=500_000)
    assert exc_pixels.value.status_code == 413


def test_prepare_uploaded_image_thread_safe_concurrent_calls() -> None:
    payloads = [
        _make_image_bytes(600, 400),
        _make_image_bytes(200, 150, mode="RGBA", color=(0, 0, 0, 0)),
        _make_image_bytes(1800, 1200),
        _make_image_bytes(300, 200, mode="L", color=200),
    ] * 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(prepare_uploaded_image, payloads))
    assert len(results) == len(payloads)
    assert all(r.width > 0 and r.height > 0 and len(r.image_bytes) > 0 for r in results)


def test_model_source_and_checkpoint_probe(tmp_path: Path) -> None:
    assert resolve_model_source("finetuned") == DEFAULT_FINETUNED_CHECKPOINT_PATH
    assert resolve_model_source("base") == BASE_MODEL_ID
    with pytest.raises(ValueError, match="Unsupported model variant"):
        resolve_model_source("unknown")

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    assert is_checkpoint_ready(ckpt) is False
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    assert is_checkpoint_ready(ckpt) is False
    (ckpt / "processor_config.json").write_text("{}", encoding="utf-8")
    assert is_checkpoint_ready(ckpt) is True

    # Sharded safetensors + preprocessor_config.json variant
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"w1")
    (sharded / "config.json").write_text("{}", encoding="utf-8")
    (sharded / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert is_checkpoint_ready(sharded) is True


def test_parse_cors_origins() -> None:
    # Default/empty must fall back to locked origins and never wildcard '*'
    default_origins = parse_cors_origins("")
    assert "*" not in default_origins
    assert "https://curious1n--elderly-medical-agent-web.us-east.modal.run" in default_origins
    assert default_origins == [o.strip() for o in DEFAULT_CORS_ALLOW_ORIGINS.split(",") if o.strip()]

    # Explicit '*' is still respected only if intentionally configured
    assert parse_cors_origins("*") == ["*"]
    assert parse_cors_origins("http://localhost:5173/, https://demo.example.com/ ") == [
        "http://localhost:5173",
        "https://demo.example.com",
    ]


def test_build_analyze_response_metadata_fallbacks() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")
    resp = build_analyze_response(
        {
            "raw_output": json.dumps(rx_record),
            "prompt_tokens": None,
            "completion_tokens": None,
        },
        model_key="finetuned",
        total_latency_ms=777,
        image_sha256="b" * 64,
        default_width=640,
        default_height=480,
    )
    assert resp.validation.schema_valid is True
    assert resp.metadata.prompt_tokens == 0
    assert resp.metadata.completion_tokens == 0
    assert resp.metadata.image_width == 640
    assert resp.metadata.image_height == 480
    assert resp.metadata.inference_latency_ms == 777


# ---------------------------------------------------------------------------
# FastAPI Endpoint Contract Tests
# ---------------------------------------------------------------------------


def test_health_and_root_endpoints() -> None:
    async def _noop_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        raise AssertionError("GET /health must never invoke GPU inference")

    async def _async_probe_ok() -> bool:
        return True

    api_ok = create_fastapi_app(inference_fn=_noop_infer, checkpoint_probe_fn=_async_probe_ok)
    client = TestClient(api_ok)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["default_model"] == "finetuned"
    assert body["available_models"] == ["finetuned", "base"]
    assert body["models"]["finetuned"]["checkpoint_ready"] is True
    assert body["models"]["base"]["checkpoint_ready"] is True
    assert body["prompt_version"] == "extract_v1"

    api_deg = create_fastapi_app(inference_fn=_noop_infer, checkpoint_probe_fn=lambda: False)
    deg_body = TestClient(api_deg).get("/health").json()
    assert deg_body["status"] == "degraded"
    assert deg_body["available_models"] == ["base"]
    assert deg_body["models"]["finetuned"]["checkpoint_ready"] is False


def test_cors_preflight_allow_and_restricted_origins() -> None:
    async def _noop_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        return {}

    api_wild = create_fastapi_app(
        inference_fn=_noop_infer,
        checkpoint_probe_fn=lambda: True,
        cors_origins=["*"],
    )
    resp_wild = TestClient(api_wild).options(
        "/analyze",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert resp_wild.status_code == 200
    assert resp_wild.headers.get("access-control-allow-origin") == "*"

    # Non-wildcard allowlist permits allowed origin and blocks disallowed origin
    api_strict = create_fastapi_app(
        inference_fn=_noop_infer,
        checkpoint_probe_fn=lambda: True,
        cors_origins=["https://allowed.example.com"],
    )
    client_strict = TestClient(api_strict)
    resp_allow = client_strict.options(
        "/analyze",
        headers={
            "Origin": "https://allowed.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp_allow.status_code == 200
    assert resp_allow.headers.get("access-control-allow-origin") == "https://allowed.example.com"

    resp_deny = client_strict.options(
        "/analyze",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp_deny.headers.get("access-control-allow-origin") is None


def test_analyze_valid_finetuned_and_base_variants() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")
    seen_calls: list[tuple[str, int, str]] = []

    async def _mock_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        seen_calls.append((model, len(img), prompt[:30]))
        return {
            "raw_output": json.dumps(rx_record),
            "model_key": model,
            "model_id": DEFAULT_FINETUNED_CHECKPOINT_PATH if model == "finetuned" else BASE_MODEL_ID,
            "base_model": BASE_MODEL_ID,
            "inference_latency_ms": 1234,
            "prompt_tokens": 900,
            "completion_tokens": 300,
            "image_width": 320,
            "image_height": 240,
            "gpu": "NVIDIA H100 80GB HBM3",
            "attn_implementation": "flash_attention_2",
        }

    client = TestClient(create_fastapi_app(inference_fn=_mock_infer, checkpoint_probe_fn=lambda: True))
    img_bytes = _make_image_bytes()

    # Default model -> finetuned, raw_output omitted
    res_ft = client.post("/analyze", files={"file": ("rx.png", img_bytes, "image/png")})
    assert res_ft.status_code == 200
    body_ft = res_ft.json()
    assert body_ft["record"]["document_type"] == "prescription"
    assert body_ft["validation"]["strict_json_valid"] is True
    assert body_ft["validation"]["schema_valid"] is True
    assert body_ft["validation"]["strict_schema_valid"] is True
    assert body_ft["validation"]["errors"] == []
    assert body_ft["metadata"]["model"] == "finetuned"
    assert body_ft["metadata"]["raw_output"] is None
    assert body_ft["metadata"]["inference_latency_ms"] == 1234

    # Explicit base model + include_raw=true
    res_base = client.post(
        "/analyze",
        params={"model": "base", "include_raw": "true"},
        files={"file": ("rx.png", img_bytes, "image/png")},
    )
    assert res_base.status_code == 200
    body_base = res_base.json()
    assert body_base["metadata"]["model"] == "base"
    assert body_base["metadata"]["model_id"] == BASE_MODEL_ID
    assert body_base["metadata"]["raw_output"] is not None
    assert [c[0] for c in seen_calls] == ["finetuned", "base"]


def test_analyze_handles_fenced_schema_invalid_and_unparseable_outputs() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")
    responses = [
        f"```json\n{json.dumps(rx_record)}\n```",
        json.dumps({**rx_record, "document_date": "11/28/2026"}),  # invalid date pattern
        "Sorry, I cannot extract JSON from this image.",
    ]

    async def _mock_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        return {"raw_output": responses.pop(0), "inference_latency_ms": 500}

    client = TestClient(create_fastapi_app(inference_fn=_mock_infer, checkpoint_probe_fn=lambda: True))
    img_bytes = _make_image_bytes()

    # 1. Fenced JSON: lenient valid + schema valid, strict_schema_valid False
    r1 = client.post("/analyze", files={"file": ("a.png", img_bytes, "image/png")}).json()
    assert r1["record"] is not None
    assert r1["validation"]["strict_json_valid"] is False
    assert r1["validation"]["lenient_json_valid"] is True
    assert r1["validation"]["schema_valid"] is True
    assert r1["validation"]["strict_schema_valid"] is False

    # 2. Schema-invalid date format
    r2 = client.post("/analyze", files={"file": ("b.png", img_bytes, "image/png")}).json()
    assert r2["record"] is not None
    assert r2["validation"]["schema_valid"] is False
    assert any("document_date" in e for e in r2["validation"]["errors"])

    # 3. Unparseable output -> record=None and raw_output automatically included
    r3 = client.post("/analyze", files={"file": ("c.png", img_bytes, "image/png")}).json()
    assert r3["record"] is None
    assert r3["validation"]["lenient_json_valid"] is False
    assert r3["validation"]["schema_valid"] is False
    assert r3["metadata"]["raw_output"] == "Sorry, I cannot extract JSON from this image."


def test_analyze_and_compare_error_responses_and_sanitization() -> None:
    async def _boom_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        raise RuntimeError("SECRET_INTERNAL_TRACEBACK_DO_NOT_LEAK")

    client = TestClient(create_fastapi_app(inference_fn=_boom_infer, checkpoint_probe_fn=lambda: True))

    # Empty file -> 400 on both /analyze and /compare
    assert client.post("/analyze", files={"file": ("empty.png", b"", "image/png")}).status_code == 400
    assert client.post("/compare", files={"file": ("empty.png", b"", "image/png")}).status_code == 400

    # Non-image bytes -> 415 on both /analyze and /compare
    assert (
        client.post("/analyze", files={"file": ("bad.txt", b"hello", "text/plain")}).status_code
        == 415
    )
    assert (
        client.post("/compare", files={"file": ("bad.txt", b"hello", "text/plain")}).status_code
        == 415
    )

    # Oversized Content-Length -> 413 without buffering giant body
    r_413 = client.post(
        "/analyze",
        files={"file": ("big.png", b"abc", "image/png")},
        headers={"content-length": str(MAX_UPLOAD_BYTES + 2_000_000)},
    )
    assert r_413.status_code == 413

    # Invalid query param -> 422
    r_param = client.post(
        "/analyze?model=invalid",
        files={"file": ("ok.png", _make_image_bytes(), "image/png")},
    )
    assert r_param.status_code == 422

    # Inference exception -> 502 with sanitized message
    r_502 = client.post("/analyze", files={"file": ("ok.png", _make_image_bytes(), "image/png")})
    assert r_502.status_code == 502
    assert "SECRET_INTERNAL_TRACEBACK" not in r_502.text


def test_api_auth_gates_inference_disables_swagger_and_preserves_cors() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")
    infer_calls: list[ModelVariant] = []

    async def _mock_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        infer_calls.append(model)
        return {"raw_output": json.dumps(rx_record), "inference_latency_ms": 250}

    allowed_origin = "https://curious1n--elderly-medical-agent-web.us-east.modal.run"
    api = create_fastapi_app(
        inference_fn=_mock_infer,
        checkpoint_probe_fn=lambda: True,
        cors_origins=[allowed_origin],
        auth_token="super-secret-demo-token",
    )
    client = TestClient(api)

    # Public Swagger / OpenAPI disabled when auth is enabled
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404

    # Root and /health remain accessible and advertise auth_required=True without waking GPU
    root_body = client.get("/").json()
    assert root_body["auth_required"] is True
    assert "docs" not in root_body["endpoints"]

    health_body = client.get("/health").json()
    assert health_body["status"] == "ok"
    assert health_body["auth_required"] is True

    # Preflight OPTIONS succeeds for allowed origin including Authorization & X-API-Key
    preflight = client.options(
        "/analyze",
        headers={
            "Origin": allowed_origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,x-api-key",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == allowed_origin

    img_bytes = _make_image_bytes()

    # Missing token -> 401 before touching GPU, with CORS header intact for allowed origin
    unauth_analyze = client.post(
        "/analyze",
        headers={"Origin": allowed_origin},
        files={"file": ("rx.png", img_bytes, "image/png")},
    )
    assert unauth_analyze.status_code == 401
    assert unauth_analyze.headers.get("www-authenticate") == "Bearer"
    assert unauth_analyze.headers.get("access-control-allow-origin") == allowed_origin

    # Wrong token on /compare -> 401 before touching GPU
    wrong_compare = client.post(
        "/compare",
        headers={"Authorization": "Bearer wrong-token"},
        files={"file": ("rx.png", img_bytes, "image/png")},
    )
    assert wrong_compare.status_code == 401
    assert infer_calls == []

    # Valid Bearer token -> 200
    ok_bearer = client.post(
        "/analyze",
        headers={"Authorization": "Bearer super-secret-demo-token"},
        files={"file": ("rx.png", img_bytes, "image/png")},
    )
    assert ok_bearer.status_code == 200

    # Valid X-API-Key header -> 200
    ok_apikey = client.post(
        "/compare",
        headers={"X-API-Key": "super-secret-demo-token"},
        files={"file": ("rx.png", img_bytes, "image/png")},
    )
    assert ok_apikey.status_code == 200
    assert infer_calls == ["finetuned", "finetuned", "base"]

    # When auth_token is explicitly empty, /docs stays available and auth_required=False
    open_client = TestClient(
        create_fastapi_app(
            inference_fn=_mock_infer,
            checkpoint_probe_fn=lambda: True,
            auth_token="",
        )
    )
    assert open_client.get("/docs").status_code == 200
    assert open_client.get("/health").json()["auth_required"] is False


def test_modal_serving_container_caps_are_bounded() -> None:
    """Guardrail test: Modal GPU worker and CPU gateway both enforce max_containers=2."""
    api_src = (REPO_ROOT / "ml" / "serve" / "api.py").read_text(encoding="utf-8")
    assert api_src.count("max_containers=2") == 2
    assert "max_containers=4" not in api_src


def test_compare_endpoint_parallel_and_rich_diff_detection() -> None:
    ft_record = _load_golden("04_blurry_cropped_safety_case.json")
    # Simulate base model leaking an occluded item into `create_reminder`, adding an extra
    # hallucinated drug, and fabricating `document_date` + `explicit_times`.
    base_record = json.loads(json.dumps(ft_record))
    base_record["document_date"] = "2026-11-28"
    for med in base_record["medications"]:
        if med["proposed_action"] == "needs_review":
            med["dosage"] = "10 mg"
            med["proposed_action"] = "create_reminder"
            med["needs_verification"] = False
            med["doses_per_day"] = 1
            med["timing_periods"] = ["morning"]
            med["explicit_times"] = ["08:00"]
    hallucinated = json.loads(json.dumps(base_record["medications"][0]))
    hallucinated["name"] = "Aspirin"
    hallucinated["generic_name"] = "aspirin"
    base_record["medications"].append(hallucinated)

    async def _mock_infer(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        payload = ft_record if model == "finetuned" else base_record
        return {
            "raw_output": json.dumps(payload),
            "model_key": model,
            "inference_latency_ms": 900 if model == "finetuned" else 1400,
        }

    client = TestClient(create_fastapi_app(inference_fn=_mock_infer, checkpoint_probe_fn=lambda: True))
    res = client.post(
        "/compare",
        params={"include_raw": "true"},
        files={"file": ("blur.png", _make_image_bytes(), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["errors"] == {}
    assert body["finetuned"]["validation"]["schema_valid"] is True
    assert body["base"]["validation"]["schema_valid"] is True
    assert body["finetuned"]["metadata"]["raw_output"] is not None
    assert body["base"]["metadata"]["raw_output"] is not None

    cmp = body["comparison"]
    assert cmp["document_date_differs"] is True
    assert cmp["finetuned_reminder_count"] < cmp["base_reminder_count"]
    assert cmp["finetuned_needs_review_count"] > cmp["base_needs_review_count"]
    assert len(cmp["action_differences"]) >= 2

    changed_diff = next(d for d in cmp["action_differences"] if d["finetuned_action"] == "needs_review")
    assert changed_diff["base_action"] == "create_reminder"
    assert changed_diff["base_dosage"] == "10 mg"
    assert changed_diff["finetuned_dosage"] is None
    assert "proposed_action" in changed_diff["changed_fields"]
    assert "dosage" in changed_diff["changed_fields"]
    assert "explicit_times" in changed_diff["changed_fields"]
    assert "needs_verification" in changed_diff["changed_fields"]

    only_base = next(d for d in cmp["action_differences"] if d["medication"] == "Aspirin")
    assert only_base["finetuned_action"] is None
    assert only_base["changed_fields"] == ["only_in_base"]


def test_compare_handles_non_string_dosage_and_unparseable_base_without_500() -> None:
    """Regression test: malformed base JSON (numeric/list dosage or unparseable) must never 500."""
    ft_record = _load_golden("01_us_prescription_mixed_times.json")
    bad_base = json.loads(json.dumps(ft_record))
    bad_base["medications"][0]["dosage"] = 500  # non-string int
    if len(bad_base["medications"]) > 1:
        bad_base["medications"][1]["dosage"] = ["10 mg"]  # non-string list

    async def _infer_non_string_dosage(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        payload = ft_record if model == "finetuned" else bad_base
        return {"raw_output": json.dumps(payload), "inference_latency_ms": 400}

    client = TestClient(
        create_fastapi_app(inference_fn=_infer_non_string_dosage, checkpoint_probe_fn=lambda: True)
    )
    res = client.post("/compare", files={"file": ("rx.png", _make_image_bytes(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["finetuned"]["validation"]["schema_valid"] is True
    assert body["base"]["validation"]["schema_valid"] is False

    # Unparseable base output -> base counts must be None (not 0)
    async def _infer_unparseable_base(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        if model == "base":
            return {"raw_output": "not valid json at all", "inference_latency_ms": 300}
        return {"raw_output": json.dumps(ft_record), "inference_latency_ms": 400}

    client2 = TestClient(
        create_fastapi_app(inference_fn=_infer_unparseable_base, checkpoint_probe_fn=lambda: True)
    )
    res2 = client2.post("/compare", files={"file": ("rx.png", _make_image_bytes(), "image/png")})
    assert res2.status_code == 200
    cmp2 = res2.json()["comparison"]
    assert cmp2["finetuned_medication_count"] == len(ft_record["medications"])
    assert cmp2["base_medication_count"] is None
    assert cmp2["base_reminder_count"] is None
    assert cmp2["base_needs_review_count"] is None
    assert cmp2["document_date_differs"] is None


def test_compare_partial_and_total_failure_handling() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")

    # Base fails, finetuned succeeds
    async def _base_fails(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        if model == "base":
            raise RuntimeError("SECRET_BASE_ERR")
        return {"raw_output": json.dumps(rx_record), "inference_latency_ms": 800}

    res_b = TestClient(
        create_fastapi_app(inference_fn=_base_fails, checkpoint_probe_fn=lambda: True)
    ).post("/compare", files={"file": ("rx.png", _make_image_bytes(), "image/png")})
    assert res_b.status_code == 200
    body_b = res_b.json()
    assert body_b["finetuned"] is not None
    assert body_b["base"] is None
    assert "base" in body_b["errors"]
    assert "SECRET_BASE_ERR" not in res_b.text

    # Finetuned fails, base succeeds
    async def _ft_fails(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        if model == "finetuned":
            raise RuntimeError("SECRET_FT_ERR")
        return {"raw_output": json.dumps(rx_record), "inference_latency_ms": 900}

    res_f = TestClient(
        create_fastapi_app(inference_fn=_ft_fails, checkpoint_probe_fn=lambda: True)
    ).post("/compare", files={"file": ("rx.png", _make_image_bytes(), "image/png")})
    assert res_f.status_code == 200
    body_f = res_f.json()
    assert body_f["finetuned"] is None
    assert body_f["base"] is not None
    assert "finetuned" in body_f["errors"]
    assert "SECRET_FT_ERR" not in res_f.text

    # Both fail -> 502
    async def _both_fail(model: ModelVariant, img: bytes, prompt: str) -> dict[str, Any]:
        raise RuntimeError("down")

    res_both = TestClient(
        create_fastapi_app(inference_fn=_both_fail, checkpoint_probe_fn=lambda: True)
    ).post("/compare", files={"file": ("rx.png", _make_image_bytes(), "image/png")})
    assert res_both.status_code == 502


def test_verify_live_api_case_contract_checker() -> None:
    rx_record = _load_golden("01_us_prescription_mixed_times.json")
    good_payload = {
        "record": rx_record,
        "validation": {"schema_valid": True, "errors": []},
        "metadata": {"image_sha256": "a" * 64, "latency_ms": 2500},
    }
    case = {
        "name": "rx",
        "expected_doc_type": "prescription",
        "expect_non_empty_meds": True,
        "expect_actions_any": {"create_reminder"},
        "forbid_actions": {"mark_discontinued"},
    }
    assert _check_case_contract(case, good_payload) == []

    bad_payload = {
        "record": {**rx_record, "document_type": "non_medical"},
        "validation": {"schema_valid": False, "errors": ["bad"]},
        "metadata": {"image_sha256": "", "latency_ms": 0},
    }
    failures = _check_case_contract(case, bad_payload)
    assert len(failures) >= 3
