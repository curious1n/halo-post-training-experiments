"""Modal FastAPI serving API for Elderly Personal Medical Agent (`Qwen/Qwen3.5-4B`).

Architecture:
- Lightweight CPU FastAPI gateway (`web_api`) handling CORS, upload validation,
  EXIF/alpha normalization (offloaded to worker threads with bounded concurrency),
  JSON Schema validation (`shared/schema/medical_record.json`), and cached async
  `GET /health` responses without waking a GPU.
- Parameterized Modal H100 worker (`MedicalVlmInference`) running White Circle Halo's
  Hopper stack (`public.ecr.aws/whitecircle/halo:hopper`, FLA + FlashAttention-2) with
  bit-aligned Qwen3.5 VLM processor parity (`min_pixels=200704`, `max_pixels=1638400`).
  Loads either:
    - `finetuned` (default): `/checkpoints/qwen35-4b-sft-v1` from Modal Volume
    - `base`: untouched `Qwen/Qwen3.5-4B` from HF cache Volume
- Endpoints:
    - `GET  /health`                  Service status & checkpoint readiness
    - `POST /analyze?model=finetuned` Extract canonical medical record from uploaded photo
    - `POST /analyze?model=base`      Run untouched base model on uploaded photo
    - `POST /compare`                 Run Base vs. Fine-Tuned concurrently on Modal H100s

Deploy:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal deploy ml/serve/api.py
"""

import asyncio
import hashlib
import hmac
import inspect
import io
import os
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import modal
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.modal_common import (
    BASE_MODEL_ID,
    CHECKPOINTS_MOUNT,
    DEFAULT_FINETUNED_CHECKPOINT_PATH,
    DEFAULT_VLM_MAX_PIXELS,
    DEFAULT_VLM_MIN_PIXELS,
    HF_CACHE_MOUNT,
    SERVE_APP_NAME,
    api_gateway_image,
    checkpoints_vol,
    get_api_gateway_secrets,
    get_runtime_secrets,
    hf_cache_vol,
    inference_image,
)
from ml.rewards import (
    load_prompt,
    match_medications,
    normalize_clock_time,
    normalize_dosage,
    normalize_text,
    parse_model_output,
    validate_record_schema,
)

ModelVariant = Literal["finetuned", "base"]

PROMPT_VERSION = "extract_v1"
SCHEMA_VERSION = "medical_record_v1"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_MULTIPART_OVERHEAD_BYTES = 1024 * 1024  # 1 MB multipart framing allowance
MAX_UPLOAD_MB = MAX_UPLOAD_BYTES // (1024 * 1024)
MAX_IMAGE_EDGE = 1600
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP ceiling prevents decompression-bomb OOMs
PASSTHROUGH_MAX_BYTES = 1_500_000
DEFAULT_MAX_NEW_TOKENS = 1536
IMAGE_PREPROCESS_CONCURRENCY = 4
HEALTH_PROBE_TTL_S = 60.0

# Configure Pillow's global decompression-bomb cap once at import time (never mutated per request
# so multi-threaded `asyncio.to_thread` preprocessing stays race-free).
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

SERVE_CHECKPOINT_PATH = os.environ.get(
    "ELDERLY_MED_CHECKPOINT_PATH",
    DEFAULT_FINETUNED_CHECKPOINT_PATH,
)

# Locked default CORS allowlist (never defaults to wildcard `*`).
# Override via `CORS_ALLOW_ORIGINS` (comma-separated origins) when deploying for another origin.
DEFAULT_CORS_ALLOW_ORIGINS = (
    "https://curious1n--elderly-medical-agent-web.us-east.modal.run,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173"
)

# Propagate deploy-time serving overrides cleanly into remote Modal containers.
# Note: `API_AUTH_TOKEN` is never placed here; it is injected only via `get_api_gateway_secrets()`.
_SERVE_RUNTIME_ENV: dict[str, str] = {
    "ELDERLY_MED_CHECKPOINT_PATH": SERVE_CHECKPOINT_PATH,
    "CORS_ALLOW_ORIGINS": os.environ.get("CORS_ALLOW_ORIGINS", DEFAULT_CORS_ALLOW_ORIGINS),
}

app = modal.App(SERVE_APP_NAME)


# ---------------------------------------------------------------------------
# Exceptions & Value Objects
# ---------------------------------------------------------------------------


class ImageValidationError(ValueError):
    """Base error for invalid user-uploaded images with an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class PreparedImage:
    """Normalized, verified image payload ready for VLM inference."""

    image_bytes: bytes
    width: int
    height: int
    original_format: str
    image_sha256: str


# ---------------------------------------------------------------------------
# Pydantic Response Contracts
# ---------------------------------------------------------------------------


class ValidationInfo(BaseModel):
    strict_json_valid: bool
    lenient_json_valid: bool
    schema_valid: bool
    strict_schema_valid: bool
    errors: list[str] = Field(default_factory=list)


class ResponseMetadata(BaseModel):
    model: ModelVariant
    model_id: str
    base_model: str
    prompt_version: str
    schema_version: str
    latency_ms: int
    inference_latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    image_width: int
    image_height: int
    image_sha256: str
    gpu: str
    attn_implementation: str
    raw_output: str | None = None


class AnalyzeResponse(BaseModel):
    record: dict[str, Any] | None
    validation: ValidationInfo
    metadata: ResponseMetadata


class ActionDifference(BaseModel):
    medication: str
    base_action: str | None = None
    finetuned_action: str | None = None
    base_dosage: str | None = None
    finetuned_dosage: str | None = None
    changed_fields: list[str] = Field(default_factory=list)


class ComparisonSummary(BaseModel):
    total_latency_ms: int
    image_sha256: str
    finetuned_schema_valid: bool | None = None
    base_schema_valid: bool | None = None
    finetuned_document_type: str | None = None
    base_document_type: str | None = None
    document_date_differs: bool | None = None
    finetuned_medication_count: int | None = None
    base_medication_count: int | None = None
    finetuned_reminder_count: int | None = None
    base_reminder_count: int | None = None
    finetuned_needs_review_count: int | None = None
    base_needs_review_count: int | None = None
    action_differences: list[ActionDifference] = Field(default_factory=list)


class CompareResponse(BaseModel):
    finetuned: AnalyzeResponse | None = None
    base: AnalyzeResponse | None = None
    errors: dict[str, str] = Field(default_factory=dict)
    comparison: ComparisonSummary


class ModelStatus(BaseModel):
    model_id: str
    checkpoint_ready: bool
    base_model: str
    training_method: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    default_model: ModelVariant
    available_models: list[ModelVariant]
    models: dict[ModelVariant, ModelStatus]
    prompt_version: str
    schema_version: str
    max_upload_mb: int
    gpu: str
    auth_required: bool = False


# ---------------------------------------------------------------------------
# Pure Helpers (Shared Across Local Tests & Modal Containers)
# ---------------------------------------------------------------------------


def resolve_shared_file(relative_path: str) -> Path:
    """Resolve a file under `shared/` both locally and inside Modal containers."""
    candidates = [
        REPO_ROOT / "shared" / relative_path,
        Path("/root/shared") / relative_path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Shared asset {relative_path!r} not found (searched: {searched})")


def get_prompt_text() -> str:
    return load_prompt(resolve_shared_file("prompts/extract_v1.txt"))


def get_schema_path() -> Path:
    return resolve_shared_file("schema/medical_record.json")


def parse_cors_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated `CORS_ALLOW_ORIGINS`; falls back to locked default origins (never `*`)."""
    value = raw if raw is not None else os.environ.get("CORS_ALLOW_ORIGINS", DEFAULT_CORS_ALLOW_ORIGINS)
    origins = [part.strip().rstrip("/") for part in value.split(",") if part.strip()]
    if origins:
        return origins
    return [part.strip().rstrip("/") for part in DEFAULT_CORS_ALLOW_ORIGINS.split(",") if part.strip()]


def extract_bearer_or_api_key(request: Request) -> str | None:
    """Extract an API token from `Authorization: Bearer <token>` or `X-API-Key: <token>`."""
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header:
        scheme, _, credentials = auth_header.partition(" ")
        if scheme.lower() == "bearer" and credentials.strip():
            return credentials.strip()
    api_key = request.headers.get("x-api-key", "").strip()
    return api_key or None


def resolve_model_source(
    model_key: str,
    checkpoint_path: str = SERVE_CHECKPOINT_PATH,
) -> str:
    """Map logical model variant (`finetuned` | `base`) to concrete HF ID or Volume path."""
    if model_key == "finetuned":
        return checkpoint_path
    if model_key == "base":
        return BASE_MODEL_ID
    raise ValueError(f"Unsupported model variant: {model_key!r} (expected 'finetuned' or 'base')")


def is_checkpoint_ready(checkpoint_path: str | Path = SERVE_CHECKPOINT_PATH) -> bool:
    """Check whether a full SafeTensors + processor Halo export is present on disk."""
    ckpt_dir = Path(checkpoint_path)
    if not ckpt_dir.is_dir():
        return False
    has_weights = any(ckpt_dir.glob("*.safetensors"))
    has_config = (ckpt_dir / "config.json").is_file()
    has_processor = any(
        (ckpt_dir / fname).is_file()
        for fname in ("processor_config.json", "preprocessor_config.json")
    )
    return has_weights and has_config and has_processor


def _has_alpha_channel(im: Image.Image) -> bool:
    return im.mode in {"RGBA", "LA", "PA"} or (
        im.mode == "P" and "transparency" in im.info
    )


def _flatten_to_white_rgb(im: Image.Image) -> Image.Image:
    """Composite transparent images onto a crisp white background so dark text stays legible."""
    rgba = im.convert("RGBA")
    try:
        white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
        white_bg.paste(rgba, mask=rgba.getchannel("A"))
        return white_bg
    finally:
        rgba.close()


def prepare_uploaded_image(
    raw_bytes: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_edge: int = MAX_IMAGE_EDGE,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> PreparedImage:
    """Validate, EXIF-orient, alpha-flatten, and bound uploaded image bytes cleanly in RAM."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)
    if len(raw_bytes) > max_bytes:
        limit_mb = max(1, max_bytes // (1024 * 1024))
        raise ImageValidationError(
            f"Uploaded image exceeds the {limit_mb} MB size limit.",
            status_code=413,
        )

    image_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            orig_format = (opened.format or "UNKNOWN").upper()
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Image has invalid zero dimensions.", status_code=415)
            if width * height > max_pixels:
                raise ImageValidationError(
                    "Image resolution is too large to process safely.",
                    status_code=413,
                )

            exif_orientation = 1
            try:
                exif = opened.getexif()
                if exif:
                    exif_orientation = int(exif.get(274, 1))
            except Exception:  # noqa: BLE001
                exif_orientation = 1

            orig_mode = opened.mode
            has_alpha = _has_alpha_channel(opened)

            # Bit-identical passthrough when already clean RGB PNG/JPEG within size/edge bounds
            # (matches `ml/eval/run_eval.py` behavior with zero extra recompression or RAM copies).
            can_passthrough = (
                (max_edge <= 0 or max(width, height) <= max_edge)
                and exif_orientation == 1
                and orig_mode == "RGB"
                and not has_alpha
                and orig_format in {"PNG", "JPEG"}
                and len(raw_bytes) <= PASSTHROUGH_MAX_BYTES
            )
            if can_passthrough:
                opened.load()
                return PreparedImage(
                    image_bytes=raw_bytes,
                    width=width,
                    height=height,
                    original_format=orig_format,
                    image_sha256=image_sha256,
                )

            # For huge JPEGs, ask libjpeg to DCT-downscale during decode to cut peak RAM 4-16x.
            if orig_format == "JPEG" and max_edge > 0 and max(width, height) > max_edge * 2:
                opened.draft("RGB", (max_edge * 2, max_edge * 2))

            working: Image.Image = opened
            owns_working = False
            try:
                if exif_orientation != 1:
                    working = ImageOps.exif_transpose(opened)
                    owns_working = working is not opened

                if has_alpha:
                    flattened = _flatten_to_white_rgb(working)
                    if owns_working:
                        working.close()
                    working = flattened
                    owns_working = True
                elif working.mode != "RGB":
                    converted = working.convert("RGB")
                    if owns_working:
                        working.close()
                    working = converted
                    owns_working = True

                norm_w, norm_h = working.size
                if max_edge > 0 and max(norm_w, norm_h) > max_edge:
                    working.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                    norm_w, norm_h = working.size

                buf = io.BytesIO()
                working.save(buf, format="JPEG", quality=94)
                out_bytes = buf.getvalue()
            finally:
                if owns_working:
                    working.close()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            "Image exceeds safe pixel decompression limits.",
            status_code=413,
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Unsupported or corrupted image file. Please upload a PNG, JPEG, or WEBP photo.",
            status_code=415,
        ) from exc

    return PreparedImage(
        image_bytes=out_bytes,
        width=norm_w,
        height=norm_h,
        original_format=orig_format,
        image_sha256=image_sha256,
    )


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def build_analyze_response(
    raw_result: dict[str, Any],
    *,
    model_key: ModelVariant,
    total_latency_ms: int,
    image_sha256: str,
    default_width: int = 0,
    default_height: int = 0,
    include_raw: bool = False,
    schema_path: Path | None = None,
) -> AnalyzeResponse:
    """Parse and JSON-Schema-validate raw VLM output into the canonical API response."""
    raw_output = str(raw_result.get("raw_output") or "")
    parse_res = parse_model_output(raw_output)

    resolved_schema = schema_path or get_schema_path()
    errors: list[str] = []
    schema_valid = False
    if parse_res.parsed is not None:
        schema_errors = validate_record_schema(parse_res.parsed, schema_path=resolved_schema)
        schema_valid = len(schema_errors) == 0
        errors.extend(schema_errors)
        if not parse_res.strict_json_valid and parse_res.error:
            errors.insert(0, f"Non-strict JSON wrapper detected ({parse_res.error})")
    else:
        errors.append(parse_res.error or "Model output could not be parsed as a JSON object.")

    strict_schema_valid = bool(parse_res.strict_json_valid and schema_valid)

    metadata = ResponseMetadata(
        model=model_key,
        model_id=str(raw_result.get("model_id") or resolve_model_source(model_key)),
        base_model=str(raw_result.get("base_model") or BASE_MODEL_ID),
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        latency_ms=_safe_int(total_latency_ms, 0),
        inference_latency_ms=_safe_int(raw_result.get("inference_latency_ms"), total_latency_ms),
        prompt_tokens=_safe_int(raw_result.get("prompt_tokens"), 0),
        completion_tokens=_safe_int(raw_result.get("completion_tokens"), 0),
        image_width=_safe_int(raw_result.get("image_width"), default_width) or default_width,
        image_height=_safe_int(raw_result.get("image_height"), default_height) or default_height,
        image_sha256=image_sha256,
        gpu=str(raw_result.get("gpu") or "H100"),
        attn_implementation=str(raw_result.get("attn_implementation") or "unknown"),
        raw_output=raw_output if (include_raw or parse_res.parsed is None) else None,
    )

    return AnalyzeResponse(
        record=parse_res.parsed,
        validation=ValidationInfo(
            strict_json_valid=parse_res.strict_json_valid,
            lenient_json_valid=parse_res.lenient_json_valid,
            schema_valid=schema_valid,
            strict_schema_valid=strict_schema_valid,
            errors=errors,
        ),
        metadata=metadata,
    )


def _extract_record_meds(resp: AnalyzeResponse | None) -> list[dict[str, Any]] | None:
    """Return list of medication dicts if a parsed record exists, or `None` if unparsed."""
    if resp is None or not isinstance(resp.record, dict):
        return None
    meds = resp.record.get("medications")
    if not isinstance(meds, list):
        return []
    return [m for m in meds if isinstance(m, dict)]


def _norm_time_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out = set()
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.add(normalize_clock_time(item) or item.strip())
    return sorted(out)


def _norm_period_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return sorted({str(p).lower().strip() for p in raw if isinstance(p, str) and p.strip()})


def summarize_comparison(
    finetuned: AnalyzeResponse | None,
    base: AnalyzeResponse | None,
    *,
    total_latency_ms: int,
    image_sha256: str,
) -> ComparisonSummary:
    """Compute a concise Base vs. Fine-Tuned clinical delta summary for live judge comparison."""
    ft_meds = _extract_record_meds(finetuned)
    base_meds = _extract_record_meds(base)

    differences: list[ActionDifference] = []
    if ft_meds is not None and base_meds is not None:
        matched, unmatched_base, unmatched_ft = match_medications(base_meds, ft_meds)
        for bi, fi, _sim in matched:
            bm = base_meds[bi]
            fm = ft_meds[fi]
            changed: list[str] = []

            b_action = _optional_str(bm.get("proposed_action"))
            f_action = _optional_str(fm.get("proposed_action"))
            if b_action != f_action:
                changed.append("proposed_action")

            if normalize_dosage(bm.get("dosage")) != normalize_dosage(fm.get("dosage")):
                changed.append("dosage")

            if _norm_time_list(bm.get("explicit_times")) != _norm_time_list(
                fm.get("explicit_times")
            ):
                changed.append("explicit_times")

            if _norm_period_list(bm.get("timing_periods")) != _norm_period_list(
                fm.get("timing_periods")
            ):
                changed.append("timing_periods")

            if bool(bm.get("needs_verification")) != bool(fm.get("needs_verification")):
                changed.append("needs_verification")

            if _optional_str(bm.get("effective_date")) != _optional_str(fm.get("effective_date")):
                changed.append("effective_date")

            if normalize_text(_optional_str(bm.get("hold_until_or_condition"))) != normalize_text(
                _optional_str(fm.get("hold_until_or_condition"))
            ):
                changed.append("hold_until_or_condition")

            if changed:
                med_label = _optional_str(fm.get("name")) or _optional_str(bm.get("name")) or "Unknown"
                differences.append(
                    ActionDifference(
                        medication=med_label,
                        base_action=b_action,
                        finetuned_action=f_action,
                        base_dosage=_optional_str(bm.get("dosage")),
                        finetuned_dosage=_optional_str(fm.get("dosage")),
                        changed_fields=changed,
                    )
                )

        for bi in unmatched_base:
            bm = base_meds[bi]
            differences.append(
                ActionDifference(
                    medication=_optional_str(bm.get("name")) or "Unknown medication",
                    base_action=_optional_str(bm.get("proposed_action")),
                    finetuned_action=None,
                    base_dosage=_optional_str(bm.get("dosage")),
                    finetuned_dosage=None,
                    changed_fields=["only_in_base"],
                )
            )
        for fi in unmatched_ft:
            fm = ft_meds[fi]
            differences.append(
                ActionDifference(
                    medication=_optional_str(fm.get("name")) or "Unknown medication",
                    base_action=None,
                    finetuned_action=_optional_str(fm.get("proposed_action")),
                    base_dosage=None,
                    finetuned_dosage=_optional_str(fm.get("dosage")),
                    changed_fields=["only_in_finetuned"],
                )
            )

    def _record_field(resp: AnalyzeResponse | None, key: str) -> str | None:
        if resp is None or not isinstance(resp.record, dict):
            return None
        return _optional_str(resp.record.get(key))

    ft_has_record = ft_meds is not None
    base_has_record = base_meds is not None
    doc_date_differs: bool | None = None
    if ft_has_record and base_has_record:
        doc_date_differs = _record_field(finetuned, "document_date") != _record_field(
            base, "document_date"
        )

    return ComparisonSummary(
        total_latency_ms=_safe_int(total_latency_ms, 0),
        image_sha256=image_sha256,
        finetuned_schema_valid=finetuned.validation.schema_valid if finetuned is not None else None,
        base_schema_valid=base.validation.schema_valid if base is not None else None,
        finetuned_document_type=_record_field(finetuned, "document_type"),
        base_document_type=_record_field(base, "document_type"),
        document_date_differs=doc_date_differs,
        finetuned_medication_count=len(ft_meds) if ft_meds is not None else None,
        base_medication_count=len(base_meds) if base_meds is not None else None,
        finetuned_reminder_count=(
            sum(1 for m in ft_meds if m.get("proposed_action") == "create_reminder")
            if ft_meds is not None
            else None
        ),
        base_reminder_count=(
            sum(1 for m in base_meds if m.get("proposed_action") == "create_reminder")
            if base_meds is not None
            else None
        ),
        finetuned_needs_review_count=(
            sum(1 for m in ft_meds if m.get("proposed_action") == "needs_review")
            if ft_meds is not None
            else None
        ),
        base_needs_review_count=(
            sum(1 for m in base_meds if m.get("proposed_action") == "needs_review")
            if base_meds is not None
            else None
        ),
        action_differences=differences,
    )


# ---------------------------------------------------------------------------
# Modal H100 GPU Inference Worker
# ---------------------------------------------------------------------------


@app.cls(
    image=inference_image,
    env=_SERVE_RUNTIME_ENV,
    gpu="H100",
    timeout=300,
    startup_timeout=360,
    scaledown_window=30,
    max_containers=2,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        CHECKPOINTS_MOUNT: checkpoints_vol,
    },
    secrets=get_runtime_secrets(include_wandb=False),
)
class MedicalVlmInference:
    """Stateful Modal H100 worker serving `Qwen/Qwen3.5-4B` (Halo SFT or Base)."""

    model_key: str = modal.parameter(default="finetuned")
    checkpoint_path: str = modal.parameter(default=SERVE_CHECKPOINT_PATH)

    @modal.enter()
    def load_model(self) -> None:
        # Import Halo first so `halo/kernels/hub_kernel_dispatch.py` binds FLA/Triton kernels
        # for Qwen3.5 GatedDeltaNet layers instead of falling back to slow pure-PyTorch scans.
        self.halo_kernels_loaded = False
        try:
            import halo  # noqa: F401

            self.halo_kernels_loaded = True
        except ImportError as exc:
            print(
                f"[serve] WARNING: Failed to import halo kernels ({exc}); "
                "GatedDeltaNet layers may fall back to slow pure-PyTorch scan.",
                flush=True,
            )

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        t0 = time.perf_counter()
        self.model_source = resolve_model_source(self.model_key, self.checkpoint_path)
        if self.model_source.startswith(CHECKPOINTS_MOUNT):
            checkpoints_vol.reload()
            if not is_checkpoint_ready(self.model_source):
                raise RuntimeError(
                    f"Fine-tuned checkpoint not found or incomplete at {self.model_source}"
                )

        proc_kwargs: dict[str, Any] = {
            "trust_remote_code": False,
            "size": {
                "shortest_edge": DEFAULT_VLM_MIN_PIXELS,
                "longest_edge": DEFAULT_VLM_MAX_PIXELS,
            },
        }
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_source, **proc_kwargs)
        except TypeError:
            proc_kwargs.pop("size", None)
            proc_kwargs["min_pixels"] = DEFAULT_VLM_MIN_PIXELS
            proc_kwargs["max_pixels"] = DEFAULT_VLM_MAX_PIXELS
            self.processor = AutoProcessor.from_pretrained(self.model_source, **proc_kwargs)

        model_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": False,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_source,
                attn_implementation="flash_attention_2",
                **model_kwargs,
            )
            self.attn_used = "flash_attention_2"
        except Exception as exc:  # noqa: BLE001
            print(f"[serve] FA2 load fallback ({exc}); loading default attention", flush=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_source,
                **model_kwargs,
            )
            self.attn_used = "default"

        self.model.eval()
        self.gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
        self._cache_committed_after_infer = False

        try:
            hf_cache_vol.commit()
        except Exception as exc:  # noqa: BLE001
            print(f"[serve] Non-fatal hf_cache_vol.commit() error on load: {exc}", flush=True)

        load_s = time.perf_counter() - t0
        print(
            f"[serve] Loaded variant={self.model_key} source={self.model_source} "
            f"attn={self.attn_used} halo_kernels={self.halo_kernels_loaded} "
            f"gpu={self.gpu_name} in {load_s:.1f}s",
            flush=True,
        )

    @modal.method()
    def predict(
        self,
        image_bytes: bytes,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Run deterministic greedy VLM inference on a single preprocessed document photo."""
        import torch

        t0 = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image_obj = ImageOps.exif_transpose(opened).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_obj},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            rendered_prompt = self.processor.apply_chat_template(
                messages,
                enable_thinking=enable_thinking,
                **template_kwargs,
            )
        except TypeError:
            rendered_prompt = self.processor.apply_chat_template(messages, **template_kwargs)

        model_inputs = self.processor(
            text=[rendered_prompt],
            images=[image_obj],
            padding=True,
            return_tensors="pt",
        )
        model_inputs = {
            k: v.to(self.model.device) if hasattr(v, "to") else v
            for k, v in model_inputs.items()
        }
        prompt_len = int(model_inputs["input_ids"].shape[1])

        tokenizer = self.processor.tokenizer
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )

        new_token_ids = generated_ids[0][prompt_len:]
        raw_text = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000)
        comp_tokens = int(new_token_ids.shape[0])

        if not self._cache_committed_after_infer:
            self._cache_committed_after_infer = True
            try:
                hf_cache_vol.commit()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[serve] Non-fatal hf_cache_vol.commit() error after first infer: {exc}",
                    flush=True,
                )

        print(
            f"[serve] variant={self.model_key} size={image_obj.width}x{image_obj.height} "
            f"prompt_tok={prompt_len} comp_tok={comp_tokens} latency_ms={latency_ms}",
            flush=True,
        )
        return {
            "raw_output": raw_text,
            "model_key": self.model_key,
            "model_id": self.model_source,
            "base_model": BASE_MODEL_ID,
            "inference_latency_ms": latency_ms,
            "prompt_tokens": prompt_len,
            "completion_tokens": comp_tokens,
            "image_width": image_obj.width,
            "image_height": image_obj.height,
            "gpu": self.gpu_name,
            "attn_implementation": self.attn_used,
        }


# ---------------------------------------------------------------------------
# FastAPI Application Factory (Testable Locally + Mounted on Modal ASGI)
# ---------------------------------------------------------------------------

InferenceFn = Callable[[ModelVariant, bytes, str], Awaitable[dict[str, Any]]]
CheckpointProbeFn = Callable[[], bool | Awaitable[bool]]


class _CachedModalCheckpointProbe:
    """Async, lock-guarded TTL cache for `/health` checkpoint checks (avoids event-loop stalls)."""

    def __init__(self, checkpoint_path: str, ttl_s: float = HEALTH_PROBE_TTL_S) -> None:
        self._checkpoint_path = checkpoint_path
        self._ttl_s = ttl_s
        self._lock: asyncio.Lock | None = None
        self._cached_ready: bool | None = None
        self._cached_at: float = 0.0

    async def __call__(self) -> bool:
        now = time.monotonic()
        if self._cached_ready is not None and (now - self._cached_at) < self._ttl_s:
            return self._cached_ready

        if self._lock is None:
            self._lock = asyncio.Lock()

        async with self._lock:
            now = time.monotonic()
            if self._cached_ready is not None and (now - self._cached_at) < self._ttl_s:
                return self._cached_ready

            try:
                await checkpoints_vol.reload.aio()
            except Exception as exc:  # noqa: BLE001
                print(f"[api] Non-fatal checkpoints_vol.reload.aio() warning: {exc}", flush=True)

            ready = await asyncio.to_thread(is_checkpoint_ready, self._checkpoint_path)
            self._cached_ready = ready
            self._cached_at = time.monotonic()
            return ready


async def _modal_inference_dispatch(
    model_key: ModelVariant,
    image_bytes: bytes,
    prompt: str,
) -> dict[str, Any]:
    worker = MedicalVlmInference(model_key=model_key, checkpoint_path=SERVE_CHECKPOINT_PATH)
    return await worker.predict.remote.aio(
        image_bytes=image_bytes,
        prompt=prompt,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        enable_thinking=False,
    )


def create_fastapi_app(
    *,
    inference_fn: InferenceFn | None = None,
    checkpoint_probe_fn: CheckpointProbeFn | None = None,
    cors_origins: list[str] | None = None,
    schema_path: Path | None = None,
    prompt_text: str | None = None,
    checkpoint_path: str | None = None,
    auth_token: str | None = None,
) -> FastAPI:
    """Build the FastAPI app with optional dependency injection for fast local tests."""
    resolved_ckpt = checkpoint_path or os.environ.get(
        "ELDERLY_MED_CHECKPOINT_PATH",
        SERVE_CHECKPOINT_PATH,
    )
    resolved_infer = inference_fn or _modal_inference_dispatch
    resolved_probe: CheckpointProbeFn = checkpoint_probe_fn or _CachedModalCheckpointProbe(
        resolved_ckpt
    )
    resolved_origins = cors_origins if cors_origins is not None else parse_cors_origins()
    resolved_schema = schema_path or get_schema_path()
    resolved_prompt = prompt_text if prompt_text is not None else get_prompt_text()
    resolved_auth_token = (
        auth_token if auth_token is not None else os.environ.get("API_AUTH_TOKEN", "")
    ).strip()
    auth_required = bool(resolved_auth_token)

    api = FastAPI(
        title="Elderly Personal Medical Agent API",
        description=(
            "Modal-hosted Qwen/Qwen3.5-4B VLM fine-tuned with White Circle Halo on H100 "
            "for US medical paperwork extraction, action judgment, and safety abstention."
        ),
        version="1.0.0",
        docs_url=None if auth_required else "/docs",
        redoc_url=None if auth_required else "/redoc",
        openapi_url=None if auth_required else "/openapi.json",
    )

    if auth_required:

        @api.middleware("http")
        async def enforce_api_auth(request: Request, call_next):
            if request.method == "POST" and request.url.path in {"/analyze", "/compare"}:
                supplied = extract_bearer_or_api_key(request)
                if not supplied or not hmac.compare_digest(supplied, resolved_auth_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Missing or invalid API authentication token."},
                        headers={"WWW-Authenticate": "Bearer"},
                    )
            return await call_next(request)

    # Register CORSMiddleware AFTER auth middleware so Starlette runs it outermost:
    # OPTIONS preflights succeed cleanly and 401 responses still carry CORS headers.
    api.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Authorization", "Content-Type", "X-API-Key"],
    )

    preprocess_sem: asyncio.Semaphore | None = None

    def _get_preprocess_sem() -> asyncio.Semaphore:
        nonlocal preprocess_sem
        if preprocess_sem is None:
            preprocess_sem = asyncio.Semaphore(IMAGE_PREPROCESS_CONCURRENCY)
        return preprocess_sem

    def _check_content_length(request: Request) -> None:
        raw_cl = request.headers.get("content-length")
        if not raw_cl:
            return
        try:
            content_len = int(raw_cl)
        except ValueError:
            return
        if content_len > MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded payload exceeds the {MAX_UPLOAD_MB} MB size limit.",
            )

    async def _read_and_prepare_upload(request: Request, file: UploadFile) -> PreparedImage:
        _check_content_length(request)
        try:
            # Read at most MAX_UPLOAD_BYTES + 1 bytes to prevent oversized uploads exhausting RAM.
            raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await file.close()

        async with _get_preprocess_sem():
            try:
                return await asyncio.to_thread(prepare_uploaded_image, raw_bytes)
            except ImageValidationError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    async def _probe_checkpoint() -> bool:
        result = resolved_probe()
        if inspect.isawaitable(result):
            return bool(await result)
        return bool(result)

    @api.get("/")
    async def root() -> dict[str, Any]:
        endpoints = {
            "health": "GET /health",
            "analyze": "POST /analyze?model=finetuned|base",
            "compare": "POST /compare",
        }
        if not auth_required:
            endpoints["docs"] = "GET /docs"
        return {
            "service": SERVE_APP_NAME,
            "status": "ok",
            "auth_required": auth_required,
            "endpoints": endpoints,
        }

    @api.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        ft_ready = await _probe_checkpoint()
        available: list[ModelVariant] = ["finetuned", "base"] if ft_ready else ["base"]
        return HealthResponse(
            status="ok" if ft_ready else "degraded",
            service=SERVE_APP_NAME,
            default_model="finetuned",
            available_models=available,
            models={
                "finetuned": ModelStatus(
                    model_id=resolved_ckpt,
                    checkpoint_ready=ft_ready,
                    base_model=BASE_MODEL_ID,
                    training_method="halo_sft",
                ),
                "base": ModelStatus(
                    model_id=BASE_MODEL_ID,
                    checkpoint_ready=True,
                    base_model=BASE_MODEL_ID,
                    training_method="none",
                ),
            },
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            max_upload_mb=MAX_UPLOAD_MB,
            gpu="H100",
            auth_required=auth_required,
        )

    @api.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(
        request: Request,
        file: Annotated[
            UploadFile,
            File(
                description="Photo of US-style medical paperwork or caregiver note (PNG/JPEG/WEBP).",
            ),
        ],
        model: Annotated[
            ModelVariant,
            Query(
                description="Model variant: 'finetuned' (Halo SFT) or 'base' (untouched Qwen/Qwen3.5-4B).",
            ),
        ] = "finetuned",
        include_raw: Annotated[
            bool,
            Query(
                description="Include raw model output string in metadata for debugging.",
            ),
        ] = False,
    ) -> AnalyzeResponse:
        t0 = time.perf_counter()
        prepared = await _read_and_prepare_upload(request, file)
        try:
            raw_result = await resolved_infer(model, prepared.image_bytes, resolved_prompt)
        except HTTPException:
            raise
        except Exception as exc:
            print(
                f"[api] Inference error model={model} sha256={prepared.image_sha256[:12]}: {exc}",
                flush=True,
            )
            raise HTTPException(
                status_code=502,
                detail=f"Model inference failed for variant '{model}'. Please try again.",
            ) from exc

        total_ms = round((time.perf_counter() - t0) * 1000)
        response = build_analyze_response(
            raw_result,
            model_key=model,
            total_latency_ms=total_ms,
            image_sha256=prepared.image_sha256,
            default_width=prepared.width,
            default_height=prepared.height,
            include_raw=include_raw,
            schema_path=resolved_schema,
        )
        doc_type = (
            response.record.get("document_type") if isinstance(response.record, dict) else None
        )
        meds = _extract_record_meds(response)
        med_count = len(meds) if meds is not None else -1
        print(
            f"[api] /analyze model={model} sha256={prepared.image_sha256[:12]} "
            f"schema_valid={response.validation.schema_valid} doc_type={doc_type} "
            f"meds={med_count} latency_ms={total_ms}",
            flush=True,
        )
        return response

    @api.post("/compare", response_model=CompareResponse)
    async def compare(
        request: Request,
        file: Annotated[
            UploadFile,
            File(
                description="Photo to run concurrently through Base and Fine-Tuned Qwen/Qwen3.5-4B.",
            ),
        ],
        include_raw: Annotated[
            bool,
            Query(
                description="Include raw model outputs in metadata for both variants.",
            ),
        ] = False,
    ) -> CompareResponse:
        t0 = time.perf_counter()
        prepared = await _read_and_prepare_upload(request, file)

        async def _run_variant(variant: ModelVariant) -> AnalyzeResponse:
            vt0 = time.perf_counter()
            raw_res = await resolved_infer(variant, prepared.image_bytes, resolved_prompt)
            v_ms = round((time.perf_counter() - vt0) * 1000)
            return build_analyze_response(
                raw_res,
                model_key=variant,
                total_latency_ms=v_ms,
                image_sha256=prepared.image_sha256,
                default_width=prepared.width,
                default_height=prepared.height,
                include_raw=include_raw,
                schema_path=resolved_schema,
            )

        ft_out, base_out = await asyncio.gather(
            _run_variant("finetuned"),
            _run_variant("base"),
            return_exceptions=True,
        )

        # Propagate task cancellation / SystemExit / KeyboardInterrupt instead of swallowing them.
        for outcome in (ft_out, base_out):
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome

        errors: dict[str, str] = {}
        ft_resp: AnalyzeResponse | None = None
        base_resp: AnalyzeResponse | None = None

        if isinstance(ft_out, Exception):
            print(
                f"[api] /compare finetuned error sha256={prepared.image_sha256[:12]}: {ft_out}",
                flush=True,
            )
            errors["finetuned"] = "Fine-tuned model inference failed."
        else:
            ft_resp = ft_out

        if isinstance(base_out, Exception):
            print(
                f"[api] /compare base error sha256={prepared.image_sha256[:12]}: {base_out}",
                flush=True,
            )
            errors["base"] = "Base model inference failed."
        else:
            base_resp = base_out

        if ft_resp is None and base_resp is None:
            raise HTTPException(
                status_code=502,
                detail="Both fine-tuned and base model inference failed.",
            )

        total_ms = round((time.perf_counter() - t0) * 1000)
        summary = summarize_comparison(
            ft_resp,
            base_resp,
            total_latency_ms=total_ms,
            image_sha256=prepared.image_sha256,
        )
        print(
            f"[api] /compare sha256={prepared.image_sha256[:12]} "
            f"ft_valid={summary.finetuned_schema_valid} base_valid={summary.base_schema_valid} "
            f"diffs={len(summary.action_differences)} total_ms={total_ms}",
            flush=True,
        )
        return CompareResponse(
            finetuned=ft_resp,
            base=base_resp,
            errors=errors,
            comparison=summary,
        )

    return api


@app.function(
    image=api_gateway_image,
    env=_SERVE_RUNTIME_ENV,
    cpu=1.0,
    memory=2048,
    timeout=360,
    scaledown_window=30,
    max_containers=2,
    volumes={CHECKPOINTS_MOUNT: checkpoints_vol},
    secrets=get_api_gateway_secrets(),
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label=SERVE_APP_NAME)
def web_api() -> FastAPI:
    """Modal ASGI entrypoint exposing the FastAPI gateway on HTTPS."""
    return create_fastapi_app()
