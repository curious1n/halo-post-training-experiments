"""Shared Modal infrastructure for Elderly Personal Medical Agent.

Defines:
- Modal App (`elderly-medical-agent`)
- Shared persistent Volumes for datasets, checkpoints, and Hugging Face cache
- Prebuilt White Circle Halo container images (`halo:hopper` for training & Transformers VLM
  inference; `halo:vllm-0.32.0` for vLLM serving / enrichment)
- Primary-credential-only `.env` loading helpers (strictly enforcing AGENTS.md rules:
  never using `MODAL_TOKEN_ID_2` / `MODAL_TOKEN_SECRET_2` and never printing secrets)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# Required by Modal when pulling White Circle Halo's Python 3.12 Hopper/vLLM images
# so runtime dependencies mount cleanly without legacy pip rebuilds.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
ENV_FILE_PATH: Final[Path] = REPO_ROOT / ".env"

APP_NAME: Final[str] = "elderly-medical-agent"
SERVE_APP_NAME: Final[str] = "elderly-medical-agent-api"
BASE_MODEL_ID: Final[str] = "Qwen/Qwen3.5-4B"

HALO_HOPPER_IMAGE_URI: Final[str] = "public.ecr.aws/whitecircle/halo:hopper"
HALO_VLLM_IMAGE_URI: Final[str] = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"

DATASETS_VOLUME_NAME: Final[str] = "elderly-med-datasets"
CHECKPOINTS_VOLUME_NAME: Final[str] = "elderly-med-checkpoints"
HF_CACHE_VOLUME_NAME: Final[str] = "elderly-med-hf-cache"

DATASETS_MOUNT: Final[str] = "/data"
CHECKPOINTS_MOUNT: Final[str] = "/checkpoints"
HF_CACHE_MOUNT: Final[str] = "/hf-cache"

DEFAULT_FINETUNED_RUN_NAME: Final[str] = "qwen35-4b-sft-v1"
DEFAULT_FINETUNED_CHECKPOINT_PATH: Final[str] = f"{CHECKPOINTS_MOUNT}/{DEFAULT_FINETUNED_RUN_NAME}"
DEFAULT_VLM_MIN_PIXELS: Final[int] = 200704
DEFAULT_VLM_MAX_PIXELS: Final[int] = 1638400

# Strictly allowed keys from `.env` (never read secondary Modal credentials).
_ALLOWED_ENV_KEYS: Final[tuple[str, ...]] = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "WANDB_API_KEY",
    "API_AUTH_TOKEN",
)

COMMON_ENV_VARS: Final[dict[str, str]] = {
    "HF_HOME": HF_CACHE_MOUNT,
    "HF_DATASETS_CACHE": f"{HF_CACHE_MOUNT}/datasets",
    "TRITON_CACHE_DIR": f"{HF_CACHE_MOUNT}/triton",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_XET_HIGH_PERFORMANCE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
}


def load_primary_env(env_path: Path = ENV_FILE_PATH) -> dict[str, str]:
    """Load strictly allowed primary credentials from `.env` into `os.environ` if unset.

    Never reads `MODAL_TOKEN_ID_2` or `MODAL_TOKEN_SECRET_2` and never prints values.
    Returns a dict of loaded key names mapped to non-empty status booleans (not secret values).
    """
    loaded: dict[str, str] = {}
    file_vals: dict[str, str | None] = {}
    if env_path.is_file():
        from dotenv import dotenv_values

        file_vals = dotenv_values(env_path)

    for key in _ALLOWED_ENV_KEYS:
        val = os.environ.get(key) or file_vals.get(key)
        if val:
            os.environ[key] = val
            loaded[key] = "set"
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    return loaded


def get_runtime_secrets(
    env_path: Path = ENV_FILE_PATH,
    *,
    include_wandb: bool = True,
) -> list[modal.Secret]:
    """Build Modal runtime Secret list containing HF_TOKEN (and optional WANDB_API_KEY).

    Reads only allowed non-Modal tokens from environment / `.env`. Never embeds Modal tokens
    inside remote container secrets. Set `include_wandb=False` for least-privilege serving
    containers that do not log to W&B.
    """
    if not os.environ.get("MODAL_IS_REMOTE"):
        load_primary_env(env_path)
    keys = ("HF_TOKEN", "WANDB_API_KEY") if include_wandb else ("HF_TOKEN",)
    secret_dict: dict[str, str] = {}
    for key in keys:
        val = os.environ.get(key)
        if val:
            secret_dict[key] = val
    if not secret_dict:
        return []
    return [modal.Secret.from_dict(secret_dict)]


def get_api_gateway_secrets(env_path: Path = ENV_FILE_PATH) -> list[modal.Secret]:
    """Build least-privilege Modal Secret list for the CPU API gateway (`API_AUTH_TOKEN` only).

    Never injects `HF_TOKEN`, `WANDB_API_KEY`, or Modal admin tokens into the HTTP gateway.
    """
    if not os.environ.get("MODAL_IS_REMOTE"):
        load_primary_env(env_path)
    token = (os.environ.get("API_AUTH_TOKEN") or "").strip()
    if not token:
        return []
    return [modal.Secret.from_dict({"API_AUTH_TOKEN": token})]


# Load primary env locally when imported in CLI/client contexts (no-op inside remote Modal container).
if not os.environ.get("MODAL_IS_REMOTE"):
    load_primary_env()

app = modal.App(APP_NAME)

datasets_vol = modal.Volume.from_name(DATASETS_VOLUME_NAME, create_if_missing=True)
checkpoints_vol = modal.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

_halo_base_image = (
    modal.Image.from_registry(
        HALO_HOPPER_IMAGE_URI,
        setup_dockerfile_commands=["ENTRYPOINT []"],
    )
    .env(COMMON_ENV_VARS)
)

# Transformers + PEFT + FLA + FA2/FA3 inference image reusing the exact verified Hopper stack.
# Guarantees bit-aligned tokenization, chat template, and Qwen3.5 VLM processor parity with Halo SFT.
inference_image = (
    _halo_base_image
    .add_local_python_source("ml")
    .add_local_dir(REPO_ROOT / "shared", remote_path="/root/shared")
)

# Halo Hopper training image: adds pinned `tilelang` (--no-deps to preserve Halo's pinned PyTorch/FA2/FA3/FLA)
# so `flash-linear-attention` 0.6.0 uses its TileLang backward backend on H100 SM90 instead of tripping
# the Triton 3.4–3.7.0 Hopper codegen bug in `chunk_bwd_dqkwg` (fla-org/flash-linear-attention#640).
halo_training_image = (
    _halo_base_image
    .run_commands(
        "TORCH_VER_BEFORE=$(python -c 'import torch; print(torch.__version__)') && "
        "pip install --no-deps tilelang==0.1.16 z3-solver==4.15.8.0 cloudpickle==3.1.3 ml-dtypes==0.5.4 && "
        "python -c \"import os, tilelang, torch, fla; "
        "assert torch.__version__ == os.environ['TORCH_VER_BEFORE'], "
        "(torch.__version__, os.environ['TORCH_VER_BEFORE']); "
        "print('tilelang', tilelang.__version__, 'torch', torch.__version__, 'fla', fla.__version__)\""
    )
    .add_local_python_source("ml")
    .add_local_dir(REPO_ROOT / "shared", remote_path="/root/shared")
)

# Official White Circle Halo vLLM 0.32.0 image for high-throughput serving & batch enrichment.
vllm_inference_image = (
    modal.Image.from_registry(
        HALO_VLLM_IMAGE_URI,
        setup_dockerfile_commands=["ENTRYPOINT []"],
    )
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "TOKENIZERS_PARALLELISM": "false",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_python_source("ml")
    .add_local_dir(REPO_ROOT / "shared", remote_path="/root/shared")
)

# Lightweight CPU image for the FastAPI HTTP gateway (`ml/serve/api.py`).
# Keeps `GET /health`, upload validation, CORS, and JSON Schema verification fast (<50ms)
# without spinning up an H100 until inference is actually requested.
api_gateway_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi>=0.115.0",
        "jsonschema>=4.23.0",
        "pillow>=10.4.0",
        "pydantic>=2.10.0",
        "python-dotenv>=1.0.1",
        "python-multipart>=0.0.12",
    )
    .add_local_python_source("ml")
    .add_local_dir(REPO_ROOT / "shared", remote_path="/root/shared")
)
