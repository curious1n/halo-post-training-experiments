"""Modal H100 post-training wrapper for White Circle Halo (`Qwen/Qwen3.5-4B`).

Invokes `halo launch <method> <config.yaml> ...` inside the prebuilt
`public.ecr.aws/whitecircle/halo:hopper` container on 1x NVIDIA H100 80GB,
streams live training logs, verifies the exported HF SafeTensors + processor
artifacts, and persists the clean final checkpoint to Modal Volume
`elderly-med-checkpoints` under `/checkpoints/<run_name>`.

Examples:
    # 10-step smoke test
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run ml/train.py \
        --config ml/configs/halo_sft_qwen35_4b.yaml \
        --run-name qwen35-4b-sft-smoke10 \
        --max-steps 10 --eval-steps 5 --save-steps 10

    # Full Stage 1 Halo SFT run
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run ml/train.py \
        --config ml/configs/halo_sft_qwen35_4b.yaml \
        --run-name qwen35-4b-sft-v1
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.modal_common import (
    CHECKPOINTS_MOUNT,
    DATASETS_MOUNT,
    HF_CACHE_MOUNT,
    app,
    checkpoints_vol,
    datasets_vol,
    get_runtime_secrets,
    halo_training_image,
    hf_cache_vol,
)

HALO_WORKSPACE_DIR = "/workspace"
DEFAULT_SFT_CONFIG = REPO_ROOT / "ml" / "configs" / "halo_sft_qwen35_4b.yaml"
ALLOWED_METHODS = frozenset({"sft", "preference/smpo", "smpo"})
_METHOD_ALIAS = {"smpo": "preference/smpo"}


def load_and_validate_halo_config(config_path: Path) -> tuple[str, dict[str, Any]]:
    """Read a Halo YAML config file locally and enforce basic structural validity."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Halo config not found: {config_path}")
    raw_text = config_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise TypeError(f"Halo config {config_path} must be a YAML mapping")
    if not parsed.get("model_name_or_path"):
        raise ValueError(f"Halo config {config_path} missing 'model_name_or_path'")
    if not parsed.get("dataset"):
        raise ValueError(f"Halo config {config_path} missing 'dataset'")
    return raw_text, parsed


def sanitize_run_name(run_name: str) -> str:
    """Validate run_name so it maps cleanly to a single directory under `/checkpoints/`."""
    cleaned = run_name.strip().strip("/")
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid run_name {run_name!r}; must be a single safe directory name")
    return cleaned


def build_halo_launch_command(
    *,
    method: str,
    config_file: str,
    output_dir: str,
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    eval_steps: int = 0,
    save_steps: int = 0,
    save_strategy: str = "",
    report_to: str = "",
    extra_args: str = "",
) -> list[str]:
    """Assemble the exact `halo launch <method> <config> --key=value ...` argv list."""
    if method not in ALLOWED_METHODS:
        raise ValueError(f"Unsupported Halo method {method!r}; allowed: {sorted(ALLOWED_METHODS)}")
    resolved_method = _METHOD_ALIAS.get(method, method)

    cmd = [
        "halo",
        "launch",
        resolved_method,
        config_file,
        f"--output_dir={output_dir}",
        "--overwrite_output_dir=true",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if num_train_epochs > 0.0:
        cmd.append(f"--num_train_epochs={num_train_epochs}")
    if learning_rate > 0.0:
        cmd.append(f"--learning_rate={learning_rate}")
    if eval_steps > 0:
        cmd.append(f"--eval_steps={eval_steps}")
    if save_steps > 0:
        cmd.append(f"--save_steps={save_steps}")
    if save_strategy:
        cmd.append(f"--save_strategy={save_strategy}")
        if save_strategy == "no":
            cmd.append("--load_best_model_at_end=false")
    if report_to:
        cmd.append(f"--report_to={report_to}")
    if extra_args.strip():
        extras = shlex.split(extra_args)
        for token in extras:
            if not token.startswith("--") or "=" not in token:
                raise ValueError(
                    f"Halo CLI overrides must use --key=value syntax; got {token!r}"
                )
            key = token.split("=", 1)[0].lstrip("-").replace("-", "_")
            if key == "output_dir":
                raise ValueError(
                    "Do not pass --output_dir in --extra-args; ml/train.py manages staging output_dir"
                )
            cmd.append(token)
    return cmd


def resolve_effective_use_peft(parsed_cfg: dict[str, Any], extra_args: str = "") -> bool:
    """Resolve effective `use_peft` flag accounting for CLI overrides in `--extra-args`."""
    is_peft = bool(parsed_cfg.get("use_peft", False))
    if not extra_args.strip():
        return is_peft
    for token in shlex.split(extra_args):
        if token.startswith("--") and "=" in token:
            key, val = token.split("=", 1)
            if key.lstrip("-").replace("-", "_") == "use_peft":
                lowered = val.strip().lower()
                if lowered in {"true", "1", "yes"}:
                    is_peft = True
                elif lowered in {"false", "0", "no"}:
                    is_peft = False
    return is_peft


def _find_latest_trainer_state_path(run_dir: Path) -> Path | None:
    """Find the `trainer_state.json` with the highest global_step across root & checkpoint-*."""
    candidates: list[Path] = []
    root_state = run_dir / "trainer_state.json"
    if root_state.is_file():
        candidates.append(root_state)
    step_states = sorted(
        run_dir.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[-1])
        if p.parent.name.split("-")[-1].isdigit()
        else -1,
    )
    candidates.extend(step_states)

    best_path: Path | None = None
    best_rank: tuple[int, int] = (-1, -1)
    for cand in candidates:
        data = json.loads(cand.read_text(encoding="utf-8"))
        rank = (int(data.get("global_step", 0)), len(data.get("log_history") or []))
        if rank >= best_rank:
            best_rank = rank
            best_path = cand
    return best_path


def extract_trainer_metrics(run_dir: Path) -> dict[str, Any]:
    """Read highest-step `trainer_state.json` (root or checkpoint-*) and summarize loss curves."""
    best_path = _find_latest_trainer_state_path(run_dir)
    if best_path is None:
        return {"found": False, "train_losses": [], "eval_losses": []}

    best_state = json.loads(best_path.read_text(encoding="utf-8"))
    log_history = best_state.get("log_history") or []
    train_losses = [
        {
            "step": int(entry["step"]),
            "loss": round(float(entry["loss"]), 5),
            "learning_rate": entry.get("learning_rate"),
            "grad_norm": entry.get("grad_norm"),
            **(
                {"mean_token_accuracy": round(float(entry["mean_token_accuracy"]), 5)}
                if "mean_token_accuracy" in entry
                else {}
            ),
        }
        for entry in log_history
        if "loss" in entry and "step" in entry
    ]
    eval_losses = [
        {
            "step": int(entry["step"]),
            "eval_loss": round(float(entry["eval_loss"]), 5),
            **(
                {"eval_mean_token_accuracy": round(float(entry["eval_mean_token_accuracy"]), 5)}
                if "eval_mean_token_accuracy" in entry
                else {}
            ),
        }
        for entry in log_history
        if "eval_loss" in entry and "step" in entry
    ]
    return {
        "found": True,
        "source_path": str(best_path),
        "global_step": best_state.get("global_step"),
        "epoch": best_state.get("epoch"),
        "best_metric": best_state.get("best_metric"),
        "best_model_checkpoint": best_state.get("best_model_checkpoint"),
        "initial_train_loss": train_losses[0]["loss"] if train_losses else None,
        "final_train_loss": train_losses[-1]["loss"] if train_losses else None,
        "min_eval_loss": min((e["eval_loss"] for e in eval_losses), default=None),
        "train_losses": train_losses,
        "eval_losses": eval_losses,
    }


def _dir_has_weights(directory: Path, *, is_peft: bool = False) -> bool:
    if not directory.is_dir():
        return False
    files = {p.name for p in directory.iterdir() if p.is_file()}
    if is_peft:
        return "adapter_model.safetensors" in files
    return (
        "model.safetensors" in files
        or "model.safetensors.index.json" in files
        or any(name.endswith(".safetensors") for name in files)
    )


def resolve_export_source_dir(run_dir: Path, *, is_peft: bool = False) -> Path:
    """Locate the authoritative HF model directory produced by Halo.

    Depending on trainer/save settings, Halo writes final SafeTensors either directly
    in `output_dir` or inside `output_dir/checkpoint-<step>/` (with `best_model_checkpoint`
    recorded in `trainer_state.json` when `load_best_model_at_end: true`).
    """
    if _dir_has_weights(run_dir, is_peft=is_peft):
        return run_dir

    # Prefer `best_model_checkpoint` recorded in trainer_state.json when available.
    metrics = extract_trainer_metrics(run_dir)
    best_ckpt = metrics.get("best_model_checkpoint")
    if isinstance(best_ckpt, str) and best_ckpt:
        best_path = Path(best_ckpt)
        if not best_path.is_absolute():
            best_path = run_dir / best_ckpt
        if _dir_has_weights(best_path, is_peft=is_peft):
            return best_path

    # Otherwise fall back to the highest-step `checkpoint-*` subdirectory with weights.
    step_dirs = sorted(
        (d for d in run_dir.glob("checkpoint-*") if d.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        reverse=True,
    )
    for cand in step_dirs:
        if _dir_has_weights(cand, is_peft=is_peft):
            return cand

    entries = sorted(p.name for p in run_dir.iterdir()) if run_dir.is_dir() else []
    raise RuntimeError(
        f"No {'PEFT adapter' if is_peft else 'SafeTensors'} weights found in {run_dir} "
        f"or its checkpoint-* subdirectories (entries: {entries})"
    )


def verify_exported_checkpoint(export_dir: Path, *, is_peft: bool = False) -> dict[str, Any]:
    """Verify that a Halo checkpoint directory contains valid HF SafeTensors + processor files."""
    if not export_dir.is_dir():
        raise FileNotFoundError(f"Export directory does not exist: {export_dir}")

    files = sorted(p.name for p in export_dir.iterdir() if p.is_file())
    if is_peft:
        has_weights = "adapter_model.safetensors" in files
        has_config = "adapter_config.json" in files
    else:
        has_weights = _dir_has_weights(export_dir, is_peft=False)
        has_config = "config.json" in files

    has_tokenizer = "tokenizer_config.json" in files or "tokenizer.json" in files
    has_processor = (
        "preprocessor_config.json" in files or "processor_config.json" in files
    )

    missing: list[str] = []
    if not has_weights:
        missing.append("adapter_model.safetensors" if is_peft else "model*.safetensors")
    if not has_config:
        missing.append("adapter_config.json" if is_peft else "config.json")
    if not has_tokenizer:
        missing.append("tokenizer_config.json")
    if not is_peft and not has_processor:
        missing.append("preprocessor_config.json / processor_config.json")

    if missing:
        raise RuntimeError(
            f"Exported checkpoint at {export_dir} is missing required artifacts: {missing} "
            f"(present files: {files})"
        )

    total_bytes = sum(
        p.stat().st_size for p in export_dir.rglob("*") if p.is_file()
    )
    safetensor_files = [
        name for name in files if name.endswith(".safetensors")
    ]
    return {
        "verified": True,
        "export_source_dir": str(export_dir),
        "is_peft": is_peft,
        "has_processor": has_processor,
        "safetensor_files": safetensor_files,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "top_level_files": files,
    }


def copy_clean_export_to_destination(
    export_src_dir: Path,
    dst_dir: Path,
    *,
    run_root_dir: Path | None = None,
    include_logs: bool = True,
) -> list[str]:
    """Copy final exported model/processor/tokenizer files (excluding intermediate checkpoints)."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    skip_runtime_files = {"scheduler.pt", "optimizer.pt", "rng_state.pth", "scaler.pt"}
    copied: list[str] = []
    for entry in sorted(export_src_dir.iterdir()):
        if entry.name.startswith("checkpoint-") or entry.name in skip_runtime_files:
            continue
        if entry.name.startswith("optimizer_shard_") or entry.name.startswith("rng_state_"):
            continue
        if not include_logs and entry.name in {"log", "run.log", "runs"}:
            continue
        target = dst_dir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)
        copied.append(entry.name)

    # Carry over top-level run logs / README / trainer_state from run_root_dir when exporting
    # from a `checkpoint-*` subdirectory.
    root = run_root_dir or export_src_dir
    if include_logs and root.is_dir() and root.resolve() != export_src_dir.resolve():
        for extra_name in ("run.log", "log", "README.md"):
            src_extra = root / extra_name
            dst_extra = dst_dir / extra_name
            if src_extra.exists() and not dst_extra.exists():
                if src_extra.is_dir():
                    shutil.copytree(src_extra, dst_extra)
                else:
                    shutil.copy2(src_extra, dst_extra)
                copied.append(extra_name)

    # Always preserve the highest-step trainer_state.json at the export root (even if
    # `export_src_dir` was an earlier `best_model_checkpoint` that already had its own state).
    latest_state = _find_latest_trainer_state_path(root)
    if latest_state is not None:
        shutil.copy2(latest_state, dst_dir / "trainer_state.json")
        copied.append("trainer_state.json")

    return sorted(set(copied))


@app.function(
    image=halo_training_image,
    gpu="H100",
    timeout=14400,
    volumes={
        DATASETS_MOUNT: datasets_vol,
        CHECKPOINTS_MOUNT: checkpoints_vol,
        HF_CACHE_MOUNT: hf_cache_vol,
    },
    secrets=get_runtime_secrets(),
)
def run_halo_training(
    *,
    config_yaml_text: str,
    run_name: str,
    method: str = "sft",
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    eval_steps: int = 0,
    save_steps: int = 0,
    save_strategy: str = "",
    report_to: str = "",
    merge_peft: bool = False,
    extra_args: str = "",
) -> dict[str, Any]:
    """Execute White Circle Halo training on a Modal H100 and persist checkpoint to Volume."""
    import torch

    t0 = time.perf_counter()
    safe_name = sanitize_run_name(run_name)

    datasets_vol.reload()
    checkpoints_vol.reload()

    parsed_cfg = yaml.safe_load(config_yaml_text)
    if not isinstance(parsed_cfg, dict):
        raise TypeError("Halo config YAML must parse to a mapping")
    is_peft = resolve_effective_use_peft(parsed_cfg, extra_args=extra_args)
    dataset_field = parsed_cfg.get("dataset")
    if not dataset_field:
        raise ValueError("Halo config YAML missing required 'dataset' field")

    effective_save_strategy = save_strategy or str(parsed_cfg.get("save_strategy", "steps"))
    effective_save_steps = save_steps if save_steps > 0 else int(parsed_cfg.get("save_steps", 0) or 0)
    if (
        effective_save_strategy == "steps"
        and max_steps > 0
        and effective_save_steps > max_steps
    ):
        print(
            f"[train] Warning: max_steps={max_steps} < save_steps={effective_save_steps}; "
            "no step checkpoint will be written unless --save-steps <= --max-steps.",
            flush=True,
        )

    # Verify local volume dataset paths exist before starting model load
    dataset_entries = [dataset_field] if isinstance(dataset_field, str) else list(dataset_field)
    for ds_entry in dataset_entries:
        if isinstance(ds_entry, str) and ds_entry.startswith(DATASETS_MOUNT):
            ds_path = Path(ds_entry.split("@")[0])
            if not ds_path.exists():
                raise FileNotFoundError(
                    f"Dataset path {ds_path} not found on Modal Volume `{DATASETS_MOUNT}`"
                )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    gpu_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[train] Starting Halo `{method}` run `{safe_name}` on {gpu_name} ({gpu_total_gb} GiB)",
        flush=True,
    )

    # Stage config & intermediate checkpoints on fast local NVMe; sync clean export to Volume.
    local_work_root = Path("/tmp/halo_runs") / safe_name
    if local_work_root.exists():
        shutil.rmtree(local_work_root)
    local_work_root.mkdir(parents=True, exist_ok=True)

    local_config_path = local_work_root / "halo_config.yaml"
    local_config_path.write_text(config_yaml_text, encoding="utf-8")

    local_output_dir = local_work_root / "output"
    cmd = build_halo_launch_command(
        method=method,
        config_file=str(local_config_path),
        output_dir=str(local_output_dir),
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_strategy=save_strategy,
        report_to=report_to,
        extra_args=extra_args,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{HALO_WORKSPACE_DIR}:{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else HALO_WORKSPACE_DIR
    )
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[train] Exec: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=HALO_WORKSPACE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    tail_lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail_lines.append(line.rstrip("\n"))
        if len(tail_lines) > 120:
            tail_lines.pop(0)
    returncode = proc.wait()
    train_elapsed_s = round(time.perf_counter() - t0, 2)

    # Persist newly cached HF weights / Triton kernels even if training failed mid-way
    try:
        hf_cache_vol.commit()
    except Exception as exc:  # noqa: BLE001
        print(f"[train] Warning: non-fatal hf_cache_vol.commit() error: {exc}", flush=True)

    if returncode != 0:
        raise RuntimeError(
            f"Halo training failed (exit={returncode}) after {train_elapsed_s}s.\n"
            f"Last log lines:\n" + "\n".join(tail_lines[-40:])
        )

    # Check decoded sample if Halo wrote it (confirms Qwen3.5 chat template rendering)
    decoded_sample_preview = ""
    sample_file = local_output_dir / "log" / "train_sample.txt"
    if sample_file.is_file():
        sample_text = sample_file.read_text(encoding="utf-8", errors="replace")
        decoded_sample_preview = sample_text[:1500]
        print("\n[train] Decoded training sample preview (first 600 chars):", flush=True)
        print(sample_text[:600], flush=True)

    trainer_metrics = extract_trainer_metrics(local_output_dir)

    if effective_save_strategy == "no":
        print(
            "[train] save_strategy=no; skipping checkpoint export and Modal Volume commit.",
            flush=True,
        )
        return {
            "run_name": safe_name,
            "method": method,
            "gpu": gpu_name,
            "gpu_total_gb": gpu_total_gb,
            "model_name_or_path": parsed_cfg.get("model_name_or_path"),
            "dataset": dataset_field,
            "is_peft": is_peft,
            "command": cmd,
            "elapsed_seconds": train_elapsed_s,
            "volume_checkpoint_path": "",
            "merged_volume_checkpoint_path": "",
            "copied_entries": [],
            "export_verification": {"verified": False, "skipped_reason": "save_strategy=no"},
            "trainer_metrics": trainer_metrics,
            "decoded_sample_preview": decoded_sample_preview,
        }

    export_src_dir = resolve_export_source_dir(local_output_dir, is_peft=is_peft)
    verify_exported_checkpoint(export_src_dir, is_peft=is_peft)
    print(f"[train] Resolved authoritative export directory: {export_src_dir}", flush=True)

    # Optional PEFT adapter merge into standalone HF SafeTensors checkpoint
    merged_volume_path = ""
    merged_export_verification: dict[str, Any] | None = None
    if merge_peft and not is_peft:
        print(
            "[train] Warning: --merge-peft was set on a full fine-tune (`use_peft=false`); ignoring.",
            flush=True,
        )
    elif is_peft and merge_peft:
        merged_local_dir = local_work_root / "merged"
        merge_cmd = [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(export_src_dir),
            "--output_dir",
            str(merged_local_dir),
            "--dtype",
            "bfloat16",
        ]
        print(f"[train] Merging PEFT adapters: {' '.join(merge_cmd)}", flush=True)
        subprocess.run(merge_cmd, cwd=HALO_WORKSPACE_DIR, env=env, check=True)
        verify_exported_checkpoint(merged_local_dir, is_peft=False)

        merged_dst = Path(CHECKPOINTS_MOUNT) / f"{safe_name}-merged"
        copy_clean_export_to_destination(merged_local_dir, merged_dst, include_logs=False)
        shutil.copy2(local_config_path, merged_dst / "halo_config.yaml")
        merged_export_verification = verify_exported_checkpoint(merged_dst, is_peft=False)
        merged_volume_path = str(merged_dst)

    # Sync clean final export to Modal Volume `/checkpoints/<run_name>`
    volume_dst = Path(CHECKPOINTS_MOUNT) / safe_name
    print(f"[train] Syncing clean HF export from {export_src_dir} to {volume_dst} ...", flush=True)
    copied_entries = copy_clean_export_to_destination(
        export_src_dir,
        volume_dst,
        run_root_dir=local_output_dir,
        include_logs=True,
    )
    shutil.copy2(local_config_path, volume_dst / "halo_config.yaml")
    export_verification = verify_exported_checkpoint(volume_dst, is_peft=is_peft)
    export_verification["export_source_dir"] = str(export_src_dir)

    summary: dict[str, Any] = {
        "run_name": safe_name,
        "method": method,
        "gpu": gpu_name,
        "gpu_total_gb": gpu_total_gb,
        "model_name_or_path": parsed_cfg.get("model_name_or_path"),
        "dataset": dataset_field,
        "is_peft": is_peft,
        "command": cmd,
        "elapsed_seconds": train_elapsed_s,
        "volume_checkpoint_path": str(volume_dst),
        "merged_volume_checkpoint_path": merged_volume_path,
        "copied_entries": copied_entries,
        "export_verification": export_verification,
        "trainer_metrics": trainer_metrics,
        "decoded_sample_preview": decoded_sample_preview,
    }
    if merged_export_verification is not None:
        summary["merged_export_verification"] = merged_export_verification
    summary_text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (volume_dst / "training_summary.json").write_text(summary_text, encoding="utf-8")
    if merged_volume_path:
        (Path(merged_volume_path) / "training_summary.json").write_text(
            summary_text, encoding="utf-8"
        )

    checkpoints_vol.commit()
    print(
        f"[train] Committed checkpoint to {volume_dst} "
        f"({export_verification['total_size_mb']} MB, elapsed={train_elapsed_s}s)",
        flush=True,
    )
    return summary


@app.local_entrypoint(name="train")
def main(
    config: str = str(DEFAULT_SFT_CONFIG),
    run_name: str = "qwen35-4b-sft-v1",
    method: str = "sft",
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    eval_steps: int = 0,
    save_steps: int = 0,
    save_strategy: str = "",
    report_to: str = "",
    merge_peft: bool = False,
    extra_args: str = "",
    summary_out: str = "",
) -> None:
    """Modal CLI entrypoint for launching Halo VLM post-training on H100."""
    config_path = Path(config)
    config_yaml_text, _ = load_and_validate_halo_config(config_path)
    safe_name = sanitize_run_name(run_name)

    summary = run_halo_training.remote(
        config_yaml_text=config_yaml_text,
        run_name=safe_name,
        method=method,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_strategy=save_strategy,
        report_to=report_to,
        merge_peft=merge_peft,
        extra_args=extra_args,
    )

    tm = summary.get("trainer_metrics") or {}
    ev = summary.get("export_verification") or {}
    print("\n=== Halo Training Complete ===")
    print(f"Run name:       {summary['run_name']}")
    print(f"Checkpoint:     {summary['volume_checkpoint_path']}")
    print(f"Elapsed:        {summary['elapsed_seconds']}s")
    print(f"Global step:    {tm.get('global_step')} (epoch={tm.get('epoch')})")
    print(
        f"Train loss:     {tm.get('initial_train_loss')} -> {tm.get('final_train_loss')} "
        f"(min eval_loss={tm.get('min_eval_loss')})"
    )
    print(
        f"Export size:    {ev.get('total_size_mb')} MB | "
        f"SafeTensors={ev.get('safetensor_files')} | processor={ev.get('has_processor')}"
    )

    if summary_out:
        out_path = Path(summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved summary:  {out_path}")
