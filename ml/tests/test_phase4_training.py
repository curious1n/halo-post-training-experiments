"""Unit tests for Phase 4 Halo SFT config, Modal trainer wrapper, and report helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.train import (
    DEFAULT_SFT_CONFIG,
    build_halo_launch_command,
    copy_clean_export_to_destination,
    extract_trainer_metrics,
    load_and_validate_halo_config,
    resolve_effective_use_peft,
    resolve_export_source_dir,
    sanitize_run_name,
    verify_exported_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_halo_sft_config_meets_qwen35_vlm_invariants() -> None:
    raw_text, cfg = load_and_validate_halo_config(DEFAULT_SFT_CONFIG)
    assert raw_text.strip()
    assert cfg["model_name_or_path"] == "Qwen/Qwen3.5-4B"
    assert cfg["dataset"] == "/data/v1/halo_sft_hf"
    assert cfg["conversation_field"] == "prompt"
    assert cfg["images_field"] == "images"

    # Required VLM invariants from Halo agent-docs
    assert cfg["remove_unused_columns"] is False
    assert cfg["packing"] is False
    assert not cfg.get("padding_free", False)
    assert not cfg.get("train_on_last_assistant_only", False)
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|im_start|>assistant\n"
    assert cfg["pad_token"] == "<|endoftext|>"
    assert cfg["eos_token"] == "<|im_end|>"
    assert cfg["gradient_checkpointing_kwargs"]["use_reentrant"] is False

    # Never set `test_size` on an already-split DatasetDict (would re-split curated validation)
    assert "test_size" not in cfg

    # Sequence & pixel budgets safely exceed v1 dataset bounds (max est. 5,271 tokens, 1280x1280)
    assert cfg["max_length"] >= 6144
    assert cfg["max_pixels"] >= 1280 * 1280
    assert cfg["min_pixels"] > 0

    # Eval and save steps align for load_best_model_at_end
    if cfg.get("load_best_model_at_end"):
        assert cfg["save_strategy"] == cfg["eval_strategy"]
        assert cfg["save_steps"] % cfg["eval_steps"] == 0


def test_load_and_validate_halo_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_and_validate_halo_config(tmp_path / "missing.yaml")

    bad_list = tmp_path / "list.yaml"
    bad_list.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_and_validate_halo_config(bad_list)

    missing_model = tmp_path / "no_model.yaml"
    missing_model.write_text("dataset: /data/v1/halo_sft_hf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model_name_or_path"):
        load_and_validate_halo_config(missing_model)

    missing_ds = tmp_path / "no_ds.yaml"
    missing_ds.write_text("model_name_or_path: Qwen/Qwen3.5-4B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dataset"):
        load_and_validate_halo_config(missing_ds)


def test_sanitize_run_name_rejects_traversal() -> None:
    assert sanitize_run_name("qwen35-4b-sft-v1") == "qwen35-4b-sft-v1"
    assert sanitize_run_name("/smoke-10/") == "smoke-10"
    for bad in ("", "   ", ".", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            sanitize_run_name(bad)


def test_build_halo_launch_command_overrides() -> None:
    cmd = build_halo_launch_command(
        method="sft",
        config_file="/tmp/halo.yaml",
        output_dir="/tmp/out",
        max_steps=10,
        num_train_epochs=2.0,
        learning_rate=1e-5,
        eval_steps=5,
        save_steps=10,
        report_to="none",
        extra_args="--seed=123 --warmup_steps=2",
    )
    assert cmd[:4] == ["halo", "launch", "sft", "/tmp/halo.yaml"]
    assert "--output_dir=/tmp/out" in cmd
    assert "--overwrite_output_dir=true" in cmd
    assert "--max_steps=10" in cmd
    assert "--num_train_epochs=2.0" in cmd
    assert "--learning_rate=1e-05" in cmd
    assert "--eval_steps=5" in cmd
    assert "--save_steps=10" in cmd
    assert "--report_to=none" in cmd
    assert "--seed=123" in cmd
    assert "--warmup_steps=2" in cmd

    # Disabling save_strategy automatically disables load_best_model_at_end
    cmd_nosave = build_halo_launch_command(
        method="smpo",
        config_file="/tmp/smpo.yaml",
        output_dir="/tmp/out",
        save_strategy="no",
    )
    assert cmd_nosave[2] == "preference/smpo"
    assert "--save_strategy=no" in cmd_nosave
    assert "--load_best_model_at_end=false" in cmd_nosave

    # Reject unsupported methods, bad override formats, and --output_dir overrides
    with pytest.raises(ValueError, match="Unsupported Halo method"):
        build_halo_launch_command(method="grpo", config_file="/tmp/a.yaml", output_dir="/tmp/o")

    with pytest.raises(ValueError, match="--key=value"):
        build_halo_launch_command(
            method="sft",
            config_file="/tmp/halo.yaml",
            output_dir="/tmp/out",
            extra_args="--seed 123",
        )

    with pytest.raises(ValueError, match="output_dir"):
        build_halo_launch_command(
            method="sft",
            config_file="/tmp/halo.yaml",
            output_dir="/tmp/out",
            extra_args="--output-dir=/tmp/hijack",
        )

    # Effective use_peft resolves CLI overrides cleanly
    assert resolve_effective_use_peft({"use_peft": False}, "--use_peft=true") is True
    assert resolve_effective_use_peft({"use_peft": True}, "--use-peft=false") is False
    assert resolve_effective_use_peft({"use_peft": False}, "--seed=42") is False


def test_verify_exported_checkpoint_and_clean_copy(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_out"
    run_dir.mkdir()
    (run_dir / "model-00001-of-00002.safetensors").write_bytes(b"weights1")
    (run_dir / "model-00002-of-00002.safetensors").write_bytes(b"weights2")
    (run_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (run_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (run_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "run.log").write_text("step 1 loss 0.5\n", encoding="utf-8")

    # Intermediate step checkpoint holding trainer_state.json
    ckpt_dir = run_dir / "checkpoint-10"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors").write_bytes(b"intermediate")
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 10,
                "epoch": 0.14,
                "best_metric": 0.31,
                "best_model_checkpoint": str(ckpt_dir),
                "log_history": [
                    {"step": 1, "loss": 0.85, "learning_rate": 1e-6, "mean_token_accuracy": 0.91},
                    {"step": 5, "eval_loss": 0.42, "eval_mean_token_accuracy": 0.95},
                    {"step": 10, "loss": 0.29, "learning_rate": 5e-6},
                    {"step": 10, "eval_loss": 0.31, "eval_mean_token_accuracy": 0.97},
                ],
            }
        ),
        encoding="utf-8",
    )

    ver = verify_exported_checkpoint(run_dir, is_peft=False)
    assert ver["verified"] is True
    assert ver["has_processor"] is True
    assert len(ver["safetensor_files"]) == 2

    metrics = extract_trainer_metrics(run_dir)
    assert metrics["found"] is True
    assert metrics["global_step"] == 10
    assert metrics["initial_train_loss"] == 0.85
    assert metrics["final_train_loss"] == 0.29
    assert metrics["min_eval_loss"] == 0.31
    assert metrics["eval_losses"][-1]["eval_mean_token_accuracy"] == 0.97

    dst_dir = tmp_path / "vol_export"
    copied = copy_clean_export_to_destination(run_dir, dst_dir, include_logs=True)
    assert "checkpoint-10" not in copied
    assert not (dst_dir / "checkpoint-10").exists()
    assert (dst_dir / "trainer_state.json").is_file()
    assert (dst_dir / "model.safetensors.index.json").is_file()
    assert (dst_dir / "preprocessor_config.json").is_file()

    # Missing processor fails verification for full VLM export
    bad_dir = tmp_path / "bad_export"
    bad_dir.mkdir()
    (bad_dir / "model.safetensors").write_bytes(b"w")
    (bad_dir / "config.json").write_text("{}", encoding="utf-8")
    (bad_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="processor_config"):
        verify_exported_checkpoint(bad_dir, is_peft=False)


def test_resolve_export_source_dir_uses_best_checkpoint_and_latest_trainer_state(
    tmp_path: Path,
) -> None:
    """When best_model_checkpoint is earlier than final step, export best weights + latest state."""
    run_dir = tmp_path / "halo_out"
    run_dir.mkdir()
    (run_dir / "README.md").write_text("# card\n", encoding="utf-8")
    (run_dir / "run.log").write_text("training log\n", encoding="utf-8")

    ckpt5 = run_dir / "checkpoint-5"
    ckpt5.mkdir()
    (ckpt5 / "model.safetensors").write_bytes(b"best_weights")
    (ckpt5 / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (ckpt5 / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (ckpt5 / "processor_config.json").write_text("{}", encoding="utf-8")
    (ckpt5 / "scheduler.pt").write_bytes(b"sched")
    # Earlier checkpoint has its own stale step-5 trainer_state.json
    (ckpt5 / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 5,
                "best_metric": 0.11,
                "best_model_checkpoint": "checkpoint-5",
                "log_history": [{"step": 5, "eval_loss": 0.11}],
            }
        ),
        encoding="utf-8",
    )

    ckpt10 = run_dir / "checkpoint-10"
    ckpt10.mkdir()
    (ckpt10 / "model.safetensors").write_bytes(b"later_weights")
    (ckpt10 / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (ckpt10 / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (ckpt10 / "processor_config.json").write_text("{}", encoding="utf-8")
    # Relative best_model_checkpoint path + full step-10 history
    (ckpt10 / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 10,
                "best_metric": 0.11,
                "best_model_checkpoint": "checkpoint-5",
                "log_history": [
                    {"step": 5, "eval_loss": 0.11},
                    {"step": 10, "eval_loss": 0.15},
                ],
            }
        ),
        encoding="utf-8",
    )

    resolved = resolve_export_source_dir(run_dir, is_peft=False)
    assert resolved == ckpt5

    dst = tmp_path / "volume_dst"
    copied = copy_clean_export_to_destination(resolved, dst, run_root_dir=run_dir, include_logs=True)
    assert (dst / "model.safetensors").read_bytes() == b"best_weights"
    assert (dst / "processor_config.json").is_file()
    assert (dst / "run.log").is_file()
    assert "scheduler.pt" not in copied
    assert not (dst / "scheduler.pt").exists()

    # Exported trainer_state.json must be the highest-step (step 10) state, not stale step 5
    exported_state = json.loads((dst / "trainer_state.json").read_text(encoding="utf-8"))
    assert exported_state["global_step"] == 10
    assert len(exported_state["log_history"]) == 2


def test_resolve_export_source_dir_peft_fallback_and_empty_error(tmp_path: Path) -> None:
    run_dir = tmp_path / "peft_out"
    run_dir.mkdir()
    for step in (5, 15):
        cdir = run_dir / f"checkpoint-{step}"
        cdir.mkdir()
        (cdir / "adapter_model.safetensors").write_bytes(f"w{step}".encode())
        (cdir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (cdir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    # Without trainer_state.json, resolves highest-step checkpoint-*
    assert resolve_export_source_dir(run_dir, is_peft=True) == run_dir / "checkpoint-15"
    ver = verify_exported_checkpoint(run_dir / "checkpoint-15", is_peft=True)
    assert ver["verified"] is True and ver["is_peft"] is True

    empty_dir = tmp_path / "empty_out"
    empty_dir.mkdir()
    (empty_dir / "README.md").write_text("only readme", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SafeTensors"):
        resolve_export_source_dir(empty_dir, is_peft=False)


def test_build_comparison_report_is_dynamic_with_no_hardcoded_v1_strings() -> None:
    from ml.eval.build_comparison import build_comparison_report

    ref_ok = {
        "document_type": "prescription",
        "document_date": "2026-12-01",
        "medications": [
            {
                "name": "Lisinopril",
                "generic_name": "lisinopril",
                "dosage": "10 mg",
                "frequency_raw": "1 tab PO QD",
                "doses_per_day": 1,
                "timing_periods": ["morning"],
                "explicit_times": [],
                "with_food": None,
                "duration_days": None,
                "proposed_action": "create_reminder",
                "effective_date": None,
                "hold_until_or_condition": None,
                "reported_time": None,
                "source_quote": "Lisinopril 10 mg - 1 tab PO QD",
                "warnings": [],
                "confidence": 0.95,
                "needs_verification": False,
            }
        ],
        "clinical_summary": {
            "diagnoses": [],
            "vitals": {},
            "follow_ups": [],
            "doctor_instructions": None,
        },
        "elderly_summary": "Take Lisinopril 10 mg once each morning.",
        "safety_flags": [],
    }
    bad_base = json.loads(json.dumps(ref_ok))
    bad_base["document_date"] = None
    bad_base["medications"][0]["explicit_times"] = ["08:00"]

    rows = [
        {
            "case_id": "synth_case_1",
            "category": "prescription_shorthand",
            "source_text": "Date: 2026-12-01\nLisinopril 10 mg - 1 tab PO QD",
            "reference": ref_ok,
            "metadata": {"is_real_photo": True},
        }
    ]
    base_img = [{"case_id": "synth_case_1", "mode": "image", "raw_output": json.dumps(bad_base)}]
    base_txt = [{"case_id": "synth_case_1", "mode": "text", "raw_output": json.dumps(ref_ok)}]
    sft_img = [{"case_id": "synth_case_1", "mode": "image", "raw_output": json.dumps(ref_ok)}]
    sft_txt = [{"case_id": "synth_case_1", "mode": "text", "raw_output": json.dumps(ref_ok)}]

    md, summary = build_comparison_report(
        holdout_rows=rows,
        photos15_rows=rows,
        base_holdout_preds=base_img,
        base_photos15_text_preds=base_txt,
        sft_holdout_preds=sft_img,
        sft_photos15_text_preds=sft_txt,
        sft_run_key="sft_custom",
    )
    assert "## 1. Full Holdout Comparison (1 Cases" in md
    assert "## 2. 1-Photo Diagnostic Slice" in md
    assert "## 5. Qualitative Analysis" in md
    assert "69 Cases" not in md
    assert "hold_35_caregiver_mixed" not in md
    assert "diag15_105_discharge_hold" not in md
    assert "| +0 |" not in md
    assert summary["diagnostic_photo_origin"] == "real_phone_photos"
    assert "sft_custom" in summary["runs"]
    assert summary["case_deltas"]["improved_count"] == 1
    assert summary["case_deltas"]["remaining_failure_count"] == 0
