"""Unit tests for Phase 2: modal_common, eval metrics/harness, and 20-case seed baseline."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from data.scripts.build_seed_baseline import build_seed_cases, generate_seed_baseline
from ml.eval.metrics import (
    EvalExampleResult,
    classify_failure_modes,
    compute_eval_summary,
    format_comparison_markdown,
    format_eval_markdown,
)
from ml.eval.run_eval import (
    load_eval_dataset,
    run_evaluation,
    score_predictions_against_dataset,
)
from ml.modal_common import get_runtime_secrets, load_primary_env
from ml.rewards import score_prediction, validate_record_schema

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_load_primary_env_ignores_secondary_modal_keys(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MODAL_TOKEN_ID=ak-primary\n"
        "MODAL_TOKEN_SECRET=as-primary\n"
        "MODAL_TOKEN_ID_2=ak-forbidden\n"
        "MODAL_TOKEN_SECRET_2=as-forbidden\n"
        "HF_TOKEN=hf-test\n",
        encoding="utf-8",
    )
    for k in (
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_TOKEN_ID_2",
        "MODAL_TOKEN_SECRET_2",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)

    loaded = load_primary_env(env_file)
    assert loaded["MODAL_TOKEN_ID"] == "set"
    assert loaded["MODAL_TOKEN_SECRET"] == "set"
    assert loaded["HF_TOKEN"] == "set"
    assert "MODAL_TOKEN_ID_2" not in loaded
    assert "MODAL_TOKEN_SECRET_2" not in loaded
    assert os.environ.get("MODAL_TOKEN_ID_2") is None
    assert os.environ.get("MODAL_TOKEN_SECRET_2") is None


def test_get_runtime_secrets_excludes_modal_tokens_and_noop_remote(
    tmp_path: Path, monkeypatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MODAL_TOKEN_ID=ak-primary\n"
        "MODAL_TOKEN_SECRET=as-primary\n"
        "MODAL_TOKEN_ID_2=ak-forbidden\n"
        "HF_TOKEN=hf-only\n",
        encoding="utf-8",
    )
    for k in ("MODAL_IS_REMOTE", "HF_TOKEN", "WANDB_API_KEY", "MODAL_TOKEN_ID"):
        monkeypatch.delenv(k, raising=False)

    secrets = get_runtime_secrets(env_file)
    assert len(secrets) == 1

    # Inside remote Modal containers, get_runtime_secrets preserves the 1-secret shape for hydration
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    assert len(get_runtime_secrets(env_file)) == 1


def test_seed_baseline_20_cases_schema_and_coverage(tmp_path: Path) -> None:
    cases = build_seed_cases()
    assert len(cases) == 20

    categories = {c.category for c in cases}
    required_categories = {
        "prescription_mixed_times",
        "prescription_sig_shorthand",
        "prescription_explicit_times",
        "pill_bottle",
        "multi_med_page",
        "discharge_stop_hold_prn",
        "temporary_hold",
        "discontinued_med",
        "prn_no_schedule",
        "caregiver_past_event",
        "caregiver_uncertain",
        "blurry_cropped_safety",
        "lab_report",
        "non_medical",
    }
    assert required_categories.issubset(categories)

    # Verify all 6 proposed_actions are represented across the 20 seed cases
    all_actions = {
        m["proposed_action"] for c in cases for m in c.reference.get("medications", [])
    }
    assert all_actions == {
        "create_reminder",
        "log_history_event",
        "mark_discontinued",
        "mark_held",
        "prn_no_schedule",
        "needs_review",
    }

    manifest = generate_seed_baseline(out_dir=tmp_path, seed=42)
    assert manifest["num_cases"] == 20
    assert manifest["jsonl_path"] == "eval.jsonl"

    rows = load_eval_dataset(tmp_path / "eval.jsonl")
    assert len(rows) == 20
    for row, case in zip(rows, cases, strict=True):
        assert Path(row["_resolved_image_path"]).is_file()
        assert validate_record_schema(row["reference"]) == []
        # Header title must be present in source_text for image-vs-text parity
        assert case.header_title in row["source_text"]

    # Golden Example #2 and seed_06 must agree on effective_date=None for continued Metoprolol
    golden_02 = json.loads(
        (
            REPO_ROOT / "shared" / "schema" / "examples" / "02_discharge_summary_stop_hold_prn.json"
        ).read_text(encoding="utf-8")
    )
    seed_06 = next(c for c in cases if c.case_id == "seed_06_discharge_stop_hold_prn")
    assert golden_02["medications"][0]["effective_date"] is None
    assert seed_06.reference["medications"][0]["effective_date"] is None


def test_metrics_summary_failure_taxonomy_and_markdown(tmp_path: Path) -> None:
    generate_seed_baseline(out_dir=tmp_path, seed=123)
    rows = load_eval_dataset(tmp_path / "eval.jsonl", limit=3)

    # Case 0: perfect prediction
    pred_0 = json.dumps(rows[0]["reference"])
    # Case 1: fabricate explicit_times on shorthand-only prescription + copy effective_date
    bad_ref_1 = copy.deepcopy(rows[1]["reference"])
    bad_ref_1["medications"][0]["explicit_times"] = ["08:00"]
    bad_ref_1["medications"][0]["effective_date"] = "2026-11-15"
    pred_1 = "```json\n" + json.dumps(bad_ref_1) + "\n```"
    # Case 2: invalid JSON
    pred_2 = "Sorry, I cannot read this."

    preds = [
        {
            "case_id": rows[0]["case_id"],
            "mode": "image",
            "raw_output": pred_0,
            "latency_s": 1.2,
            "prompt_tokens": 500,
            "completion_tokens": 300,
        },
        {
            "case_id": rows[1]["case_id"],
            "mode": "image",
            "raw_output": pred_1,
            "latency_s": 1.5,
            "prompt_tokens": 510,
            "completion_tokens": 320,
        },
        {
            "case_id": rows[2]["case_id"],
            "mode": "image",
            "raw_output": pred_2,
            "latency_s": 0.8,
            "prompt_tokens": 490,
            "completion_tokens": 12,
        },
    ]

    results = score_predictions_against_dataset(rows, preds, mode="image")
    assert len(results) == 3
    assert classify_failure_modes(results[0]) == []

    tags_1 = classify_failure_modes(results[1])
    assert "strict_json_wrapper" in tags_1
    assert "fabricated_explicit_time" in tags_1
    assert "fabricated_effective_date" in tags_1

    tags_2 = classify_failure_modes(results[2])
    assert tags_2 == ["json_parse_failure"]

    summary = compute_eval_summary(results)
    assert summary["overall"]["num_examples"] == 3
    assert summary["overall"]["fabricated_explicit_times_count"] == 1
    assert summary["performance"]["mean_latency_s"] > 0
    assert compute_eval_summary([])["overall"]["num_examples"] == 0

    md = format_eval_markdown(
        title="Test Report",
        model_id="Qwen/Qwen3.5-4B",
        dataset_label="test",
        mode="both",
        results=results,
        summary=summary,
        text_diagnostic_summary=summary,
    )
    assert "## 1. Overall Metrics" in md
    assert "## 2. Image vs. Verified-Transcription Diagnostic" in md
    assert "Document Type Accuracy" in md
    assert "fabricated_explicit_time" in md
    assert "fabricated_effective_date" in md
    assert "json_parse_failure" in md

    cmp_md = format_comparison_markdown(
        title="Base vs SFT",
        dataset_label="test",
        runs=[("Base", summary), ("SFT", summary)],
    )
    assert "| Metric | Base | SFT |" in cmp_md


def test_classify_failure_modes_detects_dropped_reminders_and_over_abstention() -> None:
    case = build_seed_cases()[0]
    dropped = copy.deepcopy(case.reference)
    # Turn active med into over-abstention (drops reminder + adds abstention FP)
    dropped["medications"][0]["proposed_action"] = "needs_review"
    dropped["medications"][0]["needs_verification"] = True

    ver = score_prediction(json.dumps(dropped), case.reference, source_text=case.source_text)
    ex = EvalExampleResult(
        case_id=case.case_id,
        category=case.category,
        mode="image",
        document_type="prescription",
        raw_output=json.dumps(dropped),
        parsed_output=dropped,
        verification=ver,
        reference=case.reference,
        source_text=case.source_text,
    )
    tags = classify_failure_modes(ex)
    assert "missed_active_reminder" in tags
    assert "over_abstention" in tags


def test_run_evaluation_offline_both_mode_and_error_paths(tmp_path: Path) -> None:
    generate_seed_baseline(out_dir=tmp_path, seed=99)
    eval_jsonl = tmp_path / "eval.jsonl"
    rows = load_eval_dataset(eval_jsonl, limit=2)

    preds_in = tmp_path / "preds.jsonl"
    with preds_in.open("w", encoding="utf-8") as fh:
        for mode in ("image", "text"):
            for row in rows:
                fh.write(
                    json.dumps(
                        {
                            "case_id": row["case_id"],
                            "mode": mode,
                            "raw_output": json.dumps(row["reference"]),
                            "latency_s": 1.0,
                            "prompt_tokens": 400,
                            "completion_tokens": 200,
                        }
                    )
                    + "\n"
                )

    report_md = tmp_path / "report.md"
    payload = run_evaluation(
        dataset=str(eval_jsonl),
        report=str(report_md),
        predictions_in=str(preds_in),
        mode="both",
        limit=2,
    )
    assert report_md.is_file()
    assert report_md.with_suffix(".summary.json").is_file()
    assert payload["summary"]["overall"]["mean_reward"] == 1.0
    assert payload["text_diagnostic_summary"]["overall"]["mean_reward"] == 1.0

    with pytest.raises(ValueError, match="--mode"):
        run_evaluation(dataset=str(eval_jsonl), report=str(report_md), mode="invalid")

    with pytest.raises(ValueError, match="Duplicate prediction"):
        dup = [
            {"case_id": rows[0]["case_id"], "mode": "image", "raw_output": "{}"},
            {"case_id": rows[0]["case_id"], "mode": "image", "raw_output": "{}"},
        ]
        score_predictions_against_dataset(rows[:1], dup, mode="image")


def test_eval_example_result_serialization() -> None:
    case = build_seed_cases()[0]
    ver = score_prediction(case.reference, case.reference, source_text=case.source_text)
    ex = EvalExampleResult(
        case_id=case.case_id,
        category=case.category,
        mode="image",
        document_type="prescription",
        raw_output="{}",
        parsed_output=case.reference,
        verification=ver,
        reference=case.reference,
        source_text=case.source_text,
        latency_s=1.2345,
    )
    d = ex.to_dict()
    assert d["case_id"] == case.case_id
    assert d["latency_s"] == 1.234
    assert d["verification"]["reward"] == 1.0
