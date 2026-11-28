"""Unit tests for Phase 3 data pipeline: OpenFDA cache, MedOCR enrichment, HTML rendering,
safety slice guarantees, holdout builder, and Halo VLM SFT export + zero-leakage gates.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from PIL import Image

from data.scripts.build_eval_holdout import build_eval_holdout
from data.scripts.enrich_medocr import (
    classify_medocr_row,
    enrich_lab_report_row,
    enrich_non_medical_row,
    enrich_prescription_row,
)
from data.scripts.export_halo_format import (
    estimate_qwen35_vlm_tokens,
    export_halo_v1_dataset,
    stratified_train_val_split,
    validate_and_check_leakage,
)
from data.scripts.fetch_openfda import (
    build_drug_lookup,
    fetch_geriatric_drug_catalog,
)
from data.scripts.make_safety_slice import generate_safety_slice
from data.scripts.render_summaries import generate_rendered_summaries
from data.scripts.render_utils import (
    apply_camera_augmentation,
    render_document_pil,
    render_template_html,
)
from ml.rewards import load_prompt, score_prediction, validate_record_schema

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_openfda_catalog_schema_and_lookup(tmp_path: Path) -> None:
    out_file = tmp_path / "geriatric_drugs.json"
    payload = fetch_geriatric_drug_catalog(out_path=out_file, offline=True, limit=15)
    assert out_file.is_file()
    assert payload["stats"]["total_drugs"] == 15
    assert payload["stats"]["interaction_pairs"] >= 10
    for drug in payload["drugs"]:
        assert drug["generic_name"]
        assert drug["standard_strengths"]
        assert drug["drug_class"]
        assert isinstance(drug["warnings"], list)
        assert isinstance(drug["aliases"], list) and len(drug["aliases"]) >= 1

    lookup = build_drug_lookup(payload)
    assert "lisinopril" in lookup
    assert "cozaar" in lookup
    assert lookup["cozaar"]["generic_name"] == "losartan potassium"


def test_medocr_enrichment_and_conflict_filtering(tmp_path: Path) -> None:
    catalog = fetch_geriatric_drug_catalog(out_path=tmp_path / "cat.json", offline=True)
    lookup = build_drug_lookup(catalog)
    conflicts = {frozenset(p["drugs"]) for p in catalog["interaction_pairs"]}

    # 1. Clear schedule + PRN + ambiguous schedule prescription
    rx_text = (
        "<s_ocr> doctor_name: Dr. A. Smith clinic_name: City Clinic clinic_address: 10 Main St. "
        "patient_name: John Doe patient_age: 74 date: 2024-12-16 medications: "
        "- Metformin 500 mg - Take twice daily "
        "- Acetaminophen 500 mg - As needed for pain "
        "- Omeprazole 20 mg - Before meals signature: Dr. A. Smith </s>"
    )
    assert classify_medocr_row(rx_text) == "prescription"
    rec = enrich_prescription_row(rx_text, lookup, conflicts)
    assert rec is not None
    assert validate_record_schema(rec) == []
    assert score_prediction(rec, rec, source_text=rx_text).reward >= 0.99

    actions = {m["name"]: m["proposed_action"] for m in rec["medications"]}
    assert actions["Metformin"] == "create_reminder"
    assert actions["Acetaminophen"] == "prn_no_schedule"
    assert actions["Omeprazole"] == "needs_review"

    # Accidental duplicate drug class (Lisinopril + Losartan) in synthetic medocr is filtered out
    conflict_rx = (
        "<s_ocr> date: 2024-12-16 medications: "
        "- Lisinopril 10 mg - Take once daily "
        "- Losartan 50 mg - Take once daily signature: Dr. X </s>"
    )
    assert enrich_prescription_row(conflict_rx, lookup, conflicts) is None

    # 2. Lab report enrichment
    lab_text = (
        "**DEPARTMENT OF BIOCHEMISTRY** | Report Date | : 16-Apr-2025 07:47 AM | "
        "**Parameter** | **Results** | **Biological Reference** --- | --- | --- "
        "CRP QUANTITATIVE | 0.23 mg/dL | < 0.50 mg/dL "
        "IONIC CALCIUM | 4.96 mg/dl | 4.4 - 5.2 mg/dl"
    )
    assert classify_medocr_row(lab_text) == "lab_report"
    lab_rec = enrich_lab_report_row(lab_text)
    assert lab_rec is not None
    assert lab_rec["document_type"] == "lab_report"
    assert lab_rec["document_date"] == "2025-04-16"
    assert len(lab_rec["clinical_summary"]["vitals"]) == 2
    assert validate_record_schema(lab_rec) == []
    assert score_prediction(lab_rec, lab_rec, source_text=lab_text).reward >= 0.99

    # 3. Non-medical receipt
    receipt_text = "CORNER STORE #12 SUBTOTAL 14.50 TAX 1.16 TOTAL 15.66 CASH THANK YOU"
    assert classify_medocr_row(receipt_text) == "non_medical"
    nm_rec = enrich_non_medical_row()
    assert nm_rec["document_type"] == "non_medical"
    assert nm_rec["document_date"] is None
    assert nm_rec["medications"] == []
    assert validate_record_schema(nm_rec) == []
    assert score_prediction(nm_rec, nm_rec, source_text=receipt_text).reward == 1.0


def test_html_templates_and_camera_augmentation() -> None:
    # Verify all 6 Jinja2 HTML templates render cleanly without error
    rx_html = render_template_html(
        "prescription.html",
        {
            "header_title": "TEST CLINIC",
            "header_subtitle": "RX",
            "patient_line": "Pat One",
            "date_line": "11/10/2026",
            "dx_line": "HTN",
            "med_lines": ["1. Lisinopril 10 mg PO daily"],
            "followup_line": "F/U 3 mo",
            "prescriber_line": "Dr. A MD",
        },
    )
    assert "Lisinopril 10 mg" in rx_html

    disch_html = render_template_html(
        "discharge_summary.html",
        {
            "header_title": "TEST HOSP",
            "header_subtitle": "AVS",
            "patient_line": "Pat One",
            "date_line": "11/10/2026",
            "dx_line": "HTN",
            "vitals_line": "BP 126/78",
            "sections": [{"title": "Continue", "items": [{"text": "CONTINUE Lisinopril 10 mg"}]}],
            "followup_lines": ["Follow up in 1 week."],
        },
    )
    assert "CONTINUE Lisinopril" in disch_html

    cg_html = render_template_html(
        "caregiver_note.html",
        {"header_title": "LOG", "header_subtitle": "Note", "body_lines": ["Took 10 mg at 8 AM"]},
    )
    assert "Took 10 mg" in cg_html

    pb_html = render_template_html(
        "pill_bottle.html",
        {
            "header_title": "PHARM",
            "header_subtitle": "RX",
            "rx_meta_left": "Rx #1",
            "rx_meta_right": "Qty 30",
            "drug_headline": "LISINOPRIL 10 MG",
            "sig_line": "TAKE 1 TAB DAILY",
            "extra_lines": ["Dr. A"],
        },
    )
    assert "LISINOPRIL" in pb_html

    lab_html = render_template_html(
        "lab_report.html",
        {
            "header_title": "LAB",
            "header_subtitle": "BMP",
            "meta_line": "Date 11/10/2026",
            "lab_rows": [{"name": "Potassium", "value": "5.5 mEq/L", "flag": "[HIGH]", "ref_range": "3.5-5.0"}],
            "clinician_note": "HOLD Spironolactone",
        },
    )
    assert "Potassium" in lab_html

    rec_html = render_template_html(
        "receipt.html",
        {"header_title": "STORE", "header_subtitle": "RECEIPT", "body_lines": ["TOTAL $9.99"]},
    )
    assert "TOTAL $9.99" in rec_html

    # Test PIL rendering + standard and heavy phone camera augmentation
    rng = random.Random(7)
    base_img = render_document_pil(
        template="pill_bottle",
        header_title="TEST PHARMACY",
        header_subtitle="RX LABEL",
        body_lines=["Rx #123", "INSULIN GLARGINE", "INJECT 18 UNITS AT BEDTIME"],
        rng=rng,
        glare_phrases=["18 UNITS"],
    )
    std_aug = apply_camera_augmentation(base_img, rng, heavy_phone_sim=False)
    heavy_aug = apply_camera_augmentation(base_img, rng, heavy_phone_sim=True)
    assert std_aug.mode == "RGB" and std_aug.width > 0
    assert heavy_aug.mode == "RGB" and heavy_aug.width > 0


def test_end_to_end_mini_v1_pipeline_and_zero_leakage(tmp_path: Path) -> None:
    v1_root = tmp_path / "v1"

    # 1. Rendered summaries (PIL mode for fast deterministic test)
    rnd_manifest = generate_rendered_summaries(
        out_root=v1_root, total_count=12, seed=101, use_chrome=False, max_workers=2
    )
    assert rnd_manifest["num_rows"] == 12

    # 2. Safety slice
    saf_manifest = generate_safety_slice(out_root=v1_root, total_count=16, seed=102)
    assert saf_manifest["num_rows"] == 16

    # Verify safety guarantees on generated safety slice rows
    saf_rows = [
        json.loads(line)
        for line in (v1_root / "sources" / "safety_slice.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in saf_rows:
        ref = r["reference"]
        assert validate_record_schema(ref) == []
        if r["category"] in {"safety_glare_occluded", "safety_blur_occluded", "safety_crop_occluded"}:
            assert any(
                m["dosage"] is None
                and m["proposed_action"] == "needs_review"
                and m["needs_verification"] is True
                for m in ref["medications"]
            )
        if r["category"] == "safety_non_medical":
            assert ref["document_type"] == "non_medical"
            assert ref["document_date"] is None
            assert ref["medications"] == []
            assert any(f["code"] == "non_medical_image" for f in ref["safety_flags"])

    # 3. Synthesize a tiny medocr_enriched.jsonl so export_halo_v1_dataset exercises all 3 sources
    medocr_img_dir = v1_root / "images" / "medocr"
    medocr_img_dir.mkdir(parents=True, exist_ok=True)
    medocr_img = medocr_img_dir / "medocr_tr_0001.png"
    Image.new("RGB", (400, 300), (245, 245, 245)).save(medocr_img, format="PNG")
    medocr_row = {
        "case_id": "medocr_tr_0001",
        "source": "medocr_vision_dataset",
        "category": "medocr_non_medical",
        "image_path": "images/medocr/medocr_tr_0001.png",
        "source_text": "MINI TEST STORE RECEIPT SUBTOTAL $4.00 TOTAL $4.00",
        "reference": enrich_non_medical_row(),
        "metadata": {"upstream_split": "train"},
    }
    (v1_root / "sources" / "medocr_enriched.jsonl").write_text(
        json.dumps(medocr_row) + "\n", encoding="utf-8"
    )

    # 4. Build uncontaminated eval_holdout (without needing MedOCR HF cache in test)
    holdout_dir = v1_root / "eval_holdout"
    hold_manifest = build_eval_holdout(
        out_dir=holdout_dir,
        real_photos_dir=tmp_path / "no_real_photos",
        seed=202,
        include_medocr_test=False,
    )
    assert hold_manifest["num_total_rows"] == 65
    assert hold_manifest["num_diagnostic_photo_rows"] == 15
    assert hold_manifest["diagnostic_photo_origin"] == "simulated_phone_photos"

    # 5. Export Halo VLM SFT format & run all verification gates
    export_manifest = export_halo_v1_dataset(
        v1_root=v1_root,
        val_ratio=0.15,
        seed=303,
        seed20_jsonl=None,
    )
    assert export_manifest["counts"]["train_plus_val"] == 29
    assert export_manifest["counts"]["eval_holdout"] == 65
    assert export_manifest["verification_gates"]["trainval_holdout_hash_overlap"] == 0
    assert export_manifest["verification_gates"]["trainval_holdout_text_overlap"] == 0
    assert export_manifest["verification_gates"]["trainval_holdout_patient_overlap"] == 0
    assert export_manifest["verification_gates"]["active_conflict_pair_contradictions"] == 0

    # Verify Halo SFT native HF save_to_disk DatasetDict round-trip (exact Halo local dir contract)
    from datasets import load_from_disk

    reloaded = load_from_disk(str(v1_root / "halo_sft_hf"))
    assert len(reloaded["train"]) + len(reloaded["validation"]) == 29
    sample_row = reloaded["train"][0]
    assert set(sample_row.keys()) == {"prompt", "images"}
    assert isinstance(sample_row["images"][0], Image.Image)

    # Verify Halo SFT JSONL row structure
    train_lines = (v1_root / "halo_sft" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(train_lines[0])
    assert set(first.keys()) == {"prompt", "images"}
    assert len(first["prompt"]) == 2
    assert first["prompt"][0]["role"] == "user"
    assert first["prompt"][1]["role"] == "assistant"
    assert isinstance(first["images"], list) and first["images"][0].startswith("/data/v1/images/")
    assert validate_record_schema(json.loads(first["prompt"][1]["content"])) == []


def test_zero_leakage_validator_detects_leakage(tmp_path: Path) -> None:
    v1_root = tmp_path / "v1"
    holdout_dir = v1_root / "eval_holdout"
    (v1_root / "images").mkdir(parents=True, exist_ok=True)
    (holdout_dir / "images").mkdir(parents=True, exist_ok=True)

    # Write identical image bytes into train and holdout -> must raise LEAKAGE
    img = Image.new("RGB", (320, 240), (240, 240, 240))
    img.save(v1_root / "images" / "a.png", format="PNG")
    img.save(holdout_dir / "images" / "b.png", format="PNG")

    ref = enrich_non_medical_row()
    row_a = {
        "case_id": "tr_1",
        "category": "non_medical",
        "image_path": "images/a.png",
        "source_text": "STORE A RECEIPT",
        "reference": ref,
    }
    row_b = {
        "case_id": "ho_1",
        "category": "non_medical",
        "image_path": "images/b.png",
        "source_text": "STORE B RECEIPT",
        "reference": ref,
    }
    with pytest.raises(ValueError, match="LEAKAGE"):
        validate_and_check_leakage(
            train_rows=[row_a],
            val_rows=[],
            holdout_rows=[row_b],
            v1_root=v1_root,
            holdout_dir=holdout_dir,
            prompt_text=load_prompt(),
            seed20_jsonl=None,
        )


def test_token_budget_and_stratified_split() -> None:
    est = estimate_qwen35_vlm_tokens(1280, 960, 4500, 1800)
    assert est["vision_tokens"] < 2000
    assert est["total_tokens"] < 4500

    dummy = [{"case_id": f"c{i}", "category": "cat_a" if i < 10 else "cat_b"} for i in range(20)]
    tr, va = stratified_train_val_split(dummy, val_ratio=0.2, seed=42)
    assert len(tr) + len(va) == 20
    assert {r["category"] for r in va} == {"cat_a", "cat_b"}


def test_crop_rx_geometry_hides_dosage_and_preserves_line1() -> None:
    import numpy as np

    rng = random.Random(11)
    # Render identical cropped page with and without the cropped suffix after ||CROP||:
    # the cropped output images must be pixel-identical (proving 0 pixels of dose leaked in).
    base_lines = [
        "Date: 12/01/2026  Patient: Test Patient (Age 75)",
        "",
        "1. Losartan 25 mg - Sig: 1 tab PO qAM on an empty stomach before breakfast",
        "2. Digoxin ||CROP|| 0.125 mg PO daily",
        "",
        "Test Clinic",
    ]
    empty_suffix_lines = list(base_lines)
    empty_suffix_lines[3] = "2. Digoxin ||CROP|| "

    img_with_dose = render_document_pil(
        template="prescription",
        header_title="TEST CLINIC",
        header_subtitle="PRESCRIPTION SUMMARY",
        body_lines=base_lines,
        rng=rng,
        theme_variant=0,
        crop_right_ratio=0.44,
    )
    img_without_dose = render_document_pil(
        template="prescription",
        header_title="TEST CLINIC",
        header_subtitle="PRESCRIPTION SUMMARY",
        body_lines=empty_suffix_lines,
        rng=rng,
        theme_variant=0,
        crop_right_ratio=0.44,
    )
    assert img_with_dose.size == img_without_dose.size
    assert np.array_equal(np.asarray(img_with_dose), np.asarray(img_without_dose))


def test_conflict_pair_contradiction_gate_rejects_active_conflict(tmp_path: Path) -> None:
    v1_root = tmp_path / "v1"
    holdout_dir = v1_root / "eval_holdout"
    (v1_root / "images").mkdir(parents=True, exist_ok=True)
    (holdout_dir / "images").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 240), (242, 242, 242)).save(v1_root / "images" / "c.png", format="PNG")

    bad_ref = {
        "document_type": "prescription",
        "document_date": "2026-11-20",
        "medications": [
            {
                "name": "Lisinopril",
                "generic_name": "lisinopril",
                "dosage": "10 mg",
                "frequency_raw": "1 tab PO daily",
                "doses_per_day": 1,
                "timing_periods": ["morning"],
                "explicit_times": [],
                "with_food": None,
                "duration_days": None,
                "proposed_action": "create_reminder",
                "effective_date": None,
                "hold_until_or_condition": None,
                "reported_time": None,
                "source_quote": "1. Lisinopril 10 mg daily",
                "warnings": [],
                "confidence": 0.95,
                "needs_verification": False,
            },
            {
                "name": "Spironolactone",
                "generic_name": "spironolactone",
                "dosage": "25 mg",
                "frequency_raw": "1 tab PO daily",
                "doses_per_day": 1,
                "timing_periods": ["morning"],
                "explicit_times": [],
                "with_food": None,
                "duration_days": None,
                "proposed_action": "create_reminder",
                "effective_date": None,
                "hold_until_or_condition": None,
                "reported_time": None,
                "source_quote": "2. Spironolactone 25 mg daily",
                "warnings": [],
                "confidence": 0.95,
                "needs_verification": False,
            },
        ],
        "clinical_summary": {"diagnoses": [], "vitals": {}, "follow_ups": [], "doctor_instructions": None},
        "elderly_summary": "Take Lisinopril 10 mg and Spironolactone 25 mg daily.",
        "safety_flags": [],
    }
    row = {
        "case_id": "bad_conflict_1",
        "category": "rx_shorthand",
        "image_path": "images/c.png",
        "source_text": "1. Lisinopril 10 mg daily\n2. Spironolactone 25 mg daily",
        "reference": bad_ref,
    }
    with pytest.raises(ValueError, match="CONFLICT CONTRADICTION"):
        validate_and_check_leakage(
            train_rows=[row],
            val_rows=[],
            holdout_rows=[],
            v1_root=v1_root,
            holdout_dir=holdout_dir,
            prompt_text=load_prompt(),
            seed20_jsonl=None,
        )


def test_run_eval_concurrency_sharding_and_chunk_cap(tmp_path: Path, monkeypatch) -> None:
    from ml.eval import run_eval

    # Build a 5-row dummy dataset
    eval_jsonl = tmp_path / "eval.jsonl"
    ref = enrich_non_medical_row()
    with eval_jsonl.open("w", encoding="utf-8") as fh:
        for i in range(5):
            fh.write(
                json.dumps(
                    {
                        "case_id": f"c_{i}",
                        "category": "non_medical",
                        "source_text": f"RECEIPT {i}",
                        "reference": ref,
                    }
                )
                + "\n"
            )

    seen_shards: list[list[dict]] = []

    class FakeMethod:
        def map(self, shards, kwargs=None):
            for sh in shards:
                seen_shards.append(sh)
                yield [
                    {
                        "case_id": item["case_id"],
                        "mode": item["mode"],
                        "raw_output": json.dumps(ref),
                        "latency_s": 0.5,
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                    }
                    for item in sh
                ]

    class FakeRunner:
        def __init__(self, **_kwargs):
            self.infer_batch = FakeMethod()

    monkeypatch.setattr(run_eval, "VlmEvalRunner", FakeRunner)

    with pytest.raises(ValueError, match="--concurrency"):
        run_eval.run_evaluation(
            dataset=str(eval_jsonl),
            report=str(tmp_path / "bad.md"),
            mode="text",
            concurrency=0,
        )

    # concurrency=2 on 5 rows would make shard=3, but chunk_size=2 in local RPC mode must cap at 2
    payload = run_eval.run_evaluation(
        dataset=str(eval_jsonl),
        report=str(tmp_path / "rep.md"),
        mode="text",
        concurrency=2,
        chunk_size=2,
    )
    assert payload["summary"]["overall"]["num_examples"] == 5
    assert [len(s) for s in seen_shards] == [2, 2, 1]
