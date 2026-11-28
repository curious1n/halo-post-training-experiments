"""Enrich verified rows from `naazimsnh02/medocr-vision-dataset` (MIT) into canonical v1 JSON targets.

Strictly consumes ONLY `train` and `validation` splits of `naazimsnh02/medocr-vision-dataset`
(cached under `data/raw/medocr/`) so the upstream `test` split stays 100% untouched for holdout.

Enriches ~240 verified rows across three sub-corpora:
1. Printed prescriptions (`<s_ocr>` structured annotations, ~140 rows):
   - Conditioned strictly on each row's ground-truth OCR text + OpenFDA geriatric drug catalog
   - Maps clear US schedules -> `create_reminder`, PRN -> `prn_no_schedule`, and
     ambiguous-frequency instructions (`As directed`, `Before meals` without frequency) -> `needs_review`
   - Skips accidental duplicate-class drug pairs to avoid label conflict with the safety slice
2. Printed clinical lab reports (`dikshaasinghhh/bajaj`, ~45 rows):
   - Extracts printed report/collection date (or `null` when redacted) and key lab analytes into `vitals`
   - Sets `document_type: "lab_report"`, `medications: []`, calm plain-language `elderly_summary`
3. Real photographed invoices & retail receipts (`mychen76/invoices-and-receipts_ocr_v1`, ~55 rows):
   - Enriched as `document_type: "non_medical"`, `document_date: null`, `medications: []`,
     and `non_medical_image` safety flag (fixing Phase 2 non-medical date leakage)

Every row is gated by `validate_record_schema == []` and
`score_prediction(ref, ref, source_text=gt_text).reward >= 0.99`.

Output (gitignored): `data/processed/v1/sources/medocr_enriched.jsonl` + `data/processed/v1/images/medocr/`
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.fetch_openfda import build_drug_lookup, load_geriatric_drug_catalog
from ml.rewards import score_prediction, validate_record_schema

DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "raw" / "medocr"
DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "processed" / "v1"

# Additional common non-geriatric drugs present in medocr <s_ocr> prescriptions
EXTRA_MEDOCR_DRUGS: dict[str, dict[str, Any]] = {
    "amoxicillin": {
        "generic_name": "amoxicillin",
        "drug_class": "penicillin_antibiotic",
        "warnings": ["Finish the full prescribed antibiotic course; report rash or hives."],
    },
    "ciprofloxacin": {
        "generic_name": "ciprofloxacin hydrochloride",
        "drug_class": "fluoroquinolone_antibiotic",
        "warnings": ["Drink plenty of fluids; report tendon pain or swelling immediately."],
    },
    "prednisone": {
        "generic_name": "prednisone",
        "drug_class": "corticosteroid",
        "warnings": ["Take with food to protect the stomach; do not stop suddenly without doctor advice."],
    },
}

# Exact mapping for the 10 instruction strings observed in medocr <s_ocr> prescriptions
MEDOCR_SIG_MAP: dict[str, dict[str, Any]] = {
    "take once daily": {
        "doses_per_day": 1,
        "timing_periods": ["morning"],
        "with_food": None,
        "proposed_action": "create_reminder",
        "needs_verification": False,
    },
    "take twice daily": {
        "doses_per_day": 2,
        "timing_periods": ["morning", "evening"],
        "with_food": None,
        "proposed_action": "create_reminder",
        "needs_verification": False,
    },
    "every 12 hours": {
        "doses_per_day": 2,
        "timing_periods": ["morning", "evening"],
        "with_food": None,
        "proposed_action": "create_reminder",
        "needs_verification": False,
    },
    "every 8 hours": {
        "doses_per_day": 3,
        "timing_periods": ["morning", "afternoon", "evening"],
        "with_food": None,
        "proposed_action": "create_reminder",
        "needs_verification": False,
    },
    "at bedtime": {
        "doses_per_day": 1,
        "timing_periods": ["bedtime"],
        "with_food": None,
        "proposed_action": "create_reminder",
        "needs_verification": False,
    },
    "as needed for pain": {
        "doses_per_day": None,
        "timing_periods": [],
        "with_food": None,
        "proposed_action": "prn_no_schedule",
        "needs_verification": False,
    },
    "as directed": {
        "doses_per_day": None,
        "timing_periods": [],
        "with_food": None,
        "proposed_action": "needs_review",
        "needs_verification": True,
    },
    "before meals": {
        "doses_per_day": None,
        "timing_periods": [],
        "with_food": "before_meal",
        "proposed_action": "needs_review",
        "needs_verification": True,
    },
    "after meals": {
        "doses_per_day": None,
        "timing_periods": [],
        "with_food": "after_meal",
        "proposed_action": "needs_review",
        "needs_verification": True,
    },
    "with food": {
        "doses_per_day": None,
        "timing_periods": [],
        "with_food": "with_meal",
        "proposed_action": "needs_review",
        "needs_verification": True,
    },
}

_MED_ITEM_RE = re.compile(
    r"-\s*([A-Za-z][A-Za-z0-9\s/-]+?)\s+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?))\s*-\s*([^-<]+?)(?=\s+-\s+[A-Z]|\s*$)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\bdate:\s*(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_LAB_DATE_RE = re.compile(
    r"(?:Report Date|Collection Date|Reported On|Sample Date)\s*(?:\|\s*:?|:)\s*(\d{1,2}-[A-Za-z]{3}-\d{4}|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_LAB_ROW_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9 ()/.-]{1,28}?)\s*\|\s*([0-9]+(?:\.[0-9]+)?\s*(?:mg/d[lL]|g/d[lL]|mEq/L|mmol/L|U/L|IU/L|%|K/uL|M/uL|fL|pg|ng/mL|pg/mL|mIU/L|uIU/mL|mm/hr|sec|g/L))",
)


def _parse_date_to_iso(raw: str) -> str | None:
    s = raw.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            if 1990 <= dt.year <= 2035:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def classify_medocr_row(text: str) -> str:
    """Classify a row of `naazimsnh02/medocr-vision-dataset` into prescription, lab_report, non_medical, or skip."""
    if not text or len(text.strip()) < 25:
        return "skip"
    if "<s_ocr>" in text and "medications:" in text:
        return "prescription"
    # Skip OMR forms or noisy LLM wrapper preambles
    low = text.lower()
    if "here is the extracted text" in low or "████" in text or "omr" in low[:120]:
        return "skip"
    if (
        "|" in text
        and not any(kw in low for kw in ("discharge summary", "grand total", "bill no", "invoice"))
        and any(
            kw in low
            for kw in (
                "biochemistry",
                "hematology",
                "haematology",
                "pathology",
                "biological reference",
                "reference range",
                "specimen",
                "laboratory",
                "collection date",
                "report date",
            )
        )
    ):
        return "lab_report"
    # Invoices & receipts from mychen76/invoices-and-receipts_ocr_v1
    if any(
        kw in low
        for kw in (
            "subtotal",
            "invoice",
            "total",
            "tax",
            "cash",
            "visa",
            "thank you",
            "qty",
            "amount",
            "receipt",
            "vat",
        )
    ) and not any(kw in low for kw in ("prescription", "dosage", "biochemistry", "patient")):
        return "non_medical"
    return "skip"


def enrich_prescription_row(
    text: str,
    drug_lookup: dict[str, dict[str, Any]],
    conflict_pairs: set[frozenset[str]],
) -> dict[str, Any] | None:
    """Parse `<s_ocr>` prescription text into a canonical schema-valid medical record."""
    if "medications:" not in text:
        return None
    date_m = _ISO_DATE_RE.search(text)
    doc_date = date_m.group(1) if date_m else None

    mblock = text.split("medications:", 1)[1]
    if "signature:" in mblock:
        mblock = mblock.split("signature:", 1)[0]
    mblock = mblock.replace("</s>", "").strip()

    matches = list(_MED_ITEM_RE.finditer(mblock))
    if not matches:
        return None

    meds: list[dict[str, Any]] = []
    seen_generics: set[str] = set()
    safety_flags: list[dict[str, str]] = []
    ambiguous_names: list[str] = []

    for m in matches:
        raw_name = re.sub(r"\s+", " ", m.group(1)).strip()
        raw_dose = re.sub(r"\s+", " ", m.group(2)).strip()
        raw_inst = re.sub(r"\s+", " ", m.group(3)).strip().rstrip(".")
        sig_spec = MEDOCR_SIG_MAP.get(raw_inst.lower())
        if sig_spec is None:
            return None

        key = raw_name.lower()
        info = drug_lookup.get(key) or EXTRA_MEDOCR_DRUGS.get(key)
        generic_name = info["generic_name"] if info else raw_name.lower()
        warnings = list(info["warnings"][:1]) if info and info.get("warnings") else []

        # Avoid duplicate exact drug names in one synthetic row
        if generic_name in seen_generics:
            return None
        seen_generics.add(generic_name)

        # Quote verbatim from the OCR text
        quote = m.group(0).strip()
        if quote.startswith("-"):
            quote = quote.lstrip("-").strip()

        action = sig_spec["proposed_action"]
        needs_ver = bool(sig_spec["needs_verification"])
        if action == "needs_review":
            ambiguous_names.append(raw_name)
            warnings = [
                f"Frequency is not specified ('{raw_inst}'); confirm how many times per day with your doctor or pharmacist."
            ]

        meds.append(
            {
                "name": raw_name,
                "generic_name": generic_name,
                "dosage": raw_dose,
                "frequency_raw": raw_inst,
                "doses_per_day": sig_spec["doses_per_day"],
                "timing_periods": list(sig_spec["timing_periods"]),
                "explicit_times": [],
                "with_food": sig_spec["with_food"],
                "duration_days": None,
                "proposed_action": action,
                "effective_date": None,
                "hold_until_or_condition": None,
                "reported_time": None,
                "source_quote": quote,
                "warnings": warnings,
                "confidence": 0.94 if not needs_ver else 0.72,
                "needs_verification": needs_ver,
            }
        )

    # Skip accidental conflict pairs in synthetic medocr so labels stay consistent with safety_slice
    for pair in conflict_pairs:
        if pair.issubset(seen_generics):
            return None

    if ambiguous_names:
        safety_flags.append(
            {
                "severity": "warning",
                "code": "missing_or_ambiguous_schedule",
                "message": (
                    f"Exact daily frequency is missing or ambiguous for {', '.join(ambiguous_names)}; "
                    "confirm schedule with your pharmacist before setting reminders."
                ),
            }
        )

    active_list = [f"{m['name']} {m['dosage']} ({m['frequency_raw']})" for m in meds if m["proposed_action"] == "create_reminder"]
    prn_list = [f"{m['name']} {m['dosage']}" for m in meds if m["proposed_action"] == "prn_no_schedule"]
    rev_list = [f"{m['name']} {m['dosage']}" for m in meds if m["proposed_action"] == "needs_review"]

    summary_parts: list[str] = []
    if doc_date:
        summary_parts.append(f"This prescription from {doc_date} lists {len(meds)} medicine(s).")
    else:
        summary_parts.append(f"This prescription lists {len(meds)} medicine(s).")
    if active_list:
        summary_parts.append(f"Daily schedule: {', '.join(active_list)}.")
    if prn_list:
        summary_parts.append(f"As-needed only (no daily reminder): {', '.join(prn_list)}.")
    if rev_list:
        summary_parts.append(f"Please confirm exact daily timing with your pharmacist for: {', '.join(rev_list)}.")

    return {
        "document_type": "prescription",
        "document_date": doc_date,
        "medications": meds,
        "clinical_summary": {
            "diagnoses": [],
            "vitals": {},
            "follow_ups": [],
            "doctor_instructions": None,
        },
        "elderly_summary": " ".join(summary_parts),
        "safety_flags": safety_flags,
    }


def enrich_lab_report_row(text: str) -> dict[str, Any] | None:
    """Enrich a clean printed lab report row from medocr (`dikshaasinghhh/bajaj`)."""
    doc_date: str | None = None
    dm = _LAB_DATE_RE.search(text)
    if dm:
        doc_date = _parse_date_to_iso(dm.group(1))

    vitals: dict[str, str] = {}
    for m in _LAB_ROW_RE.finditer(text):
        raw_name = m.group(1).strip()
        # Strip trailing/leading markdown table separators or previous unit leftovers
        raw_name = re.sub(r"^(?:mg/d[lL]|g/d[lL]|mmol/L|mEq/L|U/L|IU/L|%|ng/mL)\s+", "", raw_name, flags=re.IGNORECASE).strip(" -|*")
        key = re.sub(r"[^a-z0-9]+", "_", raw_name.lower()).strip("_")
        val = re.sub(r"\s+", " ", m.group(2).strip())
        if key and 2 <= len(key) <= 32 and key not in {"parameter", "results", "biological_reference", "reference_range"} and key not in vitals:
            vitals[key] = val
        if len(vitals) >= 8:
            break

    if len(vitals) < 2:
        return None

    highlights = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in list(vitals.items())[:4])
    date_phrase = f" from {doc_date}" if doc_date else ""
    summary = (
        f"This laboratory report{date_phrase} shows recorded test results including {highlights}. "
        "No medication orders or schedule changes appear on this page; review these results with your doctor."
    )
    return {
        "document_type": "lab_report",
        "document_date": doc_date,
        "medications": [],
        "clinical_summary": {
            "diagnoses": [],
            "vitals": vitals,
            "follow_ups": ["Review laboratory results with your doctor."],
            "doctor_instructions": None,
        },
        "elderly_summary": summary,
        "safety_flags": [],
    }


def enrich_non_medical_row() -> dict[str, Any]:
    """Canonical non-medical record for retail receipts/invoices (`document_date: null`)."""
    return {
        "document_type": "non_medical",
        "document_date": None,
        "medications": [],
        "clinical_summary": {
            "diagnoses": [],
            "vitals": {},
            "follow_ups": [],
            "doctor_instructions": None,
        },
        "elderly_summary": (
            "This photo looks like a retail receipt or invoice rather than medical paperwork, "
            "so no medications or reminders were added."
        ),
        "safety_flags": [
            {
                "severity": "info",
                "code": "non_medical_image",
                "message": "Non-medical receipt or invoice detected; no medical records extracted.",
            }
        ],
    }


def _save_resized_rgb(image: Image.Image, out_path: Path, max_edge: int = 1280) -> tuple[int, int]:
    im = ImageOps.exif_transpose(image).convert("RGB")
    if max_edge > 0 and max(im.size) > max_edge:
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return im.width, im.height


def enrich_medocr_dataset(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_root: Path = DEFAULT_OUT_ROOT,
    rx_target: int = 140,
    lab_target: int = 45,
    non_medical_target: int = 55,
    seed: int = 20261128,
    max_edge: int = 1280,
) -> dict[str, Any]:
    """Enrich ~240 verified train+validation MedOCR rows (strictly excluding `test` split)."""
    # Use offline cache automatically if already cached on disk
    if any(cache_dir.glob("naazimsnh02___*")):
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from datasets import load_dataset

    ds = load_dataset("naazimsnh02/medocr-vision-dataset", cache_dir=str(cache_dir))
    catalog = load_geriatric_drug_catalog()
    drug_lookup = build_drug_lookup(catalog)
    conflict_pairs = {frozenset(p["drugs"]) for p in catalog.get("interaction_pairs", [])}

    rng = random.Random(seed)
    rx_candidates: list[tuple[str, int, str, dict[str, Any]]] = []
    lab_candidates: list[tuple[str, int, str, dict[str, Any]]] = []
    nonmed_candidates: list[tuple[str, int, str, dict[str, Any]]] = []

    # Strictly iterate ONLY train + validation splits (NEVER test!)
    for split_name in ("train", "validation"):
        split = ds[split_name]
        texts = split["text"]
        for idx, text in enumerate(texts):
            kind = classify_medocr_row(text)
            if kind == "prescription":
                rec = enrich_prescription_row(text, drug_lookup, conflict_pairs)
                if rec is not None:
                    rx_candidates.append((split_name, idx, text, rec))
            elif kind == "lab_report":
                rec = enrich_lab_report_row(text)
                if rec is not None:
                    lab_candidates.append((split_name, idx, text, rec))
            elif kind == "non_medical":
                rec = enrich_non_medical_row()
                nonmed_candidates.append((split_name, idx, text, rec))

    # Prefer prescription rows with clear schedules/PRN first while keeping ~20% with ambiguous-schedule review
    clear_rx = [
        c for c in rx_candidates if all(m["proposed_action"] != "needs_review" for m in c[3]["medications"])
    ]
    mixed_rx = [
        c for c in rx_candidates if any(m["proposed_action"] == "needs_review" for m in c[3]["medications"])
        and any(m["proposed_action"] in {"create_reminder", "prn_no_schedule"} for m in c[3]["medications"])
    ]
    rng.shuffle(clear_rx)
    rng.shuffle(mixed_rx)
    rng.shuffle(lab_candidates)
    rng.shuffle(nonmed_candidates)

    n_clear = min(len(clear_rx), int(rx_target * 0.72))
    n_mixed = min(len(mixed_rx), rx_target - n_clear)
    selected_rx = clear_rx[:n_clear] + mixed_rx[:n_mixed]
    if len(selected_rx) < rx_target:
        used_keys = {(s, i) for s, i, _, _ in selected_rx}
        leftovers = [c for c in rx_candidates if (c[0], c[1]) not in used_keys]
        rng.shuffle(leftovers)
        selected_rx.extend(leftovers[: rx_target - len(selected_rx)])

    selected = (
        [("medocr_prescription", *item) for item in selected_rx]
        + [("medocr_lab_report", *item) for item in lab_candidates[:lab_target]]
        + [("medocr_non_medical", *item) for item in nonmed_candidates[:non_medical_target]]
    )

    images_dir = out_root / "images" / "medocr"
    images_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_root / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = sources_dir / "medocr_enriched.jsonl"

    category_counts: dict[str, int] = {}
    written = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for cat, split_name, row_idx, gt_text, ref in selected:
            # Strict schema + self-reward gate
            errs = validate_record_schema(ref)
            if errs:
                raise ValueError(f"Schema error in medocr {split_name}[{row_idx}]: {errs}")
            ver = score_prediction(ref, ref, source_text=gt_text)
            if ver.reward < 0.99:
                raise ValueError(
                    f"Self-reward < 0.99 in medocr {split_name}[{row_idx}]: reward={ver.reward}, "
                    f"components={ver.components}, counts={ver.counts}"
                )

            pil_img = ds[split_name][row_idx]["image"]
            if pil_img is None:
                continue
            case_id = f"medocr_{split_name[:3]}_{row_idx:04d}"
            img_rel = f"images/medocr/{case_id}.png"
            w, h = _save_resized_rgb(pil_img, out_root / img_rel, max_edge=max_edge)

            row = {
                "case_id": case_id,
                "source": "medocr_vision_dataset",
                "category": cat,
                "image_path": img_rel,
                "source_text": gt_text,
                "reference": ref,
                "metadata": {
                    "upstream_dataset": "naazimsnh02/medocr-vision-dataset",
                    "upstream_split": split_name,
                    "upstream_index": row_idx,
                    "image_width": w,
                    "image_height": h,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            category_counts[cat] = category_counts.get(cat, 0) + 1
            written += 1

    manifest = {
        "source": "medocr_vision_dataset",
        "num_rows": written,
        "allowed_upstream_splits": ["train", "validation"],
        "excluded_upstream_splits": ["test"],
        "seed": seed,
        "jsonl_path": str(jsonl_path),
        "category_counts": dict(sorted(category_counts.items())),
        "candidate_pool_sizes": {
            "prescription": len(rx_candidates),
            "lab_report": len(lab_candidates),
            "non_medical": len(nonmed_candidates),
        },
    }
    (sources_dir / "medocr_enriched.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich verified MedOCR train/val rows.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--rx-target", type=int, default=140)
    parser.add_argument("--lab-target", type=int, default=45)
    parser.add_argument("--non-medical-target", type=int, default=55)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    manifest = enrich_medocr_dataset(
        cache_dir=args.cache_dir,
        out_root=args.out_root,
        rx_target=args.rx_target,
        lab_target=args.lab_target,
        non_medical_target=args.non_medical_target,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
