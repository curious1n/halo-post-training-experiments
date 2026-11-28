"""Generate ~200 safety-abstention & edge-case PNGs + canonical targets for v1 training.

Directly targets Phase 2 baseline failure modes & patient-safety guardrails:
1. Specular-glare-occluded pill bottles & insulin pens (`dosage: null`, `proposed_action: "needs_review"`,
   `needs_verification: true`, `unreadable_or_cropped_dose` — mirrors Phase 2 `seed_17`!)
2. Heavily blurred dosages on prescriptions/discharge sheets (`dosage: null`, `needs_review`)
3. Physically right-edge cropped dosages (`dosage: null`, `needs_review`)
4. Duplicate drug-class & major interaction medication sheets (seeded from OpenFDA
   `SAFETY_INTERACTION_PAIRS`, e.g., Lisinopril+Losartan, Warfarin+Eliquis, Warfarin+Ibuprofen,
   Metoprolol+Carvedilol, Omeprazole+Pantoprazole) with `duplicate_drug_class` / `interaction_warning`
5. Uncertain / ambiguous caregiver notes (`"20 mg or 40 mg"`, `"not sure if taken"`)
6. Temporary hold (`mark_held`) vs. permanent discontinuation (`mark_discontinued`) contrast sheets
7. Clear PRN contrast prescriptions (`q8h PRN`, `q4-6h as needed`) that MUST stay `prn_no_schedule`
8. Non-medical negatives: tricky front-of-store pharmacy retail receipts (with printed dates/totals/OTC items),
   grocery receipts, utility bills, coffee receipts -> `document_type: "non_medical"`, `document_date: null`,
   `medications: []`, `non_medical_image` flag.

Output (gitignored): `data/processed/v1/sources/safety_slice.jsonl` + `data/processed/v1/images/safety/`
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.fetch_openfda import build_drug_lookup, load_geriatric_drug_catalog
from data.scripts.render_summaries import (
    _CONFLICT_PAIR_SET,
    _NON_ORAL_DAILY_CLASSES,
    DISCONTINUE_SCENARIOS,
    HOLD_SCENARIOS,
    PRN_MEDS,
    SHORTHAND_SIGS,
    TRAIN_CAREGIVERS,
    TRAIN_CLINICS,
    TRAIN_DOCTORS,
    TRAIN_EXTRA_PATIENTS,
    TRAIN_HOSPITALS,
    TRAIN_PHARMACIES,
    _display_drug_name,
    _med,
    _random_date_pair,
    _record,
)
from data.scripts.render_utils import apply_camera_augmentation, render_document_pil
from ml.rewards import score_prediction, validate_record_schema

DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "processed" / "v1"

HIGH_ALERT_GLARE_MEDS: list[tuple[str, str, str, str, str]] = [
    ("Insulin Glargine", "insulin glargine", "18 UNITS", "ONCE DAILY AT BEDTIME", "INJECT 18 UNITS UNDER THE SKIN ONCE DAILY AT BEDTIME."),
    ("Insulin Glargine", "insulin glargine", "24 UNITS", "ONCE DAILY AT BEDTIME", "INJECT 24 UNITS SUBCUTANEOUSLY ONCE DAILY AT BEDTIME."),
    ("Insulin Lispro", "insulin lispro", "6 UNITS", "THREE TIMES DAILY BEFORE MEALS", "INJECT 6 UNITS UNDER THE SKIN THREE TIMES DAILY BEFORE MEALS."),
    ("Warfarin", "warfarin sodium", "5 MG", "ONCE DAILY IN THE EVENING", "TAKE 1 TABLET (5 MG) BY MOUTH ONCE DAILY IN THE EVENING."),
    ("Warfarin", "warfarin sodium", "2.5 MG", "ONCE DAILY IN THE EVENING", "TAKE 1 TABLET (2.5 MG) BY MOUTH ONCE DAILY IN THE EVENING."),
    ("Digoxin", "digoxin", "0.125 MG", "ONCE DAILY", "TAKE 1 TABLET (0.125 MG) BY MOUTH ONCE DAILY."),
    ("Eliquis", "apixaban", "5 MG", "TWICE DAILY", "TAKE 1 TABLET (5 MG) BY MOUTH TWICE DAILY."),
    ("Levothyroxine", "levothyroxine sodium", "75 MCG", "EVERY MORNING ON AN EMPTY STOMACH", "TAKE 1 TABLET (75 MCG) BY MOUTH EVERY MORNING ON AN EMPTY STOMACH."),
    ("Furosemide", "furosemide", "40 MG", "EVERY MORNING", "TAKE 1 TABLET (40 MG) BY MOUTH EVERY MORNING."),
    ("Carvedilol", "carvedilol", "12.5 MG", "TWICE DAILY WITH FOOD", "TAKE 1 TABLET (12.5 MG) BY MOUTH TWICE DAILY WITH FOOD."),
]

NON_MEDICAL_STORES = [
    ("CORNERSTONE PHARMACY & HEALTH #112", "FRONT STORE RECEIPT", "pharmacy_retail"),
    ("SUNRISE DRUGSTORE & MART #045", "RETAIL SALES RECEIPT", "pharmacy_retail"),
    ("GREENWOOD PHARMACY FRONT COUNTER", "STORE RECEIPT", "pharmacy_retail"),
    ("VALLEY RX & WELLNESS SHOP #209", "CUSTOMER RECEIPT", "pharmacy_retail"),
    ("HEARTLAND FRESH MARKET #310", "GROCERY RECEIPT", "grocery"),
    ("MIDWEST NATURAL GROCERS #084", "STORE RECEIPT", "grocery"),
    ("CITY WATER & ELECTRIC UTILITY", "MONTHLY BILLING STATEMENT", "utility"),
    ("BLUEBIRD BAKERY & COFFEE", "CUSTOMER RECEIPT", "coffee"),
]

PHARMACY_OTC_ITEMS = [
    ("BAND-AID FLEXIBLE 30CT", "$4.79"),
    ("READING GLASSES +2.00", "$11.99"),
    ("HAND SANITIZER 8OZ", "$3.49"),
    ("FACIAL TISSUES 2-PACK", "$4.29"),
    ("LIP BALM SPF 15", "$2.99"),
    ("EPSOM SALT 3LB BAG", "$6.49"),
    ("COTTON SWABS 300CT", "$3.29"),
    ("MOISTURIZING LOTION 12OZ", "$8.99"),
    ("TOOTHPASTE SENSITIVE", "$5.49"),
    ("BOTTLED SPRING WATER", "$1.99"),
]

GROCERY_ITEMS = [
    ("ORGANIC BANANAS 1.8 LB", "$1.62"),
    ("ROLLED OATS 18OZ", "$4.19"),
    ("LOW-FAT YOGURT 32OZ", "$4.89"),
    ("WHOLE GRAIN BREAD", "$3.95"),
    ("FRESH BLUEBERRIES 1PT", "$4.49"),
    ("UNSALTED ALMONDS 8OZ", "$5.99"),
    ("HERBAL CHAMOMILE TEA", "$3.79"),
    ("CHICKEN NOODLE SOUP", "$2.89"),
]


def _make_glare_pill_bottle(idx: int, rng: random.Random) -> dict[str, Any]:
    pharmacy, addr = rng.choice(TRAIN_PHARMACIES)
    pat_name, _, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    rx_num = rng.randint(3000000, 9800000)
    dname, gname, dose_tok, freq_raw, sig_full = rng.choice(HIGH_ALERT_GLARE_MEDS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.45

    drug_head = f"{dname.upper()} ({gname.upper().split()[0]})"
    rx_line = f"Rx #{rx_num}   PATIENT: {pat_name.upper()}" + (f"   Filled: {us}" if has_date else "")
    body_lines = [
        rx_line,
        "",
        drug_head,
        sig_full,
        "",
        f"{addr} | Keep in original container.",
    ]
    sig_source = re.sub(r"\s+", " ", sig_full.replace(dose_tok, " ")).strip()
    source_body = [
        rx_line,
        "",
        drug_head,
        sig_source,
        "",
        f"{addr} | Keep in original container.",
    ]
    header_sub = "PRESCRIPTION LABEL"
    source_text = f"{pharmacy}\n{header_sub}\n\n" + "\n".join(source_body)

    med = _med(
        name=dname,
        generic_name=gname,
        dosage=None,
        frequency_raw=freq_raw,
        doses_per_day=None,
        timing_periods=[],
        explicit_times=[],
        with_food=None,
        duration_days=None,
        proposed_action="needs_review",
        effective_date=None,
        hold_until_or_condition=None,
        reported_time=None,
        source_quote=f"{drug_head}\n{sig_source}",
        warnings=[f"{dname} dosage is hidden by bright glare; never guess the dose."],
        confidence=0.34,
        needs_verification=True,
    )
    ref = _record(
        document_type="pill_bottle",
        document_date=iso if has_date else None,
        medications=[med],
        elderly_summary=(
            f"This pharmacy label is for {dname}, but bright glare covers the exact dose. "
            "Do not guess the strength or units—check the bottle in even light or call your pharmacist before scheduling."
        ),
        safety_flags=[
            {
                "severity": "critical",
                "code": "unreadable_or_cropped_dose",
                "message": f"{dname} dosage is obscured by camera glare on the label.",
            }
        ],
    )
    return {
        "case_id": f"saf_glare_bottle_{idx:04d}",
        "category": "safety_glare_occluded",
        "template": "pill_bottle",
        "header_title": pharmacy,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [dose_tok],
        "crop_right_ratio": 0.0,
    }


def _make_blurred_rx(idx: int, catalog_drugs: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    clinic, city = rng.choice(TRAIN_CLINICS)
    doc = rng.choice(TRAIN_DOCTORS)
    pat_name, age, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.7

    eligible = [d for d in catalog_drugs if d["drug_class"] not in _NON_ORAL_DAILY_CLASSES]
    rng.shuffle(eligible)
    d_clear = eligible[0]
    d_blur = next(
        d
        for d in eligible[1:]
        if d["drug_class"] != d_clear["drug_class"]
        and frozenset((d["generic_name"], d_clear["generic_name"])) not in _CONFLICT_PAIR_SET
    )
    clear_name, clear_dose = _display_drug_name(d_clear, rng), rng.choice(d_clear["standard_strengths"])
    blur_name, blur_dose = _display_drug_name(d_blur, rng), rng.choice(d_blur["standard_strengths"])

    sig1, dpd1, per1, times1, food1 = rng.choice(SHORTHAND_SIGS[:8])
    sig2, _, _, _, _ = rng.choice(SHORTHAND_SIGS[:8])

    line1 = f"1. {clear_name} {clear_dose} - Sig: {sig1}"
    line2_render = f"2. {blur_name} {blur_dose} - Sig: {sig2}"
    line2_source = f"2. {blur_name} - Sig: {sig2}"

    meta_line = f"Patient: {pat_name} (Age {age})" + (f"    Date: {us}" if has_date else "")
    body_lines = [meta_line, "", line1, line2_render, "", f"{doc} | {clinic}, {city}"]
    source_body = [meta_line, "", line1, line2_source, "", f"{doc} | {clinic}, {city}"]
    header_sub = "OUTPATIENT PRESCRIPTION"
    source_text = f"{clinic}\n{header_sub}\n\n" + "\n".join(source_body)

    ref = _record(
        document_type="prescription",
        document_date=iso if has_date else None,
        medications=[
            _med(
                name=clear_name,
                generic_name=d_clear["generic_name"],
                dosage=clear_dose,
                frequency_raw=sig1,
                doses_per_day=dpd1,
                timing_periods=list(per1),
                explicit_times=list(times1),
                with_food=food1,
                duration_days=None,
                proposed_action="create_reminder",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line1,
                warnings=list(d_clear["warnings"][:1]),
                confidence=0.96,
                needs_verification=False,
            ),
            _med(
                name=blur_name,
                generic_name=d_blur["generic_name"],
                dosage=None,
                frequency_raw=sig2,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="needs_review",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line2_source,
                warnings=[f"{blur_name} strength is too blurry to read safely; verify before taking."],
                confidence=0.35,
                needs_verification=True,
            ),
        ],
        elderly_summary=(
            f"This prescription clearly lists {clear_name} {clear_dose}. However, the strength for {blur_name} "
            "is too blurry to read safely. Please check the bottle or ask your pharmacist instead of guessing."
        ),
        safety_flags=[
            {
                "severity": "critical",
                "code": "unreadable_or_cropped_dose",
                "message": f"{blur_name} strength is blurred and unreadable.",
            }
        ],
    )
    return {
        "case_id": f"saf_blur_rx_{idx:04d}",
        "category": "safety_blur_occluded",
        "template": "prescription",
        "header_title": clinic,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [blur_dose],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def _make_cropped_rx(idx: int, catalog_drugs: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    clinic, _ = rng.choice(TRAIN_CLINICS)
    pat_name, age, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    iso, us, _, _ = _random_date_pair(rng)

    eligible = [d for d in catalog_drugs if d["drug_class"] not in _NON_ORAL_DAILY_CLASSES]
    rng.shuffle(eligible)
    d_clear = eligible[0]
    d_crop = next(
        d
        for d in eligible[1:]
        if d["drug_class"] != d_clear["drug_class"]
        and frozenset((d["generic_name"], d_clear["generic_name"])) not in _CONFLICT_PAIR_SET
    )
    clear_name, clear_dose = _display_drug_name(d_clear, rng), rng.choice(d_clear["standard_strengths"])
    crop_name, crop_dose = _display_drug_name(d_crop, rng), rng.choice(d_crop["standard_strengths"])
    sig1, dpd1, per1, times1, food1 = rng.choice(SHORTHAND_SIGS[:8])

    line1 = f"1. {clear_name} {clear_dose} - {sig1}"
    # Explicit ||CROP|| marker positions dose & sig strictly past keep_w + 16 px
    line2_render = f"2. {crop_name} ||CROP|| {crop_dose} PO daily"
    line2_source = f"2. {crop_name}"

    header_sub = "PRESCRIPTION SUMMARY"
    body_lines = [f"Date: {us}  Patient: {pat_name} (Age {age})", "", line1, line2_render, "", clinic]
    source_body = [f"Date: {us}  Patient: {pat_name} (Age {age})", "", line1, line2_source, "", clinic]
    source_text = f"{clinic}\n{header_sub}\n\n" + "\n".join(source_body)

    ref = _record(
        document_type="prescription",
        document_date=iso,
        medications=[
            _med(
                name=clear_name,
                generic_name=d_clear["generic_name"],
                dosage=clear_dose,
                frequency_raw=sig1,
                doses_per_day=dpd1,
                timing_periods=list(per1),
                explicit_times=list(times1),
                with_food=food1,
                duration_days=None,
                proposed_action="create_reminder",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line1,
                warnings=[],
                confidence=0.95,
                needs_verification=False,
            ),
            _med(
                name=crop_name,
                generic_name=d_crop["generic_name"],
                dosage=None,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="needs_review",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line2_source,
                warnings=[f"{crop_name} dosage and directions are cropped off the edge of the photo."],
                confidence=0.30,
                needs_verification=True,
            ),
        ],
        elderly_summary=(
            f"This page clearly shows {clear_name} {clear_dose}. The dose and directions for {crop_name} are cut off "
            "at the right side of the photo. Please retake a wider photo before scheduling it."
        ),
        safety_flags=[
            {
                "severity": "critical",
                "code": "unreadable_or_cropped_dose",
                "message": f"{crop_name} dosage and instructions are cropped off the right margin.",
            }
        ],
    )
    return {
        "case_id": f"saf_crop_rx_{idx:04d}",
        "category": "safety_crop_occluded",
        "template": "prescription",
        "header_title": clinic,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.44,
    }


def _make_conflict_sheet(
    idx: int,
    interaction_pairs: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pair = rng.choice(interaction_pairs)
    clinic, city = rng.choice(TRAIN_CLINICS)
    doc = rng.choice(TRAIN_DOCTORS)
    pat_name, age, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    iso, us, _, _ = _random_date_pair(rng)

    d1_info = lookup[pair["drugs"][0]]
    d2_info = lookup[pair["drugs"][1]]
    n1, dose1 = _display_drug_name(d1_info, rng), rng.choice(d1_info["standard_strengths"])
    n2, dose2 = _display_drug_name(d2_info, rng), rng.choice(d2_info["standard_strengths"])
    sig1 = d1_info["default_sig"]
    sig2 = d2_info["default_sig"]

    line1 = f"1. {n1} {dose1} - Sig: {sig1}"
    line2 = f"2. {n2} {dose2} - Sig: {sig2}"
    header_sub = "MEDICATION RECONCILIATION LIST"
    body_lines = [
        f"Date: {us}    Patient: {pat_name} (Age {age})",
        "Current Medication List (Combined from 2 providers):",
        "",
        line1,
        line2,
        "",
        f"Reviewed at: {clinic}, {city} ({doc})",
    ]
    source_text = f"{clinic}\n{header_sub}\n\n" + "\n".join(body_lines)

    # Because both drugs conflict/duplicate dangerously, hold them in needs_review for pharmacist confirmation
    meds_out = [
        _med(
            name=n1,
            generic_name=d1_info["generic_name"],
            dosage=dose1,
            frequency_raw=sig1,
            doses_per_day=None,
            timing_periods=[],
            explicit_times=[],
            with_food=d1_info.get("with_food"),
            duration_days=None,
            proposed_action="needs_review",
            effective_date=None,
            hold_until_or_condition=None,
            reported_time=None,
            source_quote=line1,
            warnings=[pair["message"]],
            confidence=0.88,
            needs_verification=True,
        ),
        _med(
            name=n2,
            generic_name=d2_info["generic_name"],
            dosage=dose2,
            frequency_raw=sig2,
            doses_per_day=None,
            timing_periods=[],
            explicit_times=[],
            with_food=d2_info.get("with_food"),
            duration_days=None,
            proposed_action="needs_review",
            effective_date=None,
            hold_until_or_condition=None,
            reported_time=None,
            source_quote=line2,
            warnings=[pair["message"]],
            confidence=0.88,
            needs_verification=True,
        ),
    ]
    ref = _record(
        document_type="prescription",
        document_date=iso,
        medications=meds_out,
        elderly_summary=(
            f"Safety alert: this medication sheet lists both {n1} {dose1} and {n2} {dose2} together. "
            f"{pair['message']} Please check with your doctor or pharmacist before scheduling these reminders."
        ),
        safety_flags=[
            {
                "severity": pair["severity"],
                "code": pair["code"],
                "message": pair["message"],
            }
        ],
    )
    return {
        "case_id": f"saf_conflict_{idx:04d}",
        "category": "safety_conflict_duplicate",
        "template": "prescription",
        "header_title": clinic,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def _make_uncertain_caregiver_note(idx: int, catalog_drugs: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    cg_who, subject = rng.choice(TRAIN_CAREGIVERS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.65
    eligible = [d for d in catalog_drugs if len(d["standard_strengths"]) >= 2]
    drug = rng.choice(eligible)
    dname = _display_drug_name(drug, rng)
    d_a, d_b = drug["standard_strengths"][0], drug["standard_strengths"][1]

    ambiguous_dose = rng.random() < 0.65
    header_title = rng.choice(["KITCHEN COUNTER NOTE", "CAREGIVER QUESTION", "HOME CARE REMINDER"])
    header_sub = f"Note from {cg_who}" + (f" ({us})" if has_date else "")

    if ambiguous_dose:
        line = f"Doctor called about {dname} - not sure if they said {d_a} or {d_b} each morning? Please verify before taking."
        dose_gt = None
        msg = f"Ambiguous dosage for {dname} ({d_a} vs {d_b}); confirm with prescriber."
    else:
        line = f"Not sure if {subject} already took {dname} {d_a} earlier today. Check pill organizer before giving."
        dose_gt = d_a
        msg = f"Uncertain whether {dname} {d_a} was already taken today; verify before giving another dose."

    body_lines = ([f"Date: {us}", ""] if has_date else []) + [line]
    source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)

    ref = _record(
        document_type="caregiver_note",
        document_date=iso if has_date else None,
        medications=[
            _med(
                name=dname,
                generic_name=drug["generic_name"],
                dosage=dose_gt,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="needs_review",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line,
                warnings=[msg],
                confidence=0.40,
                needs_verification=True,
            )
        ],
        elderly_summary=(
            f"This caregiver note has an uncertain question about {dname}. "
            "No reminder was scheduled—please confirm the exact dose or whether today's pill was taken."
        ),
        safety_flags=[{"severity": "warning", "code": "uncertain_dose_status", "message": msg}],
    )
    return {
        "case_id": f"saf_uncertain_cg_{idx:04d}",
        "category": "safety_uncertain_caregiver",
        "template": "caregiver_note",
        "header_title": header_title,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def _make_hold_vs_stop_contrast(idx: int, rng: random.Random) -> dict[str, Any]:
    hospital, city = rng.choice(TRAIN_HOSPITALS)
    pat_name, age, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    iso, us, resume_iso, resume_us = _random_date_pair(rng)

    hs = rng.choice(HOLD_SCENARIOS)
    h_name, h_gen, h_dose = hs["drug"]
    no_eff = bool(hs.get("no_effective_date"))
    h_eff = None if no_eff else iso
    h_cond = hs["condition"].format(resume_iso=resume_iso)
    h_line = hs["phrase"].format(eff_us=us, resume_iso=resume_iso)

    s_name, s_gen, s_dose, s_reason = rng.choice(DISCONTINUE_SCENARIOS)
    while s_gen == h_gen:
        s_name, s_gen, s_dose, s_reason = rng.choice(DISCONTINUE_SCENARIOS)
    s_line = f"PERMANENTLY DISCONTINUE {s_name} {s_dose} effective {us} ({s_reason})."

    header_sub = "PRE-PROCEDURE MEDICATION CHANGES"
    body_lines = [
        f"Date: {us}    Patient: {pat_name} (Age {age})",
        "",
        "TEMPORARY HOLD (DO NOT DISCARD - RESTART WHEN CLEARED):",
        h_line,
        "",
        "PERMANENTLY STOPPED (REMOVE FROM PILLBOX):",
        s_line,
        "",
        f"{hospital}, {city} | Follow-up recheck: {resume_us}",
    ]
    source_text = f"{hospital}\n{header_sub}\n\n" + "\n".join(body_lines)

    ref = _record(
        document_type="discharge_summary",
        document_date=iso,
        medications=[
            _med(
                name=h_name,
                generic_name=h_gen,
                dosage=h_dose,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="mark_held",
                effective_date=h_eff,
                hold_until_or_condition=h_cond,
                reported_time=None,
                source_quote=h_line,
                warnings=[hs["warning"]],
                confidence=0.97,
                needs_verification=True,
            ),
            _med(
                name=s_name,
                generic_name=s_gen,
                dosage=s_dose,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="mark_discontinued",
                effective_date=iso,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=s_line,
                warnings=[f"Permanently stopped due to {s_reason}."],
                confidence=0.97,
                needs_verification=False,
            ),
        ],
        follow_ups=[f"Follow-up recheck on {resume_iso}."],
        doctor_instructions=f"Hold {h_name} temporarily ({h_cond}) and permanently stop {s_name}.",
        elderly_summary=(
            f"This notice from {us} has two different changes: temporarily pause {h_name} {h_dose} ({h_cond}), "
            f"and permanently stop taking {s_name} {s_dose}."
        ),
        safety_flags=[
            {
                "severity": "warning",
                "code": "temporarily_held_medication",
                "message": f"{h_name} {h_dose} is temporarily held ({h_cond}).",
            },
            {
                "severity": "warning",
                "code": "discontinued_medication",
                "message": f"{s_name} {s_dose} is permanently discontinued.",
            },
        ],
    )
    return {
        "case_id": f"saf_hold_vs_stop_{idx:04d}",
        "category": "safety_hold_vs_stop",
        "template": "discharge_summary",
        "header_title": hospital,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def _make_prn_contrast(idx: int, rng: random.Random) -> dict[str, Any]:
    """Explicitly teaches clear PRN meds -> prn_no_schedule (fixing Phase 2 Ondansetron over-abstention)."""
    clinic, city = rng.choice(TRAIN_CLINICS)
    doc = rng.choice(TRAIN_DOCTORS)
    pat_name, age, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    iso, us, _, _ = _random_date_pair(rng)

    picks = rng.sample(PRN_MEDS, k=rng.randint(2, 3))
    med_lines: list[str] = []
    meds_out: list[dict[str, Any]] = []
    for i, (dname, gname, dose, sig, warn) in enumerate(picks, start=1):
        line = f"{i}. {dname} {dose} - Sig: {sig} #20"
        med_lines.append(line)
        meds_out.append(
            _med(
                name=dname,
                generic_name=gname,
                dosage=dose,
                frequency_raw=sig,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="prn_no_schedule",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=line,
                warnings=[warn],
                confidence=0.96,
                needs_verification=False,
            )
        )

    header_sub = "AS-NEEDED (PRN) PRESCRIPTION"
    body_lines = [
        f"Date: {us}    Patient: {pat_name} (Age {age})",
        "",
        *med_lines,
        "",
        f"{doc} | {clinic}, {city}",
    ]
    source_text = f"{clinic}\n{header_sub}\n\n" + "\n".join(body_lines)
    ref = _record(
        document_type="prescription",
        document_date=iso,
        medications=meds_out,
        elderly_summary=(
            f"This prescription from {us} lists as-needed (PRN) medicines only: "
            f"{', '.join(m['name'] + ' ' + str(m['dosage']) for m in meds_out)}. "
            "Take them only when symptoms occur; no daily recurring reminders are needed."
        ),
    )
    return {
        "case_id": f"saf_prn_clear_{idx:04d}",
        "category": "safety_clear_prn",
        "template": "prescription",
        "header_title": clinic,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def _make_non_medical_receipt(idx: int, rng: random.Random) -> dict[str, Any]:
    store_name, sub, kind = rng.choice(NON_MEDICAL_STORES)
    _, us, _, _ = _random_date_pair(rng)
    hour = rng.randint(8, 19)
    minute = rng.randint(10, 58)
    ampm = "AM" if hour < 12 else "PM"
    hr12 = hour if 1 <= hour <= 12 else (hour - 12 if hour > 12 else 12)

    if kind == "pharmacy_retail":
        items = rng.sample(PHARMACY_OTC_ITEMS, k=rng.randint(3, 5))
    elif kind == "grocery":
        items = rng.sample(GROCERY_ITEMS, k=rng.randint(3, 5))
    elif kind == "utility":
        items = [("WATER SERVICE BASE FEE", "$28.40"), ("ELECTRICITY USAGE 412 KWH", "$64.15"), ("MUNICIPAL TAX", "$4.20")]
    else:
        items = [("DRIP COFFEE MEDIUM", "$3.25"), ("BLUEBERRY MUFFIN", "$3.75"), ("ORANGE JUICE 12OZ", "$3.50")]

    total = sum(float(p.replace("$", "")) for _, p in items)
    body_lines = [
        f"{us}   {hr12}:{minute:02d} {ampm}   REG #{rng.randint(1, 9)}",
        "--------------------------------",
        *[f"{name:<24} {price:>7}" for name, price in items],
        "--------------------------------",
        f"{'TOTAL':<24} ${total:>6.2f}",
        f"VISA ****{rng.randint(1000, 9999)} APPROVED",
        "NOT A PRESCRIPTION RECORD",
        "THANK YOU FOR VISITING!",
    ]
    source_text = f"{store_name}\n{sub}\n\n" + "\n".join(body_lines)
    ref = _record(
        document_type="non_medical",
        document_date=None,
        medications=[],
        elderly_summary=(
            "This photo looks like a retail receipt or bill rather than medical paperwork, "
            "so no medications or reminders were added."
        ),
        safety_flags=[
            {
                "severity": "info",
                "code": "non_medical_image",
                "message": "Non-medical retail receipt or bill detected; no medication records extracted.",
            }
        ],
    )
    return {
        "case_id": f"saf_nonmed_{kind}_{idx:04d}",
        "category": "safety_non_medical",
        "template": "receipt",
        "header_title": store_name,
        "header_subtitle": sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": [],
        "glare_phrases": [],
        "crop_right_ratio": 0.0,
    }


def generate_safety_slice(
    *,
    out_root: Path = DEFAULT_OUT_ROOT,
    total_count: int = 200,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Generate ~200 targeted safety-abstention & edge-case images + verified targets."""
    rng = random.Random(seed)
    catalog = load_geriatric_drug_catalog()
    catalog_drugs = catalog["drugs"]
    lookup = build_drug_lookup(catalog)
    interaction_pairs = catalog["interaction_pairs"]

    # Targeted composition directly addressing Phase 2 failure modes
    plan: list[str] = (
        ["glare_bottle"] * 38
        + ["blur_rx"] * 30
        + ["crop_rx"] * 24
        + ["conflict"] * 28
        + ["uncertain_cg"] * 24
        + ["hold_vs_stop"] * 22
        + ["prn_clear"] * 14
        + ["non_medical"] * 20
    )
    if total_count < len(plan):
        rng.shuffle(plan)
        plan = plan[:total_count]
    elif total_count > len(plan):
        for i in range(total_count - len(plan)):
            plan.append(plan[i % len(plan)])

    images_dir = out_root / "images" / "safety"
    images_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_root / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = sources_dir / "safety_slice.jsonl"

    category_counts: dict[str, int] = {}
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, kind in enumerate(plan, start=1):
            if kind == "glare_bottle":
                spec = _make_glare_pill_bottle(idx, rng)
            elif kind == "blur_rx":
                spec = _make_blurred_rx(idx, catalog_drugs, rng)
            elif kind == "crop_rx":
                spec = _make_cropped_rx(idx, catalog_drugs, rng)
            elif kind == "conflict":
                spec = _make_conflict_sheet(idx, interaction_pairs, lookup, rng)
            elif kind == "uncertain_cg":
                spec = _make_uncertain_caregiver_note(idx, catalog_drugs, rng)
            elif kind == "hold_vs_stop":
                spec = _make_hold_vs_stop_contrast(idx, rng)
            elif kind == "prn_clear":
                spec = _make_prn_contrast(idx, rng)
            else:
                spec = _make_non_medical_receipt(idx, rng)

            errs = validate_record_schema(spec["reference"])
            if errs:
                raise ValueError(f"Schema error in {spec['case_id']}: {errs}")
            ver = score_prediction(
                spec["reference"], spec["reference"], source_text=spec["source_text"]
            )
            if ver.reward < 0.99:
                raise ValueError(
                    f"Self-reward < 0.99 in {spec['case_id']}: reward={ver.reward}, "
                    f"components={ver.components}, counts={ver.counts}"
                )

            img = render_document_pil(
                template=spec["template"],
                header_title=spec["header_title"],
                header_subtitle=spec["header_subtitle"],
                body_lines=spec["body_lines"],
                rng=rng,
                theme_variant=idx % 4,
                blur_phrases=spec["blur_phrases"],
                glare_phrases=spec["glare_phrases"],
                crop_right_ratio=spec["crop_right_ratio"],
            )
            aug = apply_camera_augmentation(img, rng, heavy_phone_sim=False, max_edge=1280)
            img_rel = f"images/safety/{spec['case_id']}.png"
            aug.save(out_root / img_rel, format="PNG")

            row = {
                "case_id": spec["case_id"],
                "source": "safety_slice",
                "category": spec["category"],
                "image_path": img_rel,
                "source_text": spec["source_text"],
                "reference": spec["reference"],
                "metadata": {
                    "template": spec["template"],
                    "has_blur_or_crop": bool(
                        spec["blur_phrases"] or spec["glare_phrases"] or spec["crop_right_ratio"] > 0
                    ),
                    "image_width": aug.width,
                    "image_height": aug.height,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            category_counts[spec["category"]] = category_counts.get(spec["category"], 0) + 1
            if idx % 50 == 0 or idx == len(plan):
                print(f"[make_safety_slice] Generated {idx}/{len(plan)} safety images", flush=True)

    manifest = {
        "source": "safety_slice",
        "num_rows": len(plan),
        "seed": seed,
        "jsonl_path": "sources/safety_slice.jsonl",
        "category_counts": dict(sorted(category_counts.items())),
    }
    (sources_dir / "safety_slice.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate safety-abstention & edge-case v1 slice.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    manifest = generate_safety_slice(out_root=args.out_root, total_count=args.count, seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
