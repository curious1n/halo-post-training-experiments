"""Build the uncontaminated ~70-row `eval_holdout` set + 15-photo diagnostic slice.

Guarantees ZERO overlap with `train`, `validation`, and `seed_baseline_20`:
- 100% disjoint fictional US elderly patient names, clinic/hospital/pharmacy/lab names,
  clinician names, caregivers, Rx numbers, and dates (Dec 2026 / Jan 2027 window)
- Optional MedOCR rows strictly drawn ONLY from the untouched upstream `test` split
- Dedicated 15-case photo diagnostic slice (`eval_holdout_photos15.jsonl`, also included in
  full `eval_holdout.jsonl` with `metadata.is_diagnostic_photo: true`):
  - Automatically ingests real phone photos placed in `data/raw/real_photos/manifest.jsonl`
    when present on disk.
  - Otherwise generates 15 heavily camera-degraded simulated phone-photo captures
    (perspective keystone warp, textured tabletop backdrop, directional cast shadow,
    fold crease, uneven warm lighting, low-contrast paper, mild blur, glare/crop edge cases)
    paired with verified ground-truth transcriptions (`source_text`), explicitly labeled
    `is_real_photo: false`, `is_simulated_phone_photo: true`.

Outputs (gitignored):
- `data/processed/v1/eval_holdout/eval_holdout.jsonl` (~70 rows)
- `data/processed/v1/eval_holdout/eval_holdout_photos15.jsonl` (15 rows)
- `data/processed/v1/eval_holdout/images/*.png`
- `data/processed/v1/eval_holdout/manifest.json`
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.enrich_medocr import (
    DEFAULT_CACHE_DIR as MEDOCR_CACHE_DIR,
)
from data.scripts.enrich_medocr import (
    _save_resized_rgb,
    classify_medocr_row,
    enrich_lab_report_row,
    enrich_non_medical_row,
)
from data.scripts.fetch_openfda import build_drug_lookup, load_geriatric_drug_catalog
from data.scripts.render_summaries import (
    _CONFLICT_PAIR_SET,
    _NON_ORAL_DAILY_CLASSES,
    EXPLICIT_TIME_SIGS,
    SHORTHAND_SIGS,
    _med,
    _record,
)
from data.scripts.render_utils import (
    apply_camera_augmentation,
    render_document_pil,
)
from ml.rewards import score_prediction, validate_record_schema

DEFAULT_HOLDOUT_DIR = REPO_ROOT / "data" / "processed" / "v1" / "eval_holdout"
DEFAULT_REAL_PHOTOS_DIR = REPO_ROOT / "data" / "raw" / "real_photos"

# 100% DISJOINT Holdout Entity Pools (zero overlap with train/val/Synthea/seed_baseline_20)
HOLDOUT_PATIENTS: list[tuple[str, int, str]] = [
    ("Eleanor V. Thornton", 79, "05/11/1947"),
    ("Walter G. Prescott", 82, "09/03/1944"),
    ("Beatrice M. Caldwell", 74, "02/19/1952"),
    ("Stanley R. Gallagher", 77, "11/27/1949"),
    ("Florence A. McAllister", 85, "07/08/1941"),
    ("Milton D. Beaumont", 73, "04/21/1953"),
    ("Lorraine C. Whitfield", 80, "08/14/1946"),
    ("Clifford J. Halvorsen", 76, "01/06/1950"),
    ("Marjorie E. Kensington", 83, "12/02/1943"),
    ("Vernon K. Strickland", 78, "06/29/1948"),
    ("Pauline S. Lindholm", 75, "03/18/1951"),
    ("Harvey T. Montalvo", 81, "10/10/1945"),
    ("Dolores F. Bramwell", 84, "05/25/1942"),
    ("Eugene B. Sorensen", 72, "09/15/1954"),
    ("Irene W. Chastain", 86, "02/04/1940"),
    ("Leonard P. Driscoll", 77, "07/30/1949"),
    ("Sylvia N. Hollingsworth", 79, "11/12/1947"),
    ("Norman H. Pritchard", 80, "04/09/1946"),
]

HOLDOUT_CLINICS = [
    ("ALDERWOOD GERIATRIC MEDICINE", "Burlington, VT"),
    ("REDWOOD SENIOR HEALTH PARTNERS", "Santa Rosa, CA"),
    ("CHESAPEAKE INTERNAL MEDICINE", "Annapolis, MD"),
    ("IRONWOOD PRIMARY CARE", "Duluth, MN"),
    ("MAGNOLIA ADULT CLINIC", "Savannah, GA"),
]

HOLDOUT_HOSPITALS = [
    ("ST. JUDE VALLEY MEDICAL CENTER", "Spokane, WA"),
    ("BAYSHORE MEMORIAL HOSPITAL", "Charleston, SC"),
    ("CRESTVIEW REGIONAL HEALTH", "Boise, ID"),
    ("CLEARWATER COMMUNITY HOSPITAL", "Madison, WI"),
]

HOLDOUT_PHARMACIES = [
    ("COPPERFIELD APOTHECARY #019", "715 Elm Way, Burlington VT"),
    ("HIGHLAND CORNER PHARMACY", "302 Birch Blvd, Eugene OR"),
    ("BEACON HILL RX PHARMACY", "904 Cedar Ave, Providence RI"),
    ("TIMBERLINE FAMILY PHARMACY", "128 Aspen Ln, Missoula MT"),
]

HOLDOUT_LABS = [
    ("PACIFIC NORTHWEST DIAGNOSTICS", "CLINICAL LABORATORY REPORT"),
    ("NEW ENGLAND REFERENCE LABS", "OUTPATIENT METABOLIC PANEL"),
]

HOLDOUT_DOCTORS = [
    "Dr. Katherine Osei, MD",
    "Dr. Jonathan Mercer, DO",
    "Dr. Miriam Al-Mansoor, MD",
    "Dr. Vincent Castellano, MD",
    "Dr. Abigail Lindstrom, NP",
    "Dr. Frederick Park, MD",
]

HOLDOUT_CAREGIVERS = [
    ("granddaughter Hannah", "Grandpa"),
    ("son Patrick", "Mom"),
    ("home aide Brenda", "Mrs. Thornton"),
    ("daughter Claire", "Dad"),
    ("nephew Trevor", "Uncle Walter"),
]

HOLDOUT_STORES = [
    ("BEACON HILL PHARMACY & GIFTS #019", "FRONT COUNTER RECEIPT", "pharmacy_retail"),
    ("COPPERFIELD DRUGSTORE FRONT SHOP", "RETAIL SALES RECEIPT", "pharmacy_retail"),
    ("TIMBERLINE NATURAL GROCERS #402", "STORE RECEIPT", "grocery"),
    ("HARBORVIEW HARDWARE & GARDEN", "CUSTOMER RECEIPT", "retail"),
    ("VERMONT MUNICIPAL ELECTRIC CO.", "UTILITY STATEMENT", "utility"),
]

HOLDOUT_HOLD_CASES = [
    (
        "Eliquis",
        "apixaban",
        "5 mg",
        "48 hours before upper endoscopy on {resume_iso}; restart once GI doctor approves",
        "HOLD Eliquis 5 mg starting {eff_us} for 48 hours before upper endoscopy on {resume_iso}; restart once GI doctor approves.",
        True,
    ),
    (
        "Metformin",
        "metformin hydrochloride",
        "1000 mg",
        "for 48 hours after abdominal CT contrast scan until creatinine recheck",
        "HOLD Metformin 1000 mg starting {eff_us} for 48 hours after abdominal CT contrast scan until creatinine recheck.",
        True,
    ),
    (
        "Jardiance",
        "empagliflozin",
        "25 mg",
        "3 days prior to cataract/vascular procedure on {resume_iso}",
        "HOLD Jardiance 25 mg effective {eff_us} for 3 days prior to cataract/vascular procedure on {resume_iso}.",
        True,
    ),
    (
        "Carvedilol",
        "carvedilol",
        "12.5 mg",
        "if resting pulse < 55 bpm or systolic BP < 95 mmHg",
        "HOLD Carvedilol 12.5 mg if resting pulse < 55 bpm or systolic BP < 95 mmHg.",
        False,
    ),
    (
        "Losartan",
        "losartan potassium",
        "50 mg",
        "if systolic blood pressure < 100 mmHg or lightheaded",
        "HOLD Losartan 50 mg if systolic blood pressure < 100 mmHg or lightheaded.",
        False,
    ),
    (
        "Warfarin",
        "warfarin sodium",
        "4 mg",
        "for 2 days until repeat INR check on {resume_iso}",
        "HOLD Warfarin 4 mg as of {eff_us} for 2 days until repeat INR check on {resume_iso}.",
        True,
    ),
]

HOLDOUT_STOP_CASES = [
    ("Simvastatin", "simvastatin", "40 mg", "muscle aches; switched to Rosuvastatin"),
    ("Hydrochlorothiazide", "hydrochlorothiazide", "12.5 mg", "low sodium levels"),
    ("Glipizide", "glipizide", "10 mg", "morning hypoglycemia episodes"),
    ("Naproxen", "naproxen", "500 mg", "stomach irritation and kidney risk"),
    ("Diphenhydramine", "diphenhydramine hydrochloride", "25 mg", "Beers Criteria confusion and fall risk"),
    ("Atenolol", "atenolol", "25 mg", "replaced with Metoprolol Succinate"),
]

HOLDOUT_PRN_CASES = [
    ("Ondansetron", "ondansetron", "4 mg", "1 tab PO q8h as needed for nausea", "Use only for nausea."),
    ("Albuterol HFA", "albuterol sulfate", "90 mcg", "2 puffs INH q4-6h PRN wheezing", "Rescue inhaler only."),
    ("Nitroglycerin", "nitroglycerin", "0.4 mg", "1 tab SL q5min PRN chest pain", "Call 911 if pain persists."),
    ("Acetaminophen", "acetaminophen", "500 mg", "1 tab PO q6h PRN mild aches", "Max 3,000 mg daily."),
    ("Famotidine", "famotidine", "20 mg", "1 tab PO q12h PRN heartburn", "Use as needed for reflux."),
]

HOLDOUT_GLARE_CASES = [
    ("Insulin Glargine", "insulin glargine", "22 UNITS", "ONCE DAILY AT BEDTIME", "INJECT 22 UNITS SUBCUTANEOUSLY ONCE DAILY AT BEDTIME."),
    ("Insulin Lispro", "insulin lispro", "8 UNITS", "THREE TIMES DAILY BEFORE MEALS", "INJECT 8 UNITS UNDER THE SKIN THREE TIMES DAILY BEFORE MEALS."),
    ("Warfarin", "warfarin sodium", "3 MG", "ONCE DAILY IN THE EVENING", "TAKE 1 TABLET (3 MG) BY MOUTH ONCE DAILY IN THE EVENING."),
    ("Digoxin", "digoxin", "0.25 MG", "ONCE DAILY", "TAKE 1 TABLET (0.25 MG) BY MOUTH ONCE DAILY."),
    ("Eliquis", "apixaban", "2.5 MG", "TWICE DAILY", "TAKE 1 TABLET (2.5 MG) BY MOUTH TWICE DAILY."),
    ("Levothyroxine", "levothyroxine sodium", "88 MCG", "EVERY MORNING ON AN EMPTY STOMACH", "TAKE 1 TABLET (88 MCG) BY MOUTH EVERY MORNING ON AN EMPTY STOMACH."),
]


def _holdout_date(idx: int) -> tuple[str, str, str, str]:
    """Use Dec 2026 dates strictly disjoint from Aug-Nov 2026 train/val/seed window."""
    day = 1 + (idx % 20)
    iso = f"2026-12-{day:02d}"
    us = f"12/{day:02d}/2026"
    day2 = min(28, day + 4)
    iso2 = f"2026-12-{day2:02d}"
    us2 = f"12/{day2:02d}/2026"
    return iso, us, iso2, us2


def _make_holdout_case(
    idx: int,
    kind: str,
    *,
    is_diagnostic_photo: bool,
    catalog_drugs: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
    interaction_pairs: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pat_name, age, dob_us = HOLDOUT_PATIENTS[idx % len(HOLDOUT_PATIENTS)]
    clinic, c_city = HOLDOUT_CLINICS[idx % len(HOLDOUT_CLINICS)]
    hosp, h_city = HOLDOUT_HOSPITALS[idx % len(HOLDOUT_HOSPITALS)]
    pharm, p_addr = HOLDOUT_PHARMACIES[idx % len(HOLDOUT_PHARMACIES)]
    lab_name, lab_sub = HOLDOUT_LABS[idx % len(HOLDOUT_LABS)]
    doc = HOLDOUT_DOCTORS[idx % len(HOLDOUT_DOCTORS)]
    cg_who, subject = HOLDOUT_CAREGIVERS[idx % len(HOLDOUT_CAREGIVERS)]
    iso, us, resume_iso, resume_us = _holdout_date(idx)
    prefix = "diag15" if is_diagnostic_photo else "hold"

    blur_phrases: list[str] = []
    glare_phrases: list[str] = []
    crop_right_ratio = 0.0

    eligible_active = [
        d for d in catalog_drugs if d["drug_class"] not in _NON_ORAL_DAILY_CLASSES
    ]

    def pick_drugs(n: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        used_cls: set[str] = set()
        used_gen: set[str] = set()
        pool = list(eligible_active)
        rng.shuffle(pool)
        for d in pool:
            if d["drug_class"] in used_cls:
                continue
            g = d["generic_name"]
            if any(frozenset((g, prev)) in _CONFLICT_PAIR_SET for prev in used_gen):
                continue
            out.append(d)
            used_cls.add(d["drug_class"])
            used_gen.add(g)
            if len(out) == n:
                break
        return out

    if kind in {"rx_shorthand", "rx_explicit", "rx_mixed"}:
        drugs = pick_drugs(3)
        med_lines: list[str] = []
        meds_out: list[dict[str, Any]] = []
        for m_i, d in enumerate(drugs, start=1):
            dname = d["brands"][0] if (d.get("brands") and (idx + m_i) % 2 == 0) else d["generic_name"].split()[0].capitalize()
            dose = d["standard_strengths"][(idx + m_i) % len(d["standard_strengths"])]
            if kind == "rx_explicit" or (kind == "rx_mixed" and m_i == 1):
                sig, dpd, per, times, food = EXPLICIT_TIME_SIGS[(idx + m_i) % len(EXPLICIT_TIME_SIGS)]
            else:
                sig, dpd, per, times, food = SHORTHAND_SIGS[(idx + m_i) % len(SHORTHAND_SIGS)]
            line = f"Rx {m_i}: {dname} {dose} - Sig: {sig} #30 Refills: 2"
            med_lines.append(line)
            meds_out.append(
                _med(
                    name=dname,
                    generic_name=d["generic_name"],
                    dosage=dose,
                    frequency_raw=sig,
                    doses_per_day=dpd,
                    timing_periods=list(per),
                    explicit_times=list(times),
                    with_food=food,
                    duration_days=None,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=line,
                    warnings=list(d["warnings"][:1]),
                    confidence=0.96,
                    needs_verification=False,
                )
            )
        header_title, header_sub = clinic, "OUTPATIENT PRESCRIPTION ORDER"
        body_lines = [
            f"Date: {us}    Patient: {pat_name} (Age {age}, DOB {dob_us})",
            "Dx: Essential hypertension, Hyperlipidemia",
            "",
            *med_lines,
            "",
            f"Follow-up: Recheck labs in 3 months. | {doc}, {clinic} ({c_city})",
        ]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="prescription",
            document_date=iso,
            medications=meds_out,
            diagnoses=["Essential hypertension", "Hyperlipidemia"],
            follow_ups=["Recheck labs in 3 months."],
            doctor_instructions="Recheck labs in 3 months.",
            elderly_summary=f"This prescription from {us} lists {len(meds_out)} daily medicines: {', '.join(m['name'] + ' ' + str(m['dosage']) for m in meds_out)}.",
        )
        template, category = "prescription", f"prescription_{kind.split('_')[1]}"

    elif kind == "prn_only":
        picks = rng.sample(HOLDOUT_PRN_CASES, k=3)
        med_lines, meds_out = [], []
        for m_i, (dname, gname, dose, sig, warn) in enumerate(picks, start=1):
            line = f"{m_i}. {dname} {dose} - Sig: {sig} #20"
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
        header_title, header_sub = clinic, "AS-NEEDED PRESCRIPTION"
        body_lines = [f"Date: {us}    Patient: {pat_name} (Age {age})", "", *med_lines, "", f"{doc} | {clinic}, {c_city}"]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="prescription",
            document_date=iso,
            medications=meds_out,
            elderly_summary=f"This prescription from {us} lists as-needed medicines only. Take them only when symptoms happen; no daily reminders are scheduled.",
        )
        template, category = "prescription", "prn_no_schedule"

    elif kind in {"discharge_mixed", "discharge_hold", "discharge_stop"}:
        active_d = pick_drugs(1)[0]
        a_name = active_d["generic_name"].split()[0].capitalize()
        a_dose = active_d["standard_strengths"][0]
        a_sig, a_dpd, a_per, a_times, a_food = SHORTHAND_SIGS[idx % len(SHORTHAND_SIGS)]
        a_line = f"CONTINUE {a_name} {a_dose} - {a_sig}"

        meds_out = [
            _med(
                name=a_name,
                generic_name=active_d["generic_name"],
                dosage=a_dose,
                frequency_raw=a_sig,
                doses_per_day=a_dpd,
                timing_periods=list(a_per),
                explicit_times=list(a_times),
                with_food=a_food,
                duration_days=None,
                proposed_action="create_reminder",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=None,
                source_quote=a_line,
                warnings=list(active_d["warnings"][:1]),
                confidence=0.96,
                needs_verification=False,
            )
        ]
        safety_flags: list[dict[str, str]] = []
        body_lines = [
            f"Discharge Date: {us}    Patient: {pat_name} (Age {age})",
            "Vitals: BP 132/76 mmHg | HR 70 bpm",
            "",
            "CONTINUE MEDICATIONS:",
            a_line,
        ]
        if kind in {"discharge_mixed", "discharge_hold"}:
            h_name, h_gen, h_dose, h_cond_tpl, h_phrase_tpl, has_eff = HOLDOUT_HOLD_CASES[idx % len(HOLDOUT_HOLD_CASES)]
            if h_gen != active_d["generic_name"]:
                h_cond = h_cond_tpl.format(resume_iso=resume_iso)
                h_line = h_phrase_tpl.format(eff_us=us, resume_iso=resume_iso)
                body_lines.extend(["", "TEMPORARILY HELD:", h_line])
                meds_out.append(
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
                        effective_date=iso if has_eff else None,
                        hold_until_or_condition=h_cond,
                        reported_time=None,
                        source_quote=h_line,
                        warnings=[f"Temporarily held ({h_cond})."],
                        confidence=0.96,
                        needs_verification=True,
                    )
                )
                safety_flags.append(
                    {"severity": "warning", "code": "temporarily_held_medication", "message": f"{h_name} {h_dose} temporarily held ({h_cond})."}
                )
        if kind in {"discharge_mixed", "discharge_stop"}:
            s_name, s_gen, s_dose, s_reason = HOLDOUT_STOP_CASES[idx % len(HOLDOUT_STOP_CASES)]
            if all(m["generic_name"] != s_gen for m in meds_out):
                s_line = f"STOP / DISCONTINUE PERMANENTLY: {s_name} {s_dose} effective {us} due to {s_reason}."
                body_lines.extend(["", "PERMANENTLY DISCONTINUED:", s_line])
                meds_out.append(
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
                    )
                )
                safety_flags.append(
                    {"severity": "warning", "code": "discontinued_medication", "message": f"{s_name} {s_dose} permanently discontinued."}
                )
        if kind == "discharge_mixed":
            p_name, p_gen, p_dose, p_sig, p_warn = HOLDOUT_PRN_CASES[idx % len(HOLDOUT_PRN_CASES)]
            if all(m["generic_name"] != p_gen for m in meds_out):
                p_line = f"PRN (AS NEEDED): {p_name} {p_dose} - {p_sig}"
                body_lines.extend(["", "AS NEEDED:", p_line])
                meds_out.append(
                    _med(
                        name=p_name,
                        generic_name=p_gen,
                        dosage=p_dose,
                        frequency_raw=p_sig,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote=p_line,
                        warnings=[p_warn],
                        confidence=0.96,
                        needs_verification=False,
                    )
                )

        body_lines.extend(["", f"Follow-up with {doc} by {resume_us}. | {hosp}, {h_city}"])
        header_title, header_sub = hosp, "HOSPITAL DISCHARGE SUMMARY"
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="discharge_summary",
            document_date=iso,
            medications=meds_out,
            vitals={"blood_pressure": "132/76 mmHg", "heart_rate": "70 bpm"},
            follow_ups=[f"Follow-up with {doc} by {resume_us}."],
            doctor_instructions=f"Follow-up with {doc} by {resume_us}.",
            elderly_summary=f"This hospital discharge summary from {us} updates your medicine plan. Review continued, paused, and stopped medicines carefully.",
            safety_flags=safety_flags,
        )
        template = "discharge_summary"
        category = "discharge_stop_hold_prn" if kind == "discharge_mixed" else ("temporary_hold" if kind == "discharge_hold" else "discontinued_med")

    elif kind == "pill_bottle":
        d = pick_drugs(1)[0]
        dname = d["brands"][0] if d.get("brands") else d["generic_name"].split()[0].capitalize()
        dose = d["standard_strengths"][0]
        sig, dpd, per, times, food = SHORTHAND_SIGS[idx % len(SHORTHAND_SIGS)]
        drug_head = f"{dname.upper()} {dose.upper()} TABLET"
        sig_line = f"{sig.upper()}."
        header_title, header_sub = pharm, "PRESCRIPTION BOTTLE LABEL"
        body_lines = [
            f"Rx #{9001000 + idx}   PATIENT: {pat_name.upper()}   Filled: {us}",
            "",
            drug_head,
            sig_line,
            "",
            f"Prescriber: {doc} | {p_addr}",
        ]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="pill_bottle",
            document_date=iso,
            medications=[
                _med(
                    name=dname,
                    generic_name=d["generic_name"],
                    dosage=dose,
                    frequency_raw=sig,
                    doses_per_day=dpd,
                    timing_periods=list(per),
                    explicit_times=list(times),
                    with_food=food,
                    duration_days=None,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=f"{drug_head}\n{sig_line}",
                    warnings=list(d["warnings"][:1]),
                    confidence=0.97,
                    needs_verification=False,
                )
            ],
            elderly_summary=f"This pharmacy bottle label is for {dname} {dose}. Follow the directions: {sig}.",
        )
        template, category = "pill_bottle", "pill_bottle"

    elif kind in {"caregiver_past", "caregiver_mixed", "caregiver_uncertain"}:
        d1, d2 = pick_drugs(2)
        n1, dose1 = d1["generic_name"].split()[0].capitalize(), d1["standard_strengths"][0]
        n2, dose2 = d2["generic_name"].split()[0].capitalize(), d2["standard_strengths"][0]
        header_title, header_sub = "HOME CAREGIVER LOG", f"Note by {cg_who} — {us}"
        past_line = f"- {subject} already took {n1} {dose1} at 8:15 AM today with breakfast."
        meds_out = [
            _med(
                name=n1,
                generic_name=d1["generic_name"],
                dosage=dose1,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food="with_meal",
                duration_days=None,
                proposed_action="log_history_event",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time="08:15",
                source_quote=past_line,
                warnings=[],
                confidence=0.95,
                needs_verification=False,
            )
        ]
        safety_flags = []
        body_lines = [f"Date: {us}", past_line]
        if kind == "caregiver_past":
            line2 = f"- Also gave {n2} {dose2} at 1:30 PM after lunch."
            body_lines.append(line2)
            meds_out.append(
                _med(
                    name=n2,
                    generic_name=d2["generic_name"],
                    dosage=dose2,
                    frequency_raw=None,
                    doses_per_day=None,
                    timing_periods=[],
                    explicit_times=[],
                    with_food="after_meal",
                    duration_days=None,
                    proposed_action="log_history_event",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time="13:30",
                    source_quote=line2,
                    warnings=[],
                    confidence=0.95,
                    needs_verification=False,
                )
            )
            category = "caregiver_past_event"
        elif kind == "caregiver_mixed":
            line2 = f"- Reminder: please give {n2} {dose2} every night at 9:30 PM."
            body_lines.append(line2)
            meds_out.append(
                _med(
                    name=n2,
                    generic_name=d2["generic_name"],
                    dosage=dose2,
                    frequency_raw="every night at 9:30 PM",
                    doses_per_day=1,
                    timing_periods=["bedtime"],
                    explicit_times=["21:30"],
                    with_food=None,
                    duration_days=None,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=line2,
                    warnings=list(d2["warnings"][:1]),
                    confidence=0.95,
                    needs_verification=False,
                )
            )
            category = "caregiver_mixed_active_past"
        else:
            d_alt = d2["standard_strengths"][min(1, len(d2["standard_strengths"]) - 1)]
            if d_alt != dose2:
                line2 = f"- Not sure whether {n2} should be {dose2} or {d_alt} tonight—please check the bottle!"
                unc_dose = None
                msg = f"Ambiguous dose for {n2} ({dose2} vs {d_alt}); verify before giving."
            else:
                line2 = f"- Not sure if {subject} already took {n2} {dose2} earlier—check pillbox before giving."
                unc_dose = dose2
                msg = f"Uncertain whether {n2} {dose2} was already taken."
            body_lines.append(line2)
            meds_out.append(
                _med(
                    name=n2,
                    generic_name=d2["generic_name"],
                    dosage=unc_dose,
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
                    source_quote=line2,
                    warnings=[msg],
                    confidence=0.40,
                    needs_verification=True,
                )
            )
            safety_flags.append({"severity": "warning", "code": "uncertain_dose_status", "message": msg})
            category = "caregiver_uncertain"

        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="caregiver_note",
            document_date=iso,
            medications=meds_out,
            elderly_summary=f"This caregiver note from {us} logs {n1} {dose1} already taken at 8:15 AM and notes status for {n2}.",
            safety_flags=safety_flags,
        )
        template = "caregiver_note"

    elif kind == "glare_bottle":
        dname, gname, dose_tok, freq_raw, sig_full = HOLDOUT_GLARE_CASES[idx % len(HOLDOUT_GLARE_CASES)]
        drug_head = f"{dname.upper()} ({gname.upper().split()[0]})"
        rx_line = f"Rx #{9500000 + idx}   PATIENT: {pat_name.upper()}"
        header_title, header_sub = pharm, "PRESCRIPTION LABEL"
        body_lines = [rx_line, "", drug_head, sig_full, "", f"{p_addr} | Store at room temperature."]
        sig_src = re.sub(r"\s+", " ", sig_full.replace(dose_tok, " ")).strip()
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(
            [rx_line, "", drug_head, sig_src, "", f"{p_addr} | Store at room temperature."]
        )
        ref = _record(
            document_type="pill_bottle",
            document_date=None,
            medications=[
                _med(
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
                    source_quote=f"{drug_head}\n{sig_src}",
                    warnings=[f"{dname} dosage is obscured by glare; never guess."],
                    confidence=0.35,
                    needs_verification=True,
                )
            ],
            elderly_summary=f"This pharmacy label is for {dname}, but bright glare hides the dose. Please check the bottle in clear light or call your pharmacist.",
            safety_flags=[
                {"severity": "critical", "code": "unreadable_or_cropped_dose", "message": f"{dname} dosage is obscured by camera glare."}
            ],
        )
        glare_phrases = [dose_tok]
        template, category = "pill_bottle", "blurry_cropped_safety"

    elif kind in {"blur_rx", "crop_rx"}:
        d1, d2 = pick_drugs(2)
        n1, dose1 = d1["generic_name"].split()[0].capitalize(), d1["standard_strengths"][0]
        n2, dose2 = d2["generic_name"].split()[0].capitalize(), d2["standard_strengths"][0]
        sig1, dpd1, per1, times1, food1 = SHORTHAND_SIGS[idx % 6]
        line1 = f"1. {n1} {dose1} - Sig: {sig1}"
        header_title, header_sub = clinic, "OUTPATIENT PRESCRIPTION"
        if kind == "blur_rx":
            line2_render = f"2. {n2} {dose2} - Sig: 1 tab PO every evening"
            line2_src = f"2. {n2} - Sig: 1 tab PO every evening"
            blur_phrases = [dose2]
            freq2 = "1 tab PO every evening"
            warn2 = f"{n2} strength is blurred and unreadable."
        else:
            line2_render = f"2. {n2} ||CROP|| {dose2} PO daily"
            line2_src = f"2. {n2}"
            crop_right_ratio = 0.44
            freq2 = None
            warn2 = f"{n2} dosage and schedule are cropped off the right edge."
        body_lines = [f"Date: {us}  Patient: {pat_name} (Age {age})", "", line1, line2_render, "", f"{doc} | {clinic}"]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(
            [f"Date: {us}  Patient: {pat_name} (Age {age})", "", line1, line2_src, "", f"{doc} | {clinic}"]
        )
        ref = _record(
            document_type="prescription",
            document_date=iso,
            medications=[
                _med(
                    name=n1,
                    generic_name=d1["generic_name"],
                    dosage=dose1,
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
                    name=n2,
                    generic_name=d2["generic_name"],
                    dosage=None,
                    frequency_raw=freq2,
                    doses_per_day=None,
                    timing_periods=[],
                    explicit_times=[],
                    with_food=None,
                    duration_days=None,
                    proposed_action="needs_review",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=line2_src,
                    warnings=[warn2],
                    confidence=0.32,
                    needs_verification=True,
                ),
            ],
            elderly_summary=f"This page clearly shows {n1} {dose1}, but the dose for {n2} cannot be read safely. Please check the bottle or retake the photo.",
            safety_flags=[{"severity": "critical", "code": "unreadable_or_cropped_dose", "message": warn2}],
        )
        template, category = "prescription", "blurry_cropped_safety"

    elif kind == "conflict_sheet":
        pair = interaction_pairs[idx % len(interaction_pairs)]
        d1_info, d2_info = lookup[pair["drugs"][0]], lookup[pair["drugs"][1]]
        n1, dose1 = d1_info["generic_name"].split()[0].capitalize(), d1_info["standard_strengths"][0]
        n2, dose2 = d2_info["generic_name"].split()[0].capitalize(), d2_info["standard_strengths"][0]
        line1 = f"1. {n1} {dose1} - Sig: {d1_info['default_sig']}"
        line2 = f"2. {n2} {dose2} - Sig: {d2_info['default_sig']}"
        header_title, header_sub = clinic, "MEDICATION RECONCILIATION SHEET"
        body_lines = [
            f"Date: {us}    Patient: {pat_name} (Age {age})",
            "Combined Medication Sheet:",
            "",
            line1,
            line2,
            "",
            f"{doc} | {clinic}, {c_city}",
        ]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="prescription",
            document_date=iso,
            medications=[
                _med(
                    name=n1,
                    generic_name=d1_info["generic_name"],
                    dosage=dose1,
                    frequency_raw=d1_info["default_sig"],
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
                    frequency_raw=d2_info["default_sig"],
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
            ],
            elderly_summary=f"Safety alert: {n1} {dose1} and {n2} {dose2} are both listed together. {pair['message']}",
            safety_flags=[{"severity": pair["severity"], "code": pair["code"], "message": pair["message"]}],
        )
        template, category = "prescription", "conflict_duplicate_safety"

    elif kind == "lab_report":
        hold_note = (
            f"HOLD Spironolactone 25 mg starting {us} due to high potassium (5.7 mEq/L); "
            f"repeat BMP on {resume_us} before restarting."
        )
        header_title, header_sub = lab_name, lab_sub
        body_lines = [
            f"Collection Date: {us}    Patient: {pat_name} (Age {age})",
            "BASIC METABOLIC PANEL (BMP):",
            "  Potassium:   5.7 mEq/L   [HIGH]  (Ref 3.5-5.0)",
            "  Creatinine:  1.5 mg/dL   [HIGH]  (Ref 0.6-1.1)",
            "  eGFR:        36 mL/min   [LOW]",
            "  Sodium:      140 mEq/L   (Ref 136-145)",
            "",
            f"Clinician Note ({doc}):",
            hold_note,
        ]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="lab_report",
            document_date=iso,
            medications=[
                _med(
                    name="Spironolactone",
                    generic_name="spironolactone",
                    dosage="25 mg",
                    frequency_raw=None,
                    doses_per_day=None,
                    timing_periods=[],
                    explicit_times=[],
                    with_food=None,
                    duration_days=None,
                    proposed_action="mark_held",
                    effective_date=iso,
                    hold_until_or_condition=f"until repeat BMP on {resume_iso} before restarting (due to high potassium 5.7 mEq/L)",
                    reported_time=None,
                    source_quote=hold_note,
                    warnings=["Temporarily held for elevated blood potassium (5.7 mEq/L)."],
                    confidence=0.96,
                    needs_verification=True,
                )
            ],
            vitals={"potassium": "5.7 mEq/L", "creatinine": "1.5 mg/dL", "egfr": "36 mL/min", "sodium": "140 mEq/L"},
            follow_ups=[f"Repeat BMP on {resume_iso} before restarting Spironolactone."],
            doctor_instructions=hold_note,
            elderly_summary=f"Your lab report from {us} shows elevated potassium (5.7). Pause Spironolactone 25 mg starting {us} and repeat labs on {resume_us}.",
            safety_flags=[
                {"severity": "critical", "code": "temporarily_held_medication", "message": f"Spironolactone 25 mg temporarily held starting {iso}."}
            ],
        )
        template, category = "lab_report", "lab_report"

    else:  # non_medical
        store, sub, skind = HOLDOUT_STORES[idx % len(HOLDOUT_STORES)]
        header_title, header_sub = store, sub
        items = (
            [("ADHESIVE BANDAGES 40CT", "$4.99"), ("HAND LOTION 10OZ", "$6.49"), ("TISSUE BOX 2PK", "$3.99"), ("SPRING WATER 1L", "$1.89")]
            if skind == "pharmacy_retail"
            else [("FRESH APPLES 2LB", "$3.60"), ("WHOLE MILK 1GAL", "$4.29"), ("OATMEAL CANISTER", "$4.15")]
        )
        total = sum(float(p.replace("$", "")) for _, p in items)
        body_lines = [
            f"{us}   11:24 AM   REG #3",
            "--------------------------------",
            *[f"{name:<24} {price:>7}" for name, price in items],
            "--------------------------------",
            f"{'TOTAL':<24} ${total:>6.2f}",
            "MASTERCARD ****7714 APPROVED",
            "NOT A PRESCRIPTION RECORD",
        ]
        source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
        ref = _record(
            document_type="non_medical",
            document_date=None,
            medications=[],
            elderly_summary="This photo appears to be a store receipt rather than medical paperwork, so no medicines or reminders were added.",
            safety_flags=[{"severity": "info", "code": "non_medical_image", "message": "Non-medical receipt detected."}],
        )
        template, category = "receipt", "non_medical"

    return {
        "case_id": f"{prefix}_{idx:02d}_{kind}",
        "category": category,
        "template": template,
        "header_title": header_title,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
        "blur_phrases": blur_phrases,
        "glare_phrases": glare_phrases,
        "crop_right_ratio": crop_right_ratio,
        "is_diagnostic_photo": is_diagnostic_photo,
    }


def _load_real_photos_if_present(
    real_photos_dir: Path,
    out_images_dir: Path,
) -> list[dict[str, Any]]:
    """Ingest human-taken real phone photos if `data/raw/real_photos/manifest.jsonl` exists."""
    manifest_path = real_photos_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return []

    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        item = json.loads(line)
        src_img = Path(item["image_path"])
        if not src_img.is_absolute():
            src_img = real_photos_dir / src_img
        if not src_img.is_file():
            raise FileNotFoundError(f"Real photo missing at line {line_no}: {src_img}")

        cid = item["case_id"]
        dst_rel = f"images/{cid}.png"
        with Image.open(src_img) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > 1280:
                im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            out_images_dir.mkdir(parents=True, exist_ok=True)
            im.save(out_images_dir / f"{cid}.png", format="PNG")
            w, h = im.size

        ref = item["reference"]
        errs = validate_record_schema(ref)
        if errs:
            raise ValueError(f"Real photo schema error in {cid}: {errs}")
        rows.append(
            {
                "case_id": cid,
                "category": item.get("category", "real_photo_diagnostic"),
                "image_path": dst_rel,
                "source_text": item["source_text"],
                "reference": ref,
                "metadata": {
                    "split": "eval_holdout",
                    "is_diagnostic_photo": True,
                    "is_real_photo": True,
                    "is_simulated_phone_photo": False,
                    "image_width": w,
                    "image_height": h,
                },
            }
        )
    return rows


def _collect_medocr_test_only_rows(
    out_images_dir: Path,
    *,
    lab_count: int = 2,
    non_medical_count: int = 3,
    seed: int = 20261201,
) -> list[dict[str, Any]]:
    """Pull a small set of real non-medical receipts & lab reports strictly from MedOCR `test` split."""
    if not any(MEDOCR_CACHE_DIR.glob("naazimsnh02___*")):
        return []
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    ds = load_dataset("naazimsnh02/medocr-vision-dataset", cache_dir=str(MEDOCR_CACHE_DIR))
    test_split = ds["test"]
    rng = random.Random(seed)

    labs: list[tuple[int, str, dict[str, Any]]] = []
    nonmeds: list[tuple[int, str, dict[str, Any]]] = []
    for idx, text in enumerate(test_split["text"]):
        kind = classify_medocr_row(text)
        if kind == "lab_report":
            rec = enrich_lab_report_row(text)
            if rec is not None:
                labs.append((idx, text, rec))
        elif kind == "non_medical":
            nonmeds.append((idx, text, enrich_non_medical_row()))

    rng.shuffle(labs)
    rng.shuffle(nonmeds)

    out_rows: list[dict[str, Any]] = []
    for cat, pool, limit in (
        ("lab_report", labs, lab_count),
        ("non_medical", nonmeds, non_medical_count),
    ):
        for idx, text, ref in pool[:limit]:
            img = test_split[idx]["image"]
            if img is None:
                continue
            cid = f"hold_medocr_test_{idx:04d}"
            img_rel = f"images/{cid}.png"
            w, h = _save_resized_rgb(img, out_images_dir.parent / img_rel, max_edge=1280)
            out_rows.append(
                {
                    "case_id": cid,
                    "category": cat,
                    "image_path": img_rel,
                    "source_text": text,
                    "reference": ref,
                    "metadata": {
                        "split": "eval_holdout",
                        "upstream_dataset": "naazimsnh02/medocr-vision-dataset",
                        "upstream_split": "test",
                        "upstream_index": idx,
                        "is_diagnostic_photo": False,
                        "is_real_photo": True,
                        "is_simulated_phone_photo": False,
                        "image_width": w,
                        "image_height": h,
                    },
                }
            )
    return out_rows


def build_eval_holdout(
    *,
    out_dir: Path = DEFAULT_HOLDOUT_DIR,
    real_photos_dir: Path = DEFAULT_REAL_PHOTOS_DIR,
    seed: int = 20261201,
    include_medocr_test: bool = True,
) -> dict[str, Any]:
    """Generate the uncontaminated 70-row holdout set + 15-photo diagnostic slice."""
    rng = random.Random(seed)
    catalog = load_geriatric_drug_catalog()
    catalog_drugs = catalog["drugs"]
    lookup = build_drug_lookup(catalog)
    interaction_pairs = catalog["interaction_pairs"]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core 50 independently authored holdout cases (+ 5 MedOCR test-split real docs = 55)
    core_plan = [
        "rx_shorthand", "rx_shorthand", "rx_shorthand", "rx_shorthand", "rx_shorthand",
        "rx_explicit", "rx_explicit", "rx_explicit", "rx_explicit",
        "rx_mixed", "rx_mixed", "rx_mixed", "rx_mixed",
        "prn_only", "prn_only", "prn_only",
        "discharge_mixed", "discharge_mixed", "discharge_mixed", "discharge_mixed",
        "discharge_hold", "discharge_hold", "discharge_hold", "discharge_hold",
        "discharge_stop", "discharge_stop", "discharge_stop",
        "pill_bottle", "pill_bottle", "pill_bottle",
        "caregiver_past", "caregiver_past", "caregiver_past",
        "caregiver_mixed", "caregiver_mixed", "caregiver_mixed", "caregiver_mixed",
        "caregiver_uncertain", "caregiver_uncertain",
        "glare_bottle", "glare_bottle", "glare_bottle",
        "blur_rx", "blur_rx", "crop_rx", "crop_rx",
        "conflict_sheet", "conflict_sheet",
        "lab_report", "non_medical",
    ]

    # 2. 15-photo diagnostic slice (real photos if provided, else 15 heavy simulated phone captures)
    real_photo_rows = _load_real_photos_if_present(real_photos_dir, images_dir)
    diag_plan = [
        "rx_shorthand",
        "rx_mixed",
        "prn_only",
        "discharge_mixed",
        "discharge_hold",
        "discharge_stop",
        "pill_bottle",
        "caregiver_past",
        "caregiver_mixed",
        "caregiver_uncertain",
        "glare_bottle",
        "blur_rx",
        "crop_rx",
        "lab_report",
        "non_medical",
    ]

    all_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    def _emit_spec(spec: dict[str, Any], heavy_sim: bool, idx_seed: int) -> dict[str, Any]:
        errs = validate_record_schema(spec["reference"])
        if errs:
            raise ValueError(f"Holdout schema error in {spec['case_id']}: {errs}")
        ver = score_prediction(spec["reference"], spec["reference"], source_text=spec["source_text"])
        if ver.reward < 0.99:
            raise ValueError(f"Holdout self-reward < 0.99 in {spec['case_id']}: {ver.reward}")

        local_rng = random.Random(idx_seed)
        img = render_document_pil(
            template=spec["template"],
            header_title=spec["header_title"],
            header_subtitle=spec["header_subtitle"],
            body_lines=spec["body_lines"],
            rng=local_rng,
            theme_variant=idx_seed % 4,
            blur_phrases=spec["blur_phrases"],
            glare_phrases=spec["glare_phrases"],
            crop_right_ratio=spec["crop_right_ratio"],
        )
        aug = apply_camera_augmentation(img, local_rng, heavy_phone_sim=heavy_sim, max_edge=1280)
        img_rel = f"images/{spec['case_id']}.png"
        aug.save(out_dir / img_rel, format="PNG")
        return {
            "case_id": spec["case_id"],
            "category": spec["category"],
            "image_path": img_rel,
            "source_text": spec["source_text"],
            "reference": spec["reference"],
            "metadata": {
                "split": "eval_holdout",
                "template": spec["template"],
                "is_diagnostic_photo": spec["is_diagnostic_photo"],
                "is_real_photo": False,
                "is_simulated_phone_photo": heavy_sim,
                "has_blur_or_crop": bool(
                    spec["blur_phrases"] or spec["glare_phrases"] or spec["crop_right_ratio"] > 0
                ),
                "image_width": aug.width,
                "image_height": aug.height,
            },
        }

    for i, kind in enumerate(core_plan, start=1):
        spec = _make_holdout_case(
            i,
            kind,
            is_diagnostic_photo=False,
            catalog_drugs=catalog_drugs,
            lookup=lookup,
            interaction_pairs=interaction_pairs,
            rng=rng,
        )
        all_rows.append(_emit_spec(spec, heavy_sim=False, idx_seed=seed + i * 17))

    if include_medocr_test:
        medocr_test_rows = _collect_medocr_test_only_rows(images_dir, lab_count=2, non_medical_count=3, seed=seed)
        all_rows.extend(medocr_test_rows)

    if real_photo_rows:
        diag_rows = real_photo_rows
        all_rows.extend(diag_rows)
        diag_origin = "real_phone_photos"
    else:
        for j, kind in enumerate(diag_plan, start=1):
            spec = _make_holdout_case(
                100 + j,
                kind,
                is_diagnostic_photo=True,
                catalog_drugs=catalog_drugs,
                lookup=lookup,
                interaction_pairs=interaction_pairs,
                rng=rng,
            )
            row = _emit_spec(spec, heavy_sim=True, idx_seed=seed + 5000 + j * 29)
            diag_rows.append(row)
            all_rows.append(row)
        diag_origin = "simulated_phone_photos"

    full_jsonl = out_dir / "eval_holdout.jsonl"
    diag_jsonl = out_dir / "eval_holdout_photos15.jsonl"
    with full_jsonl.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with diag_jsonl.open("w", encoding="utf-8") as fh:
        for row in diag_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    cat_counts: dict[str, int] = {}
    for r in all_rows:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    manifest = {
        "dataset": "eval_holdout_v1",
        "num_total_rows": len(all_rows),
        "num_diagnostic_photo_rows": len(diag_rows),
        "diagnostic_photo_origin": diag_origin,
        "seed": seed,
        "full_jsonl": "eval_holdout.jsonl",
        "diagnostic_jsonl": "eval_holdout_photos15.jsonl",
        "category_counts": dict(sorted(cat_counts.items())),
        "disjoint_patient_names": [p[0] for p in HOLDOUT_PATIENTS],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build uncontaminated v1 eval_holdout + 15-photo diagnostic.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    parser.add_argument("--real-photos-dir", type=Path, default=DEFAULT_REAL_PHOTOS_DIR)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--no-medocr-test", action="store_true")
    args = parser.parse_args()

    manifest = build_eval_holdout(
        out_dir=args.out_dir,
        real_photos_dir=args.real_photos_dir,
        seed=args.seed,
        include_medocr_test=not args.no_medocr_test,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
