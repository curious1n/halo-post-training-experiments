"""Render ~220 diverse US clinical summaries, prescriptions, pill bottles, lab reports & caregiver notes.

Seeds from:
- Local Synthea older-adult FHIR records (`data/raw/synthea/fhir/`, living adults age >= 65)
- Cached OpenFDA/RxNorm US geriatric medication reference (`data/raw/openfda/geriatric_drugs.json`)
- Diverse US clinical note & caregiver phrasings

Renders via HTML/CSS Jinja2 templates (`data/templates/*.html`) through headless Chrome
(parallel workers) with an automatic PIL fallback, then applies realistic phone-camera
augmentations (tilt, uneven warm lighting, vignette, JPEG noise).

Explicitly targets Phase 2 baseline failure modes:
- Shorthand-only US sigs (`PO BID AC`, `qHS`, `TID PC`, `QID`, `qAM`) with `explicit_times: []`
- Explicit clock times (`at 7:00 AM`, `at 8 AM and 8 PM`) vs. mixed schedules
- Clear PRN instructions (`q8h PRN`, `q4-6h as needed`) staying `prn_no_schedule` (never over-abstained)
- Mixed caregiver notes keeping `reported_time` strictly out of `explicit_times[]` and `effective_date: null`
- Temporary holds (`mark_held` with `effective_date` & `hold_until_or_condition` + `needs_verification: true`)
  contrasted cleanly with permanent discontinuations (`mark_discontinued`)

Output (gitignored): `data/processed/v1/sources/rendered_summaries.jsonl` + `data/processed/v1/images/rendered/`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.fetch_openfda import (
    SAFETY_INTERACTION_PAIRS,
    build_drug_lookup,
    load_geriatric_drug_catalog,
)
from data.scripts.render_utils import (
    apply_camera_augmentation,
    find_chrome_binary,
    render_document_pil,
    render_html_to_png_chrome,
    render_template_html,
)
from ml.rewards import score_prediction, validate_record_schema

DEFAULT_SYNTHEA_DIR = REPO_ROOT / "data" / "raw" / "synthea" / "fhir"
DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "processed" / "v1"

# Strictly Train/Val-only clinics, hospitals, pharmacies, and doctors (disjoint from seed_20 and eval_holdout)
TRAIN_CLINICS = [
    ("MEADOWBROOK INTERNAL MEDICINE", "Columbus, OH"),
    ("BAYVIEW GERIATRIC ASSOCIATES", "Tampa, FL"),
    ("HEARTLAND PRIMARY CARE CLINIC", "Omaha, NE"),
    ("SUNRISE FAMILY HEALTH CENTER", "Phoenix, AZ"),
    ("WILLOW CREEK MEDICAL GROUP", "Raleigh, NC"),
    ("BLUESTONE OUTPATIENT CLINIC", "Pittsburgh, PA"),
    ("SILVERWOOD SENIOR CARE", "Minneapolis, MN"),
    ("PRAIRIE VIEW MEDICAL ASSOCIATES", "Kansas City, MO"),
]

TRAIN_HOSPITALS = [
    ("GOOD SAMARITAN REGIONAL HOSPITAL", "Cincinnati, OH"),
    ("MERCY HEART & VASCULAR CENTER", "Des Moines, IA"),
    ("PIEDMONT COMMUNITY MEDICAL CENTER", "Charlotte, NC"),
    ("CASCADIA GENERAL HOSPITAL", "Tacoma, WA"),
    ("HEARTLAND UNIVERSITY HOSPITAL", "Indianapolis, IN"),
    ("BROOKSIDE MEMORIAL HOSPITAL", "Milwaukee, WI"),
]

TRAIN_PHARMACIES = [
    ("GREENWOOD COMMUNITY PHARMACY", "412 Oak Dr, Madison WI"),
    ("VALLEY CARE PHARMACY #104", "880 River Rd, Boise ID"),
    ("SUNCREST APOTHECARY", "225 Palm Blvd, Sarasota FL"),
    ("MAIN STREET NEIGHBORHOOD RX", "118 Main St, Lexington KY"),
    ("HARBOR PHARMACY & WELLNESS", "540 Bay Ave, Norfolk VA"),
]

TRAIN_LABS = [
    ("MIDWEST CLINICAL LABORATORIES", "OUTPATIENT LABORATORY RESULTS"),
    ("REGIONAL DIAGNOSTIC LABS", "CLINICAL CHEMISTRY REPORT"),
    ("HEARTLAND PATHOLOGY & LABS", "AMBULATORY LAB SUMMARY"),
]

TRAIN_DOCTORS = [
    "Dr. Rachel Kim, MD",
    "Dr. Thomas Brooks, MD",
    "Dr. Priya Nair, MD",
    "Dr. Samuel Ortiz, DO",
    "Dr. Linda Chen, MD",
    "Dr. Gregory Adams, MD",
    "Dr. Monica Alvarez, NP",
    "Dr. Benjamin Wallace, MD",
]

TRAIN_CAREGIVERS = [
    ("daughter Lisa", "Mom"),
    ("son Daniel", "Dad"),
    ("aide Denise", "Mr. patient"),
    ("spouse Carol", "my husband"),
    ("daughter Amy", "Dad"),
    ("home health nurse Maria", "patient"),
]

TRAIN_EXTRA_PATIENTS = [
    ("Arthur J. Henderson", 78, "03/14/1948"),
    ("Barbara L. Kowalski", 74, "09/22/1952"),
    ("Raymond C. Delgado", 81, "06/05/1945"),
    ("Gloria M. Takahashi", 76, "11/19/1950"),
    ("Kenneth R. Okafor", 72, "01/28/1954"),
    ("Virginia E. Lindqvist", 84, "07/11/1942"),
    ("Donald P. Callahan", 79, "04/03/1947"),
    ("Nancy K. Petrov", 75, "12/08/1951"),
    ("Gerald W. Zimmerman", 82, "05/17/1944"),
    ("Carol A. Pellegrini", 73, "08/25/1953"),
    ("Lawrence H. Cho", 77, "02/16/1949"),
    ("Diane F. MacAllister", 80, "10/09/1946"),
]

# Structured US sig templates: (sig_text, doses_per_day, timing_periods, explicit_times, with_food)
SHORTHAND_SIGS: list[tuple[str, int, list[str], list[str], str | None]] = [
    ("1 tab PO daily", 1, ["morning"], [], None),
    ("1 tab PO qAM", 1, ["morning"], [], None),
    ("1 tab PO qAM AC", 1, ["morning"], [], "before_meal"),
    ("1 tab PO qAM on an empty stomach", 1, ["morning"], [], "empty_stomach"),
    ("1 tab PO qHS", 1, ["bedtime"], [], None),
    ("1 tab PO every evening", 1, ["evening"], [], None),
    ("1 tab PO BID", 2, ["morning", "evening"], [], None),
    ("1 tab PO BID AC", 2, ["morning", "evening"], [], "before_meal"),
    ("1 tab PO BID with meals", 2, ["morning", "evening"], [], "with_meal"),
    ("1 tab PO BID PC", 2, ["morning", "evening"], [], "after_meal"),
    ("1 cap PO TID", 3, ["morning", "afternoon", "evening"], [], None),
    ("1 cap PO TID PC", 3, ["morning", "afternoon", "evening"], [], "after_meal"),
    ("1 tab PO TID with food", 3, ["morning", "afternoon", "evening"], [], "with_meal"),
    ("1 tab PO QID", 4, ["morning", "afternoon", "evening", "bedtime"], [], None),
    ("1 tab PO once daily with food", 1, ["morning"], [], "with_meal"),
    ("1 tab PO once daily at bedtime", 1, ["bedtime"], [], None),
]

EXPLICIT_TIME_SIGS: list[tuple[str, int, list[str], list[str], str | None]] = [
    ("Take 1 tablet by mouth at 7:00 AM daily on an empty stomach", 1, ["morning"], ["07:00"], "empty_stomach"),
    ("Take 1 tablet by mouth at 8:00 AM daily", 1, ["morning"], ["08:00"], None),
    ("Take 1 tablet by mouth at 8:00 AM and 8:00 PM daily", 2, ["morning", "evening"], ["08:00", "20:00"], None),
    ("Take 1 tablet by mouth at 9:00 AM and 9:00 PM with food", 2, ["morning", "evening"], ["09:00", "21:00"], "with_meal"),
    ("Take 1 tablet by mouth at 7:30 AM and 7:30 PM before meals", 2, ["morning", "evening"], ["07:30", "19:30"], "before_meal"),
    ("Take 1 tablet by mouth at 9:30 PM at bedtime", 1, ["bedtime"], ["21:30"], None),
    ("Take 1 tablet by mouth at 8:00 AM, 2:00 PM, and 8:00 PM", 3, ["morning", "afternoon", "evening"], ["08:00", "14:00", "20:00"], None),
    ("Take 1 tablet by mouth at 6:30 AM daily before breakfast", 1, ["morning"], ["06:30"], "before_meal"),
    ("Take 1 tablet by mouth at 10:00 PM nightly", 1, ["bedtime"], ["22:00"], None),
]

PRN_MEDS: list[tuple[str, str, str, str, str]] = [
    ("Ondansetron", "ondansetron", "4 mg", "1 tab PO q8h PRN nausea", "Use as needed for nausea."),
    ("Ondansetron", "ondansetron", "8 mg", "1 tab PO q8h as needed for nausea", "Use as needed for nausea."),
    ("Albuterol HFA", "albuterol sulfate", "90 mcg", "1-2 puffs INH q4-6h PRN shortness of breath", "Rescue inhaler for breathing symptoms."),
    ("Nitroglycerin", "nitroglycerin", "0.4 mg", "1 tab SL q5min PRN chest pain", "Call 911 if chest pain does not improve."),
    ("Acetaminophen", "acetaminophen", "500 mg", "1 tab PO q6h PRN mild pain", "Do not exceed 3,000 mg per day."),
    ("Acetaminophen", "acetaminophen", "650 mg", "1 tab PO q6-8h as needed for aches", "Do not exceed 3,000 mg per day."),
    ("Famotidine", "famotidine", "20 mg", "1 tab PO q12h PRN heartburn", "Take as needed for acid reflux."),
]

HOLD_SCENARIOS: list[dict[str, Any]] = [
    {
        "drug": ("Eliquis", "apixaban", "5 mg"),
        "condition": "48 hours prior to colonoscopy on {resume_iso}; restart after surgeon clears",
        "phrase": "HOLD Eliquis 5 mg starting {eff_us} for 48 hours prior to colonoscopy on {resume_iso}; restart after surgeon clears.",
        "warning": "Temporary pre-procedure blood thinner hold; confirm restart time with surgeon.",
    },
    {
        "drug": ("Metformin", "metformin hydrochloride", "500 mg"),
        "condition": "for 48 hours after CT contrast study until kidney function recheck",
        "phrase": "HOLD Metformin 500 mg starting {eff_us} for 48 hours after CT contrast study until kidney function recheck.",
        "warning": "Temporarily paused around IV contrast imaging.",
    },
    {
        "drug": ("Jardiance", "empagliflozin", "10 mg"),
        "condition": "3 days before elective surgery until eating normally post-op",
        "phrase": "HOLD Jardiance 10 mg effective {eff_us} for 3 days before elective surgery until eating normally post-op.",
        "warning": "SGLT2 inhibitor held around surgery to prevent ketoacidosis.",
    },
    {
        "drug": ("Lisinopril", "lisinopril", "10 mg"),
        "condition": "if systolic blood pressure < 100 mmHg or dizzy",
        "phrase": "HOLD Lisinopril 10 mg if systolic blood pressure < 100 mmHg or dizzy.",
        "no_effective_date": True,
        "warning": "Check blood pressure before taking; call clinic if readings stay low.",
    },
    {
        "drug": ("Metoprolol Succinate", "metoprolol succinate", "50 mg"),
        "condition": "if heart rate < 55 bpm or SBP < 95 mmHg",
        "phrase": "HOLD Metoprolol Succinate 50 mg if heart rate < 55 bpm or SBP < 95 mmHg.",
        "no_effective_date": True,
        "warning": "Check pulse and blood pressure before each dose.",
    },
    {
        "drug": ("Spironolactone", "spironolactone", "25 mg"),
        "condition": "until repeat potassium lab on {resume_iso}",
        "phrase": "HOLD Spironolactone 25 mg starting {eff_us} until repeat potassium lab on {resume_iso}.",
        "warning": "Temporarily held pending potassium recheck.",
    },
    {
        "drug": ("Warfarin", "warfarin sodium", "3 mg"),
        "condition": "for 3 days until INR recheck on {resume_iso}",
        "phrase": "HOLD Warfarin 3 mg as of {eff_us} for 3 days until INR recheck on {resume_iso}.",
        "warning": "High-alert blood thinner temporarily held for elevated INR.",
    },
    {
        "drug": ("Xarelto", "rivaroxaban", "20 mg"),
        "condition": "until 24 hours after dental extraction on {resume_iso}",
        "phrase": "HOLD Xarelto 20 mg starting {eff_us} until 24 hours after dental extraction on {resume_iso}.",
        "warning": "Temporarily held for dental procedure; verify restart with clinic.",
    },
]

DISCONTINUE_SCENARIOS: list[tuple[str, str, str, str]] = [
    ("Hydrochlorothiazide", "hydrochlorothiazide", "25 mg", "low potassium"),
    ("Simvastatin", "simvastatin", "20 mg", "switched to Atorvastatin"),
    ("Glipizide", "glipizide", "5 mg", "recurrent low blood sugar"),
    ("Ibuprofen", "ibuprofen", "400 mg", "kidney and stomach protection"),
    ("Diphenhydramine", "diphenhydramine hydrochloride", "25 mg", "drowsiness and fall risk in older adults"),
    ("Zolpidem", "zolpidem tartrate", "5 mg", "nighttime fall risk"),
    ("Atenolol", "atenolol", "50 mg", "changed to Metoprolol Succinate"),
    ("Omeprazole", "omeprazole", "20 mg", "symptoms resolved; no longer needed"),
]


def _clean_synthea_name(raw_name: str) -> str:
    """Strip Synthea trailing digits from patient names (e.g. 'Alan320 Steuber698' -> 'Alan Steuber')."""
    cleaned = re.sub(r"\d+", "", raw_name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def load_synthea_older_adults(synthea_dir: Path = DEFAULT_SYNTHEA_DIR) -> list[dict[str, Any]]:
    """Parse living Synthea patients age >= 65 with their active/completed meds and diagnoses."""
    if not synthea_dir.is_dir():
        return []
    seniors: list[dict[str, Any]] = []
    for path in sorted(synthea_dir.glob("*.json")):
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        pat = None
        meds: list[dict[str, str]] = []
        conds: list[str] = []
        for entry in bundle.get("entry", []):
            res = entry.get("resource") or {}
            rtype = res.get("resourceType")
            if rtype == "Patient":
                pat = res
            elif rtype == "MedicationRequest":
                text = ((res.get("medicationCodeableConcept") or {}).get("text") or "").strip()
                status = str(res.get("status") or "active")
                if text:
                    meds.append({"status": status, "text": text})
            elif rtype == "Condition":
                text = ((res.get("code") or {}).get("text") or "").strip()
                if text and "(disorder)" in text.lower() or "hypertension" in text.lower() or "diabetes" in text.lower():
                    clean_cond = re.sub(r"\s*\([^)]*\)\s*", "", text).strip()
                    if clean_cond and clean_cond not in conds:
                        conds.append(clean_cond)
        if not pat or pat.get("deceasedDateTime"):
            continue
        bd = str(pat.get("birthDate") or "")
        if len(bd) < 4 or not bd[:4].isdigit():
            continue
        age = 2026 - int(bd[:4])
        if age < 65:
            continue
        name_obj = (pat.get("name") or [{}])[0]
        raw_name = " ".join(list(name_obj.get("given") or [])[:1] + [str(name_obj.get("family") or "")])
        name = _clean_synthea_name(raw_name)
        if not name:
            continue
        dob_us = f"{bd[5:7]}/{bd[8:10]}/{bd[:4]}" if len(bd) >= 10 else bd
        seniors.append(
            {
                "name": name,
                "age": age,
                "dob_us": dob_us,
                "meds": meds,
                "diagnoses": conds[:5] or ["Essential hypertension", "Hyperlipidemia"],
            }
        )
    return seniors


def _med(
    *,
    name: str,
    generic_name: str | None,
    dosage: str | None,
    frequency_raw: str | None,
    doses_per_day: int | None,
    timing_periods: list[str],
    explicit_times: list[str],
    with_food: str | None,
    duration_days: int | None,
    proposed_action: str,
    effective_date: str | None,
    hold_until_or_condition: str | None,
    reported_time: str | None,
    source_quote: str,
    warnings: list[str],
    confidence: float,
    needs_verification: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "generic_name": generic_name,
        "dosage": dosage,
        "frequency_raw": frequency_raw,
        "doses_per_day": doses_per_day,
        "timing_periods": timing_periods,
        "explicit_times": explicit_times,
        "with_food": with_food,
        "duration_days": duration_days,
        "proposed_action": proposed_action,
        "effective_date": effective_date,
        "hold_until_or_condition": hold_until_or_condition,
        "reported_time": reported_time,
        "source_quote": source_quote,
        "warnings": warnings,
        "confidence": confidence,
        "needs_verification": needs_verification,
    }


def _record(
    *,
    document_type: str,
    document_date: str | None,
    medications: list[dict[str, Any]],
    diagnoses: list[str] | None = None,
    vitals: dict[str, Any] | None = None,
    follow_ups: list[str] | None = None,
    doctor_instructions: str | None = None,
    elderly_summary: str,
    safety_flags: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "document_type": document_type,
        "document_date": document_date,
        "medications": medications,
        "clinical_summary": {
            "diagnoses": diagnoses or [],
            "vitals": vitals or {},
            "follow_ups": follow_ups or [],
            "doctor_instructions": doctor_instructions,
        },
        "elderly_summary": elderly_summary,
        "safety_flags": safety_flags or [],
    }


def _random_date_pair(rng: random.Random) -> tuple[str, str, str, str]:
    """Return (iso_date, us_date, next_iso_date, next_us_date) in Aug-Nov 2026."""
    month = rng.choice([8, 9, 10, 11])
    day = rng.randint(1, 22)
    iso = f"2026-{month:02d}-{day:02d}"
    us = f"{month:02d}/{day:02d}/2026"
    day2 = min(28, day + rng.randint(3, 6))
    iso2 = f"2026-{month:02d}-{day2:02d}"
    us2 = f"{month:02d}/{day2:02d}/2026"
    return iso, us, iso2, us2


def _pick_patient(seniors: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    if seniors and rng.random() < 0.58:
        return rng.choice(seniors)
    name, age, dob_us = rng.choice(TRAIN_EXTRA_PATIENTS)
    return {
        "name": name,
        "age": age,
        "dob_us": dob_us,
        "meds": [],
        "diagnoses": rng.sample(
            [
                "Essential hypertension",
                "Type 2 diabetes mellitus",
                "Atrial fibrillation",
                "Hyperlipidemia",
                "Osteoarthritis",
                "GERD",
                "Hypothyroidism",
                "Chronic kidney disease stage 3",
                "COPD",
            ],
            k=rng.randint(2, 3),
        ),
    }


_NON_ORAL_DAILY_CLASSES = frozenset(
    {
        "nitrate_prn",
        "saba_inhaler",
        "lama_inhaler",
        "ics_inhaler",
        "bisphosphonate",
        "first_gen_antihistamine",
        "sedative_hypnotic",
        "antiemetic",
        "basal_insulin",
        "bolus_insulin",
    }
)
_CONFLICT_PAIR_SET = frozenset(frozenset(p["drugs"]) for p in SAFETY_INTERACTION_PAIRS)


def _pick_active_drugs(
    catalog_drugs: list[dict[str, Any]],
    rng: random.Random,
    k: int,
) -> list[dict[str, Any]]:
    # Exclude PRN, Beers-avoid sedatives, inhalers, bisphosphonates, and insulins from generic oral-tablet sigs,
    # and never co-sample any SAFETY_INTERACTION_PAIRS conflict pair on ordinary active prescriptions.
    eligible = [d for d in catalog_drugs if d["drug_class"] not in _NON_ORAL_DAILY_CLASSES]
    chosen: list[dict[str, Any]] = []
    used_classes: set[str] = set()
    used_generics: set[str] = set()
    pool = list(eligible)
    rng.shuffle(pool)
    for d in pool:
        if d["drug_class"] in used_classes:
            continue
        g = d["generic_name"]
        if any(frozenset((g, prev)) in _CONFLICT_PAIR_SET for prev in used_generics):
            continue
        chosen.append(d)
        used_classes.add(d["drug_class"])
        used_generics.add(g)
        if len(chosen) == k:
            break
    return chosen


def _display_drug_name(drug: dict[str, Any], rng: random.Random) -> str:
    if drug.get("brands") and rng.random() < 0.45:
        return drug["brands"][0]
    gen = drug["generic_name"]
    return " ".join(w.capitalize() for w in gen.split()[:2]) if "metoprolol" in gen else gen.split()[0].capitalize()


def _build_prescription_spec(
    idx: int,
    subtype: str,
    seniors: list[dict[str, Any]],
    catalog_drugs: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pat = _pick_patient(seniors, rng)
    clinic, city = rng.choice(TRAIN_CLINICS)
    doc = rng.choice(TRAIN_DOCTORS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.90
    date_iso = iso if has_date else None
    date_us = us if has_date else None

    meds_out: list[dict[str, Any]] = []
    med_lines: list[str] = []
    n_meds = rng.randint(2, 4)

    if subtype == "prn_only":
        prn_picks = rng.sample(PRN_MEDS, k=rng.randint(2, 3))
        for m_i, (dname, gname, dose, sig, warn) in enumerate(prn_picks, start=1):
            line = f"{m_i}. {dname} {dose} - Sig: {sig} #30"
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
    else:
        drugs = _pick_active_drugs(catalog_drugs, rng, k=n_meds)
        for m_i, drug in enumerate(drugs, start=1):
            dname = _display_drug_name(drug, rng)
            dose = rng.choice(drug["standard_strengths"])
            if subtype == "explicit_times":
                sig, dpd, periods, times, food = rng.choice(EXPLICIT_TIME_SIGS)
            elif subtype == "shorthand_only":
                sig, dpd, periods, times, food = rng.choice(SHORTHAND_SIGS)
            else:  # mixed
                if m_i == 1:
                    sig, dpd, periods, times, food = rng.choice(EXPLICIT_TIME_SIGS)
                else:
                    sig, dpd, periods, times, food = rng.choice(SHORTHAND_SIGS)

            dur_days: int | None = None
            dur_suffix = ""
            if rng.random() < 0.15:
                dur_days = rng.choice([7, 10, 14, 30])
                dur_suffix = f" for {dur_days} days"
            qty = rng.choice([30, 60, 90])
            refills = rng.randint(0, 5)
            line = f"Rx {m_i}: {dname} {dose} - Sig: {sig}{dur_suffix} #{qty} Refills: {refills}"
            med_lines.append(line)
            meds_out.append(
                _med(
                    name=dname,
                    generic_name=drug["generic_name"],
                    dosage=dose,
                    frequency_raw=f"{sig}{dur_suffix}".strip(),
                    doses_per_day=dpd,
                    timing_periods=list(periods),
                    explicit_times=list(times),
                    with_food=food,
                    duration_days=dur_days,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=line,
                    warnings=list(drug["warnings"][:1]),
                    confidence=0.96,
                    needs_verification=False,
                )
            )

        # Optionally append one clear PRN item on mixed prescriptions
        if subtype == "mixed" and rng.random() < 0.45:
            dname, gname, dose, sig, warn = rng.choice(PRN_MEDS)
            line = f"Rx {len(med_lines) + 1}: {dname} {dose} - Sig: {sig} #20"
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
                    confidence=0.95,
                    needs_verification=False,
                )
            )

    dx_list = pat["diagnoses"][:3]
    followup = rng.choice(
        [
            "Follow-up: Recheck blood pressure and basic labs in 4 weeks.",
            "Follow-up: Schedule primary care follow-up in 3 months.",
            "Follow-up: Bring home blood pressure log to next clinic visit in 6 weeks.",
        ]
    )
    patient_line = f"{pat['name']} (Age {pat['age']}, DOB {pat['dob_us']})"
    prescriber_line = f"{doc} | {clinic}, {city}"
    header_sub = rng.choice(["OUTPATIENT PRESCRIPTION RECORD", "CLINIC MEDICATION ORDER", "E-PRESCRIPTION SUMMARY"])

    body_lines = [
        f"Patient: {patient_line}" + (f"    Date: {date_us}" if date_us else ""),
        f"Dx: {', '.join(dx_list)}",
        "",
        *med_lines,
        "",
        followup,
        prescriber_line,
    ]
    source_text = f"{clinic}\n{header_sub}\n\n" + "\n".join(body_lines)

    active_names = [f"{m['name']} {m['dosage']}" for m in meds_out if m["proposed_action"] == "create_reminder"]
    prn_names = [f"{m['name']} {m['dosage']}" for m in meds_out if m["proposed_action"] == "prn_no_schedule"]
    summary_parts = []
    if active_names:
        summary_parts.append(f"This prescription lists daily medicines to schedule: {', '.join(active_names)}.")
    if prn_names:
        summary_parts.append(f"As-needed medicines ({', '.join(prn_names)}) are only for symptoms and do not need daily reminders.")
    summary_parts.append(followup.replace("Follow-up: ", ""))

    ref = _record(
        document_type="prescription",
        document_date=date_iso,
        medications=meds_out,
        diagnoses=dx_list,
        follow_ups=[followup.replace("Follow-up: ", "")],
        doctor_instructions=followup.replace("Follow-up: ", ""),
        elderly_summary=" ".join(summary_parts),
    )

    accent = rng.choice(["#1e5c4a", "#194378", "#4d356b", "#6e2e2e"])
    html_ctx = {
        "header_title": clinic,
        "header_subtitle": header_sub,
        "accent_color": accent,
        "patient_line": patient_line,
        "date_line": date_us,
        "dx_line": ", ".join(dx_list),
        "med_lines": med_lines,
        "followup_line": followup,
        "prescriber_line": prescriber_line,
    }
    return {
        "case_id": f"rnd_rx_{subtype}_{idx:04d}",
        "category": f"prescription_{subtype}",
        "template": "prescription",
        "html_template": "prescription.html",
        "html_ctx": html_ctx,
        "size": (920, max(700, 360 + len(med_lines) * 76)),
        "header_title": clinic,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
    }


def _build_discharge_spec(
    idx: int,
    subtype: str,
    seniors: list[dict[str, Any]],
    catalog_drugs: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pat = _pick_patient(seniors, rng)
    hospital, city = rng.choice(TRAIN_HOSPITALS)
    doc = rng.choice(TRAIN_DOCTORS)
    iso, us, resume_iso, resume_us = _random_date_pair(rng)

    bp_sys, bp_dia = rng.randint(118, 146), rng.randint(66, 86)
    hr = rng.randint(60, 86)
    vitals = {"blood_pressure": f"{bp_sys}/{bp_dia} mmHg", "heart_rate": f"{hr} bpm"}
    vitals_line = f"BP {bp_sys}/{bp_dia} mmHg | HR {hr} bpm"

    meds_out: list[dict[str, Any]] = []
    safety_flags: list[dict[str, str]] = []
    sections: list[dict[str, Any]] = []
    body_lines = [
        f"Patient: {pat['name']} (Age {pat['age']})    Discharge Date: {us}",
        f"Diagnoses: {', '.join(pat['diagnoses'][:3])}",
        f"Vitals: {vitals_line}",
        "",
    ]

    # Active continued / new medications
    active_drugs = _pick_active_drugs(catalog_drugs, rng, k=rng.randint(1, 2))
    cont_items: list[dict[str, str]] = []
    body_lines.append("CONTINUE / ACTIVE MEDICATIONS:")
    for d in active_drugs:
        dname = _display_drug_name(d, rng)
        dose = rng.choice(d["standard_strengths"])
        if rng.random() < 0.35:
            sig, dpd, periods, times, food = rng.choice(EXPLICIT_TIME_SIGS)
        else:
            sig, dpd, periods, times, food = rng.choice(SHORTHAND_SIGS)
        line = f"CONTINUE {dname} {dose} - {sig}"
        cont_items.append({"text": line, "css_class": "line-normal"})
        body_lines.append(f"  {line}")
        meds_out.append(
            _med(
                name=dname,
                generic_name=d["generic_name"],
                dosage=dose,
                frequency_raw=sig,
                doses_per_day=dpd,
                timing_periods=list(periods),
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
    sections.append({"title": "Continue / Active Medications", "items": cont_items})

    # Temporary hold section
    if subtype in {"hold_only", "mixed_all"}:
        hold_count = 2 if subtype == "hold_only" and rng.random() < 0.45 else 1
        hold_picks = rng.sample(HOLD_SCENARIOS, k=hold_count)
        hold_items: list[dict[str, str]] = []
        body_lines.append("")
        body_lines.append("TEMPORARILY HELD MEDICATIONS:")
        for hs in hold_picks:
            dname, gname, dose = hs["drug"]
            if any(m["generic_name"] == gname for m in meds_out):
                continue
            no_eff = bool(hs.get("no_effective_date"))
            eff_date = None if no_eff else iso
            cond = hs["condition"].format(resume_iso=resume_iso)
            line = hs["phrase"].format(eff_us=us, resume_iso=resume_iso)
            hold_items.append({"text": line, "css_class": "line-hold"})
            body_lines.append(f"  {line}")
            meds_out.append(
                _med(
                    name=dname,
                    generic_name=gname,
                    dosage=dose,
                    frequency_raw=None,
                    doses_per_day=None,
                    timing_periods=[],
                    explicit_times=[],
                    with_food=None,
                    duration_days=None,
                    proposed_action="mark_held",
                    effective_date=eff_date,
                    hold_until_or_condition=cond,
                    reported_time=None,
                    source_quote=line,
                    warnings=[hs["warning"]],
                    confidence=0.96,
                    needs_verification=True,
                )
            )
            safety_flags.append(
                {
                    "severity": "warning",
                    "code": "temporarily_held_medication",
                    "message": f"{dname} {dose} is temporarily held ({cond}).",
                }
            )
        if hold_items:
            sections.append({"title": "Temporarily Held Medications", "items": hold_items})

    # Permanently discontinued section
    if subtype in {"stop_only", "mixed_all"}:
        dname, gname, dose, reason = rng.choice(DISCONTINUE_SCENARIOS)
        if not any(m["generic_name"] == gname for m in meds_out):
            has_stop_date = rng.random() < 0.7
            stop_line = (
                f"STOP / DISCONTINUE PERMANENTLY: {dname} {dose} effective {us} due to {reason}."
                if has_stop_date
                else f"STOP / DISCONTINUE PERMANENTLY: {dname} {dose} ({reason})."
            )
            sections.append(
                {
                    "title": "Permanently Discontinued Medications",
                    "items": [{"text": stop_line, "css_class": "line-stop"}],
                }
            )
            body_lines.extend(["", "PERMANENTLY DISCONTINUED:", f"  {stop_line}"])
            meds_out.append(
                _med(
                    name=dname,
                    generic_name=gname,
                    dosage=dose,
                    frequency_raw=None,
                    doses_per_day=None,
                    timing_periods=[],
                    explicit_times=[],
                    with_food=None,
                    duration_days=None,
                    proposed_action="mark_discontinued",
                    effective_date=iso if has_stop_date else None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=stop_line,
                    warnings=[f"Permanently stopped due to {reason}."],
                    confidence=0.97,
                    needs_verification=False,
                )
            )
            safety_flags.append(
                {
                    "severity": "warning",
                    "code": "discontinued_medication",
                    "message": f"{dname} {dose} has been permanently discontinued ({reason}).",
                }
            )

    # Clear PRN section on mixed discharge summaries
    if subtype == "mixed_all" and rng.random() < 0.75:
        dname, gname, dose, sig, warn = rng.choice(PRN_MEDS)
        prn_line = f"AS NEEDED (PRN): {dname} {dose} - {sig}"
        sections.append(
            {
                "title": "As-Needed (PRN) Medications",
                "items": [{"text": prn_line, "css_class": "line-normal"}],
            }
        )
        body_lines.extend(["", "AS-NEEDED (PRN):", f"  {prn_line}"])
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
                source_quote=prn_line,
                warnings=[warn],
                confidence=0.96,
                needs_verification=False,
            )
        )

    followup_lines = [
        f"Follow up with {doc} by {resume_us} to review medication changes.",
        f"Discharge clinician: {doc}, {hospital} ({city})",
    ]
    body_lines.extend(["", *followup_lines])
    header_sub = rng.choice(["HOSPITAL DISCHARGE SUMMARY", "AFTER-VISIT SUMMARY (AVS)", "MEDICATION RECONCILIATION"])
    source_text = f"{hospital}\n{header_sub}\n\n" + "\n".join(body_lines)

    summary_bits = [f"This visit summary from {us} updates your medicines."]
    for m in meds_out:
        if m["proposed_action"] == "create_reminder":
            summary_bits.append(f"Keep taking {m['name']} {m['dosage']} as directed.")
        elif m["proposed_action"] == "mark_held":
            summary_bits.append(f"Temporarily pause {m['name']} {m['dosage']} ({m['hold_until_or_condition']}).")
        elif m["proposed_action"] == "mark_discontinued":
            summary_bits.append(f"Stop taking {m['name']} {m['dosage']} permanently.")
        elif m["proposed_action"] == "prn_no_schedule":
            summary_bits.append(f"Use {m['name']} {m['dosage']} only as needed.")

    ref = _record(
        document_type="discharge_summary",
        document_date=iso,
        medications=meds_out,
        diagnoses=pat["diagnoses"][:3],
        vitals=vitals,
        follow_ups=[followup_lines[0]],
        doctor_instructions=followup_lines[0],
        elderly_summary=" ".join(summary_bits),
        safety_flags=safety_flags,
    )
    html_ctx = {
        "header_title": hospital,
        "header_subtitle": header_sub,
        "accent_color": rng.choice(["#184276", "#1f5a66", "#2b4263"]),
        "patient_line": f"{pat['name']} (Age {pat['age']})",
        "date_label": "Discharge Date",
        "date_line": us,
        "dx_line": ", ".join(pat["diagnoses"][:3]),
        "vitals_line": vitals_line,
        "sections": sections,
        "followup_lines": followup_lines,
    }
    return {
        "case_id": f"rnd_disch_{subtype}_{idx:04d}",
        "category": f"discharge_{subtype}",
        "template": "discharge_summary",
        "html_template": "discharge_summary.html",
        "html_ctx": html_ctx,
        "size": (940, max(820, 440 + len(meds_out) * 105)),
        "header_title": hospital,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
    }


def _build_pill_bottle_spec(
    idx: int,
    catalog_drugs: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pharmacy, addr = rng.choice(TRAIN_PHARMACIES)
    pat_name, _, _ = rng.choice(TRAIN_EXTRA_PATIENTS)
    doc = rng.choice(TRAIN_DOCTORS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.7
    rx_num = rng.randint(2100000, 8999999)
    qty = rng.choice([30, 60, 90])
    refills = rng.randint(0, 5)

    is_prn = rng.random() < 0.25
    if is_prn:
        dname, gname, dose, sig, warn = rng.choice(PRN_MEDS)
        drug_headline = f"{dname.upper()} {dose.upper()}"
        sig_line = f"{sig.upper()}."
        med = _med(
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
            source_quote=f"{drug_headline}\n{sig_line}",
            warnings=[warn],
            confidence=0.96,
            needs_verification=False,
        )
    else:
        drug = _pick_active_drugs(catalog_drugs, rng, k=1)[0]
        dname = _display_drug_name(drug, rng)
        dose = rng.choice(drug["standard_strengths"])
        if rng.random() < 0.35:
            sig, dpd, periods, times, food = rng.choice(EXPLICIT_TIME_SIGS)
        else:
            sig, dpd, periods, times, food = rng.choice(SHORTHAND_SIGS)
        drug_headline = f"{dname.upper()} {dose.upper()} TABLET"
        sig_line = f"{sig.upper()}."
        med = _med(
            name=dname,
            generic_name=drug["generic_name"],
            dosage=dose,
            frequency_raw=sig,
            doses_per_day=dpd,
            timing_periods=list(periods),
            explicit_times=list(times),
            with_food=food,
            duration_days=None,
            proposed_action="create_reminder",
            effective_date=None,
            hold_until_or_condition=None,
            reported_time=None,
            source_quote=f"{drug_headline}\n{sig_line}",
            warnings=list(drug["warnings"][:1]),
            confidence=0.97,
            needs_verification=False,
        )

    rx_meta_left = f"Rx #{rx_num}   PATIENT: {pat_name.upper()}"
    rx_meta_right = f"Qty: {qty}  Refills: {refills}" + (f"  Filled: {us}" if has_date else "")
    extra_lines = [f"Prescriber: {doc}", addr]
    header_sub = "PRESCRIPTION BOTTLE LABEL"
    body_lines = [rx_meta_left, rx_meta_right, "", drug_headline, sig_line, "", *extra_lines]
    source_text = f"{pharmacy}\n{header_sub}\n\n" + "\n".join(body_lines)

    summary = (
        f"This pharmacy bottle label is for {med['name']} {med['dosage']} as needed ({med['frequency_raw']}). No daily reminder is needed."
        if is_prn
        else f"This pharmacy bottle label is for {med['name']} {med['dosage']}. Follow the label directions: {med['frequency_raw']}."
    )
    ref = _record(
        document_type="pill_bottle",
        document_date=iso if has_date else None,
        medications=[med],
        elderly_summary=summary,
    )
    html_ctx = {
        "header_title": pharmacy,
        "header_subtitle": header_sub,
        "accent_color": rng.choice(["#b42d23", "#1b5594", "#1b6b4c", "#a85216"]),
        "rx_meta_left": rx_meta_left,
        "rx_meta_right": rx_meta_right,
        "drug_headline": drug_headline,
        "sig_line": sig_line,
        "extra_lines": extra_lines,
    }
    return {
        "case_id": f"rnd_bottle_{idx:04d}",
        "category": "pill_bottle_prn" if is_prn else "pill_bottle_active",
        "template": "pill_bottle",
        "html_template": "pill_bottle.html",
        "html_ctx": html_ctx,
        "size": (860, 520),
        "header_title": pharmacy,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
    }


def _build_caregiver_note_spec(
    idx: int,
    subtype: str,
    catalog_drugs: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    cg_who, subject = rng.choice(TRAIN_CAREGIVERS)
    iso, us, _, _ = _random_date_pair(rng)
    has_date = rng.random() < 0.85
    header_title = rng.choice(["DAILY CAREGIVER LOG", "HOME CARE NOTE", "FAMILY MEDICATION LOG"])
    header_sub = f"Written by {cg_who}" + (f" — {us}" if has_date else "")

    meds_out: list[dict[str, Any]] = []
    safety_flags: list[dict[str, str]] = []
    body_lines: list[str] = [f"Date: {us}" if has_date else "Caregiver Daily Update:"]

    picked = _pick_active_drugs(catalog_drugs, rng, k=2)
    d1, d2 = picked[0], picked[1]
    name1, dose1 = _display_drug_name(d1, rng), rng.choice(d1["standard_strengths"])
    name2, dose2 = _display_drug_name(d2, rng), rng.choice(d2["standard_strengths"])

    # Past-tense caregiver event (reported_time MUST stay out of explicit_times!)
    rep_12, rep_24 = rng.choice(
        [("8:00 AM", "08:00"), ("8:30 AM", "08:30"), ("12:15 PM", "12:15"), ("2:00 PM", "14:00"), ("7:15 AM", "07:15")]
    )
    past_line = f"- {subject.capitalize()} already took {name1} {dose1} at {rep_12} today with breakfast."
    body_lines.append(past_line)
    meds_out.append(
        _med(
            name=name1,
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
            reported_time=rep_24,
            source_quote=past_line,
            warnings=[],
            confidence=0.95,
            needs_verification=False,
        )
    )

    if subtype == "past_only":
        rep2_12, rep2_24 = rng.choice([("1:00 PM", "13:00"), ("5:30 PM", "17:30"), ("6:00 PM", "18:00")])
        past_line2 = f"- Gave {name2} {dose2} at {rep2_12}; drank a full glass of water."
        body_lines.append(past_line2)
        meds_out.append(
            _med(
                name=name2,
                generic_name=d2["generic_name"],
                dosage=dose2,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="log_history_event",
                effective_date=None,
                hold_until_or_condition=None,
                reported_time=rep2_24,
                source_quote=past_line2,
                warnings=[],
                confidence=0.95,
                needs_verification=False,
            )
        )
    elif subtype == "mixed_active_past":
        # Explicitly mirrors Phase 2 seed_14 failure mode:
        # past event keeps reported_time out of explicit_times; active item has effective_date=None!
        if rng.random() < 0.5:
            t12, t24, period = rng.choice([("9:00 PM", "21:00", "bedtime"), ("8:00 PM", "20:00", "evening"), ("9:30 PM", "21:30", "bedtime")])
            act_line = f"- Reminder: please give {name2} {dose2} every night at {t12}."
            meds_out.append(
                _med(
                    name=name2,
                    generic_name=d2["generic_name"],
                    dosage=dose2,
                    frequency_raw=f"every night at {t12}",
                    doses_per_day=1,
                    timing_periods=[period],
                    explicit_times=[t24],
                    with_food=None,
                    duration_days=None,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=act_line,
                    warnings=list(d2["warnings"][:1]),
                    confidence=0.94,
                    needs_verification=False,
                )
            )
        else:
            act_line = f"- Please remember to give {name2} {dose2} once every evening with dinner."
            meds_out.append(
                _med(
                    name=name2,
                    generic_name=d2["generic_name"],
                    dosage=dose2,
                    frequency_raw="once every evening with dinner",
                    doses_per_day=1,
                    timing_periods=["evening"],
                    explicit_times=[],
                    with_food="with_meal",
                    duration_days=None,
                    proposed_action="create_reminder",
                    effective_date=None,
                    hold_until_or_condition=None,
                    reported_time=None,
                    source_quote=act_line,
                    warnings=list(d2["warnings"][:1]),
                    confidence=0.94,
                    needs_verification=False,
                )
            )
        body_lines.append(act_line)
    else:  # uncertain
        doses = d2["standard_strengths"]
        d_lo = doses[0]
        d_hi = doses[min(1, len(doses) - 1)]
        if d_lo != d_hi and rng.random() < 0.6:
            unc_line = f"- Not sure whether {name2} should be {d_lo} or {d_hi} tonight—please check the bottle first!"
            unc_dose = None
            msg = f"Uncertain {name2} dose ({d_lo} vs {d_hi}); verify before giving."
        else:
            unc_line = f"- Not sure if {subject} already took {name2} {d_lo} this afternoon—check the pillbox before giving another."
            unc_dose = d_lo
            msg = f"Uncertain whether {name2} {d_lo} was already taken; verify pillbox to avoid double-dosing."
        body_lines.append(unc_line)
        meds_out.append(
            _med(
                name=name2,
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
                source_quote=unc_line,
                warnings=[msg],
                confidence=0.45,
                needs_verification=True,
            )
        )
        safety_flags.append({"severity": "warning", "code": "uncertain_dose_status", "message": msg})

    source_text = f"{header_title}\n{header_sub}\n\n" + "\n".join(body_lines)
    summary_parts = [f"This caregiver note records that {name1} {dose1} was already taken at {rep_12} today."]
    if subtype == "mixed_active_past":
        summary_parts.append(f"It also asks for a recurring reminder for {name2} {dose2}.")
    elif subtype == "uncertain":
        summary_parts.append(f"Please double-check {name2} before giving any dose because the note is unsure.")
    else:
        summary_parts.append(f"It also logs a past dose of {name2} {dose2}. No new daily reminders were created.")

    ref = _record(
        document_type="caregiver_note",
        document_date=iso if has_date else None,
        medications=meds_out,
        elderly_summary=" ".join(summary_parts),
        safety_flags=safety_flags,
    )
    html_ctx = {
        "header_title": header_title,
        "header_subtitle": header_sub,
        "paper_bg": rng.choice(["#fefae6", "#f4f8ff", "#fff7e8"]),
        "body_lines": body_lines,
    }
    return {
        "case_id": f"rnd_cg_{subtype}_{idx:04d}",
        "category": f"caregiver_{subtype}",
        "template": "caregiver_note",
        "html_template": "caregiver_note.html",
        "html_ctx": html_ctx,
        "size": (860, 620),
        "header_title": header_title,
        "header_subtitle": header_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
    }


def _build_lab_report_spec(
    idx: int,
    seniors: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    pat = _pick_patient(seniors, rng)
    lab_name, lab_sub = rng.choice(TRAIN_LABS)
    doc = rng.choice(TRAIN_DOCTORS)
    iso, us, resume_iso, resume_us = _random_date_pair(rng)

    k_val = round(rng.uniform(5.3, 5.9), 1)
    cr_val = round(rng.uniform(1.3, 1.8), 1)
    egfr = rng.randint(32, 48)
    na_val = rng.randint(136, 143)
    with_hold = rng.random() < 0.72

    lab_rows = [
        {"name": "Potassium", "value": f"{k_val} mEq/L", "flag": "[HIGH]" if with_hold else "", "flag_class": "flag-high" if with_hold else "", "ref_range": "3.5 - 5.0"},
        {"name": "Creatinine", "value": f"{cr_val} mg/dL", "flag": "[HIGH]", "flag_class": "flag-high", "ref_range": "0.6 - 1.1"},
        {"name": "eGFR", "value": f"{egfr} mL/min", "flag": "[LOW]", "flag_class": "flag-low", "ref_range": ">= 60"},
        {"name": "Sodium", "value": f"{na_val} mEq/L", "flag": "", "flag_class": "", "ref_range": "136 - 145"},
    ]
    vitals = {
        "potassium": f"{k_val} mEq/L",
        "creatinine": f"{cr_val} mg/dL",
        "egfr": f"{egfr} mL/min",
        "sodium": f"{na_val} mEq/L",
    }
    meta_line = f"Collection Date: {us}    Patient: {pat['name']} (Age {pat['age']})"
    body_lines = [
        meta_line,
        "BASIC METABOLIC PANEL (BMP):",
        f"  Potassium:   {k_val} mEq/L   {'[HIGH]  ' if with_hold else ''}(Ref 3.5-5.0)",
        f"  Creatinine:  {cr_val} mg/dL   [HIGH]  (Ref 0.6-1.1)",
        f"  eGFR:        {egfr} mL/min   [LOW]",
        f"  Sodium:      {na_val} mEq/L   (Ref 136-145)",
    ]

    meds_out: list[dict[str, Any]] = []
    safety_flags: list[dict[str, str]] = []
    clinician_note: str | None = None
    follow_ups: list[str] = []

    if with_hold:
        hold_drug, hold_gen, hold_dose = rng.choice(
            [
                ("Spironolactone", "spironolactone", "25 mg"),
                ("Lisinopril", "lisinopril", "20 mg"),
                ("Potassium Chloride", "potassium chloride", "20 mEq"),
            ]
        )
        clinician_note = (
            f"HOLD {hold_drug} {hold_dose} starting {us} due to elevated potassium ({k_val} mEq/L); "
            f"repeat BMP on {resume_us} before restarting."
        )
        body_lines.extend(["", f"Clinician Note ({doc}):", clinician_note])
        follow_ups.append(f"Repeat BMP on {resume_iso} before restarting {hold_drug}.")
        meds_out.append(
            _med(
                name=hold_drug,
                generic_name=hold_gen,
                dosage=hold_dose,
                frequency_raw=None,
                doses_per_day=None,
                timing_periods=[],
                explicit_times=[],
                with_food=None,
                duration_days=None,
                proposed_action="mark_held",
                effective_date=iso,
                hold_until_or_condition=f"until repeat BMP on {resume_iso} before restarting (due to elevated potassium {k_val} mEq/L)",
                reported_time=None,
                source_quote=clinician_note,
                warnings=[f"Temporarily held for elevated potassium ({k_val} mEq/L)."],
                confidence=0.96,
                needs_verification=True,
            )
        )
        safety_flags.append(
            {
                "severity": "critical",
                "code": "temporarily_held_medication",
                "message": f"{hold_drug} {hold_dose} temporarily held starting {iso} pending repeat BMP on {resume_iso}.",
            }
        )
        elderly_summary = (
            f"Your lab report from {us} shows higher potassium ({k_val}). Your doctor asks you to temporarily pause "
            f"{hold_drug} {hold_dose} starting {us} and repeat your blood test on {resume_us} before restarting."
        )
    else:
        follow_ups.append(f"Review lab results at follow-up visit with {doc}.")
        body_lines.extend(["", f"Clinician Note ({doc}): Routine follow-up at next clinic visit."])
        clinician_note = "Routine follow-up at next clinic visit."
        elderly_summary = (
            f"This lab report from {us} lists your metabolic blood test results (potassium {k_val}, creatinine {cr_val}, "
            f"eGFR {egfr}, sodium {na_val}). No medication changes were listed on this page."
        )

    source_text = f"{lab_name}\n{lab_sub}\n\n" + "\n".join(body_lines)
    ref = _record(
        document_type="lab_report",
        document_date=iso,
        medications=meds_out,
        vitals=vitals,
        follow_ups=follow_ups,
        doctor_instructions=clinician_note,
        elderly_summary=elderly_summary,
        safety_flags=safety_flags,
    )
    html_ctx = {
        "header_title": lab_name,
        "header_subtitle": lab_sub,
        "accent_color": rng.choice(["#185c80", "#224a6e", "#1a6155"]),
        "meta_line": meta_line,
        "lab_rows": lab_rows,
        "note_header": f"Clinician Note ({doc}):",
        "clinician_note": clinician_note,
    }
    return {
        "case_id": f"rnd_lab_{idx:04d}",
        "category": "lab_report_hold" if with_hold else "lab_report_clean",
        "template": "lab_report",
        "html_template": "lab_report.html",
        "html_ctx": html_ctx,
        "size": (940, 740),
        "header_title": lab_name,
        "header_subtitle": lab_sub,
        "body_lines": body_lines,
        "source_text": source_text,
        "reference": ref,
    }


def _render_single_spec(
    spec: dict[str, Any],
    out_img_path: Path,
    seed: int,
    use_chrome: bool,
    chrome_bin: str | None,
) -> tuple[str, int, int, str]:
    rng = random.Random(seed)
    img = None
    backend = "pil"
    if use_chrome and chrome_bin:
        html_str = render_template_html(spec["html_template"], spec["html_ctx"])
        w, h = spec["size"]
        img = render_html_to_png_chrome(html_str, width=w, height=h, chrome_bin=chrome_bin)
        if img is not None:
            backend = "chrome_html"
    if img is None:
        img = render_document_pil(
            template=spec["template"],
            header_title=spec["header_title"],
            header_subtitle=spec["header_subtitle"],
            body_lines=spec["body_lines"],
            rng=rng,
            theme_variant=seed % 4,
        )
    aug = apply_camera_augmentation(img, rng, heavy_phone_sim=False, max_edge=1280)
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    aug.save(out_img_path, format="PNG")
    return spec["case_id"], aug.width, aug.height, backend


def generate_rendered_summaries(
    *,
    out_root: Path = DEFAULT_OUT_ROOT,
    total_count: int = 220,
    seed: int = 20261129,
    use_chrome: bool = True,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Generate ~220 rendered US clinical summaries & caregiver notes with verified targets."""
    rng = random.Random(seed)
    catalog = load_geriatric_drug_catalog()
    catalog_drugs = catalog["drugs"]
    _ = build_drug_lookup(catalog)
    seniors = load_synthea_older_adults()

    # Balanced composition tuned directly to Phase 2 failure modes
    plan: list[tuple[str, str]] = []
    # 72 prescriptions (24 shorthand-only, 16 explicit-times, 20 mixed, 12 prn-only)
    plan.extend([("rx", "shorthand_only")] * 24)
    plan.extend([("rx", "explicit_times")] * 16)
    plan.extend([("rx", "mixed")] * 20)
    plan.extend([("rx", "prn_only")] * 12)
    # 60 discharge summaries (26 mixed_all with hold+stop+prn, 20 hold_only, 14 stop_only)
    plan.extend([("discharge", "mixed_all")] * 26)
    plan.extend([("discharge", "hold_only")] * 20)
    plan.extend([("discharge", "stop_only")] * 14)
    # 28 pill bottles
    plan.extend([("bottle", "standard")] * 28)
    # 40 caregiver notes (18 mixed_active_past, 14 past_only, 8 uncertain)
    plan.extend([("caregiver", "mixed_active_past")] * 18)
    plan.extend([("caregiver", "past_only")] * 14)
    plan.extend([("caregiver", "uncertain")] * 8)
    # 20 lab reports
    plan.extend([("lab", "standard")] * 20)

    if total_count < len(plan):
        rng.shuffle(plan)
        plan = plan[:total_count]
    elif total_count > len(plan):
        extra = total_count - len(plan)
        for i in range(extra):
            plan.append(plan[i % len(plan)])

    specs: list[dict[str, Any]] = []
    for idx, (kind, subtype) in enumerate(plan, start=1):
        if kind == "rx":
            spec = _build_prescription_spec(idx, subtype, seniors, catalog_drugs, rng)
        elif kind == "discharge":
            spec = _build_discharge_spec(idx, subtype, seniors, catalog_drugs, rng)
        elif kind == "bottle":
            spec = _build_pill_bottle_spec(idx, catalog_drugs, rng)
        elif kind == "caregiver":
            spec = _build_caregiver_note_spec(idx, subtype, catalog_drugs, rng)
        else:
            spec = _build_lab_report_spec(idx, seniors, rng)

        # Gate every spec against JSON Schema + self-reward >= 0.99
        errs = validate_record_schema(spec["reference"])
        if errs:
            raise ValueError(f"Schema error in {spec['case_id']}: {errs}")
        ver = score_prediction(spec["reference"], spec["reference"], source_text=spec["source_text"])
        if ver.reward < 0.99:
            raise ValueError(
                f"Self-reward < 0.99 in {spec['case_id']}: reward={ver.reward}, "
                f"components={ver.components}, counts={ver.counts}"
            )
        specs.append(spec)

    chrome_bin = find_chrome_binary() if use_chrome else None
    images_dir = out_root / "images" / "rendered"
    images_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_root / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    # Render PNGs in parallel (mix Chrome HTML/CSS + PIL diversity)
    render_results: dict[str, tuple[int, int, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {}
        for i, spec in enumerate(specs):
            img_path = images_dir / f"{spec['case_id']}.png"
            # Render ~70% with Chrome HTML/CSS templates and ~30% with varied PIL layouts for visual diversity
            spec_use_chrome = bool(use_chrome and chrome_bin and (i % 10 < 7))
            fut = pool.submit(
                _render_single_spec,
                spec,
                img_path,
                seed + i * 31,
                spec_use_chrome,
                chrome_bin,
            )
            futs[fut] = spec["case_id"]
        for done_idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            cid, w, h, backend = fut.result()
            render_results[cid] = (w, h, backend)
            if done_idx % 40 == 0 or done_idx == len(specs):
                print(f"[render_summaries] Rendered {done_idx}/{len(specs)} images", flush=True)

    jsonl_path = sources_dir / "rendered_summaries.jsonl"
    category_counts: dict[str, int] = {}
    backend_counts: dict[str, int] = {}
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for spec in specs:
            cid = spec["case_id"]
            w, h, backend = render_results[cid]
            row = {
                "case_id": cid,
                "source": "rendered_summaries",
                "category": spec["category"],
                "image_path": f"images/rendered/{cid}.png",
                "source_text": spec["source_text"],
                "reference": spec["reference"],
                "metadata": {
                    "template": spec["template"],
                    "render_backend": backend,
                    "image_width": w,
                    "image_height": h,
                    "synthea_seeded": bool(seniors),
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            category_counts[spec["category"]] = category_counts.get(spec["category"], 0) + 1
            backend_counts[backend] = backend_counts.get(backend, 0) + 1

    manifest = {
        "source": "rendered_summaries",
        "num_rows": len(specs),
        "seed": seed,
        "jsonl_path": "sources/rendered_summaries.jsonl",
        "category_counts": dict(sorted(category_counts.items())),
        "backend_counts": backend_counts,
        "synthea_seniors_loaded": len(seniors),
    }
    (sources_dir / "rendered_summaries.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Render US clinical summaries & caregiver notes.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--count", type=int, default=220)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--no-chrome", action="store_true", help="Force PIL renderer instead of headless Chrome.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    manifest = generate_rendered_summaries(
        out_root=args.out_root,
        total_count=args.count,
        seed=args.seed,
        use_chrome=not args.no_chrome,
        max_workers=args.workers,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
