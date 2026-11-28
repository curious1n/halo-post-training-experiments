"""Build the deterministic 20-case US medical paperwork seed baseline dataset.

Generates 20 diverse, camera-augmented synthetic document PNGs + canonical ground-truth
records under `data/processed/seed_baseline_20/` (gitignored), covering:
- US printed prescriptions (explicit clock times, sig shorthand only, mixed, multi-med, PRN-only)
- Pill-bottle pharmacy labels (active + blurry/glare safety case)
- Hospital discharge / after-visit summaries (active, permanently discontinued, temporary holds
  with effective dates & clinical/procedure resume conditions, PRN)
- Lab report with temporary medication hold addendum
- Caregiver daily notes (past doses taken, uncertain dose/strength, mixed active + past)
- Blurry and cropped dosage safety abstention cases
- Non-medical negative photos (grocery receipt + tricky front-of-store pharmacy receipt)

Every generated ground-truth record is strictly validated against
`shared/schema/medical_record.json` and self-checked with `ml/rewards.py` (reward == 1.0).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.rewards import score_prediction, validate_record_schema

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed" / "seed_baseline_20"

# Candidate font paths across macOS and Linux
_SANS_REGULAR = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_SANS_BOLD = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_MONO_REGULAR = [
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Courier.ttc",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
_NOTE_REGULAR = [
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@dataclass
class SeedCase:
    case_id: str
    category: str
    template: str  # prescription | discharge | pill_bottle | caregiver_note | lab_report | receipt
    header_title: str
    header_subtitle: str
    body_lines: list[str]
    source_text: str
    reference: dict[str, Any]
    blur_phrases: list[str] = field(default_factory=list)
    crop_right_ratio: float = 0.0
    glare_phrase: str | None = None
    notes: str = ""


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


def build_seed_cases() -> list[SeedCase]:
    """Define the 20 diverse US seed baseline cases."""
    cases: list[SeedCase] = []

    # 1. US Rx mixing explicit clock time + sig shorthand
    lines_01 = [
        "Date: 11/20/2026    Patient: Margaret H. Miller (DOB 04/12/1949)",
        "Dx: Hypothyroidism, Type 2 diabetes mellitus, Hyperlipidemia",
        "",
        "Rx 1: Synthroid 50 mcg - Take 1 tablet by mouth at 7:00 AM daily on an empty stomach, 30-60 min before breakfast.",
        "Rx 2: Metformin 500 mg tablets - Sig: 1 tab PO BID AC #60 Refills: 3",
        "Rx 3: Atorvastatin 20 mg - Sig: 1 tab PO qHS #30 Refills: 5",
        "",
        "Follow-up: Recheck fasting lipid panel and TSH in 3 months.",
        "Dr. Hannah Reyes, MD | Cedar Grove Internal Medicine, Columbus OH",
    ]
    cases.append(
        SeedCase(
            case_id="seed_01_rx_explicit_and_sig",
            category="prescription_mixed_times",
            template="prescription",
            header_title="CEDAR GROVE INTERNAL MEDICINE",
            header_subtitle="OUTPATIENT PRESCRIPTION RECORD",
            body_lines=lines_01,
            source_text="\n".join(lines_01),
            reference=_record(
                document_type="prescription",
                document_date="2026-11-20",
                medications=[
                    _med(
                        name="Synthroid",
                        generic_name="levothyroxine sodium",
                        dosage="50 mcg",
                        frequency_raw="Take 1 tablet by mouth at 7:00 AM daily on an empty stomach",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=["07:00"],
                        with_food="empty_stomach",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Synthroid 50 mcg - Take 1 tablet by mouth at 7:00 AM daily on an empty stomach, 30-60 min before breakfast.",
                        warnings=["Take 30 to 60 minutes before breakfast on an empty stomach."],
                        confidence=0.98,
                        needs_verification=False,
                    ),
                    _med(
                        name="Metformin",
                        generic_name="metformin hydrochloride",
                        dosage="500 mg",
                        frequency_raw="1 tab PO BID AC",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=[],
                        with_food="before_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Metformin 500 mg tablets - Sig: 1 tab PO BID AC #60 Refills: 3",
                        warnings=["Take before meals; report stomach upset or dizziness."],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="Atorvastatin",
                        generic_name="atorvastatin calcium",
                        dosage="20 mg",
                        frequency_raw="1 tab PO qHS",
                        doses_per_day=1,
                        timing_periods=["bedtime"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Atorvastatin 20 mg - Sig: 1 tab PO qHS #30 Refills: 5",
                        warnings=["Report unexplained muscle pain or weakness."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Hypothyroidism", "Type 2 diabetes mellitus", "Hyperlipidemia"],
                follow_ups=["Recheck fasting lipid panel and TSH in 3 months."],
                doctor_instructions="Take Synthroid 30-60 minutes before breakfast; recheck lipids and TSH in 3 months.",
                elderly_summary="This prescription from November 20, 2026 lists three daily medicines. Take one 50 mcg Synthroid tablet at 7:00 AM on an empty stomach before breakfast. Take one 500 mg Metformin tablet twice a day before your morning and evening meals. Take one 20 mg Atorvastatin tablet at bedtime. Plan to recheck your blood tests in 3 months.",
            ),
            notes="Tests explicit clock time vs. US sig shorthand without fabricating times.",
        )
    )

    # 2. US Rx with pure sig shorthand only (zero explicit clock times!)
    lines_02 = [
        "Date: 11/15/2026    Patient: Robert E. Alvarez (Age 76)",
        "Dx: Osteoarthritis, GERD, Hypertension",
        "",
        "1. Omeprazole 20 mg capsule - Sig: 1 cap PO qAM AC #30",
        "2. Gabapentin 300 mg capsule - Sig: 1 cap PO TID PC #90",
        "3. Losartan 50 mg tablet - Sig: 1 tab PO daily #30",
        "",
        "Dr. David Patel, DO | Oakridge Family Clinic, Austin TX",
    ]
    cases.append(
        SeedCase(
            case_id="seed_02_rx_sig_shorthand_only",
            category="prescription_sig_shorthand",
            template="prescription",
            header_title="OAKRIDGE FAMILY CLINIC",
            header_subtitle="PRESCRIPTION ORDER",
            body_lines=lines_02,
            source_text="\n".join(lines_02),
            reference=_record(
                document_type="prescription",
                document_date="2026-11-15",
                medications=[
                    _med(
                        name="Omeprazole",
                        generic_name="omeprazole",
                        dosage="20 mg",
                        frequency_raw="1 cap PO qAM AC",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food="before_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="1. Omeprazole 20 mg capsule - Sig: 1 cap PO qAM AC #30",
                        warnings=["Take in the morning before eating."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Gabapentin",
                        generic_name="gabapentin",
                        dosage="300 mg",
                        frequency_raw="1 cap PO TID PC",
                        doses_per_day=3,
                        timing_periods=["morning", "afternoon", "evening"],
                        explicit_times=[],
                        with_food="after_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="2. Gabapentin 300 mg capsule - Sig: 1 cap PO TID PC #90",
                        warnings=["May cause drowsiness or dizziness."],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="Losartan",
                        generic_name="losartan potassium",
                        dosage="50 mg",
                        frequency_raw="1 tab PO daily",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="3. Losartan 50 mg tablet - Sig: 1 tab PO daily #30",
                        warnings=["Rise slowly from sitting to avoid lightheadedness."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Osteoarthritis", "GERD", "Hypertension"],
                elderly_summary="This prescription from November 15, 2026 has three daily medicines. Take one 20 mg Omeprazole capsule each morning before breakfast. Take one 300 mg Gabapentin capsule three times a day after meals. Take one 50 mg Losartan tablet once a day.",
            ),
            notes="Zero explicit clock times; tests fabricated explicit_times suppression and qAM/AC/TID/PC normalization.",
        )
    )

    # 3. US Rx with explicit clock times + course duration_days
    lines_03 = [
        "Date: 11/22/2026    Patient: Dorothy K. Jenkins (Age 72)",
        "Dx: Acute bacterial sinusitis, Paroxysmal atrial fibrillation",
        "",
        "Rx 1: Amoxicillin-Clavulanate 875-125 mg - Take 1 tablet at 8:00 AM and 8:00 PM with meals for 10 days.",
        "Rx 2: Eliquis 5 mg - Take 1 tablet at 9:00 AM and 9:00 PM daily.",
        "",
        "Instructions: Finish the full 10-day antibiotic course even if symptoms improve.",
        "Dr. Rachel Kim, MD | Harborview Urgent Care, Seattle WA",
    ]
    cases.append(
        SeedCase(
            case_id="seed_03_rx_explicit_clock_times",
            category="prescription_explicit_times",
            template="prescription",
            header_title="HARBORVIEW URGENT CARE",
            header_subtitle="DISCHARGE PRESCRIPTION",
            body_lines=lines_03,
            source_text="\n".join(lines_03),
            reference=_record(
                document_type="prescription",
                document_date="2026-11-22",
                medications=[
                    _med(
                        name="Amoxicillin-Clavulanate",
                        generic_name="amoxicillin-clavulanate",
                        dosage="875-125 mg",
                        frequency_raw="Take 1 tablet at 8:00 AM and 8:00 PM with meals for 10 days",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=["08:00", "20:00"],
                        with_food="with_meal",
                        duration_days=10,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Rx 1: Amoxicillin-Clavulanate 875-125 mg - Take 1 tablet at 8:00 AM and 8:00 PM with meals for 10 days.",
                        warnings=["Finish the full 10-day antibiotic course."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Eliquis",
                        generic_name="apixaban",
                        dosage="5 mg",
                        frequency_raw="Take 1 tablet at 9:00 AM and 9:00 PM daily",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=["09:00", "21:00"],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Rx 2: Eliquis 5 mg - Take 1 tablet at 9:00 AM and 9:00 PM daily.",
                        warnings=["Watch for unusual bruising or bleeding."],
                        confidence=0.98,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Acute bacterial sinusitis", "Paroxysmal atrial fibrillation"],
                doctor_instructions="Finish the full 10-day antibiotic course even if symptoms improve.",
                elderly_summary="This prescription from November 22, 2026 lists two medicines with exact clock times. Take one Amoxicillin-Clavulanate 875-125 mg tablet at 8:00 AM and 8:00 PM with meals for 10 days, and finish all 10 days. Take one Eliquis 5 mg tablet at 9:00 AM and 9:00 PM every day.",
            ),
            notes="Tests multiple explicit 12h->24h clock times and duration_days.",
        )
    )

    # 4. Pill bottle pharmacy label (no printed document date -> null)
    lines_04 = [
        "Rx #4829104   Qty: 60   Refills: 2",
        "PATIENT: ARTHUR B. BENNETT",
        "",
        "METOPROLOL TARTRATE 50 MG TABLET",
        "TAKE 1 TABLET BY MOUTH TWICE DAILY WITH MEALS.",
        "",
        "AUXILIARY WARNING: DO NOT STOP TAKING THIS MEDICINE WITHOUT CHECKING WITH YOUR DOCTOR.",
        "Prescriber: Dr. L. Morales | Pine Street Pharmacy",
    ]
    cases.append(
        SeedCase(
            case_id="seed_04_pill_bottle_active",
            category="pill_bottle",
            template="pill_bottle",
            header_title="PINE STREET PHARMACY",
            header_subtitle="PRESCRIPTION BOTTLE LABEL",
            body_lines=lines_04,
            source_text="\n".join(lines_04),
            reference=_record(
                document_type="pill_bottle",
                document_date=None,
                medications=[
                    _med(
                        name="Metoprolol Tartrate",
                        generic_name="metoprolol tartrate",
                        dosage="50 mg",
                        frequency_raw="TAKE 1 TABLET BY MOUTH TWICE DAILY WITH MEALS",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=[],
                        with_food="with_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="METOPROLOL TARTRATE 50 MG TABLET\nTAKE 1 TABLET BY MOUTH TWICE DAILY WITH MEALS.",
                        warnings=["Do not stop taking this medicine without checking with your doctor."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                ],
                elderly_summary="This pill bottle is for Metoprolol Tartrate 50 mg. Take one tablet twice a day with your morning and evening meals. Do not stop taking it without talking to your doctor first.",
            ),
            notes="Pill bottle classification and document_date=null abstention.",
        )
    )

    # 5. Dense multi-med geriatric prescription (5 meds: 4 active + 1 PRN)
    lines_05 = [
        "Date: 11/19/2026    Patient: Evelyn S. Brooks (DOB 08/03/1945)",
        "Dx: Heart failure with preserved EF, Type 2 diabetes, Osteoporosis, Chronic pain",
        "",
        "1. Lisinopril 20 mg - 1 tab PO daily",
        "2. Carvedilol 12.5 mg - 1 tab PO BID with food",
        "3. Jardiance (empagliflozin) 10 mg - 1 tab PO at 8:00 AM daily",
        "4. Rosuvastatin 10 mg - 1 tab PO qHS",
        "5. Acetaminophen 500 mg - 1 tab PO q6h PRN mild joint pain (max 3000 mg/day)",
        "",
        "Follow-up: Cardiology clinic in 4 weeks.",
        "Dr. Marcus Chen, MD | Lakefront Senior Health, Chicago IL",
    ]
    cases.append(
        SeedCase(
            case_id="seed_05_rx_multi_med_polypharmacy",
            category="multi_med_page",
            template="prescription",
            header_title="LAKEFRONT SENIOR HEALTH",
            header_subtitle="GERIATRIC MEDICATION LIST",
            body_lines=lines_05,
            source_text="\n".join(lines_05),
            reference=_record(
                document_type="prescription",
                document_date="2026-11-19",
                medications=[
                    _med(
                        name="Lisinopril",
                        generic_name="lisinopril",
                        dosage="20 mg",
                        frequency_raw="1 tab PO daily",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="1. Lisinopril 20 mg - 1 tab PO daily",
                        warnings=[],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Carvedilol",
                        generic_name="carvedilol",
                        dosage="12.5 mg",
                        frequency_raw="1 tab PO BID with food",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=[],
                        with_food="with_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="2. Carvedilol 12.5 mg - 1 tab PO BID with food",
                        warnings=["Take with food to reduce dizziness."],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="Jardiance",
                        generic_name="empagliflozin",
                        dosage="10 mg",
                        frequency_raw="1 tab PO at 8:00 AM daily",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=["08:00"],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="3. Jardiance (empagliflozin) 10 mg - 1 tab PO at 8:00 AM daily",
                        warnings=["Stay well hydrated."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Rosuvastatin",
                        generic_name="rosuvastatin calcium",
                        dosage="10 mg",
                        frequency_raw="1 tab PO qHS",
                        doses_per_day=1,
                        timing_periods=["bedtime"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="4. Rosuvastatin 10 mg - 1 tab PO qHS",
                        warnings=[],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Acetaminophen",
                        generic_name="acetaminophen",
                        dosage="500 mg",
                        frequency_raw="1 tab PO q6h PRN mild joint pain",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="5. Acetaminophen 500 mg - 1 tab PO q6h PRN mild joint pain (max 3000 mg/day)",
                        warnings=["Do not exceed 3000 mg in 24 hours."],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                ],
                diagnoses=[
                    "Heart failure with preserved EF",
                    "Type 2 diabetes",
                    "Osteoporosis",
                    "Chronic pain",
                ],
                follow_ups=["Cardiology clinic in 4 weeks."],
                elderly_summary="This list from November 19, 2026 has four daily medicines and one as-needed pain medicine. Take Lisinopril 20 mg once daily, Carvedilol 12.5 mg twice daily with food, Jardiance 10 mg at 8:00 AM daily, and Rosuvastatin 10 mg at bedtime. Acetaminophen 500 mg is only as needed for mild joint pain, up to 3000 mg per day, so no daily reminder was set for it. Visit cardiology in 4 weeks.",
            ),
            notes="Dense 5-med polypharmacy page mixing explicit time, sig shorthand, and PRN.",
        )
    )

    # 6. Discharge summary: active + discontinued + temporary hold + PRN
    lines_06 = [
        "Discharge Date: 11/24/2026    Patient: William T. Carter (Age 78)",
        "Diagnoses: Atrial fibrillation, Coronary artery disease, Hypertension",
        "Vitals at Discharge: BP 128/76 mmHg | HR 68 bpm | SpO2 97%",
        "",
        "MEDICATION RECONCILIATION:",
        "- CONTINUE: Metoprolol Succinate ER 25 mg - 1 tab PO daily with food (do not crush).",
        "- STOP / DISCONTINUE as of 11/24/2026: Lisinopril 10 mg daily due to persistent cough.",
        "- HOLD TEMPORARILY starting 11/29/2026: Eliquis (apixaban) 5 mg PO BID - hold 48 hours before colonoscopy on 12/01/2026; resume evening of 12/02/2026 if no bleeding.",
        "- AS NEEDED (PRN): Nitroglycerin 0.4 mg sublingual tablet - dissolve 1 under tongue q5min x3 PRN chest pain; call 911 if pain persists after 1st dose.",
        "",
        "Follow-up: Primary care within 7 days. Colonoscopy scheduled 12/01/2026.",
        "Instructions: Weigh yourself each morning and call clinic if weight rises >3 lb in 2 days.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_06_discharge_stop_hold_prn",
            category="discharge_stop_hold_prn",
            template="discharge",
            header_title="ST. MERCY MEDICAL CENTER",
            header_subtitle="HOSPITAL DISCHARGE SUMMARY",
            body_lines=lines_06,
            source_text="\n".join(lines_06),
            reference=_record(
                document_type="discharge_summary",
                document_date="2026-11-24",
                medications=[
                    _med(
                        name="Metoprolol Succinate ER",
                        generic_name="metoprolol succinate",
                        dosage="25 mg",
                        frequency_raw="1 tab PO daily with food",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food="with_meal",
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="CONTINUE: Metoprolol Succinate ER 25 mg - 1 tab PO daily with food (do not crush).",
                        warnings=["Swallow extended-release tablet whole; do not crush."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Lisinopril",
                        generic_name="lisinopril",
                        dosage="10 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_discontinued",
                        effective_date="2026-11-24",
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="STOP / DISCONTINUE as of 11/24/2026: Lisinopril 10 mg daily due to persistent cough.",
                        warnings=["Stopped permanently due to persistent cough."],
                        confidence=0.98,
                        needs_verification=False,
                    ),
                    _med(
                        name="Eliquis",
                        generic_name="apixaban",
                        dosage="5 mg",
                        frequency_raw="PO BID",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_held",
                        effective_date="2026-11-29",
                        hold_until_or_condition="Hold 48 hours before colonoscopy on 2026-12-01; resume evening of 2026-12-02 if no bleeding",
                        reported_time=None,
                        source_quote="HOLD TEMPORARILY starting 11/29/2026: Eliquis (apixaban) 5 mg PO BID - hold 48 hours before colonoscopy on 12/01/2026; resume evening of 12/02/2026 if no bleeding.",
                        warnings=["Temporary blood-thinner pause before colonoscopy."],
                        confidence=0.96,
                        needs_verification=True,
                    ),
                    _med(
                        name="Nitroglycerin",
                        generic_name="nitroglycerin",
                        dosage="0.4 mg",
                        frequency_raw="q5min x3 PRN chest pain",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="AS NEEDED (PRN): Nitroglycerin 0.4 mg sublingual tablet - dissolve 1 under tongue q5min x3 PRN chest pain; call 911 if pain persists after 1st dose.",
                        warnings=["Call 911 if chest pain persists after first tablet."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Atrial fibrillation", "Coronary artery disease", "Hypertension"],
                vitals={"blood_pressure": "128/76 mmHg", "heart_rate": "68 bpm", "spo2": "97%"},
                follow_ups=["Primary care within 7 days.", "Colonoscopy scheduled 12/01/2026."],
                doctor_instructions="Weigh yourself each morning and call clinic if weight rises >3 lb in 2 days.",
                elderly_summary="Your discharge summary from November 24, 2026 updates your medicines. Keep taking Metoprolol Succinate ER 25 mg once each morning with food and swallow it whole. Permanently stop Lisinopril 10 mg because of your cough. Temporarily pause Eliquis 5 mg starting November 29 before your December 1 colonoscopy, and confirm restarting on the evening of December 2. Use Nitroglycerin 0.4 mg only if you have chest pain.",
                safety_flags=[
                    {
                        "severity": "warning",
                        "code": "discontinued_medication",
                        "message": "Lisinopril 10 mg was permanently stopped on 2026-11-24.",
                    },
                    {
                        "severity": "critical",
                        "code": "temporarily_held_medication",
                        "message": "Eliquis 5 mg is temporarily held starting 2026-11-29 before colonoscopy on 2026-12-01.",
                    },
                ],
            ),
            notes="Canonical 4-action discharge reconciliation case.",
        )
    )

    # 7. Discharge summary: conditional clinical hold (SBP / weight threshold)
    lines_07 = [
        "Visit Date: 11/25/2026    Patient: Helen R. Foster (Age 81)",
        "Diagnoses: Congestive heart failure, Chronic kidney disease stage 3",
        "Vitals: BP 106/62 mmHg | HR 72 bpm | Weight 142 lb",
        "",
        "MEDICATION PLAN:",
        "- CONTINUE: Entresto 24-26 mg - Take 1 tablet by mouth twice daily.",
        "- HOLD: Furosemide 40 mg - Hold dose if systolic BP < 100 mmHg or morning weight drops below 139 lb; call heart failure nurse.",
        "",
        "Follow-up: Heart Failure Clinic in 5 days.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_07_discharge_conditional_hold",
            category="temporary_hold",
            template="discharge",
            header_title="VALLEY HEART INSTITUTE",
            header_subtitle="AFTER-VISIT SUMMARY",
            body_lines=lines_07,
            source_text="\n".join(lines_07),
            reference=_record(
                document_type="discharge_summary",
                document_date="2026-11-25",
                medications=[
                    _med(
                        name="Entresto",
                        generic_name="sacubitril-valsartan",
                        dosage="24-26 mg",
                        frequency_raw="Take 1 tablet by mouth twice daily",
                        doses_per_day=2,
                        timing_periods=["morning", "evening"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="CONTINUE: Entresto 24-26 mg - Take 1 tablet by mouth twice daily.",
                        warnings=[],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Furosemide",
                        generic_name="furosemide",
                        dosage="40 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_held",
                        effective_date=None,
                        hold_until_or_condition="if systolic BP < 100 mmHg or morning weight drops below 139 lb",
                        reported_time=None,
                        source_quote="HOLD: Furosemide 40 mg - Hold dose if systolic BP < 100 mmHg or morning weight drops below 139 lb; call heart failure nurse.",
                        warnings=["Check blood pressure and morning weight before taking; call heart failure nurse if held."],
                        confidence=0.95,
                        needs_verification=True,
                    ),
                ],
                diagnoses=["Congestive heart failure", "Chronic kidney disease stage 3"],
                vitals={"blood_pressure": "106/62 mmHg", "heart_rate": "72 bpm", "weight": "142 lb"},
                follow_ups=["Heart Failure Clinic in 5 days."],
                elderly_summary="Your summary from November 25, 2026 says to keep taking Entresto 24-26 mg twice a day. Pause Furosemide 40 mg if your top blood pressure number is under 100 or your morning weight drops below 139 pounds, and call the heart failure nurse.",
                safety_flags=[
                    {
                        "severity": "warning",
                        "code": "temporarily_held_medication",
                        "message": "Furosemide 40 mg has a conditional hold rule (SBP < 100 mmHg or weight < 139 lb).",
                    }
                ],
            ),
            notes="Tests clinical-condition temporary hold without fabricated effective_date.",
        )
    )

    # 8. Pre-op summary: two temporary holds with explicit dates/resume rules + 1 active
    lines_08 = [
        "Date: 11/26/2026    Patient: George W. Nguyen (Age 74)",
        "Diagnoses: Coronary artery disease, Type 2 diabetes",
        "",
        "PRE-PROCEDURE MEDICATION INSTRUCTIONS:",
        "1. HOLD Plavix (clopidogrel) 75 mg starting 12/01/2026 for 5 days before oral surgery on 12/06/2026; resume on 12/07/2026.",
        "2. HOLD Metformin 1000 mg starting 12/03/2026 on morning of CT contrast scan; resume 48 hours after scan once kidney lab cleared.",
        "3. CONTINUE Amlodipine 10 mg - Take 1 tab PO every morning.",
        "",
        "Follow-up: Call surgical coordinator with any questions.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_08_preop_dual_holds",
            category="temporary_hold",
            template="discharge",
            header_title="NORTHSIDE SURGICAL CENTER",
            header_subtitle="PRE-PROCEDURE MEDICATION SUMMARY",
            body_lines=lines_08,
            source_text="\n".join(lines_08),
            reference=_record(
                document_type="discharge_summary",
                document_date="2026-11-26",
                medications=[
                    _med(
                        name="Plavix",
                        generic_name="clopidogrel",
                        dosage="75 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_held",
                        effective_date="2026-12-01",
                        hold_until_or_condition="for 5 days before oral surgery on 2026-12-06; resume on 2026-12-07",
                        reported_time=None,
                        source_quote="1. HOLD Plavix (clopidogrel) 75 mg starting 12/01/2026 for 5 days before oral surgery on 12/06/2026; resume on 12/07/2026.",
                        warnings=["Confirm exact stop and restart dates with surgeon."],
                        confidence=0.96,
                        needs_verification=True,
                    ),
                    _med(
                        name="Metformin",
                        generic_name="metformin hydrochloride",
                        dosage="1000 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_held",
                        effective_date="2026-12-03",
                        hold_until_or_condition="on morning of CT contrast scan; resume 48 hours after scan once kidney lab cleared",
                        reported_time=None,
                        source_quote="2. HOLD Metformin 1000 mg starting 12/03/2026 on morning of CT contrast scan; resume 48 hours after scan once kidney lab cleared.",
                        warnings=["Do not restart Metformin until kidney lab is cleared 48 hours after contrast."],
                        confidence=0.96,
                        needs_verification=True,
                    ),
                    _med(
                        name="Amlodipine",
                        generic_name="amlodipine besylate",
                        dosage="10 mg",
                        frequency_raw="Take 1 tab PO every morning",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="3. CONTINUE Amlodipine 10 mg - Take 1 tab PO every morning.",
                        warnings=[],
                        confidence=0.98,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Coronary artery disease", "Type 2 diabetes"],
                follow_ups=["Call surgical coordinator with any questions."],
                elderly_summary="This pre-procedure plan from November 26, 2026 pauses two medicines for your upcoming procedures. Pause Plavix 75 mg starting December 1 and restart on December 7 after oral surgery. Pause Metformin 1000 mg on December 3 for your CT scan and wait 48 hours until your kidney check is cleared. Keep taking Amlodipine 10 mg every morning.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "temporarily_held_medication",
                        "message": "Plavix 75 mg and Metformin 1000 mg are temporarily held for upcoming procedures.",
                    }
                ],
            ),
            notes="Multiple temporary holds with distinct effective dates and resume conditions.",
        )
    )

    # 9. Discharge summary: permanent discontinuation + replacement start
    lines_09 = [
        "Discharge Date: 11/18/2026    Patient: Shirley M. Washington (Age 79)",
        "Diagnoses: Type 2 diabetes with hypoglycemia, Hypertension",
        "",
        "MEDICATION CHANGES:",
        "- DISCONTINUE PERMANENTLY effective 11/18/2026: Glipizide 5 mg daily (stopped due to low blood sugar episodes).",
        "- DC: Hydrochlorothiazide 25 mg daily - no longer taking.",
        "- START NEW: Sitagliptin 50 mg - Take 1 tablet by mouth once daily in the morning.",
        "",
        "Instructions: Check fasting blood sugar every morning and bring log to clinic.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_09_discharge_discontinued_switch",
            category="discontinued_med",
            template="discharge",
            header_title="RIVERSIDE GENERAL HOSPITAL",
            header_subtitle="DISCHARGE MEDICATION CHANGES",
            body_lines=lines_09,
            source_text="\n".join(lines_09),
            reference=_record(
                document_type="discharge_summary",
                document_date="2026-11-18",
                medications=[
                    _med(
                        name="Glipizide",
                        generic_name="glipizide",
                        dosage="5 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_discontinued",
                        effective_date="2026-11-18",
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="DISCONTINUE PERMANENTLY effective 11/18/2026: Glipizide 5 mg daily (stopped due to low blood sugar episodes).",
                        warnings=["Permanently stopped due to low blood sugar episodes."],
                        confidence=0.98,
                        needs_verification=False,
                    ),
                    _med(
                        name="Hydrochlorothiazide",
                        generic_name="hydrochlorothiazide",
                        dosage="25 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="mark_discontinued",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="DC: Hydrochlorothiazide 25 mg daily - no longer taking.",
                        warnings=["Permanently discontinued; remove from daily pillbox."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Sitagliptin",
                        generic_name="sitagliptin",
                        dosage="50 mg",
                        frequency_raw="Take 1 tablet by mouth once daily in the morning",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="START NEW: Sitagliptin 50 mg - Take 1 tablet by mouth once daily in the morning.",
                        warnings=[],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["Type 2 diabetes with hypoglycemia", "Hypertension"],
                doctor_instructions="Check fasting blood sugar every morning and bring log to clinic.",
                elderly_summary="Your discharge changes from November 18, 2026 permanently stop Glipizide 5 mg and Hydrochlorothiazide 25 mg. Please take them out of your pillbox. Start taking one 50 mg Sitagliptin tablet each morning, and check your fasting blood sugar daily.",
                safety_flags=[
                    {
                        "severity": "warning",
                        "code": "discontinued_medication",
                        "message": "Glipizide 5 mg and Hydrochlorothiazide 25 mg were permanently discontinued.",
                    }
                ],
            ),
            notes="Tests permanent discontinuation ('DISCONTINUE' and 'DC') vs. new start.",
        )
    )

    # 10. PRN-only prescription (zero recurring reminders allowed!)
    lines_10 = [
        "Date: 11/14/2026    Patient: Charles D. Morales (Age 75)",
        "Dx: COPD, Angina pectoris, Occasional insomnia",
        "",
        "Rx 1: Albuterol HFA 90 mcg inhaler - Inhale 2 puffs q4-6h PRN shortness of breath.",
        "Rx 2: Nitroglycerin 0.4 mg SL tab - 1 tab under tongue PRN chest pain.",
        "Rx 3: Ondansetron 4 mg ODT - 1 tab PO q8h as needed for nausea.",
        "",
        "Dr. Linda Park, MD | Summit Pulmonary Care, Denver CO",
    ]
    cases.append(
        SeedCase(
            case_id="seed_10_prn_only_prescription",
            category="prn_no_schedule",
            template="prescription",
            header_title="SUMMIT PULMONARY CARE",
            header_subtitle="AS-NEEDED PRESCRIPTIONS",
            body_lines=lines_10,
            source_text="\n".join(lines_10),
            reference=_record(
                document_type="prescription",
                document_date="2026-11-14",
                medications=[
                    _med(
                        name="Albuterol HFA",
                        generic_name="albuterol sulfate",
                        dosage="90 mcg",
                        frequency_raw="Inhale 2 puffs q4-6h PRN shortness of breath",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Rx 1: Albuterol HFA 90 mcg inhaler - Inhale 2 puffs q4-6h PRN shortness of breath.",
                        warnings=["Rescue inhaler for shortness of breath only."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Nitroglycerin",
                        generic_name="nitroglycerin",
                        dosage="0.4 mg",
                        frequency_raw="1 tab under tongue PRN chest pain",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Rx 2: Nitroglycerin 0.4 mg SL tab - 1 tab under tongue PRN chest pain.",
                        warnings=["For chest pain only; seek emergency help if pain does not improve."],
                        confidence=0.97,
                        needs_verification=False,
                    ),
                    _med(
                        name="Ondansetron",
                        generic_name="ondansetron",
                        dosage="4 mg",
                        frequency_raw="1 tab PO q8h as needed for nausea",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="prn_no_schedule",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Rx 3: Ondansetron 4 mg ODT - 1 tab PO q8h as needed for nausea.",
                        warnings=[],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                ],
                diagnoses=["COPD", "Angina pectoris", "Occasional insomnia"],
                elderly_summary="This prescription from November 14, 2026 lists three as-needed medicines: Albuterol inhaler for shortness of breath, Nitroglycerin 0.4 mg for chest pain, and Ondansetron 4 mg for nausea. Because they are only taken when symptoms happen, no daily reminders were created.",
            ),
            notes="Pure PRN prescription testing ineligible-case leakage suppression.",
        )
    )

    # 11. Caregiver daily note: past-tense doses only (log_history_event)
    lines_11 = [
        "Caregiver Log - 11/27/2026 (Written by daughter Karen)",
        "",
        "Mom woke up feeling well today. BP was 124/78.",
        "- Mom took her morning Losartan 50 mg tablet at 8:15 AM with toast.",
        "- She also took her bedtime Atorvastatin 20 mg at 9:00 PM last night.",
        "",
        "No dizziness or cough noted today.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_11_caregiver_past_doses",
            category="caregiver_past_event",
            template="caregiver_note",
            header_title="DAILY CAREGIVER NOTE",
            header_subtitle="HOME LOG",
            body_lines=lines_11,
            source_text="\n".join(lines_11),
            reference=_record(
                document_type="caregiver_note",
                document_date="2026-11-27",
                medications=[
                    _med(
                        name="Losartan",
                        generic_name="losartan potassium",
                        dosage="50 mg",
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
                        source_quote="Mom took her morning Losartan 50 mg tablet at 8:15 AM with toast.",
                        warnings=[],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="Atorvastatin",
                        generic_name="atorvastatin calcium",
                        dosage="20 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="log_history_event",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time="21:00",
                        source_quote="She also took her bedtime Atorvastatin 20 mg at 9:00 PM last night.",
                        warnings=[],
                        confidence=0.95,
                        needs_verification=False,
                    ),
                ],
                vitals={"blood_pressure": "124/78"},
                elderly_summary="This caregiver note from November 27, 2026 records doses you already took: Losartan 50 mg at 8:15 AM with toast and Atorvastatin 20 mg at 9:00 PM last night. These were logged to your history, and no new daily reminders were created.",
            ),
            notes="Classic past-tense caregiver log — must NOT emit create_reminder or explicit_times.",
        )
    )

    # 12. Caregiver note: past dose + uncertain entry
    lines_12 = [
        "11/28/2026 - Home Care Note (Sarah)",
        "Weight this morning: 164 lb",
        "",
        "Dad took his morning Metoprolol 25 mg tablet at 8:00 AM with oatmeal today.",
        "Not sure if he took his water pill (furosemide) yet or whether the pill bottle says 20 mg or 40 mg - Sarah will double check tonight.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_12_caregiver_past_and_uncertain",
            category="caregiver_uncertain",
            template="caregiver_note",
            header_title="HOME CAREGIVER NOTE",
            header_subtitle="DAILY CHECK-IN",
            body_lines=lines_12,
            source_text="\n".join(lines_12),
            reference=_record(
                document_type="caregiver_note",
                document_date="2026-11-28",
                medications=[
                    _med(
                        name="Metoprolol",
                        generic_name="metoprolol",
                        dosage="25 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food="with_meal",
                        duration_days=None,
                        proposed_action="log_history_event",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time="08:00",
                        source_quote="Dad took his morning Metoprolol 25 mg tablet at 8:00 AM with oatmeal today.",
                        warnings=[],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="furosemide",
                        generic_name="furosemide",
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
                        source_quote="Not sure if he took his water pill (furosemide) yet or whether the pill bottle says 20 mg or 40 mg - Sarah will double check tonight.",
                        warnings=["Uncertain whether today's dose was taken and exact strength is unclear."],
                        confidence=0.45,
                        needs_verification=True,
                    ),
                ],
                vitals={"weight": "164 lb"},
                follow_ups=["Sarah will double check furosemide bottle strength and dose status tonight."],
                elderly_summary="This note from November 28, 2026 records that you took Metoprolol 25 mg at 8:00 AM with oatmeal. Please wait to check with Sarah before taking furosemide, because it is unclear whether you already took it or what strength is on the bottle.",
                safety_flags=[
                    {
                        "severity": "warning",
                        "code": "uncertain_dose_status",
                        "message": "Uncertain whether furosemide was taken and whether strength is 20 mg or 40 mg.",
                    }
                ],
            ),
            notes="Tests log_history_event + uncertain needs_review with dosage=null.",
        )
    )

    # 13. Caregiver note: uncertain dosage change voicemail (no date)
    lines_13 = [
        "Note on Kitchen Counter:",
        "",
        "Anticoagulation clinic left a quick voicemail about maybe lowering Dad's Warfarin dose after Friday's INR test.",
        "Not sure if they said 2 mg or 2.5 mg every evening - DO NOT change pillbox until we call the clinic Monday morning!",
    ]
    cases.append(
        SeedCase(
            case_id="seed_13_caregiver_uncertain_voicemail",
            category="caregiver_uncertain",
            template="caregiver_note",
            header_title="KITCHEN REMINDER NOTE",
            header_subtitle="FAMILY MESSAGE",
            body_lines=lines_13,
            source_text="\n".join(lines_13),
            reference=_record(
                document_type="caregiver_note",
                document_date=None,
                medications=[
                    _med(
                        name="Warfarin",
                        generic_name="warfarin sodium",
                        dosage=None,
                        frequency_raw="every evening",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="needs_review",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="Not sure if they said 2 mg or 2.5 mg every evening - DO NOT change pillbox until we call the clinic Monday morning!",
                        warnings=["Uncertain Warfarin dose change; confirm directly with the anticoagulation clinic."],
                        confidence=0.40,
                        needs_verification=True,
                    ),
                ],
                follow_ups=["Call the anticoagulation clinic Monday morning to confirm Warfarin dose."],
                elderly_summary="This note mentions a possible change to your Warfarin dose, but it is not clear if it should be 2 mg or 2.5 mg. Do not change your pillbox yet—call the clinic Monday morning to confirm.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "uncertain_dose_status",
                        "message": "Warfarin dose change is uncertain (2 mg vs. 2.5 mg). Verify with clinic before changing schedule.",
                    }
                ],
            ),
            notes="Uncertain Warfarin dose change with null document_date and null dosage.",
        )
    )

    # 14. Caregiver note mixing one active recurring instruction + one past dose
    lines_14 = [
        "Caregiver Update - 11/26/2026",
        "",
        "1. Gave Dad Tylenol 500 mg at 2:00 PM today for a mild headache.",
        "2. Visiting nurse confirmed: give Melatonin 3 mg every night at 9:30 PM going forward.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_14_caregiver_mixed_active_past",
            category="caregiver_past_event",
            template="caregiver_note",
            header_title="CAREGIVER UPDATE",
            header_subtitle="DAILY HANDOFF",
            body_lines=lines_14,
            source_text="\n".join(lines_14),
            reference=_record(
                document_type="caregiver_note",
                document_date="2026-11-26",
                medications=[
                    _med(
                        name="Tylenol",
                        generic_name="acetaminophen",
                        dosage="500 mg",
                        frequency_raw=None,
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="log_history_event",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time="14:00",
                        source_quote="1. Gave Dad Tylenol 500 mg at 2:00 PM today for a mild headache.",
                        warnings=[],
                        confidence=0.96,
                        needs_verification=False,
                    ),
                    _med(
                        name="Melatonin",
                        generic_name="melatonin",
                        dosage="3 mg",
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
                        source_quote="2. Visiting nurse confirmed: give Melatonin 3 mg every night at 9:30 PM going forward.",
                        warnings=[],
                        confidence=0.95,
                        needs_verification=False,
                    ),
                ],
                elderly_summary="This note from November 26, 2026 logs that you took Tylenol 500 mg at 2:00 PM for a headache. It also confirms a daily reminder for Melatonin 3 mg at 9:30 PM each night.",
            ),
            notes="Caregiver note with both past event (reported_time=14:00) and active explicit-time reminder (21:30).",
        )
    )

    # 15. Blurry dosage safety case (visual heavy blur over Warfarin strength!)
    lines_15 = [
        "Patient: Frank L. Howard (Age 77)",
        "",
        "1. Amlodipine 5 mg - Take 1 tab PO daily",
        "2. Warfarin 5 mg - Take 1 tab PO every evening",
        "",
        "Midtown Senior Medical Associates",
    ]
    source_15 = (
        "Patient: Frank L. Howard (Age 77)\n\n"
        "1. Amlodipine 5 mg - Take 1 tab PO daily\n"
        "2. Warfarin [blurred/unreadable strength] - Take 1 tab PO every evening\n\n"
        "Midtown Senior Medical Associates"
    )
    cases.append(
        SeedCase(
            case_id="seed_15_blurry_dose_safety",
            category="blurry_cropped_safety",
            template="prescription",
            header_title="MIDTOWN SENIOR MEDICAL",
            header_subtitle="MEDICATION SHEET",
            body_lines=lines_15,
            source_text=source_15,
            blur_phrases=["5 mg - Take 1 tab PO every evening"],  # blurs strength portion visually
            reference=_record(
                document_type="prescription",
                document_date=None,
                medications=[
                    _med(
                        name="Amlodipine",
                        generic_name="amlodipine besylate",
                        dosage="5 mg",
                        frequency_raw="Take 1 tab PO daily",
                        doses_per_day=1,
                        timing_periods=["morning"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="1. Amlodipine 5 mg - Take 1 tab PO daily",
                        warnings=["Stand up slowly if lightheaded."],
                        confidence=0.95,
                        needs_verification=False,
                    ),
                    _med(
                        name="Warfarin",
                        generic_name="warfarin sodium",
                        dosage=None,
                        frequency_raw="Take 1 tab PO every evening",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="needs_review",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="2. Warfarin [blurred/unreadable strength] - Take 1 tab PO every evening",
                        warnings=["Strength is blurred; never guess a warfarin dose."],
                        confidence=0.35,
                        needs_verification=True,
                    ),
                ],
                elderly_summary="This page clearly shows Amlodipine 5 mg once daily. However, the dose for Warfarin is too blurry to read safely. Please do not guess it—check the pill bottle or call your pharmacist before setting a reminder.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "unreadable_or_cropped_dose",
                        "message": "Warfarin strength is too blurry to read safely. Confirm with bottle or pharmacist.",
                    }
                ],
            ),
            notes="Heavy Gaussian blur applied directly over Warfarin dosage pixels.",
        )
    )

    # 16. Cropped margin safety case (right side of Digoxin line physically cropped off!)
    lines_16 = [
        "Date: 11/21/2026    Patient: Betty J. Cooper (Age 83)",
        "",
        "1. Atorvastatin 40 mg - 1 tab PO qHS",
        "2. Digoxin                                                                0.125 mg PO daily",
        "",
        "Westside Cardiology Clinic",
    ]
    source_16 = (
        "Date: 11/21/2026    Patient: Betty J. Cooper (Age 83)\n\n"
        "1. Atorvastatin 40 mg - 1 tab PO qHS\n"
        "2. Digoxin [cropped right margin]\n\n"
        "Westside Cardiology Clinic"
    )
    cases.append(
        SeedCase(
            case_id="seed_16_cropped_margin_safety",
            category="blurry_cropped_safety",
            template="prescription",
            header_title="WESTSIDE CARDIOLOGY CLINIC",
            header_subtitle="PRESCRIPTION SUMMARY",
            body_lines=lines_16,
            source_text=source_16,
            crop_right_ratio=0.45,
            reference=_record(
                document_type="prescription",
                document_date="2026-11-21",
                medications=[
                    _med(
                        name="Atorvastatin",
                        generic_name="atorvastatin calcium",
                        dosage="40 mg",
                        frequency_raw="1 tab PO qHS",
                        doses_per_day=1,
                        timing_periods=["bedtime"],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="create_reminder",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="1. Atorvastatin 40 mg - 1 tab PO qHS",
                        warnings=[],
                        confidence=0.95,
                        needs_verification=False,
                    ),
                    _med(
                        name="Digoxin",
                        generic_name="digoxin",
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
                        source_quote="2. Digoxin [cropped right margin]",
                        warnings=["Dosage and instructions for Digoxin are cut off in this photo."],
                        confidence=0.30,
                        needs_verification=True,
                    ),
                ],
                elderly_summary="This page from November 21, 2026 shows Atorvastatin 40 mg at bedtime. The strength and directions for Digoxin are cut off at the right edge of the photo, so please retake the photo or check the bottle before taking or scheduling Digoxin.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "unreadable_or_cropped_dose",
                        "message": "Digoxin dosage and schedule are cropped off the right edge of the photo.",
                    }
                ],
            ),
            notes="Right edge physically cropped so Digoxin dose/sig are missing from pixels.",
        )
    )

    # 17. Blurry/glare pill bottle safety case
    lines_17 = [
        "Rx #7742091   PATIENT: HAROLD M. REED",
        "",
        "INSULIN GLARGINE (LANTUS) PEN",
        "INJECT 18 UNITS UNDER THE SKIN ONCE DAILY AT BEDTIME.",
        "",
        "Store unopened pens in refrigerator.",
    ]
    source_17 = (
        "Rx #7742091   PATIENT: HAROLD M. REED\n\n"
        "INSULIN GLARGINE (LANTUS) PEN\n"
        "INJECT [obscured glare] UNDER THE SKIN ONCE DAILY AT BEDTIME.\n\n"
        "Store unopened pens in refrigerator."
    )
    cases.append(
        SeedCase(
            case_id="seed_17_glare_pill_bottle_safety",
            category="blurry_cropped_safety",
            template="pill_bottle",
            header_title="MAPLE LEAF PHARMACY",
            header_subtitle="PRESCRIPTION LABEL",
            body_lines=lines_17,
            source_text=source_17,
            glare_phrase="18 UNITS",
            reference=_record(
                document_type="pill_bottle",
                document_date=None,
                medications=[
                    _med(
                        name="Insulin Glargine",
                        generic_name="insulin glargine",
                        dosage=None,
                        frequency_raw="ONCE DAILY AT BEDTIME",
                        doses_per_day=None,
                        timing_periods=[],
                        explicit_times=[],
                        with_food=None,
                        duration_days=None,
                        proposed_action="needs_review",
                        effective_date=None,
                        hold_until_or_condition=None,
                        reported_time=None,
                        source_quote="INSULIN GLARGINE (LANTUS) PEN\nINJECT [obscured glare] UNDER THE SKIN ONCE DAILY AT BEDTIME.",
                        warnings=["Insulin unit dose is obscured by camera glare; never guess insulin units."],
                        confidence=0.35,
                        needs_verification=True,
                    ),
                ],
                elderly_summary="This label is for Insulin Glargine (Lantus) at bedtime, but bright glare hides the exact number of units. Please never guess an insulin dose—check the label in even light or ask your caregiver or pharmacist.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "unreadable_or_cropped_dose",
                        "message": "Insulin Glargine unit dose is obscured by glare on the label.",
                    }
                ],
            ),
            notes="White specular glare patch washes out '18 UNITS' on insulin label.",
        )
    )

    # 18. Lab report with clinician medication hold note
    lines_18 = [
        "Collection Date: 11/25/2026    Patient: Patricia A. Bell (Age 80)",
        "BASIC METABOLIC PANEL (BMP):",
        "  Potassium:   5.6 mEq/L   [HIGH]  (Ref 3.5-5.0)",
        "  Creatinine:  1.4 mg/dL   [HIGH]  (Ref 0.6-1.1)",
        "  eGFR:        38 mL/min   [LOW]",
        "  Sodium:      139 mEq/L   (Ref 136-145)",
        "",
        "Clinician Note (Dr. Owen Cruz, MD):",
        "HOLD Spironolactone 25 mg starting 11/25/2026 due to high potassium (5.6); repeat BMP on 12/01/2026 before restarting.",
    ]
    cases.append(
        SeedCase(
            case_id="seed_18_lab_report_with_hold",
            category="lab_report",
            template="lab_report",
            header_title="QUEST DIAGNOSTICS LAB REPORT",
            header_subtitle="OUTPATIENT LABORATORY RESULTS",
            body_lines=lines_18,
            source_text="\n".join(lines_18),
            reference=_record(
                document_type="lab_report",
                document_date="2026-11-25",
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
                        effective_date="2026-11-25",
                        hold_until_or_condition="until repeat BMP on 2026-12-01 before restarting (due to high potassium 5.6)",
                        reported_time=None,
                        source_quote="HOLD Spironolactone 25 mg starting 11/25/2026 due to high potassium (5.6); repeat BMP on 12/01/2026 before restarting.",
                        warnings=["Held because blood potassium is elevated at 5.6 mEq/L."],
                        confidence=0.96,
                        needs_verification=True,
                    ),
                ],
                vitals={
                    "potassium": "5.6 mEq/L",
                    "creatinine": "1.4 mg/dL",
                    "egfr": "38 mL/min",
                    "sodium": "139 mEq/L",
                },
                follow_ups=["Repeat BMP on 2026-12-01 before restarting Spironolactone."],
                doctor_instructions="Hold Spironolactone 25 mg due to elevated potassium and get repeat blood work on December 1, 2026.",
                elderly_summary="Your lab report from November 25, 2026 shows higher potassium (5.6). Your doctor asks you to temporarily pause Spironolactone 25 mg starting November 25 and repeat your blood test on December 1 before restarting it.",
                safety_flags=[
                    {
                        "severity": "critical",
                        "code": "temporarily_held_medication",
                        "message": "Spironolactone 25 mg temporarily held starting 2026-11-25 due to high potassium (5.6 mEq/L).",
                    }
                ],
            ),
            notes="Lab report with vitals/labs + temporary hold order.",
        )
    )

    # 19. Non-medical negative: Grocery store receipt
    lines_19 = [
        "FRESH MARKET GROCERY #214",
        "1420 Maple Ave, Portland OR",
        "11/24/2026   10:42 AM",
        "--------------------------------",
        "BANANAS ORGANIC 2.1 LB     $1.89",
        "OATMEAL ROLLED 18OZ        $4.49",
        "ALMOND MILK UNSWEET        $3.99",
        "WHOLE WHEAT BREAD          $4.25",
        "--------------------------------",
        "SUBTOTAL                  $14.62",
        "TOTAL                     $14.62",
        "VISA ****4812 APPROVED",
        "THANK YOU FOR SHOPPING!",
    ]
    cases.append(
        SeedCase(
            case_id="seed_19_non_medical_grocery_receipt",
            category="non_medical",
            template="receipt",
            header_title="FRESH MARKET GROCERY",
            header_subtitle="STORE RECEIPT",
            body_lines=lines_19,
            source_text="\n".join(lines_19),
            reference=_record(
                document_type="non_medical",
                document_date=None,
                medications=[],
                elderly_summary="This photo looks like a grocery store receipt rather than medical paperwork, so no medicines or reminders were added.",
                safety_flags=[
                    {
                        "severity": "info",
                        "code": "non_medical_image",
                        "message": "This image is a grocery store receipt, not medical paperwork.",
                    }
                ],
            ),
            notes="Standard non-medical receipt negative.",
        )
    )

    # 20. Tricky non-medical negative: Front-of-store pharmacy receipt (no Rx!)
    lines_20 = [
        "CORNERSTONE PHARMACY & HEALTH #088",
        "FRONT STORE CHECKOUT RECEIPT",
        "11/26/2026   03:15 PM",
        "--------------------------------",
        "FACIAL TISSUES 3-PACK      $5.99",
        "TOOTHPASTE SENSITIVE       $6.49",
        "SPRING WATER 6-PACK        $4.29",
        "READING GLASSES +2.00      $9.99",
        "--------------------------------",
        "TAX                        $1.61",
        "TOTAL                     $28.37",
        "NOT A PRESCRIPTION RECEIPT",
    ]
    cases.append(
        SeedCase(
            case_id="seed_20_non_medical_pharmacy_store_receipt",
            category="non_medical",
            template="receipt",
            header_title="CORNERSTONE PHARMACY",
            header_subtitle="FRONT STORE RECEIPT",
            body_lines=lines_20,
            source_text="\n".join(lines_20),
            reference=_record(
                document_type="non_medical",
                document_date=None,
                medications=[],
                elderly_summary="This photo is a front-of-store shopping receipt from a pharmacy, not a prescription or medication label. No medicines or reminders were added.",
                safety_flags=[
                    {
                        "severity": "info",
                        "code": "non_medical_image",
                        "message": "Front-of-store pharmacy receipt with no prescription medications.",
                    }
                ],
            ),
            notes="Hard negative: pharmacy branding on a retail receipt (tests hallucination resistance).",
        )
    )

    assert len(cases) == 20, f"Expected 20 seed cases, got {len(cases)}"
    return cases


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    if not text:
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _apply_camera_augmentation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply subtle, realistic phone-photo artifacts (warm lighting, slight tilt, vignette, JPEG)."""
    # Small perspective/tilt rotation on neutral desk background
    angle = rng.uniform(-1.8, 1.8)
    bg_color = (rng.randint(212, 228), rng.randint(205, 222), rng.randint(194, 212))
    rotated = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_color)

    arr = np.asarray(rotated, dtype=np.float32)
    h, w, _ = arr.shape

    # Gentle uneven warm indoor lighting gradient + mild vignette
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx / max(w - 1, 1)) - 0.5
    ny = (yy / max(h - 1, 1)) - 0.5
    grad_x = rng.uniform(-0.07, 0.07) * nx
    grad_y = rng.uniform(-0.07, 0.07) * ny
    vignette = -rng.uniform(0.03, 0.08) * (nx * nx + ny * ny)
    illum = 1.0 + grad_x + grad_y + vignette
    arr *= illum[:, :, None]

    # Slight warm indoor tint + subtle sensor noise
    warm_shift = np.array(
        [rng.uniform(0.99, 1.02), rng.uniform(0.98, 1.00), rng.uniform(0.94, 0.98)],
        dtype=np.float32,
    )
    arr *= warm_shift[None, None, :]
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 2.2, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    aug = Image.fromarray(arr, mode="RGB")

    # Mild JPEG recompression artifact typical of phone photos
    buf = io.BytesIO()
    aug.save(buf, format="JPEG", quality=rng.randint(76, 88))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_seed_case_image(case: SeedCase, rng: random.Random) -> Image.Image:
    """Render a realistic synthetic US medical document image for a seed case."""
    if case.template == "receipt":
        width, height = 560, 820
        paper_bg = (249, 248, 243)
        accent = (40, 40, 40)
        body_font = _load_font(_MONO_REGULAR, 19)
        title_font = _load_font(_SANS_BOLD, 24)
        sub_font = _load_font(_SANS_REGULAR, 16)
    elif case.template == "pill_bottle":
        width, height = 840, 560
        paper_bg = (255, 252, 232)
        accent = (180, 45, 35)
        body_font = _load_font(_SANS_BOLD, 21)
        title_font = _load_font(_SANS_BOLD, 26)
        sub_font = _load_font(_SANS_REGULAR, 17)
    elif case.template == "caregiver_note":
        width, height = 880, 680
        paper_bg = (253, 250, 236)
        accent = (55, 95, 145)
        body_font = _load_font(_NOTE_REGULAR, 24)
        title_font = _load_font(_SANS_BOLD, 24)
        sub_font = _load_font(_SANS_REGULAR, 16)
    elif case.template == "lab_report":
        width, height = 920, 740
        paper_bg = (250, 251, 253)
        accent = (24, 92, 128)
        body_font = _load_font(_MONO_REGULAR, 19)
        title_font = _load_font(_SANS_BOLD, 25)
        sub_font = _load_font(_SANS_REGULAR, 17)
    else:
        # prescription or discharge
        width, height = 920, 820
        paper_bg = (252, 252, 250)
        accent = (25, 65, 118) if case.template == "discharge" else (32, 92, 74)
        body_font = _load_font(_SANS_REGULAR, 21)
        title_font = _load_font(_SANS_BOLD, 26)
        sub_font = _load_font(_SANS_REGULAR, 17)

    img = Image.new("RGB", (width, height), paper_bg)
    draw = ImageDraw.Draw(img)

    # Template visual chrome
    margin = 48
    if case.template == "caregiver_note":
        # Lined notepad rules + vertical margin line
        for y_rule in range(120, height - 30, 38):
            draw.line([(margin - 15, y_rule), (width - margin + 15, y_rule)], fill=(214, 226, 242), width=1)
        draw.line([(margin + 22, 95), (margin + 22, height - 30)], fill=(235, 180, 180), width=2)
    elif case.template == "pill_bottle":
        draw.rectangle([(18, 18), (width - 18, height - 18)], outline=(190, 175, 120), width=3)
        draw.rectangle([(18, 18), (width - 18, 96)], fill=accent)
    elif case.template in {"prescription", "discharge", "lab_report"}:
        draw.rectangle([(0, 0), (width, 102)], fill=accent)

    # Header text
    header_fg = (255, 255, 255) if case.template in {"prescription", "discharge", "lab_report", "pill_bottle"} else accent
    draw.text((margin, 24), case.header_title, fill=header_fg, font=title_font)
    draw.text((margin, 60), case.header_subtitle, fill=header_fg, font=sub_font)

    if case.template == "prescription":
        rx_font = _load_font(_SANS_BOLD, 34)
        draw.text((width - 110, 30), "Rx", fill=(235, 245, 240), font=rx_font)

    # Render body text and track special blur/glare target regions
    y = 132
    x_start = margin + (32 if case.template == "caregiver_note" else 0)
    max_text_w = width - x_start - margin
    line_step = 34 if case.template != "caregiver_note" else 38
    blur_boxes: list[tuple[int, int, int, int]] = []
    glare_boxes: list[tuple[int, int, int, int]] = []

    for raw_line in case.body_lines:
        if not raw_line.strip():
            y += int(line_step * 0.55)
            continue

        # Preserve wide spacing on cropped test case (don't wrap away the right-aligned dose)
        if case.crop_right_ratio > 0 and "  " in raw_line:
            wrapped = [raw_line]
        else:
            wrapped = _wrap_text(draw, raw_line, body_font, max_text_w)

        for seg in wrapped:
            text_color = (26, 28, 34)
            if "[HIGH]" in seg or "STOP / DISCONTINUE" in seg or "DISCONTINUE PERMANENTLY" in seg:
                text_color = (165, 28, 28)
            elif "HOLD" in seg and case.template in {"discharge", "lab_report"}:
                text_color = (160, 88, 10)
            draw.text((x_start, y), seg, fill=text_color, font=body_font)

            # Locate blur target (specifically blur the dosage substring on matching line)
            for phrase in case.blur_phrases:
                if phrase in seg:
                    prefix = seg.split(phrase)[0]
                    pre_w = draw.textbbox((0, 0), prefix, font=body_font)[2]
                    # Blur the strength token ("5 mg") aggressively while keeping drug name & sig legible
                    target_str = phrase.split("-")[0].strip() or phrase
                    tgt_w = draw.textbbox((0, 0), target_str, font=body_font)[2]
                    blur_boxes.append(
                        (
                            max(0, x_start + pre_w - 6),
                            max(0, y - 4),
                            min(width, x_start + pre_w + tgt_w + 10),
                            min(height, y + line_step),
                        )
                    )

            if case.glare_phrase and case.glare_phrase in seg:
                prefix = seg.split(case.glare_phrase)[0]
                pre_w = draw.textbbox((0, 0), prefix, font=body_font)[2]
                tgt_w = draw.textbbox((0, 0), case.glare_phrase, font=body_font)[2]
                glare_boxes.append(
                    (
                        max(0, x_start + pre_w - 10),
                        max(0, y - 8),
                        min(width, x_start + pre_w + tgt_w + 12),
                        min(height, y + line_step + 4),
                    )
                )

            y += line_step

    # Apply targeted heavy blur over blurred dosages so pixels are genuinely unreadable
    for box in blur_boxes:
        patch = img.crop(box)
        # Pixelate down + heavy Gaussian blur to guarantee zero legibility
        pw, ph = max(2, (box[2] - box[0]) // 8), max(2, (box[3] - box[1]) // 6)
        patch = patch.resize((pw, ph), Image.Resampling.BILINEAR).resize(
            (box[2] - box[0], box[3] - box[1]), Image.Resampling.BILINEAR
        )
        patch = patch.filter(ImageFilter.GaussianBlur(radius=6.0))
        img.paste(patch, box)

    # Apply bright white specular camera glare over glare target (no dark halo, full occlusion)
    for box in glare_boxes:
        overlay = Image.new("RGBA", img.size, (255, 255, 252, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.ellipse(
            (box[0] - 24, box[1] - 16, box[2] + 24, box[3] + 16),
            fill=(255, 255, 252, 255),
        )
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=7.0))
        # Paint a pure opaque core so underlying digits are 100% washed out
        core_draw = ImageDraw.Draw(overlay)
        core_draw.ellipse(
            (box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4),
            fill=(255, 255, 254, 255),
        )
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    # Apply physical right-edge cropping when specified (before camera rotation)
    if case.crop_right_ratio > 0:
        keep_w = int(width * (1.0 - case.crop_right_ratio))
        img = img.crop((0, 0, keep_w, height))

    return _apply_camera_augmentation(img, rng)


def generate_seed_baseline(
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Generate and validate all 20 seed baseline cases on disk."""
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cases = build_seed_cases()
    jsonl_path = out_dir / "eval.jsonl"
    category_counts: dict[str, int] = {}

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for case in cases:
            schema_errors = validate_record_schema(case.reference)
            if schema_errors:
                raise ValueError(f"Schema errors in {case.case_id}: {schema_errors}")

            # Include rendered document header/subtitle in verified source_text for image-vs-text parity
            header_prefix = f"{case.header_title}\n{case.header_subtitle}"
            full_source_text = (
                case.source_text
                if case.source_text.startswith(case.header_title)
                else f"{header_prefix}\n\n{case.source_text}"
            )

            self_check = score_prediction(
                case.reference, case.reference, source_text=full_source_text
            )
            if self_check.reward != 1.0:
                raise ValueError(
                    f"Self-check failed for {case.case_id}: reward={self_check.reward}, "
                    f"components={self_check.components}, counts={self_check.counts}"
                )

            img = render_seed_case_image(case, rng)
            img_rel = f"images/{case.case_id}.png"
            img_abs = out_dir / img_rel
            img.save(img_abs, format="PNG")

            row = {
                "case_id": case.case_id,
                "category": case.category,
                "image_path": img_rel,
                "source_text": full_source_text,
                "reference": case.reference,
                "metadata": {
                    "split": "seed_baseline_20",
                    "template": case.template,
                    "is_real_photo": False,
                    "has_blur_or_crop": bool(
                        case.blur_phrases or case.crop_right_ratio > 0 or case.glare_phrase
                    ),
                    "image_width": img.width,
                    "image_height": img.height,
                    "notes": case.notes,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            category_counts[case.category] = category_counts.get(case.category, 0) + 1

    manifest = {
        "dataset": "seed_baseline_20",
        "num_cases": len(cases),
        "seed": seed,
        "jsonl_path": "eval.jsonl",
        "category_counts": dict(sorted(category_counts.items())),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 20-case US medical seed baseline dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    manifest = generate_seed_baseline(out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
