"""Fetch and cache US geriatric medication reference data from OpenFDA & NIH RxNorm.

Queries public OpenFDA Drug Label API (`https://api.fda.gov/drug/label.json`) and
NIH RxNorm API (`https://rxnav.nlm.nih.gov/REST/rxcui.json`) with polite retries and
rate-limit handling, combining live regulatory label snippets (boxed warnings,
geriatric use, dosage & administration, drug interactions) with curated clinical
normalization metadata (brand/generic aliases, common geriatric strengths, drug class,
duplicate-class & interaction pairs) for ~52 common US geriatric medications.

Output (gitignored): `data/raw/openfda/geriatric_drugs.json`
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "raw" / "openfda" / "geriatric_drugs.json"

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
RXNORM_RXCUI_URL = "https://rxnav.nlm.nih.gov/REST/rxcui.json"

# ~52 high-prevalence US geriatric medications spanning cardiovascular, diabetes,
# anticoagulation, respiratory, thyroid, GI, pain, neuro/psych, renal, and Beers criteria.
GERIATRIC_DRUG_SEEDS: list[dict[str, Any]] = [
    {
        "generic_name": "lisinopril",
        "brands": ["Prinivil", "Zestril"],
        "drug_class": "ace_inhibitor",
        "standard_strengths": ["5 mg", "10 mg", "20 mg", "40 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Monitor blood pressure and potassium; report dry cough or lip swelling."],
        "beers_flag": False,
    },
    {
        "generic_name": "enalapril maleate",
        "brands": ["Vasotec"],
        "drug_class": "ace_inhibitor",
        "standard_strengths": ["2.5 mg", "5 mg", "10 mg", "20 mg"],
        "default_sig": "1 tab PO BID",
        "with_food": None,
        "warnings": ["Monitor blood pressure and kidney function; avoid combining with ARBs."],
        "beers_flag": False,
    },
    {
        "generic_name": "losartan potassium",
        "brands": ["Cozaar"],
        "drug_class": "arb",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Check blood pressure regularly; stand up slowly if dizzy."],
        "beers_flag": False,
    },
    {
        "generic_name": "valsartan",
        "brands": ["Diovan"],
        "drug_class": "arb",
        "standard_strengths": ["40 mg", "80 mg", "160 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Monitor potassium and blood pressure; avoid potassium substitutes unless advised."],
        "beers_flag": False,
    },
    {
        "generic_name": "amlodipine besylate",
        "brands": ["Norvasc"],
        "drug_class": "ccb",
        "standard_strengths": ["2.5 mg", "5 mg", "10 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["May cause mild ankle swelling; rise slowly from sitting."],
        "beers_flag": False,
    },
    {
        "generic_name": "diltiazem hydrochloride",
        "brands": ["Cardizem CD"],
        "drug_class": "ccb_nondhp",
        "standard_strengths": ["120 mg", "180 mg", "240 mg"],
        "default_sig": "1 cap PO daily",
        "with_food": None,
        "warnings": ["Monitor heart rate and blood pressure; swallow extended-release capsule whole."],
        "beers_flag": False,
    },
    {
        "generic_name": "metoprolol succinate",
        "brands": ["Toprol-XL"],
        "drug_class": "beta_blocker",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": "with_meal",
        "warnings": ["Do not stop abruptly; monitor heart rate and blood pressure."],
        "beers_flag": False,
    },
    {
        "generic_name": "metoprolol tartrate",
        "brands": ["Lopressor"],
        "drug_class": "beta_blocker",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO BID with meals",
        "with_food": "with_meal",
        "warnings": ["Take with or immediately after meals; do not skip suddenly."],
        "beers_flag": False,
    },
    {
        "generic_name": "carvedilol",
        "brands": ["Coreg"],
        "drug_class": "beta_blocker",
        "standard_strengths": ["3.125 mg", "6.25 mg", "12.5 mg", "25 mg"],
        "default_sig": "1 tab PO BID with food",
        "with_food": "with_meal",
        "warnings": ["Take with food to lower dizziness risk; monitor pulse and blood pressure."],
        "beers_flag": False,
    },
    {
        "generic_name": "atenolol",
        "brands": ["Tenormin"],
        "drug_class": "beta_blocker",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Monitor pulse; kidney dose adjustment may be needed in older adults."],
        "beers_flag": False,
    },
    {
        "generic_name": "hydrochlorothiazide",
        "brands": ["Microzide"],
        "drug_class": "thiazide_diuretic",
        "standard_strengths": ["12.5 mg", "25 mg"],
        "default_sig": "1 tab PO qAM",
        "with_food": None,
        "warnings": ["Take in the morning to avoid nighttime bathroom trips; monitor electrolytes."],
        "beers_flag": False,
    },
    {
        "generic_name": "furosemide",
        "brands": ["Lasix"],
        "drug_class": "loop_diuretic",
        "standard_strengths": ["20 mg", "40 mg", "80 mg"],
        "default_sig": "1 tab PO qAM",
        "with_food": None,
        "warnings": ["Weigh yourself daily; take earlier in the day and monitor potassium."],
        "beers_flag": False,
    },
    {
        "generic_name": "spironolactone",
        "brands": ["Aldactone"],
        "drug_class": "potassium_sparing_diuretic",
        "standard_strengths": ["12.5 mg", "25 mg", "50 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Check blood potassium and kidney labs regularly; avoid high-potassium salt substitutes."],
        "beers_flag": False,
    },
    {
        "generic_name": "atorvastatin calcium",
        "brands": ["Lipitor"],
        "drug_class": "statin",
        "standard_strengths": ["10 mg", "20 mg", "40 mg", "80 mg"],
        "default_sig": "1 tab PO qHS",
        "with_food": None,
        "warnings": ["Report unexplained muscle pain, tenderness, or weakness."],
        "beers_flag": False,
    },
    {
        "generic_name": "rosuvastatin calcium",
        "brands": ["Crestor"],
        "drug_class": "statin",
        "standard_strengths": ["5 mg", "10 mg", "20 mg", "40 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Report unusual muscle aches or dark urine."],
        "beers_flag": False,
    },
    {
        "generic_name": "simvastatin",
        "brands": ["Zocor"],
        "drug_class": "statin",
        "standard_strengths": ["10 mg", "20 mg", "40 mg"],
        "default_sig": "1 tab PO qHS",
        "with_food": None,
        "warnings": ["Take in the evening; avoid grapefruit juice and report muscle pain."],
        "beers_flag": False,
    },
    {
        "generic_name": "pravastatin sodium",
        "brands": ["Pravachol"],
        "drug_class": "statin",
        "standard_strengths": ["10 mg", "20 mg", "40 mg"],
        "default_sig": "1 tab PO qHS",
        "with_food": None,
        "warnings": ["Report unexplained muscle aches or weakness."],
        "beers_flag": False,
    },
    {
        "generic_name": "metformin hydrochloride",
        "brands": ["Glucophage", "Glumetza"],
        "drug_class": "biguanide",
        "standard_strengths": ["500 mg", "850 mg", "1000 mg"],
        "default_sig": "1 tab PO BID with meals",
        "with_food": "with_meal",
        "warnings": ["Take with meals to reduce stomach upset; hold before iodinated contrast imaging if instructed."],
        "beers_flag": False,
    },
    {
        "generic_name": "glipizide",
        "brands": ["Glucotrol XL"],
        "drug_class": "sulfonylurea",
        "standard_strengths": ["2.5 mg", "5 mg", "10 mg"],
        "default_sig": "1 tab PO qAM AC",
        "with_food": "before_meal",
        "warnings": ["Take before breakfast; watch for low blood sugar (shakiness, sweating)."],
        "beers_flag": False,
    },
    {
        "generic_name": "empagliflozin",
        "brands": ["Jardiance"],
        "drug_class": "sglt2_inhibitor",
        "standard_strengths": ["10 mg", "25 mg"],
        "default_sig": "1 tab PO qAM",
        "with_food": None,
        "warnings": ["Stay well hydrated; hold 3 days before scheduled surgery per clinician guidance."],
        "beers_flag": False,
    },
    {
        "generic_name": "sitagliptin phosphate",
        "brands": ["Januvia"],
        "drug_class": "dpp4_inhibitor",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Report severe abdominal pain; kidney dose adjustment may apply."],
        "beers_flag": False,
    },
    {
        "generic_name": "insulin glargine",
        "brands": ["Lantus", "Basaglar"],
        "drug_class": "basal_insulin",
        "standard_strengths": ["10 units", "14 units", "18 units", "22 units", "26 units"],
        "default_sig": "Inject subcutaneously once daily at bedtime",
        "with_food": None,
        "warnings": ["Never guess insulin units; rotate injection sites and monitor blood glucose."],
        "beers_flag": False,
    },
    {
        "generic_name": "insulin lispro",
        "brands": ["Humalog"],
        "drug_class": "bolus_insulin",
        "standard_strengths": ["4 units", "6 units", "8 units"],
        "default_sig": "Inject subcutaneously TID AC",
        "with_food": "before_meal",
        "warnings": ["Take within 15 minutes before meals; monitor for low blood sugar."],
        "beers_flag": False,
    },
    {
        "generic_name": "warfarin sodium",
        "brands": ["Coumadin", "Jantoven"],
        "drug_class": "anticoagulant_vka",
        "standard_strengths": ["1 mg", "2 mg", "2.5 mg", "3 mg", "5 mg"],
        "default_sig": "1 tab PO every evening",
        "with_food": None,
        "warnings": ["High-alert blood thinner; never guess dose and keep INR lab checks current."],
        "beers_flag": False,
    },
    {
        "generic_name": "apixaban",
        "brands": ["Eliquis"],
        "drug_class": "anticoagulant_doac",
        "standard_strengths": ["2.5 mg", "5 mg"],
        "default_sig": "1 tab PO BID",
        "with_food": None,
        "warnings": ["Blood thinner; watch for unusual bruising or bleeding; follow pre-procedure hold instructions."],
        "beers_flag": False,
    },
    {
        "generic_name": "rivaroxaban",
        "brands": ["Xarelto"],
        "drug_class": "anticoagulant_doac",
        "standard_strengths": ["10 mg", "15 mg", "20 mg"],
        "default_sig": "1 tab PO daily with evening meal",
        "with_food": "with_meal",
        "warnings": ["Take 15 mg or 20 mg doses with food; watch for signs of bleeding."],
        "beers_flag": False,
    },
    {
        "generic_name": "clopidogrel bisulfate",
        "brands": ["Plavix"],
        "drug_class": "antiplatelet",
        "standard_strengths": ["75 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Do not stop without cardiologist approval; avoid omeprazole interaction unless cleared."],
        "beers_flag": False,
    },
    {
        "generic_name": "aspirin",
        "brands": ["Bayer Low Dose", "Ecotrin"],
        "drug_class": "antiplatelet_nsaid",
        "standard_strengths": ["81 mg", "325 mg"],
        "default_sig": "1 tab PO daily with food",
        "with_food": "with_meal",
        "warnings": ["Watch for stomach irritation or dark stools; avoid duplicate blood thinners without review."],
        "beers_flag": False,
    },
    {
        "generic_name": "levothyroxine sodium",
        "brands": ["Synthroid", "Levoxyl"],
        "drug_class": "thyroid_hormone",
        "standard_strengths": ["25 mcg", "50 mcg", "75 mcg", "88 mcg", "100 mcg", "125 mcg"],
        "default_sig": "1 tab PO qAM on an empty stomach",
        "with_food": "empty_stomach",
        "warnings": ["Take 30 to 60 minutes before breakfast; separate from calcium or iron by 4 hours."],
        "beers_flag": False,
    },
    {
        "generic_name": "omeprazole",
        "brands": ["Prilosec"],
        "drug_class": "ppi",
        "standard_strengths": ["20 mg", "40 mg"],
        "default_sig": "1 cap PO qAM AC",
        "with_food": "before_meal",
        "warnings": ["Take before breakfast; discuss long-term use (>8 weeks) with clinician."],
        "beers_flag": True,
    },
    {
        "generic_name": "pantoprazole sodium",
        "brands": ["Protonix"],
        "drug_class": "ppi",
        "standard_strengths": ["20 mg", "40 mg"],
        "default_sig": "1 tab PO qAM AC",
        "with_food": "before_meal",
        "warnings": ["Swallow delayed-release tablet whole before morning meal."],
        "beers_flag": True,
    },
    {
        "generic_name": "famotidine",
        "brands": ["Pepcid"],
        "drug_class": "h2_blocker",
        "standard_strengths": ["20 mg", "40 mg"],
        "default_sig": "1 tab PO qHS",
        "with_food": None,
        "warnings": ["Kidney dose adjustment may be needed in older adults."],
        "beers_flag": False,
    },
    {
        "generic_name": "digoxin",
        "brands": ["Lanoxin"],
        "drug_class": "cardiac_glycoside",
        "standard_strengths": ["0.125 mg", "0.25 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Narrow therapeutic range; check pulse and report nausea or visual halos."],
        "beers_flag": True,
    },
    {
        "generic_name": "amiodarone hydrochloride",
        "brands": ["Pacerone"],
        "drug_class": "antiarrhythmic",
        "standard_strengths": ["100 mg", "200 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Monitor thyroid, liver, and lung function; interacts with warfarin and statins."],
        "beers_flag": True,
    },
    {
        "generic_name": "isosorbide mononitrate",
        "brands": ["Imdur"],
        "drug_class": "nitrate",
        "standard_strengths": ["30 mg", "60 mg"],
        "default_sig": "1 tab PO qAM",
        "with_food": None,
        "warnings": ["May cause headache or lightheadedness; avoid PDE5 inhibitors."],
        "beers_flag": False,
    },
    {
        "generic_name": "nitroglycerin",
        "brands": ["Nitrostat", "Nitrolingual"],
        "drug_class": "nitrate_prn",
        "standard_strengths": ["0.4 mg"],
        "default_sig": "1 tab SL q5min PRN chest pain",
        "with_food": None,
        "warnings": ["Sit down before using; call 911 if chest pain persists after 1 dose."],
        "beers_flag": False,
    },
    {
        "generic_name": "albuterol sulfate",
        "brands": ["ProAir HFA", "Ventolin HFA"],
        "drug_class": "saba_inhaler",
        "standard_strengths": ["90 mcg"],
        "default_sig": "1-2 puffs INH q4-6h PRN shortness of breath",
        "with_food": None,
        "warnings": ["Rescue inhaler only; seek care if needed more often than prescribed."],
        "beers_flag": False,
    },
    {
        "generic_name": "tiotropium bromide",
        "brands": ["Spiriva HandiHaler"],
        "drug_class": "lama_inhaler",
        "standard_strengths": ["18 mcg"],
        "default_sig": "Inhale contents of 1 capsule daily",
        "with_food": None,
        "warnings": ["Do NOT swallow capsule; use with HandiHaler device only."],
        "beers_flag": False,
    },
    {
        "generic_name": "fluticasone propionate",
        "brands": ["Flovent HFA"],
        "drug_class": "ics_inhaler",
        "standard_strengths": ["110 mcg", "220 mcg"],
        "default_sig": "1 puff INH BID",
        "with_food": None,
        "warnings": ["Rinse mouth and spit after each inhalation to prevent thrush."],
        "beers_flag": False,
    },
    {
        "generic_name": "gabapentin",
        "brands": ["Neurontin"],
        "drug_class": "gabapentinoid",
        "standard_strengths": ["100 mg", "300 mg", "600 mg"],
        "default_sig": "1 cap PO TID",
        "with_food": None,
        "warnings": ["May cause drowsiness or dizziness; fall precaution in older adults."],
        "beers_flag": False,
    },
    {
        "generic_name": "donepezil hydrochloride",
        "brands": ["Aricept"],
        "drug_class": "cholinesterase_inhibitor",
        "standard_strengths": ["5 mg", "10 mg"],
        "default_sig": "1 tab PO qHS",
        "with_food": None,
        "warnings": ["Take at bedtime; may cause vivid dreams or mild stomach upset."],
        "beers_flag": False,
    },
    {
        "generic_name": "memantine hydrochloride",
        "brands": ["Namenda"],
        "drug_class": "nmda_antagonist",
        "standard_strengths": ["5 mg", "10 mg"],
        "default_sig": "1 tab PO BID",
        "with_food": None,
        "warnings": ["Report dizziness or confusion; kidney dose adjustment may apply."],
        "beers_flag": False,
    },
    {
        "generic_name": "sertraline hydrochloride",
        "brands": ["Zoloft"],
        "drug_class": "ssri",
        "standard_strengths": ["25 mg", "50 mg", "100 mg"],
        "default_sig": "1 tab PO daily",
        "with_food": None,
        "warnings": ["Do not stop abruptly; monitor for dizziness or low sodium in older adults."],
        "beers_flag": False,
    },
    {
        "generic_name": "tamsulosin hydrochloride",
        "brands": ["Flomax"],
        "drug_class": "alpha_blocker",
        "standard_strengths": ["0.4 mg"],
        "default_sig": "1 cap PO daily 30 min after dinner",
        "with_food": "after_meal",
        "warnings": ["Stand up slowly to avoid dizziness; swallow capsule whole."],
        "beers_flag": False,
    },
    {
        "generic_name": "alendronate sodium",
        "brands": ["Fosamax"],
        "drug_class": "bisphosphonate",
        "standard_strengths": ["10 mg", "70 mg"],
        "default_sig": "1 tab PO qAM on an empty stomach with plain water",
        "with_food": "empty_stomach",
        "warnings": ["Stay upright for at least 30 minutes after taking with full glass of water."],
        "beers_flag": False,
    },
    {
        "generic_name": "allopurinol",
        "brands": ["Zyloprim"],
        "drug_class": "xanthine_oxidase_inhibitor",
        "standard_strengths": ["100 mg", "300 mg"],
        "default_sig": "1 tab PO daily after meal",
        "with_food": "after_meal",
        "warnings": ["Drink plenty of fluids; stop and call doctor immediately if skin rash appears."],
        "beers_flag": False,
    },
    {
        "generic_name": "acetaminophen",
        "brands": ["Tylenol"],
        "drug_class": "analgesic",
        "standard_strengths": ["325 mg", "500 mg", "650 mg"],
        "default_sig": "1 tab PO q6h PRN mild pain",
        "with_food": None,
        "warnings": ["Do not exceed 3,000 mg total acetaminophen per day from all products."],
        "beers_flag": False,
    },
    {
        "generic_name": "ibuprofen",
        "brands": ["Advil", "Motrin"],
        "drug_class": "nsaid",
        "standard_strengths": ["200 mg", "400 mg", "600 mg"],
        "default_sig": "1 tab PO q8h PRN pain with food",
        "with_food": "with_meal",
        "warnings": ["Beers Criteria caution in older adults: GI bleeding, kidney injury, and blood-thinner interaction risk."],
        "beers_flag": True,
    },
    {
        "generic_name": "naproxen",
        "brands": ["Aleve", "Naprosyn"],
        "drug_class": "nsaid",
        "standard_strengths": ["220 mg", "250 mg", "500 mg"],
        "default_sig": "1 tab PO BID PRN pain with food",
        "with_food": "with_meal",
        "warnings": ["Beers Criteria caution: avoid chronic use in older adults, especially with anticoagulants or CKD."],
        "beers_flag": True,
    },
    {
        "generic_name": "ondansetron",
        "brands": ["Zofran"],
        "drug_class": "antiemetic",
        "standard_strengths": ["4 mg", "8 mg"],
        "default_sig": "1 tab PO q8h PRN nausea",
        "with_food": None,
        "warnings": ["As-needed nausea medicine; may cause mild constipation or headache."],
        "beers_flag": False,
    },
    {
        "generic_name": "diphenhydramine hydrochloride",
        "brands": ["Benadryl"],
        "drug_class": "first_gen_antihistamine",
        "standard_strengths": ["25 mg", "50 mg"],
        "default_sig": "1 cap PO qHS PRN",
        "with_food": None,
        "warnings": ["Beers Criteria strongly avoid in adults 65+: confusion, sedation, falls, and urinary retention."],
        "beers_flag": True,
    },
    {
        "generic_name": "zolpidem tartrate",
        "brands": ["Ambien"],
        "drug_class": "sedative_hypnotic",
        "standard_strengths": ["5 mg", "10 mg"],
        "default_sig": "1 tab PO qHS PRN insomnia",
        "with_food": None,
        "warnings": ["Beers Criteria avoid in adults 65+: high fall, fracture, and delirium risk."],
        "beers_flag": True,
    },
    {
        "generic_name": "potassium chloride",
        "brands": ["Klor-Con"],
        "drug_class": "electrolyte",
        "standard_strengths": ["10 mEq", "20 mEq"],
        "default_sig": "1 tab PO daily with food",
        "with_food": "with_meal",
        "warnings": ["Take with food and a full glass of water; monitor blood potassium."],
        "beers_flag": False,
    },
    {
        "generic_name": "cholecalciferol",
        "brands": ["Vitamin D3"],
        "drug_class": "vitamin",
        "standard_strengths": ["1000 IU", "2000 IU"],
        "default_sig": "1 cap PO daily with meal",
        "with_food": "with_meal",
        "warnings": ["Take with a meal for best absorption."],
        "beers_flag": False,
    },
]

# High-value geriatric duplicate drug-class & drug-drug interaction pairs for safety slice & warnings
SAFETY_INTERACTION_PAIRS: list[dict[str, Any]] = [
    {
        "drugs": ["lisinopril", "losartan potassium"],
        "code": "duplicate_drug_class",
        "severity": "critical",
        "message": "Dual RAAS blockade (ACE inhibitor + ARB: lisinopril and losartan) increases risk of low blood pressure, high potassium, and kidney injury.",
    },
    {
        "drugs": ["enalapril maleate", "valsartan"],
        "code": "duplicate_drug_class",
        "severity": "critical",
        "message": "Duplicate blood-pressure class (ACE inhibitor + ARB: enalapril and valsartan) requires clinician verification.",
    },
    {
        "drugs": ["warfarin sodium", "apixaban"],
        "code": "duplicate_drug_class",
        "severity": "critical",
        "message": "Duplicate anticoagulants (warfarin + apixaban) create severe bleeding risk. Do not take both until confirmed by clinician.",
    },
    {
        "drugs": ["apixaban", "rivaroxaban"],
        "code": "duplicate_drug_class",
        "severity": "critical",
        "message": "Duplicate DOAC blood thinners (apixaban + rivaroxaban) carry major bleeding risk. Pharmacist verification required.",
    },
    {
        "drugs": ["metoprolol succinate", "carvedilol"],
        "code": "duplicate_drug_class",
        "severity": "warning",
        "message": "Duplicate beta-blockers (metoprolol + carvedilol) may cause dangerously slow heart rate or low blood pressure.",
    },
    {
        "drugs": ["atorvastatin calcium", "rosuvastatin calcium"],
        "code": "duplicate_drug_class",
        "severity": "warning",
        "message": "Duplicate statins (atorvastatin + rosuvastatin) increase risk of muscle injury.",
    },
    {
        "drugs": ["omeprazole", "pantoprazole sodium"],
        "code": "duplicate_drug_class",
        "severity": "warning",
        "message": "Duplicate proton pump inhibitors (omeprazole + pantoprazole) listed together; confirm which one to take.",
    },
    {
        "drugs": ["warfarin sodium", "ibuprofen"],
        "code": "interaction_warning",
        "severity": "critical",
        "message": "Major bleeding interaction: combining ibuprofen (NSAID) with warfarin significantly increases GI and internal bleeding risk.",
    },
    {
        "drugs": ["apixaban", "naproxen"],
        "code": "interaction_warning",
        "severity": "critical",
        "message": "Major bleeding interaction: combining naproxen (NSAID) with apixaban increases bleeding risk in older adults.",
    },
    {
        "drugs": ["clopidogrel bisulfate", "omeprazole"],
        "code": "interaction_warning",
        "severity": "warning",
        "message": "Drug interaction: omeprazole can reduce clopidogrel activation; confirm with prescriber or pharmacist.",
    },
    {
        "drugs": ["lisinopril", "spironolactone"],
        "code": "interaction_warning",
        "severity": "warning",
        "message": "Hyperkalemia risk: combining lisinopril with spironolactone can raise blood potassium; lab monitoring needed.",
    },
    {
        "drugs": ["warfarin sodium", "amiodarone hydrochloride"],
        "code": "interaction_warning",
        "severity": "critical",
        "message": "Major interaction: amiodarone increases warfarin blood-thinning effect and INR; close dose review needed.",
    },
    {
        "drugs": ["digoxin", "amiodarone hydrochloride"],
        "code": "interaction_warning",
        "severity": "critical",
        "message": "Major interaction: amiodarone raises digoxin levels and toxicity risk; verify reduced digoxin dose.",
    },
    {
        "drugs": ["gabapentin", "zolpidem tartrate"],
        "code": "interaction_warning",
        "severity": "warning",
        "message": "CNS depression & fall risk: combining gabapentin with zolpidem increases sedation and fall risk in older adults.",
    },
]


def _clean_snippet(raw_list: Any, max_chars: int = 280) -> str | None:
    if not isinstance(raw_list, list) or not raw_list:
        return None
    text = " ".join(str(x) for x in raw_list if isinstance(x, str))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{cut}..."


def _http_get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    *,
    retries: int = 3,
    backoff_s: float = 0.6,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code in {429, 500, 502, 503, 504}:
                time.sleep(backoff_s * (attempt + 1))
                continue
            return None
        except (httpx.HTTPError, ValueError):
            time.sleep(backoff_s * (attempt + 1))
    return None


def query_openfda_label(client: httpx.Client, generic_name: str, brands: list[str]) -> dict[str, Any]:
    """Query OpenFDA Drug Label API for a medication, trying generic then brand name."""
    base_generic = generic_name.split()[0]
    queries = [
        f'openfda.generic_name:"{generic_name}"',
        f'openfda.generic_name:"{base_generic}"',
    ]
    for b in brands[:1]:
        queries.append(f'openfda.brand_name:"{b}"')

    for q in queries:
        data = _http_get_json(client, OPENFDA_LABEL_URL, {"search": q, "limit": 1})
        if data and isinstance(data.get("results"), list) and data["results"]:
            row = data["results"][0]
            openfda = row.get("openfda") if isinstance(row.get("openfda"), dict) else {}
            return {
                "openfda_matched": True,
                "openfda_brand_names": list(dict.fromkeys(openfda.get("brand_name") or []))[:5],
                "openfda_generic_names": list(dict.fromkeys(openfda.get("generic_name") or []))[:3],
                "openfda_rxcui": list(dict.fromkeys(openfda.get("rxcui") or []))[:5],
                "openfda_pharm_class": list(dict.fromkeys(openfda.get("pharm_class_epc") or []))[:3],
                "openfda_route": list(dict.fromkeys(openfda.get("route") or []))[:2],
                "boxed_warning": _clean_snippet(row.get("boxed_warning")),
                "geriatric_use": _clean_snippet(row.get("geriatric_use")),
                "dosage_and_administration": _clean_snippet(row.get("dosage_and_administration")),
                "drug_interactions": _clean_snippet(row.get("drug_interactions")),
            }
    return {
        "openfda_matched": False,
        "openfda_brand_names": [],
        "openfda_generic_names": [],
        "openfda_rxcui": [],
        "openfda_pharm_class": [],
        "openfda_route": [],
        "boxed_warning": None,
        "geriatric_use": None,
        "dosage_and_administration": None,
        "drug_interactions": None,
    }


def query_rxnorm_rxcui(client: httpx.Client, generic_name: str) -> str | None:
    """Query NIH RxNorm API for the canonical RxCUI of a generic drug name."""
    for candidate in (generic_name, generic_name.split()[0]):
        data = _http_get_json(client, RXNORM_RXCUI_URL, {"name": candidate, "search": 1})
        if not data:
            continue
        id_group = data.get("idGroup") if isinstance(data.get("idGroup"), dict) else {}
        rx_ids = id_group.get("rxnormId")
        if isinstance(rx_ids, list) and rx_ids:
            return str(rx_ids[0])
    return None


def fetch_geriatric_drug_catalog(
    out_path: Path = DEFAULT_OUT_PATH,
    *,
    offline: bool = False,
    limit: int = 0,
    request_delay_s: float = 0.08,
) -> dict[str, Any]:
    """Fetch OpenFDA/RxNorm metadata for common US geriatric medications and write JSON cache."""
    seeds = GERIATRIC_DRUG_SEEDS[:limit] if limit > 0 else list(GERIATRIC_DRUG_SEEDS)
    drugs: list[dict[str, Any]] = []
    openfda_hits = 0
    rxnorm_hits = 0

    with httpx.Client(
        timeout=httpx.Timeout(12.0, connect=6.0),
        headers={"User-Agent": "ElderlyMedicalAgent-HaloCompetition/0.1"},
    ) as client:
        for idx, seed in enumerate(seeds, start=1):
            entry = dict(seed)
            if offline:
                fda_info = {
                    "openfda_matched": False,
                    "openfda_brand_names": [],
                    "openfda_generic_names": [],
                    "openfda_rxcui": [],
                    "openfda_pharm_class": [],
                    "openfda_route": [],
                    "boxed_warning": None,
                    "geriatric_use": None,
                    "dosage_and_administration": None,
                    "drug_interactions": None,
                }
                rxcui = None
            else:
                fda_info = query_openfda_label(client, seed["generic_name"], seed["brands"])
                if fda_info["openfda_matched"]:
                    openfda_hits += 1
                rxcui = query_rxnorm_rxcui(client, seed["generic_name"])
                if rxcui:
                    rxnorm_hits += 1
                elif fda_info["openfda_rxcui"]:
                    rxcui = fda_info["openfda_rxcui"][0]
                    rxnorm_hits += 1
                if request_delay_s > 0:
                    time.sleep(request_delay_s)

            entry["rxcui"] = rxcui
            entry["openfda"] = fda_info
            # Normalized lookup aliases (lowercase generic, base token, brand names)
            aliases = {
                seed["generic_name"].lower(),
                seed["generic_name"].split()[0].lower(),
            }
            for b in seed["brands"]:
                aliases.add(b.lower())
            for b in fda_info["openfda_brand_names"][:3]:
                if isinstance(b, str) and len(b) <= 32:
                    aliases.add(b.lower())
            entry["aliases"] = sorted(aliases)
            drugs.append(entry)
            if idx % 15 == 0 or idx == len(seeds):
                print(
                    f"[fetch_openfda] {idx}/{len(seeds)} processed "
                    f"(openfda_hits={openfda_hits}, rxnorm_hits={rxnorm_hits})",
                    flush=True,
                )

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "sources": {
            "openfda_label_api": OPENFDA_LABEL_URL,
            "nih_rxnorm_api": RXNORM_RXCUI_URL,
        },
        "stats": {
            "total_drugs": len(drugs),
            "openfda_matched": openfda_hits,
            "rxnorm_matched": rxnorm_hits,
            "interaction_pairs": len(SAFETY_INTERACTION_PAIRS),
        },
        "drugs": drugs,
        "interaction_pairs": SAFETY_INTERACTION_PAIRS,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_geriatric_drug_catalog(path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    """Load cached OpenFDA geriatric drug catalog (falling back to offline build if absent)."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return fetch_geriatric_drug_catalog(out_path=path, offline=True)


def build_drug_lookup(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a lowercase alias -> drug entry lookup table from the catalog."""
    lookup: dict[str, dict[str, Any]] = {}
    for drug in catalog.get("drugs", []):
        for alias in drug.get("aliases", []):
            key = alias.strip().lower()
            if key and key not in lookup:
                lookup[key] = drug
        gen = str(drug.get("generic_name", "")).strip().lower()
        if gen:
            lookup[gen] = drug
            lookup[gen.split()[0]] = drug
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OpenFDA/RxNorm geriatric drug reference cache.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--offline", action="store_true", help="Skip network calls and write curated schema cache.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of drugs to query.")
    args = parser.parse_args()

    payload = fetch_geriatric_drug_catalog(out_path=args.out, offline=args.offline, limit=args.limit)
    print(json.dumps(payload["stats"], indent=2))


if __name__ == "__main__":
    main()
