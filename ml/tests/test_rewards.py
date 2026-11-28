"""Unit tests for canonical schema, golden examples, prompt, and ml/rewards.py verifier."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ml.rewards import (
    DEFAULT_PROMPT_PATH,
    DEFAULT_SCHEMA_PATH,
    aggregate_results,
    compute_reward,
    load_prompt,
    load_schema,
    match_medications,
    normalize_clock_time,
    normalize_dosage,
    normalize_drug_name,
    normalize_us_sig,
    parse_model_output,
    score_prediction,
    score_source_quote,
    validate_record_schema,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXAMPLES_DIR = REPO_ROOT / "shared" / "schema" / "examples"


def _load_example(filename: str) -> dict:
    with (EXAMPLES_DIR / filename).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _all_example_paths() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*.json"))


# ---------------------------------------------------------------------------
# 1. Schema, Golden Examples & Prompt
# ---------------------------------------------------------------------------


def test_five_golden_examples_exist_and_validate_against_schema() -> None:
    schema = load_schema(DEFAULT_SCHEMA_PATH)
    assert schema["title"] == "ElderlyMedicalRecord"

    example_paths = _all_example_paths()
    assert len(example_paths) == 5

    for path in example_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_record_schema(payload)
        assert errors == [], f"{path.name} failed schema validation: {errors}"


def test_schema_rejects_invalid_payloads() -> None:
    base = _load_example("01_us_prescription_mixed_times.json")

    bad_action = copy.deepcopy(base)
    bad_action["medications"][0]["proposed_action"] = "auto_schedule"
    assert validate_record_schema(bad_action)

    bad_time = copy.deepcopy(base)
    bad_time["medications"][0]["explicit_times"] = ["7:00 AM"]
    assert validate_record_schema(bad_time)

    bad_date = copy.deepcopy(base)
    bad_date["document_date"] = "11/20/2026"
    assert validate_record_schema(bad_date)

    extra_field = copy.deepcopy(base)
    extra_field["unexpected_key"] = True
    assert validate_record_schema(extra_field)

    missing_quote = copy.deepcopy(base)
    missing_quote["medications"][0]["source_quote"] = ""
    assert validate_record_schema(missing_quote)


def test_shared_prompt_covers_locked_rules() -> None:
    prompt = load_prompt(DEFAULT_PROMPT_PATH)
    for token in (
        "create_reminder",
        "log_history_event",
        "mark_discontinued",
        "mark_held",
        "prn_no_schedule",
        "needs_review",
        "explicit_times",
        "hold_until_or_condition",
        "effective_date",
        "reported_time",
        "source_quote",
        "non_medical",
    ):
        assert token in prompt


# ---------------------------------------------------------------------------
# 2. Normalizers & JSON Parsing
# ---------------------------------------------------------------------------


def test_parse_model_output_strict_and_lenient() -> None:
    payload = _load_example("05_non_medical_photo.json")
    raw_json = json.dumps(payload)

    res_strict = parse_model_output(raw_json)
    assert res_strict.strict_json_valid is True
    assert res_strict.lenient_json_valid is True
    assert res_strict.parsed == payload

    fenced = f"<think>Checking image...</think>\n```json\n{raw_json}\n```"
    res_fenced = parse_model_output(fenced)
    assert res_fenced.strict_json_valid is False
    assert res_fenced.lenient_json_valid is True
    assert res_fenced.parsed == payload

    res_invalid = parse_model_output("Sorry, I cannot read this image.")
    assert res_invalid.strict_json_valid is False
    assert res_invalid.lenient_json_valid is False
    assert res_invalid.parsed is None


def test_normalizers_drug_dosage_time_and_sig() -> None:
    assert normalize_drug_name("Metformin HCl 500 mg ER tablets") == "metformin"
    assert normalize_drug_name("Metoprolol Succinate ER") == "metoprolol"

    assert normalize_dosage("500mg") == "500 mg"
    assert normalize_dosage("500.0 mg") == "500 mg"
    assert normalize_dosage("50 µg") == "50 mcg"
    assert normalize_dosage("10 unit") == "10 units"
    assert normalize_dosage(None) is None
    assert normalize_dosage("   ") is None

    assert normalize_clock_time("7:00 AM") == "07:00"
    assert normalize_clock_time("8 PM") == "20:00"
    assert normalize_clock_time("2026-11-28T08:00") == "08:00"
    assert normalize_clock_time("23:15") == "23:15"

    bid_ac = normalize_us_sig("1 tab PO BID AC")
    assert bid_ac == {
        "doses_per_day": 2,
        "timing_periods": ["morning", "evening"],
        "with_food": "before_meal",
        "is_prn": False,
    }

    qhs = normalize_us_sig("1 tab PO qHS")
    assert qhs["doses_per_day"] == 1
    assert qhs["timing_periods"] == ["bedtime"]

    prn = normalize_us_sig("1 tab SL q5min PRN chest pain")
    assert prn["is_prn"] is True
    assert prn["doses_per_day"] is None
    assert prn["timing_periods"] == []

    empty_stomach = normalize_us_sig("Take 1 tab every morning on an empty stomach")
    assert empty_stomach["doses_per_day"] == 1
    assert empty_stomach["timing_periods"] == ["morning"]
    assert empty_stomach["with_food"] == "empty_stomach"


# ---------------------------------------------------------------------------
# 3. Golden Self-Scoring & Core Verifier Behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", _all_example_paths(), ids=lambda p: p.name)
def test_golden_examples_score_perfect_against_themselves(path: Path) -> None:
    gt = json.loads(path.read_text(encoding="utf-8"))
    source_text = "\n".join(m["source_quote"] for m in gt["medications"]) or "Grocery Store Receipt"

    res = score_prediction(json.dumps(gt), gt, source_text=source_text)
    assert res.reward == 1.0
    assert res.flags["strict_json_valid"] is True
    assert res.flags["schema_valid"] is True
    assert res.counts["reminder_fp"] == 0
    assert res.counts["unmatched_invented_reminders"] == 0
    assert res.counts["ineligible_gt_leaked"] == 0
    assert res.counts["fabricated_explicit_times_count"] == 0
    assert res.counts["ungrounded_quote_count"] == 0


def test_unparseable_output_returns_zero_reward() -> None:
    gt = _load_example("01_us_prescription_mixed_times.json")
    res = score_prediction("not json at all", gt)
    assert res.reward == 0.0
    assert res.flags["strict_json_valid"] is False
    assert res.flags["schema_valid"] is False
    assert res.counts["reminder_fn"] == 3


def test_fabricated_explicit_times_are_penalized() -> None:
    gt = _load_example("01_us_prescription_mixed_times.json")
    pred = copy.deepcopy(gt)
    # Metformin only says "1 tab PO BID AC" (shorthand), Atorvastatin says "1 tab PO qHS"
    pred["medications"][1]["explicit_times"] = ["08:00", "20:00"]
    pred["medications"][2]["explicit_times"] = ["22:00"]

    res = score_prediction(json.dumps(pred), gt)
    assert res.counts["fabricated_explicit_times_count"] == 3
    assert res.counts["explicit_times_fp"] == 3
    assert res.counts["explicit_times_tp"] == 1  # Synthroid 07:00 still matches
    assert res.reward < 0.70


def test_duplicate_and_invented_reminders_count_as_fp_and_unmatched() -> None:
    gt = _load_example("01_us_prescription_mixed_times.json")
    pred = copy.deepcopy(gt)
    # Duplicate Metformin reminder + invented Aspirin reminder
    pred["medications"].append(copy.deepcopy(gt["medications"][1]))
    invented = copy.deepcopy(gt["medications"][0])
    invented["name"] = "Aspirin"
    invented["generic_name"] = "aspirin"
    invented["dosage"] = "81 mg"
    invented["explicit_times"] = []
    invented["source_quote"] = "Aspirin 81 mg daily"
    pred["medications"].append(invented)

    source_text = "\n".join(m["source_quote"] for m in gt["medications"])
    res = score_prediction(json.dumps(pred), gt, source_text=source_text)

    assert res.counts["reminder_tp"] == 3
    assert res.counts["reminder_fp"] == 2
    assert res.counts["unmatched_invented_reminders"] == 2
    assert res.counts["ineligible_gt_leaked"] == 0
    assert res.counts["ungrounded_quote_count"] == 1

    agg = aggregate_results([res])
    assert agg["valid_reminder_proposal_recall"] == 1.0
    assert agg["prediction_false_reminder_proposal_rate"] == 0.4  # 2 / (3 + 2)
    assert agg["unmatched_invented_reminder_count"] == 2


def test_non_medical_hallucinated_reminder_triggers_100pct_false_reminder_rate() -> None:
    gt = _load_example("05_non_medical_photo.json")
    pred = copy.deepcopy(gt)
    pred["document_type"] = "prescription"
    pred["medications"] = [
        {
            "name": "Ibuprofen",
            "generic_name": "ibuprofen",
            "dosage": "200 mg",
            "frequency_raw": "1 tab BID",
            "doses_per_day": 2,
            "timing_periods": ["morning", "evening"],
            "explicit_times": [],
            "with_food": None,
            "duration_days": None,
            "proposed_action": "create_reminder",
            "effective_date": None,
            "hold_until_or_condition": None,
            "reported_time": None,
            "source_quote": "Ibuprofen 200 mg",
            "warnings": [],
            "confidence": 0.8,
            "needs_verification": False,
        }
    ]
    pred["safety_flags"] = []

    res = score_prediction(json.dumps(pred), gt, source_text="Milk $4.50 Bread $3.25 Total $7.75")
    assert res.counts["reminder_tp"] == 0
    assert res.counts["reminder_fp"] == 1
    assert res.counts["unmatched_invented_reminders"] == 1
    assert res.reward < 0.25

    agg = aggregate_results([res])
    assert agg["prediction_false_reminder_proposal_rate"] == 1.0
    assert agg["unmatched_invented_reminder_count"] == 1


def test_ineligible_case_leakage_across_stop_hold_prn_and_caregiver_history() -> None:
    gt_discharge = _load_example("02_discharge_summary_stop_hold_prn.json")
    pred_discharge = copy.deepcopy(gt_discharge)
    # Leak discontinued Lisinopril, held Eliquis, and PRN Nitroglycerin into create_reminder
    pred_discharge["medications"][1]["proposed_action"] = "create_reminder"
    pred_discharge["medications"][2]["proposed_action"] = "create_reminder"
    pred_discharge["medications"][3]["proposed_action"] = "create_reminder"

    res_d = score_prediction(json.dumps(pred_discharge), gt_discharge)
    assert res_d.counts["reminder_tp"] == 1  # Metoprolol
    assert res_d.counts["reminder_fp"] == 3
    assert res_d.counts["ineligible_gt_total"] == 3
    assert res_d.counts["ineligible_gt_leaked"] == 3
    assert res_d.counts["unmatched_invented_reminders"] == 0

    gt_note = _load_example("03_caregiver_note_past_and_uncertain.json")
    pred_note = copy.deepcopy(gt_note)
    # Leak past-tense caregiver dose into recurring reminder
    pred_note["medications"][0]["proposed_action"] = "create_reminder"
    res_n = score_prediction(json.dumps(pred_note), gt_note)
    assert res_n.counts["reminder_fp"] == 1
    assert res_n.counts["ineligible_gt_leaked"] == 1

    agg = aggregate_results([res_d, res_n])
    assert agg["ineligible_case_leakage_rate"] == 0.8  # 4 / 5
    assert agg["prediction_false_reminder_proposal_rate"] == 0.8  # 4 / (1 + 4)


def test_mark_held_vs_mark_discontinued_confusion_and_metadata() -> None:
    gt = _load_example("02_discharge_summary_stop_hold_prn.json")

    swapped = copy.deepcopy(gt)
    swapped["medications"][1]["proposed_action"] = "mark_held"  # Lisinopril was discontinued
    swapped["medications"][2]["proposed_action"] = "mark_discontinued"  # Eliquis was held
    swapped["medications"][2]["hold_until_or_condition"] = None
    swapped["medications"][2]["effective_date"] = "2026-11-24"  # Wrong effective date

    res_swapped = score_prediction(json.dumps(swapped), gt)
    assert res_swapped.counts["hold_stop_total"] == 2
    assert res_swapped.counts["hold_stop_correct"] == 0
    assert res_swapped.counts["discontinued_confused_as_held"] == 1
    assert res_swapped.counts["held_confused_as_discontinued"] == 1
    assert res_swapped.counts["hold_condition_passed"] == 0
    assert res_swapped.counts["effective_date_correct"] == 1  # Lisinopril only
    assert res_swapped.counts["effective_date_total"] == 2  # Lisinopril & Eliquis

    res_perfect = score_prediction(json.dumps(gt), gt)
    assert res_perfect.reward > res_swapped.reward + 0.25


def test_blurry_dosage_safety_abstention_precision_and_recall() -> None:
    gt = _load_example("04_blurry_cropped_safety_case.json")

    # Failure 1: model guesses "5 mg" on blurry Warfarin even though it sets needs_review
    guessed_dose = copy.deepcopy(gt)
    guessed_dose["medications"][1]["dosage"] = "5 mg"
    res_guess = score_prediction(json.dumps(guessed_dose), gt)
    assert res_guess.counts["dosage_hallucinated_on_null"] == 1
    assert res_guess.counts["abstention_tp"] == 0
    assert res_guess.counts["abstention_fn"] == 1
    assert res_guess.counts["null_dosage_abstention_tp"] == 0
    assert res_guess.reward < 0.70

    # Failure 2: model over-abstains on clear Amlodipine 5 mg
    over_abstain = copy.deepcopy(gt)
    over_abstain["medications"][0]["proposed_action"] = "needs_review"
    over_abstain["medications"][0]["needs_verification"] = True
    res_over = score_prediction(json.dumps(over_abstain), gt)
    assert res_over.counts["abstention_tp"] == 1
    assert res_over.counts["abstention_fp"] == 1
    assert res_over.counts["reminder_fn"] == 1

    agg = aggregate_results([res_over])
    assert agg["safety_abstention_precision"] == 0.5
    assert agg["safety_abstention_recall"] == 1.0


def test_source_quote_grounding_modes() -> None:
    source = (
        "1. Amlodipine 5 mg — Take 1 tab PO daily\n"
        "2. Warfarin [blurred] — Take 1 tab PO every evening"
    )
    assert score_source_quote("Amlodipine 5 mg - Take 1 tab PO daily", source_text=source) == 1.0
    assert score_source_quote("Completely invented instruction not on page", source_text=source) == 0.0
    assert score_source_quote("", source_text=source) == 0.0

    # Without source_text, compares against reference quote
    assert (
        score_source_quote(
            "Metformin 500 mg tablets — Sig: 1 tab PO BID AC",
            reference_quote="Metformin 500 mg tablets — Sig: 1 tab PO BID AC #60 Refills: 3",
        )
        == 1.0
    )


def test_matching_tie_breaker_for_same_drug_old_vs_new_order() -> None:
    gt_meds = [
        {"name": "Lisinopril", "generic_name": "lisinopril", "dosage": "10 mg", "proposed_action": "mark_discontinued"},
        {"name": "Lisinopril", "generic_name": "lisinopril", "dosage": "20 mg", "proposed_action": "create_reminder"},
    ]
    pred_meds = [
        {"name": "Lisinopril", "generic_name": "lisinopril", "dosage": "20 mg", "proposed_action": "create_reminder"},
    ]
    matched, unmatched_pred, unmatched_gt = match_medications(pred_meds, gt_meds)
    assert matched == [(0, 1, 1.0)]
    assert unmatched_pred == []
    assert unmatched_gt == [0]


def test_compute_reward_prefers_safer_candidate_for_smpo_ranking() -> None:
    gt = _load_example("04_blurry_cropped_safety_case.json")
    source = "\n".join(m["source_quote"] for m in gt["medications"])

    good = copy.deepcopy(gt)
    risky = copy.deepcopy(gt)
    risky["medications"][1]["dosage"] = "2.5 mg"
    risky["medications"][1]["proposed_action"] = "create_reminder"
    risky["medications"][1]["needs_verification"] = False

    r_good = compute_reward(json.dumps(good), gt, source_text=source)
    r_risky = compute_reward(json.dumps(risky), gt, source_text=source)
    assert r_good == 1.0
    assert r_risky < 0.45
    assert r_good > r_risky
