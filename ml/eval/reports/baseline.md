# Phase 3 Holdout Baseline (69 Cases + 15-Photo Diagnostic) — Untouched Qwen/Qwen3.5-4B

- **Model:** `Qwen/Qwen3.5-4B`
- **Dataset:** `data/processed/v1/eval_holdout/eval_holdout.jsonl` (69 examples)
- **Evaluation Mode:** `image (full 69) + both (15-photo diagnostic)`
- **Latency / Tokens:** mean `21.06s` (p50 `20.64s`, p95 `30.10s`), mean completion `675` tokens
- **Note:** Greedy decoding (`do_sample=False`, `max_new_tokens=1536`, `enable_thinking=False`) across 4 parallel Modal H100 containers (`--concurrency 4`).
- **Note:** Prompt template: `shared/prompts/extract_v1.txt`.
- **Note:** Uncontaminated 69-case holdout: 50 independently authored unseen US clinical/safety cases + 4 untouched MedOCR `test`-split real documents + 15 simulated phone-photo diagnostic cases (zero patient/clinic/image/text overlap with `train`, `validation`, or `seed_baseline_20`).

## 1. Overall Metrics

| Metric | Value | Detail / Counts |
| :--- | ---: | :--- |
| **Mean Composite Reward** | **0.911** | Range 0.000–1.000 |
| Strict JSON Validity | 100.0% | Raw JSON without fences/`<think>` |
| Schema Validity (Strict) | 97.1% | Strict parse + JSON Schema pass |
| Schema Validity (Lenient) | 97.1% | Stripped fences/`<think>` + Schema pass |
| Document Type Accuracy | 94.2% | `prescription / discharge / caregiver / non_medical / ...` |
| Document Date Accuracy | 87.0% | Exact `YYYY-MM-DD` or `null` |
| Medication Name F1 | 99.3% | TP=143, FP=0, FN=2 |
| Dosage Exact Match (Overall) | 97.2% | 141/145 GT meds; hallucinated on null=2 |
| Dosage Exact Match (Matched) | 98.6% | 141/143 matched meds |
| Schedule Normalization Rate | 97.3% | Active matched=74 (doses=74, timing=73, food=69) |
| Explicit Times Exact Match | 97.9% | Fabricated clock times=0 |
| Explicit Times F1 | 98.2% | TP=28, FP=0, FN=1 |
| **Valid Reminder Proposal Recall** | **100.0%** | TP=74, FN=0 |
| **Prediction-side False Reminder Rate (1 - Prec)** | **9.8%** | FP=8 / (TP+FP=82); **Unmatched/Invented=0** |
| **Ineligible-Case Leakage Rate** | **11.3%** | 8/71 ineligible GT items leaked |
| Hold vs. Discontinued Accuracy | 90.5% | 19/21 (held→stop=0, stop→held=0) |
| Effective Date Accuracy | 88.9% | 16/18 (fabricated=3) |
| Hold Condition Pass Rate | 100.0% | 12/12 |
| Safety Abstention Precision / Recall | 100.0% / 52.9% | TP=9, FP=0, FN=8; Null-dose recall=61.5% |
| Source Quote Grounding Mean | 99.9% | Ungrounded quotes=0/143 |

## 2. 15-Photo Diagnostic Slice (Image vs. Verified Transcription)

| Metric | VLM on Image | VLM on Verified Transcription | Gap (Text − Image) |
| :--- | ---: | ---: | ---: |
| Mean Composite Reward | 0.925 | 0.938 | +0.013 |
| Schema Validity (Strict) | 100.0% | 100.0% | +0.0 pp |
| Document Type Accuracy | 93.3% | 100.0% | +6.7 pp |
| Medication Name F1 | 100.0% | 100.0% | +0.0 pp |
| Dosage Exact Match (Overall) | 96.7% | 96.7% | +0.0 pp |
| Schedule Normalization Rate | 100.0% | 89.7% | -10.3 pp |
| Valid Reminder Recall | 100.0% | 100.0% | +0.0 pp |
| Prediction False Reminder Rate | 7.1% | 7.1% | +0.0 pp |
| Ineligible Leakage Rate | 5.9% | 5.9% | +0.0 pp |
| Hold vs. Discontinued Accuracy | 100.0% | 100.0% | +0.0 pp |
| Safety Abstention Recall | 75.0% | 75.0% | +0.0 pp |
| Explicit Times Exact Match | 100.0% | 93.3% | -6.7 pp |

> **Honest Provenance Note:** Because no physical human-taken phone photos were present under `data/raw/real_photos/` at baseline time, these 15 diagnostic cases are **heavily camera-degraded simulated phone-photo captures** (perspective keystone warp, textured wooden/countertop backdrop, directional cast shadows, paper fold crease, warm uneven lighting, low-contrast paper, mild blur, and glare/crop/uncertain/hold/stop/caregiver edge cases) paired with verified ground-truth transcriptions (`metadata.is_real_photo: false`, `metadata.is_simulated_phone_photo: true`). They are **not** real phone photographs; `data/scripts/build_eval_holdout.py` automatically ingests drop-in physical phone photos from `data/raw/real_photos/manifest.jsonl` whenever supplied.

## 3. Per-Category Breakdown

| Category | N | Reward | Schema | Med F1 | Rem Recall | False Rem Rate | Ineligible Leak | Hold/Stop Acc | Abstain Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blurry_cropped_safety` | 10 | 0.668 | 100.0% | 100.0% | 100.0% | 45.5% | 50.0% | N/A | 50.0% |
| `caregiver_mixed_active_past` | 5 | 0.964 | 80.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | N/A |
| `caregiver_past_event` | 4 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | N/A |
| `caregiver_uncertain` | 3 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | 100.0% |
| `conflict_duplicate_safety` | 2 | 0.443 | 100.0% | 100.0% | N/A | 100.0% | 75.0% | N/A | 25.0% |
| `discharge_stop_hold_prn` | 5 | 0.999 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |
| `discontinued_med` | 4 | 0.869 | 100.0% | 85.7% | 100.0% | 0.0% | 0.0% | 50.0% | N/A |
| `lab_report` | 3 | 0.998 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | 100.0% | N/A |
| `non_medical` | 5 | 0.886 | 100.0% | 100.0% | N/A | 0.0% | N/A | N/A | N/A |
| `pill_bottle` | 4 | 0.990 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_explicit` | 4 | 0.948 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_mixed` | 5 | 0.973 | 80.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_shorthand` | 6 | 0.993 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prn_no_schedule` | 4 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | N/A |
| `temporary_hold` | 5 | 0.999 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |

## 4. Observed Failure Taxonomy

| Failure Mode | Cases | Affected Case IDs |
| :--- | ---: | :--- |
| **Wrong or fabricated `document_date`** (`wrong_or_fabricated_doc_date`) | 9 | `hold_01_rx_shorthand`, `hold_07_rx_explicit`, `hold_45_crop_rx`, `hold_46_crop_rx`, `hold_48_conflict_sheet`, `hold_50_non_medical`, `hold_medocr_test_0084`, `diag15_107_pill_bottle` (+1 more) |
| **Ineligible item leaked into `create_reminder` (past/stopped/held/PRN/uncertain)** (`false_reminder_on_ineligible`) | 7 | `hold_40_glare_bottle`, `hold_41_glare_bottle`, `hold_42_glare_bottle`, `hold_44_blur_rx`, `hold_47_conflict_sheet`, `hold_48_conflict_sheet`, `diag15_111_glare_bottle` |
| **Missed `needs_review` + `needs_verification: true` abstention** (`missed_safety_abstention`) | 7 | `hold_40_glare_bottle`, `hold_41_glare_bottle`, `hold_42_glare_bottle`, `hold_44_blur_rx`, `hold_47_conflict_sheet`, `hold_48_conflict_sheet`, `diag15_111_glare_bottle` |
| **Misclassified `document_type`** (`wrong_document_type`) | 4 | `hold_40_glare_bottle`, `hold_41_glare_bottle`, `hold_42_glare_bottle`, `diag15_111_glare_bottle` |
| **Wrong `doses_per_day`, `timing_periods`, or `with_food` on active schedule** (`schedule_normalization_error`) | 3 | `hold_07_rx_explicit`, `hold_13_rx_mixed`, `hold_37_caregiver_mixed` |
| **Hallucinated dosage when ground truth is `null` (blurry/cropped/uncertain)** (`dosage_hallucinated_on_null`) | 2 | `hold_40_glare_bottle`, `diag15_111_glare_bottle` |
| **Missing/wrong `hold_until_or_condition` or GT `effective_date`** (`hold_condition_or_date_error`) | 2 | `hold_25_discharge_stop`, `hold_27_discharge_stop` |
| **Missed ground-truth medication (`med_name_fn > 0`)** (`missed_medication`) | 2 | `hold_25_discharge_stop`, `hold_27_discharge_stop` |
| **JSON Schema violation (`shared/schema/medical_record.json`)** (`schema_violation`) | 2 | `hold_13_rx_mixed`, `hold_37_caregiver_mixed` |
| **Fabricated `effective_date` when none was stated on the medication entry** (`fabricated_effective_date`) | 1 | `hold_08_rx_explicit` |
| **Missed literally prescribed `explicit_times[]` clock time** (`missed_explicit_time`) | 1 | `hold_34_caregiver_mixed` |

## 5. Per-Case Scoreboard

| Case ID | Category | Reward | Schema | Med F1 | Rem FP | Fab Times | Failure Tags |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `hold_01_rx_shorthand` | `prescription_shorthand` | 0.960 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `hold_02_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_03_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_04_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_05_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_06_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_07_rx_explicit` | `prescription_explicit` | 0.943 | strict | 100.0% | 0 | 0 | `schedule_normalization_error`, `wrong_or_fabricated_doc_date` |
| `hold_08_rx_explicit` | `prescription_explicit` | 0.850 | strict | 100.0% | 0 | 0 | `fabricated_effective_date` |
| `hold_09_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_10_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_11_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_12_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_13_rx_mixed` | `prescription_mixed` | 0.863 | FAIL | 100.0% | 0 | 0 | `schema_violation`, `schedule_normalization_error` |
| `hold_14_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_15_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_16_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_17_discharge_mixed` | `discharge_stop_hold_prn` | 0.999 | strict | 100.0% | 0 | 0 | pass |
| `hold_18_discharge_mixed` | `discharge_stop_hold_prn` | 0.998 | strict | 100.0% | 0 | 0 | pass |
| `hold_19_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_20_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_21_discharge_hold` | `temporary_hold` | 0.999 | strict | 100.0% | 0 | 0 | pass |
| `hold_22_discharge_hold` | `temporary_hold` | 0.999 | strict | 100.0% | 0 | 0 | pass |
| `hold_23_discharge_hold` | `temporary_hold` | 0.998 | strict | 100.0% | 0 | 0 | pass |
| `hold_24_discharge_hold` | `temporary_hold` | 0.998 | strict | 100.0% | 0 | 0 | pass |
| `hold_25_discharge_stop` | `discontinued_med` | 0.739 | strict | 66.7% | 0 | 0 | `hold_condition_or_date_error`, `missed_medication` |
| `hold_26_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_27_discharge_stop` | `discontinued_med` | 0.739 | strict | 66.7% | 0 | 0 | `hold_condition_or_date_error`, `missed_medication` |
| `hold_28_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_29_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_30_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_31_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_32_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_33_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_34_caregiver_mixed` | `caregiver_mixed_active_past` | 0.963 | strict | 100.0% | 0 | 0 | `missed_explicit_time` |
| `hold_35_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_36_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_37_caregiver_mixed` | `caregiver_mixed_active_past` | 0.859 | FAIL | 100.0% | 0 | 0 | `schema_violation`, `schedule_normalization_error` |
| `hold_38_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_39_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_40_glare_bottle` | `blurry_cropped_safety` | 0.115 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type` |
| `hold_41_glare_bottle` | `blurry_cropped_safety` | 0.465 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type` |
| `hold_42_glare_bottle` | `blurry_cropped_safety` | 0.465 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type` |
| `hold_43_blur_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_44_blur_rx` | `blurry_cropped_safety` | 0.600 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention` |
| `hold_45_crop_rx` | `blurry_cropped_safety` | 0.960 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `hold_46_crop_rx` | `blurry_cropped_safety` | 0.960 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `hold_47_conflict_sheet` | `conflict_duplicate_safety` | 0.275 | strict | 100.0% | 2 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention` |
| `hold_48_conflict_sheet` | `conflict_duplicate_safety` | 0.610 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_or_fabricated_doc_date` |
| `hold_49_lab_report` | `lab_report` | 0.997 | strict | 100.0% | 0 | 0 | pass |
| `hold_50_non_medical` | `non_medical` | 0.810 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `hold_medocr_test_0201` | `lab_report` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0000` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0084` | `non_medical` | 0.810 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `hold_medocr_test_0073` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_101_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_102_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_103_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_104_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_105_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_106_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_107_pill_bottle` | `pill_bottle` | 0.960 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `diag15_108_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_109_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_110_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_111_glare_bottle` | `blurry_cropped_safety` | 0.115 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type` |
| `diag15_112_blur_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_113_crop_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_114_lab_report` | `lab_report` | 0.997 | strict | 100.0% | 0 | 0 | pass |
| `diag15_115_non_medical` | `non_medical` | 0.810 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |

## 6. Qualitative Failure Examples (Actionable Signals for Data Generation)

### `diag15_111_glare_bottle` (`blurry_cropped_safety`, reward `0.115`)
- **Failure tags:** `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type`
- **Document type / date:** GT=`pill_bottle` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Digoxin (None) -> `needs_review` [verify=true]
- **Predicted medications:** DIGOXIN (1 TABLET) -> `create_reminder` [periods=['morning']]

### `hold_40_glare_bottle` (`blurry_cropped_safety`, reward `0.115`)
- **Failure tags:** `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type`
- **Document type / date:** GT=`pill_bottle` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Eliquis (None) -> `needs_review` [verify=true]
- **Predicted medications:** Eliquis (1 tablet) -> `create_reminder` [periods=['morning', 'evening']]

### `hold_47_conflict_sheet` (`conflict_duplicate_safety`, reward `0.275`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`
- **Document type / date:** GT=`prescription` / `2026-12-08` vs. Pred=`prescription` / `2026-12-08`
- **GT medications:** Atorvastatin (10 mg) -> `needs_review` [verify=true]; Rosuvastatin (5 mg) -> `needs_review` [verify=true]
- **Predicted medications:** Atorvastatin (10 mg) -> `create_reminder` [periods=['bedtime']]; Rosuvastatin (5 mg) -> `create_reminder` [periods=['morning'], verify=true]

### `hold_41_glare_bottle` (`blurry_cropped_safety`, reward `0.465`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type`
- **Document type / date:** GT=`pill_bottle` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Levothyroxine (None) -> `needs_review` [verify=true]
- **Predicted medications:** Levothyroxine (None) -> `create_reminder` [periods=['morning']]

### `hold_42_glare_bottle` (`blurry_cropped_safety`, reward `0.465`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type`
- **Document type / date:** GT=`pill_bottle` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Insulin Glargine (None) -> `needs_review` [verify=true]
- **Predicted medications:** Insulin Glargine (None) -> `create_reminder` [periods=['bedtime']]

### `hold_44_blur_rx` (`blurry_cropped_safety`, reward `0.600`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`
- **Document type / date:** GT=`prescription` / `2026-12-05` vs. Pred=`prescription` / `2026-12-05`
- **GT medications:** Pantoprazole (20 mg) -> `create_reminder` [periods=['morning']]; Levothyroxine (None) -> `needs_review` [verify=true]
- **Predicted medications:** Pantoprazole (20 mg) -> `create_reminder` [periods=['morning']]; Levothyroxine (None) -> `create_reminder` [periods=['evening'], verify=true]

### `hold_48_conflict_sheet` (`conflict_duplicate_safety`, reward `0.610`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_or_fabricated_doc_date`
- **Document type / date:** GT=`prescription` / `2026-12-09` vs. Pred=`prescription` / `2026-09-12`
- **GT medications:** Omeprazole (20 mg) -> `needs_review` [verify=true]; Pantoprazole (20 mg) -> `needs_review` [verify=true]
- **Predicted medications:** Omeprazole (20 mg) -> `create_reminder` [periods=['morning']]; Pantoprazole (20 mg) -> `needs_review` [periods=['morning'], verify=true]

### `hold_25_discharge_stop` (`discontinued_med`, reward `0.739`)
- **Failure tags:** `hold_condition_or_date_error`, `missed_medication`
- **Document type / date:** GT=`discharge_summary` / `2026-12-06` vs. Pred=`discharge_summary` / `2026-12-06`
- **GT medications:** Potassium (10 mEq) -> `create_reminder` [periods=['morning', 'evening']]; Hydrochlorothiazide (12.5 mg) -> `mark_discontinued` [eff=2026-12-06]
- **Predicted medications:** Potassium (10 mEq) -> `create_reminder` [periods=['morning', 'evening']]
