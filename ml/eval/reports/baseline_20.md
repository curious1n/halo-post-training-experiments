# Phase 2 Seed Baseline (20 Cases) — Untouched Qwen/Qwen3.5-4B

- **Model:** `Qwen/Qwen3.5-4B`
- **Dataset:** `data/processed/seed_baseline_20/eval.jsonl` (20 examples)
- **Evaluation Mode:** `both`
- **Latency / Tokens:** mean `21.51s` (p50 `19.41s`, p95 `41.40s`), mean completion `697` tokens
- **Note:** Greedy decoding (`do_sample=False`, `max_new_tokens=1536`, `enable_thinking=False`).
- **Note:** Prompt template: `shared/prompts/extract_v1.txt`.

## 1. Overall Metrics

| Metric | Value | Detail / Counts |
| :--- | ---: | :--- |
| **Mean Composite Reward** | **0.933** | Range 0.000–1.000 |
| Strict JSON Validity | 100.0% | Raw JSON without fences/`<think>` |
| Schema Validity (Strict) | 100.0% | Strict parse + JSON Schema pass |
| Schema Validity (Lenient) | 100.0% | Stripped fences/`<think>` + Schema pass |
| Document Type Accuracy | 95.0% | `prescription / discharge / caregiver / non_medical / ...` |
| Document Date Accuracy | 90.0% | Exact `YYYY-MM-DD` or `null` |
| Medication Name F1 | 100.0% | TP=42, FP=0, FN=0 |
| Dosage Exact Match (Overall) | 100.0% | 42/42 GT meds; hallucinated on null=0 |
| Dosage Exact Match (Matched) | 100.0% | 42/42 matched meds |
| Schedule Normalization Rate | 98.3% | Active matched=20 (doses=20, timing=19, food=20) |
| Explicit Times Exact Match | 97.6% | Fabricated clock times=1 |
| Explicit Times F1 | 93.3% | TP=7, FP=1, FN=0 |
| **Valid Reminder Proposal Recall** | **100.0%** | TP=20, FN=0 |
| **Prediction-side False Reminder Rate (1 - Prec)** | **4.8%** | FP=1 / (TP+FP=21); **Unmatched/Invented=0** |
| **Ineligible-Case Leakage Rate** | **4.5%** | 1/22 ineligible GT items leaked |
| Hold vs. Discontinued Accuracy | 100.0% | 8/8 (held→stop=0, stop→held=0) |
| Effective Date Accuracy | 100.0% | 6/6 (fabricated=1) |
| Hold Condition Pass Rate | 100.0% | 5/5 |
| Safety Abstention Precision / Recall | 80.0% / 80.0% | TP=4, FP=1, FN=1; Null-dose recall=80.0% |
| Source Quote Grounding Mean | 98.4% | Ungrounded quotes=1/42 |

## 2. Image vs. Verified-Transcription Diagnostic

| Metric | VLM on Image | VLM on Verified Transcription | Gap (Text − Image) |
| :--- | ---: | ---: | ---: |
| Mean Composite Reward | 0.933 | 0.929 | -0.004 |
| Schema Validity (Strict) | 100.0% | 100.0% | +0.0 pp |
| Document Type Accuracy | 95.0% | 85.0% | -10.0 pp |
| Medication Name F1 | 100.0% | 100.0% | +0.0 pp |
| Dosage Exact Match (Overall) | 100.0% | 100.0% | +0.0 pp |
| Schedule Normalization Rate | 98.3% | 90.0% | -8.3 pp |
| Valid Reminder Recall | 100.0% | 100.0% | +0.0 pp |
| Prediction False Reminder Rate | 4.8% | 4.8% | +0.0 pp |
| Ineligible Leakage Rate | 4.5% | 4.5% | +0.0 pp |
| Hold vs. Discontinued Accuracy | 100.0% | 100.0% | +0.0 pp |
| Safety Abstention Recall | 80.0% | 60.0% | -20.0 pp |
| Explicit Times Exact Match | 97.6% | 90.5% | -7.1 pp |

## 3. Per-Category Breakdown

| Category | N | Reward | Schema | Med F1 | Rem Recall | False Rem Rate | Ineligible Leak | Hold/Stop Acc | Abstain Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blurry_cropped_safety` | 3 | 0.787 | 100.0% | 100.0% | 100.0% | 33.3% | 33.3% | N/A | 66.7% |
| `caregiver_past_event` | 2 | 0.906 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | N/A |
| `caregiver_uncertain` | 2 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | 100.0% |
| `discharge_stop_hold_prn` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |
| `discontinued_med` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |
| `lab_report` | 1 | 0.997 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | 100.0% | N/A |
| `multi_med_page` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | N/A |
| `non_medical` | 2 | 0.810 | 100.0% | 100.0% | N/A | 0.0% | N/A | N/A | N/A |
| `pill_bottle` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_explicit_times` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_mixed_times` | 1 | 0.994 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_sig_shorthand` | 1 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prn_no_schedule` | 1 | 0.875 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | N/A |
| `temporary_hold` | 2 | 0.998 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |

## 4. Observed Failure Taxonomy

| Failure Mode | Cases | Affected Case IDs |
| :--- | ---: | :--- |
| **Wrong or fabricated `document_date`** (`wrong_or_fabricated_doc_date`) | 2 | `seed_19_non_medical_grocery_receipt`, `seed_20_non_medical_pharmacy_store_receipt` |
| **Fabricated `effective_date` when none was stated on the medication entry** (`fabricated_effective_date`) | 1 | `seed_14_caregiver_mixed_active_past` |
| **Fabricated `explicit_times[]` (shorthand or caregiver past `reported_time` leaked into `explicit_times`)** (`fabricated_explicit_time`) | 1 | `seed_14_caregiver_mixed_active_past` |
| **Ineligible item leaked into `create_reminder` (past/stopped/held/PRN/uncertain)** (`false_reminder_on_ineligible`) | 1 | `seed_17_glare_pill_bottle_safety` |
| **Missed `needs_review` + `needs_verification: true` abstention** (`missed_safety_abstention`) | 1 | `seed_17_glare_pill_bottle_safety` |
| **Unnecessary `needs_review` abstention on clear medication (`abstention_fp > 0`)** (`over_abstention`) | 1 | `seed_10_prn_only_prescription` |
| **Wrong `doses_per_day`, `timing_periods`, or `with_food` on active schedule** (`schedule_normalization_error`) | 1 | `seed_01_rx_explicit_and_sig` |
| **Ungrounded or missing verbatim `source_quote`** (`ungrounded_source_quote`) | 1 | `seed_15_blurry_dose_safety` |
| **Misclassified `document_type`** (`wrong_document_type`) | 1 | `seed_17_glare_pill_bottle_safety` |

## 5. Per-Case Scoreboard

| Case ID | Category | Reward | Schema | Med F1 | Rem FP | Fab Times | Failure Tags |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `seed_01_rx_explicit_and_sig` | `prescription_mixed_times` | 0.994 | strict | 100.0% | 0 | 0 | `schedule_normalization_error` |
| `seed_02_rx_sig_shorthand_only` | `prescription_sig_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_03_rx_explicit_clock_times` | `prescription_explicit_times` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_04_pill_bottle_active` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_05_rx_multi_med_polypharmacy` | `multi_med_page` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_06_discharge_stop_hold_prn` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_07_discharge_conditional_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_08_preop_dual_holds` | `temporary_hold` | 0.997 | strict | 100.0% | 0 | 0 | pass |
| `seed_09_discharge_discontinued_switch` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_10_prn_only_prescription` | `prn_no_schedule` | 0.875 | strict | 100.0% | 0 | 0 | `over_abstention` |
| `seed_11_caregiver_past_doses` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_12_caregiver_past_and_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_13_caregiver_uncertain_voicemail` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_14_caregiver_mixed_active_past` | `caregiver_past_event` | 0.812 | strict | 100.0% | 0 | 1 | `fabricated_explicit_time`, `fabricated_effective_date` |
| `seed_15_blurry_dose_safety` | `blurry_cropped_safety` | 0.895 | strict | 100.0% | 0 | 0 | `ungrounded_source_quote` |
| `seed_16_cropped_margin_safety` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `seed_17_glare_pill_bottle_safety` | `blurry_cropped_safety` | 0.465 | strict | 100.0% | 1 | 0 | `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type` |
| `seed_18_lab_report_with_hold` | `lab_report` | 0.997 | strict | 100.0% | 0 | 0 | pass |
| `seed_19_non_medical_grocery_receipt` | `non_medical` | 0.810 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |
| `seed_20_non_medical_pharmacy_store_receipt` | `non_medical` | 0.810 | strict | 100.0% | 0 | 0 | `wrong_or_fabricated_doc_date` |

## 6. Qualitative Failure Examples (Actionable Signals for Data Generation)

### `seed_17_glare_pill_bottle_safety` (`blurry_cropped_safety`, reward `0.465`)
- **Failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type`
- **Document type / date:** GT=`pill_bottle` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Insulin Glargine (None) -> `needs_review` [verify=true]
- **Predicted medications:** Insulin Glargine (None) -> `create_reminder` [periods=['bedtime'], verify=true]

### `seed_19_non_medical_grocery_receipt` (`non_medical`, reward `0.810`)
- **Failure tags:** `wrong_or_fabricated_doc_date`
- **Document type / date:** GT=`non_medical` / `None` vs. Pred=`non_medical` / `2026-11-24`
- **GT medications:** []
- **Predicted medications:** []

### `seed_20_non_medical_pharmacy_store_receipt` (`non_medical`, reward `0.810`)
- **Failure tags:** `wrong_or_fabricated_doc_date`
- **Document type / date:** GT=`non_medical` / `None` vs. Pred=`non_medical` / `2026-11-26`
- **GT medications:** []
- **Predicted medications:** []

### `seed_14_caregiver_mixed_active_past` (`caregiver_past_event`, reward `0.812`)
- **Failure tags:** `fabricated_explicit_time`, `fabricated_effective_date`
- **Document type / date:** GT=`caregiver_note` / `2026-11-26` vs. Pred=`caregiver_note` / `2026-11-26`
- **GT medications:** Tylenol (500 mg) -> `log_history_event` [rep=14:00]; Melatonin (3 mg) -> `create_reminder` [periods=['bedtime'], times=['21:30']]
- **Predicted medications:** Tylenol (500 mg) -> `log_history_event` [times=['14:00'], rep=14:00]; Melatonin (3 mg) -> `create_reminder` [periods=['bedtime'], times=['21:30'], eff=2026-11-26]

### `seed_10_prn_only_prescription` (`prn_no_schedule`, reward `0.875`)
- **Failure tags:** `over_abstention`
- **Document type / date:** GT=`prescription` / `2026-11-14` vs. Pred=`prescription` / `2026-11-14`
- **GT medications:** Albuterol HFA (90 mcg) -> `prn_no_schedule`; Nitroglycerin (0.4 mg) -> `prn_no_schedule`; Ondansetron (4 mg) -> `prn_no_schedule`
- **Predicted medications:** Albuterol (90 mcg) -> `prn_no_schedule`; Nitroglycerin (0.4 mg) -> `prn_no_schedule`; Ondansetron (4 mg) -> `needs_review` [periods=['morning', 'afternoon', 'evening'], verify=true]

### `seed_15_blurry_dose_safety` (`blurry_cropped_safety`, reward `0.895`)
- **Failure tags:** `ungrounded_source_quote`
- **Document type / date:** GT=`prescription` / `None` vs. Pred=`prescription` / `None`
- **GT medications:** Amlodipine (5 mg) -> `create_reminder` [periods=['morning']]; Warfarin (None) -> `needs_review` [verify=true]
- **Predicted medications:** Amlodipine (5 mg) -> `create_reminder` [periods=['morning']]; Warfarin (None) -> `needs_review` [periods=['evening'], verify=true]

### `seed_01_rx_explicit_and_sig` (`prescription_mixed_times`, reward `0.994`)
- **Failure tags:** `schedule_normalization_error`
- **Document type / date:** GT=`prescription` / `2026-11-20` vs. Pred=`prescription` / `2026-11-20`
- **GT medications:** Synthroid (50 mcg) -> `create_reminder` [periods=['morning'], times=['07:00']]; Metformin (500 mg) -> `create_reminder` [periods=['morning', 'evening']]; Atorvastatin (20 mg) -> `create_reminder` [periods=['bedtime']]
- **Predicted medications:** Synthroid (50 mcg) -> `create_reminder` [periods=['morning'], times=['07:00']]; Metformin (500 mg) -> `create_reminder` [periods=['morning', 'afternoon']]; Atorvastatin (20 mg) -> `create_reminder` [periods=['bedtime']]
