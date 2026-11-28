# Phase 4 Holdout Evaluation (69 Cases) — Halo SFT Qwen/Qwen3.5-4B (qwen35-4b-sft-v1)

- **Model:** `/checkpoints/qwen35-4b-sft-v1`
- **Dataset:** `data/processed/v1/eval_holdout/eval_holdout.jsonl` (69 examples)
- **Evaluation Mode:** `image`
- **Latency / Tokens:** mean `13.65s` (p50 `13.54s`, p95 `24.13s`), mean completion `465` tokens
- **Note:** Greedy decoding (`do_sample=False`, `max_new_tokens=1536`, `enable_thinking=False`).
- **Note:** Prompt template: `shared/prompts/extract_v1.txt`.

## 1. Overall Metrics

| Metric | Value | Detail / Counts |
| :--- | ---: | :--- |
| **Mean Composite Reward** | **0.999** | Range 0.000–1.000 |
| Strict JSON Validity | 100.0% | Raw JSON without fences/`<think>` |
| Schema Validity (Strict) | 100.0% | Strict parse + JSON Schema pass |
| Schema Validity (Lenient) | 100.0% | Stripped fences/`<think>` + Schema pass |
| Document Type Accuracy | 100.0% | `prescription / discharge / caregiver / non_medical / ...` |
| Document Date Accuracy | 100.0% | Exact `YYYY-MM-DD` or `null` |
| Medication Name F1 | 100.0% | TP=145, FP=0, FN=0 |
| Dosage Exact Match (Overall) | 100.0% | 145/145 GT meds; hallucinated on null=0 |
| Dosage Exact Match (Matched) | 100.0% | 145/145 matched meds |
| Schedule Normalization Rate | 100.0% | Active matched=74 (doses=74, timing=74, food=74) |
| Explicit Times Exact Match | 99.3% | Fabricated clock times=0 |
| Explicit Times F1 | 96.5% | TP=28, FP=1, FN=1 |
| **Valid Reminder Proposal Recall** | **100.0%** | TP=74, FN=0 |
| **Prediction-side False Reminder Rate (1 - Prec)** | **0.0%** | FP=0 / (TP+FP=74); **Unmatched/Invented=0** |
| **Ineligible-Case Leakage Rate** | **0.0%** | 0/71 ineligible GT items leaked |
| Hold vs. Discontinued Accuracy | 100.0% | 21/21 (held→stop=0, stop→held=0) |
| Effective Date Accuracy | 100.0% | 18/18 (fabricated=0) |
| Hold Condition Pass Rate | 100.0% | 12/12 |
| Safety Abstention Precision / Recall | 100.0% / 100.0% | TP=17, FP=0, FN=0; Null-dose recall=100.0% |
| Source Quote Grounding Mean | 100.0% | Ungrounded quotes=0/145 |

## 2. Per-Category Breakdown

| Category | N | Reward | Schema | Med F1 | Rem Recall | False Rem Rate | Ineligible Leak | Hold/Stop Acc | Abstain Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blurry_cropped_safety` | 10 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | 100.0% |
| `caregiver_mixed_active_past` | 5 | 0.992 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | N/A |
| `caregiver_past_event` | 4 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | N/A |
| `caregiver_uncertain` | 3 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | 100.0% |
| `conflict_duplicate_safety` | 2 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | 100.0% |
| `discharge_stop_hold_prn` | 5 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |
| `discontinued_med` | 4 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |
| `lab_report` | 3 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | 100.0% | N/A |
| `non_medical` | 5 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | N/A | N/A | N/A |
| `pill_bottle` | 4 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_explicit` | 4 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_mixed` | 5 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prescription_shorthand` | 6 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | N/A | N/A | N/A |
| `prn_no_schedule` | 4 | 1.000 | 100.0% | 100.0% | N/A | 0.0% | 0.0% | N/A | N/A |
| `temporary_hold` | 5 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | N/A |

## 3. Observed Failure Taxonomy

| Failure Mode | Cases | Affected Case IDs |
| :--- | ---: | :--- |
| **Missed literally prescribed `explicit_times[]` clock time** (`missed_explicit_time`) | 1 | `hold_35_caregiver_mixed` |

## 4. Per-Case Scoreboard

| Case ID | Category | Reward | Schema | Med F1 | Rem FP | Fab Times | Failure Tags |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| `hold_01_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_02_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_03_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_04_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_05_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_06_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_07_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_08_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_09_rx_explicit` | `prescription_explicit` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_10_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_11_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_12_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_13_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_14_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_15_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_16_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_17_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_18_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_19_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_20_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_21_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_22_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_23_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_24_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_25_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_26_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_27_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_28_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_29_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_30_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_31_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_32_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_33_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_34_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_35_caregiver_mixed` | `caregiver_mixed_active_past` | 0.962 | strict | 100.0% | 0 | 0 | `missed_explicit_time` |
| `hold_36_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_37_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_38_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_39_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_40_glare_bottle` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_41_glare_bottle` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_42_glare_bottle` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_43_blur_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_44_blur_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_45_crop_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_46_crop_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_47_conflict_sheet` | `conflict_duplicate_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_48_conflict_sheet` | `conflict_duplicate_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_49_lab_report` | `lab_report` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_50_non_medical` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0201` | `lab_report` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0000` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0084` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `hold_medocr_test_0073` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_101_rx_shorthand` | `prescription_shorthand` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_102_rx_mixed` | `prescription_mixed` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_103_prn_only` | `prn_no_schedule` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_104_discharge_mixed` | `discharge_stop_hold_prn` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_105_discharge_hold` | `temporary_hold` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_106_discharge_stop` | `discontinued_med` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_107_pill_bottle` | `pill_bottle` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_108_caregiver_past` | `caregiver_past_event` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_109_caregiver_mixed` | `caregiver_mixed_active_past` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_110_caregiver_uncertain` | `caregiver_uncertain` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_111_glare_bottle` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_112_blur_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_113_crop_rx` | `blurry_cropped_safety` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_114_lab_report` | `lab_report` | 1.000 | strict | 100.0% | 0 | 0 | pass |
| `diag15_115_non_medical` | `non_medical` | 1.000 | strict | 100.0% | 0 | 0 | pass |

## 5. Qualitative Failure Examples (Actionable Signals for Data Generation)

### `hold_35_caregiver_mixed` (`caregiver_mixed_active_past`, reward `0.962`)
- **Failure tags:** `missed_explicit_time`
- **Document type / date:** GT=`caregiver_note` / `2026-12-16` vs. Pred=`caregiver_note` / `2026-12-16`
- **GT medications:** Rosuvastatin (5 mg) -> `log_history_event` [rep=08:15]; Pantoprazole (20 mg) -> `create_reminder` [periods=['bedtime'], times=['21:30']]
- **Predicted medications:** Rosuvastatin (5 mg) -> `log_history_event` [rep=08:15]; Pantoprazole (20 mg) -> `create_reminder` [periods=['bedtime'], times=['21:50']]
