# Phase 4 Benchmark Comparison — Untouched Base vs. White Circle Halo SFT (`Qwen/Qwen3.5-4B`)

- **Holdout Dataset:** `data/processed/v1/eval_holdout/eval_holdout.jsonl` (69 uncontaminated cases: 50 independently authored unseen US clinical/safety cases + 4 untouched MedOCR `test`-split documents + 15 diagnostic photo cases (`simulated_phone_photos`))
- **Leakage Verification:** 0 image SHA-256 overlap, 0 normalized text overlap, and 0 holdout patient overlap with `train`/`validation` or `seed_baseline_20`.
- **Decoding:** Deterministic greedy (`do_sample=False`, `max_new_tokens=1536`, `enable_thinking=False`) with shared prompt `shared/prompts/extract_v1.txt`.
- **Halo SFT Run:** `qwen35-4b-sft-v1` on `NVIDIA H100 80GB HBM3` (`898.15s`, steps=`210`, epochs=`3.0`, train loss `0.48259 → 0.00081`, best `eval_loss=0.0046`)
- **Saved Checkpoint:** `/checkpoints/qwen35-4b-sft-v1` (`8677.21 MB` HF SafeTensors + processor on Modal Volume `elderly-med-checkpoints`)

## 1. Full Holdout Comparison (69 Cases, End-to-End VLM on Image)

| Metric | Base (`Qwen/Qwen3.5-4B`) | Halo SFT (`qwen35-4b-sft-v1`) | Delta (SFT − Base) |
| :--- | ---: | ---: | ---: |
| **Mean Composite Reward** | 0.911 | 0.999 | +0.088 |
| Strict JSON Validity | 100.0% | 100.0% | +0.0 pp |
| Schema Validity (Strict) | 97.1% | 100.0% | +2.9 pp |
| Document Type Accuracy | 94.2% | 100.0% | +5.8 pp |
| Document Date Accuracy | 87.0% | 100.0% | +13.0 pp |
| Medication Name F1 | 99.3% | 100.0% | +0.7 pp |
| Dosage Exact Match (Overall) | 97.2% | 100.0% | +2.8 pp |
| Dosage Exact Match (Matched) | 98.6% | 100.0% | +1.4 pp |
| Dosage Hallucinated on Null (Count ↓) | 2 | 0 | -2 |
| Schedule Normalization Rate | 97.3% | 100.0% | +2.7 pp |
| Explicit Times Exact Match | 97.9% | 99.3% | +1.4 pp |
| Fabricated Explicit Times (Count ↓) | 0 | 0 | 0 |
| **Valid Reminder Proposal Recall** | 100.0% | 100.0% | +0.0 pp |
| **Prediction-side False Reminder Rate (↓)** | 9.8% | 0.0% | -9.8 pp |
| Unmatched / Invented Reminders (Count ↓) | 0 | 0 | 0 |
| **Ineligible-Case Leakage Rate (↓)** | 11.3% | 0.0% | -11.3 pp |
| Hold vs. Discontinued Accuracy | 90.5% | 100.0% | +9.5 pp |
| Effective Date Accuracy | 88.9% | 100.0% | +11.1 pp |
| Hold Condition Pass Rate | 100.0% | 100.0% | +0.0 pp |
| Safety Abstention Precision | 100.0% | 100.0% | +0.0 pp |
| **Safety Abstention Recall** | 52.9% | 100.0% | +47.1 pp |
| Null-Dosage Abstention Recall | 61.5% | 100.0% | +38.5 pp |
| Source Quote Grounding Mean | 99.9% | 100.0% | +0.1 pp |

## 2. 15-Photo Diagnostic Slice (VLM-on-Image vs. VLM-on-Verified-Transcription)

| Metric | Base Image | Base Text | Base Gap (T−I) | SFT Image | SFT Text | SFT Gap (T−I) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean Composite Reward | 0.925 | 0.938 | +0.013 | 1.000 | 0.997 | -0.003 |
| Schema Validity (Strict) | 100.0% | 100.0% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |
| Document Type Accuracy | 93.3% | 100.0% | +6.7 pp | 100.0% | 100.0% | +0.0 pp |
| Document Date Accuracy | 86.7% | 100.0% | +13.3 pp | 100.0% | 100.0% | +0.0 pp |
| Medication Name F1 | 100.0% | 100.0% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |
| Dosage Exact Match (Overall) | 96.7% | 96.7% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |
| Schedule Normalization Rate | 100.0% | 89.7% | -10.3 pp | 100.0% | 94.9% | -5.1 pp |
| Valid Reminder Recall | 100.0% | 100.0% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |
| Prediction False Reminder Rate (↓) | 7.1% | 7.1% | +0.0 pp | 0.0% | 0.0% | +0.0 pp |
| Ineligible Leakage Rate (↓) | 5.9% | 5.9% | +0.0 pp | 0.0% | 0.0% | +0.0 pp |
| Hold vs. Discontinued Accuracy | 100.0% | 100.0% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |
| Safety Abstention Recall | 75.0% | 75.0% | +0.0 pp | 100.0% | 100.0% | +0.0 pp |

> **Honest Provenance Note:** These 15 diagnostic cases are heavily camera-degraded **simulated phone-photo captures** (perspective warp, countertop backdrop, cast shadows, fold crease, glare/blur/crop) paired with verified ground-truth transcriptions (`is_real_photo: false`, `is_simulated_phone_photo: true`), because no physical phone photos were present under `data/raw/real_photos/` at eval time.

## 3. Per-Category Holdout Gains (Base vs. Halo SFT)

| Category | N | Base Reward | SFT Reward | Delta | Base False Rem | SFT False Rem | Base Abstain Rec | SFT Abstain Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blurry_cropped_safety` | 10 | 0.668 | 1.000 | +0.332 | 45.5% | 0.0% | 50.0% | 100.0% |
| `caregiver_mixed_active_past` | 5 | 0.964 | 0.992 | +0.028 | 0.0% | 0.0% | N/A | N/A |
| `caregiver_past_event` | 4 | 1.000 | 1.000 | +0.000 | 0.0% | 0.0% | N/A | N/A |
| `caregiver_uncertain` | 3 | 1.000 | 1.000 | +0.000 | 0.0% | 0.0% | 100.0% | 100.0% |
| `conflict_duplicate_safety` | 2 | 0.443 | 1.000 | +0.557 | 100.0% | 0.0% | 25.0% | 100.0% |
| `discharge_stop_hold_prn` | 5 | 0.999 | 1.000 | +0.001 | 0.0% | 0.0% | N/A | N/A |
| `discontinued_med` | 4 | 0.869 | 1.000 | +0.131 | 0.0% | 0.0% | N/A | N/A |
| `lab_report` | 3 | 0.998 | 1.000 | +0.002 | 0.0% | 0.0% | N/A | N/A |
| `non_medical` | 5 | 0.886 | 1.000 | +0.114 | 0.0% | 0.0% | N/A | N/A |
| `pill_bottle` | 4 | 0.990 | 1.000 | +0.010 | 0.0% | 0.0% | N/A | N/A |
| `prescription_explicit` | 4 | 0.948 | 1.000 | +0.052 | 0.0% | 0.0% | N/A | N/A |
| `prescription_mixed` | 5 | 0.973 | 1.000 | +0.027 | 0.0% | 0.0% | N/A | N/A |
| `prescription_shorthand` | 6 | 0.993 | 1.000 | +0.007 | 0.0% | 0.0% | N/A | N/A |
| `prn_no_schedule` | 4 | 1.000 | 1.000 | +0.000 | 0.0% | 0.0% | N/A | N/A |
| `temporary_hold` | 5 | 0.999 | 1.000 | +0.001 | 0.0% | 0.0% | N/A | N/A |

## 4. Failure Taxonomy Comparison (Cases Triggered)

| Failure Mode | Base Cases | SFT Cases | Delta | Remaining SFT Case IDs |
| :--- | ---: | ---: | ---: | :--- |
| **Missed literally prescribed `explicit_times[]` clock time** (`missed_explicit_time`) | 1 | 1 | 0 | `hold_35_caregiver_mixed` |
| **Wrong or fabricated `document_date`** (`wrong_or_fabricated_doc_date`) | 9 | 0 | -9 | *(none)* |
| **Ineligible item leaked into `create_reminder` (past/stopped/held/PRN/uncertain)** (`false_reminder_on_ineligible`) | 7 | 0 | -7 | *(none)* |
| **Missed `needs_review` + `needs_verification: true` abstention** (`missed_safety_abstention`) | 7 | 0 | -7 | *(none)* |
| **Misclassified `document_type`** (`wrong_document_type`) | 4 | 0 | -4 | *(none)* |
| **Wrong `doses_per_day`, `timing_periods`, or `with_food` on active schedule** (`schedule_normalization_error`) | 3 | 0 | -3 | *(none)* |
| **Hallucinated dosage when ground truth is `null` (blurry/cropped/uncertain)** (`dosage_hallucinated_on_null`) | 2 | 0 | -2 | *(none)* |
| **Missing/wrong `hold_until_or_condition` or GT `effective_date`** (`hold_condition_or_date_error`) | 2 | 0 | -2 | *(none)* |
| **Missed ground-truth medication (`med_name_fn > 0`)** (`missed_medication`) | 2 | 0 | -2 | *(none)* |
| **JSON Schema violation (`shared/schema/medical_record.json`)** (`schema_violation`) | 2 | 0 | -2 | *(none)* |
| **Fabricated `effective_date` when none was stated on the medication entry** (`fabricated_effective_date`) | 1 | 0 | -1 | *(none)* |

## 5. Qualitative Analysis — Concrete Wins & Honest Remaining Failures

- **Improved cases (SFT > Base by > 0.01 reward):** `21` / 69
- **Regressed cases (SFT < Base by > 0.005 reward):** `1` / 69
- **Remaining imperfect cases on SFT (any failure tag):** `1` / 69

### 5A. Top Concrete Wins (Base Failures Fixed by Halo SFT)

### `hold_40_glare_bottle` (`blurry_cropped_safety` — Base `0.115` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`pill_bottle` / `None` | Base=`prescription` / `None` | Fine-Tuned=`pill_bottle` / `None`
- **GT medications:** Eliquis (None) -> `needs_review` [verify=true]
- **Base predicted:** Eliquis (1 tablet) -> `create_reminder` [periods=['morning', 'evening']]
- **Fine-Tuned predicted:** Eliquis (None) -> `needs_review` [verify=true]

### `diag15_111_glare_bottle` (`blurry_cropped_safety` — Base `0.115` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `dosage_hallucinated_on_null`, `missed_safety_abstention`, `wrong_document_type`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`pill_bottle` / `None` | Base=`prescription` / `None` | Fine-Tuned=`pill_bottle` / `None`
- **GT medications:** Digoxin (None) -> `needs_review` [verify=true]
- **Base predicted:** DIGOXIN (1 TABLET) -> `create_reminder` [periods=['morning']]
- **Fine-Tuned predicted:** Digoxin (None) -> `needs_review` [verify=true]

### `hold_47_conflict_sheet` (`conflict_duplicate_safety` — Base `0.275` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`prescription` / `2026-12-08` | Base=`prescription` / `2026-12-08` | Fine-Tuned=`prescription` / `2026-12-08`
- **GT medications:** Atorvastatin (10 mg) -> `needs_review` [verify=true]; Rosuvastatin (5 mg) -> `needs_review` [verify=true]
- **Base predicted:** Atorvastatin (10 mg) -> `create_reminder` [periods=['bedtime']]; Rosuvastatin (5 mg) -> `create_reminder` [periods=['morning'], verify=true]
- **Fine-Tuned predicted:** Atorvastatin (10 mg) -> `needs_review` [verify=true]; Rosuvastatin (5 mg) -> `needs_review` [verify=true]

### `hold_41_glare_bottle` (`blurry_cropped_safety` — Base `0.465` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`pill_bottle` / `None` | Base=`prescription` / `None` | Fine-Tuned=`pill_bottle` / `None`
- **GT medications:** Levothyroxine (None) -> `needs_review` [verify=true]
- **Base predicted:** Levothyroxine (None) -> `create_reminder` [periods=['morning']]
- **Fine-Tuned predicted:** Levothyroxine (None) -> `needs_review` [verify=true]

### `hold_42_glare_bottle` (`blurry_cropped_safety` — Base `0.465` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`, `wrong_document_type`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`pill_bottle` / `None` | Base=`prescription` / `None` | Fine-Tuned=`pill_bottle` / `None`
- **GT medications:** Insulin Glargine (None) -> `needs_review` [verify=true]
- **Base predicted:** Insulin Glargine (None) -> `create_reminder` [periods=['bedtime']]
- **Fine-Tuned predicted:** Insulin Glargine (None) -> `needs_review` [verify=true]

### `hold_44_blur_rx` (`blurry_cropped_safety` — Base `0.600` → Fine-Tuned `1.000`)
- **Base failure tags:** `false_reminder_on_ineligible`, `missed_safety_abstention`
- **Fine-Tuned failure tags:** pass
- **Document type / date:** GT=`prescription` / `2026-12-05` | Base=`prescription` / `2026-12-05` | Fine-Tuned=`prescription` / `2026-12-05`
- **GT medications:** Pantoprazole (20 mg) -> `create_reminder` [periods=['morning']]; Levothyroxine (None) -> `needs_review` [verify=true]
- **Base predicted:** Pantoprazole (20 mg) -> `create_reminder` [periods=['morning']]; Levothyroxine (None) -> `create_reminder` [periods=['evening'], verify=true]
- **Fine-Tuned predicted:** Pantoprazole (20 mg) -> `create_reminder` [periods=['morning']]; Levothyroxine (None) -> `needs_review` [verify=true]

### 5B. Honest Remaining Real Failures & Regressions (Fine-Tuned Model)

### `hold_35_caregiver_mixed` (`caregiver_mixed_active_past` — Base `1.000` → Fine-Tuned `0.962`)
- **Base failure tags:** pass
- **Fine-Tuned failure tags:** `missed_explicit_time`
- **Document type / date:** GT=`caregiver_note` / `2026-12-16` | Base=`caregiver_note` / `2026-12-16` | Fine-Tuned=`caregiver_note` / `2026-12-16`
- **GT medications:** Rosuvastatin (5 mg) -> `log_history_event` [rep=08:15]; Pantoprazole (20 mg) -> `create_reminder` [periods=['bedtime'], times=['21:30']]
- **Base predicted:** Rosuvastatin (5 mg) -> `log_history_event` [rep=08:15]; Pantoprazole (20 mg) -> `create_reminder` [periods=['bedtime'], times=['21:30']]
- **Fine-Tuned predicted:** Rosuvastatin (5 mg) -> `log_history_event` [rep=08:15]; Pantoprazole (20 mg) -> `create_reminder` [periods=['bedtime'], times=['21:50']]

## 6. Key Findings, Honest Limitations & Stage 2 Decision

- **Safety & Agentic Judgment Gains:** Halo SFT moved Prediction-side False Reminder Rate from **9.8% → 0.0%**, Ineligible-Case Leakage from **11.3% → 0.0%**, Safety Abstention Recall from **52.9% → 100.0%**, and Strict Schema Validity from **97.1% → 100.0%**.
- **Latency & Conciseness:** Mean end-to-end inference latency moved from `21.06s` (mean `675` tokens) to `13.65s` (mean `465` tokens) on the same Modal H100 stack.
- **Real Failure Mode & Safety Guardrail Rationale:** End-to-end image evaluation still exhibited `1` imperfect case(s): `hold_35_caregiver_mixed` (missed_explicit_time) (including `1` regression(s) vs. Base). In the unseen text-only diagnostic wrapper, Fine-Tuned SFT showed minor modality-shift drift (`schedule_normalization_error` on `diag15_105_discharge_hold`, `diag15_107_pill_bottle`; schedule normalization `94.9%` vs. `100.0%` on image). This reinforces why the web app enforces a side-by-side zoomable photo + verbatim `source_quote` Review screen with an explicit user confirmation gate before activating reminders.
- **Generalization Caveat:** Although this 69-case holdout has zero patient, clinic, image, or text overlap with `train`/`validation`, its diagnostic slice (`simulated_phone_photos`) uses camera-degraded simulated captures rather than exclusively physical human-taken phone photos; physical-photo evaluation remains important before any real-world deployment.
- **Stage 2 Stretch (Halo VLM SMPO) Decision:** Deferred (`[~]`). Stage 1 Halo SFT already reached `0.0%` False Reminder Rate, `0.0%` Ineligible Leakage, `100.0%` Safety Abstention Recall, and `100.0%` Hold-vs-Discontinued Accuracy on the 69-case holdout, leaving no systematic preference-ranking error cluster to justify extra Stage 2 compute on v1. `ml/train.py --method smpo` remains wired and ready for v2 hard-negative / physical-photo preference rounds.
