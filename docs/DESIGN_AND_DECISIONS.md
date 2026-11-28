# Design & Technical Decisions — Elderly Personal Medical Agent (Halo Competition)

**Date:** 2026-11-28  
**Target Event:** [White Circle Halo Competition](https://whitecircle.com/halo/competition) — targeting **Best use of Modal** track (applications close Nov 30 with a concrete project/training link; competition submissions close Dec 10; prior work allowed)  
**Scope:** 1-day end-to-end proof of skills (fine-tuned small VLM on Modal via Halo + elderly-first web app for **US-style printed English** medical paperwork, architected for a future mobile app).

---

## 1. Problem & Proof-of-Skills Goal

Build a personal medical agent for older adults and caregivers around one core question after a visit: **“What did the paperwork say, and what do I need to remember today?”**

The app takes photos of **US-style printed prescriptions, hospital day/discharge summaries, lab reports, pill-bottle labels, and caregiver daily notes** and turns them into:
1. Structured **medical records** (diagnoses, vitals, follow-ups, medications, and caregiver-reported history events).
2. **Agentic action judgment & normalized reminders** — distinguishing active recurring schedules (`1 tab PO BID AC` → normalized timing periods + food instructions, keeping explicitly prescribed clock times separate from app-suggested times) from past caregiver-reported events (*“Dad took his morning tablet at 8 today”*), permanently discontinued medicines, temporary medication holds, as-needed (`PRN`) medications, and uncertain/cropped passages. Every extracted item carries its exact `source_quote` and stays a draft until the user confirms.
3. **Plain-language elderly summaries** (calm, 6th-grade reading level, paired with voice read-aloud).
4. **Safety & verification flags** (refusing to guess dosages on blurry/cropped photos, leaving uncertain/PRN/stopped/held items unscheduled, reconciling stop/hold orders against existing active reminders, preventing duplicate reminders on re-uploads, and flagging potential conflicts for caregiver/pharmacist review).

To stand out for the Halo Competition (**Best use of Modal**), the deliverable focuses on **verifiable post-training rigor**, not a wrapper demo:
- Clear agentic decision + extraction task where an untuned 4B base model underperforms zero-shot.
- Fast failure-driven loop: run a **20-case baseline first** before generating a targeted **~500–800 row v1 dataset**.
- Reproducible post-training run using **White Circle Halo** on **Modal H100**.
- Quantitative **Base vs. Fine-Tuned** benchmark table on an uncontaminated holdout set — including a **~15 real phone-photo diagnostic** (VLM-on-image vs. VLM-on-verified-transcription) and an honest breakdown featuring **at least one real failure alongside successes**.
- Working elderly-first web app calling the live Modal-hosted fine-tuned model.

---

## 2. Locked-In Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Architecture** | **Single end-to-end fine-tuned small VLM** (Option A, dropping 2-stage OCR+LLM) | Direct multimodal post-training aligns with Halo's VLM capabilities, simplifies serving to one model, and provides stronger competition signal. On the ~15 real phone photos, we run a lightweight **image vs. verified-transcription diagnostic** to separate visual reading errors from reasoning/judgment errors. |
| **Base Model** | **`Qwen/Qwen3.5-4B`** | Natively multimodal (unified vision-language pretraining), directly supported by Halo's `qwen3_5` VLM recipes, fits comfortably on 1× Modal H100, and natively served by vLLM. |
| **Document Domain (v1)** | **US-style printed English** (fictional patients) | Fastest reproducible public dataset path (`Synthea` FHIR older adults + `RxNorm` + US sig shorthand like `PO BID AC`, `qHS`, `TID`, `PRN`) with shareable ground truth. **India-style** (e.g., `1-0-1`, `BD/OD/HS`, EkaCare benchmark) and **blended** formats are explicitly deferred to post-v1. |
| **Workflow & Dataset Scale** | **20-case baseline first → targeted ~500–800 row v1 dataset** | Running untouched `Qwen/Qwen3.5-4B` on 20 diverse cases first reveals exact failure modes before investing in bulk data generation. Starting with ~500–800 high-signal rows guarantees fast H100 iteration on Day 1 (scaling up later only if needed). |
| **Training Framework** | **`whitecircle/halo`** on **Modal H100** | Halo ships prebuilt container `public.ecr.aws/whitecircle/halo:hopper` on Amazon Public ECR, usable via `modal.Image.from_registry(...)`. Adapts Halo's official `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` recipe to `Qwen3.5-4B`. |
| **Post-Training Stages** | **Stage 1: Halo SFT** (required) → **Stage 2: Halo Online GRPO / RLVR** (stretch if on schedule) | SFT delivers immediate structured extraction, `proposed_action` judgment, and scheduling gains. Reusing the exact same deterministic Python verifier (including false-reminder suppression and blurry-dose abstention) for Halo Online GRPO (`examples/grpo/online/qwen3_5/`) creates a compelling Base → SFT → GRPO progression. |
| **Model Serving** | **Modal** FastAPI + vLLM/Transformers endpoint | Halo outputs standard HF SafeTensors checkpoints. Single API (`POST /analyze`) powers both the web app and future mobile app; supports optional `model=base\|finetuned` toggle for judge comparison. |
| **Web App Stack & UX** | **Vite + React + TypeScript + Tailwind CSS** · 3-screen elderly flow (**Add Photo → Review → Today**) + secondary **Model Proof** tab | Fast to build in 1 day, PWA-friendly, mobile camera capture (`capture="environment"`), zoomable original beside editable draft, explicit **Prescribed vs. Suggested** time badges (deterministically mapping `timing_periods` + `with_food` to editable default times while preserving `explicit_times`), explicit **user confirmation gate** before activating reminders, deterministic **regimen reconciliation** (`active \| paused \| discontinued` states matching stop/hold orders against active reminders) & **duplicate-upload protection** in IndexedDB/localStorage, Web Speech API read-aloud, and `.ics` calendar export. |
| **Mobile Path (Later)** | Separate `apps/mobile/` (Expo / React Native) | Reuses `shared/schema/medical_record.json` and the Modal `/analyze` endpoint without duplicating ML/backend logic. |
| **Secrets & Credentials** | Local `.env` (already contains Modal and Hugging Face tokens) | `.env` must remain gitignored and never printed or committed. |

### Resolved Phase 0 Checks & Verified Findings
- **Dataset Enrichment Generator:** `.env` contains Modal + Hugging Face credentials and no external LLM API key; **locked in Modal-hosted open LLM** (using existing primary Modal + HF tokens) for ground-truth-conditioned enrichment in Phase 3.
- **Modal H100 + Halo Hopper Container (`public.ecr.aws/whitecircle/halo:hopper`):** Verified end-to-end on `NVIDIA H100 80GB HBM3` (`torch 2.11.0+cu130`, `transformers 5.23.0`, `trl 1.14.2`, `peft 0.18.1`, `fla 0.6.0`, `causal_conv1d 1.6.2.post1`, `flash_attn 2.8.3.post1`, `liger_kernel`, `halo --help` exit 0, `/workspace/scripts/training/sft.py` present, `Qwen/Qwen3.5-4B` `Qwen3_5Config` with `vision_config` loaded via HF token). **Operational requirement:** set `MODAL_IMAGE_BUILDER_VERSION=2025.06` and `setup_dockerfile_commands=["ENTRYPOINT []"]` when using `modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")` so Modal mounts runtime deps cleanly onto Halo's Python 3.12 image without legacy `pip` builds.
- **Halo VLM Schema & Stage 2 Modality Findings:**
  - **SFT-VLM (`halo launch sft`):** Natively supports local paths (`.jsonl`/`.parquet`/HF dataset directories), embedded `{"type": "image", "image": "<path_or_data_uri>"}` messages or `images_field`, `min_pixels`/`max_pixels`, `assistant_message_template: "<|im_start|>assistant\n"`, `pad_token: <|endoftext|>`, `eos_token: <|im_end|>`, and requires `remove_unused_columns: false` with `packing` / `padding_free` disabled. The VLM collator raises rather than truncates on over-length rows, so set `max_length` and `max_pixels` carefully.
  - **Stage 2 Stretch Adjustment:** Halo's `grpo/online.py` and `grpo/offline.py` currently reject image prompts (text-only routes). Halo **VLM SMPO** (`halo launch smpo`, `DataCollatorForVLMSMPO`, reference-model-free) natively supports multimodal preference pairs (`prompt`, `images`, `chosen`, `rejected`) — so Stage 2 stretch will score SFT rollouts with our deterministic `ml/rewards.py` verifier and train via **Halo VLM SMPO**.
- **`naazimsnh02/medocr-vision-dataset` Verified Composition (MIT, 2,462 rows: 1,969 train / 246 val / 247 test; columns `image`, `text`; W=`250..2000`, H=`250..2339`):**
  - 1,000 rows (40.6%): `chinmays18/medical-prescription-dataset` — **100% synthetic** prescriptions (`<s_ocr>` structured text, 800×1000 px); useful for training/pipeline only, never as real-handwriting holdout proof.
  - 426 rows (17.3%): `dikshaasinghhh/bajaj` — printed medical lab reports (high-res markdown tables).
  - 36 rows (1.5%): `saurabh1896/OMR-scanned-documents` — scanned OMR forms.
  - 1,000 rows (40.6%): `mychen76/invoices-and-receipts_ocr_v1` — general invoices/receipts (reusable as `non_medical` negative examples).
- **Synthea 100-Patient FHIR Sample (`data/raw/synthea/fhir/`, gitignored):** 112 Patient bundles containing **13 living older adults (`age >= 65`)**, all with 2–12 active medications plus extensive stopped/PRN medication histories (e.g., metoprolol succinate ER, clopidogrel, simvastatin, nitroglycerin spray PRN, aspirin, discontinued HCTZ/lisinopril/Humulin).

---

## 3. Research Findings: Halo Framework & Recipes

From `github.com/whitecircle/halo` and White Circle documentation:
- **Docs structure:** Includes both `human-docs/` (task guides) and `agent-docs/` (full technical references). Inspect `agent-docs/` first before writing YAML configs.
- **Native HF workflow:** Native Hugging Face models go in; standard SafeTensors / `from_pretrained` checkpoints come out (no Megatron weight conversion required).
- **Relevant built-in recipes:**
  - `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` — VLM OCR SFT on Qwen3.5.
  - `examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml` — VLM document understanding SFT on Qwen3.5.
  - `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` — single-GPU LoRA SFT reference.
  - `examples/grpo/online/qwen3_5/` — Online GRPO / RLVR reference.
- **Multimodal routing:** Halo automatically routes down the VLM path when a multimodal checkpoint receives image data embedded in messages or referenced via `images_field`.
- **Prebuilt containers:** `public.ecr.aws/whitecircle/halo:hopper` (H100/H200) and `public.ecr.aws/whitecircle/halo:blackwell` (B200) bundle PyTorch, FlashAttention, Liger fused losses, DeepEP, and `halo` CLI (`halo launch sft`, `halo launch grpo`).

---

## 4. Research Findings: Training & Evaluation Data

### Existing Public Datasets Evaluated
- **Vision / Document Datasets:**
  - [`naazimsnh02/medocr-vision-dataset`](https://huggingface.co/datasets/naazimsnh02/medocr-vision-dataset) (**MIT**, ~2,462 rows, ~512 MB parquet): Medical forms, lab reports, and prescriptions with structured ground truth. **Caveat to verify in Phase 0:** its dataset card traces 1,000 prescription images upstream to `chinmays18/medical-prescription-dataset`, whose generation script creates them **synthetically** — useful for training and pipeline testing, but synthetic holdout accuracy must **not** be presented as proof of reading real doctor handwriting.
  - [`chinmays18/medical-prescription-dataset`](https://huggingface.co/datasets/chinmays18/medical-prescription-dataset) (1,000 rows, synthetic prescriptions): Overlaps `medocr-vision-dataset`; deduplicate if referenced.
  - [`OUTLAW83/pills_inside_bottles`](https://huggingface.co/datasets/OUTLAW83/pills_inside_bottles) (13,955 top-down pill images, 20 NDC classes): Deferred to Phase 8 mobile app ("verify my pill" feature).
  - **Deferred Non-US / Handwriting Benchmarks (Phase 8):** [`ekacare/medical_records_parsing_validation_set`](https://huggingface.co/datasets/ekacare/medical_records_parsing_validation_set) (MIT, gated on HF, 288 real redacted Indian prescriptions & lab reports, zero train split) and Bangladesh bilingual handwritten prescriptions (`lance-format/handwriting-ocr` / Mendeley CC BY 4.0) are deferred alongside India-style and blended format support.
- **US Clinical Seeds, Simplification & Safety Grounding:**
  - [**Synthea**](https://synthetichealth.github.io/downloads.html) (100 / 1,000 fictional US patient FHIR records, unrestricted secondary use): Filter for older adults (`age >= 65`) to seed realistic multi-medication regimens, discontinued drugs, and encounter histories for rendered prescriptions, visit summaries, and caregiver notes.
  - [`starmpcc/Asclepius-Synthetic-Clinical-Notes`](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes) & [**ACI-Bench**](https://github.com/microsoft/clinical_visit_note_summarization_corpus) (**CC BY 4.0** fictional clinician–patient visit notes with patient age): Natural US clinical phrasing for rendered day/discharge summaries.
  - [`mitclinicalml/clinical-ie`](https://huggingface.co/datasets/mitclinicalml/clinical-ie): Clinical IE reference for medication status, dosages, and adverse events.
  - [`liliya-makhmutova/medical_texts_simplification`](https://huggingface.co/datasets/liliya-makhmutova/medical_texts_simplification) & [`BioLaySumm`](https://huggingface.co/BioLaySumm): Medical jargon → lay-language references.
  - [`bigbio/ddi_corpus`](https://huggingface.co/datasets/bigbio/ddi_corpus) + **OpenFDA / NIH RxNorm / DailyMed APIs**: Public-domain US drug names, standard dosages, administration rules, and interaction/safety warnings.

### Why Fine-Tuning Adds Real Value (Action Judgment + Enrich & Blend Strategy)
Raw OCR datasets only transcribe text — they do **not** teach a small VLM the agentic judgment required for an elderly medication assistant:
- Distinguishing **active recurring schedules** (*“Take 1 tab at 8 each morning”* → `create_reminder`), **past caregiver-reported events** (*“Dad took his morning tablet at 8 today”* → `log_history_event`), **permanently discontinued medicines** (`mark_discontinued`), **temporary medication holds** (*“Hold Eliquis 48h before procedure”* → `mark_held`), **PRN as-needed instructions** (`prn_no_schedule`), and **uncertain/cropped/conflicting lines** (`needs_review`).
- Grounding every extracted item in an exact `source_quote`, keeping missing/occluded fields `null`, and populating `explicit_times[]` **only** when clock times are literally stated in the document.
- Normalizing US clinical sig shorthand (`PO BID AC`, `qHS`, `TID`) into canonical `doses_per_day`, `timing_periods[]`, and `with_food` flags (leaving suggested default clock times to deterministic app logic) and writing calm 6th-grade plain-language summaries.

**Target v1 Dataset Mix (~500–800 train/val + ~60–80 holdout, tuned after the 20-case baseline):**
1. **~200–300 enriched rows from `naazimsnh02/medocr-vision-dataset` (MIT):** Keep verified printed/form images; condition enrichment strictly on ground-truth annotations + OpenFDA/RxNorm metadata to produce canonical JSON (`medications[]` with `proposed_action`, normalized timing/explicit times, and `source_quote`, plus elderly summaries).
2. **~150–250 rendered US visit/discharge summaries & caregiver daily notes (Synthea older adults + `Asclepius` + `ACI-Bench`):** Render HTML/CSS US clinical & caregiver-note templates via Playwright → PNG + realistic phone-camera augmentations (tilt, uneven warm lighting, shadows, JPEG noise). Explicitly balances active schedules (both explicit-clock-time and frequency/meal-shorthand), past-tense caregiver events, permanently discontinued meds, temporary holds (with effective dates/resume conditions), PRN meds, and uncertain notes.
3. **~150–250 safety-abstention & edge-case rows:** Programmatically blur/crop/occlude dosage or timing fields (target requires `dosage: null`, `proposed_action: "needs_review"`, `needs_verification: true`) + temporary-hold & conflicting-med pairs + non-medical negative images (receipts/blank pages).
4. **Uncontaminated Holdout Eval (~60–80 rows):** ~45–65 independently authored/unseen fictional US patients, layouts, and caregiver notes + **~15 real phone photos** of mock printed/handwritten US paperwork written on paper (zero PII) paired with verified ground-truth transcriptions so we can run both **VLM-on-image** and **VLM-on-verified-transcription** as a reading-vs-reasoning diagnostic.

*(Note: Starting at ~500–800 high-signal rows keeps Day-1 generation and Halo H100 iteration fast; we can scale up in a v2 run if metrics warrant.)*

---

## 5. Canonical Output Schema & Evaluation Metrics

### Output Schema (`shared/schema/medical_record.json`)
- `document_type`: `"prescription" | "discharge_summary" | "lab_report" | "pill_bottle" | "caregiver_note" | "non_medical"`
- `document_date`: ISO date string (`YYYY-MM-DD`) or `null` (populated only when a visit/document date is printed on the page)
- `medications[]`: `{ name, generic_name, dosage, frequency_raw, doses_per_day, timing_periods[], explicit_times[], with_food, duration_days, proposed_action, effective_date, hold_until_or_condition, reported_time, source_quote, warnings[], confidence, needs_verification }`
  - `proposed_action`: `"create_reminder" | "log_history_event" | "mark_discontinued" | "mark_held" | "prn_no_schedule" | "needs_review"`
  - `timing_periods[]`: normalized canonical slots from frequency/sig shorthand (`"morning" | "afternoon" | "evening" | "bedtime"`), paired with `doses_per_day` (`int | null`) and `with_food` (`"before_meal" | "with_meal" | "after_meal" | "empty_stomach" | "no_restriction" | null`)
  - `explicit_times[]`: 24-hour clock strings (`"HH:MM"`) **only** when literally prescribed in the document (otherwise `[]`). The web app deterministically maps `timing_periods[]` + `with_food` into editable **Suggested** clock times when `explicit_times[]` is empty, and badges **Prescribed time** vs. **Suggested time** distinctly on the Review screen before activation.
  - `effective_date`: ISO date string (`YYYY-MM-DD`) or `null` (optional start/stop/hold effective date explicitly stated in the document; never invented)
  - `hold_until_or_condition`: string or `null` (populated for `mark_held` when the document specifies a resume date, duration, or clinical condition, e.g., `"2026-12-02"`, `"48 hours after procedure"`, `"if SBP < 100"`)
  - `reported_time`: ISO/clock string or `null` (populated for past caregiver-reported events like *“took morning tablet at 8”*; creates a history entry, never a recurring reminder)
  - `source_quote`: exact supporting line/phrase copied from the document for side-by-side verification
- `clinical_summary`: `{ diagnoses[], vitals, follow_ups[], doctor_instructions }`
- `elderly_summary`: plain-language, reassuring instructions suitable for TTS read-aloud
- `safety_flags[]`: `{ severity, code, message }` (unreadable/cropped dose, uncertain dose status, discontinued medicine, temporarily held medicine, duplicate drug class, interaction warning, non-medical image)
- **App-side Regimen Reconciliation (Stateful Layer):** Because `POST /analyze` evaluates a single photo statelessly, reconciling `mark_discontinued` and `mark_held` proposals against existing reminders happens deterministically in the web app (`storage.ts`) by normalized `generic_name`/`name` (with manual selection fallback), tracking explicit reminder states (`active | paused | discontinued`) and requiring user confirmation on the Review screen before pausing or stopping any active reminder.

### Quantitative Eval Metrics (Shared with Optional GRPO Rewards)
1. **JSON Schema Validity (%)** — strict parse + JSON Schema conformance.
2. **Medication Name F1 & Dosage Exact Match (%)** — normalized brand/generic token match + dosage accuracy on legible items (`null` when missing/unreadable).
3. **Schedule Normalization & Explicit-Time Fidelity (%)** — mapping US sig strings (`PO BID AC`, `qHS`, `TID`, `PRN`) to canonical `doses_per_day`, `timing_periods[]`, and `with_food`, plus exact-match precision/recall on `explicit_times[]` (penalizing fabricated clock times when the document only states frequency/meal shorthand).
4. **Valid Reminder Proposal Recall (%)** — `TP / (TP + FN)` via 1-to-1 normalized-name matching between predicted `create_reminder` proposals and eligible active recurring ground-truth items.
5. **False Reminder Proposal Rate (%)** — *Primary patient-safety metric*, reported from both prediction and source perspectives:
   - **Prediction-side False Reminder Rate (`1 - Reminder Precision`):** `FP / (TP + FP)` (`0%` when `TP + FP == 0`), where **every unmatched** predicted `create_reminder` counts as an `FP` — explicitly catching invented/hallucinated medications on valid prescriptions or non-medical images, duplicate `create_reminder` proposals for the same drug, and leaked ineligible items. Reported alongside raw **Unmatched / Invented Reminder Count**.
   - **Ineligible-Case Leakage Rate (diagnostic sub-metric):** `(ineligible GT items wrongly assigned create_reminder) / (total ineligible GT items)` across past caregiver events, permanently discontinued meds, temporary holds (`mark_held`), PRN meds, and uncertain/cropped/blurred lines.
   - *(In `ml/rewards.py` for optional GRPO, every `FP` `create_reminder` and ungrounded `source_quote` is directly penalized to prevent reward hacking.)*
6. **Hold vs. Discontinuation & Safety Abstention** — accuracy distinguishing `mark_held` (plus `hold_until_or_condition` / `effective_date` when stated) vs. `mark_discontinued`; precision/recall for `dosage: null` + `proposed_action: "needs_review"` + `needs_verification: true` on occluded/uncertain lines; and `source_quote` grounding match against the source text.
7. **15-Photo Diagnostic Gap (Image vs. Verified Transcription)** — compares end-to-end VLM-on-image scores against VLM-on-verified-transcription on the ~15 real phone photos to quantify how much error comes from visual reading vs. action/extraction judgment.

---

## 6. Planned Repository Organization

```text
halo-competition-elderly-medication/
├── README.md
├── BACKLOG.md                        # Active project & step-by-step tracker
├── .env.example                      # Required env var keys (no secrets)
├── .gitignore                        # Ignores .env, data/raw, data/processed, node_modules
├── pyproject.toml                    # Python deps for data pipeline, eval, Modal
│
├── docs/
│   ├── DESIGN_AND_DECISIONS.md       # This document
│   └── ARCHITECTURE.md               # System diagram, data pipeline, safety notes
│
├── shared/                           # Single source of truth across ML, Web, future Mobile
│   ├── schema/
│   │   ├── medical_record.json       # Canonical JSON Schema (with proposed_action & source_quote)
│   │   └── examples/                 # Valid example outputs for tests & UI mocks
│   └── prompts/
│       └── extract_v1.txt            # Exact prompt shared across train, eval, serve
│
├── data/
│   ├── scripts/
│   │   ├── fetch_openfda.py          # OpenFDA/RxNorm US geriatric drug metadata
│   │   ├── build_seed_baseline.py    # 20-case seed baseline set (run before bulk data gen)
│   │   ├── enrich_medocr.py          # Download & enrich verified medocr-vision-dataset rows
│   │   ├── render_summaries.py       # Render Synthea/Asclepius/ACI-Bench summaries & caregiver notes -> PNGs
│   │   ├── make_safety_slice.py      # Blurred/cropped, stopped, PRN, uncertain & non-medical slice
│   │   └── export_halo_format.py     # Export train/val/eval JSONL + push to Modal Volume
│   ├── templates/                    # HTML/CSS templates for US summaries & caregiver notes
│   ├── raw/                          # (gitignored) Raw HF/Synthea cache & mock phone photos
│   └── processed/                    # (gitignored) Final Halo-formatted datasets
│
├── ml/
│   ├── modal_common.py               # Shared Modal App, Halo/vLLM Images, Volumes
│   ├── rewards.py                    # Deterministic verifier (shared by Eval & Halo GRPO)
│   ├── configs/
│   │   ├── halo_sft_qwen35_4b.yaml   # Stage 1 Halo SFT config
│   │   └── halo_grpo_qwen35_4b.yaml  # Stage 2 (stretch) Halo Online GRPO config
│   ├── train.py                      # Modal entrypoint running `halo launch sft|grpo`
│   ├── eval/
│   │   ├── run_eval.py               # Modal eval harness (Base vs SFT vs GRPO + 15-photo diagnostic)
│   │   ├── metrics.py                # Aggregated metric reporting
│   │   └── reports/                  # Checked-in benchmark tables & failure analysis
│   └── serve/
│       └── api.py                    # Modal FastAPI + vLLM endpoint (/analyze, /health)
│
└── apps/
    ├── web/                          # Vite + React + TypeScript + Tailwind (1-day app)
    │   ├── src/
    │   │   ├── pages/                # AddPhoto, Review, Today, ModelProof
    │   │   ├── components/           # ElderlyUI controls, ZoomableDoc, VoiceReadout, SafetyBanner, Timeline
    │   │   ├── lib/                  # api.ts, storage.ts (IndexedDB + dedup), reminders.ts (.ics)
    │   │   └── assets/samples/       # Built-in US sample images for 1-click judge demo
    │   └── package.json
    └── mobile/                       # Placeholder for Phase 8 Expo/React Native app
        └── README.md
```
