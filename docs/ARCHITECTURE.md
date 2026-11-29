# System Architecture — ClearMed Companion (Elderly Personal Medical Agent)

This document describes the end-to-end architecture connecting our canonical schema, targeted v1 data pipeline, White Circle Halo post-training on Modal H100, two-tier Modal serving API, and client-side elderly safety layer.

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
  subgraph Shared["Single Source of Truth (shared/)"]
    SCHEMA["shared/schema/medical_record.json<br/>Draft 2020-12 JSON Schema"]
    PROMPT["shared/prompts/extract_v1.txt<br/>Action Judgment + Grounding Prompt"]
  end

  subgraph DataPipeline["Targeted v1 Data Pipeline (data/scripts/)"]
    OPENFDA["OpenFDA & NIH RxNorm Cache<br/>54 geriatric drugs + 14 conflict pairs"]
    MEDOCR["MedOCR train/val only (203 rows)<br/>Rx, lab reports, non-medical receipts"]
    SYNTHEA["Synthea age>=65 + HTML/CSS Renders (220)<br/>Camera tilt, shadows, glare, JPEG noise"]
    SAFETY["Programmatic Safety Slice (200)<br/>Glare bottles, blur/crop, holds, stops, PRN"]
    EXPORT["export_halo_format.py<br/>100% Schema + Self-Reward + Zero-Leakage Gates"]
    OPENFDA --> MEDOCR & SYNTHEA & SAFETY
    MEDOCR & SYNTHEA & SAFETY --> EXPORT
  end

  subgraph ModalCloud["Modal Cloud Infrastructure"]
    VOL_DATA[("Modal Volume<br/>elderly-med-datasets:/v1")]
    TRAIN["ml/train.py (1× H100 80GB)<br/>public.ecr.aws/whitecircle/halo:hopper<br/>halo launch sft (bf16 + Liger + FA2 + FLA)"]
    VOL_CKPT[("Modal Volume<br/>elderly-med-checkpoints:/qwen35-4b-sft-v1")]
    EVAL["ml/eval/run_eval.py (1× H100 80GB)<br/>ml/rewards.py deterministic scorer<br/>69 holdout + 15-photo image-vs-text"]
    API_CPU["ml/serve/api.py :: web_api (CPU ASGI)<br/>CORS · EXIF/alpha prep · 25MP/15MB caps<br/>TTL /health probe · JSON Schema validation"]
    API_GPU["ml/serve/api.py :: MedicalVlmInference (H100)<br/>Parameterized: finetuned | base<br/>Concurrent POST /compare"]
    VOL_DATA --> TRAIN --> VOL_CKPT
    VOL_CKPT --> EVAL
    VOL_CKPT --> API_GPU
    API_CPU <--> API_GPU
  end

  subgraph ClientLayer["Elderly-First Client Layer (apps/web/ & future apps/mobile/)"]
    ADD["Add Photo<br/>Camera capture + SHA-256 pre-hash + 5 US demos"]
    REV["Side-by-Side Review<br/>Zoomable photo + source_quote + Prescribed/Suggested badges<br/>Safety gate + Brand/Generic reconciliation + Modal confirm"]
    TODAY["Today & History<br/>Morning/Afternoon/Evening/Bedtime + Paused/On Hold<br/>Discontinued + PRN + Caregiver History + .ics + Alerts + TTS"]
    PROOF["Model Proof<br/>Checked-in 69-case & 15-photo tables + Live /compare"]
    STORE[("IndexedDB + localStorage<br/>active | paused | discontinued states<br/>SHA-256 duplicate-upload index")]
    ADD --> REV --> TODAY
    REV <--> STORE
    TODAY <--> STORE
    ADD & PROOF <--> API_CPU
  end

  SCHEMA --> EXPORT & EVAL & API_CPU & REV
  PROMPT --> EXPORT & TRAIN & EVAL & API_CPU
  EXPORT --> VOL_DATA
```

---

## 2. Shared Contract (`shared/`)

Every stage — synthetic enrichment, Halo SFT, deterministic evaluation, FastAPI response validation, the React web app, and the future Expo mobile app — consumes the exact same contract:

- **Schema:** [`shared/schema/medical_record.json`](../shared/schema/medical_record.json)
  - `document_type`: `prescription | discharge_summary | lab_report | pill_bottle | caregiver_note | non_medical`
  - `document_date`: ISO `YYYY-MM-DD` or `null` (strictly `null` when no date is printed)
  - `medications[]`: structured drug name, `generic_name`, `dosage` (`null` when unreadable/cropped), `frequency_raw`, `doses_per_day`, `timing_periods[]`, `explicit_times[]` (strictly literal clock times only), `with_food`, `duration_days`, `proposed_action` (`create_reminder | log_history_event | mark_discontinued | mark_held | prn_no_schedule | needs_review`), `effective_date`, `hold_until_or_condition`, `reported_time`, verbatim `source_quote`, `warnings[]`, `confidence`, `needs_verification`
  - `clinical_summary`, `elderly_summary` (calm 6th-grade reading level for TTS), and typed `safety_flags[]`
- **Prompt:** [`shared/prompts/extract_v1.txt`](../shared/prompts/extract_v1.txt)
- **Deterministic Verifier:** [`ml/rewards.py`](../ml/rewards.py) scores strict JSON/schema validity, drug name F1, dosage exact match + null-hallucination count, sig normalization, explicit-time fidelity, 1-to-1 matched Valid Reminder Recall, Prediction-Side False Reminder Rate (`FP / (TP + FP)` counting all unmatched/invented/duplicate/leaked `create_reminder` calls), Ineligible-Case Leakage Rate, Hold vs. Discontinued accuracy, Safety Abstention P/R, and `source_quote` grounding.

---

## 3. Data Pipeline & Zero-Leakage Gates

1. **Failure-Driven Iteration:** We first ran untouched `Qwen/Qwen3.5-4B` over a 20-case seed set ([`ml/eval/reports/baseline_20.md`](../ml/eval/reports/baseline_20.md)), identifying concrete failure modes (glare-occluded insulin leaking into `create_reminder`, PRN over-abstention, caregiver `reported_time` leaking into `explicit_times`, non-medical `document_date` hallucination) before building v1 training data.
2. **Targeted v1 Corpus (`623` train/val rows: `560` train / `63` val):**
   - `203` enriched rows strictly from `naazimsnh02/medocr-vision-dataset` `train`/`validation` splits (`test` split strictly excluded)
   - `220` HTML/CSS + PIL rendered US summaries and caregiver notes seeded from Synthea older adults (`age >= 65`) + OpenFDA/RxNorm (`54` geriatric drugs)
   - `200` programmatic safety/edge-case rows (glare pill bottles, blurred/cropped prescriptions, duplicate-class conflicts, uncertain caregiver notes, hold-vs-stop contrasts, PRN contrasts, non-medical receipts)
3. **Uncontaminated Holdout (`69` rows):**
   - `50` independently authored unseen US patients/layouts + `4` untouched MedOCR `test`-split real documents + `15` camera-degraded simulated phone-photo diagnostic cases paired with verified ground-truth transcriptions.
4. **Automated Export Gates (`data/scripts/export_halo_format.py`):**
   - 100% JSON Schema conformance
   - 100% self-reward (`score_prediction(gt, gt) >= 0.99`)
   - Vision + text token ceiling check (`max <= 5,271` vs. `max_length: 8192`) so Halo's non-truncating VLM collator drops `0` rows
   - Zero image SHA-256 overlap, zero normalized text overlap, and zero holdout patient overlap across splits

---

## 4. White Circle Halo Post-Training on Modal H100

- **Container & Image (`ml/modal_common.py`):** Built directly from `public.ecr.aws/whitecircle/halo:hopper` using `MODAL_IMAGE_BUILDER_VERSION=2025.06` and `setup_dockerfile_commands=["ENTRYPOINT []"]`, layering `tilelang` (`--no-deps`) to satisfy `fla==0.6.0`'s Hopper SM90 backward guard (`fla#640`).
- **Recipe (`ml/configs/halo_sft_qwen35_4b.yaml`):** Full `bf16` VLM SFT on `Qwen/Qwen3.5-4B` using Halo `AdamWBF16`, Liger fused kernels, FlashAttention-2, `min_pixels=200704`, `max_pixels=1638400`, `max_length=8192`, `lr=5e-6`, cosine schedule, `eval_steps=35`, `load_best_model_at_end=true`.
- **Training Run (`ml/train.py`):** 3 epochs / 210 steps in `898.2s` on `1× NVIDIA H100 80GB HBM3`. Train loss `0.483 → 0.00081`; monotonic validation loss `0.0283 → 0.00460` at step 210. Exported `8,677 MB` SafeTensors + processor directly to Modal Volume `elderly-med-checkpoints` under `/qwen35-4b-sft-v1` (mounted at `/checkpoints/qwen35-4b-sft-v1`).
- **Processor & Kernel Parity:** Both `ml/eval/run_eval.py` and `ml/serve/api.py` import `halo` prior to loading `Qwen/Qwen3.5-4B` (binding FLA/Triton GatedDeltaNet kernels) and enforce identical `min_pixels`/`max_pixels` image preprocessing.

---

## 5. Two-Tier Modal Serverless Serving (`ml/serve/api.py`)

To avoid waking an H100 GPU for health checks, bad uploads, or static CORS preflights, serving is split across two Modal tiers:

1. **CPU FastAPI Gateway (`web_api`, `cpu=1.0`, `memory=2048`, `@modal.concurrent(max_inputs=32)`):**
   - `GET /health`: Async lock-guarded TTL-cached (60s) Volume checkpoint probe — responds in milliseconds without touching GPU containers.
   - Upload hardening: 15 MB streaming cap, 25 MP Pillow decompression-bomb cap, bounded worker-thread EXIF transposition and RGBA-to-white alpha flattening, SHA-256 hashing.
   - Schema validation: Every model output passes `ml/rewards.py` (`parse_model_output` + `validate_record_schema`), returning `{record, validation, metadata}`.
2. **Parameterized H100 Worker (`MedicalVlmInference`, `gpu="H100"`, `scaledown_window=30`):**
   - Parameterized by `model_key` (`finetuned` or `base`) so Modal keeps separate warm pools and supports concurrent `POST /compare` execution (`asyncio.gather`) returning a structured `ComparisonSummary` with `action_differences` and `changed_fields`.
- **Static Web Hosting (`ml/serve/web.py`, `cpu=0.5`, `memory=512`):** Serves the compiled Vite production bundle (`apps/web/dist/`) directly over Modal HTTPS (`https://curious1n--elderly-medical-agent-web.us-east.modal.run`) with SPA fallback and zero GPU allocation, alongside an optional GitHub Pages CI workflow (`.github/workflows/deploy-web.yml`).
- **Least-privilege secrets:** GPU workers receive `HF_TOKEN` only (never `WANDB_API_KEY` or Modal admin tokens); the static web container needs zero secrets.

---

## 6. Client-Side Stateful Safety & Accessibility Layer (`apps/web/`)

Because `POST /analyze` is intentionally stateless (evaluating one photo at a time), all stateful regimen safety logic runs deterministically in the browser:

- **Prescribed vs. Suggested Time Separation (`src/lib/schedule.ts`):** Literal `explicit_times[]` are badged **Prescribed time**; frequency/meal shorthand (`timing_periods[]` + `with_food`) is deterministically mapped to editable default clock times badged **Suggested time — adjust to your routine**.
- **Deterministic Brand/Generic Reconciliation (`src/lib/reconciliation.ts`):** Matches incoming `mark_held` and `mark_discontinued` orders against existing `active` (and `paused` for stops) reminders across US brand/generic aliases (e.g., `Jardiance ↔ empagliflozin`, `Lasix ↔ furosemide`) and parenthetical generics. **Clinical Safety Invariant:** Only a single unambiguous exact drug match is auto-selected; shared class prefixes (`insulin`, `vitamin`, electrolytes) never trigger partial cross-drug auto-matches (preventing stopping basal `Lantus` when mealtime `Humalog` is stopped). Manual selection fallback is always provided.
- **Explicit Confirmation & Verification Gates (`src/pages/ReviewPage.tsx`, `src/components/ConfirmDialog.tsx`):**
  - Any `needs_review` entry, `dosage: null` entry, or `needs_verification: true` item is held unscheduled unless the user explicitly checks verification and supplies a verified dosage and time.
  - No reminder activates, pauses, or stops until the user confirms inside a native `<dialog>` confirmation modal.
  - `applyConfirmedDraftToState` enforces a defense-in-depth reducer check refusing to activate reminders with blank name, blank dosage, or empty time slots.
- **Duplicate-Upload Protection & Persistence (`src/lib/storage.ts`):** Client-side SHA-256 hashing (aligned with backend `metadata.image_sha256`) detects exact re-uploads immediately before hitting the API, persisted via serialized IndexedDB transactions with `localStorage` fallback.
- **Active-Only Exports & Alerts (`src/lib/reminders.ts`):** Both RFC 5545 `.ics` calendar exports and browser notifications filter strictly to `state === "active"`, guaranteeing paused and discontinued medications never fire alarms.
- **Elderly-First Accessibility (`src/index.css`):** `<meta name="text-scale" content="scale">` without overriding root `html` `font-size`, instant `A+` scaling via Tailwind v4 `--text-*` tokens, high-contrast color + icon + text badges, Forced Colors Mode support, responsive container-query tables, zoomable side-by-side photo inspection, and persistent Web Speech API Read Aloud.

---

## 7. Known Limitations & Next Steps

- **Simulated Diagnostic Captures:** The 15-photo diagnostic slice uses camera-degraded simulated captures rather than physical human-taken phone photos; physical-photo testing is required before clinical rollout.
- **US Printed English v1 Scope:** Handwritten prescriptions, non-US sig conventions (`1-0-1`, `BD/OD/HS`), and multi-language labels are deferred to Phase 8.
- **Browser Notification Scope:** In-tab Web Notifications only fire while the tab/PWA is open; `.ics` calendar export bridges mobile OS reminders until the native Expo mobile app (`apps/mobile/`) ships in Phase 8.
