# Design & Technical Decisions — Elderly Personal Medical Agent (Halo Competition)

**Date:** 2026-11-28  
**Target Event:** [White Circle Halo Competition](https://whitecircle.com/halo/competition) (applications close Nov 30; competition runs Dec 1–10; Modal is an official partner)  
**Scope:** 1-day end-to-end proof of skills (fine-tuned small VLM on Modal via Halo + elderly-first web app, architected for a future mobile app).

---

## 1. Problem & Proof-of-Skills Goal

Build a personal medical agent for elderly users that takes photos of **prescriptions, hospital day/discharge summaries, lab reports, and pill-bottle labels** and turns them into:
1. Structured **medical records** (diagnoses, vitals, follow-ups, medications).
2. Normalized **medication reminders** (converting medical shorthand like `1 tab PO BID AC` into concrete daily times and food instructions).
3. **Plain-language elderly summaries** (calm, 6th-grade reading level, paired with voice read-aloud).
4. **Safety & verification flags** (refusing to guess dosages on blurry/cropped photos and flagging potential conflicts for caregiver/pharmacist review).

To stand out for the Halo Competition, the deliverable focuses on **verifiable post-training rigor**, not a wrapper demo:
- Clear task where a small base model underperforms zero-shot.
- Reproducible post-training run using **White Circle Halo** on **Modal**.
- Quantitative **Base vs. Fine-Tuned** benchmark table on an uncontaminated holdout set (including real phone photos).
- Working elderly-first web app calling the live Modal-hosted fine-tuned model.

---

## 2. Locked-In Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Architecture** | **End-to-end fine-tuned small VLM** (Option A, dropping 2-stage OCR+LLM) | Direct multimodal post-training aligns with Halo's VLM capabilities, simplifies serving to one model, and provides stronger competition signal. |
| **Base Model** | **`Qwen/Qwen3.5-4B`** | Natively multimodal (unified vision-language pretraining), directly supported by Halo's `qwen3_5` VLM recipes, fits comfortably on 1× Modal H100, and natively served by vLLM. |
| **Training Framework** | **`whitecircle/halo`** on **Modal H100** | Halo ships prebuilt container `public.ecr.aws/whitecircle/halo:hopper` on Amazon Public ECR, usable via `modal.Image.from_registry(...)`. Adapts Halo's official `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` recipe to `Qwen3.5-4B`. |
| **Post-Training Stages** | **Stage 1: Halo SFT** (required) → **Stage 2: Halo Online GRPO / RLVR** (stretch if on schedule) | SFT delivers immediate structured extraction & scheduling gains. Reusing the exact same deterministic Python verifier for Halo Online GRPO (`examples/grpo/online/qwen3_5/`) creates a compelling Base → SFT → GRPO progression. |
| **Model Serving** | **Modal** FastAPI + vLLM/Transformers endpoint | Halo outputs standard HF SafeTensors checkpoints. Single API (`POST /analyze`) powers both the web app and future mobile app; supports optional `model=base\|finetuned` toggle for judge comparison. |
| **Web App Stack** | **Vite + React + TypeScript + Tailwind CSS** | Lightweight, fast to build in 1 day, PWA-friendly, mobile camera capture (`capture="environment"`), local IndexedDB/localStorage persistence (zero DB ops for Day 1), Web Speech API read-aloud, and `.ics` calendar export. |
| **Mobile Path (Later)** | Separate `apps/mobile/` (Expo / React Native) | Reuses `shared/schema/medical_record.json` and the Modal `/analyze` endpoint without duplicating ML/backend logic. |
| **Secrets & Credentials** | Local `.env` (already contains Modal and Hugging Face tokens) | `.env` must remain gitignored and never printed or committed. |

### Open Check Before Starting Phase 2
- **Dataset Enrichment Generator:** Confirm whether an external LLM API key is available in `.env`, or run the ground-truth-conditioned enrichment script using an open model hosted on Modal (using the existing Modal + HF tokens).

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

### Existing Hugging Face Datasets Evaluated
- **Vision / Document Datasets:**
  - [`naazimsnh02/medocr-vision-dataset`](https://huggingface.co/datasets/naazimsnh02/medocr-vision-dataset) (**MIT**, ~2,462 rows, ~512 MB parquet): Scanned and photographed prescriptions, lab reports, and medical forms (handwritten + printed) with structured ground truth. **Selected as primary image backbone.**
  - [`chinmays18/medical-prescription-dataset`](https://huggingface.co/datasets/chinmays18/medical-prescription-dataset) (1,000 rows, synthetic handwritten prescriptions with structured JSON): Partially overlaps `medocr-vision-dataset`; deduplicate if merged.
  - [`lance-format/handwriting-ocr`](https://huggingface.co/datasets/lance-format/handwriting-ocr) (derived from *Doctor's Handwritten Prescription BD*): Real messy doctor handwriting; useful as a hard handwriting eval stress test.
  - [`OUTLAW83/pills_inside_bottles`](https://huggingface.co/datasets/OUTLAW83/pills_inside_bottles) (13,955 top-down pill images, 20 NDC classes): Deferred to Phase 2 mobile app ("verify my pill" feature).
- **Clinical Text, Simplification & Safety Grounding:**
  - [`starmpcc/Asclepius-Synthetic-Clinical-Notes`](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes): Synthetic hospital discharge summaries & courses; used to render realistic day/discharge summary images.
  - [`mitclinicalml/clinical-ie`](https://huggingface.co/datasets/mitclinicalml/clinical-ie): Clinical IE for medication status, dosages, and adverse events.
  - [`liliya-makhmutova/medical_texts_simplification`](https://huggingface.co/datasets/liliya-makhmutova/medical_texts_simplification) & [`BioLaySumm`](https://huggingface.co/BioLaySumm): Medical jargon → lay-language references.
  - [`bigbio/ddi_corpus`](https://huggingface.co/datasets/bigbio/ddi_corpus) + **OpenFDA / NIH RxNorm / DailyMed APIs**: Public-domain drug names, standard dosages, administration rules, and interaction/safety warnings.

### Why Fine-Tuning Adds Real Value (Enrich + Blend Strategy)
Raw OCR datasets (`medocr-vision-dataset`) only extract text/fields — they do **not** cover reminder schedule normalization, elderly plain-language summaries, discharge summary layouts, or blurry-dose safety abstention.

**Target Dataset Mix (~2,400 train/val + ~150–200 holdout):**
1. **~1,800 enriched rows from `naazimsnh02/medocr-vision-dataset` (MIT):** Keep original prescription/lab/form images; condition enrichment strictly on ground-truth annotations + OpenFDA drug metadata to produce canonical JSON (structured records + reminder schedules + elderly summaries).
2. **~350 rendered day/discharge summaries from `Asclepius-Synthetic-Clinical-Notes`:** Render HTML/CSS clinical templates via Playwright → PNG + realistic phone-camera augmentations (tilt, uneven warm lighting, shadows, JPEG noise).
3. **~250 safety-abstention & edge-case rows:** Programmatically blur/occlude dosage fields on ~150 prescriptions (target requires `dosage: null`, `needs_verification: true`) + ~100 non-medical images (receipts/blank pages) and conflicting-med cases.
4. **Uncontaminated Holdout Eval (~150–200 rows):** Held-out split of `medocr-vision-dataset` + unseen rendered discharge summaries + **~15 real phone photos** of mock handwritten/printed prescriptions written on paper (zero PII, true real-world generalization test).

---

## 5. Canonical Output Schema & Evaluation Metrics

### Output Schema (`shared/schema/medical_record.json`)
- `document_type`: `"prescription" | "discharge_summary" | "lab_report" | "pill_bottle" | "non_medical"`
- `medications[]`: `{ name, generic_name, dosage, frequency_raw, schedule_times[], with_food, duration_days, warnings[], confidence, needs_verification }`
- `clinical_summary`: `{ diagnoses[], vitals, follow_ups[], doctor_instructions }`
- `elderly_summary`: plain-language, reassuring instructions suitable for TTS read-aloud
- `safety_flags[]`: `{ severity, code, message }` (unreadable dose, duplicate drug class, interaction warning, non-medical image)

### Quantitative Eval Metrics (Shared with Optional GRPO Rewards)
1. **JSON Schema Validity (%)** — strict parse + JSON Schema conformance.
2. **Medication Name F1** — normalized brand/generic token match.
3. **Dosage Exact Match (%)** — accuracy on legible prescriptions.
4. **Schedule Normalization Accuracy (%)** — mapping sig strings (`PO BID AC`, `qHS`, `TID`) to canonical times & food flags.
5. **Safety Abstention Precision / Recall** — setting `dosage: null` + `needs_verification: true` on blurred/occluded doses without hallucinating numbers.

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
│   │   ├── medical_record.json       # Canonical JSON Schema
│   │   └── examples/                 # Valid example outputs for tests & UI mocks
│   └── prompts/
│       └── extract_v1.txt            # Exact prompt shared across train, eval, serve
│
├── data/
│   ├── scripts/
│   │   ├── fetch_openfda.py          # OpenFDA/RxNorm geriatric drug metadata
│   │   ├── enrich_medocr.py          # Download & enrich medocr-vision-dataset
│   │   ├── render_summaries.py       # Render Asclepius notes -> augmented PNGs
│   │   ├── make_safety_slice.py      # Blurred-dose abstention & non-medical slice
│   │   └── export_halo_format.py     # Export train/val/eval JSONL + push to Modal Volume
│   ├── templates/                    # HTML/CSS templates for discharge summaries
│   ├── raw/                          # (gitignored) Raw HF cache & mock phone photos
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
│   │   ├── run_eval.py               # Modal eval harness (Base vs SFT vs GRPO)
│   │   ├── metrics.py                # Aggregated metric reporting
│   │   └── reports/                  # Checked-in benchmark tables & error analysis
│   └── serve/
│       └── api.py                    # Modal FastAPI + vLLM endpoint (/analyze, /health)
│
└── apps/
    ├── web/                          # Vite + React + TypeScript + Tailwind (1-day app)
    │   ├── src/
    │   │   ├── pages/                # Scan, Records, Reminders, ModelProof
    │   │   ├── components/           # ElderlyUI controls, VoiceReadout, SafetyBanner, Timeline
    │   │   ├── lib/                  # api.ts, storage.ts (IndexedDB), reminders.ts (.ics)
    │   │   └── assets/samples/       # Built-in sample images for 1-click judge demo
    │   └── package.json
    └── mobile/                       # Placeholder for Phase 2 Expo/React Native app
        └── README.md
```
