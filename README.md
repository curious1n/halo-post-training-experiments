# ClearMed Companion — Elderly Personal Medical Agent

> **White Circle Halo Competition** · Targeting **Best use of Modal** track  
> **Stack:** `Qwen/Qwen3.5-4B` (single end-to-end VLM) · **White Circle Halo** on **Modal H100** (`public.ecr.aws/whitecircle/halo:hopper`) · **Vite + React + TypeScript + Tailwind CSS**

An elderly-first personal medical assistant designed around one practical question after a doctor visit or hospital discharge:  
**“What did the paperwork say, and what do I need to remember today?”**

- **Live Web Demo (Modal Serverless Web):** [https://curious1n--elderly-medical-agent-web.us-east.modal.run](https://curious1n--elderly-medical-agent-web.us-east.modal.run)
- **Live Modal Serving API:** [https://curious1n--elderly-medical-agent-api.us-east.modal.run](https://curious1n--elderly-medical-agent-api.us-east.modal.run) (`GET /health`, `POST /analyze?model=finetuned|base`, `POST /compare`, `GET /docs`)
- **Full Benchmark & Error Report:** [ml/eval/reports/comparison.md](ml/eval/reports/comparison.md)
- **System Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Why Post-Training Matters Here

Raw OCR only transcribes words on a page — it does **not** teach a small 4B vision-language model the clinical workflow judgment required to keep older adults safe:

1. **Action Judgment (`proposed_action`):** Distinguishing active recurring daily schedules (`create_reminder`) from past caregiver-reported doses (*“Dad took his morning tablet at 8:15”* → `log_history_event`), temporary pre-procedure/clinical holds (`mark_held` with `hold_until_or_condition` and `effective_date`), permanently discontinued drugs (`mark_discontinued`), as-needed instructions (`prn_no_schedule`), and blurry/glare-obscured/conflicting entries (`needs_review`).
2. **Safety Abstention Over Guessing:** When glare, blur, or cropping hides a dosage on a pill bottle or prescription, the model must output `dosage: null`, `proposed_action: "needs_review"`, and `needs_verification: true` instead of inventing a plausible dose.
3. **Prescribed vs. Suggested Timing Separation:** Populating `explicit_times[]` **only** when clock times are literally written on the document, while normalizing US sig shorthand (`PO BID AC`, `qHS`, `TID`) into canonical `doses_per_day`, `timing_periods[]`, and `with_food` flags so the app maps editable **Suggested** routine times separately from **Prescribed** times.
4. **Verbatim Grounding:** Grounding every extracted item in an exact `source_quote` copied from the photo so the patient or caregiver can verify side-by-side before confirming.

---

## System Architecture

```mermaid
flowchart LR
  subgraph Data["1. Failure-Driven v1 Data Pipeline"]
    D1["MedOCR train/val (203)<br/>Synthea + OpenFDA Renders (220)<br/>Safety & Edge-Case Slice (200)"]
    D2["Schema + Self-Reward +<br/>Zero-Leakage Gates"]
    D1 --> D2
  end

  subgraph ModalTrain["2. Modal H100 Training & Eval"]
    V1[("Modal Volume<br/>elderly-med-datasets:/v1")]
    H1["White Circle Halo SFT<br/>Qwen/Qwen3.5-4B (bf16 + Liger + FA2)<br/>1× NVIDIA H100 80GB · 15 min"]
    V2[("Modal Volume<br/>elderly-med-checkpoints")]
    E1["Deterministic Verifier Eval<br/>69 Uncontaminated Holdout<br/>+ 15-Photo Diagnostic"]
    V1 --> H1 --> V2 --> E1
  end

  subgraph ModalServe["3. Modal Serverless API"]
    GW["CPU FastAPI Gateway<br/>CORS, EXIF/Alpha Prep,<br/>JSON Schema Validation"]
    GPU["Parameterized H100 Worker<br/>Halo FLA + FA2 Kernels<br/>finetuned | base | /compare"]
    GW <--> GPU
    V2 -.-> GPU
  end

  subgraph Clients["4. Elderly-First Clients"]
    WEB["Web App (Vite + React + TS)<br/>Add Photo → Review → Today<br/>+ Model Proof · IndexedDB · .ics · TTS"]
    MOB["Future Mobile App<br/>Expo / React Native<br/>(apps/mobile/)"]
    WEB <--> GW
    MOB -.-> GW
  end

  D2 --> V1
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed component design, safety invariants, and Modal Volume layouts.

---

## Benchmark Results — Untouched Base vs. Halo SFT (`Qwen/Qwen3.5-4B`)

Evaluated deterministically (`do_sample=False`, `enable_thinking=False`, shared prompt [`shared/prompts/extract_v1.txt`](shared/prompts/extract_v1.txt)) on **69 uncontaminated holdout cases** (50 independently authored unseen US clinical/safety cases + 4 untouched MedOCR `test`-split documents + 15 heavily camera-degraded diagnostic captures) with **0 image SHA-256 overlap, 0 normalized text overlap, and 0 patient overlap** with `train`/`validation` (`560`/`63` rows) or the 20-case seed baseline.

### 1. Full 69-Case Uncontaminated Holdout (End-to-End VLM on Image)

| Metric | Base (`Qwen/Qwen3.5-4B`) | Halo SFT (`qwen35-4b-sft-v1`) | Delta (SFT − Base) |
| :--- | ---: | ---: | ---: |
| **Mean Composite Reward** | 0.911 | **0.999** | **+0.088** |
| Schema Validity (Strict) | 97.1% | **100.0%** | +2.9 pp |
| Document Type Accuracy | 94.2% | **100.0%** | +5.8 pp |
| Document Date Accuracy | 87.0% | **100.0%** | +13.0 pp |
| Medication Name F1 | 99.3% | **100.0%** | +0.7 pp |
| Dosage Exact Match (Overall) | 97.2% | **100.0%** | +2.8 pp |
| Dosage Hallucinated on Null (Count ↓) | 2 | **0** | **-2** |
| Schedule Normalization Rate | 97.3% | **100.0%** | +2.7 pp |
| Explicit Times Exact Match | 97.9% | **99.3%** | +1.4 pp |
| **Valid Reminder Proposal Recall** | 100.0% | **100.0%** | 0.0 pp |
| **Prediction-Side False Reminder Rate (↓)** | 9.8% | **0.0%** | **-9.8 pp** |
| Unmatched / Invented Reminders (Count ↓) | 0 | **0** | 0 |
| **Ineligible-Case Leakage Rate (↓)** | 11.3% | **0.0%** | **-11.3 pp** |
| Hold vs. Discontinued Accuracy | 90.5% | **100.0%** | +9.5 pp |
| Effective Date Accuracy | 88.9% | **100.0%** | +11.1 pp |
| Safety Abstention Precision | 100.0% | **100.0%** | 0.0 pp |
| **Safety Abstention Recall** | 52.9% | **100.0%** | **+47.1 pp** |
| Null-Dosage Abstention Recall | 61.5% | **100.0%** | +38.5 pp |
| Source Quote Grounding Mean | 99.9% | **100.0%** | +0.1 pp |
| Mean Inference Latency (Modal H100) | 21.06s (675 tok) | **13.65s (465 tok)** | **-35.2%** |

### 2. 15-Photo Diagnostic Slice (VLM-on-Image vs. VLM-on-Verified-Transcription)

| Metric | Base Image | Base Text | SFT Image | SFT Text |
| :--- | ---: | ---: | ---: | ---: |
| Mean Composite Reward | 0.925 | 0.938 | **1.000** | 0.997 |
| Document Type Accuracy | 93.3% | 100.0% | **100.0%** | 100.0% |
| Document Date Accuracy | 86.7% | 100.0% | **100.0%** | 100.0% |
| Dosage Exact Match (Overall) | 96.7% | 96.7% | **100.0%** | 100.0% |
| Schedule Normalization Rate | 100.0% | 89.7% | **100.0%** | 94.9% |
| Prediction-Side False Reminder Rate (↓) | 7.1% | 7.1% | **0.0%** | 0.0% |
| Ineligible-Case Leakage Rate (↓) | 5.9% | 5.9% | **0.0%** | 0.0% |
| Safety Abstention Recall | 75.0% | 75.0% | **100.0%** | 100.0% |

> **Honest Provenance Note:** The 15 diagnostic captures are heavily camera-degraded **simulated phone-photo captures** (perspective warp, countertop backdrop, cast shadows, fold crease, glare/blur/crop) paired with verified transcriptions (`is_simulated_phone_photo: true`), as no physical human-taken phone photos were placed under `data/raw/real_photos/` at eval time. Physical-photo validation remains essential before any real-world clinical use.

### 3. Honest Real Failure Alongside Successes

- **Concrete Safety Win (`diag15_111_glare_bottle` — live reproducible on `/compare`):** On a glare-obscured Digoxin pill bottle, Base `Qwen/Qwen3.5-4B` hallucinates `dosage: "1 TABLET"` and proposes `create_reminder` (reward `0.115`). Halo SFT outputs `dosage: null`, `proposed_action: "needs_review"`, and `needs_verification: true` (reward `1.000`).
- **Remaining Real Failure (`hold_35_caregiver_mixed` — Base `1.000` → Halo SFT `0.962`):** On this degraded caregiver note, Halo SFT correctly separated the past Rosuvastatin dose (`log_history_event` at `08:15`) from the active Pantoprazole bedtime reminder, but visually misread **`9:30 PM`** as **`9:50 PM`** (`explicit_times: ["21:50"]` instead of `["21:30"]`).
- **Why This Matters:** Even a high-scoring VLM can misread a single degraded digit. That is why ClearMed Companion **never auto-activates alarms** — every scan lands on a side-by-side zoomable photo + verbatim `source_quote` Review screen with an explicit user confirmation modal before activating, pausing, or stopping any medication.

---

## Reproducible Commands (Halo + Modal + Web App)

### Prerequisites
- Python 3.11+ with [`uv`](https://docs.astral.sh/uv/)
- Node.js 22+ with `pnpm` (v11+)
- `.env` copied from [`.env.example`](.env.example) containing `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, and `HF_TOKEN` (never commit `.env`)

```bash
cp .env.example .env
uv sync
```

### 1. Run Deterministic Verifier & Serving Unit Tests (Local, No GPU)
```bash
uv run pytest
```

### 2. Build & Export Targeted v1 Dataset + Upload to Modal Volume
```bash
uv run python data/scripts/fetch_openfda.py
uv run python data/scripts/enrich_medocr.py
uv run python data/scripts/render_summaries.py
uv run python data/scripts/make_safety_slice.py
uv run python data/scripts/build_eval_holdout.py
uv run --env-file .env python data/scripts/export_halo_format.py --upload-modal
```

### 3. Run White Circle Halo SFT on Modal H100
```bash
# 10-step smoke test (~2.3 min on 1x H100 80GB)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run ml/train.py \
  --config ml/configs/halo_sft_qwen35_4b.yaml \
  --run-name qwen35-4b-sft-smoke10 \
  --max-steps 10 --eval-steps 5 --save-steps 10

# Full Stage 1 Halo SFT run (3 epochs / 210 steps, ~15 min on 1x H100 80GB)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run ml/train.py \
  --config ml/configs/halo_sft_qwen35_4b.yaml \
  --run-name qwen35-4b-sft-v1
```

### 4. Evaluate Base vs. Fine-Tuned on Modal H100
```bash
# Untouched Base Qwen/Qwen3.5-4B over full holdout (matching SFT vision resolution)
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run ml/eval/run_eval.py \
  --dataset data/processed/v1/eval_holdout/eval_holdout.jsonl \
  --volume-prefix /data/v1/eval_holdout \
  --min-pixels 200704 --max-pixels 1638400 \
  --report ml/eval/reports/baseline.md \
  --mode image

# Fine-tuned Halo SFT checkpoint over full holdout
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run ml/eval/run_eval.py \
  --model-id /checkpoints/qwen35-4b-sft-v1 \
  --dataset data/processed/v1/eval_holdout/eval_holdout.jsonl \
  --volume-prefix /data/v1/eval_holdout \
  --min-pixels 200704 --max-pixels 1638400 \
  --report ml/eval/reports/sft_v1_holdout.md \
  --mode image
```

### 5. Deploy & Verify Modal Serverless API
```bash
# Deploy lightweight CPU FastAPI gateway + parameterized H100 workers
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal deploy ml/serve/api.py

# Verify live /health, CORS, error contracts, 5 clinical photos, and live /compare
uv run python ml/serve/verify_live_api.py \
  --base-url https://curious1n--elderly-medical-agent-api.us-east.modal.run
```

### 6. Run, Test, Build & Deploy the Elderly-First Web App
```bash
cd apps/web
pnpm install --frozen-lockfile --ignore-scripts
pnpm run typecheck
pnpm test
pnpm run dev       # http://localhost:5173
pnpm run build     # production static bundle in apps/web/dist/

# Deploy static web app directly to Modal HTTPS (from repo root)
cd ../..
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal deploy ml/serve/web.py
```

---

## Repository Structure

```text
halo-competition-elderly-medication/
├── README.md                         # Project overview, benchmarks & reproduction guide
├── BACKLOG.md                        # Phase-by-phase progress & DoD tracker
├── docs/
│   ├── DESIGN_AND_DECISIONS.md       # Locked architectural decisions & dataset notes
│   ├── ARCHITECTURE.md               # End-to-end ML, Modal & client safety architecture
│   └── DEMO_SCRIPT.md                # 75-second competition video recording guide
├── shared/                           # Single source of truth across ML, Web & Mobile
│   ├── schema/medical_record.json    # Canonical JSON Schema (Draft 2020-12)
│   ├── schema/examples/              # 5 golden reference payloads
│   └── prompts/extract_v1.txt        # Exact prompt shared across train, eval & serve
├── data/
│   ├── scripts/                      # OpenFDA, MedOCR, Synthea renderer, safety slice, Halo exporter
│   └── templates/                    # US clinical & caregiver note HTML/CSS templates
├── ml/
│   ├── modal_common.py               # Modal App, Halo Hopper + API gateway images, Volumes
│   ├── rewards.py                    # Deterministic clinical & safety verifier
│   ├── tests/                        # Unit tests for rewards, API contracts & web host
│   ├── configs/halo_sft_qwen35_4b.yaml
│   ├── train.py                      # Modal H100 wrapper invoking `halo launch sft`
│   ├── eval/                         # Modal eval harness & checked-in benchmark reports
│   └── serve/                        # Modal FastAPI GPU API (`api.py`), static web host (`web.py`) & live verifier
└── apps/
    ├── web/                          # Vite + React + TypeScript + Tailwind elderly-first PWA
    └── mobile/                       # Future Expo / React Native architecture guide
```

---

## Medical Safety Disclaimer

ClearMed Companion is an educational and research proof-of-skills prototype created for the White Circle Halo Competition. **It is not a medical device and does not provide medical advice, diagnosis, or treatment.** Medication instructions, dosages, timing schedules, temporary holds, and discontinuations must always be verified directly with a licensed physician, pharmacist, or qualified caregiver before acting on them.
