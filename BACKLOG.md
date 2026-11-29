# Project & Backlog Tracker — Elderly Personal Medical Agent

**Target:** 1-day proof of skills for the [White Circle Halo Competition](https://whitecircle.com/halo/competition) (**Best use of Modal** track · application link by Nov 30 · submissions Dec 10)  
**Locked Stack:** `Qwen/Qwen3.5-4B` (single end-to-end VLM) · White Circle Halo on Modal H100 (`public.ecr.aws/whitecircle/halo:hopper`) · Vite + React + Tailwind · US-style printed English (v1)  
**Reference:** See [docs/DESIGN_AND_DECISIONS.md](docs/DESIGN_AND_DECISIONS.md) for full architecture and rationale.

**Status Legend:** `[ ]` Pending · `[/]` In Progress · `[x]` Done · `[~]` Deferred / Stretch

---

## Phase 0 — Discovery, Environment Verification & Scaffolding (~30 min)
- [x] Inspect `whitecircle/halo` repository (`agent-docs/`, `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml`, `examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml`, `examples/grpo/online/qwen3_5/`) to capture exact Halo YAML schema and dataset format (`messages` + `images_field`).
- [x] Inspect `naazimsnh02/medocr-vision-dataset` columns, splits, image resolutions, and sample annotations — specifically verifying how many rows are synthetic upstream from `chinmays18/medical-prescription-dataset`.
- [x] Download & inspect Synthea 100-patient FHIR sample (filtered for older adults `age >= 65`) for seeding US visit summaries and caregiver notes.
- [x] Verify Modal CLI authentication (strictly primary `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`) and run a minimal smoke test pulling `public.ecr.aws/whitecircle/halo:hopper` on a Modal H100 (confirm `halo --help`, GPU visibility, and HF token access without printing secrets).
- [x] Decide dataset enrichment engine (external LLM API key if configured vs. Modal-hosted open LLM using existing Modal + HF tokens). **Decision:** Modal-hosted open LLM (only Modal + HF tokens are configured in `.env`).
- [x] Scaffold monorepo directories (`shared/`, `data/`, `ml/`, `apps/web/`, `apps/mobile/`), `.gitignore` (strictly ignoring `.env`, `data/raw/`, `data/processed/`, `node_modules/`), `.env.example`, and `pyproject.toml`.

**DoD:** Verified Halo container on Modal H100, verified HF/Synthea schemas, clean repo skeleton ready. *(Complete)*

---

## Phase 1 — Canonical Schema, Prompt & Deterministic Verifier (~45 min)
- [x] Author `shared/schema/medical_record.json` (JSON Schema covering `document_type` including `caregiver_note`, `document_date`, `medications[]` with `proposed_action` [`create_reminder | log_history_event | mark_discontinued | mark_held | prn_no_schedule | needs_review`], `doses_per_day`, `timing_periods[]`, `explicit_times[]`, `with_food`, `effective_date`, `hold_until_or_condition`, `reported_time`, and `source_quote`, plus `clinical_summary`, `elderly_summary`, and `safety_flags[]`).
- [x] Create 5 valid golden sample payloads under `shared/schema/examples/` (US prescription mixing explicit clock time + sig shorthand, discharge summary with discontinued + temporarily held + PRN meds, caregiver daily note with past dose + uncertain entry, blurry/cropped safety case, non-medical photo).
- [x] Author `shared/prompts/extract_v1.txt` (shared across data prep, Halo training, eval, and serving) enforcing `proposed_action` judgment (distinguishing `mark_discontinued` vs. `mark_held`), strict `explicit_times[]` extraction (only literally prescribed clock times), `source_quote` grounding, and `null` abstention on missing/occluded fields and dates.
- [x] Implement `ml/rewards.py` with deterministic scoring functions + unit tests:
  - JSON parse & schema validation
  - Medication name F1 & dosage exact match (`null` when missing/unreadable)
  - US sig-to-schedule normalization (`doses_per_day`, `timing_periods[]`, `with_food`) + `explicit_times[]` fidelity (penalizing fabricated clock times when only frequency/meal shorthand was written)
  - 1-to-1 matched **Valid Reminder Proposal Recall** (`TP / (TP + FN)` on eligible active instructions), **Prediction-side False Reminder Proposal Rate (`1 - Precision` = `FP / (TP + FP)`)** counting **all unmatched** `create_reminder` proposals as `FP` (invented/hallucinated meds on valid prescriptions or non-medical images, duplicate proposals, and leaked ineligible items) + raw **Unmatched / Invented Reminder Count**, and **Ineligible-Case Leakage Rate** diagnostic (past caregiver events, discontinued, held, PRN, uncertain/cropped lines)
  - `mark_held` vs. `mark_discontinued` accuracy (including `effective_date` / `hold_until_or_condition`), safety abstention precision/recall (`dosage: null` + `proposed_action: "needs_review"` + `needs_verification: true`), and `source_quote` grounding check

**DoD:** Schema validates all golden examples; `ml/rewards.py` unit tests pass. *(Complete)*

---

## Phase 2 — Quick 20-Case Baseline Before Bulk Data Generation (~45 min)
- [x] Implement `ml/modal_common.py` (Modal App, Halo training image, vLLM inference image, shared Volumes for datasets and checkpoints).
- [x] Implement `ml/eval/run_eval.py` and `ml/eval/metrics.py` using `ml/rewards.py` (supporting both image input and text-only transcription diagnostic mode).
- [x] Author a compact **20-case seed baseline** (`data/scripts/build_seed_baseline.py`) covering US printed prescriptions (both explicit-time and sig-shorthand), discharge summaries, past-tense caregiver notes, uncertain caregiver notes, PRN, permanently discontinued meds, temporary holds (`mark_held` with effective dates/resume conditions), blurry/cropped lines, multi-med pages, and non-medical images.
- [x] Run untouched base `Qwen/Qwen3.5-4B` over the 20-case seed set on Modal and log real failure modes to `ml/eval/reports/baseline_20.md` to guide targeted v1 data generation.

**DoD:** Concrete baseline errors measured on untouched `Qwen/Qwen3.5-4B` before generating bulk training data. *(Complete — Mean Reward 0.933, Safety Abstention P/R 80.0%/80.0%, False Reminder Rate 4.8% / Ineligible Leak 4.5%, glare-occluded insulin leaked into `create_reminder`, PRN over-abstention on Ondansetron, mixed caregiver `reported_time`→`explicit_times` & `effective_date` leak, non-medical `document_date` not null.)*

---

## Phase 3 — Targeted v1 Data Pipeline (~500–800 Rows) & Holdout Baseline (~1.5 hrs)
- [x] Implement `data/scripts/fetch_openfda.py` to cache US geriatric medication reference data (brand/generic mappings, standard dosages, administration rules, warnings) from OpenFDA / RxNorm. *(54/54 OpenFDA & NIH RxNorm matches + 14 duplicate-class/interaction pairs cached to `data/raw/openfda/geriatric_drugs.json`.)*
- [x] Implement `data/scripts/enrich_medocr.py` to process ~200–300 verified rows of `naazimsnh02/medocr-vision-dataset` (conditioned on ground-truth annotations + OpenFDA) into canonical JSON targets with `proposed_action` and `source_quote`. *(203 verified `train`/`validation`-only rows: 140 printed Rx, 8 lab reports, 55 real receipts; `test` split strictly excluded.)*
- [x] Implement `data/scripts/render_summaries.py` + HTML/CSS templates (`data/templates/`) to render ~150–250 US visit/discharge summaries & caregiver daily notes (seeded from Synthea older adults + OpenFDA + clinical note templates) into camera-augmented PNGs (tilt, warm lighting, shadows, JPEG noise), weighted toward failure modes found in Phase 2 (including temporary holds with effective dates/resume conditions and explicit-time vs. shorthand-only schedules). *(220 rendered rows: 154 headless Chrome HTML/CSS + 66 PIL across 6 templates under `data/templates/`.)*
- [x] Implement `data/scripts/make_safety_slice.py` to create ~150–250 edge-case & safety-abstention examples (blurred/cropped doses requiring `dosage: null` + `proposed_action: "needs_review"`, permanently discontinued meds, temporary holds `mark_held`, PRN meds, conflicting drug pairs, uncertain caregiver notes, and non-medical negatives). *(200 safety/edge-case rows: 38 glare pill bottles, 30 blurred Rx, 24 cropped Rx, 28 conflict/duplicate sheets, 24 uncertain caregiver notes, 22 hold-vs-stop contrasts, 14 clear PRN contrasts, 20 non-medical receipts.)*
- [x] Create uncontaminated **~60–80 row `eval_holdout`**: ~45–65 independently authored/unseen US fictional patients, layouts, and caregiver notes + **15-photo diagnostic slice** (`data/scripts/build_eval_holdout.py`). *(69 uncontaminated rows: 50 independently authored unseen US cases + 4 untouched MedOCR `test`-split real docs + 15 heavily degraded simulated phone-photo diagnostic cases paired with verified transcriptions; auto-ingests drop-in real phone photos under `data/raw/real_photos/` when provided.)*
- [x] Implement `data/scripts/export_halo_format.py` to export stratified `train` / `val` / `eval_holdout` splits (~500–800 train/val v1) in Halo's exact VLM format, run automated schema/quality checks, and upload to Modal Volume. *(Exported `train=560`, `validation=63` [623 total] as native HF `DatasetDict.save_to_disk` with `Sequence(Image())` under `halo_sft_hf/` + JSONL mirror under `halo_sft/` + separate `eval_holdout=69`; 100% schema valid, 100% self-reward ≥ 0.99, max est. 5,271 tokens, 0 image/text/patient leakage, 0 active conflict-pair contradictions; 760 files uploaded & verified on Modal Volume `elderly-med-datasets:/v1/`.)*
- [x] Run untouched base `Qwen/Qwen3.5-4B` over full `eval_holdout` + the **15-photo diagnostic** (VLM-on-image vs. VLM-on-verified-transcription) and save metrics to `ml/eval/reports/baseline.md`.

**DoD:** Clean, validated 623-row v1 train/val splits + 69-row uncontaminated holdout live on Modal Volume (`elderly-med-datasets:/v1/`) with zero leakage; full holdout + 15-photo diagnostic baseline recorded. *(Complete — Full 69-case Holdout Image Baseline: Mean Reward **0.911**, Schema Strict **97.1%**, Med Name F1 **99.3%**, Valid Reminder Recall **100.0%**, Prediction-side False Reminder Rate **9.8%** [8/82], Ineligible-Case Leakage **11.3%** [8/71], Hold vs. Discontinued **90.5%** [19/21], Safety Abstention P/R **100.0% / 52.9%** [Null-dose recall **61.5%**], Doc Type **94.2%**, Doc Date **87.0%**, Source Quote Grounding **99.9%**; 15-Photo Simulated Diagnostic Gap: Mean Reward **0.925** Image vs. **0.938** Verified Text [+0.013], Doc Type **93.3%** Image vs. **100.0%** Text [+6.7 pp].)*

---

## Phase 4 — Post-Training with Halo on Modal (~1.5–2 hrs)
- [x] Create `ml/configs/halo_sft_qwen35_4b.yaml` adapted from Halo's `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` (single H100 LoRA/full SFT tuned for `Qwen/Qwen3.5-4B`). *(Full bf16 VLM SFT with Halo AdamWBF16 + Liger + FA2, `min_pixels=200704`, `max_pixels=1638400`, `max_length=8192`, `lr=5e-6`, cosine schedule, `eval_steps=35`, `load_best_model_at_end=true`.)*
- [x] Implement `ml/train.py` Modal wrapper invoking `halo launch sft ...` and persisting HF SafeTensors checkpoints to Modal Volume. *(Layered `tilelang` `--no-deps` onto `halo_training_image` in `ml/modal_common.py` to satisfy `fla==0.6.0`'s Hopper SM90 backward guard `fla#640`; resolves authoritative best `checkpoint-*` export, verifies SafeTensors + processor artifacts, and commits cleanly to Modal Volume `elderly-med-checkpoints`.)*
- [x] Run a 10-step smoke test on Modal H100 to verify loss curve, VLM image batching, memory headroom, and checkpoint export. *(Verified on H100 80GB in `140.2s`: 0/623 over-length drops, train loss `0.483 → 0.160`, `eval_loss=0.128`, `8,677 MB` SafeTensors + processor committed to `/checkpoints/qwen35-4b-sft-smoke10`.)*
- [x] Run full Stage 1 Halo SFT training job on Modal H100 over the ~500–800 row v1 dataset (scale dataset only if post-eval shows clear underfitting and schedule allows). *(Completed 3 epochs / 210 steps on H100 80GB in `898.2s`: train loss `0.483 → 0.00081`, monotonic validation loss `0.0283 → 0.00460` [99.92% token accuracy] at step 210; `8,677.21 MB` checkpoint committed to `/checkpoints/qwen35-4b-sft-v1` and summary saved to `ml/eval/reports/sft_v1_train_summary.json`.)*
- [x] Run `ml/eval/run_eval.py` on the Halo SFT checkpoint (full `eval_holdout` + **15-photo image-vs-transcription diagnostic**) and save Base vs. SFT comparison table + qualitative error analysis (explicitly documenting **at least one real failure alongside successes**) to `ml/eval/reports/comparison.md`.
- [~] **Stretch (Stage 2 — Halo VLM SMPO / Verifier-Ranked Preference Optimization):** *(Deferred on v1 because Stage 1 Halo SFT already reduced Prediction-side False Reminder Rate from `9.8% → 0.0%`, Ineligible-Case Leakage from `11.3% → 0.0%`, and raised Safety Abstention Recall from `52.9% → 100.0%` on the 69-case uncontaminated holdout; `ml/train.py --method smpo` remains wired for future physical-photo / v2 hard-negative preference rounds.)*

**DoD:** Fine-tuned `Qwen/Qwen3.5-4B` checkpoint saved on Modal Volume (`/checkpoints/qwen35-4b-sft-v1`) with verified quantitative gains and 15-photo diagnostic logged. *(Complete — Full 69-case Holdout Image Base → Halo SFT: Mean Reward **0.911 → 0.999** [+0.088], Schema Strict **97.1% → 100.0%**, Doc Type **94.2% → 100.0%**, Doc Date **87.0% → 100.0%**, Med Name F1 **99.3% → 100.0%**, Dosage Exact **97.2% → 100.0%** [null-hallucinations **2 → 0**], Prediction-side False Reminder Rate **9.8% → 0.0%** [-9.8 pp], Ineligible Leakage **11.3% → 0.0%** [-11.3 pp], Hold vs. Discontinued **90.5% → 100.0%**, Safety Abstention Recall **52.9% → 100.0%** [+47.1 pp], Null-dose Recall **61.5% → 100.0%**; mean latency **21.06s → 13.65s**; 15-Photo Diagnostic SFT Image **1.000** vs. SFT Text **0.997**; real failure honestly documented on `hold_35_caregiver_mixed` where SFT visually misread `9:30 PM` as `9:50 PM` → `21:50`.)*

---

## Phase 5 — Modal Model Serving API (~45 min)
- [x] Implement `ml/serve/api.py` (Modal FastAPI + vLLM/Transformers) loading the fine-tuned `Qwen/Qwen3.5-4B` checkpoint from Modal Volume. *(Two-tier serverless architecture on Modal app `elderly-medical-agent-api`: lightweight CPU FastAPI gateway `web_api` with `memory=2048`, `@modal.concurrent(max_inputs=32)`, `scaledown_window=30`, async TTL-cached checkpoint probing, bounded off-thread image normalization with EXIF/RGBA-to-white flattening and 25 MP / 15 MB caps + parameterized Modal H100 `MedicalVlmInference` worker with `scaledown_window=30` using Halo's Hopper image with FLA + FlashAttention-2 and `HF_TOKEN`-only least-privilege secrets; stopped between active testing/demo sessions via `modal app stop elderly-medical-agent-api`.)*
- [x] Expose `GET /health` and `POST /analyze` (accepts uploaded photo, runs `shared/prompts/extract_v1.txt`, validates JSON output, returns structured record + latency/model metadata). *(Validates against `shared/schema/medical_record.json` via `ml/rewards.py`, returning `{record, validation, metadata}` including `image_sha256`, token counts, and `latency_ms`/`inference_latency_ms`.)*
- [x] Add optional `?model=base|finetuned` parameter (or side-by-side compare endpoint) for live judge comparison. *(Supports both `POST /analyze?model=finetuned|base` and concurrent `POST /compare` running Base vs. Fine-Tuned in parallel on Modal H100s with structured `ComparisonSummary` & `action_differences` / `changed_fields`.)*
- [x] Configure CORS and verify latency & response contract with test US prescription, summary, and caregiver-note images. *(Added `ml/serve/verify_live_api.py` and 17 unit/contract tests in `ml/tests/test_phase5_serving.py` [61 total pytest passing, 0 ruff errors]; verified live against `https://curious1n--elderly-medical-agent-api.us-east.modal.run` across `GET /health`, CORS preflight, `400`/`415`/`422` error contracts, 5 clinical/safety document photos, and live `POST /compare`.)*

**DoD:** Live HTTPS Modal endpoint returning schema-valid medical records, `proposed_action` judgments, and `source_quote` evidence from uploaded photos. *(Complete — Live URL: `https://curious1n--elderly-medical-agent-api.us-east.modal.run`; verified warm H100 inference latencies: non-medical receipt `3.1s`, glare bottle safety abstention `7.6s`, mixed caregiver note `11.2s`, 3-med prescription `22.7s`, 4-med discharge summary `30.3s`; live `POST /compare` on `diag15_111_glare_bottle.png` confirmed Base hallucinating `1 TABLET` -> `create_reminder` vs. Halo SFT abstaining `dosage: null` -> `needs_review` with `changed_fields: [proposed_action, dosage, timing_periods, needs_verification]`.)*

---

## Phase 6 — Elderly-First Web App (Vite + React + Tailwind) (~2.5–3 hrs)
- [x] Initialize `apps/web/` (Vite + React + TypeScript + Tailwind CSS, PWA metadata) and generate TypeScript types matching `shared/schema/medical_record.json`. *(Vite 6 + React 19 + TypeScript 5 + Tailwind CSS v4, `manifest.webmanifest`, `icon.svg`, `<meta name="text-scale" content="scale" />`, canonical types in `apps/web/src/types/medical.ts`.)*
- [x] Build elderly-first UI shell centered on 3 primary screens (**Add Photo → Review → Today**) + secondary **Model Proof** tab: high-contrast palette, large typography (18–20px+ body with instant `A+` toggle), generous tap targets, and persistent **Read Aloud** button (Web Speech API).
- [x] Build **Add Photo** page: mobile camera capture (`accept="image/*" capture="environment"`), file dropzone, loading state, and 4 bundled US demo images (prescription, discharge summary, caregiver note, blurry safety case) in `apps/web/src/assets/samples/` for 1-click judge testing. *(Bundled 5 verified holdout images: mixed Rx, discharge stop/hold/PRN, caregiver daily note, glare pill bottle, and non-medical receipt, plus optional 1-click demo starter regimen helper.)*
- [x] Build **Review** page: **zoomable original photo side-by-side** with editable draft, exact `source_quote` shown beneath each item, clear badges for `proposed_action` (recurring reminder vs. history event vs. discontinued vs. temporarily held vs. PRN vs. needs review), deterministic mapping from `timing_periods[]` + `with_food` to editable clock times with distinct **Prescribed time** (`explicit_times`) vs. **Suggested time — adjust to your routine** badges, prominent safety banners, explicit **Confirm to Activate Reminder** gate, deterministic **regimen reconciliation** matching `mark_discontinued`/`mark_held` proposals against existing active reminders by normalized `generic_name`/`name` (with manual selection fallback) across `active | paused | discontinued` reminder states, and deterministic **duplicate-upload protection** in app storage (IndexedDB/localStorage).
- [x] Build **Today** page: active daily pill timeline grouped by Morning / Afternoon / Evening / Bedtime with large "Mark as Taken" buttons, a clearly separated **Paused / On Hold** section showing `effective_date` & `hold_until_or_condition` with an explicit Resume confirmation, dated **Caregiver & Document History** feed (for `log_history_event` & past records), browser Notification scheduling, and one-click `.ics` calendar export.
- [x] Build **Model Proof** tab: renders checked-in Base vs. Fine-Tuned metrics (including Valid Reminder Recall, Prediction-side False Reminder Rate & Unmatched/Invented Count, Ineligible-Case Leakage Rate, and 15-photo diagnostic) plus optional live side-by-side Base vs. Fine-Tuned comparison on the current image.
- [x] End-to-end test on desktop + mobile viewport against live Modal endpoint (including explicit vs. suggested time badges, temporary hold → pause reconciliation, stop → discontinue reconciliation, caregiver notes, re-upload dedup, blurry dose, and non-medical cases). *(Verified live against `https://curious1n--elderly-medical-agent-api.us-east.modal.run` on 1280×800 desktop and 375×812 mobile with 0 console errors, 0 failed network requests, 8/8 Vitest unit tests, and clean `tsc` + `vite build`.)*

**DoD:** Working, responsive, elderly-accessible web app connected to live fine-tuned model on Modal. *(Complete)*

---

## Phase 7 — Packaging, Deployment & Competition Submission (~45 min)
- [x] Write root `README.md` (overview, architecture diagram, reproducible Halo + Modal commands, Base vs. Fine-Tuned benchmark table + 15-photo diagnostic, honest failure note, medical safety disclaimer).
- [x] Write `docs/ARCHITECTURE.md` and `apps/mobile/README.md` (documenting how the future mobile app reuses `shared/` and Modal `/analyze`).
- [x] Deploy web app frontend (static build) and verify live demo URL end-to-end. *(Deployed static Vite bundle via lightweight CPU-only Modal ASGI host `ml/serve/web.py` at `https://curious1n--elderly-medical-agent-web.us-east.modal.run` + added optional GitHub Pages CI workflow `.github/workflows/deploy-web.yml`; verified live end-to-end in browser against `https://curious1n--elderly-medical-agent-api.us-east.modal.run` with 0 console errors, 0 failed requests, `A+` text scaling, glare safety abstention, photo zoom, and live Base vs. Halo SFT `/compare`.)*
- [ ] Record 60–90s demo video (photo scan → side-by-side review with `source_quote` + confirmation → Today reminders + caregiver history + voice readout + `.ics` → **one real failure alongside successes** → Base vs. Fine-Tuned benchmark). *(Shot-by-shot 75s recording guide ready in `docs/DEMO_SCRIPT.md`.)*
- [ ] Submit Halo Competition application (**Best use of Modal** track) with concrete repo/demo link before **November 30** (final submission by **December 10**). *(Ready to submit with repo `https://github.com/curious1n/halo-post-training-experiments`, live demo `https://curious1n--elderly-medical-agent-web.us-east.modal.run`, and live Modal API `https://curious1n--elderly-medical-agent-api.us-east.modal.run`.)*

**DoD:** Publicly reviewable repo, deployed demo, benchmark report, and demo script ready for recording & final competition submission. *(Code & deployment complete; manual video recording & form submission remaining for human submitter.)*

---

## Phase 8 — Future Backlog (Post-Competition / Mobile App)
- [~] Scaffold `apps/mobile/` (Expo / React Native) consuming the same `shared/` schema and Modal `/analyze` API.
- [~] Native local push notifications with snooze/caregiver escalation when a dose is missed.
- [~] **India-style & blended document support:** add Indian shorthand (`1-0-1`, `BD/OD/HS`) and evaluate real-world generalization on untouched `ekacare/medical_records_parsing_validation_set` (288 real redacted prescriptions/lab reports) and bilingual handwritten prescriptions.
- [~] Scale v2 training dataset beyond ~800 rows if error analysis shows data-limited performance.
- [~] Add "Verify My Pill" camera check using `OUTLAW83/pills_inside_bottles` / C3PI pill datasets.
- [~] Caregiver sync backend (encrypted cloud records + multi-device reminder status).
- [~] Explore quantized on-device inference (`Qwen3.5-2B` / `4B` GGUF/MLX/ExecuTorch) for offline privacy.
