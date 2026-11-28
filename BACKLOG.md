# Project & Backlog Tracker — Elderly Personal Medical Agent

**Target:** 1-day proof of skills for the [White Circle Halo Competition](https://whitecircle.com/halo/competition)  
**Locked Stack:** `Qwen/Qwen3.5-4B` · White Circle Halo on Modal H100 (`public.ecr.aws/whitecircle/halo:hopper`) · Vite + React + Tailwind  
**Reference:** See [docs/DESIGN_AND_DECISIONS.md](docs/DESIGN_AND_DECISIONS.md) for full architecture and rationale.

**Status Legend:** `[ ]` Pending · `[/]` In Progress · `[x]` Done · `[~]` Deferred / Stretch

---

## Phase 0 — Discovery, Environment Verification & Scaffolding (~30 min)
- [ ] Inspect `whitecircle/halo` repository (`agent-docs/`, `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml`, `examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml`, `examples/grpo/online/qwen3_5/`) to capture exact Halo YAML schema and dataset format (`messages` + `images_field`).
- [ ] Inspect `naazimsnh02/medocr-vision-dataset` columns, splits, image resolutions, and sample annotations.
- [ ] Verify Modal CLI authentication and run a minimal smoke test pulling `public.ecr.aws/whitecircle/halo:hopper` on a Modal H100 (confirm `halo --help`, GPU visibility, and HF token access without printing secrets).
- [ ] Decide dataset enrichment engine (external LLM API key if configured vs. Modal-hosted open LLM using existing Modal + HF tokens).
- [ ] Scaffold monorepo directories (`shared/`, `data/`, `ml/`, `apps/web/`, `apps/mobile/`), `.gitignore` (strictly ignoring `.env`, `data/raw/`, `data/processed/`, `node_modules/`), `.env.example`, and `pyproject.toml`.

**DoD:** Verified Halo container on Modal H100, verified HF dataset schema, clean repo skeleton ready.

---

## Phase 1 — Canonical Schema, Prompt & Deterministic Verifier (~30 min)
- [ ] Author `shared/schema/medical_record.json` (JSON Schema covering `document_type`, `medications[]`, `clinical_summary`, `elderly_summary`, `safety_flags[]`).
- [ ] Create 3–4 valid golden sample payloads under `shared/schema/examples/` (prescription, discharge summary, blurry/unreadable safety case, non-medical photo).
- [ ] Author `shared/prompts/extract_v1.txt` (shared across data prep, Halo training, eval, and serving).
- [ ] Implement `ml/rewards.py` with deterministic scoring functions + unit tests:
  - JSON parse & schema validation
  - Medication name F1 & dosage exact match
  - Sig-to-schedule normalization accuracy (`BID`/`TID`/`QHS`/`AC`/`PC` → times + food flags)
  - Safety abstention precision/recall on occluded/blurred dosages and non-medical inputs

**DoD:** Schema validates golden examples; `ml/rewards.py` unit tests pass.

---

## Phase 2 — Data Pipeline & Modal Volume Upload (~1.5 hrs)
- [ ] Implement `data/scripts/fetch_openfda.py` to cache geriatric medication reference data (brand/generic mappings, standard dosages, administration rules, warnings) from OpenFDA / RxNorm.
- [ ] Implement `data/scripts/enrich_medocr.py` to process ~1,800 rows of `naazimsnh02/medocr-vision-dataset` (conditioned on ground-truth annotations + OpenFDA) into canonical JSON targets.
- [ ] Implement `data/scripts/render_summaries.py` + HTML/CSS templates (`data/templates/`) to render ~350 `starmpcc/Asclepius-Synthetic-Clinical-Notes` discharge/day summaries into camera-augmented PNGs (tilt, warm lighting, shadows, JPEG compression).
- [ ] Implement `data/scripts/make_safety_slice.py` to create ~250 safety-abstention & edge-case examples (programmatically blurred/cropped dosage regions requiring `dosage: null` + `needs_verification: true`, conflicting drug pairs, and non-medical negative images).
- [ ] Add ~15 real phone photos of fake handwritten/printed prescriptions & summaries (zero PII) for uncontaminated real-world evaluation.
- [ ] Implement `data/scripts/export_halo_format.py` to build stratified `train` / `val` / `eval_holdout` splits in Halo's exact VLM format, run automated schema/quality checks, and upload to a Modal Volume.

**DoD:** Clean, validated `train` / `val` / `eval_holdout` splits live on Modal Volume with zero leakage.

---

## Phase 3 — Baseline Evaluation on Modal (~30 min)
- [ ] Implement `ml/modal_common.py` (Modal App, Halo training image, vLLM inference image, shared Volumes for datasets and checkpoints).
- [ ] Implement `ml/eval/run_eval.py` and `ml/eval/metrics.py` using `ml/rewards.py`.
- [ ] Run untouched base `Qwen/Qwen3.5-4B` over `eval_holdout` (including the real phone-photo slice) on Modal.
- [ ] Save baseline benchmark metrics and sample failure modes to `ml/eval/reports/baseline.md`.

**DoD:** Reproducible baseline numbers logged before any fine-tuning begins.

---

## Phase 4 — Post-Training with Halo on Modal (~2 hrs)
- [ ] Create `ml/configs/halo_sft_qwen35_4b.yaml` adapted from Halo's `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml` (single H100 LoRA/full SFT tuned for `Qwen/Qwen3.5-4B`).
- [ ] Implement `ml/train.py` Modal wrapper invoking `halo launch sft ...` and persisting HF SafeTensors checkpoints to Modal Volume.
- [ ] Run a 10-step smoke test on Modal H100 to verify loss curve, VLM image batching, memory headroom, and checkpoint export.
- [ ] Run full Stage 1 Halo SFT training job on Modal H100 (and optionally push adapter/merged model to Hugging Face Hub).
- [ ] Run `ml/eval/run_eval.py` on the Halo SFT checkpoint and save Base vs. SFT comparison table + qualitative error analysis to `ml/eval/reports/comparison.md`.
- [~] **Stretch (Stage 2 — Halo Online GRPO / RLVR):** Create `ml/configs/halo_grpo_qwen35_4b.yaml` hooked to `ml/rewards.py`, run short GRPO pass optimizing schema + schedule + blurry-dose abstention, and append GRPO row to `ml/eval/reports/comparison.md`.

**DoD:** Fine-tuned `Qwen/Qwen3.5-4B` checkpoint saved on Modal Volume with verified quantitative gains over baseline.

---

## Phase 5 — Modal Model Serving API (~45 min)
- [ ] Implement `ml/serve/api.py` (Modal FastAPI + vLLM/Transformers) loading the fine-tuned `Qwen/Qwen3.5-4B` checkpoint from Modal Volume.
- [ ] Expose `GET /health` and `POST /analyze` (accepts uploaded photo, runs `shared/prompts/extract_v1.txt`, validates JSON output, returns structured record + latency/model metadata).
- [ ] Add optional `?model=base|finetuned` parameter (or side-by-side compare endpoint) for live judge comparison.
- [ ] Configure CORS and verify latency & response contract with test prescription/summary images.

**DoD:** Live HTTPS Modal endpoint returning schema-valid medical records and reminders from uploaded photos.

---

## Phase 6 — Elderly-First Web App (Vite + React + Tailwind) (~2.5–3 hrs)
- [ ] Initialize `apps/web/` (Vite + React + TypeScript + Tailwind CSS, PWA metadata) and generate TypeScript types matching `shared/schema/medical_record.json`.
- [ ] Build elderly-first UI shell: high-contrast palette, large typography (18–20px+ body with instant `A+` text-size toggle), generous tap targets, clear icons, and persistent **Read Aloud** button (Web Speech API).
- [ ] Build **Scan & Upload** page: mobile camera capture (`accept="image/*" capture="environment"`), file dropzone, loading state, and 3–4 bundled demo prescriptions/summaries in `apps/web/src/assets/samples/` for 1-click judge testing.
- [ ] Build **Review & Medical Records** page: plain-language summary card, prominent yellow/red safety verification banners for low-confidence/blurry/conflicting medications, inline editing before saving, and chronological Records list persisted in IndexedDB/localStorage.
- [ ] Build **Medication Reminders** page: daily pill timeline grouped by Morning / Afternoon / Evening / Bedtime, large "Mark as Taken" buttons, browser Notification scheduling, and one-click `.ics` calendar export.
- [ ] Build **Model Proof / Benchmark** tab: renders checked-in Base vs. Fine-Tuned metrics and optional live side-by-side Base vs. Fine-Tuned extraction toggle on the current image.
- [ ] End-to-end test on desktop + mobile viewport against live Modal endpoint (including blurry/non-medical safety cases).

**DoD:** Working, responsive, elderly-accessible web app connected to live fine-tuned model on Modal.

---

## Phase 7 — Packaging, Deployment & Competition Submission (~45 min)
- [ ] Write root `README.md` (overview, architecture diagram, reproducible Halo + Modal commands, Base vs. Fine-Tuned benchmark table, medical safety disclaimer).
- [ ] Write `docs/ARCHITECTURE.md` and `apps/mobile/README.md` (documenting how the future mobile app reuses `shared/` and Modal `/analyze`).
- [ ] Deploy web app frontend (static build) and verify live demo URL end-to-end.
- [ ] Record 60–90s demo video (photo scan → elderly summary + voice readout → reminders + `.ics` → safety flag on blurry dose → Base vs. Fine-tuned benchmark).
- [ ] Submit Halo Competition application before **November 30**.

**DoD:** Publicly reviewable repo, deployed demo, benchmark report, and demo recording ready for submission.

---

## Phase 8 — Future Backlog (Post-Competition / Mobile App)
- [~] Scaffold `apps/mobile/` (Expo / React Native) consuming the same `shared/` schema and Modal `/analyze` API.
- [~] Native local push notifications with snooze/caregiver escalation when a dose is missed.
- [~] Add "Verify My Pill" camera check using `OUTLAW83/pills_inside_bottles` / C3PI pill datasets.
- [~] Caregiver sync backend (encrypted cloud records + multi-device reminder status).
- [~] Explore quantized on-device inference (`Qwen3.5-2B` / `4B` GGUF/MLX/ExecuTorch) for offline privacy.
