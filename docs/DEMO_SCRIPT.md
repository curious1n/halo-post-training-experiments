# 75-Second Competition Demo Recording Script

**Target:** White Circle Halo Competition (**Best use of Modal** track)  
**Live Demo URL:** `https://curious1n--elderly-medical-agent-web.us-east.modal.run`  
**Live Modal API:** `https://curious1n--elderly-medical-agent-api.us-east.modal.run`  
**Prep Tip:** Because `ml/serve/api.py` uses `scaledown_window=30` to keep idle GPU spend at $0, warm **both** `finetuned` and `base` H100 containers right before pressing record by opening **Model Proof** and clicking `Run Live Compare on Modal` once (or temporarily bumping `scaledown_window=300` during the recording session). If you saved any prior test items on **Today**, click `Reset Demo Data` before starting.

---

## Shot-by-Shot Timeline (~75–85 seconds)

### 0:00–0:10 — Hook & Elderly-First Setup (**Add Photo**)
- **On Screen:** Open live demo URL at desktop width. Show header (`Modal H100 Ready`), click **`A+ Larger Text`** briefly so judges see live elderly typography scaling, then click **`Load Starter Regimen`** (loads `Jardiance 25 mg` & `Glipizide 10 mg`).
- **Narration:** *"Older adults leave visits with confusing paperwork. ClearMed Companion uses a single `Qwen3.5-4B` vision-language model fine-tuned with White Circle Halo on Modal H100 to answer: what did the paperwork say, and what do I need to remember today?"*

### 0:10–0:25 — Live Prescription Scan & Prescribed vs. Suggested Review (**Review**)
- **On Screen:** Click **`Scan Prescription`** (`diag15_102_rx_mixed.png`). When **Review** opens, zoom the **Original Photo** side-by-side, point to the verbatim **`source_quote`** beneath each drug, highlight **Prescribed time** (`7:30 AM`, `7:30 PM` on Diltiazem) vs. **Suggested time — adjust to your routine** (Lasix, Lisinopril), click **`Confirm to Activate & Save`**, and confirm inside the native modal gate.
- **Narration:** *"Nothing activates automatically. Patients compare the zoomable photo against exact verbatim quotes, see literally prescribed times separated from suggested routine times, and confirm explicitly."*

### 0:25–0:42 — Discharge Summary Reconciliation + Today + Voice + `.ics` (**Today**)
- **On Screen:** On **Today**, click **`Mark as Taken`** on one dose (toggles to **`Taken ✓ (Undo)`**), click **`Export Calendar (.ics)`** and **`Read Today Aloud`** briefly. Jump to **Add Photo**, click **`Scan Stop + Hold + PRN`** (`diag15_104_discharge_mixed.png`), highlight Jardiance auto-matched to **Temporarily On Hold** (`3 days prior to procedure on 2026-12-09`), Glipizide auto-matched to **Permanently Stopped**, and Famotidine kept **As-Needed (No Daily Alarm)**. Confirm and show **Paused / On Hold** + **Permanently Stopped** on **Today**.
- **Narration:** *"When a discharge summary arrives, the fine-tuned model separates temporary holds, permanent stops, and PRN medicines — automatically pausing Jardiance with its resume condition and stopping Glipizide so dangerous alarms disappear."*

### 0:42–0:58 — Live Base vs. Halo SFT Safety Contrast (**Model Proof**)
- **On Screen:** Open **Model Proof** tab. Click **`Run Live Compare on Modal`** on the **Glare-Obscured Pill Bottle** (`diag15_111_glare_bottle.png`). Show the side-by-side result: Base `Qwen3.5-4B` hallucinates `1 TABLET → create_reminder`, while Halo SFT safely outputs `dosage: null → needs_review`.
- **Narration:** *"Running both models live in parallel on Modal H100s shows why post-training matters: on a glare-obscured Digoxin bottle, untouched Base Qwen3.5-4B hallucinates a dose and schedules an alarm, while our Halo SFT checkpoint refuses to guess and flags Needs Review."*

### 0:58–1:15 — Quantitative Proof & Honest Failure Note (**Model Proof**)
- **On Screen:** Scroll across the hero cards (`9.8% → 0.0%` Prediction-Side False Reminder Rate, `11.3% → 0.0%` Ineligible Leakage, `52.9% → 100.0%` Safety Abstention Recall, `35%` faster latency) and the **69-case uncontaminated holdout table**, then pause on the **Honest Remaining Real Failure** card (`hold_35_caregiver_mixed` misreading `9:30 PM` as `9:50 PM`).
- **Narration:** *"Across 69 uncontaminated holdout cases, Halo SFT cut false reminders from 9.8% to 0% and raised safety abstention recall from 52.9% to 100%. And we highlight our one remaining real failure — misreading 9:30 PM as 9:50 PM on a degraded caregiver note — which is exactly why our Review confirmation gate stays mandatory."*
