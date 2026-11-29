# ClearMed Companion — Future Mobile App (`apps/mobile/`)

> **Status:** Planned for Phase 8 (post-competition).  
> The competition v1 ships as an elderly-accessible PWA in [`apps/web/`](../web/) powered by the live Modal API. This directory documents how the future **Expo / React Native** mobile app plugs directly into the existing shared contract and Modal backend without duplicating any ML or clinical logic.

---

## 1. Shared Assets Reused Directly

| Layer | Source in Repo | How `apps/mobile/` Reuses It |
| :--- | :--- | :--- |
| **Canonical Output Schema** | [`shared/schema/medical_record.json`](../../shared/schema/medical_record.json) | Single source of truth for runtime validation & TypeScript types (`MedicalRecord`, `MedicationItem`, `ProposedAction`, `SafetyFlag`). |
| **Extraction Prompt** | [`shared/prompts/extract_v1.txt`](../../shared/prompts/extract_v1.txt) | Executed server-side on Modal — mobile never needs to bundle or drift prompt versions. |
| **Modal Inference API** | [`ml/serve/api.py`](../../ml/serve/api.py) (`POST /analyze`, `GET /health`, `POST /compare`) | Upload camera JPEG via `multipart/form-data` (`file`) to `https://curious1n--elderly-medical-agent-api.us-east.modal.run/analyze?model=finetuned`. |
| **Pure Clinical Logic** | [`apps/web/src/lib/schedule.ts`](../web/src/lib/schedule.ts), [`reconciliation.ts`](../web/src/lib/reconciliation.ts), and pure state reducers in [`storage.ts`](../web/src/lib/storage.ts) | Extract into a shared workspace package (`packages/core/`) — `schedule.ts`, `reconciliation.ts`, and pure reducers (`applyConfirmedDraftToState`, `toggleTakenInState`, `resumePausedReminderInState`) have zero DOM dependencies while IndexedDB/localStorage persistence swaps to `expo-sqlite` / `AsyncStorage`. |

---

## 2. Mobile-Native Upgrades Planned for Phase 8

1. **Guided Camera Capture (`expo-camera` + `expo-image-manipulator`):**
   - Live framing overlay for pill bottles and US discharge pages, automatic orientation normalization, and glare/blur pre-check before upload.
2. **Reliable Local Push Notifications (`expo-notifications`):**
   - Native iOS/Android scheduled local alarms for `state === "active"` reminders that fire even when the app is closed, with Snooze (15 min) and Caregiver Escalation hooks.
   - Automatic notification cancellation whenever a medication transitions to `paused` (`mark_held`) or `discontinued` (`mark_discontinued`).
3. **Offline-First Local Storage (`expo-sqlite` / `AsyncStorage`):**
   - Replaces browser IndexedDB while preserving the exact `PersistedAppState` schema, SHA-256 duplicate-upload index (`expo-crypto`), and audit trail.
4. **Native Accessibility & Voice:**
   - Honors iOS Dynamic Type / Android Font Scale natively (`allowFontScaling`), VoiceOver / TalkBack semantics, and native TTS via `expo-speech`.
5. **Future Clinical Features:**
   - "Verify My Pill" camera check (`OUTLAW83/pills_inside_bottles` / C3PI).
   - Encrypted caregiver sync backend for multi-device adherence visibility.
   - Quantized on-device `Qwen3.5-4B` (MLX / ExecuTorch / GGUF) fallback for offline privacy.

---

## 3. Minimal API Request Contract for Mobile

```ts
// Upload a captured photo directly to the live Modal FastAPI gateway
const formData = new FormData();
formData.append("file", {
  uri: photo.uri,
  name: "paperwork.jpg",
  type: "image/jpeg",
} as unknown as Blob);

const res = await fetch(
  "https://curious1n--elderly-medical-agent-api.us-east.modal.run/analyze?model=finetuned",
  {
    method: "POST",
    body: formData,
  },
);
const payload = await res.json();
// payload.record conforms to shared/schema/medical_record.json
// payload.validation.schema_valid === true
// payload.metadata.image_sha256 used for duplicate-upload protection
```
