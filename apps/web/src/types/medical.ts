/**
 * Canonical TypeScript types matching `shared/schema/medical_record.json`
 * and Modal FastAPI serving contracts (`ml/serve/api.py`).
 */

export type DocumentType =
  | "prescription"
  | "discharge_summary"
  | "lab_report"
  | "pill_bottle"
  | "caregiver_note"
  | "non_medical";

export type TimingPeriod = "morning" | "afternoon" | "evening" | "bedtime";

export type WithFood =
  | "before_meal"
  | "with_meal"
  | "after_meal"
  | "empty_stomach"
  | "no_restriction"
  | null;

export type ProposedAction =
  | "create_reminder"
  | "log_history_event"
  | "mark_discontinued"
  | "mark_held"
  | "prn_no_schedule"
  | "needs_review";

export type SafetySeverity = "info" | "warning" | "critical";

export type SafetyFlagCode =
  | "unreadable_or_cropped_dose"
  | "uncertain_dose_status"
  | "discontinued_medication"
  | "temporarily_held_medication"
  | "duplicate_drug_class"
  | "interaction_warning"
  | "non_medical_image"
  | "missing_or_ambiguous_schedule"
  | "other_safety_concern";

export interface MedicationItem {
  name: string;
  generic_name: string | null;
  dosage: string | null;
  frequency_raw: string | null;
  doses_per_day: number | null;
  timing_periods: TimingPeriod[];
  explicit_times: string[];
  with_food: WithFood;
  duration_days: number | null;
  proposed_action: ProposedAction;
  effective_date: string | null;
  hold_until_or_condition: string | null;
  reported_time: string | null;
  source_quote: string;
  warnings: string[];
  confidence: number;
  needs_verification: boolean;
}

export interface ClinicalSummary {
  diagnoses: string[];
  vitals: Record<string, string | number | null>;
  follow_ups: string[];
  doctor_instructions: string | null;
}

export interface SafetyFlag {
  severity: SafetySeverity;
  code: SafetyFlagCode;
  message: string;
}

export interface MedicalRecord {
  document_type: DocumentType;
  document_date: string | null;
  medications: MedicationItem[];
  clinical_summary: ClinicalSummary;
  elderly_summary: string;
  safety_flags: SafetyFlag[];
}

export type ModelVariant = "finetuned" | "base";

export interface ValidationInfo {
  strict_json_valid: boolean;
  lenient_json_valid: boolean;
  schema_valid: boolean;
  strict_schema_valid: boolean;
  errors: string[];
}

export interface ResponseMetadata {
  model: ModelVariant;
  model_id: string;
  base_model: string;
  prompt_version: string;
  schema_version: string;
  latency_ms: number;
  inference_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  image_width: number;
  image_height: number;
  image_sha256: string;
  gpu: string;
  attn_implementation: string;
  raw_output: string | null;
}

export interface AnalyzeResponse {
  record: MedicalRecord | null;
  validation: ValidationInfo;
  metadata: ResponseMetadata;
}

export interface ActionDifference {
  medication: string;
  base_action: string | null;
  finetuned_action: string | null;
  base_dosage: string | null;
  finetuned_dosage: string | null;
  changed_fields: string[];
}

export interface ComparisonSummary {
  total_latency_ms: number;
  image_sha256: string;
  finetuned_schema_valid: boolean | null;
  base_schema_valid: boolean | null;
  finetuned_document_type: string | null;
  base_document_type: string | null;
  document_date_differs: boolean | null;
  finetuned_medication_count: number | null;
  base_medication_count: number | null;
  finetuned_reminder_count: number | null;
  base_reminder_count: number | null;
  finetuned_needs_review_count: number | null;
  base_needs_review_count: number | null;
  action_differences: ActionDifference[];
}

export interface CompareResponse {
  finetuned: AnalyzeResponse | null;
  base: AnalyzeResponse | null;
  errors: Record<string, string>;
  comparison: ComparisonSummary;
}

export interface ModelStatus {
  model_id: string;
  checkpoint_ready: boolean;
  base_model: string;
  training_method: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  default_model: ModelVariant;
  available_models: ModelVariant[];
  models: Record<ModelVariant, ModelStatus>;
  prompt_version: string;
  schema_version: string;
  max_upload_mb: number;
  gpu: string;
  auth_required?: boolean;
}

/* -------------------------------------------------------------------------- */
/* App Stateful Layer Types (Drafts, Reminders, Reconciliation, History)      */
/* -------------------------------------------------------------------------- */

export type TimeSource = "prescribed" | "suggested" | "custom";

export interface ScheduledTimeSlot {
  id: string;
  time: string; // HH:MM 24h
  period: TimingPeriod;
  source: TimeSource;
}

export type ReminderState = "active" | "paused" | "discontinued";

export interface StoredReminder {
  id: string;
  name: string;
  genericName: string | null;
  normalizedKey: string;
  dosage: string | null;
  frequencyRaw: string | null;
  withFood: WithFood;
  durationDays: number | null;
  timeSlots: ScheduledTimeSlot[];
  state: ReminderState;
  effectiveDate: string | null;
  holdUntilOrCondition: string | null;
  sourceQuote: string;
  warnings: string[];
  sourceDocumentId: string;
  createdAt: string;
  updatedAt: string;
  stateHistory: Array<{
    state: ReminderState;
    at: string;
    reason: string;
    documentId?: string;
  }>;
}

export interface PrnItem {
  id: string;
  name: string;
  genericName: string | null;
  dosage: string | null;
  frequencyRaw: string | null;
  sourceQuote: string;
  warnings: string[];
  sourceDocumentId: string;
  createdAt: string;
}

export type HistoryEventKind =
  | "caregiver_dose"
  | "document_confirmed"
  | "reminder_activated"
  | "reminder_paused"
  | "reminder_discontinued"
  | "reminder_resumed"
  | "needs_review_logged";

export interface HistoryEvent {
  id: string;
  kind: HistoryEventKind;
  date: string; // YYYY-MM-DD
  reportedTime: string | null;
  title: string;
  detail: string;
  sourceQuote: string | null;
  documentId: string | null;
  createdAt: string;
}

export interface SavedDocument {
  id: string;
  imageSha256: string;
  fileName: string;
  documentType: DocumentType;
  documentDate: string | null;
  elderlySummary: string;
  record: MedicalRecord;
  modelUsed: ModelVariant;
  latencyMs: number;
  scannedAt: string;
  confirmedAt: string | null;
}

export interface AppPreferences {
  largeText: boolean;
  notificationsEnabled: boolean;
  apiBaseUrlOverride: string | null;
}

export interface PersistedAppState {
  version: number;
  documents: SavedDocument[];
  reminders: StoredReminder[];
  prnItems: PrnItem[];
  historyEvents: HistoryEvent[];
  takenLog: Record<string, string>; // key: `${date}::${reminderId}::${time}` -> ISO timestamp
  preferences: AppPreferences;
}

export interface ActiveDraft {
  id: string;
  imageUrl: string;
  file: File | Blob;
  fileName: string;
  imageSha256: string;
  response: AnalyzeResponse;
  duplicateOf: SavedDocument | null;
  createdAt: string;
}
