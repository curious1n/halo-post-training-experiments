import type {
  HistoryEvent,
  PersistedAppState,
  PrnItem,
  ReminderState,
  SavedDocument,
  ScheduledTimeSlot,
  StoredReminder,
  WithFood,
} from "../types/medical";
import { getMedicationNormalizedKey } from "./reconciliation";
import { getLocalDateIso, inferPeriodFromTime, isValidClockTime } from "./schedule";

const DB_NAME = "elderly-medical-agent-db";
const DB_VERSION = 1;
const STORE_NAME = "app_state";
const STATE_KEY = "singleton";
const LS_FALLBACK_KEY = "clearmed_companion_state_v1";

// Serialize IndexedDB saves so rapid state updates never commit out of order.
let saveQueue: Promise<void> = Promise.resolve();

export function createInitialState(): PersistedAppState {
  return {
    version: 1,
    documents: [],
    reminders: [],
    prnItems: [],
    historyEvents: [],
    takenLog: {},
    preferences: {
      largeText: false,
      notificationsEnabled: false,
      apiBaseUrlOverride: null,
    },
  };
}

function isValidPersistedState(raw: unknown): raw is PersistedAppState {
  if (!raw || typeof raw !== "object") return false;
  const obj = raw as Record<string, unknown>;
  return (
    Array.isArray(obj.documents) &&
    Array.isArray(obj.reminders) &&
    Array.isArray(obj.historyEvents) &&
    typeof obj.takenLog === "object" &&
    obj.takenLog !== null
  );
}

function normalizeState(raw: Partial<PersistedAppState>): PersistedAppState {
  const base = createInitialState();
  return {
    version: 1,
    documents: Array.isArray(raw.documents) ? raw.documents : base.documents,
    reminders: Array.isArray(raw.reminders) ? raw.reminders : base.reminders,
    prnItems: Array.isArray(raw.prnItems) ? raw.prnItems : base.prnItems,
    historyEvents: Array.isArray(raw.historyEvents)
      ? raw.historyEvents
      : base.historyEvents,
    takenLog:
      raw.takenLog && typeof raw.takenLog === "object"
        ? raw.takenLog
        : base.takenLog,
    preferences: {
      ...base.preferences,
      ...(raw.preferences || {}),
    },
  };
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () =>
      reject(request.error || new Error("IndexedDB open failed"));
  });
}

function readFromLocalStorage(): PersistedAppState | null {
  try {
    if (typeof localStorage === "undefined") return null;
    const raw = localStorage.getItem(LS_FALLBACK_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return isValidPersistedState(parsed) ? normalizeState(parsed) : null;
  } catch {
    return null;
  }
}

function writeToLocalStorage(state: PersistedAppState): void {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(LS_FALLBACK_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota or private-mode localStorage errors
  }
}

export async function loadAppState(): Promise<PersistedAppState> {
  try {
    const db = await openDb();
    try {
      const loaded = await new Promise<PersistedAppState | null>(
        (resolve, reject) => {
          const tx = db.transaction(STORE_NAME, "readonly");
          const store = tx.objectStore(STORE_NAME);
          const req = store.get(STATE_KEY);
          req.onsuccess = () => {
            const val = req.result;
            resolve(isValidPersistedState(val) ? normalizeState(val) : null);
          };
          req.onerror = () => reject(req.error);
          tx.onabort = () => reject(tx.error || new Error("IDB read aborted"));
        },
      );
      if (loaded) return loaded;
    } finally {
      db.close();
    }
  } catch {
    // Fall back to localStorage cleanly
  }

  return readFromLocalStorage() || createInitialState();
}

export function saveAppState(state: PersistedAppState): Promise<void> {
  writeToLocalStorage(state);
  saveQueue = saveQueue
    .catch(() => {})
    .then(async () => {
      try {
        const db = await openDb();
        try {
          await new Promise<void>((resolve, reject) => {
            const tx = db.transaction(STORE_NAME, "readwrite");
            const store = tx.objectStore(STORE_NAME);
            store.put(state, STATE_KEY);
            tx.oncomplete = () => resolve();
            tx.onerror = () => reject(tx.error || new Error("IDB write failed"));
            tx.onabort = () => reject(tx.error || new Error("IDB write aborted"));
          });
        } finally {
          db.close();
        }
      } catch {
        // localStorage fallback already persisted above
      }
    });
  return saveQueue;
}

/**
 * Duplicate-upload protection: returns a previously saved document matching the exact
 * photo SHA-256 hash so re-uploading the same photo never silently duplicates reminders.
 */
export function findDuplicateDocumentByHash(
  state: PersistedAppState,
  imageSha256: string,
): SavedDocument | null {
  const target = imageSha256.trim().toLowerCase();
  if (!target) return null;
  return (
    state.documents.find(
      (doc) => doc.imageSha256.trim().toLowerCase() === target,
    ) || null
  );
}

export function makeTakenKey(
  dateIso: string,
  reminderId: string,
  time24: string,
): string {
  return `${dateIso}::${reminderId}::${time24}`;
}

export function toggleTakenInState(
  state: PersistedAppState,
  dateIso: string,
  reminderId: string,
  time24: string,
  nowIso: string = new Date().toISOString(),
): PersistedAppState {
  const key = makeTakenKey(dateIso, reminderId, time24);
  const nextTaken = { ...state.takenLog };
  if (nextTaken[key]) {
    delete nextTaken[key];
  } else {
    nextTaken[key] = nowIso;
  }
  return {
    ...state,
    takenLog: nextTaken,
  };
}

export interface ConfirmedDraftDecision {
  index: number;
  include: boolean;
  action:
    | "create_reminder"
    | "log_history_event"
    | "mark_held"
    | "mark_discontinued"
    | "prn_no_schedule"
    | "needs_review";
  name: string;
  genericName: string | null;
  dosage: string | null;
  frequencyRaw: string | null;
  withFood: WithFood;
  durationDays: number | null;
  timeSlots: ScheduledTimeSlot[];
  effectiveDate: string | null;
  holdUntilOrCondition: string | null;
  reportedTime: string | null;
  sourceQuote: string;
  warnings: string[];
  /** Existing reminder ID selected for reconciliation (pause / discontinue) */
  reconcileReminderId: string | null;
  /** When `create_reminder` matches an existing active reminder: update it instead of duplicating */
  updateExistingReminderId: string | null;
}

export interface ApplyConfirmationResult {
  nextState: PersistedAppState;
  counts: {
    activated: number;
    updated: number;
    paused: number;
    discontinued: number;
    historyLogged: number;
    prnSaved: number;
    needsReviewLogged: number;
  };
}

function makeId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function deduplicateValidTimeSlots(
  slots: ScheduledTimeSlot[],
): ScheduledTimeSlot[] {
  const seen = new Set<string>();
  const out: ScheduledTimeSlot[] = [];
  for (const slot of slots) {
    const trimmed = slot.time.trim();
    if (!isValidClockTime(trimmed) || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push({
      ...slot,
      time: trimmed,
      period: inferPeriodFromTime(trimmed),
    });
  }
  return out.sort((a, b) => a.time.localeCompare(b.time));
}

/**
 * Pure, deterministic state reducer applying a user-confirmed draft review:
 * - Saves document record (deduplicating by non-empty SHA-256 if re-confirmed)
 * - Defense-in-depth: refuses to activate a `create_reminder` with blank name, blank dosage, or empty timeSlots
 * - Reconciles `mark_held` -> `paused` and `mark_discontinued` -> `discontinued`
 *   on matched existing reminders (and deduplicates standalone holds/stops on re-confirm)
 * - Logs `log_history_event` entries into the dated Caregiver & Document History feed
 * - Saves `prn_no_schedule` entries separately (never creating daily alarms)
 */
export function applyConfirmedDraftToState(
  state: PersistedAppState,
  doc: SavedDocument,
  decisions: ConfirmedDraftDecision[],
  nowIso: string = new Date().toISOString(),
): ApplyConfirmationResult {
  const todayIso = doc.documentDate || getLocalDateIso(new Date(nowIso));
  let reminders = [...state.reminders];
  const prnItems = [...state.prnItems];
  const historyEvents: HistoryEvent[] = [...state.historyEvents];

  const counts = {
    activated: 0,
    updated: 0,
    paused: 0,
    discontinued: 0,
    historyLogged: 0,
    prnSaved: 0,
    needsReviewLogged: 0,
  };

  for (const item of decisions) {
    if (!item.include) continue;

    const cleanName = item.name.trim();
    const cleanDosage = item.dosage?.trim() ? item.dosage.trim() : null;
    const normalizedKey = getMedicationNormalizedKey({
      name: cleanName || item.name,
      genericName: item.genericName,
    });

    if (item.action === "create_reminder") {
      const validSlots = deduplicateValidTimeSlots(item.timeSlots);
      // Defense-in-depth safety guard: never activate a reminder with missing name, dosage, or times
      if (!cleanName || !cleanDosage || validSlots.length === 0) {
        counts.needsReviewLogged += 1;
        historyEvents.unshift({
          id: makeId("evt"),
          kind: "needs_review_logged",
          date: todayIso,
          reportedTime: null,
          title: `Kept unscheduled (incomplete info): ${cleanName || "Unknown medication"}`,
          detail:
            "Missing medication name, dosage, or valid reminder time — kept off daily alarms for safety.",
          sourceQuote: item.sourceQuote,
          documentId: doc.id,
          createdAt: nowIso,
        });
        continue;
      }

      const targetExisting = item.updateExistingReminderId
        ? reminders.find((r) => r.id === item.updateExistingReminderId)
        : undefined;

      if (targetExisting) {
        reminders = reminders.map((rem) => {
          if (rem.id !== targetExisting.id) return rem;
          return {
            ...rem,
            name: cleanName,
            genericName: item.genericName,
            normalizedKey,
            dosage: cleanDosage,
            frequencyRaw: item.frequencyRaw,
            withFood: item.withFood,
            durationDays: item.durationDays,
            timeSlots: validSlots,
            state: "active" as ReminderState,
            effectiveDate: item.effectiveDate,
            holdUntilOrCondition: null,
            sourceQuote: item.sourceQuote,
            warnings: item.warnings,
            sourceDocumentId: doc.id,
            updatedAt: nowIso,
            stateHistory: [
              ...rem.stateHistory,
              {
                state: "active",
                at: nowIso,
                reason: `Updated from ${doc.fileName}`,
                documentId: doc.id,
              },
            ],
          };
        });
        counts.updated += 1;
        historyEvents.unshift({
          id: makeId("evt"),
          kind: "reminder_activated",
          date: todayIso,
          reportedTime: null,
          title: `Updated reminder: ${cleanName} (${cleanDosage})`,
          detail: `Updated daily times from ${doc.fileName}.`,
          sourceQuote: item.sourceQuote,
          documentId: doc.id,
          createdAt: nowIso,
        });
      } else {
        const newReminder: StoredReminder = {
          id: makeId("rem"),
          name: cleanName,
          genericName: item.genericName,
          normalizedKey,
          dosage: cleanDosage,
          frequencyRaw: item.frequencyRaw,
          withFood: item.withFood,
          durationDays: item.durationDays,
          timeSlots: validSlots,
          state: "active",
          effectiveDate: item.effectiveDate,
          holdUntilOrCondition: null,
          sourceQuote: item.sourceQuote,
          warnings: item.warnings,
          sourceDocumentId: doc.id,
          createdAt: nowIso,
          updatedAt: nowIso,
          stateHistory: [
            {
              state: "active",
              at: nowIso,
              reason: `Confirmed from ${doc.fileName}`,
              documentId: doc.id,
            },
          ],
        };
        reminders.push(newReminder);
        counts.activated += 1;
        historyEvents.unshift({
          id: makeId("evt"),
          kind: "reminder_activated",
          date: todayIso,
          reportedTime: null,
          title: `Activated daily reminder: ${cleanName} (${cleanDosage})`,
          detail: `${validSlots.length} daily time(s) confirmed.`,
          sourceQuote: item.sourceQuote,
          documentId: doc.id,
          createdAt: nowIso,
        });
      }
      continue;
    }

    if (item.action === "mark_held") {
      const holdDetail = [
        item.effectiveDate ? `Effective ${item.effectiveDate}` : null,
        item.holdUntilOrCondition ? `Hold: ${item.holdUntilOrCondition}` : null,
      ]
        .filter(Boolean)
        .join(" · ");

      const targetReminder =
        (item.reconcileReminderId
          ? reminders.find((r) => r.id === item.reconcileReminderId)
          : undefined) ||
        reminders.find(
          (r) => r.state === "paused" && r.normalizedKey === normalizedKey,
        );

      if (targetReminder) {
        reminders = reminders.map((rem) => {
          if (rem.id !== targetReminder.id) return rem;
          return {
            ...rem,
            state: "paused" as ReminderState,
            effectiveDate: item.effectiveDate ?? rem.effectiveDate,
            holdUntilOrCondition: item.holdUntilOrCondition,
            sourceQuote: item.sourceQuote,
            updatedAt: nowIso,
            stateHistory: [
              ...rem.stateHistory,
              {
                state: "paused",
                at: nowIso,
                reason: holdDetail || `Paused from ${doc.fileName}`,
                documentId: doc.id,
              },
            ],
          };
        });
      } else {
        reminders.push({
          id: makeId("rem"),
          name: cleanName || item.name,
          genericName: item.genericName,
          normalizedKey,
          dosage: cleanDosage,
          frequencyRaw: item.frequencyRaw,
          withFood: item.withFood,
          durationDays: item.durationDays,
          timeSlots: [],
          state: "paused",
          effectiveDate: item.effectiveDate,
          holdUntilOrCondition: item.holdUntilOrCondition,
          sourceQuote: item.sourceQuote,
          warnings: item.warnings,
          sourceDocumentId: doc.id,
          createdAt: nowIso,
          updatedAt: nowIso,
          stateHistory: [
            {
              state: "paused",
              at: nowIso,
              reason: holdDetail || `Temporarily held per ${doc.fileName}`,
              documentId: doc.id,
            },
          ],
        });
      }
      counts.paused += 1;
      historyEvents.unshift({
        id: makeId("evt"),
        kind: "reminder_paused",
        date: todayIso,
        reportedTime: null,
        title: `Temporarily paused: ${cleanName || item.name}${cleanDosage ? ` (${cleanDosage})` : ""}`,
        detail: holdDetail || "Placed on temporary hold per paperwork.",
        sourceQuote: item.sourceQuote,
        documentId: doc.id,
        createdAt: nowIso,
      });
      continue;
    }

    if (item.action === "mark_discontinued") {
      const stopDetail = item.effectiveDate
        ? `Discontinued effective ${item.effectiveDate}`
        : "Permanently discontinued per paperwork.";

      const targetReminder =
        (item.reconcileReminderId
          ? reminders.find((r) => r.id === item.reconcileReminderId)
          : undefined) ||
        reminders.find(
          (r) => r.state === "discontinued" && r.normalizedKey === normalizedKey,
        );

      if (targetReminder) {
        reminders = reminders.map((rem) => {
          if (rem.id !== targetReminder.id) return rem;
          return {
            ...rem,
            state: "discontinued" as ReminderState,
            effectiveDate: item.effectiveDate ?? rem.effectiveDate,
            holdUntilOrCondition: null,
            sourceQuote: item.sourceQuote,
            updatedAt: nowIso,
            stateHistory: [
              ...rem.stateHistory,
              {
                state: "discontinued",
                at: nowIso,
                reason: stopDetail,
                documentId: doc.id,
              },
            ],
          };
        });
      } else {
        reminders.push({
          id: makeId("rem"),
          name: cleanName || item.name,
          genericName: item.genericName,
          normalizedKey,
          dosage: cleanDosage,
          frequencyRaw: item.frequencyRaw,
          withFood: item.withFood,
          durationDays: item.durationDays,
          timeSlots: [],
          state: "discontinued",
          effectiveDate: item.effectiveDate,
          holdUntilOrCondition: null,
          sourceQuote: item.sourceQuote,
          warnings: item.warnings,
          sourceDocumentId: doc.id,
          createdAt: nowIso,
          updatedAt: nowIso,
          stateHistory: [
            {
              state: "discontinued",
              at: nowIso,
              reason: stopDetail,
              documentId: doc.id,
            },
          ],
        });
      }
      counts.discontinued += 1;
      historyEvents.unshift({
        id: makeId("evt"),
        kind: "reminder_discontinued",
        date: todayIso,
        reportedTime: null,
        title: `Permanently stopped: ${cleanName || item.name}${cleanDosage ? ` (${cleanDosage})` : ""}`,
        detail: stopDetail,
        sourceQuote: item.sourceQuote,
        documentId: doc.id,
        createdAt: nowIso,
      });
      continue;
    }

    if (item.action === "log_history_event") {
      counts.historyLogged += 1;
      historyEvents.unshift({
        id: makeId("evt"),
        kind: "caregiver_dose",
        date: todayIso,
        reportedTime: item.reportedTime,
        title: `Caregiver note: ${cleanName || item.name}${cleanDosage ? ` (${cleanDosage})` : ""}`,
        detail: item.reportedTime
          ? `Recorded past dose at ${item.reportedTime} (no recurring alarm created).`
          : "Recorded past dose from caregiver note (no recurring alarm created).",
        sourceQuote: item.sourceQuote,
        documentId: doc.id,
        createdAt: nowIso,
      });
      continue;
    }

    if (item.action === "prn_no_schedule") {
      const existingPrn = prnItems.find(
        (p) =>
          getMedicationNormalizedKey({ name: p.name, genericName: p.genericName }) ===
          normalizedKey,
      );
      if (!existingPrn) {
        const prn: PrnItem = {
          id: makeId("prn"),
          name: cleanName || item.name,
          genericName: item.genericName,
          dosage: cleanDosage,
          frequencyRaw: item.frequencyRaw,
          sourceQuote: item.sourceQuote,
          warnings: item.warnings,
          sourceDocumentId: doc.id,
          createdAt: nowIso,
        };
        prnItems.push(prn);
      }
      counts.prnSaved += 1;
      continue;
    }

    if (item.action === "needs_review") {
      counts.needsReviewLogged += 1;
      historyEvents.unshift({
        id: makeId("evt"),
        kind: "needs_review_logged",
        date: todayIso,
        reportedTime: null,
        title: `Needs doctor/pharmacist check: ${cleanName || item.name}`,
        detail:
          cleanDosage === null
            ? "Dosage was unreadable or uncertain — kept unscheduled for safety."
            : "Flagged for verification — kept unscheduled for safety.",
        sourceQuote: item.sourceQuote,
        documentId: doc.id,
        createdAt: nowIso,
      });
    }
  }

  // Record document confirmation event in Caregiver & Document History
  historyEvents.unshift({
    id: makeId("evt"),
    kind: "document_confirmed",
    date: todayIso,
    reportedTime: null,
    title: `Reviewed ${doc.documentType.replace(/_/g, " ")} (${doc.fileName})`,
    detail: doc.elderlySummary,
    sourceQuote: null,
    documentId: doc.id,
    createdAt: nowIso,
  });

  // Deduplicate saved document by non-empty SHA-256 (avoid collapsing unhashed docs)
  const confirmedDoc: SavedDocument = { ...doc, confirmedAt: nowIso };
  const docHash = doc.imageSha256.trim().toLowerCase();
  const filteredDocs = docHash
    ? state.documents.filter(
        (d) => d.imageSha256.trim().toLowerCase() !== docHash,
      )
    : state.documents;

  return {
    nextState: {
      ...state,
      documents: [confirmedDoc, ...filteredDocs],
      reminders,
      prnItems,
      historyEvents,
    },
    counts,
  };
}

/**
 * Explicitly resume a paused medication after user confirmation.
 * Accepts optional user-selected resume time & dosage when resuming a standalone hold.
 */
export function resumePausedReminderInState(
  state: PersistedAppState,
  reminderId: string,
  options: {
    resumeTime?: string;
    dosage?: string | null;
    nowIso?: string;
  } = {},
): PersistedAppState {
  const target = state.reminders.find((r) => r.id === reminderId);
  if (!target || target.state !== "paused") return state;

  const nowIso = options.nowIso || new Date().toISOString();
  const safeTime =
    options.resumeTime && isValidClockTime(options.resumeTime)
      ? options.resumeTime.trim()
      : "08:00";

  const updatedSlots: ScheduledTimeSlot[] =
    target.timeSlots.length > 0
      ? target.timeSlots
      : [
          {
            id: `resumed-${Date.now()}`,
            time: safeTime,
            period: inferPeriodFromTime(safeTime),
            source: "custom",
          },
        ];

  const resolvedDosage =
    options.dosage !== undefined && options.dosage?.trim()
      ? options.dosage.trim()
      : target.dosage;

  const reminders = state.reminders.map((rem) =>
    rem.id === reminderId
      ? {
          ...rem,
          dosage: resolvedDosage,
          state: "active" as ReminderState,
          timeSlots: updatedSlots,
          holdUntilOrCondition: null,
          updatedAt: nowIso,
          stateHistory: [
            ...rem.stateHistory,
            {
              state: "active" as ReminderState,
              at: nowIso,
              reason: "User explicitly resumed medication after hold",
            },
          ],
        }
      : rem,
  );

  const historyEvent: HistoryEvent = {
    id: makeId("evt"),
    kind: "reminder_resumed",
    date: getLocalDateIso(new Date(nowIso)),
    reportedTime: null,
    title: `Resumed medication: ${target.name}${resolvedDosage ? ` (${resolvedDosage})` : ""}`,
    detail: "User confirmed resuming this previously paused medication.",
    sourceQuote: target.sourceQuote,
    documentId: target.sourceDocumentId,
    createdAt: nowIso,
  };

  return {
    ...state,
    reminders,
    historyEvents: [historyEvent, ...state.historyEvents],
  };
}

/**
 * Optional 1-click demo helper seeding a realistic US active regimen (Jardiance + Glipizide)
 * so judges can immediately test Hold -> Pause and Stop -> Discontinue reconciliation
 * against the bundled Hospital Discharge Summary sample (`diag15_104_discharge_mixed.png`).
 */
export function seedSampleActiveRegimen(
  state: PersistedAppState,
  nowIso: string = new Date().toISOString(),
): PersistedAppState {
  const existingKeys = new Set(
    state.reminders
      .filter((r) => r.state !== "discontinued")
      .map((r) => r.normalizedKey),
  );
  const toAdd: StoredReminder[] = [];

  if (!existingKeys.has("empagliflozin")) {
    toAdd.push({
      id: makeId("rem"),
      name: "Jardiance",
      genericName: "empagliflozin",
      normalizedKey: "empagliflozin",
      dosage: "25 mg",
      frequencyRaw: "1 tablet by mouth once daily in the morning",
      withFood: "no_restriction",
      durationDays: null,
      timeSlots: [
        {
          id: "seed-jardiance-morning",
          time: "08:00",
          period: "morning",
          source: "suggested",
        },
      ],
      state: "active",
      effectiveDate: null,
      holdUntilOrCondition: null,
      sourceQuote: "Demo starter regimen: Jardiance 25 mg once daily in the morning",
      warnings: ["Stay hydrated; follow pre-procedure hold instructions from your doctor."],
      sourceDocumentId: "demo_starter",
      createdAt: nowIso,
      updatedAt: nowIso,
      stateHistory: [
        {
          state: "active",
          at: nowIso,
          reason: "Loaded demo starter regimen",
        },
      ],
    });
  }

  if (!existingKeys.has("glipizide")) {
    toAdd.push({
      id: makeId("rem"),
      name: "Glipizide",
      genericName: "glipizide",
      normalizedKey: "glipizide",
      dosage: "10 mg",
      frequencyRaw: "1 tablet by mouth 30 minutes before breakfast",
      withFood: "before_meal",
      durationDays: null,
      timeSlots: [
        {
          id: "seed-glipizide-morning",
          time: "07:30",
          period: "morning",
          source: "suggested",
        },
      ],
      state: "active",
      effectiveDate: null,
      holdUntilOrCondition: null,
      sourceQuote: "Demo starter regimen: Glipizide 10 mg before breakfast",
      warnings: ["Watch for low blood sugar symptoms (dizziness, shakiness)."],
      sourceDocumentId: "demo_starter",
      createdAt: nowIso,
      updatedAt: nowIso,
      stateHistory: [
        {
          state: "active",
          at: nowIso,
          reason: "Loaded demo starter regimen",
        },
      ],
    });
  }

  if (toAdd.length === 0) return state;

  return {
    ...state,
    reminders: [...state.reminders, ...toAdd],
  };
}
