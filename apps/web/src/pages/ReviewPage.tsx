import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  Clock,
  FlaskConical,
  Lock,
  Plus,
  Quote,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  Volume2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { ACTION_META, ActionBadge } from "../components/ActionBadge";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { SafetyBanner } from "../components/SafetyBanner";
import { ZoomableDoc } from "../components/ZoomableDoc";
import {
  findExistingReminderForDrug,
  reconcileAgainstExistingReminders,
} from "../lib/reconciliation";
import {
  WITH_FOOD_LABELS,
  buildInitialTimeSlots,
  formatClockTime12h,
  formatIsoDateFriendly,
  inferPeriodFromTime,
  isValidClockTime,
} from "../lib/schedule";
import type { ConfirmedDraftDecision } from "../lib/storage";
import type {
  ActiveDraft,
  MedicationItem,
  PersistedAppState,
  ProposedAction,
  ScheduledTimeSlot,
  WithFood,
} from "../types/medical";

interface ReviewPageProps {
  draft: ActiveDraft | null;
  state: PersistedAppState;
  onConfirmDraft: (decisions: ConfirmedDraftDecision[]) => void;
  onDiscardDraft: () => void;
  onGoToAddPhoto: () => void;
  onGoToToday: () => void;
  onCompareCurrentDraft: () => void;
  onSpeakText: (text: string) => void;
}

interface EditableItemState {
  index: number;
  original: MedicationItem;
  include: boolean;
  action: ProposedAction;
  name: string;
  genericName: string | null;
  dosage: string;
  frequencyRaw: string | null;
  withFood: WithFood;
  durationDays: number | null;
  timeSlots: ScheduledTimeSlot[];
  effectiveDate: string | null;
  holdUntilOrCondition: string | null;
  reportedTime: string | null;
  sourceQuote: string;
  warnings: string[];
  /** Selected existing reminder ID to pause or discontinue */
  reconcileReminderId: string | null;
  /** When create_reminder matches an existing active drug: update or create new */
  duplicateMode: "update_existing" | "create_new";
  /** True when the entry requires explicit safety verification (needs_review, null dosage, or needs_verification) */
  requiresSafetyGate: boolean;
  /** Explicit safety unlock for needs_review -> create_reminder */
  userVerifiedUnlock: boolean;
}

function initEditableItems(
  draft: ActiveDraft | null,
  state: PersistedAppState,
): EditableItemState[] {
  const meds = draft?.response.record?.medications || [];
  return meds.map((med, index) => {
    // Clinical safety gate: even if an un-tuned model (e.g. Base Qwen3.5-4B) proposes
    // `create_reminder` with `dosage: null` or `needs_verification: true`, downgrade it
    // to `needs_review` so it cannot silently activate without explicit verification + dosage.
    const requiresSafetyGate =
      med.proposed_action === "needs_review" ||
      (med.proposed_action === "create_reminder" &&
        (!med.dosage?.trim() || med.needs_verification));

    const initialAction: ProposedAction = requiresSafetyGate
      ? "needs_review"
      : med.proposed_action;

    const isReconcileAction =
      initialAction === "mark_held" || initialAction === "mark_discontinued";

    const reconciliation = isReconcileAction
      ? reconcileAgainstExistingReminders(med, state.reminders)
      : null;

    return {
      index,
      original: med,
      include: true,
      action: initialAction,
      name: med.name,
      genericName: med.generic_name,
      dosage: med.dosage ?? "",
      frequencyRaw: med.frequency_raw,
      withFood: med.with_food,
      durationDays: med.duration_days,
      timeSlots: buildInitialTimeSlots(med),
      effectiveDate: med.effective_date,
      holdUntilOrCondition: med.hold_until_or_condition,
      reportedTime: med.reported_time,
      sourceQuote: med.source_quote,
      warnings: med.warnings || [],
      reconcileReminderId: reconciliation?.autoMatchedReminderId ?? null,
      duplicateMode: "update_existing",
      requiresSafetyGate,
      userVerifiedUnlock: false,
    };
  });
}

const DOC_TYPE_LABELS: Record<string, string> = {
  prescription: "Prescription",
  discharge_summary: "Hospital / Visit Discharge Summary",
  lab_report: "Lab Report",
  pill_bottle: "Pill Bottle Label",
  caregiver_note: "Caregiver Daily Note",
  non_medical: "Non-Medical Photo",
};

export function ReviewPage({
  draft,
  state,
  onConfirmDraft,
  onDiscardDraft,
  onGoToAddPhoto,
  onGoToToday,
  onCompareCurrentDraft,
  onSpeakText,
}: ReviewPageProps) {
  const [items, setItems] = useState<EditableItemState[]>(() =>
    initEditableItems(draft, state),
  );
  const [confirmOpen, setConfirmOpen] = useState(false);

  useEffect(() => {
    setItems(initEditableItems(draft, state));
    setConfirmOpen(false);
  }, [draft?.id]);

  const record = draft?.response.record ?? null;

  const existingByItemIndex = useMemo(() => {
    const map = new Map<number, ReturnType<typeof findExistingReminderForDrug>>();
    for (const item of items) {
      if (item.action === "create_reminder") {
        map.set(
          item.index,
          findExistingReminderForDrug(
            { name: item.name, generic_name: item.genericName },
            state.reminders,
          ),
        );
      }
    }
    return map;
  }, [items, state.reminders]);

  const summaryCounts = useMemo(() => {
    let activate = 0;
    let update = 0;
    let pause = 0;
    let stop = 0;
    let history = 0;
    let prn = 0;
    let reviewOnly = 0;

    for (const item of items) {
      if (!item.include) continue;
      if (item.action === "create_reminder") {
        const existing = existingByItemIndex.get(item.index);
        if (existing && item.duplicateMode === "update_existing") {
          update += 1;
        } else {
          activate += 1;
        }
      } else if (item.action === "mark_held") {
        pause += 1;
      } else if (item.action === "mark_discontinued") {
        stop += 1;
      } else if (item.action === "log_history_event") {
        history += 1;
      } else if (item.action === "prn_no_schedule") {
        prn += 1;
      } else if (item.action === "needs_review") {
        reviewOnly += 1;
      }
    }
    return { activate, update, pause, stop, history, prn, reviewOnly };
  }, [items, existingByItemIndex]);

  // Validation: ALL included `create_reminder` items must have non-empty name, non-empty dosage,
  // and at least 1 valid unique clock time.
  const invalidReminderIndexes = useMemo(() => {
    const bad = new Set<number>();
    for (const item of items) {
      if (!item.include || item.action !== "create_reminder") continue;
      const validTimes = item.timeSlots
        .map((s) => s.time.trim())
        .filter(isValidClockTime);
      const hasDuplicateTimes = new Set(validTimes).size !== validTimes.length;
      if (
        !item.name.trim() ||
        !item.dosage.trim() ||
        validTimes.length === 0 ||
        hasDuplicateTimes
      ) {
        bad.add(item.index);
      }
    }
    return bad;
  }, [items]);

  if (!draft) {
    return (
      <div className="cm-card bg-white border-2 border-slate-400 rounded-2xl p-8 text-center space-y-4">
        <h1 id="main-heading" tabIndex={-1} className="text-3xl font-bold text-slate-900 m-0">
          No Photo Ready to Review Yet
        </h1>
        <p className="text-slate-700 reading-prose mx-auto m-0">
          Start by taking a photo of your prescription, discharge summary, pill
          bottle, or caregiver note on the Add Photo screen.
        </p>
        <div className="pt-2">
          <button
            type="button"
            onClick={onGoToAddPhoto}
            className="tap-target px-6 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] cursor-pointer"
          >
            Go to Add Photo
          </button>
        </div>
      </div>
    );
  }

  if (!record) {
    return (
      <div className="cm-card bg-red-50 border-2 border-red-700 rounded-2xl p-6 space-y-4 text-red-950">
        <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold m-0">
          Could Not Read Structured Medications
        </h1>
        <p className="m-0">
          The model response did not pass safety schema validation. For your safety,
          no reminders were created.
        </p>
        {draft.response.validation.errors.length > 0 && (
          <ul className="list-disc pl-6 space-y-1 text-base">
            {draft.response.validation.errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        )}
        <button
          type="button"
          onClick={onGoToAddPhoto}
          className="tap-target px-5 py-3 rounded-xl bg-slate-900 text-white font-bold cursor-pointer"
        >
          Try Another Photo
        </button>
      </div>
    );
  }

  const updateItem = (
    idx: number,
    updater: (prev: EditableItemState) => EditableItemState,
  ) => {
    setItems((prev) => prev.map((it) => (it.index === idx ? updater(it) : it)));
  };

  const handleTimeChange = (itemIdx: number, slotId: string, nextTime: string) => {
    updateItem(itemIdx, (it) => ({
      ...it,
      timeSlots: it.timeSlots.map((slot) =>
        slot.id === slotId
          ? {
              ...slot,
              time: nextTime,
              period: inferPeriodFromTime(nextTime),
              source:
                slot.source === "prescribed" && nextTime === slot.time
                  ? "prescribed"
                  : "custom",
            }
          : slot,
      ),
    }));
  };

  const handleAddTimeSlot = (itemIdx: number) => {
    const candidateDefaults = ["08:00", "12:00", "18:00", "21:30", "10:00", "15:00"];
    updateItem(itemIdx, (it) => {
      const used = new Set(it.timeSlots.map((s) => s.time));
      const nextTime =
        candidateDefaults.find((t) => !used.has(t)) ||
        `${String((12 + it.timeSlots.length) % 24).padStart(2, "0")}:00`;
      return {
        ...it,
        timeSlots: [
          ...it.timeSlots,
          {
            id: `custom-${Date.now()}-${it.timeSlots.length}`,
            time: nextTime,
            period: inferPeriodFromTime(nextTime),
            source: "custom",
          },
        ],
      };
    });
  };

  const handleRemoveTimeSlot = (itemIdx: number, slotId: string) => {
    updateItem(itemIdx, (it) => ({
      ...it,
      timeSlots: it.timeSlots.filter((s) => s.id !== slotId),
    }));
  };

  const buildFinalDecisions = (): ConfirmedDraftDecision[] =>
    items.map((it) => {
      const existing = existingByItemIndex.get(it.index) || null;
      return {
        index: it.index,
        include: it.include,
        action: it.action,
        name: it.name.trim() || it.original.name,
        genericName: it.genericName,
        dosage: it.dosage.trim() ? it.dosage.trim() : null,
        frequencyRaw: it.frequencyRaw,
        withFood: it.withFood,
        durationDays: it.durationDays,
        timeSlots: it.timeSlots.filter((s) => isValidClockTime(s.time)),
        effectiveDate: it.effectiveDate,
        holdUntilOrCondition: it.holdUntilOrCondition,
        reportedTime: it.reportedTime,
        sourceQuote: it.sourceQuote,
        warnings: it.warnings,
        reconcileReminderId: it.reconcileReminderId,
        updateExistingReminderId:
          it.action === "create_reminder" &&
          existing &&
          it.duplicateMode === "update_existing"
            ? existing.id
            : null,
      };
    });

  const vitalsEntries = Object.entries(record.clinical_summary.vitals || {}).filter(
    ([, val]) => val !== null && String(val).trim() !== "",
  );

  const isNonMedical = record.document_type === "non_medical";

  return (
    <div className="space-y-6">
      {/* Header Row */}
      <section className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2 text-sm font-bold">
            <span className="px-3 py-1 rounded-lg bg-slate-900 text-white">
              {DOC_TYPE_LABELS[record.document_type] || record.document_type}
            </span>
            <span className="px-3 py-1 rounded-lg bg-slate-200 text-slate-900 inline-flex items-center gap-1.5">
              <Calendar className="w-4 h-4" aria-hidden="true" />
              {formatIsoDateFriendly(record.document_date)}
            </span>
            <span className="px-3 py-1 rounded-lg bg-teal-100 text-teal-950 border border-teal-700">
              {draft.response.metadata.model === "finetuned"
                ? "Halo SFT Qwen3.5-4B"
                : "Base Qwen3.5-4B"}{" "}
              · {(draft.response.metadata.latency_ms / 1000).toFixed(1)}s
            </span>
          </div>
          <h1
            id="main-heading"
            tabIndex={-1}
            className="text-3xl font-extrabold text-slate-900 m-0"
          >
            Review Before Saving
          </h1>
          <p className="text-slate-700 m-0">
            Nothing is scheduled until you check the photo and press Confirm below.
          </p>
        </div>

        <button
          type="button"
          onClick={onCompareCurrentDraft}
          className="tap-target px-4 py-2.5 rounded-xl bg-amber-50 hover:bg-amber-100 text-amber-950 font-bold border-2 border-amber-700 inline-flex items-center gap-2 cursor-pointer self-start md:self-auto"
        >
          <FlaskConical className="w-5 h-5 shrink-0" aria-hidden="true" />
          Compare Base vs. Fine-Tuned on This Photo
        </button>
      </section>

      {/* Duplicate Upload Protection Banner */}
      {draft.duplicateOf && (
        <div
          role="alert"
          className="rounded-2xl border-2 border-amber-700 bg-amber-50 p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 text-amber-950"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-7 h-7 text-amber-800 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="space-y-1">
              <p className="font-bold text-lg m-0">
                Duplicate Photo Protection Active
              </p>
              <p className="m-0 reading-prose">
                This exact photo (SHA-256 match) was already saved on{" "}
                <strong>
                  {formatIsoDateFriendly(draft.duplicateOf.scannedAt.slice(0, 10))}
                </strong>
                . Matching active medications below are automatically set to{" "}
                <strong>Update Existing</strong> instead of creating duplicate alarms.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onGoToToday}
            className="tap-target shrink-0 px-4 py-2.5 rounded-xl bg-white border-2 border-amber-800 font-bold text-amber-950 cursor-pointer"
          >
            View Today Instead
          </button>
        </div>
      )}

      {/* Plain-Language Elderly Summary */}
      <section className="cm-card bg-teal-50/75 border-2 border-[#0F4C5C] rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-2xl font-bold text-slate-900 m-0">
            What This Paperwork Says (Plain Language)
          </h2>
          <button
            type="button"
            onClick={() => onSpeakText(record.elderly_summary)}
            className="tap-target px-4 py-2.5 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] inline-flex items-center gap-2 cursor-pointer"
          >
            <Volume2 className="w-5 h-5" aria-hidden="true" />
            Read Summary Aloud
          </button>
        </div>
        <p className="text-xl text-slate-900 font-medium reading-prose m-0">
          {record.elderly_summary}
        </p>

        {/* Clinical Summary Details (if present) */}
        {(record.clinical_summary.diagnoses.length > 0 ||
          vitalsEntries.length > 0 ||
          record.clinical_summary.follow_ups.length > 0 ||
          record.clinical_summary.doctor_instructions) && (
          <div className="pt-4 border-t-2 border-teal-700/25 grid grid-cols-1 md:grid-cols-2 gap-4 text-base">
            {record.clinical_summary.diagnoses.length > 0 && (
              <div>
                <h3 className="text-base font-bold text-slate-900 m-0 mb-1">
                  Conditions Mentioned
                </h3>
                <ul className="list-disc pl-5 m-0 space-y-0.5 text-slate-800">
                  {record.clinical_summary.diagnoses.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              </div>
            )}
            {vitalsEntries.length > 0 && (
              <div>
                <h3 className="text-base font-bold text-slate-900 m-0 mb-1">
                  Vitals / Lab Highlights
                </h3>
                <ul className="list-disc pl-5 m-0 space-y-0.5 text-slate-800">
                  {vitalsEntries.map(([k, v]) => (
                    <li key={k}>
                      <strong>{k.replace(/_/g, " ")}:</strong> {String(v)}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {record.clinical_summary.follow_ups.length > 0 && (
              <div>
                <h3 className="text-base font-bold text-slate-900 m-0 mb-1">
                  Follow-Up Appointments &amp; Checks
                </h3>
                <ul className="list-disc pl-5 m-0 space-y-0.5 text-slate-800">
                  {record.clinical_summary.follow_ups.map((f, i) => (
                    <li key={i}>{f}</li>
                  ))}
                </ul>
              </div>
            )}
            {record.clinical_summary.doctor_instructions && (
              <div>
                <h3 className="text-base font-bold text-slate-900 m-0 mb-1">
                  Doctor Instructions
                </h3>
                <p className="m-0 text-slate-800">
                  {record.clinical_summary.doctor_instructions}
                </p>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Prominent Safety Banners */}
      <SafetyBanner flags={record.safety_flags} />

      {/* Side-by-Side Original Photo + Editable Draft */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 lg:sticky lg:top-24">
          <ZoomableDoc imageUrl={draft.imageUrl} fileName={draft.fileName} />
        </div>

        <div className="lg:col-span-7 space-y-5">
          {isNonMedical || items.length === 0 ? (
            <div className="cm-card bg-white border-2 border-slate-500 rounded-2xl p-6 space-y-4">
              <div className="flex items-start gap-3">
                <ShieldCheck className="w-8 h-8 text-[#0F4C5C] shrink-0 mt-0.5" aria-hidden="true" />
                <div className="space-y-1.5">
                  <h2 className="text-2xl font-bold text-slate-900 m-0">
                    {isNonMedical
                      ? "No Medical Paperwork Detected"
                      : "No Medications Listed on This Page"}
                  </h2>
                  <p className="text-slate-800 reading-prose m-0">
                    {isNonMedical
                      ? "This photo looks like a non-medical image (such as a receipt or note). Zero medication reminders were proposed."
                      : "We read the summary above, and there are no medication instructions to schedule from this page."}
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => onConfirmDraft([])}
                  className="tap-target px-5 py-3 rounded-xl bg-[#0F4C5C] text-white font-bold border-2 border-[#082B35] cursor-pointer"
                >
                  Save Note to History
                </button>
                <button
                  type="button"
                  onClick={onDiscardDraft}
                  className="tap-target px-5 py-3 rounded-xl bg-white text-slate-900 font-bold border-2 border-slate-500 hover:bg-slate-100 cursor-pointer"
                >
                  Scan a Different Photo
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="flex items-center justify-between gap-3">
                <h2 className="text-2xl font-bold text-slate-900 m-0">
                  Medications &amp; Proposed Actions ({items.length})
                </h2>
              </div>

              {items.map((item) => {
                const actionMeta = ACTION_META[item.action];
                const isReconcile =
                  item.action === "mark_held" || item.action === "mark_discontinued";
                const reconciliation = isReconcile
                  ? reconcileAgainstExistingReminders(
                      {
                        name: item.name,
                        generic_name: item.genericName,
                        proposed_action: item.action,
                      },
                      state.reminders,
                    )
                  : null;
                const matchedReminder = reconciliation?.candidates.find(
                  (c) => c.reminder.id === item.reconcileReminderId,
                )?.reminder;

                const existingDrugReminder =
                  existingByItemIndex.get(item.index) || null;

                const nameInputId = `med-name-${item.index}`;
                const dosageInputId = `med-dose-${item.index}`;
                const foodSelectId = `med-food-${item.index}`;
                const reconcileSelectId = `med-reconcile-${item.index}`;
                const includeCheckId = `med-include-${item.index}`;
                const unlockCheckId = `med-unlock-${item.index}`;

                return (
                  <article
                    key={item.index}
                    className={`cm-card bg-white rounded-2xl border-2 p-5 space-y-4 ${
                      item.include
                        ? actionMeta.cardBorderClass
                        : "border-slate-300 opacity-75"
                    }`}
                  >
                    {/* Card Header */}
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1.5">
                        <ActionBadge action={item.action} />
                        <p className="text-sm text-slate-700 m-0">
                          {actionMeta.shortExplanation}
                        </p>
                      </div>

                      <label
                        htmlFor={includeCheckId}
                        className="tap-target inline-flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-slate-100 border-2 border-slate-400 font-bold text-base text-slate-900 cursor-pointer select-none"
                      >
                        <input
                          id={includeCheckId}
                          type="checkbox"
                          checked={item.include}
                          onChange={(e) =>
                            updateItem(item.index, (prev) => ({
                              ...prev,
                              include: e.target.checked,
                            }))
                          }
                          className="w-5 h-5 accent-[#0F4C5C]"
                        />
                        <span>Include</span>
                      </label>
                    </div>

                    {/* Verbatim Source Quote */}
                    <div className="rounded-xl bg-slate-100 border-l-4 border-slate-800 p-3.5 space-y-1">
                      <div className="flex items-center gap-1.5 text-sm font-bold text-slate-700">
                        <Quote className="w-4 h-4 shrink-0" aria-hidden="true" />
                        <span>Exact words read from your photo:</span>
                      </div>
                      <p className="m-0 font-mono text-base text-slate-950 break-words">
                        “{item.sourceQuote}”
                      </p>
                    </div>

                    {/* Editable Name & Dosage */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div className="space-y-1">
                        <label
                          htmlFor={nameInputId}
                          className="block text-sm font-bold text-slate-800"
                        >
                          Medication Name
                        </label>
                        <input
                          id={nameInputId}
                          type="text"
                          value={item.name}
                          onChange={(e) =>
                            updateItem(item.index, (prev) => ({
                              ...prev,
                              name: e.target.value,
                            }))
                          }
                          className="tap-target w-full px-3.5 py-2.5 rounded-xl border-2 border-slate-500 bg-white text-slate-950 font-semibold"
                        />
                        {item.genericName &&
                          item.genericName.toLowerCase() !==
                            item.name.toLowerCase() && (
                            <p className="text-sm text-slate-700 m-0">
                              Generic: <strong>{item.genericName}</strong>
                            </p>
                          )}
                      </div>

                      <div className="space-y-1">
                        <label
                          htmlFor={dosageInputId}
                          className="block text-sm font-bold text-slate-800"
                        >
                          Dosage / Strength
                        </label>
                        <input
                          id={dosageInputId}
                          type="text"
                          value={item.dosage}
                          onChange={(e) =>
                            updateItem(item.index, (prev) => ({
                              ...prev,
                              dosage: e.target.value,
                            }))
                          }
                          placeholder={
                            item.original.dosage === null
                              ? "Not readable — verify with pharmacist"
                              : "e.g. 10 mg"
                          }
                          className={`tap-target w-full px-3.5 py-2.5 rounded-xl border-2 text-slate-950 font-semibold ${
                            !item.dosage.trim()
                              ? "border-rose-700 bg-rose-50/40"
                              : "border-slate-500 bg-white"
                          }`}
                        />
                        {item.original.dosage === null && !item.dosage.trim() && (
                          <p className="text-sm font-semibold text-rose-900 m-0">
                            Dose could not be read safely — left blank on purpose.
                          </p>
                        )}
                      </div>
                    </div>

                    {/* Action-specific Section: CREATE REMINDER */}
                    {item.action === "create_reminder" && (
                      <div className="space-y-4 pt-2 border-t border-slate-200">
                        {/* Duplicate active drug notice */}
                        {existingDrugReminder && (
                          <div className="rounded-xl border-2 border-amber-700 bg-amber-50 p-3.5 space-y-2 text-amber-950">
                            <p className="font-bold m-0 text-base">
                              You already have {existingDrugReminder.name} (
                              {existingDrugReminder.dosage || "no dose"}) in your{" "}
                              {existingDrugReminder.state} list.
                            </p>
                            <div className="flex flex-wrap gap-3">
                              <label className="inline-flex items-center gap-2 font-semibold cursor-pointer">
                                <input
                                  type="radio"
                                  name={`dup-mode-${item.index}`}
                                  checked={item.duplicateMode === "update_existing"}
                                  onChange={() =>
                                    updateItem(item.index, (prev) => ({
                                      ...prev,
                                      duplicateMode: "update_existing",
                                    }))
                                  }
                                  className="w-5 h-5 accent-[#0F4C5C]"
                                />
                                <span>Update existing reminder (Recommended)</span>
                              </label>
                              <label className="inline-flex items-center gap-2 font-semibold cursor-pointer">
                                <input
                                  type="radio"
                                  name={`dup-mode-${item.index}`}
                                  checked={item.duplicateMode === "create_new"}
                                  onChange={() =>
                                    updateItem(item.index, (prev) => ({
                                      ...prev,
                                      duplicateMode: "create_new",
                                    }))
                                  }
                                  className="w-5 h-5 accent-[#0F4C5C]"
                                />
                                <span>Add as separate reminder</span>
                              </label>
                            </div>
                          </div>
                        )}

                        {/* Meal / Food Instruction */}
                        <div className="space-y-1">
                          <label
                            htmlFor={foodSelectId}
                            className="block text-sm font-bold text-slate-800"
                          >
                            Food / Meal Instruction
                          </label>
                          <select
                            id={foodSelectId}
                            value={item.withFood || ""}
                            onChange={(e) =>
                              updateItem(item.index, (prev) => ({
                                ...prev,
                                withFood: (e.target.value || null) as WithFood,
                              }))
                            }
                            className="tap-target w-full sm:w-auto px-3.5 py-2.5 rounded-xl border-2 border-slate-500 bg-white text-slate-950 font-medium"
                          >
                            <option value="">Not specified</option>
                            {Object.entries(WITH_FOOD_LABELS).map(([k, label]) => (
                              <option key={k} value={k}>
                                {label}
                              </option>
                            ))}
                          </select>
                        </div>

                        {/* Time Slots with Distinct Prescribed vs. Suggested Badges */}
                        <div className="space-y-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <h3 className="text-base font-bold text-slate-900 m-0 flex items-center gap-2">
                              <Clock className="w-5 h-5 text-[#0F4C5C]" aria-hidden="true" />
                              Daily Reminder Times
                            </h3>
                            <button
                              type="button"
                              onClick={() => handleAddTimeSlot(item.index)}
                              className="tap-target px-3.5 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 border-2 border-slate-500 text-slate-900 font-bold text-sm inline-flex items-center gap-1.5 cursor-pointer"
                            >
                              <Plus className="w-4 h-4" aria-hidden="true" />
                              Add Time
                            </button>
                          </div>

                          <ul className="space-y-2.5 list-none p-0 m-0" role="list">
                            {item.timeSlots.map((slot, sIdx) => {
                              const timeInputId = `time-${item.index}-${slot.id}`;
                              return (
                                <li
                                  key={slot.id}
                                  className="p-3 rounded-xl bg-slate-50 border-2 border-slate-300 flex flex-wrap items-center justify-between gap-3"
                                >
                                  <div className="flex flex-wrap items-center gap-3">
                                    <label
                                      htmlFor={timeInputId}
                                      className="text-sm font-bold text-slate-800"
                                    >
                                      Dose {sIdx + 1} time:
                                    </label>
                                    <input
                                      id={timeInputId}
                                      type="time"
                                      value={slot.time}
                                      onChange={(e) =>
                                        handleTimeChange(
                                          item.index,
                                          slot.id,
                                          e.target.value,
                                        )
                                      }
                                      className="tap-target px-3 py-2 rounded-lg border-2 border-slate-600 bg-white font-bold text-slate-950"
                                    />
                                    <span className="font-bold text-slate-900">
                                      ({formatClockTime12h(slot.time)})
                                    </span>

                                    {/* Distinct Prescribed vs. Suggested Badge */}
                                    {slot.source === "prescribed" && (
                                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-[#0F4C5C] text-white text-sm font-bold">
                                        <Lock className="w-4 h-4 shrink-0" aria-hidden="true" />
                                        Prescribed time
                                      </span>
                                    )}
                                    {slot.source === "suggested" && (
                                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-amber-100 text-amber-950 border-2 border-amber-700 text-sm font-bold">
                                        <SlidersHorizontal
                                          className="w-4 h-4 shrink-0"
                                          aria-hidden="true"
                                        />
                                        Suggested time — adjust to your routine
                                      </span>
                                    )}
                                    {slot.source === "custom" && (
                                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-slate-200 text-slate-900 border border-slate-500 text-sm font-bold">
                                        Adjusted by you
                                      </span>
                                    )}
                                  </div>

                                  {item.timeSlots.length > 1 && (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        handleRemoveTimeSlot(item.index, slot.id)
                                      }
                                      aria-label={`Remove dose ${sIdx + 1} time for ${item.name}`}
                                      className="tap-target px-3 py-2 rounded-lg bg-white hover:bg-red-50 border-2 border-slate-400 text-red-800 font-bold cursor-pointer inline-flex items-center gap-1"
                                    >
                                      <Trash2 className="w-4 h-4" aria-hidden="true" />
                                      <span className="text-sm">Remove</span>
                                    </button>
                                  )}
                                </li>
                              );
                            })}
                          </ul>

                          {invalidReminderIndexes.has(item.index) && (
                            <p role="alert" className="text-red-800 font-bold text-sm m-0">
                              Please enter a medication name, dosage, and unique valid
                              clock time(s) before confirming.
                            </p>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Action-specific Section: MARK HELD / MARK DISCONTINUED Reconciliation */}
                    {isReconcile && (
                      <div
                        className={`rounded-xl border-2 p-4 space-y-3 ${
                          item.action === "mark_held"
                            ? "bg-amber-50 border-amber-700 text-amber-950"
                            : "bg-red-50 border-red-700 text-red-950"
                        }`}
                      >
                        <div className="space-y-1">
                          {item.effectiveDate && (
                            <p className="m-0 font-bold">
                              Effective date:{" "}
                              {formatIsoDateFriendly(item.effectiveDate)}
                            </p>
                          )}
                          {item.holdUntilOrCondition && (
                            <p className="m-0 font-bold">
                              Hold / Resume condition: {item.holdUntilOrCondition}
                            </p>
                          )}
                        </div>

                        <div className="space-y-1.5">
                          <label
                            htmlFor={reconcileSelectId}
                            className="block text-sm font-bold"
                          >
                            {item.action === "mark_held"
                              ? "Which active medication should be PAUSED?"
                              : "Which existing medication should be PERMANENTLY STOPPED?"}
                          </label>
                          <select
                            id={reconcileSelectId}
                            value={item.reconcileReminderId || ""}
                            onChange={(e) =>
                              updateItem(item.index, (prev) => ({
                                ...prev,
                                reconcileReminderId: e.target.value || null,
                              }))
                            }
                            className="tap-target w-full px-3.5 py-2.5 rounded-xl border-2 border-slate-700 bg-white text-slate-950 font-semibold"
                          >
                            <option value="">
                              {item.action === "mark_held"
                                ? "Record as new Paused / On Hold entry (not yet in Today)"
                                : "Record as new Discontinued entry (not yet in Today)"}
                            </option>
                            {reconciliation?.candidates.map((cand) => (
                              <option key={cand.reminder.id} value={cand.reminder.id}>
                                {cand.matchReason === "exact_key"
                                  ? reconciliation.matchConfidence === "exact"
                                    ? "★ Auto-matched: "
                                    : "★ Suggested match: "
                                  : cand.matchReason === "token_overlap"
                                    ? "Possible match: "
                                    : "Manual match: "}
                                {cand.reminder.name}
                                {cand.reminder.dosage
                                  ? ` (${cand.reminder.dosage})`
                                  : ""}{" "}
                                — currently {cand.reminder.state}
                              </option>
                            ))}
                          </select>
                          {matchedReminder ? (
                            <p className="text-sm font-semibold m-0 flex items-center gap-1.5">
                              <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                              Matched to {matchedReminder.state} reminder{" "}
                              <strong>{matchedReminder.name}</strong> — confirming
                              will{" "}
                              <strong>
                                {item.action === "mark_held"
                                  ? "move it to Paused / On Hold"
                                  : "mark it Permanently Discontinued"}
                              </strong>
                              .
                            </p>
                          ) : reconciliation?.matchConfidence === "ambiguous" ? (
                            <p className="text-sm font-bold m-0">
                              Multiple matching reminders were found ({reconciliation.exactMatchCount}).
                              Please pick the exact one above to{" "}
                              {item.action === "mark_held" ? "pause" : "stop"}.
                            </p>
                          ) : (
                            <p className="text-sm m-0">
                              No single matching reminder was found automatically. You
                              can pick one manually above or save this notice directly.
                            </p>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Action-specific Section: LOG HISTORY EVENT */}
                    {item.action === "log_history_event" && (
                      <div className="rounded-xl bg-indigo-50 border-2 border-indigo-700 p-4 text-indigo-950 space-y-1">
                        <p className="font-bold m-0">
                          Past Caregiver Event — No Daily Alarm Created
                        </p>
                        <p className="m-0 text-base">
                          {item.reportedTime
                            ? `Reported taken at ${item.reportedTime}. `
                            : ""}
                          This will be saved under{" "}
                          <strong>Caregiver &amp; Document History</strong> on the Today
                          screen.
                        </p>
                      </div>
                    )}

                    {/* Action-specific Section: PRN NO SCHEDULE */}
                    {item.action === "prn_no_schedule" && (
                      <div className="rounded-xl bg-slate-100 border-2 border-slate-500 p-4 text-slate-900 space-y-1">
                        <p className="font-bold m-0">
                          As-Needed (PRN) — Kept Off Daily Alarms
                        </p>
                        <p className="m-0 text-base">
                          {item.frequencyRaw
                            ? `Instructions: ${item.frequencyRaw}. `
                            : ""}
                          Saved to your As-Needed reference list without recurring
                          notifications.
                        </p>
                      </div>
                    )}

                    {/* Action-specific Section: NEEDS REVIEW Safety Gate */}
                    {item.requiresSafetyGate && (
                      <div className="rounded-xl bg-rose-50 border-2 border-rose-800 p-4 text-rose-950 space-y-3">
                        <p className="font-bold m-0">
                          Safety Hold: Do Not Schedule Until Verified
                        </p>
                        <p className="m-0 text-base reading-prose">
                          This entry was blurry, glare-obscured, uncertain, or
                          conflicting. By default, ClearMed keeps it{" "}
                          <strong>unscheduled</strong> and logs a check-with-pharmacist
                          note in your History.
                        </p>
                        <label
                          htmlFor={unlockCheckId}
                          className="inline-flex items-start gap-2.5 font-semibold cursor-pointer"
                        >
                          <input
                            id={unlockCheckId}
                            type="checkbox"
                            checked={item.userVerifiedUnlock}
                            onChange={(e) => {
                              const unlocked = e.target.checked;
                              updateItem(item.index, (prev) => ({
                                ...prev,
                                userVerifiedUnlock: unlocked,
                                action: unlocked ? "create_reminder" : "needs_review",
                                timeSlots:
                                  unlocked && prev.timeSlots.length === 0
                                    ? [
                                        {
                                          id: `verified-${Date.now()}`,
                                          time: "08:00",
                                          period: "morning",
                                          source: "custom",
                                        },
                                      ]
                                    : prev.timeSlots,
                              }));
                            }}
                            className="w-5 h-5 mt-0.5 accent-rose-800"
                          />
                          <span>
                            I have already verified the exact dosage and schedule with
                            a doctor or pharmacist and want to schedule a reminder.
                          </span>
                        </label>
                      </div>
                    )}

                    {/* Warnings */}
                    {item.warnings.length > 0 && (
                      <ul className="list-disc pl-5 m-0 text-sm text-amber-950 bg-amber-50/70 rounded-xl p-3 border border-amber-600/50 space-y-1">
                        {item.warnings.map((w, wi) => (
                          <li key={wi}>{w}</li>
                        ))}
                      </ul>
                    )}
                  </article>
                );
              })}

              {/* Explicit Confirmation Gate Action Bar */}
              <div className="cm-card bg-white border-2 border-[#0F4C5C] rounded-2xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-md">
                <div className="space-y-1">
                  <p className="font-bold text-lg text-slate-900 m-0">
                    Ready to apply your reviewed plan?
                  </p>
                  <p className="text-base text-slate-700 m-0">
                    {[
                      summaryCounts.activate > 0
                        ? `${summaryCounts.activate} new reminder(s)`
                        : null,
                      summaryCounts.update > 0
                        ? `${summaryCounts.update} updated reminder(s)`
                        : null,
                      summaryCounts.pause > 0
                        ? `${summaryCounts.pause} paused`
                        : null,
                      summaryCounts.stop > 0
                        ? `${summaryCounts.stop} stopped`
                        : null,
                      summaryCounts.history > 0
                        ? `${summaryCounts.history} caregiver log(s)`
                        : null,
                      summaryCounts.prn > 0
                        ? `${summaryCounts.prn} as-needed`
                        : null,
                      summaryCounts.reviewOnly > 0
                        ? `${summaryCounts.reviewOnly} kept unscheduled for review`
                        : null,
                    ]
                      .filter(Boolean)
                      .join(" · ") || "Save document summary only"}
                  </p>
                </div>

                <div className="flex flex-wrap gap-3">
                  <button
                    type="button"
                    onClick={onDiscardDraft}
                    className="tap-target px-5 py-3 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-900 font-bold border-2 border-slate-500 cursor-pointer"
                  >
                    Discard Draft
                  </button>
                  <button
                    type="button"
                    disabled={invalidReminderIndexes.size > 0}
                    onClick={() => setConfirmOpen(true)}
                    className="tap-target px-6 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] disabled:opacity-45 cursor-pointer"
                  >
                    Confirm to Activate &amp; Save
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Native <dialog> Explicit Confirmation Gate */}
      <ConfirmDialog
        open={confirmOpen}
        title="Confirm Your Medication Changes"
        confirmLabel="Yes, Confirm & Save to Today"
        cancelLabel="Go Back & Edit"
        onConfirm={() => onConfirmDraft(buildFinalDecisions())}
        onClose={() => setConfirmOpen(false)}
      >
        <p className="m-0 reading-prose">
          Please confirm you checked each item against your original photo. Here is
          exactly what will be saved:
        </p>
        <ul className="space-y-2 list-disc pl-6 m-0">
          {items
            .filter((it) => it.include)
            .map((it) => {
              if (it.action === "create_reminder") {
                const timesStr = it.timeSlots
                  .map((s) => formatClockTime12h(s.time))
                  .join(", ");
                const existing = existingByItemIndex.get(it.index);
                const verb =
                  existing && it.duplicateMode === "update_existing"
                    ? "Update daily reminder"
                    : "Activate daily reminder";
                return (
                  <li key={it.index}>
                    <strong>{verb}:</strong> {it.name}{" "}
                    {it.dosage ? `(${it.dosage})` : ""} at{" "}
                    <strong>{timesStr}</strong>
                  </li>
                );
              }
              if (it.action === "mark_held") {
                return (
                  <li key={it.index}>
                    <strong>Pause medication (On Hold):</strong> {it.name}
                    {it.holdUntilOrCondition
                      ? ` — ${it.holdUntilOrCondition}`
                      : ""}
                  </li>
                );
              }
              if (it.action === "mark_discontinued") {
                return (
                  <li key={it.index}>
                    <strong>Permanently stop medication:</strong> {it.name}
                  </li>
                );
              }
              if (it.action === "log_history_event") {
                return (
                  <li key={it.index}>
                    <strong>Log past caregiver event (no alarm):</strong>{" "}
                    {it.name}
                    {it.reportedTime ? ` at ${it.reportedTime}` : ""}
                  </li>
                );
              }
              if (it.action === "prn_no_schedule") {
                return (
                  <li key={it.index}>
                    <strong>Save As-Needed (PRN, no alarm):</strong> {it.name}
                  </li>
                );
              }
              return (
                <li key={it.index}>
                  <strong>Keep unscheduled (Needs Review):</strong> {it.name}
                </li>
              );
            })}
        </ul>
      </ConfirmDialog>
    </div>
  );
}
