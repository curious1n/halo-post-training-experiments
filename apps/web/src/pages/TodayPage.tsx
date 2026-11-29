import {
  Bell,
  BellRing,
  BookOpenCheck,
  CalendarPlus,
  Check,
  Clock,
  Moon,
  OctagonX,
  PauseCircle,
  Pill,
  PlayCircle,
  PlusCircle,
  Sun,
  Sunrise,
  Sunset,
  Trash2,
  Volume2,
} from "lucide-react";
import { useMemo, useState } from "react";
import { ConfirmDialog } from "../components/ConfirmDialog";
import {
  downloadMedicationsIcs,
  isNotificationSupported,
  requestNotificationPermission,
  sendTestMedicationNotification,
} from "../lib/reminders";
import {
  TIMING_PERIOD_META,
  TIMING_PERIOD_ORDER,
  WITH_FOOD_LABELS,
  formatClockTime12h,
  formatIsoDateFriendly,
  getLocalDateIso,
  inferPeriodFromTime,
} from "../lib/schedule";
import { makeTakenKey } from "../lib/storage";
import type {
  PersistedAppState,
  StoredReminder,
  TimingPeriod,
} from "../types/medical";

interface TodayPageProps {
  state: PersistedAppState;
  onToggleTaken: (dateIso: string, reminderId: string, time24: string) => void;
  onResumePaused: (
    reminderId: string,
    options?: { resumeTime?: string; dosage?: string | null },
  ) => void;
  onNotificationsGranted: () => void;
  onGoToAddPhoto: () => void;
  onSeedStarterRegimen: () => void;
  onClearAllData: () => void;
  onSpeakText: (text: string) => void;
}

const PERIOD_ICONS: Record<TimingPeriod, typeof Sunrise> = {
  morning: Sunrise,
  afternoon: Sun,
  evening: Sunset,
  bedtime: Moon,
};

interface TimelineEntry {
  reminder: StoredReminder;
  time: string;
  source: "prescribed" | "suggested" | "custom";
  period: TimingPeriod;
  takenAt: string | null;
}

export function TodayPage({
  state,
  onToggleTaken,
  onResumePaused,
  onNotificationsGranted,
  onGoToAddPhoto,
  onSeedStarterRegimen,
  onClearAllData,
  onSpeakText,
}: TodayPageProps) {
  const todayIso = getLocalDateIso();
  const [resumeTarget, setResumeTarget] = useState<StoredReminder | null>(null);
  const [resumeTime, setResumeTime] = useState("08:00");
  const [resumeDosage, setResumeDosage] = useState("");
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const [notifStatus, setNotifStatus] = useState<string>(() => {
    if (!isNotificationSupported()) return "unsupported";
    return Notification.permission;
  });
  const [actionFeedback, setActionFeedback] = useState<string | null>(null);

  const activeReminders = useMemo(
    () => state.reminders.filter((r) => r.state === "active"),
    [state.reminders],
  );
  const pausedReminders = useMemo(
    () => state.reminders.filter((r) => r.state === "paused"),
    [state.reminders],
  );
  const discontinuedReminders = useMemo(
    () => state.reminders.filter((r) => r.state === "discontinued"),
    [state.reminders],
  );

  const timelineByPeriod = useMemo(() => {
    const groups: Record<TimingPeriod, TimelineEntry[]> = {
      morning: [],
      afternoon: [],
      evening: [],
      bedtime: [],
    };

    for (const rem of activeReminders) {
      for (const slot of rem.timeSlots) {
        const period = slot.period || inferPeriodFromTime(slot.time);
        const key = makeTakenKey(todayIso, rem.id, slot.time);
        groups[period].push({
          reminder: rem,
          time: slot.time,
          source: slot.source,
          period,
          takenAt: state.takenLog[key] || null,
        });
      }
    }

    for (const period of TIMING_PERIOD_ORDER) {
      groups[period].sort((a, b) => a.time.localeCompare(b.time));
    }
    return groups;
  }, [activeReminders, state.takenLog, todayIso]);

  const totalDosesToday = TIMING_PERIOD_ORDER.reduce(
    (sum, p) => sum + timelineByPeriod[p].length,
    0,
  );
  const takenDosesToday = TIMING_PERIOD_ORDER.reduce(
    (sum, p) => sum + timelineByPeriod[p].filter((e) => Boolean(e.takenAt)).length,
    0,
  );

  const buildTodayReadoutText = () => {
    const lines: string[] = [];
    if (totalDosesToday === 0) {
      lines.push("You have no active daily medication reminders scheduled yet.");
    } else {
      lines.push(
        `Today you have ${totalDosesToday} scheduled doses, and ${takenDosesToday} are marked as taken.`,
      );
      for (const period of TIMING_PERIOD_ORDER) {
        const entries = timelineByPeriod[period];
        if (entries.length === 0) continue;
        for (const e of entries) {
          const status = e.takenAt ? "already taken" : "still due";
          lines.push(
            `${TIMING_PERIOD_META[period].label} at ${formatClockTime12h(e.time)}: ${e.reminder.name} ${e.reminder.dosage || ""}, ${status}.`,
          );
        }
      }
    }
    if (pausedReminders.length > 0) {
      lines.push(
        `Important: ${pausedReminders.length} medication${pausedReminders.length > 1 ? "s are" : " is"} currently paused on hold: ${pausedReminders
          .map((r) => `${r.name}${r.holdUntilOrCondition ? ` (${r.holdUntilOrCondition})` : ""}`)
          .join("; ")}.`,
      );
    }
    return lines.join(" ");
  };

  const handleEnableNotifications = async () => {
    const result = await requestNotificationPermission();
    setNotifStatus(result);
    if (result === "granted") {
      onNotificationsGranted();
      const sent = sendTestMedicationNotification();
      setActionFeedback(
        sent
          ? "Browser reminders enabled and scheduled for today! A test alert was sent."
          : "Browser reminders enabled for today. You can also export to your phone calendar (.ics).",
      );
    } else if (result === "denied") {
      setActionFeedback(
        "Notifications were blocked by your browser. You can still export your schedule to your phone calendar (.ics).",
      );
    } else {
      setActionFeedback(
        "This browser does not support desktop alerts. Use Export Calendar (.ics) instead.",
      );
    }
  };

  const handleExportIcs = () => {
    const ok = downloadMedicationsIcs(state.reminders);
    if (ok) {
      setActionFeedback(
        "Downloaded clearmed-daily-medications.ics — open it to add your active daily reminders to Apple Calendar, Google Calendar, or Outlook.",
      );
    } else {
      setActionFeedback("Add and confirm at least one active medication first.");
    }
  };

  return (
    <div className="space-y-8">
      {/* Page Header & Quick Utilities */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-base font-bold text-[#0F4C5C] m-0">
            {formatIsoDateFriendly(todayIso)}
          </p>
          <h1
            id="main-heading"
            tabIndex={-1}
            className="text-3xl sm:text-4xl font-extrabold text-slate-900 m-0"
          >
            Today’s Medication Plan
          </h1>
          <p className="text-slate-700 m-0">
            {totalDosesToday > 0
              ? `${takenDosesToday} of ${totalDosesToday} scheduled doses marked as taken today.`
              : "Scan a prescription or discharge summary to build your daily checklist."}
          </p>
        </div>

        <div className="flex flex-wrap gap-2.5">
          <button
            type="button"
            onClick={() => onSpeakText(buildTodayReadoutText())}
            className="tap-target px-4 py-2.5 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] inline-flex items-center gap-2 cursor-pointer"
          >
            <Volume2 className="w-5 h-5 shrink-0" aria-hidden="true" />
            Read Today Aloud
          </button>

          <button
            type="button"
            disabled={activeReminders.length === 0}
            onClick={handleExportIcs}
            className="tap-target px-4 py-2.5 rounded-xl bg-white hover:bg-slate-100 text-slate-900 font-bold border-2 border-slate-600 disabled:opacity-45 inline-flex items-center gap-2 cursor-pointer"
          >
            <CalendarPlus className="w-5 h-5 shrink-0" aria-hidden="true" />
            Export Calendar (.ics)
          </button>

          {notifStatus === "granted" ? (
            <button
              type="button"
              onClick={() => {
                sendTestMedicationNotification();
                setActionFeedback("Sent a test browser notification.");
              }}
              className="tap-target px-4 py-2.5 rounded-xl bg-emerald-50 hover:bg-emerald-100 text-emerald-950 font-bold border-2 border-emerald-700 inline-flex items-center gap-2 cursor-pointer"
            >
              <BellRing className="w-5 h-5 shrink-0" aria-hidden="true" />
              Alerts On (Test)
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void handleEnableNotifications()}
              className="tap-target px-4 py-2.5 rounded-xl bg-white hover:bg-slate-100 text-slate-900 font-bold border-2 border-slate-600 inline-flex items-center gap-2 cursor-pointer"
            >
              <Bell className="w-5 h-5 shrink-0" aria-hidden="true" />
              Enable Alerts
            </button>
          )}
        </div>
      </section>

      {actionFeedback && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-xl border-2 border-[#0F4C5C] bg-teal-50 p-4 text-slate-900 font-semibold"
        >
          {actionFeedback}
        </div>
      )}

      {/* 1. ACTIVE DAILY PILL TIMELINE */}
      <section aria-label="Active daily medication timeline" className="space-y-5">
        {totalDosesToday === 0 ? (
          <div className="cm-card bg-white border-2 border-slate-400 rounded-2xl p-7 text-center space-y-4">
            <h2 className="text-2xl font-bold text-slate-900 m-0">
              No Active Daily Reminders Yet
            </h2>
            <p className="text-slate-700 reading-prose mx-auto m-0">
              Add a photo of a prescription or discharge summary to set up your
              daily pills, or load a starter regimen to test medication holds
              and stops.
            </p>
            <div className="flex flex-wrap justify-center gap-3 pt-1">
              <button
                type="button"
                onClick={onGoToAddPhoto}
                className="tap-target px-6 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] inline-flex items-center gap-2 cursor-pointer"
              >
                <PlusCircle className="w-5 h-5" aria-hidden="true" />
                Add a Paperwork Photo
              </button>
              <button
                type="button"
                onClick={onSeedStarterRegimen}
                className="tap-target px-5 py-3 rounded-xl bg-white hover:bg-slate-100 text-slate-900 font-bold border-2 border-slate-600 cursor-pointer"
              >
                Load Demo Starter Regimen
              </button>
            </div>
          </div>
        ) : (
          TIMING_PERIOD_ORDER.map((period) => {
            const entries = timelineByPeriod[period];
            if (entries.length === 0) return null;
            const PeriodIcon = PERIOD_ICONS[period];
            const meta = TIMING_PERIOD_META[period];

            return (
              <div
                key={period}
                className="cm-card bg-white border-2 border-slate-400 rounded-2xl overflow-hidden"
              >
                <div className="px-5 py-3.5 bg-slate-100 border-b-2 border-slate-300 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <PeriodIcon
                      className="w-6 h-6 text-[#0F4C5C] shrink-0"
                      aria-hidden="true"
                    />
                    <h2 className="text-xl font-extrabold text-slate-900 m-0">
                      {meta.label}
                    </h2>
                    <span className="text-sm font-semibold text-slate-700">
                      ({meta.windowHint})
                    </span>
                  </div>
                  <span className="text-sm font-bold text-slate-800">
                    {entries.filter((e) => e.takenAt).length} / {entries.length} taken
                  </span>
                </div>

                <ul className="divide-y-2 divide-slate-200 list-none p-0 m-0" role="list">
                  {entries.map((entry) => {
                    const isTaken = Boolean(entry.takenAt);
                    const time12 = formatClockTime12h(entry.time);
                    const doseLabel = entry.reminder.dosage || "Scheduled dose";

                    return (
                      <li
                        key={`${entry.reminder.id}-${entry.time}`}
                        className={`p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
                          isTaken ? "bg-emerald-50/70" : "bg-white"
                        }`}
                      >
                        <div className="space-y-1.5 min-w-0">
                          <div className="flex flex-wrap items-center gap-2.5">
                            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-slate-900 text-white font-bold text-base">
                              <Clock className="w-4 h-4 shrink-0" aria-hidden="true" />
                              {time12}
                            </span>
                            <span className="text-xl font-extrabold text-slate-950">
                              {entry.reminder.name}
                            </span>
                            {entry.reminder.dosage && (
                              <span className="px-2.5 py-0.5 rounded-lg bg-teal-100 text-teal-950 border border-teal-700 font-bold text-base">
                                {entry.reminder.dosage}
                              </span>
                            )}
                            {entry.source === "prescribed" ? (
                              <span className="text-xs font-bold px-2 py-0.5 rounded bg-[#0F4C5C] text-white">
                                Prescribed time
                              </span>
                            ) : entry.source === "custom" ? (
                              <span className="text-xs font-bold px-2 py-0.5 rounded bg-slate-200 text-slate-900 border border-slate-500">
                                Custom time
                              </span>
                            ) : (
                              <span className="text-xs font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-950 border border-amber-700">
                                Suggested routine time
                              </span>
                            )}
                          </div>

                          {entry.reminder.withFood && (
                            <p className="text-base font-semibold text-slate-800 m-0">
                              {WITH_FOOD_LABELS[entry.reminder.withFood]}
                            </p>
                          )}

                          <p className="text-sm text-slate-700 m-0">
                            Paperwork: “{entry.reminder.sourceQuote}”
                          </p>
                        </div>

                        <button
                          type="button"
                          aria-pressed={isTaken}
                          aria-label={
                            isTaken
                              ? `Undo taken for ${entry.reminder.name} ${doseLabel} at ${time12}`
                              : `Mark ${entry.reminder.name} ${doseLabel} at ${time12} as taken`
                          }
                          onClick={() =>
                            onToggleTaken(todayIso, entry.reminder.id, entry.time)
                          }
                          className={`tap-target shrink-0 px-6 py-3.5 rounded-xl font-bold text-lg border-2 inline-flex items-center justify-center gap-2 cursor-pointer ${
                            isTaken
                              ? "bg-emerald-800 hover:bg-emerald-900 text-white border-emerald-950"
                              : "bg-white hover:bg-teal-50 text-[#0F4C5C] border-[#0F4C5C]"
                          }`}
                        >
                          <Check className="w-6 h-6 shrink-0" aria-hidden="true" />
                          <span>{isTaken ? "Taken ✓ (Undo)" : "Mark as Taken"}</span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })
        )}
      </section>

      {/* 2. CLEARLY SEPARATED PAUSED / ON HOLD MEDICATIONS */}
      <section
        aria-label="Paused and temporarily held medications"
        className="space-y-3"
      >
        <div className="flex items-center gap-2.5">
          <PauseCircle className="w-7 h-7 text-amber-800 shrink-0" aria-hidden="true" />
          <h2 className="text-2xl font-extrabold text-slate-900 m-0">
            Paused / On Hold ({pausedReminders.length})
          </h2>
        </div>

        {pausedReminders.length === 0 ? (
          <p className="text-slate-700 m-0 bg-white border-2 border-slate-300 rounded-xl p-4">
            No medications are currently on temporary hold.
          </p>
        ) : (
          <ul className="space-y-3 list-none p-0 m-0" role="list">
            {pausedReminders.map((rem) => (
              <li
                key={rem.id}
                className="cm-card bg-amber-50 border-2 border-amber-800 rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 text-amber-950"
              >
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="px-3 py-1 rounded-lg bg-amber-800 text-white font-bold text-sm">
                      ON HOLD — DO NOT TAKE YET
                    </span>
                    <span className="text-xl font-extrabold text-slate-950">
                      {rem.name}
                      {rem.dosage ? ` (${rem.dosage})` : ""}
                    </span>
                  </div>
                  {rem.effectiveDate && (
                    <p className="m-0 font-bold">
                      Hold effective date:{" "}
                      {formatIsoDateFriendly(rem.effectiveDate)}
                    </p>
                  )}
                  {rem.holdUntilOrCondition && (
                    <p className="m-0 font-bold">
                      Hold / Resume condition: {rem.holdUntilOrCondition}
                    </p>
                  )}
                  <p className="m-0 text-sm text-amber-950/90">
                    Paperwork quote: “{rem.sourceQuote}”
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    setResumeTarget(rem);
                    setResumeTime(rem.timeSlots[0]?.time || "08:00");
                    setResumeDosage(rem.dosage || "");
                  }}
                  aria-label={`Resume paused medication ${rem.name}`}
                  className="tap-target shrink-0 px-5 py-3 rounded-xl bg-white hover:bg-amber-100 text-amber-950 font-bold border-2 border-amber-900 inline-flex items-center gap-2 cursor-pointer"
                >
                  <PlayCircle className="w-5 h-5 shrink-0" aria-hidden="true" />
                  Resume Medication…
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* 3. DISCONTINUED & AS-NEEDED (PRN) REFERENCE STRIP */}
      {(discontinuedReminders.length > 0 || state.prnItems.length > 0) && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {discontinuedReminders.length > 0 && (
            <div className="cm-card bg-red-50/70 border-2 border-red-800 rounded-2xl p-5 space-y-3">
              <div className="flex items-center gap-2">
                <OctagonX className="w-6 h-6 text-red-800 shrink-0" aria-hidden="true" />
                <h2 className="text-xl font-extrabold text-red-950 m-0">
                  Permanently Stopped ({discontinuedReminders.length})
                </h2>
              </div>
              <ul className="space-y-2.5 list-none p-0 m-0" role="list">
                {discontinuedReminders.map((rem) => (
                  <li
                    key={rem.id}
                    className="bg-white border border-red-300 rounded-xl p-3.5 space-y-1"
                  >
                    <p className="font-bold text-red-950 m-0 line-through">
                      {rem.name} {rem.dosage ? `(${rem.dosage})` : ""}
                    </p>
                    {rem.effectiveDate && (
                      <p className="text-sm font-semibold text-red-900 m-0">
                        Stopped effective {formatIsoDateFriendly(rem.effectiveDate)}
                      </p>
                    )}
                    <p className="text-sm text-slate-700 m-0">
                      “{rem.sourceQuote}”
                    </p>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {state.prnItems.length > 0 && (
            <div className="cm-card bg-white border-2 border-slate-500 rounded-2xl p-5 space-y-3">
              <div className="flex items-center gap-2">
                <Pill className="w-6 h-6 text-slate-700 shrink-0" aria-hidden="true" />
                <h2 className="text-xl font-extrabold text-slate-900 m-0">
                  As-Needed (PRN · No Daily Alarm) ({state.prnItems.length})
                </h2>
              </div>
              <ul className="space-y-2.5 list-none p-0 m-0" role="list">
                {state.prnItems.map((prn) => (
                  <li
                    key={prn.id}
                    className="bg-slate-50 border border-slate-300 rounded-xl p-3.5 space-y-1"
                  >
                    <p className="font-bold text-slate-950 m-0">
                      {prn.name} {prn.dosage ? `(${prn.dosage})` : ""}
                    </p>
                    {prn.frequencyRaw && (
                      <p className="text-sm font-semibold text-slate-800 m-0">
                        {prn.frequencyRaw}
                      </p>
                    )}
                    <p className="text-sm text-slate-700 m-0">
                      “{prn.sourceQuote}”
                    </p>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}

      {/* 4. DATED CAREGIVER & DOCUMENT HISTORY FEED */}
      <section aria-label="Caregiver and document history feed" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <BookOpenCheck
              className="w-7 h-7 text-indigo-800 shrink-0"
              aria-hidden="true"
            />
            <h2 className="text-2xl font-extrabold text-slate-900 m-0">
              Caregiver &amp; Document History ({state.historyEvents.length})
            </h2>
          </div>

          {(state.reminders.length > 0 || state.historyEvents.length > 0) && (
            <button
              type="button"
              onClick={() => setClearConfirmOpen(true)}
              className="tap-target px-3.5 py-2 rounded-xl bg-white hover:bg-red-50 text-red-800 font-bold border-2 border-red-300 text-sm inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Trash2 className="w-4 h-4" aria-hidden="true" />
              Reset Demo Data
            </button>
          )}
        </div>

        {state.historyEvents.length === 0 ? (
          <p className="text-slate-700 m-0 bg-white border-2 border-slate-300 rounded-xl p-4">
            Past caregiver-logged doses, confirmed paperwork summaries, and hold/stop
            audit events will appear here with dates.
          </p>
        ) : (
          <ol className="space-y-3 list-none p-0 m-0">
            {state.historyEvents.slice(0, 30).map((evt) => (
              <li
                key={evt.id}
                className="cm-card bg-white border-2 border-slate-300 rounded-2xl p-4 space-y-1.5"
              >
                <div className="flex flex-wrap items-center gap-2 text-sm font-bold">
                  <span className="px-2.5 py-0.5 rounded bg-slate-200 text-slate-900">
                    {formatIsoDateFriendly(evt.date)}
                  </span>
                  {evt.reportedTime && (
                    <span className="px-2.5 py-0.5 rounded bg-indigo-100 text-indigo-950 border border-indigo-600">
                      Reported time: {evt.reportedTime}
                    </span>
                  )}
                  <span className="text-slate-600 uppercase tracking-wide text-xs">
                    {evt.kind.replace(/_/g, " ")}
                  </span>
                </div>
                <p className="font-bold text-slate-950 m-0">{evt.title}</p>
                <p className="text-base text-slate-800 m-0 reading-prose">
                  {evt.detail}
                </p>
                {evt.sourceQuote && (
                  <p className="text-sm text-slate-700 m-0 font-mono bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-200">
                    “{evt.sourceQuote}”
                  </p>
                )}
              </li>
            ))}
          </ol>
        )}
      </section>

      {/* Native <dialog> Explicit Resume Confirmation */}
      <ConfirmDialog
        open={Boolean(resumeTarget)}
        title={
          resumeTarget
            ? `Resume ${resumeTarget.name}?`
            : "Resume Medication?"
        }
        confirmLabel="Yes, Resume Daily Reminders"
        cancelLabel="Keep Paused"
        onConfirm={() => {
          if (resumeTarget) {
            onResumePaused(resumeTarget.id, {
              resumeTime,
              dosage: resumeDosage.trim() || resumeTarget.dosage,
            });
          }
        }}
        onClose={() => setResumeTarget(null)}
      >
        {resumeTarget && (
          <>
            <p className="m-0 reading-prose">
              Please confirm with your doctor or caregiver that the hold
              condition has ended before restarting{" "}
              <strong>
                {resumeTarget.name}
                {resumeTarget.dosage ? ` (${resumeTarget.dosage})` : ""}
              </strong>
              .
            </p>
            {resumeTarget.holdUntilOrCondition && (
              <div className="p-3.5 rounded-xl bg-amber-50 border-2 border-amber-700 text-amber-950 font-semibold">
                Original hold note: {resumeTarget.holdUntilOrCondition}
              </div>
            )}
            {resumeTarget.timeSlots.length > 0 ? (
              <p className="m-0 text-base text-slate-800">
                Restoring daily schedule:{" "}
                <strong>
                  {resumeTarget.timeSlots
                    .map((s) => formatClockTime12h(s.time))
                    .join(", ")}
                </strong>
              </p>
            ) : (
              <div className="p-4 rounded-xl bg-slate-50 border-2 border-slate-300 space-y-3">
                <p className="m-0 text-sm font-bold text-slate-900">
                  This paused medication has no saved daily time yet. Confirm the
                  time you should take it:
                </p>
                <div className="flex flex-wrap items-center gap-3">
                  <label htmlFor="resume-time-input" className="text-sm font-bold">
                    Daily time:
                  </label>
                  <input
                    id="resume-time-input"
                    type="time"
                    value={resumeTime}
                    onChange={(e) => setResumeTime(e.target.value)}
                    className="tap-target px-3 py-2 rounded-lg border-2 border-slate-600 bg-white font-bold"
                  />
                  <span className="font-bold">({formatClockTime12h(resumeTime)})</span>
                </div>
                {!resumeTarget.dosage && (
                  <div className="space-y-1">
                    <label htmlFor="resume-dose-input" className="block text-sm font-bold">
                      Verified dosage (optional):
                    </label>
                    <input
                      id="resume-dose-input"
                      type="text"
                      value={resumeDosage}
                      onChange={(e) => setResumeDosage(e.target.value)}
                      placeholder="e.g. 25 mg"
                      className="tap-target w-full px-3 py-2 rounded-lg border-2 border-slate-600 bg-white font-semibold"
                    />
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </ConfirmDialog>

      {/* Native <dialog> Clear Demo Data Confirmation */}
      <ConfirmDialog
        open={clearConfirmOpen}
        title="Reset All Local Medications & History?"
        confirmLabel="Yes, Clear All Local Data"
        cancelLabel="Keep My Data"
        confirmTone="danger"
        onConfirm={onClearAllData}
        onClose={() => setClearConfirmOpen(false)}
      >
        <p className="m-0 reading-prose">
          This clears all reminders, paused holds, scanned documents, and
          history stored in this browser.
        </p>
      </ConfirmDialog>
    </div>
  );
}
