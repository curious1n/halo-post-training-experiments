import type { StoredReminder } from "../types/medical";
import { WITH_FOOD_LABELS, formatClockTime12h, isValidClockTime } from "./schedule";

function escapeIcsText(raw: string): string {
  return raw
    .replace(/\\/g, "\\\\")
    .replace(/\r?\n/g, "\\n")
    .replace(/;/g, "\\;")
    .replace(/,/g, "\\,");
}

function formatUtcStamp(date: Date): string {
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, "0");
  const d = String(date.getUTCDate()).padStart(2, "0");
  const hh = String(date.getUTCHours()).padStart(2, "0");
  const mm = String(date.getUTCMinutes()).padStart(2, "0");
  const ss = String(date.getUTCSeconds()).padStart(2, "0");
  return `${y}${m}${d}T${hh}${mm}${ss}Z`;
}

function formatLocalDatePart(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}${m}${d}`;
}

/**
 * Generate an RFC 5545 compliant `.ics` calendar string for all currently ACTIVE reminders.
 * Never exports paused or discontinued medications so stopped meds never trigger calendar alarms.
 */
export function buildMedicationsIcs(
  reminders: StoredReminder[],
  now: Date = new Date(),
): string {
  const activeReminders = reminders.filter(
    (r) => r.state === "active" && r.timeSlots.length > 0,
  );
  const dtStamp = formatUtcStamp(now);
  const startDate = formatLocalDatePart(now);

  const lines: string[] = [
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    "PRODID:-//ClearMed Companion//Elderly Medication Schedule//EN",
    "CALSCALE:GREGORIAN",
    "METHOD:PUBLISH",
    "X-WR-CALNAME:Daily Medication Reminders",
  ];

  for (const reminder of activeReminders) {
    for (const slot of reminder.timeSlots) {
      if (!isValidClockTime(slot.time)) continue;
      const [hh, mm] = slot.time.split(":");
      const startMinutes = Number(hh) * 60 + Number(mm);
      const endMinutes = Math.min(23 * 60 + 59, startMinutes + 15);
      const endHh = String(Math.floor(endMinutes / 60)).padStart(2, "0");
      const endMm = String(endMinutes % 60).padStart(2, "0");

      const summary = reminder.dosage
        ? `Take ${reminder.name} (${reminder.dosage})`
        : `Take ${reminder.name}`;

      const descParts = [
        reminder.dosage ? `Dose: ${reminder.dosage}` : null,
        reminder.withFood ? WITH_FOOD_LABELS[reminder.withFood] : null,
        slot.source === "prescribed"
          ? "Time source: Prescribed on paperwork"
          : slot.source === "custom"
            ? "Time source: Custom time set by you"
            : "Time source: Suggested — adjust to your routine",
        reminder.sourceQuote ? `Paperwork quote: "${reminder.sourceQuote}"` : null,
        ...reminder.warnings.map((w) => `Note: ${w}`),
      ].filter(Boolean) as string[];

      const rrule = reminder.durationDays
        ? `RRULE:FREQ=DAILY;COUNT=${reminder.durationDays}`
        : "RRULE:FREQ=DAILY";

      lines.push(
        "BEGIN:VEVENT",
        `UID:${reminder.id}-${hh}${mm}@clearmed.local`,
        `DTSTAMP:${dtStamp}`,
        `DTSTART:${startDate}T${hh}${mm}00`,
        `DTEND:${startDate}T${endHh}${endMm}00`,
        rrule,
        `SUMMARY:${escapeIcsText(summary)}`,
        `DESCRIPTION:${escapeIcsText(descParts.join("\n"))}`,
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        `DESCRIPTION:${escapeIcsText(summary)}`,
        "TRIGGER:PT0M",
        "END:VALARM",
        "END:VEVENT",
      );
    }
  }

  lines.push("END:VCALENDAR", "");
  return lines.join("\r\n");
}

export function downloadMedicationsIcs(reminders: StoredReminder[]): boolean {
  const activeCount = reminders.filter(
    (r) => r.state === "active" && r.timeSlots.length > 0,
  ).length;
  if (activeCount === 0) return false;

  const ics = buildMedicationsIcs(reminders);
  const blob = new Blob([ics], { type: "text/calendar;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "clearmed-daily-medications.ics";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}

export function isNotificationSupported(): boolean {
  return typeof window !== "undefined" && "Notification" in window;
}

export async function requestNotificationPermission(): Promise<NotificationPermission | "unsupported"> {
  if (!isNotificationSupported()) return "unsupported";
  if (Notification.permission === "granted") return "granted";
  try {
    return await Notification.requestPermission();
  } catch {
    return "denied";
  }
}

export function sendTestMedicationNotification(): boolean {
  if (!isNotificationSupported() || Notification.permission !== "granted") {
    return false;
  }
  try {
    new Notification("ClearMed Companion Reminder Test", {
      body: "Medication reminders are active on this device. You will be alerted at your scheduled times while this app is open.",
      tag: "clearmed-test",
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * Schedule in-tab browser notifications for upcoming active doses later today.
 * Returns a cleanup callback cancelling all pending timers.
 */
export function scheduleTodayBrowserNotifications(
  reminders: StoredReminder[],
  takenLog: Record<string, string>,
  todayIso: string,
): () => void {
  if (!isNotificationSupported() || Notification.permission !== "granted") {
    return () => {};
  }

  const now = new Date();
  const timers: number[] = [];

  for (const reminder of reminders) {
    if (reminder.state !== "active") continue;
    for (const slot of reminder.timeSlots) {
      if (!isValidClockTime(slot.time)) continue;
      const takenKey = `${todayIso}::${reminder.id}::${slot.time}`;
      if (takenLog[takenKey]) continue;

      const [hh, mm] = slot.time.split(":").map(Number);
      const target = new Date(
        now.getFullYear(),
        now.getMonth(),
        now.getDate(),
        hh,
        mm,
        0,
        0,
      );
      const delayMs = target.getTime() - now.getTime();
      if (delayMs > 0 && delayMs <= 24 * 60 * 60 * 1000) {
        const timerId = window.setTimeout(() => {
          try {
            new Notification(`Time for ${reminder.name}`, {
              body: `${reminder.dosage || "Scheduled dose"} at ${formatClockTime12h(slot.time)}${
                reminder.withFood ? ` — ${WITH_FOOD_LABELS[reminder.withFood]}` : ""
              }`,
              tag: `clearmed-${reminder.id}-${slot.time}`,
            });
          } catch {
            // Mobile browsers that forbid direct `new Notification()` constructor degrade gracefully
          }
        }, delayMs);
        timers.push(timerId);
      }
    }
  }

  return () => {
    for (const id of timers) {
      window.clearTimeout(id);
    }
  };
}
