import type {
  MedicationItem,
  ScheduledTimeSlot,
  TimingPeriod,
  WithFood,
} from "../types/medical";

export const TIMING_PERIOD_ORDER: TimingPeriod[] = [
  "morning",
  "afternoon",
  "evening",
  "bedtime",
];

export const TIMING_PERIOD_META: Record<
  TimingPeriod,
  { label: string; windowHint: string }
> = {
  morning: { label: "Morning", windowHint: "Before noon" },
  afternoon: { label: "Afternoon", windowHint: "12:00 PM – 4:59 PM" },
  evening: { label: "Evening", windowHint: "5:00 PM – 8:29 PM" },
  bedtime: { label: "Bedtime", windowHint: "8:30 PM & later" },
};

export const WITH_FOOD_LABELS: Record<Exclude<WithFood, null>, string> = {
  before_meal: "Take before a meal",
  with_meal: "Take with food / meal",
  after_meal: "Take after a meal",
  empty_stomach: "Take on an empty stomach",
  no_restriction: "With or without food",
};

const TIME_RE = /^(?:[01]\d|2[0-3]):[0-5]\d$/;

export function isValidClockTime(time: string): boolean {
  return TIME_RE.test(time.trim());
}

/**
 * Classify a 24-hour HH:MM string into a daily timeline period.
 */
export function inferPeriodFromTime(time: string): TimingPeriod {
  if (!isValidClockTime(time)) return "morning";
  const [hhStr, mmStr] = time.split(":");
  const minutes = Number(hhStr) * 60 + Number(mmStr);
  if (minutes < 12 * 60) return "morning";
  if (minutes < 17 * 60) return "afternoon";
  if (minutes < 20 * 60 + 30) return "evening";
  return "bedtime";
}

/**
 * Deterministic mapping from canonical `timing_periods` + `with_food` to a suggested
 * editable default clock time when no `explicit_times[]` were prescribed on the page.
 */
export function suggestedTimeForPeriod(
  period: TimingPeriod,
  withFood: WithFood,
): string {
  switch (period) {
    case "morning":
      if (withFood === "before_meal" || withFood === "empty_stomach") {
        return "07:30";
      }
      if (withFood === "after_meal") return "08:30";
      return "08:00";
    case "afternoon":
      if (withFood === "before_meal" || withFood === "empty_stomach") {
        return "12:30";
      }
      if (withFood === "after_meal") return "13:30";
      return "13:00";
    case "evening":
      if (withFood === "before_meal" || withFood === "empty_stomach") {
        return "17:30";
      }
      if (withFood === "after_meal") return "18:30";
      return "18:00";
    case "bedtime":
      return "21:30";
  }
}

function defaultSuggestedTimesForDosesPerDay(
  dosesPerDay: number,
  withFood: WithFood,
): Array<{ time: string; period: TimingPeriod }> {
  if (dosesPerDay <= 1) {
    return [{ time: suggestedTimeForPeriod("morning", withFood), period: "morning" }];
  }
  if (dosesPerDay === 2) {
    return [
      { time: suggestedTimeForPeriod("morning", withFood), period: "morning" },
      { time: suggestedTimeForPeriod("evening", withFood), period: "evening" },
    ];
  }
  if (dosesPerDay === 3) {
    return [
      { time: suggestedTimeForPeriod("morning", withFood), period: "morning" },
      { time: suggestedTimeForPeriod("afternoon", withFood), period: "afternoon" },
      { time: suggestedTimeForPeriod("evening", withFood), period: "evening" },
    ];
  }
  return [
    { time: suggestedTimeForPeriod("morning", withFood), period: "morning" },
    { time: suggestedTimeForPeriod("afternoon", withFood), period: "afternoon" },
    { time: suggestedTimeForPeriod("evening", withFood), period: "evening" },
    { time: suggestedTimeForPeriod("bedtime", withFood), period: "bedtime" },
  ];
}

/**
 * Build editable `ScheduledTimeSlot[]` from a `MedicationItem`.
 * - Strictly preserves literally prescribed clock times (`explicit_times[]`) as `source: "prescribed"`.
 * - Deterministically derives `source: "suggested"` slots from `timing_periods[]` + `with_food`
 *   (or `doses_per_day` fallback) ONLY when `explicit_times[]` is empty.
 */
export function buildInitialTimeSlots(med: MedicationItem): ScheduledTimeSlot[] {
  const explicit = (med.explicit_times || [])
    .map((t) => t.trim())
    .filter(isValidClockTime);

  if (explicit.length > 0) {
    const unique = Array.from(new Set(explicit)).sort();
    return unique.map((time, idx) => ({
      id: `prescribed-${idx}-${time}`,
      time,
      period: inferPeriodFromTime(time),
      source: "prescribed" as const,
    }));
  }

  const periods = (med.timing_periods || []).filter((p): p is TimingPeriod =>
    TIMING_PERIOD_ORDER.includes(p),
  );

  if (periods.length > 0) {
    const ordered = TIMING_PERIOD_ORDER.filter((p) => periods.includes(p));
    return ordered.map((period, idx) => ({
      id: `suggested-${idx}-${period}`,
      time: suggestedTimeForPeriod(period, med.with_food),
      period,
      source: "suggested" as const,
    }));
  }

  if (med.doses_per_day && med.doses_per_day > 0) {
    return defaultSuggestedTimesForDosesPerDay(med.doses_per_day, med.with_food).map(
      (entry, idx) => ({
        id: `suggested-dpd-${idx}-${entry.time}`,
        time: entry.time,
        period: entry.period,
        source: "suggested" as const,
      }),
    );
  }

  if (med.proposed_action === "create_reminder") {
    return [
      {
        id: "suggested-default-morning",
        time: suggestedTimeForPeriod("morning", med.with_food),
        period: "morning",
        source: "suggested",
      },
    ];
  }

  return [];
}

/**
 * Format 24-hour "HH:MM" into familiar US 12-hour clock display ("7:30 AM", "9:30 PM").
 */
export function formatClockTime12h(time24: string): string {
  if (!isValidClockTime(time24)) return time24;
  const [hhRaw, mmRaw] = time24.split(":");
  const hh = Number(hhRaw);
  const period = hh >= 12 ? "PM" : "AM";
  const h12 = hh % 12 === 0 ? 12 : hh % 12;
  return `${h12}:${mmRaw} ${period}`;
}

/**
 * Format YYYY-MM-DD cleanly for older adults (e.g., "Dec 9, 2026") without timezone drift.
 */
export function formatIsoDateFriendly(isoDate: string | null | undefined): string {
  if (!isoDate) return "No date printed";
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(isoDate.trim());
  if (!match) return isoDate;
  const year = Number(match[1]);
  const monthIdx = Number(match[2]) - 1;
  const day = Number(match[3]);
  const months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
  ];
  const monthName = months[monthIdx];
  if (!monthName) return isoDate;
  return `${monthName} ${day}, ${year}`;
}

export function getLocalDateIso(now: Date = new Date()): string {
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}
