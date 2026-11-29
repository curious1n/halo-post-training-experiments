import { describe, expect, it } from "vitest";
import type { MedicationItem, SavedDocument } from "../../types/medical";
import {
  DEFAULT_API_BASE_URL,
  fetchApiHealth,
  normalizeBaseUrl,
  validateApiBaseUrl,
} from "../api";
import {
  findExistingReminderForDrug,
  normalizeDrugName,
  reconcileAgainstExistingReminders,
} from "../reconciliation";
import { buildMedicationsIcs } from "../reminders";
import {
  buildInitialTimeSlots,
  formatClockTime12h,
  inferPeriodFromTime,
} from "../schedule";
import {
  applyConfirmedDraftToState,
  createInitialState,
  findDuplicateDocumentByHash,
  resumePausedReminderInState,
  seedSampleActiveRegimen,
  toggleTakenInState,
} from "../storage";

function makeMed(overrides: Partial<MedicationItem> = {}): MedicationItem {
  return {
    name: "Lisinopril",
    generic_name: "lisinopril",
    dosage: "10 mg",
    frequency_raw: "1 tab PO BID",
    doses_per_day: 2,
    timing_periods: ["morning", "evening"],
    explicit_times: [],
    with_food: "no_restriction",
    duration_days: null,
    proposed_action: "create_reminder",
    effective_date: null,
    hold_until_or_condition: null,
    reported_time: null,
    source_quote: "Lisinopril 10 mg — Take 1 tablet twice daily",
    warnings: [],
    confidence: 0.98,
    needs_verification: false,
    ...overrides,
  };
}

function makeDoc(overrides: Partial<SavedDocument> = {}): SavedDocument {
  return {
    id: "doc_1",
    imageSha256: "abc123def456",
    fileName: "rx.png",
    documentType: "prescription",
    documentDate: "2026-11-29",
    elderlySummary: "Take your daily blood pressure pills as directed.",
    record: {
      document_type: "prescription",
      document_date: "2026-11-29",
      medications: [],
      clinical_summary: {
        diagnoses: [],
        vitals: {},
        follow_ups: [],
        doctor_instructions: null,
      },
      elderly_summary: "Take your daily blood pressure pills as directed.",
      safety_flags: [],
    },
    modelUsed: "finetuned",
    latencyMs: 9200,
    scannedAt: "2026-11-29T10:00:00.000Z",
    confirmedAt: null,
    ...overrides,
  };
}

describe("schedule.ts — explicit vs. suggested clock time mapping", () => {
  it("preserves explicit_times strictly as prescribed without inventing extra slots", () => {
    const slots = buildInitialTimeSlots(
      makeMed({
        name: "Diltiazem",
        explicit_times: ["19:30", "07:30"],
        timing_periods: ["morning", "evening"],
      }),
    );
    expect(slots.map((s) => [s.time, s.source, s.period])).toEqual([
      ["07:30", "prescribed", "morning"],
      ["19:30", "prescribed", "evening"],
    ]);
  });

  it("maps timing_periods + with_food deterministically as suggested times when explicit_times is empty", () => {
    const beforeMeal = buildInitialTimeSlots(
      makeMed({
        explicit_times: [],
        timing_periods: ["morning", "evening"],
        with_food: "before_meal",
      }),
    );
    expect(beforeMeal.map((s) => [s.time, s.source])).toEqual([
      ["07:30", "suggested"],
      ["17:30", "suggested"],
    ]);

    const afterMeal = buildInitialTimeSlots(
      makeMed({
        explicit_times: [],
        timing_periods: ["morning", "bedtime"],
        with_food: "after_meal",
      }),
    );
    expect(afterMeal.map((s) => [s.time, s.source])).toEqual([
      ["08:30", "suggested"],
      ["21:30", "suggested"],
    ]);
  });

  it("formats 24h times into friendly US 12h labels and classifies periods", () => {
    expect(formatClockTime12h("07:30")).toBe("7:30 AM");
    expect(formatClockTime12h("12:00")).toBe("12:00 PM");
    expect(formatClockTime12h("21:30")).toBe("9:30 PM");
    expect(formatClockTime12h("00:15")).toBe("12:15 AM");
    expect(inferPeriodFromTime("08:00")).toBe("morning");
    expect(inferPeriodFromTime("13:00")).toBe("afternoon");
    expect(inferPeriodFromTime("18:30")).toBe("evening");
    expect(inferPeriodFromTime("21:30")).toBe("bedtime");
  });
});

describe("reconciliation.ts — deterministic brand/generic matching", () => {
  it("normalizes brand, generic, and trailing salt forms without mangling electrolytes or parenthetical generics", () => {
    expect(normalizeDrugName("Jardiance 25 mg")).toBe("empagliflozin");
    expect(normalizeDrugName("Empagliflozin tablets")).toBe("empagliflozin");
    expect(normalizeDrugName("Lasix")).toBe("furosemide");
    expect(normalizeDrugName("Metoprolol Succinate ER")).toBe("metoprolol");
    expect(normalizeDrugName("Potassium Chloride 20 mEq")).toBe("potassium chloride");
    expect(normalizeDrugName("Calcium Carbonate 500 mg")).toBe("calcium carbonate");
  });

  it("never auto-matches mealtime insulin (Humalog) to basal insulin (Lantus)", () => {
    const base = createInitialState();
    const { nextState } = applyConfirmedDraftToState(
      base,
      makeDoc({ id: "doc_ins", imageSha256: "ins_hash_1" }),
      [
        {
          index: 0,
          include: true,
          action: "create_reminder",
          name: "Lantus",
          genericName: "insulin glargine",
          dosage: "20 units",
          frequencyRaw: "qHS",
          withFood: null,
          durationDays: null,
          timeSlots: [{ id: "t1", time: "21:30", period: "bedtime", source: "suggested" }],
          effectiveDate: null,
          holdUntilOrCondition: null,
          reportedTime: null,
          sourceQuote: "Lantus 20 units at bedtime",
          warnings: [],
          reconcileReminderId: null,
          updateExistingReminderId: null,
        },
      ],
    );

    const stopHumalog = reconcileAgainstExistingReminders(
      {
        name: "Humalog",
        generic_name: "insulin lispro",
        proposed_action: "mark_discontinued",
      },
      nextState.reminders,
    );
    expect(stopHumalog.autoMatchedReminderId).toBeNull();
    expect(stopHumalog.matchConfidence).toBe("none");

    const matchParenthetical = reconcileAgainstExistingReminders(
      {
        name: "Basaglar (insulin glargine)",
        generic_name: null,
        proposed_action: "mark_held",
      },
      nextState.reminders,
    );
    expect(matchParenthetical.autoMatchedReminderId).toBe(nextState.reminders[0].id);
    expect(matchParenthetical.matchConfidence).toBe("exact");
  });

  it("auto-matches mark_held and mark_discontinued against seeded active regimen and provides manual candidates", () => {
    const seeded = seedSampleActiveRegimen(createInitialState(), "2026-11-29T08:00:00Z");

    const holdMatch = reconcileAgainstExistingReminders(
      {
        name: "Empagliflozin",
        generic_name: "empagliflozin",
        proposed_action: "mark_held",
      },
      seeded.reminders,
    );
    expect(holdMatch.matchConfidence).toBe("exact");
    expect(holdMatch.autoMatchedReminderId).toBeTruthy();
    expect(holdMatch.candidates.length).toBe(2);

    const unmatched = reconcileAgainstExistingReminders(
      {
        name: "Warfarin",
        generic_name: "warfarin",
        proposed_action: "mark_discontinued",
      },
      seeded.reminders,
    );
    expect(unmatched.autoMatchedReminderId).toBeNull();
    expect(unmatched.candidates.length).toBe(2); // Manual fallback candidates available
  });

  it("detects existing active drug before duplicating a reminder", () => {
    const seeded = seedSampleActiveRegimen(createInitialState(), "2026-11-29T08:00:00Z");
    const dup = findExistingReminderForDrug(
      { name: "Jardiance", generic_name: null },
      seeded.reminders,
    );
    expect(dup?.name).toBe("Jardiance");
  });
});

describe("storage.ts & reminders.ts — confirmation reducer, dedup, pause/resume & ICS", () => {
  it("applies all 6 proposed_action outcomes safely and blocks duplicate-hash uploads", () => {
    const initial = seedSampleActiveRegimen(createInitialState(), "2026-11-29T08:00:00Z");
    const jardiance = initial.reminders.find((r) => r.normalizedKey === "empagliflozin")!;
    const glipizide = initial.reminders.find((r) => r.normalizedKey === "glipizide")!;

    const doc = makeDoc({
      id: "doc_discharge",
      imageSha256: "deadbeef0123",
      documentType: "discharge_summary",
      fileName: "diag15_104_discharge_mixed.png",
    });

    const { nextState, counts } = applyConfirmedDraftToState(
      initial,
      doc,
      [
        {
          index: 0,
          include: true,
          action: "create_reminder",
          name: "Allopurinol",
          genericName: "allopurinol",
          dosage: "100 mg",
          frequencyRaw: "1 tab PO BID",
          withFood: "after_meal",
          durationDays: null,
          timeSlots: [
            { id: "s1", time: "08:30", period: "morning", source: "suggested" },
            { id: "s2", time: "18:30", period: "evening", source: "suggested" },
          ],
          effectiveDate: null,
          holdUntilOrCondition: null,
          reportedTime: null,
          sourceQuote: "Allopurinol 100 mg PO BID after meals",
          warnings: [],
          reconcileReminderId: null,
          updateExistingReminderId: null,
        },
        {
          index: 1,
          include: true,
          action: "mark_held",
          name: "Jardiance",
          genericName: "empagliflozin",
          dosage: "25 mg",
          frequencyRaw: null,
          withFood: null,
          durationDays: null,
          timeSlots: [],
          effectiveDate: "2026-12-06",
          holdUntilOrCondition: "3 days prior to procedure on 2026-12-09",
          reportedTime: null,
          sourceQuote: "HOLD Jardiance 25 mg 3 days prior to procedure on 2026-12-09",
          warnings: [],
          reconcileReminderId: jardiance.id,
          updateExistingReminderId: null,
        },
        {
          index: 2,
          include: true,
          action: "mark_discontinued",
          name: "Glipizide",
          genericName: "glipizide",
          dosage: "10 mg",
          frequencyRaw: null,
          withFood: null,
          durationDays: null,
          timeSlots: [],
          effectiveDate: "2026-11-29",
          holdUntilOrCondition: null,
          reportedTime: null,
          sourceQuote: "STOP Glipizide 10 mg permanently",
          warnings: [],
          reconcileReminderId: glipizide.id,
          updateExistingReminderId: null,
        },
        {
          index: 3,
          include: true,
          action: "prn_no_schedule",
          name: "Famotidine",
          genericName: "famotidine",
          dosage: "20 mg",
          frequencyRaw: "PRN heartburn",
          withFood: null,
          durationDays: null,
          timeSlots: [],
          effectiveDate: null,
          holdUntilOrCondition: null,
          reportedTime: null,
          sourceQuote: "Famotidine 20 mg PRN heartburn",
          warnings: [],
          reconcileReminderId: null,
          updateExistingReminderId: null,
        },
        {
          index: 4,
          include: true,
          action: "log_history_event",
          name: "Rosuvastatin",
          genericName: "rosuvastatin",
          dosage: "5 mg",
          frequencyRaw: null,
          withFood: null,
          durationDays: null,
          timeSlots: [],
          effectiveDate: null,
          holdUntilOrCondition: null,
          reportedTime: "08:15",
          sourceQuote: "Mom took Rosuvastatin 5 mg at 8:15 AM",
          warnings: [],
          reconcileReminderId: null,
          updateExistingReminderId: null,
        },
        {
          index: 5,
          include: true,
          action: "needs_review",
          name: "Digoxin",
          genericName: "digoxin",
          dosage: null,
          frequencyRaw: null,
          withFood: null,
          durationDays: null,
          timeSlots: [],
          effectiveDate: null,
          holdUntilOrCondition: null,
          reportedTime: null,
          sourceQuote: "DIGOXIN [glare hides dose]",
          warnings: [],
          reconcileReminderId: null,
          updateExistingReminderId: null,
        },
      ],
      "2026-11-29T10:30:00Z",
    );

    expect(counts).toEqual({
      activated: 1,
      updated: 0,
      paused: 1,
      discontinued: 1,
      historyLogged: 1,
      prnSaved: 1,
      needsReviewLogged: 1,
    });

    // Only Allopurinol should be active! Jardiance is paused, Glipizide is discontinued.
    expect(nextState.reminders.filter((r) => r.state === "active").map((r) => r.name)).toEqual([
      "Allopurinol",
    ]);
    const paused = nextState.reminders.find((r) => r.id === jardiance.id)!;
    expect(paused.state).toBe("paused");
    expect(paused.holdUntilOrCondition).toContain("2026-12-09");
    expect(nextState.reminders.find((r) => r.id === glipizide.id)!.state).toBe("discontinued");

    // Duplicate upload protection matches SHA-256
    expect(findDuplicateDocumentByHash(nextState, "DEADBEEF0123")?.id).toBe("doc_discharge");

    // ICS export includes ONLY active reminders (Allopurinol), never paused/stopped
    const ics = buildMedicationsIcs(nextState.reminders, new Date("2026-11-29T10:30:00Z"));
    expect(ics).toContain("BEGIN:VCALENDAR\r\n");
    expect(ics).toContain("Take Allopurinol (100 mg)");
    expect(ics).not.toContain("Jardiance");
    expect(ics).not.toContain("Glipizide");
    expect(ics).not.toContain("Famotidine");
    expect(ics).not.toContain("Digoxin");

    // Explicit resume moves Jardiance back to active
    const resumed = resumePausedReminderInState(nextState, jardiance.id, {
      resumeTime: "18:30",
      nowIso: "2026-12-10T09:00:00Z",
    });
    expect(resumed.reminders.find((r) => r.id === jardiance.id)!.state).toBe("active");

    // Defense-in-depth: create_reminder with null dosage is never activated
    const { nextState: guardedState, counts: guardedCounts } =
      applyConfirmedDraftToState(
        resumed,
        makeDoc({ id: "doc_null", imageSha256: "null_dose_hash" }),
        [
          {
            index: 0,
            include: true,
            action: "create_reminder",
            name: "Levothyroxine",
            genericName: "levothyroxine",
            dosage: null,
            frequencyRaw: "daily",
            withFood: null,
            durationDays: null,
            timeSlots: [
              { id: "s1", time: "08:00", period: "morning", source: "suggested" },
            ],
            effectiveDate: null,
            holdUntilOrCondition: null,
            reportedTime: null,
            sourceQuote: "Levothyroxine [blurry]",
            warnings: [],
            reconcileReminderId: null,
            updateExistingReminderId: null,
          },
        ],
      );
    expect(guardedCounts.activated).toBe(0);
    expect(guardedCounts.needsReviewLogged).toBe(1);
    expect(
      guardedState.reminders.some((r) => r.name === "Levothyroxine"),
    ).toBe(false);

    // Taken log toggles cleanly
    const allopurinolId = nextState.reminders.find((r) => r.name === "Allopurinol")!.id;
    const takenOnce = toggleTakenInState(resumed, "2026-11-29", allopurinolId, "08:30");
    expect(takenOnce.takenLog["2026-11-29::" + allopurinolId + "::08:30"]).toBeTruthy();
    const undone = toggleTakenInState(takenOnce, "2026-11-29", allopurinolId, "08:30");
    expect(undone.takenLog["2026-11-29::" + allopurinolId + "::08:30"]).toBeUndefined();
  });
});

describe("api.ts — Bring-Your-Own Modal defaults & URL validation", () => {
  it("never hardcodes a personal Modal URL by default and validates user-supplied URLs", async () => {
    expect(DEFAULT_API_BASE_URL).not.toContain("curious1n");
    expect(normalizeBaseUrl(" https://example--api.modal.run/// ")).toBe(
      "https://example--api.modal.run",
    );
    expect(validateApiBaseUrl("")).toBeNull();
    expect(validateApiBaseUrl("https://my-workspace--elderly-medical-agent-api.modal.run")).toBeNull();
    expect(validateApiBaseUrl("http://localhost:8000")).toBeNull();
    expect(validateApiBaseUrl("not-a-url")).toBeTruthy();
    expect(validateApiBaseUrl("javascript:alert(1)")).toBeTruthy();

    await expect(fetchApiHealth("")).rejects.toThrow(/No Modal API endpoint/i);
  });
});
