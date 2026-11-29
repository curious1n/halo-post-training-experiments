import type { MedicationItem, StoredReminder } from "../types/medical";

/**
 * Common US geriatric brand -> generic normalization map so stop/hold orders
 * (e.g., "Hold Jardiance" vs. existing active "Empagliflozin", or "Lasix" vs. "Furosemide")
 * reconcile deterministically across documents.
 */
const BRAND_TO_GENERIC: Record<string, string> = {
  lasix: "furosemide",
  eliquis: "apixaban",
  xarelto: "rivaroxaban",
  jardiance: "empagliflozin",
  farxiga: "dapagliflozin",
  coumadin: "warfarin",
  jantoven: "warfarin",
  lipitor: "atorvastatin",
  crestor: "rosuvastatin",
  zocor: "simvastatin",
  glucophage: "metformin",
  norvasc: "amlodipine",
  plavix: "clopidogrel",
  synthroid: "levothyroxine",
  levoxyl: "levothyroxine",
  protonix: "pantoprazole",
  prilosec: "omeprazole",
  pepcid: "famotidine",
  zoloft: "sertraline",
  toprol: "metoprolol",
  lopressor: "metoprolol",
  coreg: "carvedilol",
  cardizem: "diltiazem",
  aricept: "donepezil",
  benadryl: "diphenhydramine",
  zestril: "lisinopril",
  prinivil: "lisinopril",
  cozaar: "losartan",
  diovan: "valsartan",
  zyloprim: "allopurinol",
  glucotrol: "glipizide",
  lantus: "insulin glargine",
  basaglar: "insulin glargine",
  humalog: "insulin lispro",
  novolog: "insulin aspart",
  lanoxin: "digoxin",
  tenormin: "atenolol",
  flomax: "tamsulosin",
  zofran: "ondansetron",
  tylenol: "acetaminophen",
  advil: "ibuprofen",
  motrin: "ibuprofen",
  aleve: "naproxen",
  spiriva: "tiotropium",
  albuterol: "albuterol",
  proair: "albuterol",
  ventolin: "albuterol",
};

/**
 * Dosage forms & release modifiers safe to strip in any position.
 */
const FORM_AND_RELEASE_TOKENS = new Set([
  "er",
  "xr",
  "sr",
  "cr",
  "dr",
  "xl",
  "cd",
  "la",
  "tablet",
  "tablets",
  "tab",
  "tabs",
  "capsule",
  "capsules",
  "cap",
  "caps",
  "oral",
  "solution",
  "suspension",
  "mg",
  "mcg",
  "meq",
  "units",
]);

/**
 * Salt/counter-ion tokens stripped ONLY when trailing (never when the primary first token
 * of an electrolyte/mineral such as "Potassium Chloride" or "Calcium Carbonate").
 */
const TRAILING_SALT_TOKENS = new Set([
  "hcl",
  "hydrochloride",
  "sodium",
  "potassium",
  "calcium",
  "succinate",
  "tartrate",
  "maleate",
  "fumarate",
  "besylate",
  "mesylate",
]);

/**
 * Shared class prefixes that must NEVER drive partial-match auto-reconciliation
 * (e.g. "insulin lispro" vs. "insulin glargine", or "vitamin d3" vs. "vitamin b12").
 */
const AMBIGUOUS_CLASS_PREFIXES = new Set([
  "insulin",
  "vitamin",
  "acetaminophen",
  "potassium",
  "calcium",
  "sodium",
  "magnesium",
  "iron",
]);

function normalizeSinglePhrase(raw: string): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .replace(/-/g, " ")
    .trim();

  if (!cleaned) return "";

  const tokens = cleaned
    .split(/\s+/)
    .filter((tok) => tok.length > 0 && !/^\d+(?:\.\d+)?$/.test(tok))
    .filter((tok) => !FORM_AND_RELEASE_TOKENS.has(tok));

  // Strip salt modifiers only when trailing (never stripping token[0])
  while (tokens.length > 1 && TRAILING_SALT_TOKENS.has(tokens[tokens.length - 1])) {
    tokens.pop();
  }

  if (tokens.length === 0) return cleaned;

  const full = tokens.join(" ");
  if (BRAND_TO_GENERIC[full]) {
    return BRAND_TO_GENERIC[full];
  }
  if (tokens.length === 1 && BRAND_TO_GENERIC[tokens[0]]) {
    return BRAND_TO_GENERIC[tokens[0]];
  }
  // If brand name + trailing form/modifier (e.g. "Lantus Solostar"), check first token
  // only when the first token is a known brand in BRAND_TO_GENERIC.
  if (BRAND_TO_GENERIC[tokens[0]]) {
    return BRAND_TO_GENERIC[tokens[0]];
  }
  return full;
}

/**
 * Normalize a medication name to a canonical drug identity key.
 */
export function normalizeDrugName(raw: string | null | undefined): string {
  if (!raw) return "";
  const withoutParens = raw.replace(/\([^)]*\)/g, " ").trim();
  return normalizeSinglePhrase(withoutParens || raw);
}

/**
 * Extract any parenthetical text (e.g. "Januvia (sitagliptin)" -> "sitagliptin")
 * as an additional comparable drug key.
 */
function extractParentheticalKeys(raw: string | null | undefined): string[] {
  if (!raw) return [];
  const matches = raw.matchAll(/\(([^)]+)\)/g);
  const out: string[] = [];
  for (const m of matches) {
    const norm = normalizeSinglePhrase(m[1]);
    if (norm) out.push(norm);
  }
  return out;
}

/**
 * Compute the canonical normalized reconciliation key for a MedicationItem,
 * preferring `generic_name` when present and falling back to normalized `name`.
 */
export function getMedicationNormalizedKey(med: {
  name: string;
  generic_name?: string | null;
  genericName?: string | null;
}): string {
  const generic = med.generic_name ?? med.genericName ?? null;
  const normGeneric = normalizeDrugName(generic);
  if (normGeneric) return normGeneric;
  return normalizeDrugName(med.name);
}

/**
 * Build all comparable keys for a medication (both brand-normalized, generic-normalized,
 * and any parenthetical generic names).
 */
export function getComparableKeys(med: {
  name: string;
  generic_name?: string | null;
  genericName?: string | null;
}): string[] {
  const keys = new Set<string>();
  const generic = med.generic_name ?? med.genericName ?? null;
  const k1 = normalizeDrugName(generic);
  const k2 = normalizeDrugName(med.name);
  if (k1) keys.add(k1);
  if (k2) keys.add(k2);
  for (const pk of extractParentheticalKeys(med.name)) {
    keys.add(pk);
  }
  for (const pk of extractParentheticalKeys(generic)) {
    keys.add(pk);
  }
  return Array.from(keys);
}

export interface ReconciliationCandidate {
  reminder: StoredReminder;
  matchReason: "exact_key" | "token_overlap" | "manual_candidate";
}

export interface ReconciliationResult {
  autoMatchedReminderId: string | null;
  matchConfidence: "exact" | "ambiguous" | "none";
  exactMatchCount: number;
  candidates: ReconciliationCandidate[];
}

/**
 * Deterministically match an incoming `mark_held` or `mark_discontinued` proposal
 * against existing reminders (`active`, and also `paused` when discontinuing).
 *
 * Clinical safety rule:
 * - ONLY a single unambiguous exact normalized-drug match sets `autoMatchedReminderId`.
 * - Partial token overlaps (e.g. shared prefixes) are NEVER auto-selected, preventing
 *   cross-drug errors such as stopping basal insulin when mealtime insulin is stopped.
 * - All eligible reminders are always returned in `candidates` for manual selection fallback.
 */
export function reconcileAgainstExistingReminders(
  med: Pick<MedicationItem, "name" | "generic_name" | "proposed_action">,
  reminders: StoredReminder[],
): ReconciliationResult {
  const eligibleStates =
    med.proposed_action === "mark_discontinued"
      ? new Set(["active", "paused"])
      : new Set(["active"]);

  const eligible = reminders.filter((r) => eligibleStates.has(r.state));
  const incomingKeys = getComparableKeys(med);

  const exactMatches: StoredReminder[] = [];
  const partialMatches: StoredReminder[] = [];
  const rest: StoredReminder[] = [];

  for (const reminder of eligible) {
    const existingKeys = new Set([
      reminder.normalizedKey,
      ...getComparableKeys(reminder),
    ]);
    const hasExact = incomingKeys.some((k) => existingKeys.has(k));
    if (hasExact) {
      exactMatches.push(reminder);
      continue;
    }

    const incomingFirstTokens = new Set(
      incomingKeys
        .map((k) => k.split(" ")[0])
        .filter((t) => t.length >= 4 && !AMBIGUOUS_CLASS_PREFIXES.has(t)),
    );
    const existingFirstTokens = Array.from(existingKeys)
      .map((k) => k.split(" ")[0])
      .filter((t) => t.length >= 4 && !AMBIGUOUS_CLASS_PREFIXES.has(t));

    if (existingFirstTokens.some((t) => incomingFirstTokens.has(t))) {
      partialMatches.push(reminder);
    } else {
      rest.push(reminder);
    }
  }

  const candidates: ReconciliationCandidate[] = [
    ...exactMatches.map((reminder) => ({
      reminder,
      matchReason: "exact_key" as const,
    })),
    ...partialMatches.map((reminder) => ({
      reminder,
      matchReason: "token_overlap" as const,
    })),
    ...rest.map((reminder) => ({
      reminder,
      matchReason: "manual_candidate" as const,
    })),
  ];

  if (exactMatches.length === 1) {
    return {
      autoMatchedReminderId: exactMatches[0].id,
      matchConfidence: "exact",
      exactMatchCount: 1,
      candidates,
    };
  }

  if (exactMatches.length > 1) {
    return {
      autoMatchedReminderId: null,
      matchConfidence: "ambiguous",
      exactMatchCount: exactMatches.length,
      candidates,
    };
  }

  return {
    autoMatchedReminderId: null,
    matchConfidence: "none",
    exactMatchCount: 0,
    candidates,
  };
}

/**
 * Detect whether a proposed `create_reminder` already matches an existing active
 * or paused reminder so the user is warned before creating duplicate schedules.
 */
export function findExistingReminderForDrug(
  med: Pick<MedicationItem, "name" | "generic_name">,
  reminders: StoredReminder[],
): StoredReminder | null {
  const incomingKeys = getComparableKeys(med);
  if (incomingKeys.length === 0) return null;

  for (const reminder of reminders) {
    if (reminder.state === "discontinued") continue;
    const existingKeys = new Set([
      reminder.normalizedKey,
      ...getComparableKeys(reminder),
    ]);
    if (incomingKeys.some((k) => existingKeys.has(k))) {
      return reminder;
    }
  }
  return null;
}
