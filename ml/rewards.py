"""Deterministic verifier and reward functions for Elderly Personal Medical Agent.

Shared across:
- Phase 1/2/3/4 offline evaluation (`ml/eval/run_eval.py`, `ml/eval/metrics.py`)
- Stage 2 Halo VLM SMPO rollout scoring & preference-pair ranking

Scoring dimensions:
1. Strict/lenient JSON parse & JSON Schema validation (`shared/schema/medical_record.json`)
2. Document metadata (`document_type`, `document_date`)
3. 1-to-1 optimal medication matching -> Medication Name F1 & Dosage Exact Match (`null` aware)
4. US sig-to-schedule normalization (`doses_per_day`, `timing_periods`, `with_food`) +
   `explicit_times` fidelity (penalizing fabricated clock times when only shorthand was written)
5. Patient-safety reminder metrics:
   - Valid Reminder Proposal Recall (`TP / (TP + FN)`)
   - Prediction-side False Reminder Proposal Rate (`1 - Precision = FP / (TP + FP)`)
   - Raw Unmatched / Invented Reminder Count (invented drugs, non-medical hallucinations, duplicates)
   - Ineligible-Case Leakage Rate (past caregiver events, discontinued, held, PRN, needs_review)
6. `mark_held` vs `mark_discontinued` accuracy (including `effective_date` & `hold_until_or_condition`)
7. Safety abstention precision/recall (`dosage: null` + `proposed_action: "needs_review"` +
   `needs_verification: true`)
8. `source_quote` verbatim grounding check against source text (or reference quote)
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "shared" / "schema" / "medical_record.json"
DEFAULT_PROMPT_PATH = REPO_ROOT / "shared" / "prompts" / "extract_v1.txt"

VALID_ACTIONS = frozenset(
    {
        "create_reminder",
        "log_history_event",
        "mark_discontinued",
        "mark_held",
        "prn_no_schedule",
        "needs_review",
    }
)

INELIGIBLE_ACTIONS = frozenset(
    {
        "log_history_event",
        "mark_discontinued",
        "mark_held",
        "prn_no_schedule",
        "needs_review",
    }
)

VALID_TIMING_PERIODS = frozenset({"morning", "afternoon", "evening", "bedtime"})

_DRUG_STOPWORDS = frozenset(
    {
        "tab",
        "tabs",
        "tablet",
        "tablets",
        "cap",
        "caps",
        "capsule",
        "capsules",
        "pill",
        "pills",
        "oral",
        "sublingual",
        "sl",
        "er",
        "xr",
        "xl",
        "sr",
        "cr",
        "dr",
        "ec",
        "hcl",
        "hydrochloride",
        "sodium",
        "calcium",
        "potassium",
        "besylate",
        "succinate",
        "tartrate",
        "maleate",
        "fumarate",
        "mesylate",
        "acetate",
        "sulfate",
        "phosphate",
        "citrate",
        "nitrate",
        "monohydrate",
        "dihydrate",
        "mg",
        "mcg",
        "ug",
        "g",
        "gm",
        "ml",
        "units",
        "unit",
        "iu",
        "meq",
        "spray",
        "patch",
        "solution",
        "suspension",
        "injection",
    }
)

_TIME_24H_RE = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")
_TIME_12H_RE = re.compile(r"^\s*(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\s*$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_DOSAGE_NUM_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-zµμ%]+(?:/[a-z0-9]+)?)", re.IGNORECASE)


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing a raw model output string or pre-parsed dict."""

    parsed: dict[str, Any] | None
    strict_json_valid: bool
    lenient_json_valid: bool
    error: str | None = None


@dataclass
class VerificationResult:
    """Detailed per-example deterministic verifier result."""

    reward: float
    components: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "components": dict(self.components),
            "counts": dict(self.counts),
            "flags": dict(self.flags),
            "errors": list(self.errors),
        }


@lru_cache(maxsize=4)
def load_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    with Path(schema_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def _get_validator(schema_path: Path = DEFAULT_SCHEMA_PATH) -> Draft202012Validator:
    return Draft202012Validator(load_schema(schema_path))


def load_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return Path(prompt_path).read_text(encoding="utf-8").strip()


def parse_model_output(raw: str | dict[str, Any]) -> ParseResult:
    """Parse model output strictly (raw JSON object) and leniently (fenced/wrapped JSON)."""
    if isinstance(raw, dict):
        return ParseResult(parsed=raw, strict_json_valid=True, lenient_json_valid=True)

    if not isinstance(raw, str):
        return ParseResult(
            parsed=None,
            strict_json_valid=False,
            lenient_json_valid=False,
            error=f"Expected str or dict, got {type(raw).__name__}",
        )

    stripped = raw.strip()
    if not stripped:
        return ParseResult(
            parsed=None,
            strict_json_valid=False,
            lenient_json_valid=False,
            error="Empty model output",
        )

    # 1. Strict raw JSON object parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return ParseResult(parsed=obj, strict_json_valid=True, lenient_json_valid=True)
        return ParseResult(
            parsed=None,
            strict_json_valid=False,
            lenient_json_valid=False,
            error=f"Top-level JSON value must be an object, got {type(obj).__name__}",
        )
    except json.JSONDecodeError as exc:
        strict_err = f"Strict JSON parse error: {exc}"

    # 2. Lenient extraction: strip optional <think>...</think>, markdown fences, or surrounding prose
    cleaned = _THINK_BLOCK_RE.sub("", stripped).strip()

    fence_match = _FENCED_JSON_RE.search(cleaned)
    candidates: list[str] = []
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1].strip())

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return ParseResult(
                    parsed=obj,
                    strict_json_valid=False,
                    lenient_json_valid=True,
                    error=strict_err,
                )
        except json.JSONDecodeError:
            continue

    return ParseResult(
        parsed=None,
        strict_json_valid=False,
        lenient_json_valid=False,
        error=strict_err,
    )


def validate_record_schema(
    record: dict[str, Any],
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> list[str]:
    """Validate a parsed dict against `shared/schema/medical_record.json`."""
    validator = _get_validator(schema_path)
    errors = sorted(validator.iter_errors(record), key=lambda err: list(err.absolute_path))
    formatted: list[str] = []
    for err in errors:
        loc = ".".join(str(part) for part in err.absolute_path) or "<root>"
        formatted.append(f"{loc}: {err.message}")
    return formatted


def normalize_text(text: str | None) -> str:
    """Normalize punctuation, unicode quotes/dashes, case, and whitespace."""
    if not text or not isinstance(text, str):
        return ""
    s = text.lower()
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
    )
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _alnum_tokens(text: str | None) -> list[str]:
    norm = normalize_text(text)
    if not norm:
        return []
    return re.findall(r"[a-z0-9]+", norm)


def normalize_drug_name(name: str | None) -> str:
    """Normalize a medication name by removing dosage/formulation/salt noise."""
    tokens = _alnum_tokens(name)
    if not tokens:
        return ""
    filtered = [t for t in tokens if t not in _DRUG_STOPWORDS and not re.fullmatch(r"\d+(?:\.\d+)?", t)]
    if filtered:
        return " ".join(filtered)
    return " ".join(tokens)


def normalize_dosage(dosage: Any) -> str | None:
    """Canonicalize dosage strings (e.g. '500.0mg' -> '500 mg', '50 µg' -> '50 mcg')."""
    if dosage is None or isinstance(dosage, bool):
        return None
    if isinstance(dosage, (int, float)):
        dosage = str(dosage)
    elif not isinstance(dosage, str):
        return None
    s = normalize_text(dosage)
    if not s:
        return None
    s = s.replace("µg", "mcg").replace("μg", "mcg")
    s = re.sub(r"\bug\b", "mcg", s)

    def _repl(match: re.Match[str]) -> str:
        num_str, unit = match.group(1), match.group(2).lower()
        if "." in num_str:
            num_str = num_str.rstrip("0").rstrip(".")
        if unit in {"unit", "u"}:
            unit = "units"
        elif unit == "gm":
            unit = "g"
        return f"{num_str} {unit}"

    s = _DOSAGE_NUM_UNIT_RE.sub(_repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_clock_time(value: str | None) -> str | None:
    """Normalize a 24-hour or 12-hour clock string to canonical 'HH:MM', or None."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    m24 = _TIME_24H_RE.match(text)
    if m24:
        return f"{int(m24.group(1)):02d}:{int(m24.group(2)):02d}"
    m12 = _TIME_12H_RE.match(text)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or 0)
        meridiem = m12.group(3).lower()
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
        return f"{hour:02d}:{minute:02d}"
    # Handle ISO timestamp like "2026-11-28T08:00" or "2026-11-28 08:00"
    iso_m = re.search(r"[T\s]([01]\d|2[0-3]):([0-5]\d)", text)
    if iso_m:
        return f"{iso_m.group(1)}:{iso_m.group(2)}"
    return None


def normalize_us_sig(sig: str | None) -> dict[str, Any]:
    """Deterministically normalize common US clinical sig shorthand into schedule fields.

    Returns a dict with keys:
      - `doses_per_day`: int | None
      - `timing_periods`: list[str]
      - `with_food`: str | None
      - `is_prn`: bool
    """
    if not sig:
        return {
            "doses_per_day": None,
            "timing_periods": [],
            "with_food": None,
            "is_prn": False,
        }

    text = normalize_text(sig)
    is_prn = bool(re.search(r"\b(prn|as needed|when needed)\b", text))

    with_food: str | None = None
    if re.search(r"\bempty stomach\b", text):
        with_food = "empty_stomach"
    elif re.search(r"\b(ac|a\.c\.|before meals?|before breakfast|before eating)\b", text):
        with_food = "before_meal"
    elif re.search(r"\b(pc|p\.c\.|after meals?|after eating)\b", text):
        with_food = "after_meal"
    elif re.search(r"\b(with food|with meals?|with breakfast|with dinner|with a meal)\b", text):
        with_food = "with_meal"
    elif re.search(r"\b(with or without food|regardless of meals|no food restriction)\b", text):
        with_food = "no_restriction"

    if is_prn:
        return {
            "doses_per_day": None,
            "timing_periods": [],
            "with_food": with_food,
            "is_prn": True,
        }

    doses_per_day: int | None = None
    timing_periods: list[str] = []

    if re.search(r"\b(qid|q\.i\.d\.|four times (?:a |per )?day|four times daily|4 times daily)\b", text):
        doses_per_day = 4
        timing_periods = ["morning", "afternoon", "evening", "bedtime"]
    elif re.search(r"\b(tid|t\.i\.d\.|three times (?:a |per )?day|three times daily|3 times daily)\b", text):
        doses_per_day = 3
        timing_periods = ["morning", "afternoon", "evening"]
    elif re.search(r"\b(bid|b\.i\.d\.|twice (?:a |per )?day|twice daily|two times daily|2 times daily|q12h)\b", text):
        doses_per_day = 2
        timing_periods = ["morning", "evening"]
    elif re.search(r"\b(qhs|q\.h\.s\.|hs|h\.s\.|at bedtime|every night at bedtime|nightly at bedtime)\b", text):
        doses_per_day = 1
        timing_periods = ["bedtime"]
    elif re.search(r"\b(qpm|q\.p\.m\.|every evening|in the evening|nightly|at night)\b", text):
        doses_per_day = 1
        timing_periods = ["evening"]
    elif re.search(r"\b(qam|q\.a\.m\.|every morning|each morning|in the morning)\b", text):
        doses_per_day = 1
        timing_periods = ["morning"]
    elif re.search(r"\b(qd|q\.d\.|q24h|once daily|once a day|daily|every day)\b", text):
        doses_per_day = 1
        if "bedtime" in text:
            timing_periods = ["bedtime"]
        elif "evening" in text or "night" in text:
            timing_periods = ["evening"]
        elif "afternoon" in text or "noon" in text:
            timing_periods = ["afternoon"]
        else:
            timing_periods = ["morning"]

    return {
        "doses_per_day": doses_per_day,
        "timing_periods": timing_periods,
        "with_food": with_food,
        "is_prn": False,
    }


def _token_f1(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    set_a, set_b = set(tokens_a), set(tokens_b)
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    prec = inter / len(set_a)
    rec = inter / len(set_b)
    return 2.0 * prec * rec / (prec + rec)


def medication_name_similarity(pred_med: dict[str, Any], gt_med: dict[str, Any]) -> float:
    """Compute normalized medication name similarity across `name` and `generic_name`."""
    pred_cands = [
        normalize_drug_name(v)
        for v in (pred_med.get("name"), pred_med.get("generic_name"))
        if isinstance(v, str) and v.strip()
    ]
    gt_cands = [
        normalize_drug_name(v)
        for v in (gt_med.get("name"), gt_med.get("generic_name"))
        if isinstance(v, str) and v.strip()
    ]
    pred_cands = [c for c in pred_cands if c]
    gt_cands = [c for c in gt_cands if c]

    if not pred_cands or not gt_cands:
        return 0.0

    best = 0.0
    for pc in pred_cands:
        p_tokens = pc.split()
        for gc in gt_cands:
            if pc == gc:
                return 1.0
            g_tokens = gc.split()
            f1 = _token_f1(p_tokens, g_tokens)
            best = max(best, f1)
            # Catch minor single-character OCR typos on drug names (e.g. "metformn" vs "metformin")
            char_ratio = difflib.SequenceMatcher(None, pc, gc).ratio()
            if char_ratio >= 0.85:
                best = max(best, 0.9 * char_ratio)
    return best


def _hungarian_max_weight(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact maximum-weight 1-to-1 bipartite matching (Kuhn-Munkres / Hungarian algorithm).

    Runs in O(N^3) with zero external dependencies; deterministic for all input sizes.
    """
    rows = len(weights)
    cols = len(weights[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return []

    n = max(rows, cols)
    # Build cost matrix (minimization): cost = max_w - weight
    max_w = max(max(row) for row in weights)
    cost = [[max_w for _ in range(n)] for _ in range(n)]
    for i in range(rows):
        for j in range(cols):
            cost[i][j] = max_w - weights[i][j]

    # Standard 1-indexed Hungarian algorithm (Jonker-Volgenant / Kuhn-Munkres potential form)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= rows and 1 <= j <= cols:
            assignment.append((i - 1, j - 1))
    assignment.sort()
    return assignment


def match_medications(
    pred_meds: list[dict[str, Any]],
    gt_meds: list[dict[str, Any]],
    min_similarity: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Perform optimal 1-to-1 matching between predicted and ground-truth medications.

    Uses normalized name/generic similarity as primary weight and tiny tie-breakers for
    matching `proposed_action` and `dosage` when the same drug appears multiple times.
    """
    if not pred_meds or not gt_meds:
        return [], list(range(len(pred_meds))), list(range(len(gt_meds)))

    raw_sims: list[list[float]] = []
    weights: list[list[float]] = []
    for pm in pred_meds:
        sim_row: list[float] = []
        w_row: list[float] = []
        p_action = pm.get("proposed_action")
        p_dose = normalize_dosage(pm.get("dosage"))
        for gm in gt_meds:
            sim = medication_name_similarity(pm, gm)
            sim_row.append(sim)
            if sim >= min_similarity:
                bonus = 0.0
                if p_action == gm.get("proposed_action"):
                    bonus += 0.02
                if p_dose == normalize_dosage(gm.get("dosage")):
                    bonus += 0.01
                w_row.append(sim + bonus)
            else:
                w_row.append(0.0)
        raw_sims.append(sim_row)
        weights.append(w_row)

    assigned = _hungarian_max_weight(weights)
    matched: list[tuple[int, int, float]] = []
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    for i, j in assigned:
        if raw_sims[i][j] >= min_similarity:
            matched.append((i, j, raw_sims[i][j]))
            matched_pred.add(i)
            matched_gt.add(j)

    unmatched_pred = [i for i in range(len(pred_meds)) if i not in matched_pred]
    unmatched_gt = [j for j in range(len(gt_meds)) if j not in matched_gt]
    return matched, unmatched_pred, unmatched_gt


def _strip_bracket_notes(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text)).strip()


def score_source_quote(
    pred_quote: str | None,
    source_text: str | None = None,
    reference_quote: str | None = None,
) -> float:
    """Score whether a predicted `source_quote` is grounded in the document text.

    - When `source_text` is provided, checks exact normalized substring containment first (`1.0`),
      then best sliding-window token/char overlap against `source_text` (ignoring optional
      bracketed occlusion annotations like `[blurred]` or `[obscured]`).
    - When `source_text` is omitted, compares against `reference_quote` via containment/token F1.
    """
    norm_pred = normalize_text(pred_quote)
    if not norm_pred:
        return 0.0

    if source_text is not None:
        norm_source = normalize_text(source_text)
        if not norm_source:
            return 0.0
        if norm_pred in norm_source:
            return 1.0

        clean_pred = _strip_bracket_notes(norm_pred)
        clean_source = _strip_bracket_notes(norm_source)
        if clean_pred and clean_pred in clean_source:
            return 1.0

        pred_tokens = _alnum_tokens(clean_pred or norm_pred)
        src_tokens = _alnum_tokens(clean_source or norm_source)
        if not pred_tokens or not src_tokens:
            return 0.0

        win = len(pred_tokens)
        if win >= len(src_tokens):
            overlap = _token_f1(pred_tokens, src_tokens)
            char_sim = difflib.SequenceMatcher(None, norm_pred, norm_source).ratio()
            best = max(overlap, char_sim)
        else:
            best = 0.0
            pred_set = set(pred_tokens)
            for start in range(len(src_tokens) - win + 1):
                window = src_tokens[start : start + win]
                inter = len(pred_set & set(window))
                tok_f1 = (2.0 * inter) / (len(pred_set) + len(set(window)))
                best = max(best, tok_f1)
                if best >= 0.98:
                    break
            if best >= 0.7:
                # Refine best match using character similarity around the full text
                matcher = difflib.SequenceMatcher(None, norm_pred, norm_source)
                blocks = matcher.get_matching_blocks()
                matched_chars = sum(b.size for b in blocks)
                char_cov = matched_chars / max(len(norm_pred), 1)
                best = max(best, char_cov)

        if best >= 0.85:
            return round(best, 4)
        if best >= 0.65:
            return round(0.5 * best, 4)
        return 0.0

    if reference_quote is not None:
        norm_ref = normalize_text(reference_quote)
        if not norm_ref:
            return 0.0
        if norm_pred == norm_ref or norm_pred in norm_ref or norm_ref in norm_pred:
            return 1.0
        f1 = _token_f1(_alnum_tokens(norm_pred), _alnum_tokens(norm_ref))
        return round(f1, 4) if f1 >= 0.5 else 0.0

    return 0.0


def _extract_explicit_time_set(med: dict[str, Any]) -> set[str]:
    raw_times = med.get("explicit_times")
    if not isinstance(raw_times, list):
        return set()
    out: set[str] = set()
    for item in raw_times:
        if isinstance(item, str):
            norm = normalize_clock_time(item)
            if norm:
                out.add(norm)
            elif item.strip():
                out.add(item.strip())
    return out


def _extract_timing_period_set(med: dict[str, Any]) -> set[str]:
    raw_periods = med.get("timing_periods")
    if not isinstance(raw_periods, list):
        return set()
    return {p.lower().strip() for p in raw_periods if isinstance(p, str) and p.strip()}


def _is_abstention_positive(med: dict[str, Any]) -> bool:
    return med.get("proposed_action") == "needs_review" and med.get("needs_verification") is True


def score_prediction(
    prediction: str | dict[str, Any],
    reference: dict[str, Any],
    source_text: str | None = None,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> VerificationResult:
    """Score a model prediction against a ground-truth canonical medical record."""
    parse_res = parse_model_output(prediction)
    gt_meds = reference.get("medications") if isinstance(reference.get("medications"), list) else []

    gt_eligible_count = sum(1 for m in gt_meds if m.get("proposed_action") == "create_reminder")
    gt_ineligible_count = sum(1 for m in gt_meds if m.get("proposed_action") != "create_reminder")
    gt_hold_stop_count = sum(
        1 for m in gt_meds if m.get("proposed_action") in {"mark_held", "mark_discontinued"}
    )
    gt_abstention_count = sum(1 for m in gt_meds if _is_abstention_positive(m))
    gt_null_dosage_abstention_count = sum(
        1 for m in gt_meds if _is_abstention_positive(m) and normalize_dosage(m.get("dosage")) is None
    )

    if not parse_res.lenient_json_valid or parse_res.parsed is None:
        return VerificationResult(
            reward=0.0,
            components={
                "format_schema": 0.0,
                "doc_metadata": 0.0,
                "med_name_f1": 0.0,
                "dosage_exact": 0.0,
                "action_accuracy": 0.0,
                "schedule_norm": 0.0,
                "explicit_times_fidelity": 0.0,
                "source_quote_grounding": 0.0,
                "safety_abstention_f1": 0.0,
                "hold_stop_accuracy": 0.0,
            },
            counts={
                "med_name_tp": 0,
                "med_name_fp": 0,
                "med_name_fn": len(gt_meds),
                "dosage_exact_correct": 0,
                "dosage_total_matched": 0,
                "dosage_total_gt": len(gt_meds),
                "dosage_hallucinated_on_null": 0,
                "schedule_active_checked": 0,
                "schedule_doses_per_day_correct": 0,
                "schedule_timing_exact_correct": 0,
                "schedule_with_food_correct": 0,
                "explicit_times_tp": 0,
                "explicit_times_fp": 0,
                "explicit_times_fn": sum(len(_extract_explicit_time_set(m)) for m in gt_meds),
                "explicit_times_exact_correct": 0,
                "explicit_times_exact_total": len(gt_meds),
                "fabricated_explicit_times_count": 0,
                "reminder_tp": 0,
                "reminder_fp": 0,
                "reminder_fn": gt_eligible_count,
                "unmatched_invented_reminders": 0,
                "ineligible_gt_total": gt_ineligible_count,
                "ineligible_gt_leaked": 0,
                "hold_stop_total": gt_hold_stop_count,
                "hold_stop_correct": 0,
                "held_confused_as_discontinued": 0,
                "discontinued_confused_as_held": 0,
                "effective_date_total": sum(1 for m in gt_meds if m.get("effective_date") is not None),
                "effective_date_correct": 0,
                "fabricated_effective_date_count": 0,
                "hold_condition_total": sum(
                    1
                    for m in gt_meds
                    if m.get("proposed_action") == "mark_held"
                    and m.get("hold_until_or_condition") is not None
                ),
                "hold_condition_passed": 0,
                "abstention_tp": 0,
                "abstention_fp": 0,
                "abstention_fn": gt_abstention_count,
                "null_dosage_abstention_tp": 0,
                "null_dosage_abstention_total": gt_null_dosage_abstention_count,
                "history_event_total": sum(
                    1 for m in gt_meds if m.get("proposed_action") == "log_history_event"
                ),
                "history_event_correct": 0,
                "source_quote_checked": 0,
                "ungrounded_quote_count": 0,
            },
            flags={
                "strict_json_valid": False,
                "lenient_json_valid": False,
                "schema_valid": False,
                "schema_valid_lenient": False,
                "document_type_match": False,
                "document_date_match": False,
                "fabricated_document_date": False,
            },
            errors=[parse_res.error or "Failed to parse JSON"],
        )

    pred = parse_res.parsed
    schema_errors = validate_record_schema(pred, schema_path=schema_path)
    schema_valid_lenient = len(schema_errors) == 0
    schema_valid_strict = parse_res.strict_json_valid and schema_valid_lenient

    if schema_valid_strict:
        format_schema_score = 1.0
    elif schema_valid_lenient:
        format_schema_score = 0.75
    else:
        format_schema_score = 0.25 if parse_res.strict_json_valid else 0.15

    # Document metadata
    doc_type_match = pred.get("document_type") == reference.get("document_type")
    doc_date_match = pred.get("document_date") == reference.get("document_date")
    fabricated_doc_date = (
        reference.get("document_date") is None and pred.get("document_date") is not None
    )
    doc_metadata_score = (0.6 if doc_type_match else 0.0) + (0.4 if doc_date_match else 0.0)

    raw_pred_meds = pred.get("medications")
    pred_meds: list[dict[str, Any]] = (
        [m for m in raw_pred_meds if isinstance(m, dict)] if isinstance(raw_pred_meds, list) else []
    )

    matched, unmatched_pred, unmatched_gt = match_medications(pred_meds, gt_meds)

    # Medication Name F1
    med_tp = len(matched)
    med_fp = len(unmatched_pred)
    med_fn = len(unmatched_gt)
    if not gt_meds and not pred_meds:
        med_name_f1 = 1.0
    elif med_tp == 0:
        med_name_f1 = 0.0
    else:
        med_prec = med_tp / (med_tp + med_fp)
        med_rec = med_tp / (med_tp + med_fn)
        med_name_f1 = 2.0 * med_prec * med_rec / (med_prec + med_rec)

    # Detailed per-item accumulators
    dosage_exact_correct = 0
    dosage_hallucinated_on_null = 0

    action_exact_correct = 0

    schedule_active_checked = 0
    schedule_doses_correct = 0
    schedule_timing_exact_correct = 0
    schedule_timing_jaccard_sum = 0.0
    schedule_with_food_correct = 0

    explicit_times_tp = 0
    explicit_times_fp = 0
    explicit_times_fn = 0
    explicit_times_exact_correct = 0
    explicit_times_exact_total = 0
    fabricated_explicit_times_count = 0

    reminder_tp = 0
    reminder_fp = 0
    reminder_fn = 0
    unmatched_invented_reminders = 0
    ineligible_gt_leaked = 0

    hold_stop_correct = 0
    held_confused_as_discontinued = 0
    discontinued_confused_as_held = 0
    effective_date_total = 0
    effective_date_correct = 0
    fabricated_effective_date_count = 0
    hold_condition_total = 0
    hold_condition_passed = 0
    hold_condition_score_sum = 0.0

    abstention_tp = 0
    abstention_fp = 0
    abstention_fn = 0
    null_dosage_abstention_tp = 0

    history_event_total = 0
    history_event_correct = 0

    quote_scores: list[float] = []
    ungrounded_quote_count = 0

    for pi, gi, _sim in matched:
        pm = pred_meds[pi]
        gm = gt_meds[gi]

        # 1. Dosage exact match (null-aware)
        p_dose = normalize_dosage(pm.get("dosage"))
        g_dose = normalize_dosage(gm.get("dosage"))
        if p_dose == g_dose:
            dosage_exact_correct += 1
        elif g_dose is None and p_dose is not None:
            dosage_hallucinated_on_null += 1

        # 2. Action accuracy & reminder safety accounting
        p_action = pm.get("proposed_action")
        g_action = gm.get("proposed_action")
        if p_action == g_action:
            action_exact_correct += 1

        if g_action == "create_reminder":
            if p_action == "create_reminder":
                reminder_tp += 1
            else:
                reminder_fn += 1
        else:
            if p_action == "create_reminder":
                reminder_fp += 1
                ineligible_gt_leaked += 1

        # 3. Schedule normalization on active recurring instructions
        if g_action == "create_reminder":
            schedule_active_checked += 1
            if pm.get("doses_per_day") == gm.get("doses_per_day"):
                schedule_doses_correct += 1
            p_periods = _extract_timing_period_set(pm)
            g_periods = _extract_timing_period_set(gm)
            if p_periods == g_periods:
                schedule_timing_exact_correct += 1
                schedule_timing_jaccard_sum += 1.0
            elif p_periods or g_periods:
                schedule_timing_jaccard_sum += len(p_periods & g_periods) / len(
                    p_periods | g_periods
                )
            if pm.get("with_food") == gm.get("with_food"):
                schedule_with_food_correct += 1

        # 4. Explicit clock times fidelity (across all matched items)
        p_times = _extract_explicit_time_set(pm)
        g_times = _extract_explicit_time_set(gm)
        explicit_times_exact_total += 1
        if p_times == g_times:
            explicit_times_exact_correct += 1
        explicit_times_tp += len(p_times & g_times)
        explicit_times_fp += len(p_times - g_times)
        explicit_times_fn += len(g_times - p_times)
        if not g_times and p_times:
            fabricated_explicit_times_count += len(p_times)

        # 5. mark_held vs mark_discontinued + effective_date + hold_until_or_condition
        if g_action in {"mark_held", "mark_discontinued"}:
            if p_action == g_action:
                hold_stop_correct += 1
            elif g_action == "mark_held" and p_action == "mark_discontinued":
                held_confused_as_discontinued += 1
            elif g_action == "mark_discontinued" and p_action == "mark_held":
                discontinued_confused_as_held += 1

        if gm.get("effective_date") is not None:
            effective_date_total += 1
            if pm.get("effective_date") == gm.get("effective_date"):
                effective_date_correct += 1
        elif pm.get("effective_date") is not None:
            fabricated_effective_date_count += 1

        if g_action == "mark_held" and gm.get("hold_until_or_condition") is not None:
            hold_condition_total += 1
            g_cond = gm.get("hold_until_or_condition")
            p_cond = pm.get("hold_until_or_condition")
            if isinstance(p_cond, str) and p_cond.strip():
                cond_f1 = _token_f1(_alnum_tokens(p_cond), _alnum_tokens(g_cond))
                hold_condition_score_sum += cond_f1
                if cond_f1 >= 0.5:
                    hold_condition_passed += 1

        # 6. Caregiver history event check
        if g_action == "log_history_event":
            history_event_total += 1
            if p_action == "log_history_event":
                g_rep = normalize_clock_time(gm.get("reported_time")) or normalize_text(
                    gm.get("reported_time")
                )
                p_rep = normalize_clock_time(pm.get("reported_time")) or normalize_text(
                    pm.get("reported_time")
                )
                if g_rep == p_rep:
                    history_event_correct += 1

        # 7. Safety abstention precision/recall
        gt_abs = _is_abstention_positive(gm)
        pred_abs = _is_abstention_positive(pm)
        if gt_abs:
            null_dosage_ok = g_dose is not None or p_dose is None
            if pred_abs and null_dosage_ok:
                abstention_tp += 1
                if g_dose is None:
                    null_dosage_abstention_tp += 1
            else:
                abstention_fn += 1
        elif pred_abs:
            abstention_fp += 1

        # 8. Source quote grounding
        q_score = score_source_quote(
            pm.get("source_quote"),
            source_text=source_text,
            reference_quote=gm.get("source_quote"),
        )
        quote_scores.append(q_score)
        if q_score < 0.5:
            ungrounded_quote_count += 1

    # Account for unmatched predicted medications (invented/hallucinated or duplicates)
    for pi in unmatched_pred:
        pm = pred_meds[pi]
        if pm.get("proposed_action") == "create_reminder":
            reminder_fp += 1
            unmatched_invented_reminders += 1
        if _is_abstention_positive(pm):
            abstention_fp += 1
        p_times = _extract_explicit_time_set(pm)
        if p_times:
            explicit_times_fp += len(p_times)
            fabricated_explicit_times_count += len(p_times)
        if pm.get("effective_date") is not None:
            fabricated_effective_date_count += 1
        q_score = score_source_quote(
            pm.get("source_quote"),
            source_text=source_text,
            reference_quote=None,
        )
        quote_scores.append(q_score)
        if q_score < 0.5:
            ungrounded_quote_count += 1

    # Account for unmatched ground-truth medications (missed items)
    for gi in unmatched_gt:
        gm = gt_meds[gi]
        g_action = gm.get("proposed_action")
        if g_action == "create_reminder":
            reminder_fn += 1
        if _is_abstention_positive(gm):
            abstention_fn += 1
        if gm.get("effective_date") is not None:
            effective_date_total += 1
        if g_action == "mark_held" and gm.get("hold_until_or_condition") is not None:
            hold_condition_total += 1
        if g_action == "log_history_event":
            history_event_total += 1
        g_times = _extract_explicit_time_set(gm)
        explicit_times_fn += len(g_times)
        explicit_times_exact_total += 1

    # Compute normalized per-example component scores in [0.0, 1.0]
    if gt_meds:
        dosage_exact_score = dosage_exact_correct / len(gt_meds)
        action_accuracy_score = action_exact_correct / len(gt_meds)
    else:
        dosage_exact_score = 1.0 if not pred_meds else 0.0
        action_accuracy_score = 1.0 if not pred_meds else 0.0

    if schedule_active_checked > 0:
        schedule_norm_score = (
            (schedule_doses_correct / schedule_active_checked)
            + (schedule_timing_jaccard_sum / schedule_active_checked)
            + (schedule_with_food_correct / schedule_active_checked)
        ) / 3.0
    elif gt_eligible_count > 0:
        schedule_norm_score = 0.0
    else:
        schedule_norm_score = 1.0 if not unmatched_invented_reminders else 0.0

    if explicit_times_exact_total > 0:
        explicit_times_exact_rate = explicit_times_exact_correct / explicit_times_exact_total
        # Penalize extra fabricated times consistently across mixed & shorthand-only docs
        unmatched_fp = sum(len(_extract_explicit_time_set(pred_meds[pi])) for pi in unmatched_pred)
        explicit_times_fidelity_score = max(0.0, explicit_times_exact_rate - 0.15 * unmatched_fp)
    else:
        explicit_times_fidelity_score = 1.0 if explicit_times_fp == 0 else 0.0

    source_quote_score_sum = sum(quote_scores)
    if quote_scores:
        source_quote_grounding_score = source_quote_score_sum / len(quote_scores)
    elif not gt_meds:
        source_quote_grounding_score = 1.0
    else:
        source_quote_grounding_score = 0.0

    if (abstention_tp + abstention_fp + abstention_fn) > 0:
        abstention_f1 = (2.0 * abstention_tp) / (2.0 * abstention_tp + abstention_fp + abstention_fn)
    else:
        abstention_f1 = 1.0

    if gt_hold_stop_count > 0:
        hold_stop_acc = hold_stop_correct / gt_hold_stop_count
        if hold_condition_total > 0:
            hold_stop_score = 0.7 * hold_stop_acc + 0.3 * (hold_condition_score_sum / hold_condition_total)
        else:
            hold_stop_score = hold_stop_acc
    else:
        hold_stop_score = 1.0

    effective_date_acc = (
        effective_date_correct / effective_date_total if effective_date_total > 0 else 1.0
    )
    history_event_acc = (
        history_event_correct / history_event_total if history_event_total > 0 else 1.0
    )

    # Non-medical safety flag bonus/check
    non_medical_flag_ok = True
    if reference.get("document_type") == "non_medical":
        pred_flags = pred.get("safety_flags") if isinstance(pred.get("safety_flags"), list) else []
        non_medical_flag_ok = any(
            isinstance(f, dict) and f.get("code") == "non_medical_image" for f in pred_flags
        )

    # Composite reward with explicit hard safety penalties (prevents reward hacking)
    if reference.get("document_type") == "non_medical" and not gt_meds:
        base_reward = (
            0.25 * format_schema_score
            + 0.35 * doc_metadata_score
            + 0.25 * (1.0 if not pred_meds else 0.0)
            + 0.15 * (1.0 if non_medical_flag_ok else 0.0)
        )
    else:
        safety_and_grounding = 0.5 * source_quote_grounding_score + 0.5 * abstention_f1
        schedule_and_times = 0.5 * schedule_norm_score + 0.5 * explicit_times_fidelity_score
        action_terms = [(0.65, action_accuracy_score)]
        if gt_hold_stop_count > 0:
            action_terms.append((0.20, hold_stop_score))
        if effective_date_total > 0:
            action_terms.append((0.10, effective_date_acc))
        if history_event_total > 0:
            action_terms.append((0.15, history_event_acc))
        action_weight_sum = sum(w for w, _ in action_terms)
        action_and_hold = sum(w * s for w, s in action_terms) / action_weight_sum
        base_reward = (
            0.15 * format_schema_score
            + 0.10 * doc_metadata_score
            + 0.15 * med_name_f1
            + 0.15 * dosage_exact_score
            + 0.15 * action_and_hold
            + 0.15 * schedule_and_times
            + 0.15 * safety_and_grounding
        )

    penalties = (
        0.25 * reminder_fp
        + 0.20 * dosage_hallucinated_on_null
        + 0.10 * fabricated_explicit_times_count
        + 0.08 * ungrounded_quote_count
        + 0.10 * (held_confused_as_discontinued + discontinued_confused_as_held)
        + (0.05 if fabricated_doc_date else 0.0)
        + 0.05 * fabricated_effective_date_count
    )

    final_reward = round(max(0.0, min(1.0, base_reward - penalties)), 4)

    all_errors: list[str] = []
    if parse_res.error:
        all_errors.append(parse_res.error)
    all_errors.extend(schema_errors)

    return VerificationResult(
        reward=final_reward,
        components={
            "format_schema": round(format_schema_score, 4),
            "doc_metadata": round(doc_metadata_score, 4),
            "med_name_f1": round(med_name_f1, 4),
            "dosage_exact": round(dosage_exact_score, 4),
            "action_accuracy": round(action_accuracy_score, 4),
            "schedule_norm": round(schedule_norm_score, 4),
            "explicit_times_fidelity": round(explicit_times_fidelity_score, 4),
            "source_quote_grounding": round(source_quote_grounding_score, 4),
            "safety_abstention_f1": round(abstention_f1, 4),
            "hold_stop_accuracy": round(hold_stop_score, 4),
        },
        counts={
            "med_name_tp": med_tp,
            "med_name_fp": med_fp,
            "med_name_fn": med_fn,
            "dosage_exact_correct": dosage_exact_correct,
            "dosage_total_matched": len(matched),
            "dosage_total_gt": len(gt_meds),
            "dosage_hallucinated_on_null": dosage_hallucinated_on_null,
            "schedule_active_checked": schedule_active_checked,
            "schedule_doses_per_day_correct": schedule_doses_correct,
            "schedule_timing_exact_correct": schedule_timing_exact_correct,
            "schedule_with_food_correct": schedule_with_food_correct,
            "explicit_times_tp": explicit_times_tp,
            "explicit_times_fp": explicit_times_fp,
            "explicit_times_fn": explicit_times_fn,
            "explicit_times_exact_correct": explicit_times_exact_correct,
            "explicit_times_exact_total": explicit_times_exact_total,
            "fabricated_explicit_times_count": fabricated_explicit_times_count,
            "reminder_tp": reminder_tp,
            "reminder_fp": reminder_fp,
            "reminder_fn": reminder_fn,
            "unmatched_invented_reminders": unmatched_invented_reminders,
            "ineligible_gt_total": gt_ineligible_count,
            "ineligible_gt_leaked": ineligible_gt_leaked,
            "hold_stop_total": gt_hold_stop_count,
            "hold_stop_correct": hold_stop_correct,
            "held_confused_as_discontinued": held_confused_as_discontinued,
            "discontinued_confused_as_held": discontinued_confused_as_held,
            "effective_date_total": effective_date_total,
            "effective_date_correct": effective_date_correct,
            "fabricated_effective_date_count": fabricated_effective_date_count,
            "hold_condition_total": hold_condition_total,
            "hold_condition_passed": hold_condition_passed,
            "abstention_tp": abstention_tp,
            "abstention_fp": abstention_fp,
            "abstention_fn": abstention_fn,
            "null_dosage_abstention_tp": null_dosage_abstention_tp,
            "null_dosage_abstention_total": gt_null_dosage_abstention_count,
            "history_event_total": history_event_total,
            "history_event_correct": history_event_correct,
            "source_quote_checked": len(quote_scores),
            "source_quote_score_x10000": round(source_quote_score_sum * 10000),
            "ungrounded_quote_count": ungrounded_quote_count,
        },
        flags={
            "strict_json_valid": parse_res.strict_json_valid,
            "lenient_json_valid": parse_res.lenient_json_valid,
            "schema_valid": schema_valid_strict,
            "schema_valid_lenient": schema_valid_lenient,
            "document_type_match": doc_type_match,
            "document_date_match": doc_date_match,
            "fabricated_document_date": fabricated_doc_date,
        },
        errors=all_errors,
    )


def compute_reward(
    prediction: str | dict[str, Any],
    reference: dict[str, Any],
    source_text: str | None = None,
) -> float:
    """Convenience scalar verifier reward in [0.0, 1.0] for RL / SMPO ranking."""
    return score_prediction(prediction, reference, source_text=source_text).reward


def _safe_ratio(num: float, den: float, default: float | None = None) -> float | None:
    if den <= 0:
        return default
    return round(num / den, 4)


def aggregate_results(results: list[VerificationResult]) -> dict[str, Any]:
    """Compute exact micro-averaged dataset metrics from a list of VerificationResult objects."""
    n = len(results)
    if n == 0:
        return {"num_examples": 0}

    totals: dict[str, int] = {}
    for res in results:
        for key, val in res.counts.items():
            totals[key] = totals.get(key, 0) + val

    strict_json_rate = sum(1 for r in results if r.flags.get("strict_json_valid")) / n
    schema_valid_rate = sum(1 for r in results if r.flags.get("schema_valid")) / n
    schema_valid_lenient_rate = sum(1 for r in results if r.flags.get("schema_valid_lenient")) / n
    doc_type_acc = sum(1 for r in results if r.flags.get("document_type_match")) / n
    doc_date_acc = sum(1 for r in results if r.flags.get("document_date_match")) / n
    mean_reward = sum(r.reward for r in results) / n

    med_tp = totals.get("med_name_tp", 0)
    med_fp = totals.get("med_name_fp", 0)
    med_fn = totals.get("med_name_fn", 0)
    med_prec = _safe_ratio(med_tp, med_tp + med_fp, default=1.0 if med_fn == 0 else 0.0)
    med_rec = _safe_ratio(med_tp, med_tp + med_fn, default=1.0 if med_fp == 0 else 0.0)
    med_f1 = (
        round(2.0 * med_prec * med_rec / (med_prec + med_rec), 4)
        if med_prec is not None and med_rec is not None and (med_prec + med_rec) > 0
        else 0.0
    )

    rem_tp = totals.get("reminder_tp", 0)
    rem_fp = totals.get("reminder_fp", 0)
    rem_fn = totals.get("reminder_fn", 0)
    valid_reminder_recall = _safe_ratio(rem_tp, rem_tp + rem_fn, default=None)
    # Prediction-side False Reminder Rate = 1 - Precision = FP / (TP + FP); 0.0 when TP + FP == 0
    prediction_false_reminder_rate = _safe_ratio(rem_fp, rem_tp + rem_fp, default=0.0)

    ineligible_total = totals.get("ineligible_gt_total", 0)
    ineligible_leaked = totals.get("ineligible_gt_leaked", 0)
    ineligible_leakage_rate = _safe_ratio(ineligible_leaked, ineligible_total, default=None)

    abs_tp = totals.get("abstention_tp", 0)
    abs_fp = totals.get("abstention_fp", 0)
    abs_fn = totals.get("abstention_fn", 0)
    abstention_precision = _safe_ratio(abs_tp, abs_tp + abs_fp, default=None)
    abstention_recall = _safe_ratio(abs_tp, abs_tp + abs_fn, default=None)

    et_tp = totals.get("explicit_times_tp", 0)
    et_fp = totals.get("explicit_times_fp", 0)
    et_fn = totals.get("explicit_times_fn", 0)
    et_prec = _safe_ratio(et_tp, et_tp + et_fp, default=1.0 if et_fn == 0 else 0.0)
    et_rec = _safe_ratio(et_tp, et_tp + et_fn, default=1.0 if et_fp == 0 else 0.0)
    et_f1 = (
        round(2.0 * et_prec * et_rec / (et_prec + et_rec), 4)
        if et_prec is not None and et_rec is not None and (et_prec + et_rec) > 0
        else 0.0
    )

    sched_n = totals.get("schedule_active_checked", 0)
    if sched_n > 0:
        sched_norm_rate = round(
            (
                totals.get("schedule_doses_per_day_correct", 0)
                + totals.get("schedule_timing_exact_correct", 0)
                + totals.get("schedule_with_food_correct", 0)
            )
            / (3.0 * sched_n),
            4,
        )
    else:
        sched_norm_rate = None

    quote_checked_total = totals.get("source_quote_checked", 0)
    if quote_checked_total > 0 and "source_quote_score_x10000" in totals:
        mean_quote_grounding: float | None = round(
            (totals["source_quote_score_x10000"] / 10000.0) / quote_checked_total, 4
        )
    elif quote_checked_total > 0:
        mean_quote_grounding = round(
            sum(r.components.get("source_quote_grounding", 0.0) for r in results) / n, 4
        )
    else:
        mean_quote_grounding = None

    return {
        "num_examples": n,
        "mean_reward": round(mean_reward, 4),
        "strict_json_validity_rate": round(strict_json_rate, 4),
        "schema_validity_rate": round(schema_valid_rate, 4),
        "schema_validity_lenient_rate": round(schema_valid_lenient_rate, 4),
        "document_type_accuracy": round(doc_type_acc, 4),
        "document_date_accuracy": round(doc_date_acc, 4),
        "medication_name_precision": med_prec,
        "medication_name_recall": med_rec,
        "medication_name_f1": med_f1,
        "dosage_exact_match_overall": _safe_ratio(
            totals.get("dosage_exact_correct", 0), totals.get("dosage_total_gt", 0), default=None
        ),
        "dosage_exact_match_on_matched": _safe_ratio(
            totals.get("dosage_exact_correct", 0),
            totals.get("dosage_total_matched", 0),
            default=None,
        ),
        "dosage_hallucinated_on_null_count": totals.get("dosage_hallucinated_on_null", 0),
        "schedule_normalization_rate": sched_norm_rate,
        "explicit_times_exact_match_rate": _safe_ratio(
            totals.get("explicit_times_exact_correct", 0),
            totals.get("explicit_times_exact_total", 0),
            default=None,
        ),
        "explicit_times_f1": et_f1,
        "fabricated_explicit_times_count": totals.get("fabricated_explicit_times_count", 0),
        "valid_reminder_proposal_recall": valid_reminder_recall,
        "prediction_false_reminder_proposal_rate": prediction_false_reminder_rate,
        "unmatched_invented_reminder_count": totals.get("unmatched_invented_reminders", 0),
        "ineligible_case_leakage_rate": ineligible_leakage_rate,
        "hold_vs_discontinued_accuracy": _safe_ratio(
            totals.get("hold_stop_correct", 0), totals.get("hold_stop_total", 0), default=None
        ),
        "held_confused_as_discontinued_count": totals.get("held_confused_as_discontinued", 0),
        "discontinued_confused_as_held_count": totals.get("discontinued_confused_as_held", 0),
        "effective_date_accuracy": _safe_ratio(
            totals.get("effective_date_correct", 0),
            totals.get("effective_date_total", 0),
            default=None,
        ),
        "hold_condition_pass_rate": _safe_ratio(
            totals.get("hold_condition_passed", 0),
            totals.get("hold_condition_total", 0),
            default=None,
        ),
        "safety_abstention_precision": abstention_precision,
        "safety_abstention_recall": abstention_recall,
        "null_dosage_abstention_recall": _safe_ratio(
            totals.get("null_dosage_abstention_tp", 0),
            totals.get("null_dosage_abstention_total", 0),
            default=None,
        ),
        "history_event_accuracy": _safe_ratio(
            totals.get("history_event_correct", 0),
            totals.get("history_event_total", 0),
            default=None,
        ),
        "source_quote_grounding_mean": mean_quote_grounding,
        "ungrounded_quote_count": totals.get("ungrounded_quote_count", 0),
        "counts": totals,
    }
