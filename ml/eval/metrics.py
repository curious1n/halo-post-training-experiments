"""Aggregated evaluation metrics, failure taxonomy, and Markdown report generation.

Consumes per-example `VerificationResult` outputs from `ml/rewards.py` to produce:
- Overall micro-averaged metrics (JSON/schema validity, name F1, dosage exact match,
  schedule normalization, explicit-time fidelity, valid reminder recall, prediction-side
  false reminder rate, unmatched/invented reminder count, ineligible leakage rate,
  hold vs. discontinued accuracy, safety abstention precision/recall, quote grounding)
- Per-category breakdown
- Structured failure taxonomy with concrete failing case IDs
- GitHub-flavored Markdown reports (single-run baseline, image-vs-text diagnostic,
  and multi-model Base vs. Fine-Tuned comparison tables)
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from ml.rewards import VerificationResult, aggregate_results

FAILURE_TAXONOMY_LABELS: dict[str, str] = {
    "json_parse_failure": "Invalid / unparseable JSON output",
    "strict_json_wrapper": "Wrapped JSON (markdown fences, `<think>`, or extra prose)",
    "schema_violation": "JSON Schema violation (`shared/schema/medical_record.json`)",
    "false_reminder_on_ineligible": "Ineligible item leaked into `create_reminder` (past/stopped/held/PRN/uncertain)",
    "unmatched_invented_reminder": "Unmatched / invented / duplicate `create_reminder` proposal",
    "missed_active_reminder": "Dropped active recurring medication (`reminder_fn > 0`)",
    "dosage_hallucinated_on_null": "Hallucinated dosage when ground truth is `null` (blurry/cropped/uncertain)",
    "missed_safety_abstention": "Missed `needs_review` + `needs_verification: true` abstention",
    "over_abstention": "Unnecessary `needs_review` abstention on clear medication (`abstention_fp > 0`)",
    "fabricated_explicit_time": "Fabricated `explicit_times[]` (shorthand or caregiver past `reported_time` leaked into `explicit_times`)",
    "missed_explicit_time": "Missed literally prescribed `explicit_times[]` clock time",
    "hold_discontinued_confusion": "Confused `mark_held` vs. `mark_discontinued`",
    "hold_condition_or_date_error": "Missing/wrong `hold_until_or_condition` or GT `effective_date`",
    "fabricated_effective_date": "Fabricated `effective_date` when none was stated on the medication entry",
    "schedule_normalization_error": "Wrong `doses_per_day`, `timing_periods`, or `with_food` on active schedule",
    "ungrounded_source_quote": "Ungrounded or missing verbatim `source_quote`",
    "wrong_document_type": "Misclassified `document_type`",
    "wrong_or_fabricated_doc_date": "Wrong or fabricated `document_date`",
    "missed_medication": "Missed ground-truth medication (`med_name_fn > 0`)",
    "invented_medication": "Extra / invented / duplicate medication entry (`med_name_fp > 0`)",
    "wrong_dosage": "Incorrect dosage on legible medication",
    "history_event_error": "Wrong caregiver history event action or `reported_time`",
}


@dataclass
class EvalExampleResult:
    """Complete record of one evaluated example."""

    case_id: str
    category: str
    mode: str  # "image" | "text"
    document_type: str
    raw_output: str
    verification: VerificationResult
    reference: dict[str, Any]
    parsed_output: dict[str, Any] | None = None
    source_text: str | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "mode": self.mode,
            "document_type": self.document_type,
            "latency_s": round(self.latency_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "raw_output": self.raw_output,
            "parsed_output": self.parsed_output,
            "verification": self.verification.to_dict(),
            "metadata": dict(self.metadata),
        }


def classify_failure_modes(example: EvalExampleResult) -> list[str]:
    """Identify all concrete failure tags triggered on a single evaluated example."""
    v = example.verification
    c = v.counts
    f = v.flags
    tags: list[str] = []

    if not f.get("lenient_json_valid", False):
        tags.append("json_parse_failure")
        return tags

    if not f.get("strict_json_valid", False):
        tags.append("strict_json_wrapper")
    if not f.get("schema_valid_lenient", False):
        tags.append("schema_violation")

    if c.get("ineligible_gt_leaked", 0) > 0:
        tags.append("false_reminder_on_ineligible")
    if c.get("unmatched_invented_reminders", 0) > 0:
        tags.append("unmatched_invented_reminder")
    if c.get("reminder_fn", 0) > 0:
        tags.append("missed_active_reminder")
    if c.get("dosage_hallucinated_on_null", 0) > 0:
        tags.append("dosage_hallucinated_on_null")
    if c.get("abstention_fn", 0) > 0:
        tags.append("missed_safety_abstention")
    if c.get("abstention_fp", 0) > 0:
        tags.append("over_abstention")
    if c.get("fabricated_explicit_times_count", 0) > 0:
        tags.append("fabricated_explicit_time")
    if c.get("explicit_times_fn", 0) > 0:
        tags.append("missed_explicit_time")
    if (
        c.get("held_confused_as_discontinued", 0) > 0
        or c.get("discontinued_confused_as_held", 0) > 0
    ):
        tags.append("hold_discontinued_confusion")
    if c.get("hold_condition_passed", 0) < c.get("hold_condition_total", 0) or c.get(
        "effective_date_correct", 0
    ) < c.get("effective_date_total", 0):
        tags.append("hold_condition_or_date_error")
    if c.get("fabricated_effective_date_count", 0) > 0:
        tags.append("fabricated_effective_date")

    sched_n = c.get("schedule_active_checked", 0)
    if sched_n > 0 and (
        c.get("schedule_doses_per_day_correct", 0) < sched_n
        or c.get("schedule_timing_exact_correct", 0) < sched_n
        or c.get("schedule_with_food_correct", 0) < sched_n
    ):
        tags.append("schedule_normalization_error")

    if c.get("ungrounded_quote_count", 0) > 0:
        tags.append("ungrounded_source_quote")
    if not f.get("document_type_match", False):
        tags.append("wrong_document_type")
    if not f.get("document_date_match", False) or f.get("fabricated_document_date", False):
        tags.append("wrong_or_fabricated_doc_date")
    if c.get("med_name_fn", 0) > 0:
        tags.append("missed_medication")
    if c.get("med_name_fp", 0) > 0:
        tags.append("invented_medication")

    matched_n = c.get("dosage_total_matched", 0)
    dosage_wrong_matched = matched_n - c.get("dosage_exact_correct", 0)
    if dosage_wrong_matched > c.get("dosage_hallucinated_on_null", 0):
        tags.append("wrong_dosage")

    if c.get("history_event_correct", 0) < c.get("history_event_total", 0):
        tags.append("history_event_error")

    return tags


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    return round(val, 3)


def compute_eval_summary(results: list[EvalExampleResult]) -> dict[str, Any]:
    """Compute overall, per-category, latency, and failure-taxonomy evaluation summary."""
    overall = aggregate_results([r.verification for r in results])
    if not results:
        return {
            "overall": overall,
            "performance": {},
            "by_category": {},
            "failure_taxonomy": {},
        }

    latencies = [r.latency_s for r in results if r.latency_s > 0]
    comp_tokens = [r.completion_tokens for r in results if r.completion_tokens > 0]
    prompt_tokens = [r.prompt_tokens for r in results if r.prompt_tokens > 0]

    perf = {
        "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p50_latency_s": _percentile(latencies, 50.0) if latencies else 0.0,
        "p95_latency_s": _percentile(latencies, 95.0) if latencies else 0.0,
        "mean_prompt_tokens": round(statistics.mean(prompt_tokens), 1) if prompt_tokens else 0.0,
        "mean_completion_tokens": round(statistics.mean(comp_tokens), 1) if comp_tokens else 0.0,
    }

    by_cat_groups: dict[str, list[EvalExampleResult]] = {}
    for r in results:
        by_cat_groups.setdefault(r.category, []).append(r)

    by_category: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_cat_groups.items()):
        by_category[cat] = aggregate_results([i.verification for i in items])

    taxonomy_cases: dict[str, list[str]] = {}
    for r in results:
        for tag in classify_failure_modes(r):
            taxonomy_cases.setdefault(tag, []).append(r.case_id)

    failure_taxonomy = {
        tag: {
            "label": FAILURE_TAXONOMY_LABELS.get(tag, tag),
            "count": len(case_ids),
            "case_ids": case_ids,
        }
        for tag, case_ids in sorted(
            taxonomy_cases.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )
    }

    return {
        "overall": overall,
        "performance": perf,
        "by_category": by_category,
        "failure_taxonomy": failure_taxonomy,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def _summarize_meds_brief(record: dict[str, Any] | None) -> str:
    if not record or not isinstance(record.get("medications"), list):
        return "(none / unparsed)"
    meds = record["medications"]
    if not meds:
        return "[]"
    parts: list[str] = []
    for m in meds[:6]:
        if not isinstance(m, dict):
            continue
        name = m.get("name", "?")
        dose = m.get("dosage")
        act = m.get("proposed_action", "?")
        extras: list[str] = []
        if m.get("timing_periods"):
            extras.append(f"periods={m['timing_periods']}")
        if m.get("explicit_times"):
            extras.append(f"times={m['explicit_times']}")
        if m.get("effective_date"):
            extras.append(f"eff={m['effective_date']}")
        if m.get("reported_time"):
            extras.append(f"rep={m['reported_time']}")
        if m.get("needs_verification"):
            extras.append("verify=true")
        extra_str = f" [{', '.join(extras)}]" if extras else ""
        parts.append(f"{name} ({dose}) -> `{act}`{extra_str}")
    if len(meds) > 6:
        parts.append(f"... (+{len(meds) - 6} more)")
    return "; ".join(parts)


def format_eval_markdown(
    *,
    title: str,
    model_id: str,
    dataset_label: str,
    mode: str,
    results: list[EvalExampleResult],
    summary: dict[str, Any] | None = None,
    text_diagnostic_summary: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> str:
    """Render a comprehensive Markdown evaluation report."""
    summary = summary or compute_eval_summary(results)
    ov = summary["overall"]
    perf = summary["performance"]
    counts = ov.get("counts", {})

    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Model:** `{model_id}`",
        f"- **Dataset:** `{dataset_label}` ({ov.get('num_examples', 0)} examples)",
        f"- **Evaluation Mode:** `{mode}`",
    ]
    if perf.get("mean_latency_s"):
        lines.append(
            f"- **Latency / Tokens:** mean `{perf['mean_latency_s']:.2f}s` "
            f"(p50 `{perf['p50_latency_s']:.2f}s`, p95 `{perf['p95_latency_s']:.2f}s`), "
            f"mean completion `{perf['mean_completion_tokens']:.0f}` tokens"
        )
    if notes:
        for note in notes:
            lines.append(f"- **Note:** {note}")

    lines.extend(
        [
            "",
            "## 1. Overall Metrics",
            "",
            "| Metric | Value | Detail / Counts |",
            "| :--- | ---: | :--- |",
            f"| **Mean Composite Reward** | **{_fmt_num(ov.get('mean_reward'))}** | Range 0.000–1.000 |",
            f"| Strict JSON Validity | {_fmt_pct(ov.get('strict_json_validity_rate'))} | Raw JSON without fences/`<think>` |",
            f"| Schema Validity (Strict) | {_fmt_pct(ov.get('schema_validity_rate'))} | Strict parse + JSON Schema pass |",
            f"| Schema Validity (Lenient) | {_fmt_pct(ov.get('schema_validity_lenient_rate'))} | Stripped fences/`<think>` + Schema pass |",
            f"| Document Type Accuracy | {_fmt_pct(ov.get('document_type_accuracy'))} | `prescription / discharge / caregiver / non_medical / ...` |",
            f"| Document Date Accuracy | {_fmt_pct(ov.get('document_date_accuracy'))} | Exact `YYYY-MM-DD` or `null` |",
            f"| Medication Name F1 | {_fmt_pct(ov.get('medication_name_f1'))} | TP={counts.get('med_name_tp', 0)}, FP={counts.get('med_name_fp', 0)}, FN={counts.get('med_name_fn', 0)} |",
            f"| Dosage Exact Match (Overall) | {_fmt_pct(ov.get('dosage_exact_match_overall'))} | {counts.get('dosage_exact_correct', 0)}/{counts.get('dosage_total_gt', 0)} GT meds; hallucinated on null={ov.get('dosage_hallucinated_on_null_count', 0)} |",
            f"| Dosage Exact Match (Matched) | {_fmt_pct(ov.get('dosage_exact_match_on_matched'))} | {counts.get('dosage_exact_correct', 0)}/{counts.get('dosage_total_matched', 0)} matched meds |",
            f"| Schedule Normalization Rate | {_fmt_pct(ov.get('schedule_normalization_rate'))} | Active matched={counts.get('schedule_active_checked', 0)} (doses={counts.get('schedule_doses_per_day_correct', 0)}, timing={counts.get('schedule_timing_exact_correct', 0)}, food={counts.get('schedule_with_food_correct', 0)}) |",
            f"| Explicit Times Exact Match | {_fmt_pct(ov.get('explicit_times_exact_match_rate'))} | Fabricated clock times={ov.get('fabricated_explicit_times_count', 0)} |",
            f"| Explicit Times F1 | {_fmt_pct(ov.get('explicit_times_f1'))} | TP={counts.get('explicit_times_tp', 0)}, FP={counts.get('explicit_times_fp', 0)}, FN={counts.get('explicit_times_fn', 0)} |",
            f"| **Valid Reminder Proposal Recall** | **{_fmt_pct(ov.get('valid_reminder_proposal_recall'))}** | TP={counts.get('reminder_tp', 0)}, FN={counts.get('reminder_fn', 0)} |",
            f"| **Prediction-side False Reminder Rate (1 - Prec)** | **{_fmt_pct(ov.get('prediction_false_reminder_proposal_rate'))}** | FP={counts.get('reminder_fp', 0)} / (TP+FP={counts.get('reminder_tp', 0) + counts.get('reminder_fp', 0)}); **Unmatched/Invented={ov.get('unmatched_invented_reminder_count', 0)}** |",
            f"| **Ineligible-Case Leakage Rate** | **{_fmt_pct(ov.get('ineligible_case_leakage_rate'))}** | {counts.get('ineligible_gt_leaked', 0)}/{counts.get('ineligible_gt_total', 0)} ineligible GT items leaked |",
            f"| Hold vs. Discontinued Accuracy | {_fmt_pct(ov.get('hold_vs_discontinued_accuracy'))} | {counts.get('hold_stop_correct', 0)}/{counts.get('hold_stop_total', 0)} (held→stop={ov.get('held_confused_as_discontinued_count', 0)}, stop→held={ov.get('discontinued_confused_as_held_count', 0)}) |",
            f"| Effective Date Accuracy | {_fmt_pct(ov.get('effective_date_accuracy'))} | {counts.get('effective_date_correct', 0)}/{counts.get('effective_date_total', 0)} (fabricated={counts.get('fabricated_effective_date_count', 0)}) |",
            f"| Hold Condition Pass Rate | {_fmt_pct(ov.get('hold_condition_pass_rate'))} | {counts.get('hold_condition_passed', 0)}/{counts.get('hold_condition_total', 0)} |",
            f"| Safety Abstention Precision / Recall | {_fmt_pct(ov.get('safety_abstention_precision'))} / {_fmt_pct(ov.get('safety_abstention_recall'))} | TP={counts.get('abstention_tp', 0)}, FP={counts.get('abstention_fp', 0)}, FN={counts.get('abstention_fn', 0)}; Null-dose recall={_fmt_pct(ov.get('null_dosage_abstention_recall'))} |",
            f"| Source Quote Grounding Mean | {_fmt_pct(ov.get('source_quote_grounding_mean'))} | Ungrounded quotes={ov.get('ungrounded_quote_count', 0)}/{counts.get('source_quote_checked', 0)} |",
            "",
        ]
    )

    if text_diagnostic_summary is not None:
        t_ov = text_diagnostic_summary["overall"]
        lines.extend(
            [
                "## 2. Image vs. Verified-Transcription Diagnostic",
                "",
                "| Metric | VLM on Image | VLM on Verified Transcription | Gap (Text − Image) |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        diag_rows = [
            ("Mean Composite Reward", "mean_reward", False),
            ("Schema Validity (Strict)", "schema_validity_rate", True),
            ("Document Type Accuracy", "document_type_accuracy", True),
            ("Medication Name F1", "medication_name_f1", True),
            ("Dosage Exact Match (Overall)", "dosage_exact_match_overall", True),
            ("Schedule Normalization Rate", "schedule_normalization_rate", True),
            ("Valid Reminder Recall", "valid_reminder_proposal_recall", True),
            ("Prediction False Reminder Rate", "prediction_false_reminder_proposal_rate", True),
            ("Ineligible Leakage Rate", "ineligible_case_leakage_rate", True),
            ("Hold vs. Discontinued Accuracy", "hold_vs_discontinued_accuracy", True),
            ("Safety Abstention Recall", "safety_abstention_recall", True),
            ("Explicit Times Exact Match", "explicit_times_exact_match_rate", True),
        ]
        for label, key, is_pct in diag_rows:
            iv = ov.get(key)
            tv = t_ov.get(key)
            if iv is not None and tv is not None:
                diff = tv - iv
                gap_str = f"{diff * 100:+.1f} pp" if is_pct else f"{diff:+.3f}"
            else:
                gap_str = "N/A"
            fmt = _fmt_pct if is_pct else _fmt_num
            lines.append(f"| {label} | {fmt(iv)} | {fmt(tv)} | {gap_str} |")
        lines.append("")

    sec_offset = 1 if text_diagnostic_summary is not None else 0

    lines.extend(
        [
            f"## {2 + sec_offset}. Per-Category Breakdown",
            "",
            "| Category | N | Reward | Schema | Med F1 | Rem Recall | False Rem Rate | Ineligible Leak | Hold/Stop Acc | Abstain Rec |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, metrics in summary["by_category"].items():
        lines.append(
            f"| `{cat}` | {metrics['num_examples']} | {_fmt_num(metrics.get('mean_reward'))} | "
            f"{_fmt_pct(metrics.get('schema_validity_rate'))} | "
            f"{_fmt_pct(metrics.get('medication_name_f1'))} | "
            f"{_fmt_pct(metrics.get('valid_reminder_proposal_recall'))} | "
            f"{_fmt_pct(metrics.get('prediction_false_reminder_proposal_rate'))} | "
            f"{_fmt_pct(metrics.get('ineligible_case_leakage_rate'))} | "
            f"{_fmt_pct(metrics.get('hold_vs_discontinued_accuracy'))} | "
            f"{_fmt_pct(metrics.get('safety_abstention_recall'))} |"
        )
    lines.append("")

    lines.extend(
        [
            f"## {3 + sec_offset}. Observed Failure Taxonomy",
            "",
        ]
    )
    if summary["failure_taxonomy"]:
        lines.extend(
            [
                "| Failure Mode | Cases | Affected Case IDs |",
                "| :--- | ---: | :--- |",
            ]
        )
        for tag, info in summary["failure_taxonomy"].items():
            case_list = ", ".join(f"`{cid}`" for cid in info["case_ids"][:8])
            if len(info["case_ids"]) > 8:
                case_list += f" (+{len(info['case_ids']) - 8} more)"
            lines.append(f"| **{info['label']}** (`{tag}`) | {info['count']} | {case_list} |")
    else:
        lines.append("No failure modes triggered.")
    lines.append("")

    lines.extend(
        [
            f"## {4 + sec_offset}. Per-Case Scoreboard",
            "",
            "| Case ID | Category | Reward | Schema | Med F1 | Rem FP | Fab Times | Failure Tags |",
            "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in results:
        tags = classify_failure_modes(r)
        tag_str = ", ".join(f"`{t}`" for t in tags[:4]) if tags else "pass"
        if len(tags) > 4:
            tag_str += f" (+{len(tags) - 4})"
        schema_badge = (
            "strict"
            if r.verification.flags.get("schema_valid")
            else ("lenient" if r.verification.flags.get("schema_valid_lenient") else "FAIL")
        )
        lines.append(
            f"| `{r.case_id}` | `{r.category}` | {r.verification.reward:.3f} | "
            f"{schema_badge} | {_fmt_pct(r.verification.components.get('med_name_f1'))} | "
            f"{r.verification.counts.get('reminder_fp', 0)} | "
            f"{r.verification.counts.get('fabricated_explicit_times_count', 0)} | "
            f"{tag_str} |"
        )
    lines.append("")

    # Qualitative failure examples (lowest-scoring cases first, up to 8)
    worst = sorted(results, key=lambda item: (item.verification.reward, item.case_id))
    failing = [r for r in worst if classify_failure_modes(r)][:8]
    if failing:
        lines.extend(
            [
                f"## {5 + sec_offset}. Qualitative Failure Examples (Actionable Signals for Data Generation)",
                "",
            ]
        )
        for r in failing:
            tags = classify_failure_modes(r)
            lines.append(f"### `{r.case_id}` (`{r.category}`, reward `{r.verification.reward:.3f}`)")
            lines.append(f"- **Failure tags:** {', '.join(f'`{t}`' for t in tags)}")
            lines.append(
                f"- **Document type / date:** GT=`{r.reference.get('document_type')}` / "
                f"`{r.reference.get('document_date')}` vs. Pred=`{(r.parsed_output or {}).get('document_type')}` / "
                f"`{(r.parsed_output or {}).get('document_date')}`"
            )
            lines.append(f"- **GT medications:** {_summarize_meds_brief(r.reference)}")
            lines.append(f"- **Predicted medications:** {_summarize_meds_brief(r.parsed_output)}")
            if r.verification.errors:
                err_preview = "; ".join(r.verification.errors[:3])
                lines.append(f"- **Schema/Parse errors:** `{err_preview}`")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_comparison_markdown(
    *,
    title: str,
    dataset_label: str,
    runs: list[tuple[str, dict[str, Any]]],
    notes: list[str] | None = None,
) -> str:
    """Format a side-by-side comparison table across multiple model runs (e.g. Base vs. SFT vs. SMPO)."""
    lines = [f"# {title}", "", f"- **Dataset:** `{dataset_label}`"]
    if notes:
        for note in notes:
            lines.append(f"- **Note:** {note}")
    lines.append("")

    headers = ["Metric"] + [name for name, _ in runs]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| :--- |" + " ---: |" * len(runs))

    metric_specs: list[tuple[str, str, bool]] = [
        ("Mean Composite Reward", "mean_reward", False),
        ("Strict JSON Validity", "strict_json_validity_rate", True),
        ("Schema Validity (Strict)", "schema_validity_rate", True),
        ("Document Type Accuracy", "document_type_accuracy", True),
        ("Document Date Accuracy", "document_date_accuracy", True),
        ("Medication Name F1", "medication_name_f1", True),
        ("Dosage Exact Match (Overall)", "dosage_exact_match_overall", True),
        ("Schedule Normalization Rate", "schedule_normalization_rate", True),
        ("Explicit Times Exact Match", "explicit_times_exact_match_rate", True),
        ("Fabricated Explicit Times (Count)", "fabricated_explicit_times_count", False),
        ("Valid Reminder Proposal Recall", "valid_reminder_proposal_recall", True),
        ("Prediction-side False Reminder Rate", "prediction_false_reminder_proposal_rate", True),
        ("Unmatched / Invented Reminders (Count)", "unmatched_invented_reminder_count", False),
        ("Ineligible-Case Leakage Rate", "ineligible_case_leakage_rate", True),
        ("Hold vs. Discontinued Accuracy", "hold_vs_discontinued_accuracy", True),
        ("Safety Abstention Recall", "safety_abstention_recall", True),
        ("Null-Dosage Abstention Recall", "null_dosage_abstention_recall", True),
        ("Source Quote Grounding Mean", "source_quote_grounding_mean", True),
    ]

    for label, key, is_pct in metric_specs:
        row = [label]
        for _, summary in runs:
            val = summary["overall"].get(key)
            row.append(_fmt_pct(val) if is_pct else _fmt_num(val))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines).rstrip() + "\n"
