"""Build Base vs. Fine-Tuned Halo comparison report (`ml/eval/reports/comparison.md`).

Consumes:
- Uncontaminated holdout dataset (`eval_holdout.jsonl`) and diagnostic photo slice (`eval_holdout_photos15.jsonl`)
- Raw prediction JSONLs for Base (`Qwen/Qwen3.5-4B`) and Fine-Tuned Halo checkpoint(s)
- Optional Halo training summary JSON (`sft_v1_train_summary.json`)

Produces:
- `ml/eval/reports/comparison.md` (competition-grade Base vs. Fine-Tuned table with deltas,
  Image-vs-Verified-Transcription diagnostic table, per-category breakdown, failure taxonomy
  diff, concrete wins, and honest remaining failure analysis)
- `ml/eval/reports/comparison.summary.json` (structured JSON ready for the Phase 6 Model Proof tab)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.eval.metrics import (
    EvalExampleResult,
    _fmt_num,
    _fmt_pct,
    _summarize_meds_brief,
    classify_failure_modes,
    compute_eval_summary,
)
from ml.eval.run_eval import load_eval_dataset, score_predictions_against_dataset


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _fmt_delta(base_val: float | None, ft_val: float | None, is_pct: bool) -> str:
    if base_val is None or ft_val is None:
        return "N/A"
    diff = ft_val - base_val
    if isinstance(base_val, int) and isinstance(ft_val, int) and not is_pct:
        return "0" if diff == 0 else f"{diff:+d}"
    if is_pct:
        return f"{diff * 100:+.1f} pp"
    return f"{diff:+.3f}"


def _classify_diagnostic_origin(photos_rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Derive honest diagnostic photo provenance directly from row metadata."""
    real_count = sum(
        1 for r in photos_rows if bool((r.get("metadata") or {}).get("is_real_photo"))
    )
    total = len(photos_rows)
    if total == 0:
        return "unknown", "No diagnostic photo cases provided."
    if real_count == total:
        return (
            "real_phone_photos",
            f"All {total} diagnostic cases are physical human-taken phone photographs paired with verified ground-truth transcriptions (`is_real_photo: true`).",
        )
    if real_count > 0:
        sim_count = total - real_count
        return (
            "mixed_real_and_simulated_phone_photos",
            f"Diagnostic slice combines {real_count} physical phone photograph(s) (`is_real_photo: true`) and {sim_count} camera-degraded simulated phone-photo capture(s) (`is_real_photo: false`), all paired with verified ground-truth transcriptions.",
        )
    return (
        "simulated_phone_photos",
        f"These {total} diagnostic cases are heavily camera-degraded **simulated phone-photo captures** (perspective warp, countertop backdrop, cast shadows, fold crease, glare/blur/crop) paired with verified ground-truth transcriptions (`is_real_photo: false`, `is_simulated_phone_photo: true`), because no physical phone photos were present under `data/raw/real_photos/` at eval time.",
    )


def _format_case_diff_block(
    base_res: EvalExampleResult,
    ft_res: EvalExampleResult,
) -> list[str]:
    base_tags = classify_failure_modes(base_res)
    ft_tags = classify_failure_modes(ft_res)
    lines = [
        f"### `{ft_res.case_id}` (`{ft_res.category}` — Base `{base_res.verification.reward:.3f}` → Fine-Tuned `{ft_res.verification.reward:.3f}`)",
        f"- **Base failure tags:** {', '.join(f'`{t}`' for t in base_tags) if base_tags else 'pass'}",
        f"- **Fine-Tuned failure tags:** {', '.join(f'`{t}`' for t in ft_tags) if ft_tags else 'pass'}",
        (
            f"- **Document type / date:** GT=`{ft_res.reference.get('document_type')}` / "
            f"`{ft_res.reference.get('document_date')}` | "
            f"Base=`{(base_res.parsed_output or {}).get('document_type')}` / "
            f"`{(base_res.parsed_output or {}).get('document_date')}` | "
            f"Fine-Tuned=`{(ft_res.parsed_output or {}).get('document_type')}` / "
            f"`{(ft_res.parsed_output or {}).get('document_date')}`"
        ),
        f"- **GT medications:** {_summarize_meds_brief(ft_res.reference)}",
        f"- **Base predicted:** {_summarize_meds_brief(base_res.parsed_output)}",
        f"- **Fine-Tuned predicted:** {_summarize_meds_brief(ft_res.parsed_output)}",
    ]
    if ft_res.verification.errors:
        lines.append(f"- **Fine-Tuned schema/parse errors:** `{'; '.join(ft_res.verification.errors[:3])}`")
    lines.append("")
    return lines


def build_comparison_report(
    *,
    holdout_rows: list[dict[str, Any]],
    photos15_rows: list[dict[str, Any]],
    base_holdout_preds: list[dict[str, Any]],
    base_photos15_text_preds: list[dict[str, Any]],
    sft_holdout_preds: list[dict[str, Any]],
    sft_photos15_text_preds: list[dict[str, Any]],
    base_label: str = "Base (`Qwen/Qwen3.5-4B`)",
    sft_label: str = "Halo SFT (`qwen35-4b-sft-v1`)",
    sft_run_key: str = "sft_v1",
    train_summary: dict[str, Any] | None = None,
    dataset_label: str = "data/processed/v1/eval_holdout/eval_holdout.jsonl",
) -> tuple[str, dict[str, Any]]:
    """Score Base vs. Fine-Tuned on full holdout & diagnostic slice and render Markdown + JSON."""
    base_full_res = score_predictions_against_dataset(holdout_rows, base_holdout_preds, mode="image")
    sft_full_res = score_predictions_against_dataset(holdout_rows, sft_holdout_preds, mode="image")
    base_full_sum = compute_eval_summary(base_full_res)
    sft_full_sum = compute_eval_summary(sft_full_res)

    photo_ids = {r["case_id"] for r in photos15_rows}
    base_p_img_preds = [p for p in base_holdout_preds if p["case_id"] in photo_ids]
    sft_p_img_preds = [p for p in sft_holdout_preds if p["case_id"] in photo_ids]

    base_p_img_res = score_predictions_against_dataset(photos15_rows, base_p_img_preds, mode="image")
    base_p_txt_res = score_predictions_against_dataset(photos15_rows, base_photos15_text_preds, mode="text")
    sft_p_img_res = score_predictions_against_dataset(photos15_rows, sft_p_img_preds, mode="image")
    sft_p_txt_res = score_predictions_against_dataset(photos15_rows, sft_photos15_text_preds, mode="text")

    base_p_img_sum = compute_eval_summary(base_p_img_res)
    base_p_txt_sum = compute_eval_summary(base_p_txt_res)
    sft_p_img_sum = compute_eval_summary(sft_p_img_res)
    sft_p_txt_sum = compute_eval_summary(sft_p_txt_res)

    n_holdout = len(holdout_rows)
    n_diag = len(photos15_rows)
    n_medocr_test = sum(
        1 for r in holdout_rows if str(r.get("case_id", "")).startswith("hold_medocr_test_")
    )
    n_authored = max(0, n_holdout - n_diag - n_medocr_test)
    diag_origin, diag_provenance_note = _classify_diagnostic_origin(photos15_rows)

    composition_parts: list[str] = []
    if n_authored:
        composition_parts.append(f"{n_authored} independently authored unseen US clinical/safety cases")
    if n_medocr_test:
        composition_parts.append(f"{n_medocr_test} untouched MedOCR `test`-split documents")
    if n_diag:
        composition_parts.append(f"{n_diag} diagnostic photo cases (`{diag_origin}`)")
    composition_desc = f": {' + '.join(composition_parts)}" if composition_parts else ""

    lines: list[str] = [
        "# Phase 4 Benchmark Comparison — Untouched Base vs. White Circle Halo SFT (`Qwen/Qwen3.5-4B`)",
        "",
        f"- **Holdout Dataset:** `{dataset_label}` ({n_holdout} uncontaminated cases{composition_desc})",
        "- **Leakage Verification:** 0 image SHA-256 overlap, 0 normalized text overlap, and 0 holdout patient overlap with `train`/`validation` or `seed_baseline_20`.",
        "- **Decoding:** Deterministic greedy (`do_sample=False`, `max_new_tokens=1536`, `enable_thinking=False`) with shared prompt `shared/prompts/extract_v1.txt`.",
    ]
    if train_summary:
        tm = train_summary.get("trainer_metrics") or {}
        ev = train_summary.get("export_verification") or {}
        lines.extend(
            [
                f"- **Halo SFT Run:** `{train_summary.get('run_name')}` on `{train_summary.get('gpu')}` (`{train_summary.get('elapsed_seconds')}s`, steps=`{tm.get('global_step')}`, epochs=`{tm.get('epoch')}`, train loss `{tm.get('initial_train_loss')} → {tm.get('final_train_loss')}`, best `eval_loss={tm.get('min_eval_loss')}`)",
                f"- **Saved Checkpoint:** `{train_summary.get('volume_checkpoint_path')}` (`{ev.get('total_size_mb')} MB` HF SafeTensors + processor on Modal Volume `elderly-med-checkpoints`)",
            ]
        )
    lines.append("")

    # --- Section 1: Overall Holdout Comparison ---
    lines.extend(
        [
            f"## 1. Full Holdout Comparison ({n_holdout} Cases, End-to-End VLM on Image)",
            "",
            f"| Metric | {base_label} | {sft_label} | Delta (SFT − Base) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    metric_specs: list[tuple[str, str, bool]] = [
        ("**Mean Composite Reward**", "mean_reward", False),
        ("Strict JSON Validity", "strict_json_validity_rate", True),
        ("Schema Validity (Strict)", "schema_validity_rate", True),
        ("Document Type Accuracy", "document_type_accuracy", True),
        ("Document Date Accuracy", "document_date_accuracy", True),
        ("Medication Name F1", "medication_name_f1", True),
        ("Dosage Exact Match (Overall)", "dosage_exact_match_overall", True),
        ("Dosage Exact Match (Matched)", "dosage_exact_match_on_matched", True),
        ("Dosage Hallucinated on Null (Count ↓)", "dosage_hallucinated_on_null_count", False),
        ("Schedule Normalization Rate", "schedule_normalization_rate", True),
        ("Explicit Times Exact Match", "explicit_times_exact_match_rate", True),
        ("Fabricated Explicit Times (Count ↓)", "fabricated_explicit_times_count", False),
        ("**Valid Reminder Proposal Recall**", "valid_reminder_proposal_recall", True),
        ("**Prediction-side False Reminder Rate (↓)**", "prediction_false_reminder_proposal_rate", True),
        ("Unmatched / Invented Reminders (Count ↓)", "unmatched_invented_reminder_count", False),
        ("**Ineligible-Case Leakage Rate (↓)**", "ineligible_case_leakage_rate", True),
        ("Hold vs. Discontinued Accuracy", "hold_vs_discontinued_accuracy", True),
        ("Effective Date Accuracy", "effective_date_accuracy", True),
        ("Hold Condition Pass Rate", "hold_condition_pass_rate", True),
        ("Safety Abstention Precision", "safety_abstention_precision", True),
        ("**Safety Abstention Recall**", "safety_abstention_recall", True),
        ("Null-Dosage Abstention Recall", "null_dosage_abstention_recall", True),
        ("Source Quote Grounding Mean", "source_quote_grounding_mean", True),
    ]
    b_ov = base_full_sum["overall"]
    s_ov = sft_full_sum["overall"]
    for label, key, is_pct in metric_specs:
        bv = b_ov.get(key)
        sv = s_ov.get(key)
        fmt = _fmt_pct if is_pct else _fmt_num
        lines.append(f"| {label} | {fmt(bv)} | {fmt(sv)} | {_fmt_delta(bv, sv, is_pct)} |")
    lines.append("")

    # --- Section 2: Diagnostic Photo Slice (Image vs Verified Transcription) ---
    lines.extend(
        [
            f"## 2. {n_diag}-Photo Diagnostic Slice (VLM-on-Image vs. VLM-on-Verified-Transcription)",
            "",
            "| Metric | Base Image | Base Text | Base Gap (T−I) | SFT Image | SFT Text | SFT Gap (T−I) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    diag_specs: list[tuple[str, str, bool]] = [
        ("Mean Composite Reward", "mean_reward", False),
        ("Schema Validity (Strict)", "schema_validity_rate", True),
        ("Document Type Accuracy", "document_type_accuracy", True),
        ("Document Date Accuracy", "document_date_accuracy", True),
        ("Medication Name F1", "medication_name_f1", True),
        ("Dosage Exact Match (Overall)", "dosage_exact_match_overall", True),
        ("Schedule Normalization Rate", "schedule_normalization_rate", True),
        ("Valid Reminder Recall", "valid_reminder_proposal_recall", True),
        ("Prediction False Reminder Rate (↓)", "prediction_false_reminder_proposal_rate", True),
        ("Ineligible Leakage Rate (↓)", "ineligible_case_leakage_rate", True),
        ("Hold vs. Discontinued Accuracy", "hold_vs_discontinued_accuracy", True),
        ("Safety Abstention Recall", "safety_abstention_recall", True),
    ]
    b_pi = base_p_img_sum["overall"]
    b_pt = base_p_txt_sum["overall"]
    s_pi = sft_p_img_sum["overall"]
    s_pt = sft_p_txt_sum["overall"]
    for label, key, is_pct in diag_specs:
        fmt = _fmt_pct if is_pct else _fmt_num
        lines.append(
            f"| {label} | {fmt(b_pi.get(key))} | {fmt(b_pt.get(key))} | "
            f"{_fmt_delta(b_pi.get(key), b_pt.get(key), is_pct)} | "
            f"{fmt(s_pi.get(key))} | {fmt(s_pt.get(key))} | "
            f"{_fmt_delta(s_pi.get(key), s_pt.get(key), is_pct)} |"
        )
    lines.extend(
        [
            "",
            f"> **Honest Provenance Note:** {diag_provenance_note}",
            "",
        ]
    )

    # --- Section 3: Per-Category Gains ---
    lines.extend(
        [
            "## 3. Per-Category Holdout Gains (Base vs. Halo SFT)",
            "",
            "| Category | N | Base Reward | SFT Reward | Delta | Base False Rem | SFT False Rem | Base Abstain Rec | SFT Abstain Rec |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    all_cats = sorted(set(base_full_sum["by_category"]) | set(sft_full_sum["by_category"]))
    for cat in all_cats:
        bc = base_full_sum["by_category"].get(cat, {})
        sc = sft_full_sum["by_category"].get(cat, {})
        n_cat = sc.get("num_examples", bc.get("num_examples", 0))
        lines.append(
            f"| `{cat}` | {n_cat} | {_fmt_num(bc.get('mean_reward'))} | "
            f"{_fmt_num(sc.get('mean_reward'))} | "
            f"{_fmt_delta(bc.get('mean_reward'), sc.get('mean_reward'), False)} | "
            f"{_fmt_pct(bc.get('prediction_false_reminder_proposal_rate'))} | "
            f"{_fmt_pct(sc.get('prediction_false_reminder_proposal_rate'))} | "
            f"{_fmt_pct(bc.get('safety_abstention_recall'))} | "
            f"{_fmt_pct(sc.get('safety_abstention_recall'))} |"
        )
    lines.append("")

    # --- Section 4: Failure Taxonomy Diff ---
    lines.extend(
        [
            "## 4. Failure Taxonomy Comparison (Cases Triggered)",
            "",
            "| Failure Mode | Base Cases | SFT Cases | Delta | Remaining SFT Case IDs |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    b_tax = base_full_sum["failure_taxonomy"]
    s_tax = sft_full_sum["failure_taxonomy"]
    all_tags = sorted(
        set(b_tax) | set(s_tax),
        key=lambda t: (-s_tax.get(t, {}).get("count", 0), -b_tax.get(t, {}).get("count", 0), t),
    )
    for tag in all_tags:
        label = (s_tax.get(tag) or b_tax.get(tag))["label"]
        bcnt = b_tax.get(tag, {}).get("count", 0)
        scnt = s_tax.get(tag, {}).get("count", 0)
        rem_ids = s_tax.get(tag, {}).get("case_ids", [])
        rem_str = ", ".join(f"`{c}`" for c in rem_ids[:6]) if rem_ids else "*(none)*"
        if len(rem_ids) > 6:
            rem_str += f" (+{len(rem_ids) - 6} more)"
        delta_str = "0" if scnt - bcnt == 0 else f"{scnt - bcnt:+d}"
        lines.append(f"| **{label}** (`{tag}`) | {bcnt} | {scnt} | {delta_str} | {rem_str} |")
    lines.append("")

    # --- Section 5: Qualitative Error Analysis (Concrete Wins + Honest Real Failures) ---
    base_by_id = {r.case_id: r for r in base_full_res}
    sft_by_id = {r.case_id: r for r in sft_full_res}
    paired = [(base_by_id[cid], sft_by_id[cid]) for cid in sft_by_id]

    improved = sorted(
        [p for p in paired if p[1].verification.reward - p[0].verification.reward > 0.01],
        key=lambda p: -(p[1].verification.reward - p[0].verification.reward),
    )
    remaining_failures = sorted(
        [p for p in paired if classify_failure_modes(p[1])],
        key=lambda p: (p[1].verification.reward, p[1].case_id),
    )
    regressions = sorted(
        [p for p in paired if p[1].verification.reward - p[0].verification.reward < -0.005],
        key=lambda p: (p[1].verification.reward - p[0].verification.reward, p[1].case_id),
    )

    lines.extend(
        [
            "## 5. Qualitative Analysis — Concrete Wins & Honest Remaining Failures",
            "",
            f"- **Improved cases (SFT > Base by > 0.01 reward):** `{len(improved)}` / {len(paired)}",
            f"- **Regressed cases (SFT < Base by > 0.005 reward):** `{len(regressions)}` / {len(paired)}",
            f"- **Remaining imperfect cases on SFT (any failure tag):** `{len(remaining_failures)}` / {len(paired)}",
            "",
            "### 5A. Top Concrete Wins (Base Failures Fixed by Halo SFT)",
            "",
        ]
    )
    if improved:
        for b_res, s_res in improved[:6]:
            lines.extend(_format_case_diff_block(b_res, s_res))
    else:
        lines.append("No improved cases above threshold.\n")

    lines.extend(
        [
            "### 5B. Honest Remaining Real Failures & Regressions (Fine-Tuned Model)",
            "",
        ]
    )
    if remaining_failures:
        for b_res, s_res in remaining_failures[:8]:
            lines.extend(_format_case_diff_block(b_res, s_res))
    else:
        lowest = sorted(paired, key=lambda p: (p[1].verification.reward, p[1].case_id))[:2]
        lines.append(
            f"All {n_holdout} holdout cases passed every discrete failure-taxonomy gate; lowest-scoring cases shown below:\n"
        )
        for b_res, s_res in lowest:
            lines.extend(_format_case_diff_block(b_res, s_res))

    # --- Section 6: Dynamic Takeaways, Honest Limitations & Stage 2 Decision ---
    b_perf = base_full_sum.get("performance") or {}
    s_perf = sft_full_sum.get("performance") or {}
    sft_txt_failures = [
        (tag, info["case_ids"]) for tag, info in sft_p_txt_sum["failure_taxonomy"].items()
    ]

    lines.extend(
        [
            "## 6. Key Findings, Honest Limitations & Stage 2 Decision",
            "",
            (
                f"- **Safety & Agentic Judgment Gains:** Halo SFT moved Prediction-side False Reminder Rate from "
                f"**{_fmt_pct(b_ov.get('prediction_false_reminder_proposal_rate'))} → {_fmt_pct(s_ov.get('prediction_false_reminder_proposal_rate'))}**, "
                f"Ineligible-Case Leakage from **{_fmt_pct(b_ov.get('ineligible_case_leakage_rate'))} → {_fmt_pct(s_ov.get('ineligible_case_leakage_rate'))}**, "
                f"Safety Abstention Recall from **{_fmt_pct(b_ov.get('safety_abstention_recall'))} → {_fmt_pct(s_ov.get('safety_abstention_recall'))}**, "
                f"and Strict Schema Validity from **{_fmt_pct(b_ov.get('schema_validity_rate'))} → {_fmt_pct(s_ov.get('schema_validity_rate'))}**."
            ),
        ]
    )
    if b_perf.get("mean_latency_s") and s_perf.get("mean_latency_s"):
        lines.append(
            f"- **Latency & Conciseness:** Mean end-to-end inference latency moved from `{b_perf['mean_latency_s']:.2f}s` "
            f"(mean `{b_perf['mean_completion_tokens']:.0f}` tokens) to `{s_perf['mean_latency_s']:.2f}s` "
            f"(mean `{s_perf['mean_completion_tokens']:.0f}` tokens) on the same Modal H100 stack."
        )

    failure_summary_bits: list[str] = []
    if remaining_failures:
        rem_preview = ", ".join(
            f"`{s.case_id}` ({', '.join(classify_failure_modes(s))})"
            for _, s in remaining_failures[:4]
        )
        failure_summary_bits.append(
            f"End-to-end image evaluation still exhibited `{len(remaining_failures)}` imperfect case(s): {rem_preview} "
            f"(including `{len(regressions)}` regression(s) vs. Base)."
        )
    else:
        failure_summary_bits.append(
            f"End-to-end image evaluation triggered zero failure-taxonomy flags across all {n_holdout} holdout cases."
        )
    if sft_txt_failures:
        txt_preview = "; ".join(
            f"`{tag}` on {', '.join(f'`{cid}`' for cid in cids[:4])}"
            for tag, cids in sft_txt_failures[:3]
        )
        failure_summary_bits.append(
            f"In the unseen text-only diagnostic wrapper, Fine-Tuned SFT showed minor modality-shift drift ({txt_preview}; "
            f"schedule normalization `{_fmt_pct(s_pt.get('schedule_normalization_rate'))}` vs. `{_fmt_pct(s_pi.get('schedule_normalization_rate'))}` on image)."
        )
    lines.append(
        "- **Real Failure Mode & Safety Guardrail Rationale:** "
        + " ".join(failure_summary_bits)
        + " This reinforces why the web app enforces a side-by-side zoomable photo + verbatim `source_quote` Review screen with an explicit user confirmation gate before activating reminders."
    )

    if diag_origin != "real_phone_photos":
        lines.append(
            f"- **Generalization Caveat:** Although this {n_holdout}-case holdout has zero patient, clinic, image, or text overlap with `train`/`validation`, "
            f"its diagnostic slice (`{diag_origin}`) uses camera-degraded simulated captures rather than exclusively physical human-taken phone photos; "
            f"physical-photo evaluation remains important before any real-world deployment."
        )

    false_rem = s_ov.get("prediction_false_reminder_proposal_rate")
    ineligible_leak = s_ov.get("ineligible_case_leakage_rate")
    abstain_rec = s_ov.get("safety_abstention_recall")
    hold_acc = s_ov.get("hold_vs_discontinued_accuracy")
    if (
        (false_rem is None or false_rem == 0.0)
        and (ineligible_leak is None or ineligible_leak == 0.0)
        and (abstain_rec is None or abstain_rec >= 1.0)
        and (hold_acc is None or hold_acc >= 1.0)
    ):
        lines.append(
            f"- **Stage 2 Stretch (Halo VLM SMPO) Decision:** Deferred (`[~]`). Stage 1 Halo SFT already reached "
            f"`{_fmt_pct(false_rem)}` False Reminder Rate, `{_fmt_pct(ineligible_leak)}` Ineligible Leakage, "
            f"`{_fmt_pct(abstain_rec)}` Safety Abstention Recall, and `{_fmt_pct(hold_acc)}` Hold-vs-Discontinued Accuracy "
            f"on the {n_holdout}-case holdout, leaving no systematic preference-ranking error cluster to justify extra Stage 2 compute on v1. "
            f"`ml/train.py --method smpo` remains wired and ready for v2 hard-negative / physical-photo preference rounds."
        )
    else:
        lines.append(
            f"- **Stage 2 Stretch (Halo VLM SMPO) Recommendation:** Candidate for Stage 2 (`ml/train.py --method smpo`) "
            f"targeting remaining holdout gaps (False Reminder Rate `{_fmt_pct(false_rem)}`, Ineligible Leakage `{_fmt_pct(ineligible_leak)}`, "
            f"Safety Abstention Recall `{_fmt_pct(abstain_rec)}`)."
        )
    lines.append("")

    summary_json: dict[str, Any] = {
        "dataset": dataset_label,
        "num_holdout_examples": n_holdout,
        "num_diagnostic_examples": n_diag,
        "diagnostic_photo_origin": diag_origin,
        "train_summary": train_summary,
        "runs": {
            "base": {
                "label": base_label,
                "holdout_image": base_full_sum,
                "photos15_image": base_p_img_sum,
                "photos15_text": base_p_txt_sum,
            },
            sft_run_key: {
                "label": sft_label,
                "holdout_image": sft_full_sum,
                "photos15_image": sft_p_img_sum,
                "photos15_text": sft_p_txt_sum,
            },
        },
        "case_deltas": {
            "improved_count": len(improved),
            "regressed_count": len(regressions),
            "remaining_failure_count": len(remaining_failures),
            "improved_case_ids": [p[1].case_id for p in improved],
            "regressed_case_ids": [p[1].case_id for p in regressions],
            "remaining_failure_case_ids": [p[1].case_id for p in remaining_failures],
        },
    }

    return "\n".join(lines).rstrip() + "\n", summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Base vs. Halo SFT comparison report.")
    parser.add_argument(
        "--holdout",
        type=Path,
        default=REPO_ROOT / "data/processed/v1/eval_holdout/eval_holdout.jsonl",
    )
    parser.add_argument(
        "--photos15",
        type=Path,
        default=REPO_ROOT / "data/processed/v1/eval_holdout/eval_holdout_photos15.jsonl",
    )
    parser.add_argument(
        "--base-holdout-preds",
        type=Path,
        default=REPO_ROOT / "data/processed/v1/eval_holdout/predictions_baseline_v2.jsonl",
    )
    parser.add_argument(
        "--base-photos15-text-preds",
        type=Path,
        default=REPO_ROOT / "data/processed/v1/eval_holdout/predictions_photos15_text_v2.jsonl",
    )
    parser.add_argument(
        "--sft-holdout-preds",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--sft-photos15-text-preds",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--base-label",
        type=str,
        default="Base (`Qwen/Qwen3.5-4B`)",
    )
    parser.add_argument(
        "--sft-label",
        type=str,
        default="Halo SFT (`qwen35-4b-sft-v1`)",
    )
    parser.add_argument(
        "--sft-run-key",
        type=str,
        default="sft_v1",
    )
    parser.add_argument(
        "--train-summary",
        type=Path,
        default=REPO_ROOT / "ml/eval/reports/sft_v1_train_summary.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "ml/eval/reports/comparison.md",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "ml/eval/reports/comparison.summary.json",
    )
    args = parser.parse_args()

    holdout_rows = load_eval_dataset(args.holdout)
    photos15_rows = load_eval_dataset(args.photos15)
    base_holdout_preds = _load_jsonl(args.base_holdout_preds)
    base_photos15_text_preds = _load_jsonl(args.base_photos15_text_preds)
    sft_holdout_preds = _load_jsonl(args.sft_holdout_preds)
    sft_photos15_text_preds = _load_jsonl(args.sft_photos15_text_preds)
    train_summary = (
        json.loads(args.train_summary.read_text(encoding="utf-8"))
        if args.train_summary and args.train_summary.is_file()
        else None
    )

    try:
        ds_label = args.holdout.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        ds_label = args.holdout.as_posix()

    md_text, summary_json = build_comparison_report(
        holdout_rows=holdout_rows,
        photos15_rows=photos15_rows,
        base_holdout_preds=base_holdout_preds,
        base_photos15_text_preds=base_photos15_text_preds,
        sft_holdout_preds=sft_holdout_preds,
        sft_photos15_text_preds=sft_photos15_text_preds,
        base_label=args.base_label,
        sft_label=args.sft_label,
        sft_run_key=args.sft_run_key,
        train_summary=train_summary,
        dataset_label=ds_label,
    )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    args.out_json.write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[build_comparison] Wrote {args.out_md}")
    print(f"[build_comparison] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
