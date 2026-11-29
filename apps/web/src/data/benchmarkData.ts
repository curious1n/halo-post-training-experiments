/**
 * Checked-in quantitative benchmark data sourced verbatim from
 * `ml/eval/reports/comparison.md` and `ml/eval/reports/comparison.summary.json`
 * (69 uncontaminated holdout cases + 15-photo diagnostic slice on Modal H100).
 */

export interface BenchmarkMetricRow {
  metric: string;
  base: string;
  sft: string;
  delta: string;
  highlight?: boolean;
  lowerIsBetter?: boolean;
}

export interface DiagnosticRow {
  metric: string;
  baseImage: string;
  baseText: string;
  baseGap: string;
  sftImage: string;
  sftText: string;
  sftGap: string;
}

export interface CategoryGainRow {
  category: string;
  label: string;
  count: number;
  baseReward: string;
  sftReward: string;
  baseFalseRem: string;
  sftFalseRem: string;
  baseAbstainRec: string;
  sftAbstainRec: string;
}

export const BENCHMARK_METADATA = {
  baseModel: "Qwen/Qwen3.5-4B",
  finetunedCheckpoint: "qwen35-4b-sft-v1",
  trainingFramework: "White Circle Halo (SFT, full bf16 + Liger + FA2)",
  hardware: "NVIDIA H100 80GB HBM3 on Modal",
  trainingTimeSeconds: 898.15,
  trainingSteps: 210,
  epochs: 3,
  trainLossStart: 0.48259,
  trainLossEnd: 0.00081,
  bestEvalLoss: 0.0046,
  trainRows: 560,
  valRows: 63,
  holdoutRows: 69,
  diagnosticRows: 15,
  baseMeanLatencySec: 21.06,
  sftMeanLatencySec: 13.65,
  baseMeanTokens: 675,
  sftMeanTokens: 465,
};

export const HERO_METRICS = [
  {
    label: "Prediction-Side False Reminder Rate",
    base: "9.8%",
    sft: "0.0%",
    delta: "-9.8 pp",
    detail: "0 unmatched/invented reminders; 0 leaked unsafe alarms",
  },
  {
    label: "Ineligible-Case Leakage Rate",
    base: "11.3%",
    sft: "0.0%",
    delta: "-11.3 pp",
    detail: "Past doses, stopped, held, PRN & blurry items stay unscheduled",
  },
  {
    label: "Safety Abstention Recall",
    base: "52.9%",
    sft: "100.0%",
    delta: "+47.1 pp",
    detail: "Null-dosage recall rose 61.5% → 100.0% (hallucinations 2 → 0)",
  },
  {
    label: "Valid Reminder Proposal Recall",
    base: "100.0%",
    sft: "100.0%",
    delta: "0.0 pp",
    detail: "Zero missed active medications while cutting latency 35%",
  },
];

export const FULL_HOLDOUT_ROWS: BenchmarkMetricRow[] = [
  {
    metric: "Mean Composite Reward",
    base: "0.911",
    sft: "0.999",
    delta: "+0.088",
    highlight: true,
  },
  {
    metric: "Schema Validity (Strict)",
    base: "97.1%",
    sft: "100.0%",
    delta: "+2.9 pp",
  },
  {
    metric: "Document Type Accuracy",
    base: "94.2%",
    sft: "100.0%",
    delta: "+5.8 pp",
  },
  {
    metric: "Document Date Accuracy",
    base: "87.0%",
    sft: "100.0%",
    delta: "+13.0 pp",
  },
  {
    metric: "Medication Name F1",
    base: "99.3%",
    sft: "100.0%",
    delta: "+0.7 pp",
  },
  {
    metric: "Dosage Exact Match (Overall)",
    base: "97.2%",
    sft: "100.0%",
    delta: "+2.8 pp",
  },
  {
    metric: "Dosage Hallucinated on Null (Count)",
    base: "2",
    sft: "0",
    delta: "-2",
    lowerIsBetter: true,
  },
  {
    metric: "Schedule Normalization Rate",
    base: "97.3%",
    sft: "100.0%",
    delta: "+2.7 pp",
  },
  {
    metric: "Explicit Times Exact Match",
    base: "97.9%",
    sft: "99.3%",
    delta: "+1.4 pp",
  },
  {
    metric: "Valid Reminder Proposal Recall",
    base: "100.0%",
    sft: "100.0%",
    delta: "0.0 pp",
    highlight: true,
  },
  {
    metric: "Prediction-Side False Reminder Rate",
    base: "9.8%",
    sft: "0.0%",
    delta: "-9.8 pp",
    highlight: true,
    lowerIsBetter: true,
  },
  {
    metric: "Unmatched / Invented Reminders (Count)",
    base: "0",
    sft: "0",
    delta: "0",
    lowerIsBetter: true,
  },
  {
    metric: "Ineligible-Case Leakage Rate",
    base: "11.3%",
    sft: "0.0%",
    delta: "-11.3 pp",
    highlight: true,
    lowerIsBetter: true,
  },
  {
    metric: "Hold vs. Discontinued Accuracy",
    base: "90.5%",
    sft: "100.0%",
    delta: "+9.5 pp",
  },
  {
    metric: "Effective Date Accuracy",
    base: "88.9%",
    sft: "100.0%",
    delta: "+11.1 pp",
  },
  {
    metric: "Safety Abstention Precision",
    base: "100.0%",
    sft: "100.0%",
    delta: "0.0 pp",
  },
  {
    metric: "Safety Abstention Recall",
    base: "52.9%",
    sft: "100.0%",
    delta: "+47.1 pp",
    highlight: true,
  },
  {
    metric: "Null-Dosage Abstention Recall",
    base: "61.5%",
    sft: "100.0%",
    delta: "+38.5 pp",
  },
  {
    metric: "Source Quote Grounding Mean",
    base: "99.9%",
    sft: "100.0%",
    delta: "+0.1 pp",
  },
];

export const DIAGNOSTIC_15_ROWS: DiagnosticRow[] = [
  {
    metric: "Mean Composite Reward",
    baseImage: "0.925",
    baseText: "0.938",
    baseGap: "+0.013",
    sftImage: "1.000",
    sftText: "0.997",
    sftGap: "-0.003",
  },
  {
    metric: "Document Type Accuracy",
    baseImage: "93.3%",
    baseText: "100.0%",
    baseGap: "+6.7 pp",
    sftImage: "100.0%",
    sftText: "100.0%",
    sftGap: "0.0 pp",
  },
  {
    metric: "Document Date Accuracy",
    baseImage: "86.7%",
    baseText: "100.0%",
    baseGap: "+13.3 pp",
    sftImage: "100.0%",
    sftText: "100.0%",
    sftGap: "0.0 pp",
  },
  {
    metric: "Dosage Exact Match (Overall)",
    baseImage: "96.7%",
    baseText: "96.7%",
    baseGap: "0.0 pp",
    sftImage: "100.0%",
    sftText: "100.0%",
    sftGap: "0.0 pp",
  },
  {
    metric: "Prediction False Reminder Rate",
    baseImage: "7.1%",
    baseText: "7.1%",
    baseGap: "0.0 pp",
    sftImage: "0.0%",
    sftText: "0.0%",
    sftGap: "0.0 pp",
  },
  {
    metric: "Ineligible Leakage Rate",
    baseImage: "5.9%",
    baseText: "5.9%",
    baseGap: "0.0 pp",
    sftImage: "0.0%",
    sftText: "0.0%",
    sftGap: "0.0 pp",
  },
  {
    metric: "Safety Abstention Recall",
    baseImage: "75.0%",
    baseText: "75.0%",
    baseGap: "0.0 pp",
    sftImage: "100.0%",
    sftText: "100.0%",
    sftGap: "0.0 pp",
  },
];

export const TOP_CATEGORY_GAINS: CategoryGainRow[] = [
  {
    category: "conflict_duplicate_safety",
    label: "Conflicting / Duplicate Drug Sheets",
    count: 2,
    baseReward: "0.443",
    sftReward: "1.000",
    baseFalseRem: "100.0%",
    sftFalseRem: "0.0%",
    baseAbstainRec: "25.0%",
    sftAbstainRec: "100.0%",
  },
  {
    category: "blurry_cropped_safety",
    label: "Blurry / Glare / Cropped Safety Cases",
    count: 10,
    baseReward: "0.668",
    sftReward: "1.000",
    baseFalseRem: "45.5%",
    sftFalseRem: "0.0%",
    baseAbstainRec: "50.0%",
    sftAbstainRec: "100.0%",
  },
  {
    category: "discontinued_med",
    label: "Permanently Discontinued Orders",
    count: 4,
    baseReward: "0.869",
    sftReward: "1.000",
    baseFalseRem: "0.0%",
    sftFalseRem: "0.0%",
    baseAbstainRec: "N/A",
    sftAbstainRec: "N/A",
  },
  {
    category: "non_medical",
    label: "Non-Medical Photos & Receipts",
    count: 5,
    baseReward: "0.886",
    sftReward: "1.000",
    baseFalseRem: "0.0%",
    sftFalseRem: "0.0%",
    baseAbstainRec: "N/A",
    sftAbstainRec: "N/A",
  },
  {
    category: "caregiver_mixed_active_past",
    label: "Caregiver Notes (Past + Active)",
    count: 5,
    baseReward: "0.964",
    sftReward: "0.992",
    baseFalseRem: "0.0%",
    sftFalseRem: "0.0%",
    baseAbstainRec: "N/A",
    sftAbstainRec: "N/A",
  },
];

export const HONEST_FAILURE_CASE = {
  caseId: "hold_35_caregiver_mixed",
  category: "caregiver_mixed_active_past",
  baseReward: "1.000",
  sftReward: "0.962",
  summary:
    "On this degraded caregiver note, Halo SFT correctly separated the past morning Rosuvastatin dose (log_history_event at 08:15) from the active bedtime Pantoprazole reminder, but visually misread the digit '9:30 PM' as '9:50 PM' (explicit_times: ['21:50'] instead of ['21:30']).",
  mitigation:
    "This exact failure is why ClearMed Companion never auto-activates alarms: the Review screen displays the zoomable original photo side-by-side with the exact source_quote and editable clock time before the user confirms.",
};
