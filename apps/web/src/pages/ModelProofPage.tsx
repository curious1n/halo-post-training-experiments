import {
  AlertOctagon,
  AlertTriangle,
  Award,
  CheckCircle2,
  FlaskConical,
  Loader2,
  ShieldCheck,
} from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { ActionBadge } from "../components/ActionBadge";
import {
  BENCHMARK_METADATA,
  DIAGNOSTIC_15_ROWS,
  FULL_HOLDOUT_ROWS,
  HERO_METRICS,
  HONEST_FAILURE_CASE,
  TOP_CATEGORY_GAINS,
} from "../data/benchmarkData";
import { DEMO_SAMPLES, type DemoSample } from "../data/samples";
import { compareDocumentPhoto, fetchSampleImageAsFile } from "../lib/api";
import type { ActiveDraft, CompareResponse, ProposedAction } from "../types/medical";

interface ModelProofPageProps {
  currentDraft: ActiveDraft | null;
  apiBaseUrl: string;
  apiToken: string;
  apiAuthMissing: boolean;
  autoCompareSampleId: string | null;
  onClearAutoCompare: () => void;
  onOpenApiSettings: () => void;
}

export function ModelProofPage({
  currentDraft,
  apiBaseUrl,
  apiToken,
  apiAuthMissing,
  autoCompareSampleId,
  onClearAutoCompare,
  onOpenApiSettings,
}: ModelProofPageProps) {
  const holdoutCaptionId = useId();
  const diagCaptionId = useId();
  const catCaptionId = useId();

  const [selectedSource, setSelectedSource] = useState<string>(
    currentDraft ? "current_draft" : "glare_bottle",
  );
  const [isComparing, setIsComparing] = useState(false);
  const [compareElapsed, setCompareElapsed] = useState(0);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [comparedImageUrl, setComparedImageUrl] = useState<string | null>(null);
  const [comparedLabel, setComparedLabel] = useState<string>("");
  const compareAbortRef = useRef<AbortController | null>(null);
  const lastAutoTriggeredRef = useRef<string | null>(null);

  useEffect(() => {
    if (!isComparing) return;
    const t = window.setInterval(() => setCompareElapsed((s) => s + 1), 1000);
    return () => window.clearInterval(t);
  }, [isComparing]);

  // Abort any in-flight dual-H100 comparison when leaving ModelProofPage
  useEffect(() => {
    return () => {
      compareAbortRef.current?.abort();
    };
  }, []);

  const runLiveCompare = async (sourceKey: string) => {
    if (!apiBaseUrl) {
      setCompareError(
        "Connect your Modal API endpoint in Modal API Settings before running live comparison.",
      );
      onOpenApiSettings();
      return;
    }

    compareAbortRef.current?.abort();
    const controller = new AbortController();
    compareAbortRef.current = controller;

    setIsComparing(true);
    setCompareElapsed(0);
    setCompareError(null);
    setCompareResult(null);

    try {
      let file: Blob;
      let fileName: string;
      let previewUrl: string;
      let label: string;

      if (sourceKey === "current_draft" && currentDraft) {
        file = currentDraft.file;
        fileName = currentDraft.fileName;
        previewUrl = currentDraft.imageUrl;
        label = `Current uploaded photo (${currentDraft.fileName})`;
      } else {
        const sample: DemoSample =
          DEMO_SAMPLES.find((s) => s.id === sourceKey) ||
          DEMO_SAMPLES.find((s) => s.id === "glare_bottle") ||
          DEMO_SAMPLES[0];
        file = await fetchSampleImageAsFile(sample.imageUrl, sample.filename);
        fileName = sample.filename;
        previewUrl = sample.imageUrl;
        label = `${sample.title} (${sample.filename})`;
      }

      if (controller.signal.aborted || compareAbortRef.current !== controller) {
        return;
      }

      setComparedImageUrl(previewUrl);
      setComparedLabel(label);

      const result = await compareDocumentPhoto(file, fileName, {
        baseUrl: apiBaseUrl,
        apiToken,
        signal: controller.signal,
      });

      if (controller.signal.aborted || compareAbortRef.current !== controller) {
        return;
      }
      setCompareResult(result);
    } catch (err) {
      if (controller.signal.aborted || compareAbortRef.current !== controller) {
        return;
      }
      setCompareError(
        err instanceof Error ? err.message : "Live comparison failed.",
      );
    } finally {
      if (compareAbortRef.current === controller) {
        setIsComparing(false);
      }
    }
  };

  useEffect(() => {
    if (!autoCompareSampleId) {
      lastAutoTriggeredRef.current = null;
      return;
    }
    if (lastAutoTriggeredRef.current === autoCompareSampleId) return;
    lastAutoTriggeredRef.current = autoCompareSampleId;
    setSelectedSource(autoCompareSampleId);
    onClearAutoCompare();
    void runLiveCompare(autoCompareSampleId);
  }, [autoCompareSampleId]);

  return (
    <div className="space-y-8">
      {/* Header */}
      <section className="space-y-2">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-lg bg-[#0F4C5C] text-white text-sm font-bold">
          <Award className="w-4 h-4" aria-hidden="true" />
          White Circle Halo Post-Training Proof on Modal H100
        </div>
        <h1
          id="main-heading"
          tabIndex={-1}
          className="text-3xl sm:text-4xl font-extrabold text-slate-900 m-0"
        >
          Base vs. Halo Fine-Tuned Model Proof
        </h1>
        <p className="text-slate-700 reading-prose m-0">
          Evaluated deterministically across{" "}
          <strong>{BENCHMARK_METADATA.holdoutRows} uncontaminated holdout cases</strong>{" "}
          (0 patient, image, or text overlap with training) using{" "}
          <strong>{BENCHMARK_METADATA.baseModel}</strong> before and after{" "}
          <strong>{BENCHMARK_METADATA.trainingFramework}</strong> on{" "}
          <strong>{BENCHMARK_METADATA.hardware}</strong> ({BENCHMARK_METADATA.trainingSteps}{" "}
          steps, {Math.round(BENCHMARK_METADATA.trainingTimeSeconds / 60)} min).
        </p>
      </section>

      {/* Hero Metric Cards */}
      <section aria-label="Headline benchmark gains">
        <ul
          className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 list-none p-0 m-0"
          role="list"
        >
          {HERO_METRICS.map((item) => (
            <li
              key={item.label}
              className="cm-card bg-white border-2 border-[#0F4C5C] rounded-2xl p-5 space-y-2"
            >
              <p className="text-sm font-bold text-slate-700 m-0">{item.label}</p>
              <div className="flex items-baseline gap-2 flex-wrap">
                <span className="text-lg font-bold text-slate-500 line-through">
                  {item.base}
                </span>
                <span className="text-3xl font-extrabold text-[#0F4C5C]">
                  {item.sft}
                </span>
                <span className="px-2 py-0.5 rounded bg-emerald-100 text-emerald-950 font-bold text-sm">
                  {item.delta}
                </span>
              </div>
              <p className="text-sm text-slate-700 m-0">{item.detail}</p>
            </li>
          ))}
        </ul>
      </section>

      {/* Live Side-by-Side Base vs. Fine-Tuned Comparison on Modal H100 */}
      <section className="cm-card bg-white border-2 border-amber-700 rounded-2xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="space-y-1">
            <h2 className="text-2xl font-extrabold text-slate-900 m-0 flex items-center gap-2">
              <FlaskConical className="w-6 h-6 text-amber-800 shrink-0" aria-hidden="true" />
              Live Side-by-Side Modal H100 Comparison
            </h2>
            <p className="text-base text-slate-700 m-0">
              Sends one photo to <code>POST /compare</code>, running untouched Base{" "}
              <code>Qwen/Qwen3.5-4B</code> and Halo SFT <code>qwen35-4b-sft-v1</code>{" "}
              concurrently on Modal H100 GPUs.
            </p>
          </div>
        </div>

        {(!apiBaseUrl || apiAuthMissing) && (
          <div className="rounded-xl border-2 border-amber-700 bg-amber-50 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-amber-950">
            <p className="text-sm font-semibold m-0">
              {!apiBaseUrl
                ? "Connect your Modal API endpoint to run live Base vs. Halo SFT comparisons on H100. All benchmark tables below work offline."
                : "Your Modal API requires an Access Token. Enter it in Modal API Settings before running live compare."}
            </p>
            <button
              type="button"
              onClick={onOpenApiSettings}
              className="tap-target shrink-0 px-4 py-2 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white border-2 border-[#082B35] font-bold text-sm cursor-pointer"
            >
              {!apiBaseUrl ? "Connect Modal API" : "Enter Token"}
            </button>
          </div>
        )}

        <div className="flex flex-col sm:flex-row items-stretch sm:items-end gap-3">
          <div className="flex-1 space-y-1">
            <label
              htmlFor="compare-source-select"
              className="block text-sm font-bold text-slate-800"
            >
              Choose Photo to Compare Live
            </label>
            <select
              id="compare-source-select"
              value={selectedSource}
              onChange={(e) => setSelectedSource(e.target.value)}
              disabled={isComparing}
              className="tap-target w-full px-3.5 py-2.5 rounded-xl border-2 border-slate-600 bg-white text-slate-950 font-semibold"
            >
              {currentDraft && (
                <option value="current_draft">
                  Current Reviewed Photo: {currentDraft.fileName}
                </option>
              )}
              {DEMO_SAMPLES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.compareRecommended ? "★ Recommended: " : ""}
                  {s.title} ({s.shortTag})
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={isComparing}
            onClick={() => void runLiveCompare(selectedSource)}
            className="tap-target px-6 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] disabled:opacity-50 cursor-pointer shrink-0"
          >
            {isComparing
              ? `Running Both H100 Models (${compareElapsed}s)…`
              : "Run Live Compare on Modal"}
          </button>
        </div>

        {isComparing && (
          <div
            role="status"
            aria-live="polite"
            className="p-5 rounded-xl bg-teal-50 border-2 border-[#0F4C5C] flex flex-wrap items-center justify-between gap-3"
          >
            <div className="flex items-center gap-3">
              <Loader2 className="w-7 h-7 text-[#0F4C5C] animate-spin shrink-0" aria-hidden="true" />
              <div>
                <p className="font-bold text-slate-900 m-0">
                  Running Base vs. Halo SFT concurrently on Modal H100s… ({compareElapsed}s)
                </p>
                <p className="text-sm text-slate-700 m-0">
                  First cold call for Base + Fine-Tuned can take 25–45s while both GPU containers warm up.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                compareAbortRef.current?.abort();
                setIsComparing(false);
                setCompareError("Live comparison cancelled.");
              }}
              className="tap-target px-4 py-2 rounded-xl bg-white border-2 border-slate-600 font-bold text-slate-900 hover:bg-slate-100 cursor-pointer"
            >
              Cancel Compare
            </button>
          </div>
        )}

        {compareError && (
          <div
            role="alert"
            className="p-4 rounded-xl bg-red-50 border-2 border-red-700 text-red-950 font-semibold"
          >
            {compareError}
          </div>
        )}

        {compareResult && (
          <div className="space-y-5 pt-2 border-t-2 border-slate-200">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                {comparedImageUrl && (
                  <img
                    src={comparedImageUrl}
                    alt={`Compared document: ${comparedLabel}`}
                    className="w-20 h-20 object-cover rounded-lg border-2 border-slate-400"
                  />
                )}
                <div>
                  <p className="font-bold text-slate-900 m-0">{comparedLabel}</p>
                  <p className="text-sm text-slate-700 m-0">
                    Total concurrent latency:{" "}
                    <strong>
                      {(compareResult.comparison.total_latency_ms / 1000).toFixed(1)}s
                    </strong>{" "}
                    · Action differences:{" "}
                    <strong>
                      {compareResult.comparison.action_differences.length}
                    </strong>
                  </p>
                </div>
              </div>
            </div>

            {/* Action Differences Highlight */}
            {compareResult.comparison.action_differences.length > 0 ? (
              <div className="rounded-xl bg-amber-50 border-2 border-amber-700 p-4 space-y-2.5">
                <h3 className="text-lg font-extrabold text-amber-950 m-0">
                  Key Clinical &amp; Safety Differences Detected
                </h3>
                <ul className="space-y-2 list-none p-0 m-0" role="list">
                  {compareResult.comparison.action_differences.map((diff, i) => (
                    <li
                      key={`${diff.medication}-${i}`}
                      className="bg-white border border-amber-400 rounded-xl p-3 space-y-1"
                    >
                      <p className="font-bold text-slate-950 m-0">
                        {diff.medication}{" "}
                        <span className="text-sm font-semibold text-amber-900">
                          (changed: {diff.changed_fields.join(", ")})
                        </span>
                      </p>
                      <p className="text-sm text-slate-800 m-0">
                        <strong>Base:</strong>{" "}
                        {diff.base_action || "none"} (dosage:{" "}
                        {diff.base_dosage ?? "null"}) →{" "}
                        <strong>Halo SFT:</strong>{" "}
                        {diff.finetuned_action || "none"} (dosage:{" "}
                        {diff.finetuned_dosage ?? "null"})
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <div className="rounded-xl bg-emerald-50 border-2 border-emerald-700 p-4 text-emerald-950 font-semibold flex items-center gap-2">
                <CheckCircle2 className="w-5 h-5 shrink-0" aria-hidden="true" />
                Both models agreed on medication actions for this photo. Try the Glare-Obscured
                Pill Bottle to see Base hallucinate a dose while Halo SFT safely abstains!
              </div>
            )}

            {/* Side-by-side output cards */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {(["base", "finetuned"] as const).map((variant) => {
                const res = compareResult[variant];
                const isFt = variant === "finetuned";
                return (
                  <div
                    key={variant}
                    className={`rounded-2xl border-2 p-4 space-y-3 ${
                      isFt
                        ? "border-[#0F4C5C] bg-teal-50/40"
                        : "border-slate-500 bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <h3 className="text-lg font-extrabold text-slate-900 m-0">
                        {isFt
                          ? "Halo Fine-Tuned (qwen35-4b-sft-v1)"
                          : "Untouched Base (Qwen/Qwen3.5-4B)"}
                      </h3>
                      {res && (
                        <span className="text-sm font-bold px-2.5 py-0.5 rounded bg-white border border-slate-400">
                          {(res.metadata.inference_latency_ms / 1000).toFixed(1)}s ·{" "}
                          {res.validation.schema_valid ? "Schema Valid" : "Schema Invalid"}
                        </span>
                      )}
                    </div>

                    {compareResult.errors[variant] && (
                      <p className="text-red-800 font-bold m-0">
                        {compareResult.errors[variant]}
                      </p>
                    )}

                    {res?.record && (
                      <>
                        <p className="text-sm font-semibold text-slate-800 m-0">
                          Type: <strong>{res.record.document_type}</strong> · Date:{" "}
                          <strong>{res.record.document_date || "null"}</strong>
                        </p>
                        <p className="text-sm text-slate-800 m-0">
                          {res.record.elderly_summary}
                        </p>
                        {res.record.medications.length === 0 ? (
                          <p className="text-sm font-bold text-slate-700 m-0">
                            0 medications extracted.
                          </p>
                        ) : (
                          <ul className="space-y-2 list-none p-0 m-0" role="list">
                            {res.record.medications.map((m, mi) => (
                              <li
                                key={mi}
                                className="bg-white border border-slate-300 rounded-xl p-3 space-y-1.5"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="font-bold text-slate-950">
                                    {m.name} — dosage:{" "}
                                    <code>{m.dosage ?? "null"}</code>
                                  </span>
                                  <ActionBadge action={m.proposed_action as ProposedAction} />
                                </div>
                                <p className="text-xs text-slate-700 font-mono m-0">
                                  “{m.source_quote}”
                                </p>
                              </li>
                            ))}
                          </ul>
                        )}
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Honest Remaining Real Failure Spotlight */}
      <section className="cm-card bg-rose-50 border-2 border-rose-800 rounded-2xl p-5 sm:p-6 space-y-3 text-rose-950">
        <div className="flex items-start gap-3">
          <AlertOctagon className="w-7 h-7 text-rose-800 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1.5">
            <h2 className="text-xl font-extrabold m-0">
              Honest Remaining Real Failure (1 / 69 Holdout Cases)
            </h2>
            <p className="text-sm font-bold m-0">
              Case <code>{HONEST_FAILURE_CASE.caseId}</code> (
              {HONEST_FAILURE_CASE.category}) · Base{" "}
              <strong>{HONEST_FAILURE_CASE.baseReward}</strong> → Halo SFT{" "}
              <strong>{HONEST_FAILURE_CASE.sftReward}</strong>
            </p>
            <p className="m-0 reading-prose">{HONEST_FAILURE_CASE.summary}</p>
            <p className="m-0 font-semibold reading-prose flex items-start gap-2 pt-1">
              <ShieldCheck className="w-5 h-5 text-rose-900 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{HONEST_FAILURE_CASE.mitigation}</span>
            </p>
          </div>
        </div>
      </section>

      {/* Full 69-Case Uncontaminated Holdout Table (Responsive Accessible Table) */}
      <section className="space-y-3">
        <div
          tabIndex={0}
          role="region"
          aria-labelledby={holdoutCaptionId}
          className="table-wrapper"
        >
          <table className="cm-table">
            <caption id={holdoutCaptionId}>
              Full 69-Case Uncontaminated Holdout Benchmark (End-to-End VLM on Image)
            </caption>
            <thead>
              <tr>
                <th scope="col">Metric</th>
                <th scope="col">Base (Qwen3.5-4B)</th>
                <th scope="col">Halo SFT (qwen35-4b-sft-v1)</th>
                <th scope="col">Delta (SFT − Base)</th>
              </tr>
            </thead>
            <tbody>
              {FULL_HOLDOUT_ROWS.map((row) => (
                <tr key={row.metric} className={row.highlight ? "row-highlight" : ""}>
                  <th scope="row">{row.metric}</th>
                  <td data-label="Base (Qwen3.5-4B)">{row.base}</td>
                  <td data-label="Halo SFT" className="font-bold text-[#0F4C5C]">
                    {row.sft}
                  </td>
                  <td data-label="Delta" className="font-bold">
                    {row.delta}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 15-Photo Image vs. Verified Transcription Diagnostic */}
      <section className="space-y-3">
        <div
          tabIndex={0}
          role="region"
          aria-labelledby={diagCaptionId}
          className="table-wrapper"
        >
          <table className="cm-table">
            <caption id={diagCaptionId}>
              15-Photo Diagnostic Slice — VLM-on-Image vs. VLM-on-Verified-Transcription
            </caption>
            <thead>
              <tr>
                <th scope="col">Metric</th>
                <th scope="col">Base Image</th>
                <th scope="col">Base Text</th>
                <th scope="col">SFT Image</th>
                <th scope="col">SFT Text</th>
              </tr>
            </thead>
            <tbody>
              {DIAGNOSTIC_15_ROWS.map((row) => (
                <tr key={row.metric}>
                  <th scope="row">{row.metric}</th>
                  <td data-label="Base Image">{row.baseImage}</td>
                  <td data-label="Base Text">{row.baseText}</td>
                  <td data-label="SFT Image" className="font-bold text-[#0F4C5C]">
                    {row.sftImage}
                  </td>
                  <td data-label="SFT Text">{row.sftText}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-sm text-slate-700 m-0 flex items-start gap-2 bg-slate-100 border border-slate-300 rounded-xl p-3.5">
          <AlertTriangle className="w-5 h-5 text-amber-800 shrink-0 mt-0.5" aria-hidden="true" />
          <span>
            <strong>Honest Provenance Note:</strong> These 15 diagnostic captures are
            heavily camera-degraded simulated phone photos (perspective warp, countertop
            backdrop, shadows, fold crease, glare/blur/crop) paired with verified
            transcriptions, since no physical human-taken phone photos were placed under{" "}
            <code>data/raw/real_photos/</code> at eval time.
          </span>
        </p>
      </section>

      {/* Top Per-Category Gains */}
      <section className="space-y-3">
        <div
          tabIndex={0}
          role="region"
          aria-labelledby={catCaptionId}
          className="table-wrapper"
        >
          <table className="cm-table">
            <caption id={catCaptionId}>
              Hardest Safety &amp; Clinical Categories (Base vs. Halo SFT)
            </caption>
            <thead>
              <tr>
                <th scope="col">Category</th>
                <th scope="col">Cases</th>
                <th scope="col">Base Reward</th>
                <th scope="col">SFT Reward</th>
                <th scope="col">Base False Rem</th>
                <th scope="col">SFT False Rem</th>
              </tr>
            </thead>
            <tbody>
              {TOP_CATEGORY_GAINS.map((row) => (
                <tr key={row.category}>
                  <th scope="row">{row.label}</th>
                  <td data-label="Cases">{row.count}</td>
                  <td data-label="Base Reward">{row.baseReward}</td>
                  <td data-label="SFT Reward" className="font-bold text-[#0F4C5C]">
                    {row.sftReward}
                  </td>
                  <td data-label="Base False Rem">{row.baseFalseRem}</td>
                  <td data-label="SFT False Rem" className="font-bold text-emerald-800">
                    {row.sftFalseRem}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
