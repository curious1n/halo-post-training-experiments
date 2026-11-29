import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  FileText,
  FlaskConical,
  Loader2,
  Server,
  Sparkles,
  Upload,
} from "lucide-react";
import { useEffect, useId, useRef, useState, type DragEvent } from "react";
import { DEMO_SAMPLES, type DemoSample } from "../data/samples";
import { computeBlobSha256, fetchSampleImageAsFile } from "../lib/api";
import { formatIsoDateFriendly } from "../lib/schedule";
import { findDuplicateDocumentByHash } from "../lib/storage";
import type {
  ModelVariant,
  PersistedAppState,
  SavedDocument,
} from "../types/medical";

interface AddPhotoPageProps {
  state: PersistedAppState;
  isAnalyzing: boolean;
  analyzeElapsedSec: number;
  analyzeError: string | null;
  selectedModel: ModelVariant;
  apiConfigured: boolean;
  apiAuthMissing: boolean;
  onSelectModel: (model: ModelVariant) => void;
  onAnalyzeFile: (
    file: File,
    duplicateOf: SavedDocument | null,
    sha256: string,
  ) => Promise<void>;
  onCancelAnalyze: () => void;
  onSeedStarterRegimen: () => void;
  onGoToToday: () => void;
  onCompareSample: (sample: DemoSample) => void;
  onOpenApiSettings: () => void;
}

export function AddPhotoPage({
  state,
  isAnalyzing,
  analyzeElapsedSec,
  analyzeError,
  selectedModel,
  apiConfigured,
  apiAuthMissing,
  onSelectModel,
  onAnalyzeFile,
  onCancelAnalyze,
  onSeedStarterRegimen,
  onGoToToday,
  onCompareSample,
  onOpenApiSettings,
}: AddPhotoPageProps) {
  const cameraInputId = useId();
  const fileInputId = useId();
  const cameraRef = useRef<HTMLInputElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const [dragActive, setDragActive] = useState(false);
  const [pendingDuplicate, setPendingDuplicate] = useState<{
    file: File;
    sha256: string;
    existing: SavedDocument;
  } | null>(null);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [seededNotice, setSeededNotice] = useState(false);

  useEffect(() => {
    if (!isAnalyzing) {
      setLoadingSampleId(null);
    }
  }, [isAnalyzing]);

  const handleSelectedFile = async (file: File | null | undefined) => {
    if (!file) return;
    setPendingDuplicate(null);
    const sha256 = await computeBlobSha256(file);
    const existing = sha256 ? findDuplicateDocumentByHash(state, sha256) : null;
    if (existing) {
      setLoadingSampleId(null);
      setPendingDuplicate({ file, sha256, existing });
      return;
    }
    await onAnalyzeFile(file, null, sha256);
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      await handleSelectedFile(dropped);
    }
  };

  const handleSampleClick = async (sample: DemoSample) => {
    if (isAnalyzing) return;
    setLoadingSampleId(sample.id);
    try {
      const file = await fetchSampleImageAsFile(sample.imageUrl, sample.filename);
      await handleSelectedFile(file);
    } catch {
      setLoadingSampleId(null);
    }
  };

  const activeCount = state.reminders.filter((r) => r.state === "active").length;

  return (
    <div className="space-y-8">
      <section className="space-y-2">
        <h1
          id="main-heading"
          tabIndex={-1}
          className="text-3xl sm:text-4xl font-extrabold text-slate-900 tracking-tight m-0"
        >
          Scan Your Medical Paperwork
        </h1>
        <p className="text-slate-700 reading-prose m-0">
          Take a clear photo of a prescription, hospital discharge page, pill
          bottle, or caregiver note. We will read it in plain language and let
          you check every medicine before turning on any reminders.
        </p>
      </section>

      {/* Bring-Your-Own Modal API Callout when unconfigured or missing auth token */}
      {(!apiConfigured || apiAuthMissing) && (
        <section
          role="region"
          aria-label="Modal API connection required"
          className="rounded-2xl border-2 border-amber-700 bg-amber-50 p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 text-amber-950"
        >
          <div className="space-y-1">
            <h2 className="text-lg font-extrabold m-0 flex items-center gap-2">
              <Server className="w-5 h-5 text-amber-800 shrink-0" aria-hidden="true" />
              {!apiConfigured
                ? "Connect Your Modal API Endpoint to Scan Live"
                : "API Access Token Required"}
            </h2>
            <p className="text-base m-0 reading-prose">
              {!apiConfigured
                ? "To keep GPU inference on each user's own Modal account, live scanning requires connecting your Modal endpoint URL (and optional access token). You can still browse Model Proof benchmarks and Today's demo offline."
                : "Your connected Modal endpoint has API_AUTH_TOKEN enabled. Enter your Bearer access token in Modal API Settings before scanning."}
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenApiSettings}
            className="tap-target shrink-0 px-5 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white border-2 border-[#082B35] font-bold cursor-pointer"
          >
            {!apiConfigured ? "Connect Modal API" : "Enter Access Token"}
          </button>
        </section>
      )}

      {/* Primary Camera + Upload Card */}
      <section className="cm-card bg-white border-2 border-slate-400 rounded-2xl p-5 sm:p-7 space-y-5 shadow-xs">
        {isAnalyzing ? (
          <div
            role="status"
            aria-live="polite"
            className="py-8 px-4 text-center space-y-4 bg-teal-50/70 border-2 border-[#0F4C5C] rounded-xl"
          >
            <Loader2
              className="w-12 h-12 text-[#0F4C5C] animate-spin mx-auto"
              aria-hidden="true"
            />
            <div className="space-y-1.5">
              <h2 className="text-2xl font-bold text-slate-900 m-0">
                Reading your photo carefully…
              </h2>
              <p className="text-slate-800 m-0">
                Running{" "}
                <strong>
                  {selectedModel === "finetuned"
                    ? "Halo Fine-Tuned Qwen3.5-4B"
                    : "Base Qwen3.5-4B"}
                </strong>{" "}
                on Modal H100 · Elapsed: <strong>{analyzeElapsedSec}s</strong>
              </p>
              <p className="text-base text-slate-700 max-w-xl mx-auto m-0">
                {analyzeElapsedSec < 12
                  ? "Checking medication names, doses, meal timing, holds, and safety flags."
                  : "Waking up the Modal H100 GPU container — the first scan can take 20–40 seconds, then subsequent scans are much faster."}
              </p>
            </div>
            <button
              type="button"
              onClick={onCancelAnalyze}
              className="tap-target px-5 py-2.5 rounded-xl bg-white border-2 border-slate-600 text-slate-900 font-bold hover:bg-slate-100 cursor-pointer"
            >
              Cancel Scan
            </button>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Mobile Camera Capture */}
              <div>
                <input
                  ref={cameraRef}
                  id={cameraInputId}
                  type="file"
                  accept="image/*"
                  capture="environment"
                  tabIndex={-1}
                  aria-hidden="true"
                  className="visually-hidden"
                  onChange={(e) => {
                    void handleSelectedFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  onClick={() => cameraRef.current?.click()}
                  className="tap-target w-full h-full min-h-36 p-6 rounded-2xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white border-2 border-[#082B35] flex flex-col items-center justify-center gap-3 text-center cursor-pointer shadow-sm"
                >
                  <Camera className="w-10 h-10 shrink-0" aria-hidden="true" />
                  <span className="text-xl font-bold">Take Photo with Camera</span>
                  <span className="text-base text-teal-100">
                    Best on phone or tablet rear camera
                  </span>
                </button>
              </div>

              {/* Dropzone / File Upload */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => void handleDrop(e)}
                className={`rounded-2xl border-2 border-dashed p-6 flex flex-col items-center justify-center gap-3 text-center transition-colors ${
                  dragActive
                    ? "border-[#0F4C5C] bg-teal-50"
                    : "border-slate-500 bg-slate-50"
                }`}
              >
                <input
                  ref={fileRef}
                  id={fileInputId}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  tabIndex={-1}
                  aria-hidden="true"
                  className="visually-hidden"
                  onChange={(e) => {
                    void handleSelectedFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <Upload className="w-10 h-10 text-[#0F4C5C]" aria-hidden="true" />
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="tap-target px-6 py-3 rounded-xl bg-white hover:bg-slate-100 text-slate-900 border-2 border-slate-700 font-bold text-lg cursor-pointer"
                >
                  Choose Photo from Device
                </button>
                <p className="text-sm text-slate-700 m-0">
                  Or drag and drop a PNG, JPEG, or WEBP photo here (up to 15 MB)
                </p>
              </div>
            </div>

            {/* Duplicate Upload Early Warning */}
            {pendingDuplicate && (
              <div
                role="alert"
                className="rounded-xl border-2 border-amber-700 bg-amber-50 p-5 space-y-3 text-amber-950"
              >
                <div className="flex items-start gap-3">
                  <AlertTriangle
                    className="w-7 h-7 text-amber-800 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <div className="space-y-1">
                    <h2 className="text-xl font-bold m-0">
                      Duplicate Photo Detected
                    </h2>
                    <p className="m-0 reading-prose">
                      You already scanned and saved{" "}
                      <strong>{pendingDuplicate.existing.fileName}</strong> on{" "}
                      <strong>
                        {formatIsoDateFriendly(
                          pendingDuplicate.existing.scannedAt.slice(0, 10),
                        )}
                      </strong>
                      . Scanning it again will not silently duplicate your active
                      reminders.
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button
                    type="button"
                    onClick={() => {
                      setPendingDuplicate(null);
                      onGoToToday();
                    }}
                    className="tap-target px-5 py-2.5 rounded-xl bg-[#0F4C5C] text-white font-bold border-2 border-[#082B35] cursor-pointer"
                  >
                    Go to Today & History
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const dup = pendingDuplicate;
                      setPendingDuplicate(null);
                      void onAnalyzeFile(dup.file, dup.existing, dup.sha256);
                    }}
                    className="tap-target px-5 py-2.5 rounded-xl bg-white text-slate-900 font-bold border-2 border-slate-600 hover:bg-slate-100 cursor-pointer"
                  >
                    Scan & Review Draft Again
                  </button>
                </div>
              </div>
            )}

            {/* API Error Banner */}
            {analyzeError && (
              <div
                role="alert"
                className="rounded-xl border-2 border-red-700 bg-red-50 p-4 text-red-950 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
              >
                <div className="flex items-start gap-3">
                  <AlertTriangle
                    className="w-6 h-6 text-red-800 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <div className="space-y-1">
                    <p className="font-bold m-0">Could not read that photo</p>
                    <p className="m-0">{analyzeError}</p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onOpenApiSettings}
                  className="tap-target shrink-0 px-4 py-2 rounded-xl bg-white hover:bg-red-100 text-red-950 border-2 border-red-800 font-bold text-sm cursor-pointer"
                >
                  Open API Settings
                </button>
              </div>
            )}

            {/* Subtle Model Selector for Evaluators */}
            <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-base text-slate-800">
                <Sparkles className="w-5 h-5 text-[#0F4C5C] shrink-0" aria-hidden="true" />
                <span className="font-semibold">Model on Modal H100:</span>
              </div>
              <div
                className="inline-flex flex-wrap gap-2"
                role="group"
                aria-label="Choose Modal model variant"
              >
                <button
                  type="button"
                  aria-pressed={selectedModel === "finetuned"}
                  onClick={() => onSelectModel("finetuned")}
                  className={`tap-target px-4 py-2 rounded-xl font-bold text-base border-2 cursor-pointer ${
                    selectedModel === "finetuned"
                      ? "bg-[#0F4C5C] text-white border-[#082B35]"
                      : "bg-white text-slate-900 border-slate-400 hover:bg-slate-100"
                  }`}
                >
                  Fine-Tuned (Halo SFT · Recommended)
                </button>
                <button
                  type="button"
                  aria-pressed={selectedModel === "base"}
                  onClick={() => onSelectModel("base")}
                  className={`tap-target px-4 py-2 rounded-xl font-bold text-base border-2 cursor-pointer ${
                    selectedModel === "base"
                      ? "bg-slate-900 text-white border-slate-950"
                      : "bg-white text-slate-900 border-slate-400 hover:bg-slate-100"
                  }`}
                >
                  Untouched Base Qwen3.5-4B
                </button>
              </div>
            </div>
          </>
        )}
      </section>

      {/* Judge / Demo Helper for Regimen Reconciliation */}
      {activeCount === 0 && (
        <section className="rounded-2xl border-2 border-teal-700/60 bg-teal-50/70 p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-lg font-bold text-slate-900 m-0 flex items-center gap-2">
              <FileText className="w-5 h-5 text-[#0F4C5C]" aria-hidden="true" />
              Want to test Hold → Pause &amp; Stop → Discontinue reconciliation?
            </h2>
            <p className="text-base text-slate-800 m-0 reading-prose">
              Load 2 starter active medications (Jardiance 25 mg &amp; Glipizide 10 mg)
              into Today first, then scan the <strong>Hospital Discharge Summary</strong> below.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              onSeedStarterRegimen();
              setSeededNotice(true);
            }}
            className="tap-target shrink-0 px-5 py-3 rounded-xl bg-white hover:bg-teal-100 text-[#0F4C5C] border-2 border-[#0F4C5C] font-bold cursor-pointer"
          >
            Load Starter Regimen
          </button>
        </section>
      )}

      {seededNotice && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-xl border-2 border-emerald-700 bg-emerald-50 p-4 text-emerald-950 flex items-center gap-3 font-semibold"
        >
          <CheckCircle2 className="w-6 h-6 text-emerald-800 shrink-0" aria-hidden="true" />
          <span>
            Added Jardiance 25 mg &amp; Glipizide 10 mg to Today. Now scan the Hospital
            Discharge Summary below to see automatic Pause &amp; Discontinue reconciliation.
          </span>
        </div>
      )}

      {/* 1-Click Bundled US Demo Samples */}
      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="text-2xl font-bold text-slate-900 m-0">
            Try a Sample US Medical Document (1-Click)
          </h2>
          <p className="text-slate-700 m-0">
            Fictional US paperwork from our uncontaminated holdout evaluation — sent live
            to our Modal H100 endpoint.
          </p>
        </div>

        <ul
          className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 list-none p-0 m-0"
          role="list"
        >
          {DEMO_SAMPLES.map((sample) => (
            <li
              key={sample.id}
              className="cm-card bg-white border-2 border-slate-400 rounded-2xl overflow-hidden flex flex-col justify-between"
            >
              <div>
                <div className="relative bg-slate-100 border-b-2 border-slate-200 aspect-[4/3] overflow-hidden">
                  <img
                    src={sample.imageUrl}
                    alt={`Sample document preview: ${sample.title}`}
                    loading="lazy"
                    className="w-full h-full object-cover object-top"
                  />
                  <span className="absolute top-3 left-3 px-3 py-1 rounded-lg bg-slate-900/90 text-white text-sm font-bold">
                    {sample.shortTag}
                  </span>
                </div>
                <div className="p-4 space-y-2">
                  <h3 className="text-lg font-bold text-slate-900 m-0">
                    {sample.title}
                  </h3>
                  <p className="text-base text-slate-700 m-0">
                    {sample.description}
                  </p>
                  <p className="text-sm font-semibold text-[#0F4C5C] m-0">
                    {sample.highlights}
                  </p>
                </div>
              </div>

              <div className="p-4 pt-0 flex flex-col gap-2">
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => void handleSampleClick(sample)}
                  className="tap-target w-full px-4 py-3 rounded-xl bg-[#0F4C5C] hover:bg-[#0A3642] text-white font-bold border-2 border-[#082B35] disabled:opacity-50 cursor-pointer"
                >
                  {loadingSampleId === sample.id
                    ? "Scanning…"
                    : `Scan ${sample.shortTag}`}
                </button>
                {sample.compareRecommended && (
                  <button
                    type="button"
                    disabled={isAnalyzing}
                    onClick={() => onCompareSample(sample)}
                    className="tap-target w-full px-4 py-2.5 rounded-xl bg-amber-50 hover:bg-amber-100 text-amber-950 font-bold border-2 border-amber-700 disabled:opacity-50 cursor-pointer inline-flex items-center justify-center gap-2 text-base"
                  >
                    <FlaskConical className="w-5 h-5 shrink-0" aria-hidden="true" />
                    Compare Base vs. Fine-Tuned Live
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
