import {
  Activity,
  Camera,
  CheckSquare,
  ClipboardCheck,
  FlaskConical,
  HeartPulse,
  Settings,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiSettingsDialog } from "./components/ApiSettingsDialog";
import type { DemoSample } from "./data/samples";
import {
  analyzeDocumentPhoto,
  fetchApiHealth,
  loadApiToken,
  normalizeBaseUrl,
  saveApiToken,
} from "./lib/api";
import { scheduleTodayBrowserNotifications } from "./lib/reminders";
import { getLocalDateIso } from "./lib/schedule";
import { isSpeechSupported, speakPlainText, stopSpeaking } from "./lib/speech";
import {
  type ConfirmedDraftDecision,
  applyConfirmedDraftToState,
  createInitialState,
  findDuplicateDocumentByHash,
  loadAppState,
  resumePausedReminderInState,
  saveAppState,
  seedSampleActiveRegimen,
  toggleTakenInState,
} from "./lib/storage";
import { AddPhotoPage } from "./pages/AddPhotoPage";
import { ModelProofPage } from "./pages/ModelProofPage";
import { ReviewPage } from "./pages/ReviewPage";
import { TodayPage } from "./pages/TodayPage";
import type {
  ActiveDraft,
  HealthResponse,
  ModelVariant,
  PersistedAppState,
  SavedDocument,
} from "./types/medical";

type ScreenKey = "add" | "review" | "today" | "proof";

const SCREEN_TITLES: Record<ScreenKey, string> = {
  add: "Add Photo | ClearMed Companion",
  review: "Review Paperwork | ClearMed Companion",
  today: "Today's Medications | ClearMed Companion",
  proof: "Model Proof (Halo SFT on Modal) | ClearMed Companion",
};

export function App() {
  const [screen, setScreen] = useState<ScreenKey>("add");
  const [state, setState] = useState<PersistedAppState>(createInitialState);
  const stateRef = useRef<PersistedAppState>(state);
  const userMutatedBeforeHydrateRef = useRef(false);
  const [hydrated, setHydrated] = useState(false);

  const [selectedModel, setSelectedModel] = useState<ModelVariant>("finetuned");
  const [activeDraft, setActiveDraft] = useState<ActiveDraft | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analyzeElapsedSec, setAnalyzeElapsedSec] = useState(0);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);

  const [apiHealth, setApiHealth] = useState<HealthResponse | null>(null);
  const [apiHealthError, setApiHealthError] = useState(false);
  const [apiSettingsOpen, setApiSettingsOpen] = useState(false);
  const [apiToken, setApiToken] = useState<string>(() => loadApiToken().token);
  const [rememberToken, setRememberToken] = useState<boolean>(
    () => loadApiToken().remember,
  );

  const [isSpeaking, setIsSpeaking] = useState(false);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const [autoCompareSampleId, setAutoCompareSampleId] = useState<string | null>(
    null,
  );

  const apiBaseUrl = normalizeBaseUrl(state.preferences.apiBaseUrlOverride);
  const apiConfigured = Boolean(apiBaseUrl);
  const apiAuthMissing = Boolean(apiHealth?.auth_required && !apiToken.trim());

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  const updateAppState = useCallback(
    (updater: (prev: PersistedAppState) => PersistedAppState) => {
      if (!hydrated) {
        userMutatedBeforeHydrateRef.current = true;
      }
      setState(updater);
    },
    [hydrated],
  );

  // Hydrate state from IndexedDB / localStorage on mount without clobbering early clicks
  useEffect(() => {
    let active = true;
    void loadAppState().then((loaded) => {
      if (!active) return;
      if (!userMutatedBeforeHydrateRef.current) {
        setState(loaded);
      }
      setHydrated(true);
    });
    return () => {
      active = false;
    };
  }, []);

  // Persist state whenever hydrated state changes
  useEffect(() => {
    if (!hydrated) return;
    void saveAppState(state);
  }, [state, hydrated]);

  // Apply instant A+ Large Text mode on body (never html/:root, preserving OS text-scale)
  useEffect(() => {
    document.body.classList.toggle("large-text-mode", state.preferences.largeText);
  }, [state.preferences.largeText]);

  // Update SPA document title on navigation (accessibility guide)
  useEffect(() => {
    document.title = SCREEN_TITLES[screen];
  }, [screen]);

  // Check Modal /health on load when an endpoint is configured (non-blocking)
  useEffect(() => {
    if (!apiBaseUrl) {
      setApiHealth(null);
      setApiHealthError(false);
      return;
    }
    const controller = new AbortController();
    setApiHealth(null);
    setApiHealthError(false);
    void fetchApiHealth(apiBaseUrl, controller.signal)
      .then((health) => {
        setApiHealth(health);
        setApiHealthError(false);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setApiHealthError(true);
        }
      });
    return () => controller.abort();
  }, [apiBaseUrl]);

  // Schedule same-day browser Notifications for active reminders (re-runs when permission granted)
  useEffect(() => {
    const todayIso = getLocalDateIso();
    return scheduleTodayBrowserNotifications(
      state.reminders,
      state.takenLog,
      todayIso,
    );
  }, [state.reminders, state.takenLog, state.preferences.notificationsEnabled]);

  // Elapsed timer during VLM scan
  useEffect(() => {
    if (!isAnalyzing) return;
    const id = window.setInterval(() => setAnalyzeElapsedSec((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [isAnalyzing]);

  // Cleanup speech, in-flight requests, and toast timer on unmount
  useEffect(() => {
    return () => {
      stopSpeaking();
      analyzeAbortRef.current?.abort();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const currentUrl = activeDraft?.imageUrl;
    return () => {
      if (currentUrl && currentUrl.startsWith("blob:")) {
        URL.revokeObjectURL(currentUrl);
      }
    };
  }, [activeDraft?.imageUrl]);

  const showToast = useCallback((msg: string) => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    setToastMessage(msg);
    toastTimerRef.current = window.setTimeout(() => {
      setToastMessage((prev) => (prev === msg ? null : prev));
      toastTimerRef.current = null;
    }, 6000);
  }, []);

  const handleSpeakText = useCallback(
    (text: string) => {
      if (!isSpeechSupported()) {
        showToast("Voice read-aloud is not supported in this browser.");
        return;
      }
      speakPlainText(text, {
        onStart: () => setIsSpeaking(true),
        onEnd: () => setIsSpeaking(false),
        onError: () => setIsSpeaking(false),
      });
    },
    [showToast],
  );

  const handleGlobalReadAloudToggle = () => {
    if (isSpeaking) {
      stopSpeaking();
      setIsSpeaking(false);
      return;
    }

    if (screen === "review" && activeDraft?.response.record) {
      const rec = activeDraft.response.record;
      const alertText =
        rec.safety_flags.length > 0
          ? ` Safety notices: ${rec.safety_flags.map((f) => f.message).join(". ")}`
          : "";
      handleSpeakText(`${rec.elderly_summary}${alertText}`);
      return;
    }

    if (screen === "today") {
      const active = state.reminders.filter((r) => r.state === "active");
      const paused = state.reminders.filter((r) => r.state === "paused");
      if (active.length === 0 && paused.length === 0) {
        handleSpeakText(
          "You have no active medications scheduled yet. Go to Add Photo to scan a prescription or discharge summary.",
        );
      } else {
        const parts = [
          `You have ${active.length} active medication${active.length === 1 ? "" : "s"} in your daily schedule: ${active
            .map((r) => `${r.name} ${r.dosage || ""}`)
            .join(", ")}.`,
        ];
        if (paused.length > 0) {
          parts.push(
            `${paused.length} medication${paused.length === 1 ? " is" : "s are"} paused on hold: ${paused
              .map((r) => r.name)
              .join(", ")}.`,
          );
        }
        handleSpeakText(parts.join(" "));
      }
      return;
    }

    if (screen === "proof") {
      handleSpeakText(
        "Model Proof screen. Fine-tuning Qwen 3.5 4B with White Circle Halo on Modal H100 reduced the prediction-side false reminder rate from 9.8 percent to 0 percent, and raised safety abstention recall from 52.9 percent to 100 percent.",
      );
      return;
    }

    handleSpeakText(
      "Welcome to ClearMed Companion. Tap Take Photo with Camera, Choose Photo from Device, or try one of the sample US medical documents below.",
    );
  };

  const handleAnalyzeFile = async (
    file: File,
    duplicateOf: SavedDocument | null,
    clientSha256: string,
  ) => {
    if (!apiBaseUrl) {
      setAnalyzeError(
        "Connect your Modal API endpoint in Modal API Settings before scanning a photo.",
      );
      setApiSettingsOpen(true);
      return;
    }

    analyzeAbortRef.current?.abort();
    const controller = new AbortController();
    analyzeAbortRef.current = controller;

    setIsAnalyzing(true);
    setAnalyzeElapsedSec(0);
    setAnalyzeError(null);

    try {
      const response = await analyzeDocumentPhoto(file, file.name, {
        model: selectedModel,
        baseUrl: apiBaseUrl,
        apiToken,
        signal: controller.signal,
      });

      if (controller.signal.aborted || analyzeAbortRef.current !== controller) {
        return;
      }

      const resolvedSha = response.metadata.image_sha256 || clientSha256;
      const resolvedDup =
        duplicateOf || findDuplicateDocumentByHash(stateRef.current, resolvedSha);
      const imageUrl = URL.createObjectURL(file);

      setActiveDraft({
        id: `draft_${Date.now()}`,
        imageUrl,
        file,
        fileName: file.name,
        imageSha256: resolvedSha,
        response,
        duplicateOf: resolvedDup,
        createdAt: new Date().toISOString(),
      });
      setScreen("review");
      const prefersReducedMotion =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollTo({
        top: 0,
        behavior: prefersReducedMotion ? "auto" : "smooth",
      });
    } catch (err) {
      if (analyzeAbortRef.current !== controller) {
        return;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        setAnalyzeError("Scan cancelled.");
      } else {
        setAnalyzeError(
          err instanceof Error
            ? err.message
            : "Could not reach the Modal medical reader. Please try again.",
        );
      }
    } finally {
      if (analyzeAbortRef.current === controller) {
        setIsAnalyzing(false);
      }
    }
  };

  const handleConfirmDraft = (decisions: ConfirmedDraftDecision[]) => {
    if (!activeDraft || !activeDraft.response.record) return;

    const doc: SavedDocument = {
      id: `doc_${Date.now()}`,
      imageSha256: activeDraft.imageSha256,
      fileName: activeDraft.fileName,
      documentType: activeDraft.response.record.document_type,
      documentDate: activeDraft.response.record.document_date,
      elderlySummary: activeDraft.response.record.elderly_summary,
      record: activeDraft.response.record,
      modelUsed: activeDraft.response.metadata.model,
      latencyMs: activeDraft.response.metadata.latency_ms,
      scannedAt: activeDraft.createdAt,
      confirmedAt: new Date().toISOString(),
    };

    const { nextState, counts } = applyConfirmedDraftToState(
      state,
      doc,
      decisions,
    );
    setState(nextState);
    setActiveDraft(null);
    setScreen("today");
    window.scrollTo({ top: 0, behavior: "smooth" });

    const msgParts = [
      counts.activated > 0 ? `${counts.activated} activated` : null,
      counts.updated > 0 ? `${counts.updated} updated` : null,
      counts.paused > 0 ? `${counts.paused} paused` : null,
      counts.discontinued > 0 ? `${counts.discontinued} stopped` : null,
      counts.historyLogged > 0 ? `${counts.historyLogged} logged to history` : null,
    ].filter(Boolean);

    showToast(
      msgParts.length > 0
        ? `Confirmed & saved: ${msgParts.join(", ")}.`
        : "Document summary saved to History.",
    );
  };

  const handleToggleLargeText = () => {
    updateAppState((prev) => ({
      ...prev,
      preferences: {
        ...prev.preferences,
        largeText: !prev.preferences.largeText,
      },
    }));
  };

  const handleSaveApiSettings = ({
    baseUrl,
    apiToken: nextToken,
    rememberToken: nextRemember,
  }: {
    baseUrl: string;
    apiToken: string;
    rememberToken: boolean;
  }) => {
    updateAppState((prev) => ({
      ...prev,
      preferences: {
        ...prev.preferences,
        apiBaseUrlOverride: baseUrl || null,
      },
    }));
    saveApiToken(nextToken, nextRemember);
    setApiToken(nextToken);
    setRememberToken(nextRemember);
    setAnalyzeError(null);
    showToast(
      baseUrl
        ? "Saved Modal API connection settings."
        : "Disconnected Modal API (offline browsing mode).",
    );
  };

  const handleCompareSample = (sample: DemoSample) => {
    setAutoCompareSampleId(sample.id);
    setScreen("proof");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleCompareCurrentDraft = () => {
    setAutoCompareSampleId("current_draft");
    setScreen("proof");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const activeRemindersCount = state.reminders.filter(
    (r) => r.state === "active",
  ).length;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Skip Link targeting main H1 (accessibility guide) */}
      <a href="#main-heading" className="skip-link visually-hidden">
        Skip to main content
      </a>

      {/* Persistent Elderly-First Header */}
      <header className="sticky top-0 z-30 bg-white border-b-2 border-slate-300 shadow-xs">
        <div className="max-w-6xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <div className="w-10 h-10 rounded-xl bg-[#0F4C5C] text-white flex items-center justify-center shrink-0">
              <HeartPulse className="w-6 h-6" aria-hidden="true" />
            </div>
            <div>
              <p className="text-lg font-extrabold text-slate-950 leading-tight m-0">
                ClearMed Companion
              </p>
              <button
                type="button"
                onClick={() => setApiSettingsOpen(true)}
                className="mt-0.5 text-xs font-bold text-slate-800 hover:text-[#0F4C5C] bg-transparent border-0 p-0 inline-flex items-center gap-1.5 cursor-pointer underline decoration-slate-400 underline-offset-2"
              >
                <Activity
                  className={`w-3.5 h-3.5 shrink-0 ${
                    !apiConfigured
                      ? "text-amber-700"
                      : apiHealth?.status === "ok"
                        ? apiAuthMissing
                          ? "text-amber-700"
                          : "text-emerald-700"
                        : apiHealthError
                          ? "text-amber-700"
                          : "text-slate-500"
                  }`}
                  aria-hidden="true"
                />
                <span>
                  {!apiConfigured
                    ? "Connect Modal API"
                    : apiHealth?.status === "ok"
                      ? apiAuthMissing
                        ? "Modal API: Token Needed"
                        : apiHealth.auth_required
                          ? `Modal ${apiHealth.gpu} Ready (Auth)`
                          : `Modal ${apiHealth.gpu} Ready`
                      : apiHealth?.status === "degraded"
                        ? "Modal Base Ready"
                        : apiHealthError
                          ? "Modal API Standby"
                          : "Connecting to Modal…"}
                </span>
              </button>
            </div>
          </div>

          {/* Instant Accessibility & Connection Controls */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setApiSettingsOpen(true)}
              className={`tap-target px-3.5 py-2 rounded-xl font-bold border-2 inline-flex items-center gap-1.5 cursor-pointer ${
                !apiConfigured || apiAuthMissing
                  ? "bg-amber-50 hover:bg-amber-100 text-amber-950 border-amber-700"
                  : "bg-white hover:bg-slate-100 text-slate-900 border-slate-500"
              }`}
            >
              <Settings className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="text-sm">
                {!apiConfigured ? "Connect API" : "API Settings"}
              </span>
            </button>
            <button
              type="button"
              aria-pressed={state.preferences.largeText}
              onClick={handleToggleLargeText}
              className={`tap-target px-4 py-2 rounded-xl font-extrabold border-2 cursor-pointer ${
                state.preferences.largeText
                  ? "bg-slate-900 text-white border-slate-950"
                  : "bg-slate-100 hover:bg-slate-200 text-slate-950 border-slate-500"
              }`}
            >
              <span aria-hidden="true">A+</span>{" "}
              <span className="text-sm font-bold">
                {state.preferences.largeText ? "Large On" : "Larger Text"}
              </span>
            </button>

            <button
              type="button"
              aria-pressed={isSpeaking}
              onClick={handleGlobalReadAloudToggle}
              className={`tap-target px-4 py-2 rounded-xl font-bold border-2 inline-flex items-center gap-2 cursor-pointer ${
                isSpeaking
                  ? "bg-amber-800 text-white border-amber-950"
                  : "bg-[#0F4C5C] hover:bg-[#0A3642] text-white border-[#082B35]"
              }`}
            >
              {isSpeaking ? (
                <>
                  <VolumeX className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>Stop Reading</span>
                </>
              ) : (
                <>
                  <Volume2 className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>Read Aloud</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Primary 3-Step Flow Navigation + Secondary Model Proof Tab */}
        <nav
          aria-label="Primary"
          className="border-t border-slate-200 bg-[#FAF8F4]"
        >
          <div className="max-w-6xl mx-auto px-4 py-2 flex flex-wrap items-center justify-between gap-2">
            <ul
              className="flex flex-wrap items-center gap-2 list-none p-0 m-0"
              role="list"
            >
              <li>
                <button
                  type="button"
                  aria-current={screen === "add" ? "page" : undefined}
                  onClick={() => setScreen("add")}
                  className={`tap-target px-4 py-2.5 rounded-xl font-bold border-2 inline-flex items-center gap-2 cursor-pointer ${
                    screen === "add"
                      ? "bg-[#0F4C5C] text-white border-[#082B35]"
                      : "bg-white hover:bg-slate-100 text-slate-900 border-slate-400"
                  }`}
                >
                  <Camera className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>1. Add Photo</span>
                </button>
              </li>

              <li>
                <button
                  type="button"
                  aria-current={screen === "review" ? "page" : undefined}
                  onClick={() => setScreen("review")}
                  className={`tap-target px-4 py-2.5 rounded-xl font-bold border-2 inline-flex items-center gap-2 cursor-pointer ${
                    screen === "review"
                      ? "bg-[#0F4C5C] text-white border-[#082B35]"
                      : "bg-white hover:bg-slate-100 text-slate-900 border-slate-400"
                  }`}
                >
                  <ClipboardCheck className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>2. Review</span>
                  {activeDraft && (
                    <span className="px-2 py-0.5 rounded-full bg-amber-300 text-slate-950 text-xs font-extrabold">
                      Draft
                    </span>
                  )}
                </button>
              </li>

              <li>
                <button
                  type="button"
                  aria-current={screen === "today" ? "page" : undefined}
                  onClick={() => setScreen("today")}
                  className={`tap-target px-4 py-2.5 rounded-xl font-bold border-2 inline-flex items-center gap-2 cursor-pointer ${
                    screen === "today"
                      ? "bg-[#0F4C5C] text-white border-[#082B35]"
                      : "bg-white hover:bg-slate-100 text-slate-900 border-slate-400"
                  }`}
                >
                  <CheckSquare className="w-5 h-5 shrink-0" aria-hidden="true" />
                  <span>3. Today</span>
                  {activeRemindersCount > 0 && (
                    <span className="px-2 py-0.5 rounded-full bg-teal-200 text-teal-950 text-xs font-extrabold">
                      {activeRemindersCount}
                      <span className="visually-hidden"> active reminders</span>
                    </span>
                  )}
                </button>
              </li>
            </ul>

            {/* Secondary Model Proof Tab */}
            <button
              type="button"
              aria-current={screen === "proof" ? "page" : undefined}
              onClick={() => setScreen("proof")}
              className={`tap-target px-4 py-2 rounded-xl font-bold border-2 inline-flex items-center gap-2 text-base cursor-pointer ${
                screen === "proof"
                  ? "bg-slate-900 text-white border-slate-950"
                  : "bg-white hover:bg-slate-100 text-slate-800 border-slate-400"
              }`}
            >
              <FlaskConical className="w-5 h-5 shrink-0" aria-hidden="true" />
              <span>Model Proof</span>
            </button>
          </div>
        </nav>
      </header>

      {/* Polite Status Toast */}
      {toastMessage && (
        <div
          role="status"
          aria-live="polite"
          className="max-w-6xl w-full mx-auto px-4 pt-4"
        >
          <div className="rounded-xl bg-emerald-900 text-white px-5 py-3.5 font-bold shadow-sm">
            {toastMessage}
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6 sm:py-8">
        {screen === "add" && (
          <AddPhotoPage
            state={state}
            isAnalyzing={isAnalyzing}
            analyzeElapsedSec={analyzeElapsedSec}
            analyzeError={analyzeError}
            selectedModel={selectedModel}
            apiConfigured={apiConfigured}
            apiAuthMissing={apiAuthMissing}
            onSelectModel={setSelectedModel}
            onAnalyzeFile={handleAnalyzeFile}
            onCancelAnalyze={() => analyzeAbortRef.current?.abort()}
            onSeedStarterRegimen={() =>
              updateAppState((prev) => seedSampleActiveRegimen(prev))
            }
            onGoToToday={() => setScreen("today")}
            onCompareSample={handleCompareSample}
            onOpenApiSettings={() => setApiSettingsOpen(true)}
          />
        )}

        {screen === "review" && (
          <ReviewPage
            draft={activeDraft}
            state={state}
            onConfirmDraft={handleConfirmDraft}
            onDiscardDraft={() => {
              setActiveDraft(null);
              setScreen("add");
            }}
            onGoToAddPhoto={() => setScreen("add")}
            onGoToToday={() => setScreen("today")}
            onCompareCurrentDraft={handleCompareCurrentDraft}
            onSpeakText={handleSpeakText}
          />
        )}

        {screen === "today" && (
          <TodayPage
            state={state}
            onToggleTaken={(dateIso, remId, time) =>
              updateAppState((prev) => toggleTakenInState(prev, dateIso, remId, time))
            }
            onResumePaused={(remId, options) => {
              updateAppState((prev) =>
                resumePausedReminderInState(prev, remId, options),
              );
              showToast("Medication resumed and added back to Today's schedule.");
            }}
            onNotificationsGranted={() =>
              updateAppState((prev) => ({
                ...prev,
                preferences: {
                  ...prev.preferences,
                  notificationsEnabled: true,
                },
              }))
            }
            onGoToAddPhoto={() => setScreen("add")}
            onSeedStarterRegimen={() => {
              updateAppState((prev) => seedSampleActiveRegimen(prev));
              showToast("Loaded starter regimen: Jardiance 25 mg & Glipizide 10 mg.");
            }}
            onClearAllData={() => {
              updateAppState((prev) => ({
                ...createInitialState(),
                preferences: prev.preferences,
              }));
              setActiveDraft(null);
              showToast("Cleared all local demo medications and history.");
            }}
            onSpeakText={handleSpeakText}
          />
        )}

        {screen === "proof" && (
          <ModelProofPage
            currentDraft={activeDraft}
            apiBaseUrl={apiBaseUrl}
            apiToken={apiToken}
            apiAuthMissing={apiAuthMissing}
            autoCompareSampleId={autoCompareSampleId}
            onClearAutoCompare={() => setAutoCompareSampleId(null)}
            onOpenApiSettings={() => setApiSettingsOpen(true)}
          />
        )}
      </main>

      <ApiSettingsDialog
        open={apiSettingsOpen}
        currentBaseUrl={apiBaseUrl}
        currentToken={apiToken}
        currentRememberToken={rememberToken}
        onSave={handleSaveApiSettings}
        onClose={() => setApiSettingsOpen(false)}
      />

      {/* Footer with Clear Medical Safety Disclaimer */}
      <footer className="border-t-2 border-slate-300 bg-white mt-auto">
        <div className="max-w-6xl mx-auto px-4 py-5 text-sm text-slate-700 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <p className="m-0 font-semibold text-slate-800">
            Medical Safety Disclaimer: ClearMed Companion is a research prototype
            and does not provide medical advice. Always verify every dose, time,
            and hold order with your doctor or pharmacist.
          </p>
          <p className="m-0 shrink-0 text-slate-600">
            Qwen3.5-4B · White Circle Halo · Modal H100
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
