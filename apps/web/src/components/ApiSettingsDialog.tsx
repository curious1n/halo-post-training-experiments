import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Server,
  ShieldCheck,
  X,
} from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { fetchApiHealth, validateApiBaseUrl } from "../lib/api";
import type { HealthResponse } from "../types/medical";

interface ApiSettingsDialogProps {
  open: boolean;
  currentBaseUrl: string;
  currentToken: string;
  currentRememberToken: boolean;
  onSave: (config: {
    baseUrl: string;
    apiToken: string;
    rememberToken: boolean;
  }) => void;
  onClose: () => void;
}

/**
 * Accessible native modal `<dialog>` for Bring-Your-Own Modal API connection & token settings.
 * Follows `dialog` and `forms` modern web guidance:
 * - Native `showModal()`, level-1 heading `<h1>`, `closedby="any"` + Safari pointer fallback,
 *   and `dialog.returnValue = ""` reset on close.
 * - Single-column form with visible labels, `autocorrect="off"` / `autoCapitalize="none"` /
 *   `spellCheck={false}` on URL & token fields, blur/submit validation with focus routing,
 *   accessible password reveal button (`aria-pressed`), and `role="status"` live probe updates.
 */
export function ApiSettingsDialog({
  open,
  currentBaseUrl,
  currentToken,
  currentRememberToken,
  onSave,
  onClose,
}: ApiSettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const urlInputRef = useRef<HTMLInputElement | null>(null);
  const testAbortRef = useRef<AbortController | null>(null);

  const titleId = useId();
  const urlId = useId();
  const urlHelpId = useId();
  const urlErrorId = useId();
  const tokenId = useId();
  const tokenHelpId = useId();
  const toggleWarnId = useId();
  const rememberId = useId();

  const [urlDraft, setUrlDraft] = useState(currentBaseUrl);
  const [urlTouched, setUrlTouched] = useState(false);
  const [urlError, setUrlError] = useState<string | null>(null);

  const [tokenDraft, setTokenDraft] = useState(currentToken);
  const [rememberDraft, setRememberDraft] = useState(currentRememberToken);
  const [showToken, setShowToken] = useState(false);

  const [isTesting, setIsTesting] = useState(false);
  const [testHealth, setTestHealth] = useState<HealthResponse | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  // Sync draft values whenever dialog opens
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      setUrlDraft(currentBaseUrl);
      setUrlTouched(false);
      setUrlError(null);
      setTokenDraft(currentToken);
      setRememberDraft(currentRememberToken);
      setShowToken(false);
      setTestHealth(null);
      setTestError(null);
      dialog.returnValue = "";
      dialog.showModal();
    } else if (!open && dialog.open) {
      testAbortRef.current?.abort();
      dialog.close();
    }
  }, [open, currentBaseUrl, currentToken, currentRememberToken]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      testAbortRef.current?.abort();
      dialog.returnValue = "";
      onClose();
    };

    dialog.addEventListener("close", handleClose);
    return () => dialog.removeEventListener("close", handleClose);
  }, [onClose]);

  // Progressive fallback for click-outside when closedby="any" is unsupported (Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const outside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };

    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = outside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && outside(e) && dialog.open) {
        dialog.close("cancel");
      }
      pressedOutside = false;
    };

    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, []);

  const handleTestConnection = async () => {
    const err = validateApiBaseUrl(urlDraft);
    setUrlTouched(true);
    setUrlError(err);
    if (err || !urlDraft.trim()) {
      if (!urlDraft.trim()) {
        setUrlError("Enter a Modal API URL first to test the connection.");
      }
      urlInputRef.current?.focus();
      return;
    }

    testAbortRef.current?.abort();
    const controller = new AbortController();
    testAbortRef.current = controller;

    setIsTesting(true);
    setTestHealth(null);
    setTestError(null);

    try {
      const health = await fetchApiHealth(urlDraft.trim(), controller.signal);
      if (controller.signal.aborted) return;
      setTestHealth(health);
    } catch (exc) {
      if (controller.signal.aborted) return;
      setTestError(
        exc instanceof Error
          ? exc.message
          : "Could not reach that Modal endpoint. Check the URL and CORS_ALLOW_ORIGINS.",
      );
    } finally {
      if (testAbortRef.current === controller) {
        setIsTesting(false);
      }
    }
  };

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const err = validateApiBaseUrl(urlDraft);
    setUrlTouched(true);
    setUrlError(err);
    if (err) {
      urlInputRef.current?.focus();
      return;
    }
    onSave({
      baseUrl: urlDraft.trim().replace(/\/+$/, ""),
      apiToken: tokenDraft.trim(),
      rememberToken: rememberDraft,
    });
    dialogRef.current?.close("saved");
  };

  const handleDisconnect = () => {
    setUrlDraft("");
    setTokenDraft("");
    setRememberDraft(false);
    setUrlError(null);
    setTestHealth(null);
    setTestError(null);
    onSave({ baseUrl: "", apiToken: "", rememberToken: false });
    dialogRef.current?.close("disconnected");
  };

  const urlDescribedBy = urlError ? `${urlErrorId} ${urlHelpId}` : urlHelpId;

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="p-6 sm:p-7 space-y-5">
        <div className="flex items-start justify-between gap-3">
          <div className="space-y-1">
            <h1
              id={titleId}
              className="text-2xl font-extrabold text-slate-900 leading-snug m-0 flex items-center gap-2"
            >
              <Server
                className="w-6 h-6 text-[#0F4C5C] shrink-0"
                aria-hidden="true"
              />
              Connect Modal API
            </h1>
            <p className="text-base text-slate-700 m-0">
              Connect your own Modal deployment (or an authorized demo endpoint)
              to scan medical photos live on H100.
            </p>
          </div>
          <button
            type="button"
            onClick={() => dialogRef.current?.close("cancel")}
            aria-label="Close Modal API settings"
            className="tap-target p-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-900 border-2 border-slate-400 cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={handleSubmit} noValidate className="space-y-5">
          {/* Modal Endpoint URL */}
          <div className="space-y-1.5">
            <label
              htmlFor={urlId}
              className="block text-base font-bold text-slate-900"
            >
              Modal API Endpoint URL
            </label>
            <input
              ref={urlInputRef}
              id={urlId}
              name="modal_api_url"
              type="url"
              inputMode="url"
              autoFocus
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              enterKeyHint="next"
              placeholder="https://your-workspace--elderly-medical-agent-api.modal.run"
              value={urlDraft}
              aria-invalid={urlError ? "true" : undefined}
              aria-describedby={urlDescribedBy}
              onChange={(e) => {
                const next = e.target.value;
                setUrlDraft(next);
                if (urlError) {
                  setUrlError(validateApiBaseUrl(next));
                }
              }}
              onBlur={() => {
                if (urlDraft.trim()) {
                  setUrlTouched(true);
                  setUrlError(validateApiBaseUrl(urlDraft));
                }
              }}
              className={`tap-target w-full px-3.5 py-2.5 rounded-xl border-2 bg-white text-slate-950 font-mono text-base ${
                urlTouched && urlError
                  ? "border-red-700 bg-red-50/40"
                  : "border-slate-600"
              }`}
            />
            {urlError && (
              <p
                id={urlErrorId}
                role="alert"
                className="text-sm font-bold text-red-800 m-0"
              >
                {urlError}
              </p>
            )}
            <p id={urlHelpId} className="text-sm text-slate-700 m-0">
              Leave blank to stay in offline browsing mode (Model Proof &amp;
              Today remain available without GPU calls).
            </p>
          </div>

          {/* Optional API Access Token */}
          <div className="space-y-1.5">
            <label
              htmlFor={tokenId}
              className="block text-base font-bold text-slate-900"
            >
              API Access Token{" "}
              <span className="font-normal text-slate-600">
                (required if endpoint sets <code>API_AUTH_TOKEN</code>)
              </span>
            </label>
            <div className="flex gap-2">
              <input
                id={tokenId}
                name="modal_api_token"
                type={showToken ? "text" : "password"}
                autoComplete="current-password"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                enterKeyHint="done"
                placeholder="Optional Bearer token"
                value={tokenDraft}
                aria-describedby={tokenHelpId}
                onChange={(e) => setTokenDraft(e.target.value)}
                className="tap-target flex-1 min-w-0 px-3.5 py-2.5 rounded-xl border-2 border-slate-600 bg-white text-slate-950 font-mono text-base"
              />
              <button
                type="button"
                aria-pressed={showToken}
                aria-label={showToken ? "Hide access token" : "Show access token"}
                aria-describedby={toggleWarnId}
                onClick={() => setShowToken((prev) => !prev)}
                className="tap-target px-3.5 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-900 border-2 border-slate-500 font-bold inline-flex items-center gap-1.5 cursor-pointer shrink-0"
              >
                {showToken ? (
                  <>
                    <EyeOff className="w-5 h-5" aria-hidden="true" />
                    <span className="text-sm">Hide</span>
                  </>
                ) : (
                  <>
                    <Eye className="w-5 h-5" aria-hidden="true" />
                    <span className="text-sm">Show</span>
                  </>
                )}
              </button>
              <span id={toggleWarnId} className="visually-hidden">
                Toggles visibility of your API access token on screen.
              </span>
            </div>
            <p id={tokenHelpId} className="text-sm text-slate-700 m-0">
              Sent only in the <code>Authorization: Bearer</code> header to the
              URL above — never stored inside your medical history.
            </p>

            <div className="pt-1 flex items-start gap-2.5">
              <input
                id={rememberId}
                name="remember_token"
                type="checkbox"
                checked={rememberDraft}
                onChange={(e) => setRememberDraft(e.target.checked)}
                className="w-5 h-5 mt-0.5 accent-[#0F4C5C] cursor-pointer shrink-0"
              />
              <label
                htmlFor={rememberId}
                className="text-sm font-semibold text-slate-800 cursor-pointer"
              >
                Remember token on this browser (unchecked clears automatically
                when tab closes)
              </label>
            </div>
          </div>

          {/* Connection Test Action + Live Status */}
          <div className="space-y-3">
            <button
              type="button"
              disabled={isTesting}
              onClick={() => void handleTestConnection()}
              className="tap-target px-4 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-950 border-2 border-slate-600 font-bold inline-flex items-center gap-2 cursor-pointer disabled:opacity-60"
            >
              {isTesting ? (
                <>
                  <Loader2
                    className="w-5 h-5 animate-spin"
                    aria-hidden="true"
                  />
                  <span>Checking /health…</span>
                </>
              ) : (
                <>
                  <ShieldCheck className="w-5 h-5 text-[#0F4C5C]" aria-hidden="true" />
                  <span>Test Connection (CPU /health, $0 GPU)</span>
                </>
              )}
            </button>

            <div role="status" aria-live="polite">
              {testHealth && (
                <div className="rounded-xl border-2 border-emerald-700 bg-emerald-50 p-4 text-emerald-950 space-y-1">
                  <p className="font-bold m-0 flex items-center gap-2">
                    <CheckCircle2
                      className="w-5 h-5 text-emerald-800 shrink-0"
                      aria-hidden="true"
                    />
                    <span>
                      Connected ({testHealth.status.toUpperCase()} ·{" "}
                      {testHealth.gpu})
                    </span>
                  </p>
                  <p className="text-sm m-0">
                    Models available:{" "}
                    <strong>{testHealth.available_models.join(", ")}</strong> ·{" "}
                    Auth required:{" "}
                    <strong>{testHealth.auth_required ? "Yes" : "No"}</strong>
                  </p>
                  {testHealth.auth_required && !tokenDraft.trim() && (
                    <p className="text-sm font-bold text-amber-950 m-0 pt-1">
                      This endpoint requires an API Access Token — enter it above
                      before scanning.
                    </p>
                  )}
                </div>
              )}

              {testError && (
                <div className="rounded-xl border-2 border-red-700 bg-red-50 p-4 text-red-950 flex items-start gap-2.5">
                  <AlertTriangle
                    className="w-5 h-5 text-red-800 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <p className="text-sm font-semibold m-0">{testError}</p>
                </div>
              )}
            </div>
          </div>

          {/* BYO-Modal Quick-Start Guide */}
          <details className="rounded-xl border-2 border-slate-300 bg-slate-50 p-4 text-sm text-slate-800">
            <summary className="font-bold text-slate-900 cursor-pointer">
              Deploy on your own Modal account (3 commands)
            </summary>
            <div className="mt-3 space-y-2">
              <p className="m-0">
                Clone the repo, set your <code>MODAL_TOKEN_ID</code>,{" "}
                <code>MODAL_TOKEN_SECRET</code>, <code>HF_TOKEN</code>, and an
                optional <code>API_AUTH_TOKEN</code> in <code>.env</code>, then
                deploy with your browser origin allowed:
              </p>
              <pre className="p-3 rounded-lg bg-slate-900 text-slate-100 overflow-x-auto text-xs m-0">
                {`CORS_ALLOW_ORIGINS="${typeof window !== "undefined" ? window.location.origin : "http://localhost:5173"}" \\
MODAL_IMAGE_BUILDER_VERSION=2025.06 \\
uv run --env-file .env modal deploy ml/serve/api.py`}
              </pre>
              <p className="m-0 text-slate-700">
                Paste the printed <code>.modal.run</code> URL and your token
                above. Note: <code>base</code> works immediately via{" "}
                <code>HF_TOKEN</code>; run <code>ml/train.py</code> (~15 min on
                H100) to populate the <code>finetuned</code> checkpoint in your
                workspace Volume.
              </p>
            </div>
          </details>

          {/* Actions */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t-2 border-slate-200">
            <button
              type="button"
              onClick={handleDisconnect}
              className="tap-target px-4 py-2.5 rounded-xl font-bold text-red-900 bg-red-50 hover:bg-red-100 border-2 border-red-700 cursor-pointer text-base"
            >
              Disconnect
            </button>

            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => dialogRef.current?.close("cancel")}
                className="tap-target px-5 py-2.5 rounded-xl font-bold text-slate-900 bg-slate-100 hover:bg-slate-200 border-2 border-slate-500 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="tap-target px-6 py-2.5 rounded-xl font-bold text-white bg-[#0F4C5C] hover:bg-[#0A3642] border-2 border-[#082B35] cursor-pointer"
              >
                Save Connection
              </button>
            </div>
          </div>
        </form>
      </div>
    </dialog>
  );
}
