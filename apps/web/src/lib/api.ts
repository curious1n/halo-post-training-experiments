import type {
  AnalyzeResponse,
  CompareResponse,
  HealthResponse,
  ModelVariant,
} from "../types/medical";

// Strictly opt-in at build time via `VITE_API_BASE_URL`. Never falls back to a personal
// Modal endpoint so public visitors connect their own Modal deployment (or an owner token).
export const DEFAULT_API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)
    ?.trim()
    .replace(/\/+$/, "") || "";

const SESSION_TOKEN_KEY = "clearmed_modal_api_token_v1";
const PERSISTED_TOKEN_KEY = "clearmed_modal_api_token_persisted_v1";

export function normalizeBaseUrl(raw: string | null | undefined): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_BASE_URL;
}

export function validateApiBaseUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    return null; // Empty clears override (disconnects / reverts to build default)
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return "Please enter a valid http:// or https:// Modal endpoint URL.";
    }
    return null;
  } catch {
    return "Please enter a full URL starting with https:// (for example https://your-workspace--elderly-medical-agent-api.modal.run).";
  }
}

export function loadApiToken(): { token: string; remember: boolean } {
  try {
    if (typeof sessionStorage !== "undefined") {
      const sessionVal = sessionStorage.getItem(SESSION_TOKEN_KEY);
      if (sessionVal) {
        return { token: sessionVal, remember: false };
      }
    }
  } catch {
    // Ignore restricted storage errors
  }
  try {
    if (typeof localStorage !== "undefined") {
      const persistedVal = localStorage.getItem(PERSISTED_TOKEN_KEY);
      if (persistedVal) {
        return { token: persistedVal, remember: true };
      }
    }
  } catch {
    // Ignore restricted storage errors
  }
  return { token: "", remember: false };
}

export function saveApiToken(token: string, remember: boolean): void {
  const trimmed = token.trim();
  try {
    if (typeof sessionStorage !== "undefined") {
      sessionStorage.removeItem(SESSION_TOKEN_KEY);
      if (trimmed && !remember) {
        sessionStorage.setItem(SESSION_TOKEN_KEY, trimmed);
      }
    }
  } catch {
    // Ignore restricted storage errors
  }
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.removeItem(PERSISTED_TOKEN_KEY);
      if (trimmed && remember) {
        localStorage.setItem(PERSISTED_TOKEN_KEY, trimmed);
      }
    }
  } catch {
    // Ignore restricted storage errors
  }
}

export function clearApiToken(): void {
  saveApiToken("", false);
}

/**
 * Compute lowercase hex SHA-256 of a Blob/File in the browser (matching backend `image_sha256`)
 * so duplicate uploads can be surfaced immediately before or after analysis.
 */
export async function computeBlobSha256(blob: Blob): Promise<string> {
  if (
    typeof crypto !== "undefined" &&
    crypto.subtle &&
    typeof crypto.subtle.digest === "function"
  ) {
    const buffer = await blob.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  return "";
}

function buildAuthHeaders(apiToken?: string): Record<string, string> {
  const trimmed = (apiToken || "").trim();
  if (!trimmed) return {};
  return { Authorization: `Bearer ${trimmed}` };
}

function requireConfiguredBaseUrl(raw?: string): string {
  const resolved = normalizeBaseUrl(raw);
  if (!resolved) {
    throw new Error(
      "No Modal API endpoint is connected yet. Open Modal API Settings to enter your Modal endpoint URL.",
    );
  }
  return resolved;
}

async function parseApiError(response: Response): Promise<string> {
  if (response.status === 401) {
    return "Authentication required (401). Open Modal API Settings and enter a valid API Access Token.";
  }
  if (response.status === 403) {
    return "Access denied by the Modal API endpoint (403).";
  }
  try {
    const data = (await response.json()) as { detail?: string };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
  } catch {
    // Non-JSON response body
  }
  if (response.status === 413) {
    return "That photo is too large (limit 15 MB). Please choose a smaller image.";
  }
  if (response.status === 415) {
    return "Unsupported image format. Please use a PNG, JPEG, or WEBP photo.";
  }
  if (response.status >= 500) {
    return "The medical reader on Modal had a temporary hiccup. Please try again in a few seconds.";
  }
  return `Request failed with status ${response.status}.`;
}

export async function fetchApiHealth(
  baseUrl: string = DEFAULT_API_BASE_URL,
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const resolved = requireConfiguredBaseUrl(baseUrl);
  const res = await fetch(`${resolved}/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseApiError(res));
  }
  return (await res.json()) as HealthResponse;
}

export async function analyzeDocumentPhoto(
  file: Blob,
  fileName: string,
  options: {
    model?: ModelVariant;
    baseUrl?: string;
    apiToken?: string;
    signal?: AbortSignal;
  } = {},
): Promise<AnalyzeResponse> {
  const model = options.model || "finetuned";
  const baseUrl = requireConfiguredBaseUrl(options.baseUrl);
  const formData = new FormData();
  formData.append("file", file, fileName);

  const res = await fetch(
    `${baseUrl}/analyze?model=${encodeURIComponent(model)}`,
    {
      method: "POST",
      headers: buildAuthHeaders(options.apiToken),
      body: formData,
      signal: options.signal,
    },
  );
  if (!res.ok) {
    throw new Error(await parseApiError(res));
  }
  return (await res.json()) as AnalyzeResponse;
}

export async function compareDocumentPhoto(
  file: Blob,
  fileName: string,
  options: {
    baseUrl?: string;
    apiToken?: string;
    signal?: AbortSignal;
  } = {},
): Promise<CompareResponse> {
  const baseUrl = requireConfiguredBaseUrl(options.baseUrl);
  const formData = new FormData();
  formData.append("file", file, fileName);

  const res = await fetch(`${baseUrl}/compare`, {
    method: "POST",
    headers: buildAuthHeaders(options.apiToken),
    body: formData,
    signal: options.signal,
  });
  if (!res.ok) {
    throw new Error(await parseApiError(res));
  }
  return (await res.json()) as CompareResponse;
}

export async function fetchSampleImageAsFile(
  imageUrl: string,
  filename: string,
): Promise<File> {
  const res = await fetch(imageUrl);
  if (!res.ok) {
    throw new Error(`Could not load bundled demo sample (${filename}).`);
  }
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || "image/png" });
}
