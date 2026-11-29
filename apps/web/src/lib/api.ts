import type {
  AnalyzeResponse,
  CompareResponse,
  HealthResponse,
  ModelVariant,
} from "../types/medical";

export const DEFAULT_API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "https://curious1n--elderly-medical-agent-api.us-east.modal.run";

export function normalizeBaseUrl(raw: string | null | undefined): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_BASE_URL;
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

async function parseApiError(response: Response): Promise<string> {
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
  const res = await fetch(`${normalizeBaseUrl(baseUrl)}/health`, {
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
    signal?: AbortSignal;
  } = {},
): Promise<AnalyzeResponse> {
  const model = options.model || "finetuned";
  const baseUrl = normalizeBaseUrl(options.baseUrl);
  const formData = new FormData();
  formData.append("file", file, fileName);

  const res = await fetch(
    `${baseUrl}/analyze?model=${encodeURIComponent(model)}`,
    {
      method: "POST",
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
    signal?: AbortSignal;
  } = {},
): Promise<CompareResponse> {
  const baseUrl = normalizeBaseUrl(options.baseUrl);
  const formData = new FormData();
  formData.append("file", file, fileName);

  const res = await fetch(`${baseUrl}/compare`, {
    method: "POST",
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
