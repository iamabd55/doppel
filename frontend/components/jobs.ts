import type { Analysis } from "./model";

export interface JobStatus {
  job_id?: string;
  status: "queued" | "running" | "succeeded" | "failed" | "expired";
  failure_code?: string | null;
  failure_detail?: string | null;
  created_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  expires_at?: string | null;
}

const FAILURE_MESSAGES: Record<string, string> = {
  bad_image: "The uploaded image could not be decoded.",
  modal_unavailable: "D2PRL was unavailable. Try a new analysis shortly.",
  timeout: "The analysis did not finish before its deadline.",
  malformed_mask: "D2PRL returned an invalid mask.",
  worker_lost: "The analysis worker stopped before it could finish.",
  internal: "The analysis could not be completed.",
};

export function failureMessage(status: JobStatus): string {
  if (status.failure_detail) return status.failure_detail;
  if (status.failure_code && FAILURE_MESSAGES[status.failure_code]) {
    return FAILURE_MESSAGES[status.failure_code];
  }
  return status.status === "expired"
    ? "This analysis has expired."
    : "Analysis failed. Try again.";
}

export async function responseError(response: Response): Promise<Error> {
  const details = (await response.json().catch(() => null))?.error;
  return new Error(details?.message || "The analysis service is unavailable. Try again shortly.");
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    function abort() {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    }
    signal.addEventListener("abort", abort, { once: true });
  });
}

const ACTIVE_JOB_KEY = "doppel.activeJob";

export function saveActiveJob(jobId: string): void {
  try {
    window.localStorage.setItem(ACTIVE_JOB_KEY, jobId);
  } catch {
    // Ignore storage errors in private browsing or restricted contexts.
  }
}

export function loadActiveJob(): string | null {
  try {
    return window.localStorage.getItem(ACTIVE_JOB_KEY);
  } catch {
    return null;
  }
}

export function clearActiveJob(): void {
  try {
    window.localStorage.removeItem(ACTIVE_JOB_KEY);
  } catch {
    // Ignore storage errors.
  }
}

export async function loadJobPreview(
  id: string,
  signal: AbortSignal,
): Promise<{ url: string; width: number; height: number }> {
  const response = await fetch(`/api/v1/jobs/${encodeURIComponent(id)}/preview`, {
    signal,
    cache: "no-store",
    credentials: "same-origin",
  });
  if (!response.ok) throw await responseError(response);
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
    return { url, width: img.naturalWidth, height: img.naturalHeight };
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

export async function watchJob(
  id: string,
  signal: AbortSignal,
  update: (status: JobStatus) => void,
): Promise<Analysis> {
  let delay = 1000;
  while (!signal.aborted) {
    if (document.hidden) {
      await wait(1000, signal);
      continue;
    }
    let response: Response;
    try {
      response = await fetch(`/api/v1/jobs/${encodeURIComponent(id)}`, {
        signal,
        cache: "no-store",
        credentials: "same-origin",
      });
    } catch (error) {
      if (signal.aborted) throw error;
      await wait(delay, signal);
      delay = Math.min(delay * 1.5, 10000);
      continue;
    }
    if (response.status >= 500 || response.status === 429) {
      await wait(delay, signal);
      delay = Math.min(delay * 1.5, 10000);
      continue;
    }
    if (!response.ok) throw await responseError(response);
    const status: JobStatus = await response.json();
    update(status);
    if (status.status === "failed" || status.status === "expired") {
      throw new Error(failureMessage(status));
    }
    if (status.status === "succeeded") {
      const result = await fetch(`/api/v1/jobs/${encodeURIComponent(id)}/result`, {
        signal,
        cache: "no-store",
        credentials: "same-origin",
      });
      if (result.ok) return await result.json();
      if (result.status < 500 && result.status !== 429) throw await responseError(result);
    }
    await wait(delay * (0.85 + Math.random() * 0.3), signal);
    delay = Math.min(delay * 1.5, 10000);
  }
  throw new DOMException("Aborted", "AbortError");
}
