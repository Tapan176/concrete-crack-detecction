import type { Job, Series, ServerStatus, Test, TestFields, TestSummaryRow } from "./types";

// one prompt even when several requests are refused at once
let keyPrompt: Promise<boolean> | null = null;

function askForKey(): Promise<boolean> {
  keyPrompt ??= Promise.resolve().then(() => {
    const key = window.prompt("This server needs its API key:");
    // a cookie, so that <img> requests are authorised too
    if (key) document.cookie = `crackmon_key=${encodeURIComponent(key)}; SameSite=Strict; Path=/api`;
    setTimeout(() => (keyPrompt = null), 0);
    return Boolean(key);
  });
  return keyPrompt;
}

async function request<T>(method: string, url: string, body?: unknown, retried = false): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  const response = await fetch(url, init);
  if (response.status === 401 && !retried && (await askForKey())) {
    return request<T>(method, url, body, true);
  }
  if (!response.ok) {
    let detail: string = response.statusText;
    try {
      const data = await response.json();
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail)) {
        detail = data.detail.map((d: { loc: string[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
      }
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return (response.status === 204 ? null : await response.json()) as T;
}

function form(fields: Record<string, string | Blob>, files: File[] = []): FormData {
  const data = new FormData();
  for (const file of files) data.append("files", file, file.name);
  for (const [key, value] of Object.entries(fields)) data.append(key, value);
  return data;
}

export const api = {
  status: () => request<ServerStatus>("GET", "/api/status"),
  tests: () => request<TestSummaryRow[]>("GET", "/api/tests"),
  test: (id: number) => request<Test>("GET", `/api/tests/${id}`),
  createTest: (body: Partial<TestFields>) => request<{ id: number }>("POST", "/api/tests", body),
  updateTest: (id: number, body: Partial<TestFields>) => request("PATCH", `/api/tests/${id}`, body),
  deleteTest: (id: number) => request("DELETE", `/api/tests/${id}`),
  series: (id: number) => request<Series>("GET", `/api/tests/${id}/series`),
  deleteFrame: (id: number) => request("DELETE", `/api/frames/${id}`),
  uploadImages: (id: number, files: File[], source: "upload" | "capture" = "upload") =>
    request<{ added: unknown[]; errors: { file: string; error: string }[] }>(
      "POST", `/api/tests/${id}/frames`, form({ source }, files)),
  uploadVideo: (id: number, file: File, everySeconds: number) =>
    request<Job>("POST", `/api/tests/${id}/video`, form({ file, every_s: String(everySeconds) })),
  importCsv: (id: number, file: File) =>
    request<{ added: number }>("POST", `/api/tests/${id}/readings/csv`, form({ file })),
  addReadings: (id: number, rows: Record<string, number>[]) => request("POST", `/api/tests/${id}/readings`, rows),
  clearReadings: (id: number) => request("DELETE", `/api/tests/${id}/readings`),
  reanalyse: (id: number) => request<Job>("POST", `/api/tests/${id}/reanalyse`),
  job: (id: number) => request<Job>("GET", `/api/jobs/${id}`),
  liveStart: (body: { test_id: number; source: string; interval_s: number; record: boolean }) =>
    request("POST", "/api/live/start", body),
  liveStop: () => request("POST", "/api/live/stop"),
};

export type Layer = "original" | "cracks" | "firstseen" | "density" | "ai";

export const frameImage = (frameId: number, layer: Layer, revision: number) =>
  `/api/frames/${frameId}/image?layer=${layer}&v=${revision}`;

export async function waitForJob(job: Job, onProgress?: (job: Job) => void): Promise<Job> {
  let state = job;
  while (state.status === "running") {
    onProgress?.(state);
    await new Promise((resolve) => setTimeout(resolve, 700));
    state = await api.job(state.id);
  }
  if (state.status === "failed") throw new Error(state.error || "the job failed");
  return state;
}
