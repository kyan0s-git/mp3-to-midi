import type { ComponentInfo, Health, JobMeta, JobOptions, PipelineEvent, Transcription } from "./types";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.error) msg = body.error;
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((r) => json<Health>(r)),
  components: () => fetch("/api/components").then((r) => json<ComponentInfo[]>(r)),
  jobs: () => fetch("/api/jobs").then((r) => json<JobMeta[]>(r)),
  job: (id: string) =>
    fetch(`/api/jobs/${id}`).then((r) => json<{ meta: JobMeta; events: PipelineEvent[]; queue_position: number }>(r)),
  remove: (id: string) =>
    fetch(`/api/jobs/${id}`, { method: "DELETE" }).then((r) => {
      if (!r.ok) return json(r);
    }),
  transcription: (id: string) => fetch(`/api/jobs/${id}/files/transcription.json`).then((r) => json<Transcription>(r)),

  /** Upload with progress (fetch has no upload progress). */
  create(file: File, options: JobOptions, scala: File | null, onProgress: (f: number) => void): Promise<JobMeta> {
    return new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append("options", JSON.stringify(options));
      if (scala) fd.append("scala", scala);
      fd.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/jobs");
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      xhr.onload = () => {
        let body: { error?: string } & Partial<JobMeta> = {};
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          /* ignore */
        }
        if (xhr.status >= 200 && xhr.status < 300) resolve(body as JobMeta);
        else reject(new Error(body.error ?? `Upload failed (${xhr.status})`));
      };
      xhr.onerror = () => reject(new Error("Could not reach the app server"));
      xhr.send(fd);
    });
  },

  fileUrl: (id: string, path: string) => `/api/jobs/${id}/files/${path.split("/").map(encodeURIComponent).join("/")}`,
  audioUrl: (id: string) => `/api/jobs/${id}/audio`,
  zipUrl: (id: string) => `/api/jobs/${id}/download.zip`,
};

export function slug(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "_")
    .replace(/^_+|_+$/g, "");
}

export function fmtTime(s: number): string {
  if (!isFinite(s) || s < 0) s = 0;
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

export function fmtDuration(s: number | null | undefined): string {
  if (s == null) return "";
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export function fmtDate(ms: number): string {
  const d = new Date(ms);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  return sameDay
    ? d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })
    : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
export function noteName(p: number): string {
  return `${NAMES[((p % 12) + 12) % 12]}${Math.floor(p / 12) - 1}`;
}

export function keyName(k: string | null | undefined): string {
  if (!k) return "Unknown key";
  return k.replace(/#/g, "♯").replace(/([A-G])b/g, "$1♭");
}
