import { api } from "./api";
import type { ComponentInfo, Health, JobMeta } from "./types";

function parseRoute(): { view: "new" } | { view: "job"; id: string } {
  const m = location.hash.match(/^#\/job\/([\w-]+)/);
  return m ? { view: "job", id: m[1] } : { view: "new" };
}

class AppState {
  route = $state(parseRoute());
  jobs = $state<JobMeta[]>([]);
  health = $state<Health | null>(null);
  components = $state<ComponentInfo[]>([]);
  serverDown = $state(false);
  private poll: number | null = null;

  constructor() {
    window.addEventListener("hashchange", () => (this.route = parseRoute()));
  }

  go(path: string) {
    if (location.hash !== path) location.hash = path;
    this.route = parseRoute();
  }

  async refreshJobs() {
    try {
      this.jobs = await api.jobs();
      this.serverDown = false;
    } catch {
      this.serverDown = true;
    }
    const busy = this.jobs.some((j) => j.status === "queued" || j.status === "running");
    if (this.poll) clearTimeout(this.poll);
    this.poll = window.setTimeout(() => this.refreshJobs(), busy || this.serverDown ? 2000 : 15000);
  }

  async init() {
    await this.refreshJobs();
    api.health().then((h) => (this.health = h)).catch(() => undefined);
    api.components().then((c) => (this.components = c)).catch(() => undefined);
  }

  upsert(meta: JobMeta) {
    const i = this.jobs.findIndex((j) => j.id === meta.id);
    if (i >= 0) this.jobs[i] = meta;
    else this.jobs = [meta, ...this.jobs];
  }
}

export const app = new AppState();
