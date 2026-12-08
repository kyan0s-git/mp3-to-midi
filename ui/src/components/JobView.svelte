<script lang="ts">
  import { ArrowDownToLine, FileArchive } from "@lucide/svelte";
  import { onDestroy, onMount } from "svelte";
  import LogPanel from "./LogPanel.svelte";
  import Progress from "./Progress.svelte";
  import Results from "./Results.svelte";
  import Details from "./Details.svelte";
  import { api, fmtDuration, fmtTime, keyName } from "../lib/api";
  import { app } from "../lib/store.svelte";
  import type { JobMeta, PipelineEvent, Transcription } from "../lib/types";

  let { id }: { id: string } = $props();

  let meta = $state<JobMeta | null>(null);
  let events = $state<PipelineEvent[]>([]);
  let queuePosition = $state(0);
  let tr = $state<Transcription | null>(null);
  let loadError = $state<string | null>(null);
  let es: EventSource | null = null;

  async function loadResult() {
    try {
      tr = await api.transcription(id);
    } catch (e) {
      loadError = `The transcription files are missing: ${(e as Error).message}`;
    }
  }

  function listen() {
    es?.close();
    es = new EventSource(`/api/jobs/${id}/events`);
    let seen = 0;
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data) as PipelineEvent;
      // the stream replays history first; skip what the initial fetch already had
      seen++;
      if (seen <= events.length) return;
      events = [...events, ev];
      if (ev.type === "status") {
        if (meta) meta.status = ev.status;
        if (ev.status === "done" || ev.status === "error") {
          es?.close();
          refresh();
          app.refreshJobs();
        }
      }
    };
  }

  async function refresh() {
    try {
      const j = await api.job(id);
      meta = j.meta;
      events = j.events;
      queuePosition = j.queue_position;
      if (j.meta.status === "done" && !tr) await loadResult();
      if (j.meta.status === "queued" || j.meta.status === "running") {
        if (!es || es.readyState === EventSource.CLOSED) listen();
      }
    } catch (e) {
      loadError = (e as Error).message;
    }
  }

  onMount(refresh);
  onDestroy(() => es?.close());

  const summary = $derived.by(() => {
    if (!tr) return [];
    const r = tr.report;
    return [
      keyName(tr.key),
      `${Math.round(tr.tempo_bpm)} BPM`,
      `${tr.beats_per_bar}/4`,
      `A4 = ${r.tuning.reference_a4_hz.toFixed(1)} Hz`,
      fmtTime(tr.duration),
    ];
  });
</script>

<div class="page">
  {#if loadError && !meta}
    <div class="missing">
      <h1>Transcription not found</h1>
      <p>{loadError}</p>
      <a class="btn btn-secondary" href="#/new">New transcription</a>
    </div>
  {:else if meta}
    <header>
      <div class="title">
        <h1 title={meta.name}>{meta.name}</h1>
        {#if tr}
          <p class="facts">
            {#each summary as s, i (i)}<span>{s}</span>{/each}
          </p>
        {:else}
          <p class="facts"><span>{meta.input}</span></p>
        {/if}
      </div>
      {#if meta.status === "done"}
        <div class="actions">
          <a class="btn btn-secondary" href={api.zipUrl(id)} download>
            <FileArchive size={16} strokeWidth={1.5} />
            All files
          </a>
          <a class="btn btn-primary" href={api.fileUrl(id, "song.mid")} download>
            <ArrowDownToLine size={16} strokeWidth={1.5} />
            Download MIDI
          </a>
        </div>
      {/if}
    </header>

    {#if meta.status === "queued" || meta.status === "running"}
      <Progress {events} status={meta.status} {queuePosition} />
    {:else if meta.status === "error"}
      <div class="failed card">
        <h2>The transcription stopped</h2>
        <p class="msg">{meta.error}</p>
        <div class="row">
          <a class="btn btn-secondary" href="#/new">Try another file</a>
        </div>
      </div>
      {#if events.length}
        <h3 class="sub">Log</h3>
        <LogPanel {events} start={events.find((e) => e.t)?.t ?? null} />
      {/if}
    {:else if tr}
      <Results {id} {tr} />
      <Details {tr} {events} seconds={meta.seconds} />
    {:else if loadError}
      <p class="failed-load">{loadError}</p>
    {:else}
      <div class="skeleton" aria-busy="true" aria-label="Loading"></div>
    {/if}
    {#if meta.status === "done" && meta.seconds}
      <p class="foot meta">Transcribed in {fmtDuration(meta.seconds)} with the {meta.options.preset} preset</p>
    {/if}
  {/if}
</div>

<style>
  .page {
    max-width: 1440px;
    padding: 32px 32px 64px;
  }
  header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 24px;
    margin-bottom: 24px;
  }
  .title {
    min-width: 0;
  }
  h1 {
    font-size: 32px;
    line-height: 1.15;
    letter-spacing: -0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .facts {
    display: flex;
    flex-wrap: wrap;
    margin: 8px 0 0;
    font-family: var(--font-text);
    font-size: 16px;
    line-height: 24px;
    color: var(--text-2);
  }
  .facts span + span::before {
    content: "·";
    margin: 0 8px;
    color: var(--text-3);
  }
  .actions {
    display: flex;
    gap: 8px;
    flex: none;
  }
  .failed {
    max-width: 720px;
    padding: 24px;
  }
  .failed h2 {
    font-size: 20px;
    line-height: 28px;
  }
  .msg {
    margin: 8px 0 20px;
    font-family: var(--font-mono);
    font-size: 13px;
    line-height: 20px;
    color: var(--negative);
    white-space: pre-wrap;
  }
  .row {
    display: flex;
    gap: 8px;
  }
  .sub {
    margin: 32px 0 12px;
    font-family: var(--font-ui);
    font-size: 13px;
    font-weight: 500;
    color: var(--text-2);
  }
  .skeleton {
    height: 520px;
    border-radius: var(--r-xl);
    background: var(--raised);
  }
  .missing {
    max-width: 480px;
    padding-top: 48px;
  }
  .missing p {
    color: var(--text-2);
    font-family: var(--font-text);
    font-size: 16px;
  }
  .failed-load {
    color: var(--negative);
  }
  .foot {
    margin: 32px 0 0;
  }
  @media (max-width: 860px) {
    .page {
      padding: 24px 16px 48px;
    }
    header {
      flex-direction: column;
      align-items: stretch;
    }
    h1 {
      font-size: 26px;
      white-space: normal;
    }
    .actions .btn {
      flex: 1;
    }
  }
</style>
