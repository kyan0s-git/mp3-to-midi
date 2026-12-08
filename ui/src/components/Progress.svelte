<script lang="ts">
  import { Check } from "@lucide/svelte";
  import { onDestroy } from "svelte";
  import LogPanel from "./LogPanel.svelte";
  import type { PipelineEvent, Status } from "../lib/types";

  interface Props {
    events: PipelineEvent[];
    status: Status;
    queuePosition: number;
  }
  let { events, status, queuePosition }: Props = $props();

  const STAGES: [string, string][] = [
    ["decode", "Read the audio"],
    ["tuning", "Measure the reference pitch"],
    ["separation", "Separate the stems"],
    ["analysis", "Find the beat and key"],
    ["vocals", "Transcribe the vocals"],
    ["bass", "Transcribe the bass"],
    ["drums", "Transcribe the drums"],
    ["instruments", "Transcribe the instruments"],
    ["fusion", "Snap to the 12 keys and clean up"],
    ["dynamics", "Measure the dynamics"],
  ];

  let now = $state(Date.now());
  const timer = setInterval(() => (now = Date.now()), 250);
  onDestroy(() => clearInterval(timer));

  const stageEvents = $derived(events.filter((e) => e.type === "stage") as Extract<PipelineEvent, { type: "stage" }>[]);
  const current = $derived(stageEvents.length ? stageEvents[stageEvents.length - 1].name : null);
  const currentIndex = $derived(current ? STAGES.findIndex(([k]) => k === current) : -1);
  const start = $derived(stageEvents[0]?.t ?? null);
  const startedAt = $derived(new Map(stageEvents.map((e) => [e.name, e.t ?? 0])));

  function took(i: number): string {
    const a = startedAt.get(STAGES[i][0]);
    if (!a) return "";
    const next = STAGES.slice(i + 1).map(([k]) => startedAt.get(k)).find((t) => t);
    const end = next ?? (i === currentIndex ? now : null);
    if (!end) return "";
    const s = (end - a) / 1000;
    return s < 0.1 ? "" : s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)}:${Math.round(s % 60).toString().padStart(2, "0")}`;
  }

  const lastLog = $derived.by(() => {
    for (let i = events.length - 1; i >= 0; i--) {
      const e = events[i];
      if (e.type === "stage") return null;
      if (e.type === "log") return e.message;
    }
    return null;
  });
  const elapsed = $derived(start ? Math.max(0, (now - start) / 1000) : 0);
</script>

<div class="progress">
  <div class="card steps">
    <div class="head">
      <h2>{status === "queued" ? "Waiting to start" : "Transcribing"}</h2>
      <span class="meta">
        {#if status === "queued"}
          {queuePosition > 0 ? `${queuePosition} ahead in the queue` : "Starting"}
        {:else}
          {Math.floor(elapsed / 60)}:{Math.floor(elapsed % 60).toString().padStart(2, "0")} elapsed
        {/if}
      </span>
    </div>
    <ol>
      {#each STAGES as [key, label], i (key)}
        {@const state = status === "queued" || currentIndex < 0 ? "todo" : i < currentIndex ? "done" : i === currentIndex ? "now" : "todo"}
        <li data-state={state}>
          <span class="marker" aria-hidden="true">
            {#if state === "done"}<Check size={12} strokeWidth={2} />{/if}
          </span>
          <span class="name">
            {label}
            {#if state === "now" && lastLog}<span class="detail">{lastLog}</span>{/if}
          </span>
          <span class="meta">{state === "todo" ? "" : took(i)}</span>
        </li>
      {/each}
    </ol>
  </div>
  <div class="logwrap">
    <h3>Log</h3>
    <LogPanel {events} start={start} />
  </div>
</div>

<style>
  .progress {
    display: grid;
    grid-template-columns: minmax(0, 420px) minmax(0, 1fr);
    gap: 24px;
    align-items: start;
  }
  .steps {
    padding: 20px 8px 12px;
  }
  .head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding: 0 12px 12px;
  }
  h2 {
    font-size: 20px;
    line-height: 28px;
    font-variation-settings: "opsz" 36;
  }
  ol {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li {
    position: relative;
    display: grid;
    grid-template-columns: 20px minmax(0, 1fr) auto;
    align-items: start;
    column-gap: 12px;
    padding: 8px 12px;
    border-radius: var(--r-md);
    transition: background-color var(--med) var(--ease);
  }
  li:not(:last-child)::after {
    content: "";
    position: absolute;
    left: 21.5px;
    top: 30px;
    bottom: -6px;
    width: 1px;
    background: var(--line-strong);
  }
  .marker {
    display: grid;
    place-items: center;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 1px solid var(--line-strong);
    background: var(--card);
    color: var(--card);
    transition:
      background-color var(--med) var(--ease),
      border-color var(--med) var(--ease);
  }
  li[data-state="done"] .marker {
    background: var(--text);
    border-color: var(--text);
  }
  li[data-state="now"] {
    background: var(--raised);
  }
  li[data-state="now"] .marker {
    border: 6px solid var(--accent);
    background: var(--card);
  }
  .name {
    display: flex;
    flex-direction: column;
    color: var(--text-3);
  }
  li[data-state="done"] .name,
  li[data-state="now"] .name {
    color: var(--text);
  }
  li[data-state="now"] .name {
    font-weight: 500;
  }
  .detail {
    margin-top: 2px;
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 16px;
    font-weight: 400;
    color: var(--text-3);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  li .meta {
    line-height: 20px;
  }
  .logwrap {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .logwrap :global(.log) {
    max-height: 488px;
    min-height: 240px;
  }
  h3 {
    font-family: var(--font-ui);
    font-size: 13px;
    font-weight: 500;
    line-height: 20px;
    color: var(--text-2);
  }
  @media (max-width: 1080px) {
    .progress {
      grid-template-columns: 1fr;
    }
  }
</style>
