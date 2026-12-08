<script lang="ts">
  import { Download, Minus, Pause, Play, Plus, SkipBack } from "@lucide/svelte";
  import { onDestroy } from "svelte";
  import Score from "./Score.svelte";
  import { api, fmtTime, noteName, slug } from "../lib/api";
  import { dynamicsLine, partColor, pitchRange, roleLabel } from "../lib/parts";
  import { Player } from "../lib/player";
  import type { Transcription } from "../lib/types";

  interface Props {
    id: string;
    tr: Transcription;
  }
  let { id, tr }: Props = $props();

  const parts = $derived(tr.parts);
  const colors = $derived(parts.map((p, i) => partColor(p, i, parts)));
  // the derived melody duplicates other parts: shown as an outline, silent by default
  let visible = $state<boolean[]>([]);
  let audible = $state<boolean[]>([]);
  let dynPart = $state(0);
  let position = $state(0);
  let playing = $state(false);
  let recordingOn = $state(true);
  let midiOn = $state(true);
  let zoom = $state(1);

  const player = new Player();
  let raf = 0;

  $effect.pre(() => {
    visible = tr.parts.map((p) => p.role !== "melody");
    audible = tr.parts.map((p) => p.role !== "melody");
    const lead = tr.parts.findIndex((p) => p.role !== "melody" && !p.is_drum && p.dynamics.length > 0);
    dynPart = lead < 0 ? 0 : lead;
    player.load(tr.parts, tr.duration, api.audioUrl(id));
    tr.parts.forEach((p, i) => player.setAudible(i, p.role !== "melody"));
    player.onEnd = () => {
      playing = false;
      position = 0;
    };
  });

  function frame() {
    position = player.position;
    if (player.playing) raf = requestAnimationFrame(frame);
  }

  async function toggle() {
    if (player.playing) {
      player.pause();
      playing = false;
      position = player.position;
      cancelAnimationFrame(raf);
    } else {
      await player.play();
      playing = true;
      raf = requestAnimationFrame(frame);
    }
  }

  function seek(t: number) {
    player.seek(t);
    position = t;
  }

  function toggleAudible(i: number) {
    audible[i] = !audible[i];
    visible[i] = audible[i];
    player.setAudible(i, audible[i]);
  }

  function onKey(e: KeyboardEvent) {
    const t = e.target as HTMLElement;
    if (e.code === "Space" && !["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(t.tagName) && t.getAttribute("role") !== "switch") {
      e.preventDefault();
      toggle();
    }
  }

  onDestroy(() => {
    player.stop();
    player.audio?.pause();
    cancelAnimationFrame(raf);
    player.ctx?.close();
  });

  const range = (i: number) => {
    const r = pitchRange(tr.parts[i]);
    return r ? `${noteName(r[0])}–${noteName(r[1])}` : "";
  };
  const fileFor = (name: string) => `parts/${slug(name)}.mid`;
</script>

<svelte:window onkeydown={onKey} />

<div class="transport">
  <div class="left">
    <button class="btn btn-primary play" onclick={toggle} aria-label={playing ? "Pause" : "Play"}>
      {#if playing}<Pause size={16} strokeWidth={1.5} />{:else}<Play size={16} strokeWidth={1.5} />{/if}
    </button>
    <button class="icon-btn" onclick={() => seek(0)} aria-label="Back to start"><SkipBack size={16} strokeWidth={1.5} /></button>
    <span class="time"><span>{fmtTime(position)}</span><span class="of">/ {fmtTime(tr.duration)}</span></span>
  </div>
  <div class="right">
    <div class="mix" role="group" aria-label="What to hear">
      <button
        aria-pressed={recordingOn}
        onclick={() => {
          recordingOn = !recordingOn;
          player.setRecording(recordingOn);
        }}>Recording</button
      >
      <button
        aria-pressed={midiOn}
        onclick={() => {
          midiOn = !midiOn;
          player.setMidi(midiOn);
        }}>MIDI</button
      >
    </div>
    <div class="zoom" role="group" aria-label="Zoom">
      <button class="icon-btn" onclick={() => (zoom = Math.max(1, zoom / 1.5))} disabled={zoom <= 1} aria-label="Zoom out"><Minus size={16} strokeWidth={1.5} /></button>
      <span class="meta">{Math.round(zoom * 100)}%</span>
      <button class="icon-btn" onclick={() => (zoom = Math.min(40, zoom * 1.5))} aria-label="Zoom in"><Plus size={16} strokeWidth={1.5} /></button>
    </div>
  </div>
</div>

<Score
  {parts}
  {colors}
  {visible}
  duration={tr.duration}
  beats={tr.beats}
  downbeats={tr.downbeats}
  curve={tr.report.dynamics?.curve ?? []}
  {dynPart}
  {position}
  {playing}
  {zoom}
  onseek={seek}
/>

<section class="parts" aria-label="Parts">
  <div class="thead">
    <span></span>
    <span>Part</span>
    <span class="num">Notes</span>
    <span>Range</span>
    <span>Dynamics</span>
    <span></span>
  </div>
  {#each parts as p, i (i)}
    <div class="tr" class:selected={dynPart === i}>
      <button
        class="swatch"
        role="switch"
        aria-checked={audible[i]}
        aria-label={`Show and play ${p.name}`}
        title={audible[i] ? "Shown and playing" : "Hidden and muted"}
        style={`--c:${colors[i]}`}
        onclick={() => toggleAudible(i)}
      ></button>
      <button class="name" onclick={() => (dynPart = i)} aria-pressed={dynPart === i} disabled={p.is_drum}>
        <span class="pn">{p.name}</span>
        <span class="role">{typeof p.meta?.label === "string" ? p.meta.label : roleLabel(p.role)}</span>
      </button>
      <span class="num meta">{p.notes.length}</span>
      <span class="meta">{range(i)}</span>
      <span class="dyns">
        {#each dynamicsLine(p).slice(0, 7) as d, k (k)}<span class="dyn">{d}</span>{/each}
      </span>
      <a class="icon-btn" href={api.fileUrl(id, fileFor(p.name))} download aria-label={`Download ${p.name} MIDI`}>
        <Download size={16} strokeWidth={1.5} />
      </a>
    </div>
  {/each}
</section>

<style>
  .transport {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 12px;
  }
  .left,
  .right {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .right {
    gap: 16px;
  }
  .play {
    width: 36px;
    padding: 0;
  }
  .time {
    display: flex;
    gap: 8px;
    margin-left: 4px;
    font-family: var(--font-mono);
    font-size: 13px;
  }
  .of {
    color: var(--text-3);
  }
  .mix {
    display: flex;
    gap: 2px;
    padding: 2px;
    border-radius: var(--r-md);
    background: var(--raised);
  }
  .mix button {
    height: 28px;
    padding: 0 12px;
    border: 0;
    border-radius: var(--r-sm);
    background: transparent;
    color: var(--text-3);
    font-size: 13px;
    font-weight: 500;
    transition:
      background-color var(--fast) var(--ease),
      color var(--fast) var(--ease);
  }
  .mix button[aria-pressed="true"] {
    background: var(--card);
    color: var(--text);
    box-shadow:
      var(--shadow-sm),
      inset 0 0 0 1px var(--line);
  }
  .zoom {
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .zoom .meta {
    min-width: 40px;
    text-align: center;
  }
  .zoom .icon-btn:disabled {
    opacity: 0.4;
    cursor: default;
  }

  .parts {
    margin-top: 24px;
    border-radius: var(--r-xl);
    border: 1px solid var(--line);
    background: var(--card);
    padding: 4px 8px 8px;
  }
  .thead,
  .tr {
    display: grid;
    grid-template-columns: 32px minmax(160px, 1.4fr) 64px minmax(88px, 0.7fr) minmax(0, 1.6fr) 32px;
    align-items: center;
    column-gap: 12px;
    padding: 0 8px;
  }
  .thead {
    height: 36px;
    font-size: 12px;
    color: var(--text-3);
    border-bottom: 1px solid var(--line);
  }
  .num {
    text-align: right;
  }
  .tr {
    min-height: 52px;
    border-radius: var(--r-md);
    transition: background-color var(--fast) var(--ease);
  }
  .tr + .tr {
    margin-top: 2px;
  }
  .tr:hover {
    background: var(--raised);
  }
  .tr.selected {
    background: var(--raised);
  }
  .swatch {
    justify-self: center;
    width: 16px;
    height: 16px;
    padding: 0;
    border-radius: 4px;
    border: 1.5px solid var(--c);
    background: var(--c);
    transition: background-color var(--fast) var(--ease);
  }
  .swatch[aria-checked="false"] {
    background: transparent;
  }
  .name {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    min-width: 0;
    padding: 6px 0;
    border: 0;
    background: transparent;
    text-align: left;
  }
  .name:disabled {
    cursor: default;
  }
  .pn {
    max-width: 100%;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .role {
    max-width: 100%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: 12px;
    line-height: 16px;
    color: var(--text-3);
  }
  .dyns {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    font-size: 16px;
    color: var(--text-2);
  }
  @media (max-width: 860px) {
    .transport {
      flex-wrap: wrap;
    }
    .thead,
    .tr {
      grid-template-columns: 24px minmax(0, 1fr) 48px 32px;
    }
    .thead span:nth-child(4),
    .thead span:nth-child(5),
    .tr > :nth-child(4),
    .tr > :nth-child(5) {
      display: none;
    }
  }
</style>
