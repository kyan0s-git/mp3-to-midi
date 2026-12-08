<script lang="ts">
  import LogPanel from "./LogPanel.svelte";
  import { keyName } from "../lib/api";
  import type { PipelineEvent, Transcription } from "../lib/types";

  interface Props {
    tr: Transcription;
    events: PipelineEvent[];
    seconds: number | null;
  }
  let { tr, events }: Props = $props();
  let showLog = $state(false);

  const t = $derived(tr.report.tuning);
  const into = $derived(t.intonation);
  const cents = $derived(t.reference_cents);
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  const systemLine = $derived(
    t.system === "12-TET"
      ? t.pitch_bends
        ? "12-tone equal temperament with pitch bends"
        : "12-tone equal temperament, playable on a piano"
      : t.system,
  );
  const signed = (x: number) => (x < 0 ? `−${Math.abs(x).toFixed(1)}` : x.toFixed(1));
  const COMPONENT_LABELS: Record<string, string> = {
    htdemucs: "Demucs, 4 stems",
    htdemucs_6s: "Demucs, 6 stems",
    dsp: "Built-in",
    provided: "Provided stems",
    midside: "Mid and side",
    karaoke: "RoFormer karaoke",
    pyin: "pYIN",
    crepe: "CREPE",
    salience: "Built-in multi-pitch",
    "basic-pitch": "Basic Pitch",
    piano: "Piano model",
    "dsp-beats": "Built-in",
    "beat-this": "Beat This!",
    "drums-dsp": "Built-in",
    "pyin+onsets": "pYIN with onsets",
  };
  const COMPONENT_NAMES: Record<string, string> = {
    separation: "Separation",
    karaoke: "Lead and backing split",
    f0: "Vocal pitch",
    poly: "Instrument notes",
    piano: "Piano notes",
    bass: "Bass",
    drums: "Drums",
    beats: "Beat",
  };
</script>

<div class="details">
  <section class="card tuning">
    <h2>Tuning</h2>
    <p class="lead">{systemLine}</p>
    <dl>
      <div>
        <dt>Recording's A4</dt>
        <dd>{t.reference_a4_hz.toFixed(1)} Hz <span class="muted">{cents >= 0 ? "+" : "−"}{Math.abs(cents).toFixed(0)} cents</span></dd>
      </div>
      <div>
        <dt>Notes checked</dt>
        <dd>{into.notes}</dd>
      </div>
      <div>
        <dt>Average distance from the key</dt>
        <dd>{into.mean_abs_cents.toFixed(0)} cents</dd>
      </div>
      <div>
        <dt>Near a quarter tone</dt>
        <dd>{pct(into.quarter_tone_share)}</dd>
      </div>
    </dl>
    <p class="verdict" class:warn={into.microtonal}>
      {into.verdict.charAt(0).toUpperCase() + into.verdict.slice(1)}
    </p>
  </section>

  <section class="card">
    <h2>Dynamics</h2>
    <dl>
      <div>
        <dt>Loudness</dt>
        <dd>{signed(tr.report.dynamics.integrated_lufs)} LUFS</dd>
      </div>
      <div>
        <dt>Loudness range</dt>
        <dd>{tr.report.dynamics.loudness_range_db.toFixed(1)} dB</dd>
      </div>
    </dl>
    <p class="explain">
      Velocities follow each stem's measured loudness, so a passage 12 dB softer plays at half the velocity. Markings
      change only when the level settles in a new band.
    </p>
  </section>

  <section class="card">
    <h2>Analysis</h2>
    <dl>
      <div>
        <dt>Key</dt>
        <dd>{keyName(tr.key)}{#if tr.report.key && tr.report.key.confidence < 0.3}<span class="muted">, ambiguous</span>{/if}</dd>
      </div>
      <div>
        <dt>Tempo</dt>
        <dd>{tr.tempo_bpm.toFixed(1)} BPM, {tr.beats_per_bar}/4</dd>
      </div>
      {#each Object.entries(tr.report.components ?? {}) as [k, v] (k)}
        <div>
          <dt>{COMPONENT_NAMES[k] ?? k}</dt>
          <dd>{COMPONENT_LABELS[v] ?? v}</dd>
        </div>
      {/each}
    </dl>
  </section>

  {#if tr.report.warnings?.length}
    <section class="card warnings">
      <h2>Worth checking</h2>
      <ul>
        {#each tr.report.warnings as w, i (i)}<li>{w}</li>{/each}
      </ul>
    </section>
  {/if}
</div>

<div class="logblock">
  <button class="disclosure" aria-expanded={showLog} onclick={() => (showLog = !showLog)}>
    {showLog ? "Hide log" : "Show log"}
  </button>
  {#if showLog}
    <LogPanel {events} start={events.find((e) => e.t)?.t ?? null} follow={false} />
  {/if}
</div>

<style>
  .details {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 16px;
    margin-top: 24px;
    align-items: start;
  }
  .card {
    padding: 20px;
  }
  h2 {
    font-size: 18px;
    line-height: 24px;
    font-variation-settings: "opsz" 36;
  }
  .lead,
  .explain {
    margin: 8px 0 0;
    font-family: var(--font-text);
    font-size: 15px;
    line-height: 22px;
    color: var(--text-2);
  }
  .explain {
    margin-top: 16px;
    font-size: 14px;
    line-height: 20px;
    color: var(--text-3);
  }
  dl {
    margin: 16px 0 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  dl div {
    display: flex;
    justify-content: space-between;
    gap: 16px;
  }
  dt {
    color: var(--text-2);
  }
  dd {
    margin: 0;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  .mono {
    font-family: var(--font-mono);
    font-size: 12px;
  }
  .muted {
    color: var(--text-3);
  }
  .verdict {
    margin: 16px 0 0;
    padding-top: 12px;
    border-top: 1px solid var(--line);
    font-family: var(--font-text);
    font-size: 14px;
    line-height: 20px;
    color: var(--text-2);
  }
  .verdict.warn {
    color: var(--accent-ink);
  }
  .warnings ul {
    margin: 12px 0 0;
    padding-left: 16px;
    font-family: var(--font-text);
    font-size: 14px;
    line-height: 20px;
    color: var(--text-2);
  }
  .warnings li + li {
    margin-top: 8px;
  }
  .logblock {
    margin-top: 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .disclosure {
    align-self: flex-start;
    height: 32px;
    padding: 0 12px;
    border: 0;
    border-radius: var(--r-md);
    background: transparent;
    color: var(--text-2);
    font-size: 13px;
    font-weight: 500;
    margin-left: -12px;
    transition:
      background-color var(--fast) var(--ease),
      color var(--fast) var(--ease);
  }
  .disclosure:hover {
    background: var(--raised);
    color: var(--text);
  }
</style>
