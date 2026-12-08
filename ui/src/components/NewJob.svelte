<script lang="ts">
  import { ChevronDown, FileAudio, Upload, X } from "@lucide/svelte";
  import Segmented from "./Segmented.svelte";
  import Toggle from "./Toggle.svelte";
  import { api } from "../lib/api";
  import { app } from "../lib/store.svelte";
  import type { JobOptions } from "../lib/types";

  const DEFAULTS: JobOptions = {
    preset: "balanced",
    tuning: "12tet",
    a4_hz: null,
    match_recording_pitch: false,
    piano_range: true,
    expression: true,
    instrument: "auto",
    harmony_voices: 3,
    commercial_safe: false,
    stems: false,
  };

  function loadSaved(): JobOptions {
    try {
      const s = localStorage.getItem("m2m.options");
      if (s) return { ...DEFAULTS, ...JSON.parse(s) };
    } catch {
      /* storage unavailable */
    }
    return { ...DEFAULTS };
  }

  let opts = $state<JobOptions>(loadSaved());
  let tuningKind = $state<"12tet" | "12tet-expressive" | "edo" | "scala">(
    opts.tuning.endsWith("edo") ? "edo" : opts.tuning === "12tet-expressive" ? "12tet-expressive" : "12tet",
  );
  let edo = $state(opts.tuning.endsWith("edo") ? parseInt(opts.tuning) || 24 : 24);
  let refMode = $state<"detect" | "fixed">(opts.a4_hz ? "fixed" : "detect");
  let a4 = $state(opts.a4_hz ?? 440);
  let scala = $state<File | null>(null);
  let file = $state<File | null>(null);
  let fileDuration = $state<number | null>(null);
  let dragging = $state(false);
  let uploading = $state(false);
  let progress = $state(0);
  let error = $state<string | null>(null);
  let advanced = $state(false);
  let input: HTMLInputElement;

  const PRESETS = {
    fast: "Built-in signal processing only. Takes seconds and works offline, but dense mixes come out rough",
    balanced: "Demucs separates the stems, Basic Pitch and a piano model find the notes, Beat This! finds the beat",
    max: "Six-stem separation, a lead and backing vocal split and CREPE pitch tracking. The slowest and most detailed.",
  } as const;

  const TUNINGS = {
    "12tet": "Every note lands on one of the 88 piano keys, with no pitch bends. Vibrato and slides are snapped to the nearest semitone.",
    "12tet-expressive": "Notes are still whole semitones, but pitch bends keep slides and vibrato for playback",
    edo: "Equal divisions of the octave, written with per-note pitch bend (MPE style). For music that is not in 12-tone tuning.",
    scala: "Your own scale from a Scala .scl file, written with per-note pitch bend",
  } as const;

  const neuralMissing = $derived(app.health !== null && app.health.python === null && opts.preset !== "fast");

  function pick(f: File | null | undefined) {
    if (!f) return;
    error = null;
    file = f;
    fileDuration = null;
    const url = URL.createObjectURL(f);
    const a = new Audio();
    a.preload = "metadata";
    a.onloadedmetadata = () => {
      fileDuration = isFinite(a.duration) ? a.duration : null;
      URL.revokeObjectURL(url);
    };
    a.onerror = () => URL.revokeObjectURL(url);
    a.src = url;
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    dragging = false;
    pick(e.dataTransfer?.files?.[0]);
  }

  function size(b: number): string {
    return b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`;
  }
  function dur(s: number): string {
    return `${Math.floor(s / 60)}:${Math.round(s % 60).toString().padStart(2, "0")}`;
  }

  async function submit() {
    if (!file || uploading) return;
    error = null;
    opts.tuning = tuningKind === "edo" ? `${edo}edo` : tuningKind;
    opts.a4_hz = refMode === "fixed" ? a4 : null;
    if (tuningKind === "scala" && !scala) {
      error = "Choose a .scl file for the Scala tuning";
      return;
    }
    try {
      localStorage.setItem("m2m.options", JSON.stringify({ ...opts, tuning: tuningKind === "scala" ? "12tet" : opts.tuning }));
    } catch {
      /* storage unavailable */
    }
    uploading = true;
    progress = 0;
    try {
      const meta = await api.create(file, $state.snapshot(opts), tuningKind === "scala" ? scala : null, (f) => (progress = f));
      app.upsert(meta);
      app.refreshJobs();
      app.go(`#/job/${meta.id}`);
    } catch (e) {
      error = (e as Error).message;
    } finally {
      uploading = false;
    }
  }
</script>

<div class="page">
  <header>
    <h1>Transcribe a recording</h1>
    <p class="lede">
      Vocals, harmonies, bass and drums each become their own MIDI track, snapped to the keys of a piano and marked
      with the dynamics you hear
    </p>
  </header>

  <div class="grid">
    <section
      class="drop"
      class:dragging
      class:has-file={file !== null}
      aria-label="Audio file"
      ondragover={(e) => {
        e.preventDefault();
        dragging = true;
      }}
      ondragleave={() => (dragging = false)}
      ondrop={onDrop}
    >
      <input
        bind:this={input}
        class="sr-only"
        type="file"
        accept="audio/*,.mp3,.wav,.flac,.ogg,.m4a,.aac,.opus"
        onchange={(e) => pick((e.currentTarget as HTMLInputElement).files?.[0])}
      />

      <figure class="sample" aria-hidden="true">
        <svg viewBox="0 0 480 168" preserveAspectRatio="xMidYMid meet">
          <g class="lanes">
            {#each [24, 64, 104, 144] as y}<line x1="0" x2="480" y1={y} y2={y} />{/each}
            {#each [96, 192, 288, 384] as x}<line x1={x} x2={x} y1="8" y2="160" class="bar" />{/each}
          </g>
          <!-- lead vocal -->
          {#each [[12, 30, 40, 0.45], [56, 26, 28, 0.55], [86, 22, 52, 0.6], [110, 18, 50, 0.7], [132, 30, 70, 0.75], [204, 16, 64, 0.8], [222, 22, 74, 0.85], [248, 14, 60, 0.9], [264, 26, 86, 0.95], [334, 18, 78, 1], [354, 42, 76, 1], [400, 70, 68, 1]] as [x, y, w, o]}
            <rect x={x} y={y} width={w} height="7" rx="3.5" fill="#2f5f8f" opacity={o} />
          {/each}
          <!-- harmony -->
          {#each [[132, 44, 70, 0.5], [264, 40, 86, 0.6], [354, 52, 40, 0.7], [400, 80, 68, 0.75]] as [x, y, w, o]}
            <rect x={x} y={y} width={w} height="7" rx="3.5" fill="#3b8a85" opacity={o} />
          {/each}
          <!-- bass -->
          {#each [[0, 120, 44, 0.5], [48, 120, 44, 0.55], [96, 126, 92, 0.65], [192, 116, 44, 0.75], [240, 116, 44, 0.8], [288, 110, 92, 0.9], [384, 120, 92, 1]] as [x, y, w, o]}
            <rect x={x} y={y} width={w} height="7" rx="3.5" fill="#a8741a" opacity={o} />
          {/each}
          <!-- drums -->
          {#each Array.from({ length: 20 }, (_, i) => i * 24) as x, i}
            <rect x={x + 2} y={i % 4 === 2 ? 148 : 154} width="6" height="6" rx="3" fill="#8a877f" opacity={0.4 + (i / 20) * 0.6} />
          {/each}
        </svg>
        <figcaption>
          <span class="dyn">p</span>
          <svg class="hairpin" viewBox="0 0 200 12" preserveAspectRatio="none"><path d="M2 6 L198 1 M2 6 L198 11" /></svg>
          <span class="dyn">f</span>
        </figcaption>
      </figure>

      {#if file}
        <div class="file">
          <FileAudio size={16} strokeWidth={1.5} />
          <div class="file-text">
            <span class="file-name" title={file.name}>{file.name}</span>
            <span class="meta">{size(file.size)}{fileDuration ? ` · ${dur(fileDuration)}` : ""}</span>
          </div>
          <button class="icon-btn" aria-label="Remove file" onclick={() => (file = null)} disabled={uploading}>
            <X size={16} strokeWidth={1.5} />
          </button>
        </div>
        {#if uploading}
          <div class="upload" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(progress * 100)}>
            <div style={`transform: scaleX(${progress})`}></div>
          </div>
        {/if}
        <div class="actions">
          <button class="btn btn-primary btn-lg" onclick={submit} disabled={uploading}>
            {uploading ? (progress < 1 ? `Uploading ${Math.round(progress * 100)}%` : "Starting") : "Transcribe"}
          </button>
          <button class="btn btn-ghost btn-lg" onclick={() => input.click()} disabled={uploading}>Choose another</button>
        </div>
      {:else}
        <div class="prompt">
          <p class="title">Drop a song here</p>
          <p class="hint">MP3, WAV, FLAC, OGG or M4A, any length</p>
          <button class="btn btn-primary btn-lg" onclick={() => input.click()}>
            <Upload size={16} strokeWidth={1.5} />
            Choose a file
          </button>
        </div>
      {/if}
      {#if error}<p class="error" role="alert">{error}</p>{/if}
    </section>

    <section class="settings card" aria-label="Settings">
      <div class="field">
        <span class="label" id="l-preset">Quality</span>
        <Segmented
          label="Quality"
          bind:value={opts.preset}
          options={[
            { value: "fast", label: "Fast" },
            { value: "balanced", label: "Balanced" },
            { value: "max", label: "Max" },
          ]}
        />
        <p class="hint">{PRESETS[opts.preset]}</p>
        {#if neuralMissing}
          <p class="note">The Python models aren't installed, so this runs with the built-in methods instead</p>
        {/if}
      </div>

      <div class="field">
        <span class="label">Source</span>
        <Segmented
          label="Source"
          bind:value={opts.instrument}
          options={[
            { value: "auto", label: "Band" },
            { value: "piano", label: "Piano" },
            { value: "guitar", label: "Guitar" },
            { value: "voice", label: "Voice" },
          ]}
        />
        <p class="hint">
          {opts.instrument === "auto"
            ? "Splits a full mix into vocals, bass, drums and instruments. Solo recordings are recognised on their own."
            : `Treats the whole recording as solo ${opts.instrument}`}
        </p>
      </div>

      <div class="field">
        <label class="label" for="tuning">Tuning</label>
        <div class="select">
          <select id="tuning" bind:value={tuningKind}>
            <option value="12tet">12-tone, piano keys only</option>
            <option value="12tet-expressive">12-tone with pitch bends</option>
            <option value="edo">Equal division of the octave</option>
            <option value="scala">Scala scale file</option>
          </select>
          <ChevronDown size={16} strokeWidth={1.5} />
        </div>
        {#if tuningKind === "edo"}
          <div class="inline">
            <input type="number" min="5" max="72" bind:value={edo} aria-label="Steps per octave" />
            <span class="hint">steps per octave</span>
          </div>
        {:else if tuningKind === "scala"}
          <label class="btn btn-secondary btn-sm filepick">
            <input class="sr-only" type="file" accept=".scl" onchange={(e) => (scala = (e.currentTarget as HTMLInputElement).files?.[0] ?? null)} />
            {scala ? scala.name : "Choose .scl file"}
          </label>
        {/if}
        <p class="hint">{TUNINGS[tuningKind]}</p>
      </div>

      <div class="field">
        <span class="label">Reference pitch</span>
        <Segmented
          label="Reference pitch"
          bind:value={refMode}
          options={[
            { value: "detect", label: "Detect" },
            { value: "fixed", label: "Set A4" },
          ]}
        />
        {#if refMode === "fixed"}
          <div class="inline">
            <input type="number" min="380" max="480" step="0.1" bind:value={a4} aria-label="A4 in hertz" />
            <span class="hint">Hz</span>
          </div>
        {:else}
          <p class="hint">Measures the recording's A4, so a band tuned to 432 Hz or a sharp vinyl transfer still lands on the right keys</p>
        {/if}
      </div>

      <button class="disclosure" aria-expanded={advanced} onclick={() => (advanced = !advanced)}>
        <span>More options</span>
        <ChevronDown size={16} strokeWidth={1.5} />
      </button>
      {#if advanced}
        <div class="advanced">
          <Toggle bind:checked={opts.piano_range} label="Keep notes on the 88 keys" hint="Moves notes outside A0 to C8 by an octave" />
          <Toggle
            bind:checked={opts.match_recording_pitch}
            label="Play in tune with the recording"
            hint="Fine-tunes the MIDI channels to the measured A4"
          />
          <Toggle bind:checked={opts.expression} label="Expression curves" hint="CC11 swells inside held vocal and string notes" />
          <Toggle bind:checked={opts.stems} label="Save separated stems" hint="Adds a WAV per stem to the download" />
          <Toggle
            bind:checked={opts.commercial_safe}
            label="Commercial-use models only"
            hint="Skips models whose weights are licensed for research"
          />
          <div class="toggle-like">
            <div>
              <label class="label" for="voices">Harmony voices</label>
              <p class="hint">Most separate harmony lines to extract</p>
            </div>
            <input id="voices" type="number" min="0" max="6" bind:value={opts.harmony_voices} />
          </div>
        </div>
      {/if}
    </section>
  </div>
</div>

<style>
  .page {
    max-width: 1200px;
    padding: 48px 32px 64px;
  }
  header {
    max-width: 680px;
    margin-bottom: 32px;
  }
  h1 {
    font-size: 36px;
    line-height: 1.12;
    letter-spacing: -0.01em;
  }
  .lede {
    margin: 12px 0 0;
    font-family: var(--font-text);
    font-size: 18px;
    line-height: 28px;
    color: var(--text-2);
  }
  .grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 360px;
    gap: 24px;
    align-items: start;
  }

  .drop {
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 472px;
    padding: 32px;
    border-radius: var(--r-xl);
    border: 1px dashed var(--line-strong);
    background: var(--card);
    transition:
      border-color var(--fast) var(--ease),
      background-color var(--fast) var(--ease);
  }
  .drop.dragging {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 4%, var(--card));
  }
  .drop.has-file {
    border-style: solid;
    border-color: var(--line);
  }

  .sample {
    width: 100%;
    max-width: 480px;
    margin: 8px 0 32px;
  }
  .sample svg {
    display: block;
    width: 100%;
    height: auto;
  }
  .lanes line {
    stroke: var(--line);
    stroke-width: 1;
  }
  .lanes .bar {
    stroke-dasharray: 2 4;
  }
  figcaption {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 12px;
    padding: 0 4px;
    font-size: 18px;
    color: var(--text-2);
  }
  .hairpin {
    flex: 1;
    height: 12px;
  }
  .hairpin path {
    fill: none;
    stroke: var(--text-3);
    stroke-width: 1.25;
    vector-effect: non-scaling-stroke;
  }

  .prompt {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
  }
  .prompt .title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 22px;
    line-height: 28px;
    font-variation-settings: "opsz" 48;
  }
  .prompt .hint {
    margin: 4px 0 20px;
  }

  .file {
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    max-width: 480px;
    padding: 12px 12px 12px 16px;
    border-radius: var(--r-lg);
    background: var(--raised);
    color: var(--text-2);
  }
  .file-text {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
  }
  .file-name {
    color: var(--text);
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .upload {
    width: 100%;
    max-width: 480px;
    height: 4px;
    margin-top: 12px;
    border-radius: 2px;
    background: var(--raised);
    overflow: hidden;
  }
  .upload div {
    height: 100%;
    background: var(--accent);
    transform-origin: left;
    transition: transform var(--med) var(--ease);
  }
  .actions {
    display: flex;
    gap: 8px;
    margin-top: 20px;
  }
  .error {
    margin: 16px 0 0;
    max-width: 480px;
    padding: 8px 12px;
    border-radius: var(--r-md);
    background: var(--negative-soft);
    color: var(--negative);
    font-size: 13px;
  }

  .settings {
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 24px;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .field .hint,
  .note {
    margin: 0;
  }
  .note {
    font-size: 13px;
    line-height: 20px;
    color: var(--accent-ink);
  }
  .select {
    position: relative;
    color: var(--text-3);
  }
  .select select {
    width: 100%;
    appearance: none;
    padding-right: 36px;
    color: var(--text);
    cursor: pointer;
  }
  .select :global(svg) {
    position: absolute;
    right: 12px;
    top: 10px;
    pointer-events: none;
  }
  .inline {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .inline input {
    width: 96px;
  }
  .filepick {
    align-self: flex-start;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
  }
  .disclosure {
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 36px;
    margin: -8px -8px -12px;
    padding: 0 8px;
    border: 0;
    border-radius: var(--r-md);
    background: transparent;
    color: var(--text-2);
    font-size: 13px;
    font-weight: 500;
    transition:
      background-color var(--fast) var(--ease),
      color var(--fast) var(--ease);
  }
  .disclosure:hover {
    background: var(--raised);
    color: var(--text);
  }
  .disclosure :global(svg) {
    transition: transform var(--med) var(--ease);
  }
  .disclosure[aria-expanded="true"] :global(svg) {
    transform: rotate(180deg);
  }
  .advanced {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding-top: 16px;
    border-top: 1px solid var(--line);
  }
  .toggle-like {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
  }
  .toggle-like p {
    margin: 0;
  }
  .toggle-like input {
    width: 64px;
  }

  @media (max-width: 1080px) {
    .grid {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 860px) {
    .page {
      padding: 32px 16px 48px;
    }
    h1 {
      font-size: 30px;
    }
    .lede {
      font-size: 16px;
      line-height: 24px;
    }
    .drop {
      min-height: 0;
      padding: 24px 16px;
    }
  }
</style>
