<script lang="ts">
  import { onMount } from "svelte";
  import { noteName } from "../lib/api";
  import type { Part } from "../lib/types";

  interface Props {
    parts: Part[];
    colors: string[];
    visible: boolean[];
    duration: number;
    beats: number[];
    downbeats: number[];
    curve: [number, number][];
    dynPart: number;
    position: number;
    playing: boolean;
    zoom: number;
    onseek: (t: number) => void;
  }
  let { parts, colors, visible, duration, beats, downbeats, curve, dynPart, position, playing, zoom, onseek }: Props = $props();

  const GUTTER = 56;
  const ROLL_H = 400;
  const LANE_H = 104;
  const DRUM_H = 44;

  let scroller: HTMLDivElement;
  let roll: HTMLCanvasElement;
  let lane: HTMLCanvasElement;
  let width = $state(800);
  let scrollLeft = $state(0);
  let fontsReady = $state(false);
  let hover = $state<{ x: number; y: number; text: string } | null>(null);

  const pxPerSec = $derived(Math.max(8, ((width - GUTTER) / Math.max(duration, 1)) * zoom));
  const contentW = $derived(duration * pxPerSec);

  // pitch range of the visible parts, ignoring the odd stray note at either end
  const range = $derived.by(() => {
    const ps: number[] = [];
    parts.forEach((p, i) => {
      if (!visible[i] || p.is_drum) return;
      for (const n of p.notes) ps.push(n.pitch);
    });
    if (!ps.length) return [48, 72];
    ps.sort((a, b) => a - b);
    const q = (f: number) => ps[Math.min(ps.length - 1, Math.max(0, Math.round(f * (ps.length - 1))))];
    let lo = q(0.01);
    let hi = q(0.99);
    lo -= 2;
    hi += 2;
    while (hi - lo < 24) {
      lo--;
      hi++;
    }
    return [Math.max(21, lo), Math.min(108, hi)];
  });
  const showDrums = $derived(parts.some((p, i) => p.is_drum && visible[i] && p.notes.length));

  const tx = (t: number) => GUTTER + t * pxPerSec - scrollLeft;
  const isBlack = (p: number) => [1, 3, 6, 8, 10].includes(((p % 12) + 12) % 12);

  function css(name: string): string {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function setup(c: HTMLCanvasElement, h: number): CanvasRenderingContext2D {
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(width * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(width * dpr);
      c.height = Math.round(h * dpr);
    }
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }

  function rr(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
    r = Math.min(r, h / 2, w / 2);
    g.beginPath();
    g.roundRect(x, y, w, h, r);
  }

  function grid(g: CanvasRenderingContext2D, h: number, top: number, withBeats = true) {
    const t0 = scrollLeft / pxPerSec;
    const t1 = t0 + (width - GUTTER) / pxPerSec;
    const beatPx = beats.length > 1 ? (beats[beats.length - 1] - beats[0]) / (beats.length - 1) * pxPerSec : 0;
    if (withBeats && beatPx >= 10) {
      g.strokeStyle = css("--roll-grid");
      g.lineWidth = 1;
      g.beginPath();
      for (const b of beats) {
        if (b < t0 || b > t1) continue;
        const x = Math.round(tx(b)) + 0.5;
        g.moveTo(x, top);
        g.lineTo(x, h);
      }
      g.stroke();
    }
    g.strokeStyle = css("--roll-bar");
    g.beginPath();
    for (const b of downbeats) {
      if (b < t0 || b > t1) continue;
      const x = Math.round(tx(b)) + 0.5;
      g.moveTo(x, top);
      g.lineTo(x, h);
    }
    g.stroke();
  }

  function drawRoll() {
    if (!roll) return;
    const g = setup(roll, ROLL_H);
    const [lo, hi] = range;
    const pitchH = ROLL_H - (showDrums ? DRUM_H : 0) - 20;
    const rows = hi - lo + 1;
    const rowH = pitchH / rows;
    const yOf = (p: number) => 20 + (hi - p) * rowH;
    g.fillStyle = css("--roll-bg");
    g.fillRect(0, 0, width, ROLL_H);

    // black-key rows
    g.fillStyle = css("--roll-grid");
    for (let p = lo; p <= hi; p++) if (isBlack(p)) g.fillRect(GUTTER, yOf(p), width - GUTTER, rowH);
    // octave lines at C
    g.strokeStyle = css("--roll-bar");
    g.lineWidth = 1;
    g.beginPath();
    for (let p = lo; p <= hi; p++) {
      if (p % 12 === 0) {
        const y = Math.round(yOf(p) + rowH) + 0.5;
        g.moveTo(GUTTER, y);
        g.lineTo(width, y);
      }
    }
    g.stroke();
    grid(g, ROLL_H, 20);

    // bar numbers
    g.font = `400 11px ${css("--font-mono")}`;
    g.fillStyle = css("--text-3");
    g.textBaseline = "middle";
    const barPx = downbeats.length > 1 ? ((downbeats[downbeats.length - 1] - downbeats[0]) / (downbeats.length - 1)) * pxPerSec : 0;
    const every = barPx > 0 ? Math.max(1, Math.ceil(36 / barPx)) : 0;
    if (every) {
      downbeats.forEach((b, i) => {
        if (i % every) return;
        const x = tx(b);
        if (x < GUTTER - 2 || x > width) return;
        g.fillText(String(i + 1), x + 4, 10);
      });
    }

    // notes; the derived melody is drawn as an outline over the parts it comes from
    const t0 = scrollLeft / pxPerSec - 1;
    const t1 = t0 + (width - GUTTER) / pxPerSec + 2;
    const drumY = ROLL_H - DRUM_H;
    parts.forEach((p, i) => {
      if (!visible[i]) return;
      const outline = p.role === "melody";
      for (const n of p.notes) {
        if (n.offset < t0 || n.onset > t1) continue;
        const x = tx(n.onset);
        const a = 0.3 + 0.7 * (n.velocity / 127);
        if (p.is_drum) {
          const lanes: Record<number, number> = { 36: 2, 35: 2, 38: 1, 40: 1, 42: 0, 44: 0, 46: 0 };
          const k = lanes[n.pitch] ?? 1;
          const y = drumY + 8 + k * 10;
          g.globalAlpha = a;
          g.fillStyle = colors[i];
          rr(g, x - 3, y, 6, 6, 3);
          g.fill();
          continue;
        }
        if (n.pitch < lo || n.pitch > hi) continue;
        const w = Math.max(3, (n.offset - n.onset) * pxPerSec - 1);
        const y = yOf(n.pitch) + 1;
        const h = Math.max(2, rowH - 2);
        rr(g, x, y, w, h, Math.min(3, h / 2));
        if (outline) {
          g.globalAlpha = 0.9;
          g.strokeStyle = colors[i];
          g.lineWidth = 1.25;
          g.stroke();
        } else {
          g.globalAlpha = a;
          g.fillStyle = colors[i];
          g.fill();
        }
      }
    });
    g.globalAlpha = 1;

    if (showDrums) {
      g.strokeStyle = css("--roll-bar");
      g.beginPath();
      g.moveTo(GUTTER, drumY + 0.5);
      g.lineTo(width, drumY + 0.5);
      g.stroke();
    }

    // keyboard gutter
    g.fillStyle = css("--card");
    g.fillRect(0, 0, GUTTER, ROLL_H);
    for (let p = lo; p <= hi; p++) {
      const y = yOf(p);
      g.fillStyle = isBlack(p) ? css("--key-black") : css("--key-white");
      g.fillRect(isBlack(p) ? 40 : 28, y + 0.5, isBlack(p) ? 16 : 28, Math.max(1, rowH - 1));
    }
    g.fillStyle = css("--text-3");
    g.font = `400 10px ${css("--font-mono")}`;
    g.textBaseline = "middle";
    for (let p = lo; p <= hi; p++) {
      if (p % 12 === 0 && rowH >= 4) g.fillText(noteName(p), 0, yOf(p) + rowH / 2);
    }
    if (showDrums) {
      g.fillText("Drums", 0, drumY + DRUM_H / 2);
    }
    g.strokeStyle = css("--line-strong");
    g.beginPath();
    g.moveTo(GUTTER + 0.5, 0);
    g.lineTo(GUTTER + 0.5, ROLL_H);
    g.stroke();

    playhead(g, ROLL_H);
  }

  function playhead(g: CanvasRenderingContext2D, h: number) {
    const x = tx(position);
    if (x < GUTTER || x > width) return;
    g.strokeStyle = css("--accent");
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(Math.round(x) + 0.5, 0);
    g.lineTo(Math.round(x) + 0.5, h);
    g.stroke();
  }

  function drawLane() {
    if (!lane) return;
    const g = setup(lane, LANE_H);
    g.fillStyle = css("--card");
    g.fillRect(0, 0, width, LANE_H);
    grid(g, LANE_H, 0, false);
    const top = 36;
    const bottom = LANE_H - 8;
    const yOf = (db: number) => top + ((Math.min(0, Math.max(-36, db)) / -36) * (bottom - top));
    // song loudness, relative to its loudest half-second
    if (curve.length > 1) {
      const peak = Math.max(...curve.map((c) => c[1]));
      g.beginPath();
      g.moveTo(tx(curve[0][0]), bottom);
      for (const [t, db] of curve) g.lineTo(tx(t), yOf(db - peak));
      g.lineTo(tx(curve[curve.length - 1][0]), bottom);
      g.closePath();
      g.fillStyle = css("--raised");
      g.fill();
      g.beginPath();
      curve.forEach(([t, db], i) => (i ? g.lineTo(tx(t), yOf(db - peak)) : g.moveTo(tx(t), yOf(db - peak))));
      g.strokeStyle = css("--text-3");
      g.lineWidth = 1;
      g.stroke();
    }
    // markings of the selected part, engraved
    const p = parts[dynPart];
    if (p) {
      const marks = p.dynamics;
      g.textBaseline = "alphabetic";
      for (let k = 0; k < marks.length; k++) {
        const m = marks[k];
        const x = tx(m.time);
        if (m.text === "cresc." || m.text === "dim.") {
          const next = marks.slice(k + 1).find((d) => !d.text.endsWith(".") && d.text !== "sfz");
          const x1 = next ? tx(next.time) - 8 : x + 64;
          if (x1 < GUTTER || x > width) continue;
          const mid = 20;
          g.strokeStyle = css("--text-2");
          g.lineWidth = 1.25;
          g.beginPath();
          if (m.text === "cresc.") {
            g.moveTo(x1, mid - 6);
            g.lineTo(x, mid);
            g.lineTo(x1, mid + 6);
          } else {
            g.moveTo(x, mid - 6);
            g.lineTo(x1, mid);
            g.lineTo(x, mid + 6);
          }
          g.stroke();
          continue;
        }
        g.font = `italic 600 ${m.text === "sfz" ? 14 : 17}px "Fraunces Variable", Georgia, serif`;
        const w = g.measureText(m.text).width;
        // the marking in force when the view starts scrolls with it, pinned to the left edge
        const nextLevel = marks.slice(k + 1).find((d) => !d.text.endsWith(".") && d.text !== "sfz");
        let xd = x;
        if (x < GUTTER + 4 && m.text !== "sfz") {
          if (nextLevel && tx(nextLevel.time) < GUTTER + w + 16) continue;
          xd = GUTTER + 6;
        } else if (x < GUTTER || x > width) continue;
        xd = Math.min(xd, width - w - 6);
        g.fillStyle = m.text === "sfz" ? css("--accent-ink") : xd !== x ? css("--text-2") : css("--text");
        g.fillText(m.text, xd, 26);
      }
    }
    g.fillStyle = css("--card");
    g.fillRect(0, 0, GUTTER, LANE_H);
    g.strokeStyle = css("--line-strong");
    g.beginPath();
    g.moveTo(GUTTER + 0.5, 0);
    g.lineTo(GUTTER + 0.5, LANE_H);
    g.stroke();
    g.fillStyle = css("--text-3");
    g.font = `400 10px ${css("--font-mono")}`;
    g.textBaseline = "middle";
    g.fillText("0 dB", 0, yOf(0));
    g.fillText("−24", 0, yOf(-24));
    playhead(g, LANE_H);
  }

  // redraw whenever anything it reads changes
  $effect(() => {
    void [parts, colors, visible, duration, beats, downbeats, curve, dynPart, position, width, scrollLeft, zoom, fontsReady, range, showDrums];
    drawRoll();
    drawLane();
  });

  // keep the playhead in view while playing
  $effect(() => {
    if (!playing || !scroller) return;
    const x = position * pxPerSec;
    const view = width - GUTTER;
    if (x < scroller.scrollLeft || x > scroller.scrollLeft + view * 0.85) {
      scroller.scrollLeft = Math.max(0, x - view * 0.15);
    }
  });

  // keep the time under the centre when zooming
  let lastZoom = 1;
  $effect(() => {
    const z = zoom;
    if (!scroller || z === lastZoom) return;
    const view = width - GUTTER;
    const centre = (scroller.scrollLeft + view / 2) / (((width - GUTTER) / Math.max(duration, 1)) * lastZoom);
    lastZoom = z;
    queueMicrotask(() => (scroller.scrollLeft = Math.max(0, centre * pxPerSec - view / 2)));
  });

  function timeAt(e: PointerEvent): number {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    return Math.max(0, Math.min(duration, (e.clientX - r.left - GUTTER + scrollLeft) / pxPerSec));
  }

  let scrubbing = false;
  function down(e: PointerEvent) {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    if (e.clientX - r.left < GUTTER) return;
    scrubbing = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    onseek(timeAt(e));
  }
  function move(e: PointerEvent) {
    if (scrubbing) {
      onseek(timeAt(e));
      return;
    }
    // hover readout for notes
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    if (x < GUTTER || y > ROLL_H) {
      hover = null;
      return;
    }
    const t = (x - GUTTER + scrollLeft) / pxPerSec;
    const [lo, hi] = range;
    const rowH = (ROLL_H - (showDrums ? DRUM_H : 0) - 20) / (hi - lo + 1);
    const pitch = hi - Math.floor((y - 20) / rowH);
    for (let i = parts.length - 1; i >= 0; i--) {
      const p = parts[i];
      if (!visible[i] || p.is_drum || p.role === "melody") continue;
      const n = p.notes.find((n) => n.pitch === pitch && n.onset <= t && n.offset >= t);
      if (n) {
        hover = { x, y, text: `${noteName(n.pitch)} · velocity ${n.velocity} · ${p.name}` };
        return;
      }
    }
    hover = null;
  }
  function up() {
    scrubbing = false;
  }

  onMount(() => {
    const ro = new ResizeObserver(() => (width = scroller.clientWidth));
    ro.observe(scroller);
    width = scroller.clientWidth;
    document.fonts.load('italic 600 17px "Fraunces Variable"').finally(() => (fontsReady = true));
    const mq = matchMedia("(prefers-color-scheme: dark)");
    const redraw = () => {
      drawRoll();
      drawLane();
    };
    mq.addEventListener("change", redraw);
    return () => {
      ro.disconnect();
      mq.removeEventListener("change", redraw);
    };
  });
</script>

<div class="score">
  <div
    class="scroller"
    bind:this={scroller}
    onscroll={() => (scrollLeft = scroller.scrollLeft)}
    onpointerdown={down}
    onpointermove={move}
    onpointerup={up}
    onpointerleave={() => (hover = null)}
    role="slider"
    tabindex="0"
    aria-label="Playback position"
    aria-valuemin="0"
    aria-valuemax={Math.round(duration)}
    aria-valuenow={Math.round(position)}
    onkeydown={(e) => {
      if (e.key === "ArrowRight") onseek(Math.min(duration, position + 5));
      else if (e.key === "ArrowLeft") onseek(Math.max(0, position - 5));
      else return;
      e.preventDefault();
    }}
  >
    <div class="spacer" style={`width:${contentW + GUTTER}px`}>
      <div class="sticky" style={`width:${width}px`}>
        <canvas bind:this={roll} style={`height:${ROLL_H}px`}></canvas>
        <div class="lane-label"><span>Dynamics</span><span class="pname">{parts[dynPart]?.name ?? ""}</span></div>
        <canvas bind:this={lane} style={`height:${LANE_H}px`}></canvas>
      </div>
    </div>
    {#if hover}
      <div class="tip meta" style={`left:${Math.min(hover.x + 12, width - 220)}px; top:${hover.y + 16}px`}>{hover.text}</div>
    {/if}
  </div>
</div>

<style>
  .score {
    position: relative;
    border-radius: var(--r-xl);
    border: 1px solid var(--line);
    background: var(--card);
    overflow: hidden;
  }
  .scroller {
    position: relative;
    overflow-x: auto;
    overflow-y: hidden;
    cursor: text;
    scrollbar-width: thin;
  }
  .scroller:focus-visible {
    outline-offset: -2px;
  }
  .spacer {
    min-width: 100%;
  }
  .sticky {
    position: sticky;
    left: 0;
  }
  canvas {
    display: block;
    width: 100%;
  }
  .lane-label {
    display: flex;
    gap: 8px;
    align-items: baseline;
    height: 32px;
    padding: 8px 16px 0 64px;
    border-top: 1px solid var(--line);
    font-size: 12px;
    line-height: 16px;
    color: var(--text-3);
    background: var(--card);
  }
  .pname {
    color: var(--text-2);
  }
  .tip {
    position: absolute;
    z-index: 2;
    pointer-events: none;
    padding: 4px 8px;
    border-radius: var(--r-sm);
    background: var(--text);
    color: var(--bg);
    white-space: nowrap;
  }
</style>
