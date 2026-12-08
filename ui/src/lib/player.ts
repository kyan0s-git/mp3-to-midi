import type { Part } from "./types";

/**
 * Plays the transcription with small Web Audio voices, optionally together
 * with the original recording. The clock is the AudioContext; the <audio>
 * element is nudged back into sync when it drifts.
 */
export class Player {
  ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private noise: AudioBuffer | null = null;
  private parts: Part[] = [];
  private audible: boolean[] = [];
  private cursor: number[] = [];
  private timer: number | null = null;
  private startCtx = 0;
  private startPos = 0;
  private live: { src: AudioScheduledSourceNode; gain: GainNode; end: number }[] = [];
  playing = false;
  midiOn = true;
  recordingOn = true;
  duration = 0;
  audio: HTMLAudioElement | null = null;
  onEnd: (() => void) | null = null;

  load(parts: Part[], duration: number, audioUrl: string | null) {
    this.stop();
    this.parts = parts.map((p) => ({ ...p, notes: [...p.notes].sort((a, b) => a.onset - b.onset) }));
    this.audible = parts.map(() => true);
    this.duration = duration;
    if (this.audio) this.audio.pause();
    this.audio = audioUrl ? new Audio(audioUrl) : null;
    if (this.audio) {
      this.audio.preload = "auto";
      this.audio.volume = 0.8;
    }
  }

  setAudible(i: number, on: boolean) {
    this.audible[i] = on;
  }

  private ensure() {
    if (this.ctx) return;
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.55;
    const comp = this.ctx.createDynamicsCompressor();
    comp.threshold.value = -14;
    comp.ratio.value = 4;
    this.master.connect(comp).connect(this.ctx.destination);
    const len = this.ctx.sampleRate;
    this.noise = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
  }

  get position(): number {
    if (!this.playing || !this.ctx) return this.startPos;
    return Math.min(this.duration, this.startPos + this.ctx.currentTime - this.startCtx);
  }

  async play(from?: number) {
    this.ensure();
    const ctx = this.ctx!;
    if (ctx.state === "suspended") await ctx.resume();
    if (from !== undefined) this.startPos = Math.max(0, Math.min(from, this.duration));
    if (this.startPos >= this.duration - 0.05) this.startPos = 0;
    this.stopVoices();
    this.cursor = this.parts.map((p) => {
      const i = p.notes.findIndex((n) => n.onset >= this.startPos);
      return i < 0 ? p.notes.length : i;
    });
    this.startCtx = ctx.currentTime + 0.06;
    this.playing = true;
    if (this.audio) {
      this.audio.currentTime = this.startPos;
      this.audio.muted = !this.recordingOn;
      this.audio.play().catch(() => undefined);
    }
    this.tick();
    this.timer = window.setInterval(() => this.tick(), 40);
  }

  pause() {
    this.startPos = this.position;
    this.playing = false;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.stopVoices();
    this.audio?.pause();
  }

  stop() {
    this.pause();
    this.startPos = 0;
  }

  seek(t: number) {
    const was = this.playing;
    if (was) this.pause();
    this.startPos = Math.max(0, Math.min(t, this.duration));
    if (was) this.play();
  }

  setRecording(on: boolean) {
    this.recordingOn = on;
    if (this.audio) this.audio.muted = !on;
  }

  setMidi(on: boolean) {
    this.midiOn = on;
    if (!on) this.stopVoices();
  }

  private stopVoices() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    for (const v of this.live) {
      try {
        v.gain.gain.cancelScheduledValues(now);
        v.gain.gain.setTargetAtTime(0, now, 0.01);
        v.src.stop(now + 0.05);
      } catch {
        /* already stopped */
      }
    }
    this.live = [];
  }

  private tick() {
    const ctx = this.ctx!;
    const pos = this.position;
    if (pos >= this.duration) {
      this.pause();
      this.startPos = 0;
      this.onEnd?.();
      return;
    }
    // keep the recording within 60 ms of the clock
    if (this.audio && !this.audio.paused && Math.abs(this.audio.currentTime - pos) > 0.06) {
      this.audio.currentTime = pos;
    }
    const horizon = pos + 0.25;
    this.parts.forEach((p, pi) => {
      const notes = p.notes;
      let i = this.cursor[pi];
      while (i < notes.length && notes[i].onset < horizon) {
        const n = notes[i];
        if (this.midiOn && this.audible[pi] && n.onset >= pos - 0.02) {
          const when = this.startCtx + (n.onset - this.startPos);
          this.voice(p, n.pitch, n.velocity, Math.max(when, ctx.currentTime), n.offset - n.onset);
        }
        i++;
      }
      this.cursor[pi] = i;
    });
    const now = ctx.currentTime;
    this.live = this.live.filter((v) => v.end > now);
  }

  private voice(p: Part, pitch: number, vel: number, when: number, dur: number) {
    const ctx = this.ctx!;
    const g = ctx.createGain();
    const amp = Math.pow(vel / 127, 1.6) * 0.32;
    g.connect(this.master!);
    if (p.is_drum) {
      this.drum(pitch, amp, when, g);
      return;
    }
    const f = 440 * Math.pow(2, (pitch - 69) / 12);
    const osc = ctx.createOscillator();
    const role = p.role;
    const sustained = role === "lead_vocal" || role === "harmony" || role === "backing_vocal" || role === "melody";
    osc.type = role === "bass" ? "triangle" : sustained ? "sawtooth" : "triangle";
    osc.frequency.value = f;
    let node: AudioNode = osc;
    if (sustained || role === "bass") {
      const lp = ctx.createBiquadFilter();
      lp.type = "lowpass";
      lp.frequency.value = role === "bass" ? 900 : Math.min(4000, f * 5);
      lp.Q.value = 0.4;
      osc.connect(lp);
      node = lp;
    }
    node.connect(g);
    const end = when + Math.max(0.08, dur);
    g.gain.setValueAtTime(0, when);
    if (sustained) {
      g.gain.linearRampToValueAtTime(amp * 0.55, when + 0.03);
      g.gain.setValueAtTime(amp * 0.55, end);
      g.gain.setTargetAtTime(0, end, 0.04);
    } else {
      // plucked/struck: fast attack, decay towards a low sustain
      g.gain.linearRampToValueAtTime(amp, when + 0.005);
      g.gain.setTargetAtTime(amp * 0.25, when + 0.01, role === "bass" ? 0.35 : 0.5);
      g.gain.setTargetAtTime(0, end, 0.08);
    }
    osc.start(when);
    osc.stop(end + 0.5);
    this.live.push({ src: osc, gain: g, end: end + 0.5 });
  }

  private drum(pitch: number, amp: number, when: number, g: GainNode) {
    const ctx = this.ctx!;
    if (pitch === 35 || pitch === 36) {
      const o = ctx.createOscillator();
      o.frequency.setValueAtTime(120, when);
      o.frequency.exponentialRampToValueAtTime(42, when + 0.12);
      o.connect(g);
      g.gain.setValueAtTime(amp * 1.6, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.3);
      o.start(when);
      o.stop(when + 0.32);
      this.live.push({ src: o, gain: g, end: when + 0.32 });
      return;
    }
    const s = ctx.createBufferSource();
    s.buffer = this.noise;
    const f = ctx.createBiquadFilter();
    const hat = pitch === 42 || pitch === 44 || pitch === 46;
    f.type = hat ? "highpass" : "bandpass";
    f.frequency.value = hat ? 7000 : 1800;
    s.connect(f).connect(g);
    const len = hat ? 0.05 : 0.16;
    g.gain.setValueAtTime(amp * (hat ? 0.5 : 1.1), when);
    g.gain.exponentialRampToValueAtTime(0.001, when + len);
    s.start(when);
    s.stop(when + len + 0.02);
    this.live.push({ src: s, gain: g, end: when + len + 0.02 });
  }
}
