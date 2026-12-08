export type Status = "queued" | "running" | "done" | "error";

export interface JobOptions {
  preset: "fast" | "balanced" | "max";
  tuning: string;
  a4_hz: number | null;
  match_recording_pitch: boolean;
  piano_range: boolean;
  expression: boolean;
  instrument: "auto" | "piano" | "guitar" | "voice";
  harmony_voices: number;
  commercial_safe: boolean;
  stems: boolean;
}

export interface PartSummary {
  name: string;
  role: string;
  notes: number;
}

export interface JobMeta {
  id: string;
  name: string;
  input: string;
  created: number;
  status: Status;
  options: JobOptions;
  seconds: number | null;
  error: string | null;
  summary: { key?: string | null; tempo_bpm?: number; duration?: number; parts?: PartSummary[] } | null;
}

export type PipelineEvent =
  | { type: "stage"; name: string; index: number; total: number; t?: number }
  | { type: "log"; level: "info" | "warn"; message: string; t?: number }
  | { type: "done"; seconds: number; t?: number }
  | { type: "status"; status: Status; message?: string; t?: number };

export interface Note {
  pitch: number;
  onset: number;
  offset: number;
  velocity: number;
  confidence: number;
  cents: number;
  sources: string[];
}

export interface DynamicMark {
  time: number;
  text: string;
  level_db: number;
}

export interface Part {
  name: string;
  role: string;
  program: number;
  is_drum: boolean;
  notes: Note[];
  dynamics: DynamicMark[];
  expression: [number, number][];
  meta: Record<string, unknown> | null;
}

export interface Transcription {
  parts: Part[];
  duration: number;
  beats: number[];
  downbeats: number[];
  beats_per_bar: number;
  tempo_bpm: number;
  key: string | null;
  tuning: string;
  report: Report;
}

export interface Report {
  preset: string;
  components: Record<string, string>;
  warnings: string[];
  timings_s: Record<string, number>;
  dynamics: { integrated_lufs: number; loudness_range_db: number; curve: [number, number][] };
  tuning: {
    system: string;
    reference_a4_hz: number;
    reference_cents: number;
    reference_confidence: number;
    pitch_bends: boolean;
    piano_range: boolean;
    match_recording_pitch: boolean;
    intonation: {
      notes: number;
      mean_abs_cents: number;
      off_grid_share: number;
      quarter_tone_share: number;
      microtonal: boolean;
      verdict: string;
    };
  };
  harmony?: { lead_doubled_ratio?: number; voices?: { part: string; meta: { label: string } }[] };
  key?: { name: string; confidence: number } | null;
  stems_present?: string[];
  bleed_notes_removed?: number;
}

export interface ComponentInfo {
  name: string;
  stage: string;
  description: string;
  license: string;
  commercial_ok: boolean;
  available: boolean;
  native: boolean;
}

export interface Health {
  version: string;
  python: string | null;
  stages: string[];
}
