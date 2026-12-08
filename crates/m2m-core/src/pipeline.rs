//! End-to-end pipeline: audio -> stems -> per-part transcription -> MIDI.
//!
//! Stages: decode, reference tuning, separation, beats/key, vocals (lead +
//! harmony voices), bass, drums, other instruments, fusion, tuning system,
//! dynamics, export. Each stage uses the best component available for the
//! preset (neural models via the Python worker when installed, native DSP
//! otherwise) and records what it used in the report.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::audio::{self, resample};
use crate::beats::{self, BeatGrid};
use crate::dsp::loudness;
use crate::dsp::onset::detect_onsets;
use crate::dynamics::{self, DynamicsParams};
use crate::fusion::{fit_range, merge_duplicates, remove_cross_stem_bleed};
use crate::harmony::{analyze_voice, assign_voices_to_lead, lead_doubling_ratio, section_summary, split_lead_doubles, sync_to_lead};
use crate::key::{self, Key};
use crate::midi::{self, ExportOptions};
use crate::ml::{self, Scratch, Worker};
use crate::pitch::melody::{hybrid, predominant_f0};
use crate::pitch::pyin::{pyin, PyinParams};
use crate::pitch::segment::{f0_to_notes, SegmentParams};
use crate::pitch::{range, F0Curve};
use crate::poly::{salience_notes, SalienceParams};
use crate::separation;
use crate::tuning::{self, Reference, TuningSystem};
use crate::types::{Audio, Note, Part, Role, Section, Transcription};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    Fast,
    Balanced,
    Max,
}

impl Preset {
    pub fn parse(s: &str) -> Result<Preset> {
        Ok(match s {
            "fast" => Preset::Fast,
            "balanced" => Preset::Balanced,
            "max" => Preset::Max,
            _ => bail!("unknown preset '{s}' (fast, balanced, max)"),
        })
    }
    fn prefs(self, stage: &str) -> Vec<&'static str> {
        use Preset::*;
        match (stage, self) {
            ("separation", Fast) => vec!["dsp"],
            ("separation", Balanced) => vec!["htdemucs", "dsp"],
            ("separation", Max) => vec!["htdemucs_6s", "htdemucs", "dsp"],
            ("karaoke", Max) => vec!["karaoke", "midside"],
            ("karaoke", _) => vec!["midside"],
            ("f0", Max) => vec!["crepe", "pyin"],
            ("f0", _) => vec!["pyin"],
            ("poly", Fast) => vec!["salience"],
            ("poly", _) => vec!["basic-pitch", "salience"],
            ("piano", Fast) => vec!["salience"],
            ("piano", _) => vec!["piano", "basic-pitch", "salience"],
            ("beats", Fast) => vec!["dsp-beats"],
            ("beats", _) => vec!["beat-this", "dsp-beats"],
            _ => vec![],
        }
    }
}

/// What the user wants transcribed when the input is a single instrument.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Instrument {
    #[default]
    Auto,
    Piano,
    Guitar,
    Voice,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Options {
    pub preset: Preset,
    pub tuning: TuningSystem,
    /// None = estimate the recording's reference pitch; Some(hz) = force A4.
    pub a4_hz: Option<f64>,
    /// Retune the MIDI (RPN fine tuning) so it plays along with the recording.
    pub match_recording_pitch: bool,
    /// Keep every pitched note inside the 88 piano keys (octave folding).
    pub piano_range: bool,
    pub max_harmony_voices: usize,
    pub commercial_safe: bool,
    pub instrument: Instrument,
    pub save_stems: bool,
    pub expression: bool,
    /// Per-stage component overrides, e.g. {"separation": "dsp"}.
    pub overrides: BTreeMap<String, String>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            preset: Preset::Balanced,
            tuning: TuningSystem::TwelveTet,
            a4_hz: None,
            match_recording_pitch: false,
            piano_range: true,
            max_harmony_voices: 3,
            commercial_safe: false,
            instrument: Instrument::Auto,
            save_stems: false,
            expression: true,
            overrides: BTreeMap::new(),
        }
    }
}

/// Progress events for CLIs and the UI.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Stage { name: String, index: usize, total: usize },
    Log { level: String, message: String },
    Done { seconds: f64 },
}

pub type Progress = Arc<dyn Fn(Event) + Send + Sync>;

pub const STAGES: [&str; 10] = ["decode", "tuning", "separation", "analysis", "vocals", "bass", "drums", "instruments", "fusion", "dynamics"];

/// Components, their licenses and whether they may be used commercially.
pub struct Component {
    pub name: &'static str,
    pub stage: &'static str,
    pub description: &'static str,
    pub license: &'static str,
    pub commercial_ok: bool,
    /// Needs the Python worker (and this key in its probe result).
    pub python: Option<&'static str>,
}

pub const COMPONENTS: &[Component] = &[
    Component { name: "dsp", stage: "separation", description: "HPSS + stereo panning masks (built in)", license: "this project", commercial_ok: true, python: None },
    Component { name: "htdemucs", stage: "separation", description: "Hybrid Transformer Demucs, 4 stems", license: "MIT", commercial_ok: true, python: Some("demucs") },
    Component { name: "htdemucs_6s", stage: "separation", description: "Demucs 6 stems (adds guitar, piano)", license: "MIT", commercial_ok: true, python: Some("demucs") },
    Component { name: "midside", stage: "karaoke", description: "mid/side lead-backing split (built in)", license: "this project", commercial_ok: true, python: None },
    Component { name: "karaoke", stage: "karaoke", description: "Mel-RoFormer karaoke lead/backing model", license: "model weights: check provider (non-commercial)", commercial_ok: false, python: Some("audio_separator") },
    Component { name: "pyin", stage: "f0", description: "probabilistic YIN (built in)", license: "this project", commercial_ok: true, python: None },
    Component { name: "crepe", stage: "f0", description: "CREPE neural pitch tracker", license: "MIT", commercial_ok: true, python: Some("torchcrepe") },
    Component { name: "salience", stage: "poly", description: "CQT harmonic-sum multi-pitch (built in)", license: "this project", commercial_ok: true, python: None },
    Component { name: "basic-pitch", stage: "poly", description: "Spotify Basic Pitch", license: "Apache-2.0", commercial_ok: true, python: Some("basic_pitch") },
    Component { name: "piano", stage: "piano", description: "high-resolution piano transcription (Kong et al.) with velocity", license: "MIT", commercial_ok: true, python: Some("piano_transcription_inference") },
    Component { name: "dsp-beats", stage: "beats", description: "tempogram + dynamic-programming beat tracker (built in)", license: "this project", commercial_ok: true, python: None },
    Component { name: "beat-this", stage: "beats", description: "Beat This! (ISMIR 2024)", license: "MIT", commercial_ok: true, python: Some("beat_this") },
];

pub fn component_status(worker: Option<&Worker>) -> Vec<Value> {
    let probe = worker.map(|w| w.probe()).unwrap_or_default();
    COMPONENTS
        .iter()
        .map(|c| {
            let available = c.python.is_none_or(|k| probe.get(k).copied().unwrap_or(false));
            json!({"name": c.name, "stage": c.stage, "description": c.description, "license": c.license,
                   "commercial_ok": c.commercial_ok, "available": available, "native": c.python.is_none()})
        })
        .collect()
}

struct Run {
    opt: Options,
    progress: Progress,
    worker: Option<Worker>,
    probe: BTreeMap<String, bool>,
    used: BTreeMap<String, String>,
    warnings: Vec<String>,
    timings: BTreeMap<String, f64>,
    stage_i: usize,
}

impl Run {
    fn log(&self, msg: impl Into<String>) {
        (self.progress)(Event::Log { level: "info".into(), message: msg.into() });
    }
    fn warn(&mut self, msg: impl Into<String>) {
        let m = msg.into();
        (self.progress)(Event::Log { level: "warn".into(), message: m.clone() });
        self.warnings.push(m);
    }
    fn stage(&mut self, name: &str) -> Instant {
        self.stage_i += 1;
        (self.progress)(Event::Stage { name: name.into(), index: self.stage_i, total: STAGES.len() });
        Instant::now()
    }
    fn end(&mut self, name: &str, t0: Instant) {
        self.timings.insert(name.into(), (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0);
    }
    fn available(&self, name: &str) -> bool {
        let Some(c) = COMPONENTS.iter().find(|c| c.name == name) else { return false };
        if self.opt.commercial_safe && !c.commercial_ok {
            return false;
        }
        match c.python {
            None => true,
            Some(k) => self.worker.is_some() && self.probe.get(k).copied().unwrap_or(false),
        }
    }
    /// First available component for a stage (override first), noting fallbacks.
    fn choose(&mut self, stage: &str) -> String {
        let mut prefs: Vec<String> = self.opt.preset.prefs(stage).into_iter().map(String::from).collect();
        if let Some(o) = self.opt.overrides.get(stage) {
            prefs.insert(0, o.clone());
        }
        let wanted = prefs.first().cloned().unwrap_or_default();
        let pick = prefs.iter().find(|p| self.available(p)).cloned().unwrap_or_else(|| prefs.last().cloned().unwrap_or_default());
        if pick != wanted {
            let why = if COMPONENTS.iter().any(|c| c.name == wanted && !c.commercial_ok) && self.opt.commercial_safe { "not licensed for commercial use" } else { "not installed" };
            self.warnings.push(format!("{stage}: '{wanted}' {why}, using '{pick}'"));
        }
        self.used.insert(stage.into(), pick.clone());
        pick
    }
    fn fell_back(&mut self, stage: &str, from: &str, to: &str, e: &anyhow::Error) {
        self.warn(format!("{stage}: '{from}' failed ({e:#}); using '{to}'"));
        self.used.insert(stage.into(), to.into());
    }
    fn log_fn(&self) -> impl Fn(&str) + 'static {
        let p = self.progress.clone();
        move |m: &str| p(Event::Log { level: "info".into(), message: m.to_string() })
    }
}

pub struct Output {
    pub transcription: Transcription,
    pub stems: BTreeMap<String, Audio>,
    pub reference: Reference,
    pub export: ExportOptions,
}

/// Shift pitch by `cents` (and time by the same factor) by resampling; used to
/// bring a detuned recording onto A=440 before a model that assumes it.
fn retune(a: &Audio, cents: f64) -> Audio {
    if cents.abs() < 8.0 {
        return a.clone();
    }
    // Reinterpret the samples at sr*factor and resample back to sr: every
    // frequency is multiplied by `factor` and every time by 1/factor.
    let factor = 2f64.powf(-cents / 1200.0);
    let virt = (a.sr as f64 * factor).round() as u32;
    resample(&Audio { channels: a.channels.clone(), sr: virt }, a.sr)
}

fn scale_times(notes: &mut [Note], k: f64) {
    for n in notes.iter_mut() {
        n.onset *= k;
        n.offset *= k;
        if let Some(b) = n.bend.as_mut() {
            for p in b.iter_mut() {
                p.0 *= k;
            }
        }
    }
}

pub fn transcribe(input: &Path, out_dir: Option<&Path>, opt: Options, progress: Progress) -> Result<Output> {
    let t_start = Instant::now();
    let worker = if opt.preset == Preset::Fast && opt.overrides.is_empty() { None } else { Worker::discover() };
    let probe = worker.as_ref().map(|w| w.probe()).unwrap_or_default();
    let mut run = Run { opt, progress: progress.clone(), worker, probe, used: BTreeMap::new(), warnings: vec![], timings: BTreeMap::new(), stage_i: 0 };
    if run.worker.is_none() && run.opt.preset != Preset::Fast {
        run.warn("Python ML worker not found: using built-in DSP components (install the Python extras for neural models)");
    }
    let scratch = Scratch::new(out_dir.map(|d| d.join("_work")).as_deref())?;

    // ---- decode
    let t = run.stage("decode");
    let mix = audio::load(input, audio::DEFAULT_SR, 2)?;
    run.log(format!("decoded {:.1} s, {} Hz", mix.duration(), mix.sr));
    if mix.duration() < 0.5 {
        bail!("audio is too short ({:.2} s)", mix.duration());
    }
    let mix_db = mix.rms_db();
    run.end("decode", t);

    // ---- reference tuning
    let t = run.stage("tuning");
    let mut reference = match run.opt.a4_hz {
        Some(hz) => Reference { cents: 1200.0 * (hz / 440.0).log2(), a4_hz: hz, confidence: 1.0, peaks: 0 },
        None => tuning::estimate_reference(&mix),
    };
    run.log(format!("reference A4 = {:.1} Hz ({:+.1} cents, confidence {:.2})", reference.a4_hz, reference.cents, reference.confidence));
    run.end("tuning", t);

    // ---- separation
    let t = run.stage("separation");
    let provided = PROVIDED.with(|p| p.borrow_mut().take());
    let sep = if provided.is_some() { run.used.insert("separation".into(), "provided".into()); "provided".to_string() } else { run.choose("separation") };
    let mut stems = if let Some(p) = provided {
        p
    } else if sep == "dsp" {
        separation::dsp_separate(&mix)
    } else {
        let w = run.worker.clone().unwrap();
        match ml::separate(&w, &mix, &sep, &scratch.dir, &run.log_fn()) {
            Ok(s) => s,
            Err(e) => {
                run.fell_back("separation", &sep, "dsp", &e);
                separation::dsp_separate(&mix)
            }
        }
    };
    if run.used.get("separation").map(String::as_str) == Some("dsp") {
        run.warnings.push("DSP separation is a rough fallback; expect bleed between parts".into());
    }
    let mut present: Vec<String> = stems.iter().filter(|(_, a)| a.rms_db() - mix_db > -40.0).map(|(k, _)| k.clone()).collect();
    // Separation residue: a stem whose loud moments stay far below the loudest
    // stem's is leakage (strings in the vocal stem of a symphony, breath in the
    // "other" stem of an a cappella track), not a part. Real lead vocals sit
    // within ~8 dB of the top stem, so voices get the tighter limit.
    if stems.len() > 1 && run.opt.instrument != Instrument::Voice {
        let p95: BTreeMap<String, f64> =
            stems.iter().map(|(k, a)| (k.clone(), crate::dsp::util::percentile(&loudness::envelope(a, 0.1, 0.1).db, 95.0) as f64)).collect();
        let top = p95.values().copied().fold(f64::MIN, f64::max);
        present.retain(|k| {
            let rel = p95[k] - top;
            let limit = if k == "vocals" { -16.0 } else { -22.0 };
            if rel < limit {
                run.log(format!("{k} stem peaks {:.0} dB below the loudest stem: treated as separation residue", -rel));
                return false;
            }
            true
        });
    }
    // A solo instrument: transcribe the full mix as one part instead of trusting stems.
    let solo = match run.opt.instrument {
        Instrument::Piano | Instrument::Guitar => true,
        _ => ["vocals", "drums", "bass"].iter().all(|k| stems.get(*k).is_none_or(|a| a.rms_db() - mix_db < -18.0)),
    };
    if solo && run.opt.instrument != Instrument::Voice {
        let name = match run.opt.instrument {
            Instrument::Guitar => "guitar",
            _ => "piano",
        };
        run.log(format!("solo instrument detected: transcribing the full mix as '{name}'"));
        stems.clear();
        stems.insert(name.into(), mix.clone());
        present = vec![name.into()];
    }
    if run.opt.instrument == Instrument::Voice {
        present.retain(|k| k == "vocals");
        if present.is_empty() {
            stems.insert("vocals".into(), mix.clone());
            present.push("vocals".into());
        }
    }
    run.log(format!("stems present: {}", present.join(", ")));
    run.end("separation", t);

    // ---- beats & key
    let t = run.stage("analysis");
    let rhythm_refs: Vec<&Audio> = ["drums", "bass"].iter().filter(|k| present.iter().any(|p| p == *k)).filter_map(|k| stems.get(*k)).collect();
    let rhythm = Audio::sum(&rhythm_refs);
    let beat_method = run.choose("beats");
    let mut grid: BeatGrid = if beat_method == "beat-this" {
        let w = run.worker.clone().unwrap();
        match ml::beat_this(&w, &mix, &scratch.dir, &run.log_fn()) {
            Ok((b, d)) => {
                let tempo = 60.0 / crate::dsp::util::median_f64(&b.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
                let mut bpb = 4u32;
                if d.len() > 2 {
                    let mut counts = BTreeMap::new();
                    for w2 in d.windows(2) {
                        *counts.entry(b.iter().filter(|&&x| x >= w2[0] - 1e-3 && x < w2[1] - 1e-3).count()).or_insert(0) += 1;
                    }
                    bpb = counts.into_iter().max_by_key(|(_, c)| *c).map(|(k, _)| k as u32).filter(|&k| (2..=12).contains(&k)).unwrap_or(4);
                }
                BeatGrid { beats: b, downbeats: d, beats_per_bar: bpb, tempo, method: "beat-this".into() }
            }
            Err(e) => {
                run.fell_back("beats", "beat-this", "dsp-beats", &e);
                beats::track(rhythm.as_ref().unwrap_or(&mix))
            }
        }
    } else {
        beats::track(rhythm.as_ref().unwrap_or(&mix))
    };
    if grid.beats.len() < 2 {
        grid.tempo = 120.0;
    }
    let tonal_refs: Vec<&Audio> = stems.iter().filter(|(k, _)| k.as_str() != "drums" && present.contains(k)).map(|(_, a)| a).collect();
    let tonal = Audio::sum(&tonal_refs).unwrap_or_else(|| mix.clone());
    let key = key::estimate(&tonal, reference.cents);
    run.log(format!("tempo {:.1} BPM, {}/4, key {} (confidence {:.2})", grid.tempo, grid.beats_per_bar, key.name(), key.confidence));
    run.end("analysis", t);

    let beat_len = if grid.tempo > 0.0 { 60.0 / grid.tempo } else { 0.5 };
    let mut tr = Transcription {
        duration: mix.duration(),
        beats: grid.beats.clone(),
        downbeats: grid.downbeats.clone(),
        beats_per_bar: grid.beats_per_bar,
        tempo_bpm: grid.tempo,
        key: Some(key.name()),
        tuning: run.opt.tuning.name(),
        ..Default::default()
    };
    let mut harmony_report = json!({});
    // which stem each part was transcribed from (for dynamics)
    let mut part_stem: Vec<String> = vec![];

    // ---- vocals
    let t = run.stage("vocals");
    if let Some(vocals) = present.iter().any(|k| k == "vocals").then(|| stems["vocals"].clone()) {
        let (parts, rep) = vocals_stage(&mut run, &vocals, &key, &grid, reference.cents, &scratch.dir);
        for p in parts {
            part_stem.push(if p.role == Role::LeadVocal { "vocals:lead" } else { "vocals" }.into());
            tr.parts.push(p);
        }
        harmony_report = rep;
    }
    run.end("vocals", t);

    // ---- bass
    let t = run.stage("bass");
    if let Some(bass) = present.iter().any(|k| k == "bass").then(|| &stems["bass"]) {
        run.used.insert("bass".into(), "pyin+onsets".into());
        let (lo, hi) = range("bass");
        let curve = pyin(bass, &PyinParams::new(lo, hi));
        let onsets = detect_onsets(&crate::audio::resample_mono(&bass.mono(), bass.sr, 22050), 22050, 128, 0.1);
        let sp = SegmentParams { min_note: 0.07, energy_split_db: 5.0, onsets, tuning_cents: reference.cents, ..Default::default() };
        let notes = fit_range(f0_to_notes(&curve, &sp, "pyin"), 23, 67);
        tr.parts.push(Part::new("Bass", Role::Bass, notes));
        part_stem.push("bass".into());
    }
    run.end("bass", t);

    // ---- drums
    let t = run.stage("drums");
    if let Some(d) = present.iter().any(|k| k == "drums").then(|| &stems["drums"]) {
        run.used.insert("drums".into(), "drums-dsp".into());
        tr.parts.push(Part::new("Drums", Role::Drums, crate::drums::transcribe(d, &Default::default())));
        part_stem.push("drums".into());
    }
    run.end("drums", t);

    // ---- other instruments
    let t = run.stage("instruments");
    for (stem, name, role) in [("piano", "Piano", Role::Piano), ("guitar", "Guitar", Role::Guitar), ("other", "Other", Role::Other)] {
        let Some(a) = present.iter().any(|k| k == stem).then(|| stems[stem].clone()) else { continue };
        let stage = if stem == "piano" { "piano" } else { "poly" };
        let method = run.choose(stage);
        let notes = poly_stage(&mut run, &a, &method, stage, reference.cents, &scratch.dir);
        tr.parts.push(Part::new(name, role, merge_duplicates(notes, 0.0)));
        part_stem.push(stem.into());
    }
    run.end("instruments", t);

    // ---- fusion
    let t = run.stage("fusion");
    // Gate: a note can only exist where its own stem is audible. Separation
    // residue and pitch trackers produce ghost notes in near-silent stretches.
    let mut gated = 0usize;
    for (i, part) in tr.parts.iter_mut().enumerate() {
        let stem = part_stem.get(i).map(|s| s.split(':').next().unwrap_or("").to_string()).unwrap_or_default();
        let Some(a) = stems.get(&stem) else { continue };
        if part.is_drum {
            continue;
        }
        let env = loudness::envelope(a, 0.05, 0.01);
        // relative to the stem's loudest moments; voices get a tighter gate since
        // their stems are mostly residue between phrases
        let range = if stem == "vocals" { 30.0 } else { 42.0 };
        let floor = (crate::dsp::util::percentile(&env.db, 99.5) - range).max(-70.0);
        let before = part.notes.len();
        part.notes.retain(|n| env.max_in(n.onset, n.offset.max(n.onset + 0.03)) >= floor);
        gated += before - part.notes.len();
    }
    if gated > 0 {
        run.log(format!("dropped {gated} notes in near-silent stretches of their stem"));
    }
    let inst_idx: Vec<usize> = tr.parts.iter().enumerate().filter(|(_, p)| matches!(p.role, Role::Bass | Role::Piano | Role::Guitar | Role::Other)).map(|(i, _)| i).collect();
    let removed = remove_cross_stem_bleed(&mut tr.parts, &inst_idx, 0.04, 1.5);

    // refine the reference with note-level intonation of monophonic parts, then re-quantise
    let mono_notes: Vec<&Note> = tr.parts.iter().filter(|p| matches!(p.role, Role::LeadVocal | Role::Bass)).flat_map(|p| p.notes.iter()).collect();
    if run.opt.a4_hz.is_none() && mono_notes.len() >= 8 {
        let refined = tuning::refine_reference(&reference, &mono_notes);
        let delta = refined.cents - reference.cents;
        if delta.abs() > 3.0 {
            run.log(format!("reference refined from notes: {:+.1} -> {:+.1} cents", reference.cents, refined.cents));
            for p in tr.parts.iter_mut().filter(|p| !p.is_drum) {
                for n in p.notes.iter_mut() {
                    let measured = n.pitch as f64 + (n.cents as f64 - delta) / 100.0;
                    let np = measured.round() as i32;
                    n.cents = ((measured - np as f64) * 100.0) as f32;
                    if let Some(b) = n.bend.as_mut() {
                        for pt in b.iter_mut() {
                            pt.1 += ((n.pitch - np) as f64 * 100.0 - delta) as f32;
                        }
                    }
                    n.pitch = np;
                }
            }
            reference = Reference { peaks: reference.peaks, ..refined };
        }
    }
    // Intonation is judged from trackers with fine pitch resolution. Neural
    // note models report pitch in coarse bins (or not at all), so their cents
    // say nothing about quarter tones.
    let coarse = |n: &Note| n.sources.iter().any(|s| s == "basic-pitch" || s == "piano");
    let pitched: Vec<&Note> =
        tr.parts.iter().filter(|p| !p.is_drum && p.role != Role::Melody).flat_map(|p| p.notes.iter()).filter(|n| !coarse(n)).collect();
    let intonation = tuning::intonation(&pitched);
    if intonation.microtonal && run.opt.tuning.is_12tet() {
        run.warn(intonation.verdict.clone());
    }
    // tuning system + piano range
    let keep_bends = run.opt.tuning.uses_bends();
    for p in tr.parts.iter_mut().filter(|p| !p.is_drum) {
        tuning::apply(&mut p.notes, &run.opt.tuning, keep_bends);
        if run.opt.piano_range {
            tuning::fold_to_piano(&mut p.notes);
        }
        p.notes = merge_duplicates(std::mem::take(&mut p.notes), 0.0);
    }
    let melody = melody_part(&tr);
    if !melody.notes.is_empty() {
        tr.parts.insert(0, melody);
        part_stem.insert(0, "melody".into());
    }
    run.end("fusion", t);

    // ---- dynamics
    let t = run.stage("dynamics");
    let mix_env = loudness::envelope(&mix, 0.4, 0.05);
    let integrated = loudness::integrated(&mix);
    let song_ref = crate::dsp::util::percentile(&mix_env.db, 95.0);
    let mut envs: BTreeMap<String, loudness::Envelope> = BTreeMap::new();
    let dp = DynamicsParams::default();
    for (i, part) in tr.parts.iter_mut().enumerate() {
        let key_ = part_stem.get(i).cloned().unwrap_or_default();
        let stem_name = key_.split(':').next().unwrap_or("").to_string();
        let src: Option<&Audio> = if stem_name == "melody" { None } else { stems.get(&stem_name) };
        let env = match src {
            Some(a) => envs.entry(stem_name.clone()).or_insert_with(|| loudness::envelope(a, 0.05, 0.01)).clone(),
            None => envs.entry("mix".into()).or_insert_with(|| loudness::envelope(&mix, 0.05, 0.01)).clone(),
        };
        // models that measure velocity themselves (piano model) keep their values
        let model_velocity = part.notes.iter().all(|n| n.sources.iter().any(|s| s == "piano"));
        if !part.is_drum && !model_velocity {
            let poly = matches!(part.role, Role::Piano | Role::Guitar | Role::Other);
            dynamics::assign_velocities(&mut part.notes, &env, song_ref, poly, &dp);
        } else if part.is_drum {
            // drums: keep the NNLS-relative velocities but scale by stem loudness at each hit
            let levels: Vec<f32> = part.notes.iter().map(|n| env.max_in(n.onset, n.onset + 0.05)).collect();
            let r = crate::dsp::util::percentile(&levels, 95.0);
            for (n, l) in part.notes.iter_mut().zip(levels) {
                let v = n.velocity as f64 * 2f64.powf(((l - r) as f64).min(0.0) / 12.0);
                n.velocity = v.round().clamp(10.0, 127.0) as u8;
            }
        }
        if !part.is_drum {
            part.dynamics = dynamics::markings(&part.notes, beat_len);
            if run.opt.expression && part.role.sustained() && part.role != Role::Melody {
                part.expression = dynamics::expression_curve(&part.notes, &env, part.role);
            }
        }
    }
    let dyn_summary = dynamics::summary(&mix_env, integrated);
    run.end("dynamics", t);

    // ---- report
    let export = ExportOptions {
        tuning: run.opt.tuning.clone(),
        match_reference_cents: run.opt.match_recording_pitch.then_some(reference.cents),
        write_expression: run.opt.expression,
        write_dynamics_text: true,
    };
    tr.report = json!({
        "input": input.display().to_string(),
        "preset": run.opt.preset,
        "commercial_safe": run.opt.commercial_safe,
        "components": run.used,
        "warnings": run.warnings,
        "timings_s": run.timings,
        "duration_s": (mix.duration() * 1000.0).round() / 1000.0,
        "tempo_bpm": (grid.tempo * 100.0).round() / 100.0,
        "beats_per_bar": grid.beats_per_bar,
        "beat_method": grid.method,
        "key": {"name": key.name(), "confidence": (key.confidence * 1000.0).round() / 1000.0},
        "tuning": {
            "system": run.opt.tuning.name(),
            "reference_a4_hz": (reference.a4_hz * 100.0).round() / 100.0,
            "reference_cents": (reference.cents * 10.0).round() / 10.0,
            "reference_confidence": (reference.confidence * 1000.0).round() / 1000.0,
            "intonation": intonation,
            "pitch_bends": keep_bends,
            "piano_range": run.opt.piano_range,
            "match_recording_pitch": run.opt.match_recording_pitch,
        },
        "dynamics": dyn_summary,
        "stems_present": present,
        "bleed_notes_removed": removed,
        "harmony": harmony_report,
        "parts": tr.parts.iter().map(|p| json!({
            "name": p.name, "role": p.role, "notes": p.notes.len(),
            "mean_confidence": if p.notes.is_empty() { Value::Null } else { json!(((p.notes.iter().map(|n| n.confidence as f64).sum::<f64>() / p.notes.len() as f64) * 1000.0).round() / 1000.0) },
            "velocity_range": p.notes.iter().map(|n| n.velocity).min().zip(p.notes.iter().map(|n| n.velocity).max()),
            "dynamics": p.dynamics.iter().filter(|d| !d.text.contains('.') && d.text != "sfz").map(|d| d.text.clone()).collect::<Vec<_>>(),
            "meta": p.meta,
        })).collect::<Vec<_>>(),
    });
    let total = t_start.elapsed().as_secs_f64();
    tr.report["timings_s"]["total"] = json!((total * 100.0).round() / 100.0);
    if let Some(dir) = out_dir {
        write_outputs(&tr, dir, &export, if run.opt.save_stems { Some(&stems) } else { None })?;
        let _ = std::fs::remove_dir_all(dir.join("_work"));
    }
    progress(Event::Done { seconds: total });
    Ok(Output { transcription: tr, stems, reference, export })
}

fn vocals_stage(run: &mut Run, vocals: &Audio, key: &Key, grid: &BeatGrid, tuning_cents: f64, scratch: &Path) -> (Vec<Part>, Value) {
    let method = run.choose("karaoke");
    let (lead_a, backing_a) = if method == "karaoke" {
        let w = run.worker.clone().unwrap();
        match ml::karaoke(&w, vocals, scratch, &run.log_fn()) {
            Ok(x) => x,
            Err(e) => {
                run.fell_back("karaoke", "karaoke", "midside", &e);
                separation::split_mid_side(vocals)
            }
        }
    } else {
        separation::split_mid_side(vocals)
    };
    let f0m = run.choose("f0");
    let (lo, hi) = range("voice");
    let mut curve: F0Curve = if f0m == "crepe" {
        let w = run.worker.clone().unwrap();
        match ml::crepe(&w, &lead_a, lo, hi, scratch, &run.log_fn()) {
            Ok(c) => c,
            Err(e) => {
                run.fell_back("f0", "crepe", "pyin", &e);
                pyin(&lead_a, &PyinParams::new(lo, hi))
            }
        }
    } else {
        pyin(&lead_a, &PyinParams::new(lo, hi))
    };
    // follow the most salient continuous voice so harmonies cannot steal the lead
    curve = hybrid(&curve, &predominant_f0(&lead_a, "voice", tuning_cents), 0.6);
    let sp = SegmentParams { key_pitch_classes: Some(key.scale()), tuning_cents, ..Default::default() };
    let lead = f0_to_notes(&curve, &sp, &run.used["f0"].clone());
    let mut parts = vec![Part::new("Lead Vocal", Role::LeadVocal, lead.clone())];

    // backing vocals in the pitch domain: with mid/side, analyse the whole stem
    let src = if run.used["karaoke"] == "midside" { vocals.clone() } else { backing_a };
    let mut backing = vec![];
    if src.rms_db() - vocals.rms_db() > -30.0 {
        let p = SalienceParams { fmin_midi: 40, fmax_midi: 86, max_voices: run.opt.max_harmony_voices + 1, ..Default::default() };
        backing = merge_duplicates(salience_notes(&src, &p, 0.4, tuning_cents), 0.0);
    }
    let (harmony_notes, mut doubles) = split_lead_doubles(backing, &lead, 0.5);
    let mut voices = vec![];
    for v in assign_voices_to_lead(&harmony_notes, &lead, Some(key), run.opt.max_harmony_voices) {
        let v = sync_to_lead(v, &lead);
        if v.len() < 3 || v.iter().map(|n| n.duration()).sum::<f64>() < 1.0 {
            continue;
        }
        if analyze_voice(&v, &lead, Some(key)).steps == Some(0) {
            doubles.extend(v);
            continue;
        }
        voices.push(v);
    }
    let mut rep_voices = vec![];
    for (i, v) in voices.iter().enumerate() {
        let a = analyze_voice(v, &lead, Some(key));
        let (role, name) = if a.role == "harmony" {
            (Role::Harmony, format!("Harmony {}", i + 1))
        } else {
            (Role::BackingVocal, format!("Backing vocal {}", i + 1))
        };
        let meta = json!({"label": a.label, "consistency": (a.consistency * 1000.0).round() / 1000.0,
                          "lead_overlap": (a.lead_overlap * 1000.0).round() / 1000.0, "intervals": a.histogram});
        let mut part = Part::new(&name, role, v.clone());
        part.meta = meta.clone();
        rep_voices.push(json!({"part": name, "meta": meta}));
        parts.push(part);
    }
    let mut report = json!({"lead_doubled_ratio": (lead_doubling_ratio(&lead, &doubles) * 1000.0).round() / 1000.0, "voices": rep_voices});
    if !grid.downbeats.is_empty() && !voices.is_empty() {
        let starts: Vec<f64> = grid.downbeats.iter().step_by(8).copied().collect();
        let sections: Vec<Section> = starts
            .iter()
            .enumerate()
            .map(|(k, &s)| Section { start: s, end: starts.get(k + 1).copied().unwrap_or(f64::INFINITY), name: format!("bars {}-{}", k * 8 + 1, k * 8 + 8) })
            .collect();
        let by: Vec<_> = section_summary(&lead, &voices, Some(key), &sections).into_iter().filter(|s| !s.harmonies.is_empty()).collect();
        report["by_section"] = json!(by.iter().map(|s| json!({"start": s.start, "section": s.section, "harmonies": s.harmonies})).collect::<Vec<_>>());
    }
    (parts, report)
}

fn poly_stage(run: &mut Run, a: &Audio, method: &str, stage: &str, tuning_cents: f64, scratch: &Path) -> Vec<Note> {
    let native = |a: &Audio| salience_notes(a, &SalienceParams { fmin_midi: 28, fmax_midi: 100, max_voices: 6, ..Default::default() }, 0.4, tuning_cents);
    if method == "salience" {
        return native(a);
    }
    let w = run.worker.clone().unwrap();
    // neural models assume A=440: retune the audio first, then map times back
    let shifted = retune(a, tuning_cents);
    let factor = if tuning_cents.abs() < 8.0 { 1.0 } else { 2f64.powf(-tuning_cents / 1200.0) };
    match ml::transcribe_notes(&w, &shifted, method, 21, 108, scratch, &run.log_fn()) {
        Ok(mut notes) => {
            // retuned audio plays slower/faster by `factor`: t_original = t_shifted * factor
            scale_times(&mut notes, factor);
            notes
        }
        Err(e) => {
            let fallback = if method == "piano" && run.available("basic-pitch") { "basic-pitch" } else { "salience" };
            run.fell_back(stage, method, fallback, &e);
            if fallback == "basic-pitch" {
                poly_stage(run, a, "basic-pitch", stage, tuning_cents, scratch)
            } else {
                native(a)
            }
        }
    }
}

/// Lead vocal where someone sings; elsewhere the top line of pitched instruments.
fn melody_part(tr: &Transcription) -> Part {
    let min_gap = 2.0;
    let mut notes: Vec<Note> = tr.parts.iter().filter(|p| p.role == Role::LeadVocal).flat_map(|p| p.notes.iter().cloned()).collect();
    let others: Vec<&Note> = tr.parts.iter().filter(|p| matches!(p.role, Role::Other | Role::Guitar | Role::Piano)).flat_map(|p| p.notes.iter()).collect();
    if !others.is_empty() {
        let mut sung: Vec<(f64, f64)> = notes.iter().map(|n| (n.onset, n.offset)).collect();
        sung.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sung.push((tr.duration, tr.duration));
        let mut gaps = vec![];
        let mut cursor = 0.0;
        for (on, off) in sung {
            if on - cursor >= min_gap {
                gaps.push((cursor, on));
            }
            cursor = f64::max(cursor, off);
        }
        for (g0, g1) in gaps {
            let mut inside: Vec<&&Note> = others.iter().filter(|n| n.onset >= g0 && n.onset < g1).collect();
            inside.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(b.pitch.cmp(&a.pitch)));
            let mut last_end = -1.0;
            for n in inside {
                if n.onset >= last_end - 0.02 {
                    let mut m = (*n).clone();
                    m.offset = m.offset.min(g1);
                    m.confidence *= 0.7;
                    m.bend = None;
                    m.sources.push("skyline".into());
                    last_end = n.offset;
                    notes.push(m);
                }
            }
        }
    }
    notes.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap());
    Part::new("Melody", Role::Melody, notes)
}

pub fn slug(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    let mut out = String::new();
    for c in s.chars() {
        if c == '_' && out.ends_with('_') {
            continue;
        }
        out.push(c);
    }
    out.trim_matches('_').to_string()
}

pub fn write_outputs(tr: &Transcription, dir: &Path, export: &ExportOptions, stems: Option<&BTreeMap<String, Audio>>) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    // parts from a previous run of the same output folder would otherwise linger
    if let Ok(rd) = std::fs::read_dir(dir.join("parts")) {
        for e in rd.flatten() {
            if e.path().extension().is_some_and(|x| x == "mid") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    let mut written = vec![];
    let all: Vec<&Part> = tr.parts.iter().collect();
    let song = dir.join("song.mid");
    midi::write(tr, &all, &song, export)?;
    written.push(song);
    for p in &tr.parts {
        let path = dir.join("parts").join(format!("{}.mid", slug(&p.name)));
        midi::write(tr, &[p], &path, export)?;
        written.push(path);
    }
    if let Some(stems) = stems {
        for (name, a) in stems {
            let path = dir.join("stems").join(format!("{name}.wav"));
            audio::write_wav(a, &path)?;
            written.push(path);
        }
    }
    std::fs::write(dir.join("report.json"), serde_json::to_string_pretty(&tr.report)?)?;
    std::fs::write(dir.join("transcription.json"), serde_json::to_string(tr)?)?;
    written.push(dir.join("report.json"));
    Ok(written)
}

/// Transcribe with ground-truth (or externally separated) stems: skips
/// separation. Used by the evaluation harness.
pub fn transcribe_stems_dir(stems_dir: &Path, out_dir: &Path, opt: Options, progress: Progress) -> Result<Output> {
    // Mix the stems into a temporary file, then run the normal pipeline with
    // separation overridden to read the provided stems.
    let mut stems = BTreeMap::new();
    for e in std::fs::read_dir(stems_dir)? {
        let p = e?.path();
        if p.extension().and_then(|x| x.to_str()) == Some("wav") {
            let name = p.file_stem().unwrap().to_string_lossy().to_string();
            stems.insert(name, audio::load(&p, audio::DEFAULT_SR, 2)?);
        }
    }
    let refs: Vec<&Audio> = stems.values().collect();
    let mix = Audio::sum(&refs).ok_or_else(|| anyhow::anyhow!("no stems in {}", stems_dir.display()))?;
    let mix_path = out_dir.join("_mix.wav");
    audio::write_wav(&mix, &mix_path)?;
    PROVIDED.with(|p| *p.borrow_mut() = Some(stems));
    let r = transcribe(&mix_path, Some(out_dir), opt, progress);
    let _ = std::fs::remove_file(&mix_path);
    r
}

thread_local! {
    static PROVIDED: std::cell::RefCell<Option<BTreeMap<String, Audio>>> = const { std::cell::RefCell::new(None) };
}
