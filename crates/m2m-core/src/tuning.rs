//! Reference-pitch estimation, 12-TET quantisation and other tuning systems.
//!
//! The default output is strict, piano-playable 12-TET: every note is an
//! integer MIDI key, no pitch bend. Before rounding, the recording's own
//! reference (A4 = 440 Hz +/- up to 50 cents, e.g. a band tuned to 446 Hz or a
//! tape running fast) is estimated and removed, so notes land on the semitone
//! the performers meant instead of being split between neighbours.
//!
//! Other tunings (N-EDO, Scala `.scl`) quantise to the nearest scale degree and
//! are exported with per-note pitch bend on separate channels (MPE style).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::audio::resample_mono;
use crate::dsp::stft::stft;
use crate::types::{hz_to_midi, Audio, Note};

/// Reference tuning of a recording.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Reference {
    /// Offset of the recording's A4 from 440 Hz, in cents (-50..50).
    pub cents: f64,
    pub a4_hz: f64,
    /// 0..1: how concentrated the partials are around one grid (resultant length).
    pub confidence: f64,
    pub peaks: usize,
}

/// Estimate the reference tuning from spectral peaks of the harmonic content.
///
/// Every interpolated STFT peak between 80 Hz and 2 kHz votes with its
/// deviation from the 12-TET grid, as an angle on the circle (100 cents =
/// one turn) weighted by magnitude; the circular mean is the offset.
pub fn estimate_reference(audio: &Audio) -> Reference {
    let sr = 22050u32;
    let y = resample_mono(&audio.mono(), audio.sr, sr);
    if y.len() < 8192 {
        return Reference { a4_hz: 440.0, ..Default::default() };
    }
    let spec = stft(&y, 8192, 2048, sr);
    let mag = spec.magnitude();
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    let mut count = 0usize;
    let mut devs: Vec<(f64, f64)> = vec![];
    let k_lo = (80.0 * 8192.0 / sr as f64) as usize;
    let k_hi = (2000.0 * 8192.0 / sr as f64) as usize;
    for frame in &mag {
        let fmax = frame[k_lo..k_hi].iter().copied().fold(0.0f32, f32::max);
        if fmax <= 1e-6 {
            continue;
        }
        let thr = 0.1 * fmax;
        for k in k_lo.max(1)..k_hi {
            let (a, b, c) = (frame[k - 1], frame[k], frame[k + 1]);
            if b < thr || b <= a || b < c {
                continue;
            }
            // parabolic interpolation on log magnitude
            let (la, lb, lc) = (a.max(1e-9).ln(), b.ln(), c.max(1e-9).ln());
            let den = la - 2.0 * lb + lc;
            let d = if den.abs() > 1e-9 { 0.5 * (la - lc) / den } else { 0.0 };
            let f = (k as f64 + d as f64) * sr as f64 / 8192.0;
            let dev = hz_to_midi(f) - hz_to_midi(f).round(); // semitones -0.5..0.5
            let ang = dev * 2.0 * std::f64::consts::PI;
            let w = b as f64;
            sx += w * ang.cos();
            sy += w * ang.sin();
            sw += w;
            count += 1;
            devs.push((dev * 100.0, w));
        }
    }
    if sw <= 0.0 {
        return Reference { a4_hz: 440.0, ..Default::default() };
    }
    let cents = grid_mode(&devs);
    let r = (sx * sx + sy * sy).sqrt() / sw;
    Reference { cents, a4_hz: 440.0 * 2f64.powf(cents / 1200.0), confidence: r, peaks: count }
}

/// Refine the reference using note-level intonation from f0 tracks (voice,
/// bass): weighted circular mean of each note's deviation.
pub fn refine_reference(base: &Reference, notes: &[&Note]) -> Reference {
    // the spectral estimate counts like a few seconds of notes
    let mut devs: Vec<(f64, f64)> = vec![(base.cents, 2.0 * base.confidence)];
    for n in notes {
        devs.push((base.cents + n.cents as f64, n.duration().min(2.0) * n.confidence as f64));
    }
    let total: f64 = devs.iter().map(|d| d.1).sum();
    if total <= 0.0 {
        return base.clone();
    }
    let cents = grid_mode(&devs);
    let (sx, sy) = devs.iter().fold((0.0, 0.0), |(x, y), (d, w)| {
        let a = d / 100.0 * 2.0 * std::f64::consts::PI;
        (x + w * a.cos(), y + w * a.sin())
    });
    Reference {
        cents,
        a4_hz: 440.0 * 2f64.powf(cents / 1200.0),
        confidence: (sx * sx + sy * sy).sqrt() / total,
        peaks: base.peaks,
    }
}

/// Offset (cents, -50..50) of the semitone grid that most of the weighted
/// deviations sit on. A plain circular mean lands halfway between two
/// clusters when some notes are quarter tones (maqam, blue notes), which
/// would push every note off its key; instead take the strongest mode of a
/// sharp von Mises density, then average the deviations within 20 cents of it.
pub fn grid_mode(devs: &[(f64, f64)]) -> f64 {
    use std::f64::consts::PI;
    if devs.is_empty() {
        return 0.0;
    }
    let kappa = 12.0;
    let density = |c: f64| -> f64 { devs.iter().map(|(d, w)| w * (kappa * ((2.0 * PI * (d - c) / 100.0).cos() - 1.0)).exp()).sum() };
    let mut best = (f64::MIN, 0.0);
    for i in 0..100 {
        let c = -50.0 + i as f64;
        let v = density(c);
        if v > best.0 {
            best = (v, c);
        }
    }
    let c0 = best.1;
    let (mut sx, mut sy) = (0.0, 0.0);
    for (d, w) in devs {
        let x = (d - c0 + 50.0).rem_euclid(100.0) - 50.0;
        if x.abs() <= 20.0 {
            let a = x / 100.0 * 2.0 * PI;
            sx += w * a.cos();
            sy += w * a.sin();
        }
    }
    let c = c0 + sy.atan2(sx) / (2.0 * PI) * 100.0;
    (c + 50.0).rem_euclid(100.0) - 50.0
}

/// A tuning system for the output notes.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum TuningSystem {
    /// Strict 12-TET, integer keys, no pitch bend (piano-playable).
    TwelveTet,
    /// 12-TET notes, but slides and vibrato kept as pitch bend.
    TwelveTetExpressive,
    /// Equal division of the octave into N steps.
    Edo(u32),
    /// Scala scale: degrees in cents within `period` (usually 1200), with the
    /// 1/1 degree placed on `root` (MIDI pitch class 0-11).
    Scale { name: String, degrees: Vec<f64>, period: f64, root: i32 },
}

impl TuningSystem {
    pub fn parse(spec: &str) -> Result<TuningSystem> {
        let s = spec.trim();
        match s.to_ascii_lowercase().as_str() {
            "12tet" | "12-tet" | "12edo" | "piano" | "strict" => return Ok(TuningSystem::TwelveTet),
            "12tet-expressive" | "expressive" => return Ok(TuningSystem::TwelveTetExpressive),
            _ => {}
        }
        let lower = s.to_ascii_lowercase();
        if let Some(n) = lower.strip_suffix("edo").or_else(|| lower.strip_suffix("-edo")).or_else(|| lower.strip_prefix("edo:")) {
            let n: u32 = n.trim_end_matches('-').parse().context("EDO needs a number, e.g. 24edo")?;
            if !(5..=72).contains(&n) {
                bail!("EDO size {n} out of range 5..72");
            }
            return Ok(if n == 12 { TuningSystem::TwelveTet } else { TuningSystem::Edo(n) });
        }
        if let Some(path) = s.strip_prefix("scala:").or_else(|| if s.ends_with(".scl") { Some(s) } else { None }) {
            let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
            return parse_scala(&text, 0);
        }
        bail!("unknown tuning '{s}' (use 12tet, 12tet-expressive, <N>edo or scala:<file.scl>)")
    }

    pub fn name(&self) -> String {
        match self {
            TuningSystem::TwelveTet => "12-TET".into(),
            TuningSystem::TwelveTetExpressive => "12-TET (expressive bends)".into(),
            TuningSystem::Edo(n) => format!("{n}-EDO"),
            TuningSystem::Scale { name, .. } => name.clone(),
        }
    }

    pub fn is_12tet(&self) -> bool {
        matches!(self, TuningSystem::TwelveTet | TuningSystem::TwelveTetExpressive)
    }

    /// Quantise a pitch (fractional MIDI, already relative to the recording's
    /// reference) to this system: (12-TET key, detune in cents).
    pub fn quantize(&self, midi: f64) -> (i32, f32) {
        match self {
            TuningSystem::TwelveTet | TuningSystem::TwelveTetExpressive => (midi.round() as i32, 0.0),
            TuningSystem::Edo(n) => {
                let step = 12.0 / *n as f64;
                let q = (midi / step).round() * step;
                let key = (q - 1e-6).round(); // quarter tones: lower key + positive detune
                (key as i32, ((q - key) * 100.0) as f32)
            }
            TuningSystem::Scale { degrees, period, root, .. } => {
                let cents = (midi - *root as f64) * 100.0;
                let per = (cents / period).floor();
                let within = cents - per * period;
                let mut best = (f64::MAX, 0.0);
                for d in degrees.iter().copied().chain(std::iter::once(*period)) {
                    let dist = (within - d).abs();
                    if dist < best.0 {
                        best = (dist, d);
                    }
                }
                let q = *root as f64 + (per * period + best.1) / 100.0;
                let key = (q - 1e-6).round(); // quarter tones: lower key + positive detune
                (key as i32, ((q - key) * 100.0) as f32)
            }
        }
    }

    pub fn uses_bends(&self) -> bool {
        !matches!(self, TuningSystem::TwelveTet)
    }
}

/// Parse a Scala .scl file. Ratios ("3/2") and cents ("701.955") are supported.
pub fn parse_scala(text: &str, root: i32) -> Result<TuningSystem> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.starts_with('!')).collect();
    if lines.len() < 2 {
        bail!("not a Scala file");
    }
    let name = lines[0].to_string();
    let count: usize = lines[1].split_whitespace().next().unwrap_or("0").parse().context("note count")?;
    let mut cents = vec![];
    for l in lines.iter().skip(2).take(count) {
        let tok = l.split_whitespace().next().unwrap_or("");
        let c = if tok.contains('.') {
            tok.parse::<f64>()?
        } else if let Some((a, b)) = tok.split_once('/') {
            1200.0 * (a.parse::<f64>()? / b.parse::<f64>()?).log2()
        } else {
            1200.0 * tok.parse::<f64>()?.log2()
        };
        cents.push(c);
    }
    let period = cents.pop().unwrap_or(1200.0);
    let mut degrees = vec![0.0];
    degrees.extend(cents);
    Ok(TuningSystem::Scale { name: if name.is_empty() { "Scala scale".into() } else { name }, degrees, period, root })
}

/// How far the performance sits from the 12-TET grid (after reference correction).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct IntonationReport {
    pub notes: usize,
    /// Duration-weighted mean |deviation| of note centres, cents.
    pub mean_abs_cents: f64,
    /// Share of note time more than 30 cents away from any semitone.
    pub off_grid_share: f64,
    /// Share of note time within 15 cents of a quarter tone (+/-50).
    pub quarter_tone_share: f64,
    /// True when the material looks genuinely microtonal rather than out of tune.
    pub microtonal: bool,
    pub verdict: String,
}

pub fn intonation(notes: &[&Note]) -> IntonationReport {
    let total: f64 = notes.iter().map(|n| n.duration()).sum();
    if total <= 0.0 {
        return IntonationReport { verdict: "no pitched notes".into(), ..Default::default() };
    }
    let mut mean_abs = 0.0;
    let mut off = 0.0;
    let mut qt = 0.0;
    let mut between = 0.0;
    for n in notes {
        let c = n.cents.abs() as f64;
        let w = n.duration();
        mean_abs += c * w;
        if c > 30.0 {
            off += w;
        }
        if c > 35.0 {
            qt += w;
        } else if c > 20.0 {
            between += w;
        }
    }
    let r = IntonationReport {
        notes: notes.len(),
        mean_abs_cents: mean_abs / total,
        off_grid_share: off / total,
        quarter_tone_share: qt / total,
        ..Default::default()
    };
    // Quarter tones form a cluster near +/-50 cents. Pitch-tracker noise or a
    // drifting voice spreads evenly instead, filling the 20-35 cent band too.
    let clustered = qt > 1.5 * between;
    let microtonal = r.quarter_tone_share > 0.2 && clustered && r.notes >= 20;
    let verdict = if microtonal {
        format!(
            "{:.0}% of sung/played time sits near quarter tones: the music may use microtones. Output is still snapped to 12-TET; try --tuning 24edo to keep them.",
            100.0 * r.quarter_tone_share
        )
    } else if r.mean_abs_cents < 12.0 {
        "tight 12-TET intonation".into()
    } else if r.mean_abs_cents < 22.0 {
        "normal expressive intonation around 12-TET".into()
    } else {
        "loose intonation (wide vibrato, slides or pitch drift); snapped to the nearest semitone".into()
    };
    IntonationReport { microtonal, verdict, ..r }
}

/// Apply a tuning system to notes whose `cents` hold the measured deviation
/// from the 12-TET key in `pitch`. In 12-TET modes the notes are already
/// quantised; other systems re-quantise from the measured pitch.
pub fn apply(notes: &mut [Note], system: &TuningSystem, keep_bends: bool) {
    for n in notes.iter_mut() {
        if !system.is_12tet() {
            let measured = n.pitch as f64 + n.cents as f64 / 100.0;
            let (key, detune) = system.quantize(measured);
            let shift_cents = (n.pitch - key) as f32 * 100.0 - detune;
            n.pitch = key;
            n.detune_cents = detune;
            n.cents = (measured - key as f64) as f32 * 100.0 - detune;
            if let Some(b) = n.bend.as_mut() {
                for p in b.iter_mut() {
                    p.1 += shift_cents;
                }
            }
        }
        if !keep_bends {
            n.bend = None;
        }
    }
}

/// Fold pitches into the 88-key piano range (A0..C8) by octaves.
pub fn fold_to_piano(notes: &mut [Note]) {
    for n in notes.iter_mut() {
        while n.pitch < 21 {
            n.pitch += 12;
        }
        while n.pitch > 108 {
            n.pitch -= 12;
        }
    }
}

#[cfg(test)]
mod tests {

    fn notes_with_cents(cents: &[f32]) -> Vec<crate::types::Note> {
        cents
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut n = crate::types::Note::new(60, i as f64, i as f64 + 0.5, 80, 0.9, "pyin");
                n.cents = c;
                n
            })
            .collect()
    }

    #[test]
    fn evenly_spread_noise_is_not_microtonal() {
        let cents: Vec<f32> = (0..100).map(|i| -49.5 + i as f32).collect();
        let notes = notes_with_cents(&cents);
        let r = super::intonation(&notes.iter().collect::<Vec<_>>());
        assert!(r.quarter_tone_share > 0.2);
        assert!(!r.microtonal, "{}", r.verdict);
    }

    #[test]
    fn clustered_quarter_tones_are_microtonal() {
        let cents: Vec<f32> = (0..60).map(|i| if i % 3 == 0 { 48.0 } else { (i % 7) as f32 - 3.0 }).collect();
        let notes = notes_with_cents(&cents);
        assert!(super::intonation(&notes.iter().collect::<Vec<_>>()).microtonal);
    }

    #[test]
    fn grid_mode_ignores_a_quarter_tone_cluster() {
        // 60% of the weight on a grid 8 cents sharp, 40% a quarter tone above it
        let mut devs: Vec<(f64, f64)> = (0..60).map(|i| (8.0 + (i % 5) as f64 - 2.0, 1.0)).collect();
        devs.extend((0..40).map(|i| (-42.0 + (i % 5) as f64 - 2.0, 1.0)));
        let c = grid_mode(&devs);
        assert!((c - 8.0).abs() < 2.0, "{c}");
        // wraps around +-50
        let devs: Vec<(f64, f64)> = (0..20).map(|i| (if i % 2 == 0 { 49.0 } else { -49.0 }, 1.0)).collect();
        assert!(grid_mode(&devs).abs() > 47.0);
    }

    use super::*;

    #[test]
    fn detects_sharp_reference() {
        let sr = 22050;
        let a4 = 446.0; // ~23 cents sharp
        let mut x = vec![0.0f32; sr * 3];
        for (k, semis) in [0.0, 4.0, 7.0, -12.0].iter().enumerate() {
            let f = a4 * 2f64.powf(semis / 12.0);
            for (i, v) in x.iter_mut().enumerate() {
                *v += (0.2 / (k + 1) as f64 * (2.0 * std::f64::consts::PI * f * i as f64 / sr as f64).sin()) as f32;
            }
        }
        let r = estimate_reference(&Audio::from_mono(x, sr as u32));
        let want = 1200.0 * (a4 / 440.0f64).log2();
        assert!((r.cents - want).abs() < 3.0, "{} vs {want}", r.cents);
    }

    #[test]
    fn edo_and_scala_quantize() {
        let q24 = TuningSystem::Edo(24);
        assert_eq!(q24.quantize(60.48), (60, 50.0));
        assert_eq!(q24.quantize(60.2), (60, 0.0));
        let scl = parse_scala("! test\nJust major\n 7\n9/8\n5/4\n4/3\n3/2\n5/3\n15/8\n2/1\n", 0).unwrap();
        let (k, d) = scl.quantize(64.0); // E -> 5/4 = 386.3 cents
        assert_eq!(k, 64);
        assert!((d + 13.7).abs() < 0.1, "{d}");
        assert_eq!(TuningSystem::parse("24edo").unwrap(), TuningSystem::Edo(24));
    }
}
