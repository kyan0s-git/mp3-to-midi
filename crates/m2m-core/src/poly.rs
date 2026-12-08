//! Model-free polyphonic transcription: CQT + harmonic summation with iterative
//! estimation and cancellation (Klapuri-style).
//!
//! All pitch grids are shifted by the recording's reference tuning
//! (`tuning_cents`), so a band tuned to A=446 Hz lands on bin centres and the
//! semitone rounding happens relative to the band, not to A=440.

use rayon::prelude::*;

use crate::audio::resample_mono;
use crate::dsp::cqt::CqtKernel;
use crate::dsp::util::max_filter;
use crate::types::{midi_to_hz, Audio, Note};

pub const BPS: usize = 3; // bins per semitone
pub const SR: u32 = 22050;
pub const HOP: usize = 256;

/// sqrt-compressed, globally normalised CQT magnitude (bin-major), bin 0
/// centred on `fmin_midi` (+ tuning), covering `n_harmonics` above `fmax_midi`.
pub fn compressed_cqt(y22: &[f32], fmin_midi: i32, fmax_midi: i32, n_harmonics: usize, tuning_cents: f64) -> (Vec<Vec<f32>>, Vec<f64>) {
    let top = (fmax_midi as f64 + 12.0 * (n_harmonics as f64).log2() + 1.0)
        .min(12.0 * (0.45 * SR as f64 / 440.0).log2() + 69.0);
    let n_bins = ((top - fmin_midi as f64) * BPS as f64) as usize;
    let fmin_hz = midi_to_hz(fmin_midi as f64 + tuning_cents / 100.0);
    let k = CqtKernel::new(SR, fmin_hz, n_bins, 12 * BPS);
    let mut x = k.magnitude(y22, HOP);
    let mx = x.iter().flat_map(|r| r.iter()).copied().fold(0.0f32, f32::max) + 1e-9;
    x.par_iter_mut().for_each(|row| row.iter_mut().for_each(|v| *v = (*v / mx).sqrt()));
    let n = x.first().map_or(0, |r| r.len());
    let times = (0..n).map(|t| (t * HOP) as f64 / SR as f64).collect();
    (x, times)
}

pub fn harmonic_offsets(n_harmonics: usize) -> (Vec<usize>, Vec<f32>) {
    let off = (1..=n_harmonics).map(|h| (12.0 * BPS as f64 * (h as f64).log2()).round() as usize).collect();
    let w = (1..=n_harmonics).map(|h| 0.85f32.powi(h as i32 - 1)).collect();
    (off, w)
}

/// Harmonic sum salience for the first `n_cand` bins (bin-major).
pub fn harmonic_sum(x: &[Vec<f32>], n_cand: usize, n_harmonics: usize) -> Vec<Vec<f32>> {
    let (off, w) = harmonic_offsets(n_harmonics);
    let n_bins = x.len();
    (0..n_cand)
        .into_par_iter()
        .map(|b| {
            let n = x[0].len();
            let mut s = vec![0.0f32; n];
            for (o, wt) in off.iter().zip(&w) {
                if b + o < n_bins {
                    for (v, xv) in s.iter_mut().zip(&x[b + o]) {
                        *v += wt * xv;
                    }
                }
            }
            s
        })
        .collect()
}

pub struct Candidates {
    pub times: Vec<f64>,
    /// activation[t][p] for MIDI pitch p (0..128)
    pub activation: Vec<[f32; 128]>,
    /// fractional pitch (in semitones relative to the tuned grid) of the peak
    pub fine: Vec<[f32; 128]>,
}

pub struct SalienceParams {
    pub fmin_midi: i32,
    pub fmax_midi: i32,
    pub max_voices: usize,
    pub n_harmonics: usize,
    pub rel_threshold: f32,
    pub fundamental_floor: f32,
    pub cancel: f32,
}

impl Default for SalienceParams {
    fn default() -> Self {
        SalienceParams { fmin_midi: 36, fmax_midi: 84, max_voices: 4, n_harmonics: 6, rel_threshold: 0.15, fundamental_floor: 0.08, cancel: 0.9 }
    }
}

pub fn multipitch_salience(y22: &[f32], p: &SalienceParams, tuning_cents: f64) -> Candidates {
    let (x, times) = compressed_cqt(y22, p.fmin_midi, p.fmax_midi, p.n_harmonics, tuning_cents);
    let n_bins = x.len();
    let n_frames = times.len();
    let n_cand = ((p.fmax_midi - p.fmin_midi) as usize * BPS + 1).min(n_bins);
    let (offsets, weights) = harmonic_offsets(p.n_harmonics);
    // frame-major working copy
    let mut frames: Vec<Vec<f32>> = (0..n_frames).map(|t| (0..n_bins).map(|k| x[k][t]).collect()).collect();
    let results: Vec<([f32; 128], [f32; 128])> = frames
        .par_iter_mut()
        .map(|xw| {
            let mut act = [0.0f32; 128];
            let mut fine = [0.0f32; 128];
            let energy = xw.iter().copied().fold(0.0f32, f32::max).max(1e-9);
            let mut blocked = vec![false; n_cand];
            let mut first_peak: Option<f32> = None;
            for _ in 0..p.max_voices {
                let mut best = (0usize, 0.0f32);
                for b in 0..n_cand {
                    if blocked[b] || xw[b] <= p.fundamental_floor * energy {
                        continue;
                    }
                    let mut s = 0.0;
                    for (o, w) in offsets.iter().zip(&weights) {
                        if b + o < n_bins {
                            s += w * xw[b + o];
                        }
                    }
                    if s > best.1 {
                        best = (b, s);
                    }
                }
                let (k, val) = best;
                let fp = *first_peak.get_or_insert(val);
                if !(val > p.rel_threshold * fp && val > 0.05) {
                    break;
                }
                let pitch = p.fmin_midi as f32 + k as f32 / BPS as f32;
                let semi = (pitch.round() as i32).clamp(0, 127) as usize;
                if val > act[semi] {
                    act[semi] = val;
                    fine[semi] = pitch;
                }
                let lo = k.saturating_sub(BPS + 1);
                let hi = (k + BPS + 1).min(n_cand - 1);
                for b in blocked.iter_mut().take(hi + 1).skip(lo) {
                    *b = true;
                }
                for o in &offsets {
                    for d in [-1isize, 0, 1] {
                        let b = k as isize + *o as isize + d;
                        if b >= 0 && (b as usize) < n_bins {
                            xw[b as usize] *= 1.0 - p.cancel;
                        }
                    }
                }
            }
            (act, fine)
        })
        .collect();
    let (activation, fine) = results.into_iter().unzip();
    Candidates { times, activation, fine }
}

pub struct NoteParams {
    pub threshold: f32,
    pub min_note: f64,
    pub max_gap: f64,
    pub reattack_ratio: f32,
}

impl Default for NoteParams {
    fn default() -> Self {
        NoteParams { threshold: 0.4, min_note: 0.08, max_gap: 0.035, reattack_ratio: 1.6 }
    }
}

/// Group per-pitch activations into notes; split repeated notes at re-attacks.
/// Velocity here is provisional (0-127 from activation strength); the
/// dynamics stage recomputes it from loudness.
pub fn candidates_to_notes(c: &Candidates, np: &NoteParams, source: &str) -> Vec<Note> {
    let hop = if c.times.len() > 1 { c.times[1] - c.times[0] } else { 0.01 };
    let n = c.activation.len();
    if n == 0 {
        return vec![];
    }
    let frame_max: Vec<f32> = c.activation.iter().map(|a| a.iter().copied().fold(0.0, f32::max)).collect();
    let gmax = frame_max.iter().copied().fold(0.0f32, f32::max);
    if gmax <= 0.0 {
        return vec![];
    }
    let local = max_filter(&frame_max, ((3.0 / hop) as usize).max(1));
    let norm: Vec<f32> = local.iter().map(|&l| l.max(0.25 * gmax)).collect();
    let gap = ((np.max_gap / hop).round() as usize).max(1);
    let min_frames = ((np.min_note / hop).round() as usize).max(1);
    let mut notes: Vec<Note> = (0..128usize)
        .into_par_iter()
        .flat_map_iter(|p| {
            let act: Vec<f32> = (0..n).map(|t| c.activation[t][p] / norm[t]).collect();
            let mut out = vec![];
            if act.iter().copied().fold(0.0, f32::max) <= np.threshold {
                return out.into_iter();
            }
            let mut on: Vec<bool> = act.iter().map(|&v| v > np.threshold).collect();
            let idx: Vec<usize> = (0..n).filter(|&i| on[i]).collect();
            for w in idx.windows(2) {
                if w[1] - w[0] > 1 && w[1] - w[0] <= gap + 1 {
                    for o in on.iter_mut().take(w[1]).skip(w[0]) {
                        *o = true;
                    }
                }
            }
            let mut t = 0;
            while t < n {
                if !on[t] {
                    t += 1;
                    continue;
                }
                let s = t;
                while t < n && on[t] {
                    t += 1;
                }
                for (s2, e2) in split_reattacks(&act[s..t], s, np.reattack_ratio, min_frames) {
                    if e2 - s2 < min_frames {
                        continue;
                    }
                    let strength = crate::dsp::util::median(&act[s2..e2]);
                    let mut note = Note::new(
                        p as i32,
                        c.times[s2],
                        c.times[e2 - 1] + hop,
                        (40.0 + 87.0 * strength).clamp(1.0, 127.0) as u8,
                        strength.clamp(0.0, 1.0),
                        source,
                    );
                    // intonation: deviation of the measured peak from the tuned semitone
                    let fines: Vec<f32> = (s2..e2).map(|i| c.fine[i][p]).filter(|v| *v > 0.0).collect();
                    if !fines.is_empty() {
                        note.cents = (crate::dsp::util::median(&fines) - p as f32) * 100.0;
                    }
                    out.push(note);
                }
            }
            out.into_iter()
        })
        .collect();
    notes.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(a.pitch.cmp(&b.pitch)));
    notes
}

fn split_reattacks(x: &[f32], offset: usize, ratio: f32, min_frames: usize) -> Vec<(usize, usize)> {
    let mut cuts = vec![0usize];
    let mut run_min = x[0];
    for i in 1..x.len() {
        run_min = run_min.min(x[i]);
        if x[i] > ratio * run_min && x[i - 1] <= run_min * 1.05 && i - cuts[cuts.len() - 1] >= min_frames {
            cuts.push(i);
            run_min = x[i];
        }
    }
    cuts.push(x.len());
    cuts.windows(2).map(|w| (offset + w[0], offset + w[1])).collect()
}

pub fn salience_notes(audio: &Audio, p: &SalienceParams, threshold: f32, tuning_cents: f64) -> Vec<Note> {
    let y = resample_mono(&audio.mono(), audio.sr, SR);
    let c = multipitch_salience(&y, p, tuning_cents);
    candidates_to_notes(&c, &NoteParams { threshold, ..Default::default() }, "salience")
}
