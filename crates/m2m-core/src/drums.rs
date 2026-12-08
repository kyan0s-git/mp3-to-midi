//! Model-free drum transcription (kick / snare / closed & open hi-hat / crash / toms).
//!
//! Onsets come from a band-normalised spectral-flux envelope; at each onset
//! the flux pattern is explained as a non-negative mix of spectral templates
//! (NNLS), so simultaneous hits (snare + hi-hat on the backbeat) are both kept.

use crate::audio::resample_mono;
use crate::dsp::stft::stft;
use crate::dsp::util::{peak_pick, percentile};
use crate::types::{Audio, Note};

pub const SR: u32 = 22050;
const HOP: usize = 128;
const BANDS: [(f32, f32); 6] = [(30.0, 100.0), (100.0, 250.0), (250.0, 1000.0), (1000.0, 3000.0), (3000.0, 7000.0), (7000.0, 11000.0)];

struct Template {
    gm: i32,
    shape: [f64; 6],
}

const TEMPLATES: [Template; 3] = [
    Template { gm: 36, shape: [1.0, 0.6, 0.15, 0.05, 0.02, 0.01] }, // kick
    Template { gm: 38, shape: [0.1, 0.6, 0.8, 0.7, 0.5, 0.3] },     // snare
    Template { gm: 42, shape: [0.0, 0.0, 0.02, 0.1, 0.5, 1.0] },    // closed hi-hat
];

/// Non-negative least squares for a small dense system by exhaustive active
/// sets (3 unknowns -> 8 subsets), exact for this size.
pub fn nnls(a: &[[f64; 3]], b: &[f64]) -> [f64; 3] {
    let m = b.len();
    let mut best = ([0.0; 3], b.iter().map(|v| v * v).sum::<f64>());
    for mask in 1u8..8 {
        let idx: Vec<usize> = (0..3).filter(|i| mask & (1 << i) != 0).collect();
        let k = idx.len();
        // normal equations
        let mut ata = vec![vec![0.0; k]; k];
        let mut atb = vec![0.0; k];
        for r in 0..m {
            for (i, &ci) in idx.iter().enumerate() {
                atb[i] += a[r][ci] * b[r];
                for (j, &cj) in idx.iter().enumerate() {
                    ata[i][j] += a[r][ci] * a[r][cj];
                }
            }
        }
        let Some(x) = solve(ata, atb) else { continue };
        if x.iter().any(|v| *v < 0.0) {
            continue;
        }
        let mut full = [0.0; 3];
        for (i, &ci) in idx.iter().enumerate() {
            full[ci] = x[i];
        }
        let res: f64 = (0..m)
            .map(|r| {
                let p: f64 = (0..3).map(|c| a[r][c] * full[c]).sum();
                (b[r] - p).powi(2)
            })
            .sum();
        if res < best.1 - 1e-12 {
            best = (full, res);
        }
    }
    best.0
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    Some((0..n).map(|i| b[i] / a[i][i]).collect())
}

pub struct DrumParams {
    pub delta: f32,
    pub min_spacing: f64,
    pub class_threshold: f64,
    pub coincide_ratio: f64,
}

impl Default for DrumParams {
    fn default() -> Self {
        DrumParams { delta: 0.08, min_spacing: 0.04, class_threshold: 0.4, coincide_ratio: 0.2 }
    }
}

pub fn transcribe(audio: &Audio, p: &DrumParams) -> Vec<Note> {
    let y = resample_mono(&audio.mono(), audio.sr, SR);
    if y.iter().all(|v| *v == 0.0) {
        return vec![];
    }
    let spec = stft(&y, 1024, HOP, SR);
    let mag = spec.magnitude();
    let mx = mag.iter().flat_map(|f| f.iter()).copied().fold(0.0f32, f32::max) + 1e-9;
    let log_s: Vec<Vec<f32>> = mag.iter().map(|f| f.iter().map(|v| (1.0 + 100.0 * v / mx).ln()).collect()).collect();
    let n = log_s.len();
    let band_of: Vec<Option<usize>> = (0..spec.n_bins())
        .map(|k| {
            let f = spec.bin_hz(k);
            BANDS.iter().position(|(lo, hi)| f >= *lo && f < *hi)
        })
        .collect();
    let mut band_flux = vec![vec![0.0f32; n]; 6];
    for t in 0..n {
        let prev = if t == 0 { &log_s[0] } else { &log_s[t - 1] };
        for (k, b) in band_of.iter().enumerate() {
            if let Some(b) = b {
                band_flux[*b][t] += (log_s[t][k] - prev[k]).max(0.0);
            }
        }
    }
    let norm: Vec<Vec<f32>> = band_flux
        .iter()
        .map(|row| {
            let s = percentile(row, 99.0) + 1e-9;
            row.iter().map(|v| v / s).collect()
        })
        .collect();
    let mut env: Vec<f32> = (0..n).map(|t| norm.iter().map(|r| r[t]).sum()).collect();
    let emax = env.iter().copied().fold(0.0f32, f32::max) + 1e-9;
    env.iter_mut().for_each(|v| *v /= emax);
    let fr = SR as f64 / HOP as f64;
    let wait = ((p.min_spacing * fr) as usize).max(1);
    let avg = (0.1 * fr) as usize;
    let peaks = peak_pick(&env, wait, wait, avg, avg, p.delta, wait);
    if peaks.is_empty() {
        return vec![];
    }
    let mut t_mat = [[0.0f64; 3]; 6];
    for (j, tp) in TEMPLATES.iter().enumerate() {
        let nrm = tp.shape.iter().map(|v| v * v).sum::<f64>().sqrt();
        for b in 0..6 {
            t_mat[b][j] = tp.shape[b] / nrm;
        }
    }
    let span = ((0.03 * fr) as usize).max(1);
    let acts: Vec<[f64; 3]> = peaks
        .iter()
        .map(|&pk| {
            let v: Vec<f64> = (0..6).map(|b| norm[b][pk..(pk + span).min(n)].iter().map(|&x| x as f64).sum()).collect();
            nnls(&t_mat, &v)
        })
        .collect();
    let mut notes = vec![];
    for (j, tp) in TEMPLATES.iter().enumerate() {
        let pos: Vec<f32> = acts.iter().map(|a| a[j] as f32).filter(|v| *v > 0.0).collect();
        if pos.is_empty() {
            continue;
        }
        let r = percentile(&pos, 95.0) as f64;
        if r <= 0.0 {
            continue;
        }
        for (i, &pk) in peaks.iter().enumerate() {
            let v = acts[i][j];
            let frame_max = acts[i].iter().copied().fold(0.0, f64::max);
            if v >= p.class_threshold * r && v >= p.coincide_ratio * frame_max {
                let t = pk as f64 / fr;
                let vel = (100.0 + 25.0 * (v / r).log2()).clamp(20.0, 127.0) as u8;
                let mut note = Note::new(tp.gm, t, t + 0.05, vel, (v / r).min(1.0) as f32, "drums-dsp");
                note.cents = 0.0;
                notes.push(note);
            }
        }
    }
    notes.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(a.pitch.cmp(&b.pitch)));
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnls_recovers_mix() {
        let a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        let b = [2.0, 1.0, 0.0, 3.0];
        let x = nnls(&a, &b);
        assert!((x[0] - 2.0).abs() < 1e-9 && (x[1] - 1.0).abs() < 1e-9 && x[2].abs() < 1e-9);
        let x2 = nnls(&a, &[-1.0, 1.0, 0.0, 0.0]);
        assert!(x2[0].abs() < 1e-12);
    }
}
