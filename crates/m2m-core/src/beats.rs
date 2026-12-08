//! Beat and downbeat tracking -> the tempo map the MIDI file is built on.
//!
//! Tempo: autocorrelation tempogram with a log-normal prior around 120 BPM.
//! Beats: Ellis' dynamic-programming tracker. Both follow librosa. Meter and
//! bar phase come from low-frequency (kick/bass) accents.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

use crate::audio::resample_mono;
use crate::dsp::onset::onset_strength;
use crate::dsp::stft::stft;
use crate::types::Audio;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BeatGrid {
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub beats_per_bar: u32,
    pub tempo: f64,
    pub method: String,
}

const SR: u32 = 22050;
const HOP: usize = 256;

pub fn estimate_tempo(env: &[f32], start_bpm: f64) -> f64 {
    let fr = SR as f64 / HOP as f64;
    let win = (8.0 * fr) as usize; // 8 s autocorrelation window
    let n = env.len();
    if n < 4 {
        return start_bpm;
    }
    let fft_len = (2 * win).next_power_of_two();
    let fwd = RealFftPlanner::<f32>::new().plan_fft_forward(fft_len);
    let inv = RealFftPlanner::<f32>::new().plan_fft_inverse(fft_len);
    let hann: Vec<f32> = (0..win).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / win as f32).cos()).collect();
    let step = 4; // the tempogram is averaged over time; every 4th frame is plenty
    let frames: Vec<usize> = (0..n).step_by(step).collect();
    let sum = frames
        .par_iter()
        .map(|&t| {
            let mut buf = vec![0.0f32; fft_len];
            let start = t as isize - (win / 2) as isize;
            for i in 0..win {
                let j = start + i as isize;
                if j >= 0 && (j as usize) < n {
                    buf[i] = env[j as usize] * hann[i];
                }
            }
            let mut spec = fwd.make_output_vec();
            fwd.process(&mut buf, &mut spec).unwrap();
            let mut pw: Vec<_> = spec.iter().map(|c| realfft::num_complex::Complex32::new(c.norm_sqr(), 0.0)).collect();
            let mut ac = inv.make_output_vec();
            inv.process(&mut pw, &mut ac).unwrap();
            let ac = &ac[..win];
            let mx = ac.iter().copied().fold(0.0f32, f32::max);
            if mx > 0.0 {
                ac.iter().map(|v| v / mx).collect::<Vec<f32>>()
            } else {
                vec![0.0; win]
            }
        })
        .reduce(|| vec![0.0; win], |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect());
    let tg: Vec<f64> = sum.iter().map(|v| *v as f64 / frames.len() as f64).collect();
    let mut best = (start_bpm, f64::NEG_INFINITY);
    for (lag, &v) in tg.iter().enumerate().skip(1) {
        let bpm = 60.0 * fr / lag as f64;
        if bpm > 320.0 {
            continue;
        }
        let prior = -0.5 * ((bpm.log2() - start_bpm.log2()) / 1.0).powi(2);
        let score = (1e6 * v.max(0.0)).ln_1p() + prior;
        if score > best.1 {
            best = (bpm, score);
        }
    }
    best.0
}

/// Ellis dynamic-programming beat tracker; returns beat frames.
pub fn track_dp(env: &[f32], bpm: f64, tightness: f64) -> Vec<usize> {
    let fr = SR as f64 / HOP as f64;
    let n = env.len();
    if n == 0 || env.iter().all(|v| *v == 0.0) {
        return vec![];
    }
    let mean = env.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let sd = (env.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (n.max(2) - 1) as f64).sqrt().max(1e-12);
    let period = (60.0 * fr / bpm).round().max(1.0) as isize;
    // local score: onset envelope smoothed by a Gaussian of width ~period/32
    let win: Vec<f64> = (-period..=period).map(|i| (-0.5 * (i as f64 * 32.0 / period as f64).powi(2)).exp()).collect();
    let local: Vec<f64> = (0..n as isize)
        .map(|i| {
            let mut s = 0.0;
            for (k, w) in win.iter().enumerate() {
                let j = i + k as isize - period;
                if j >= 0 && (j as usize) < n {
                    s += w * env[j as usize] as f64 / sd;
                }
            }
            s
        })
        .collect();
    let lmax = local.iter().copied().fold(0.0, f64::max);
    let w0 = -2 * period;
    let w1 = -(period as f64 / 2.0).round() as isize;
    let offsets: Vec<isize> = (w0..=w1).collect();
    let txwt: Vec<f64> = offsets.iter().map(|&o| -tightness * ((-o as f64) / period as f64).ln().powi(2)).collect();
    let mut cum = vec![0.0f64; n];
    let mut back = vec![-1isize; n];
    let mut first = true;
    for i in 0..n {
        let mut best = (f64::NEG_INFINITY, -1isize);
        for (k, &o) in offsets.iter().enumerate() {
            let j = i as isize + o;
            let c = txwt[k] + if j >= 0 { cum[j as usize] } else { 0.0 };
            if c > best.0 {
                best = (c, j);
            }
        }
        cum[i] = local[i] + best.0;
        if first && local[i] < 0.01 * lmax {
            back[i] = -1;
        } else {
            back[i] = best.1;
            first = false;
        }
    }
    // last beat: last local max of cumscore above half the median of local maxima
    let maxima: Vec<usize> = (1..n.saturating_sub(1)).filter(|&i| cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]).collect();
    if maxima.is_empty() {
        return vec![];
    }
    let mut vals: Vec<f64> = maxima.iter().map(|&i| cum[i]).collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = vals[vals.len() / 2];
    let tail = *maxima.iter().rev().find(|&&i| cum[i] >= 0.5 * med).unwrap_or(&maxima[maxima.len() - 1]);
    let mut beats = vec![tail];
    while let Some(&b) = beats.last() {
        let p = back[b];
        if p < 0 {
            break;
        }
        beats.push(p as usize);
    }
    beats.reverse();
    // trim weak leading/trailing beats
    let lb: Vec<f64> = beats.iter().map(|&b| local[b]).collect();
    let hann5 = [0.0, 0.5, 1.0, 0.5, 0.0];
    let smooth: Vec<f64> = (0..lb.len())
        .map(|i| (0..5).map(|k| {
            let j = i as isize + k as isize - 2;
            if j >= 0 && (j as usize) < lb.len() { hann5[k] * lb[j as usize] } else { 0.0 }
        }).sum())
        .collect();
    let thr = 0.5 * (smooth.iter().map(|v| v * v).sum::<f64>() / smooth.len().max(1) as f64).sqrt();
    let s = smooth.iter().position(|&v| v >= thr).unwrap_or(0);
    let e = smooth.iter().rposition(|&v| v >= thr).map_or(beats.len(), |i| i + 1);
    beats[s..e.max(s)].to_vec()
}

fn meter(strength: &[f64]) -> u32 {
    let n = strength.len();
    if n < 9 {
        return 4;
    }
    let m = strength.iter().sum::<f64>() / n as f64;
    let s: Vec<f64> = strength.iter().map(|v| v - m).collect();
    if s.iter().all(|v| v.abs() < 1e-12) {
        return 4;
    }
    let ac = |lag: usize| (0..n - lag).map(|i| s[i] * s[i + lag]).sum::<f64>() / (n - lag) as f64;
    let (a3, a4) = (ac(3), ac(4));
    if a3 > 1.2 * a4.max(0.0) && a3 > 0.0 {
        3
    } else {
        4
    }
}

/// DSP beat tracker. `rhythm` (drums+bass stems) gives cleaner onsets than the mix.
pub fn track(audio: &Audio) -> BeatGrid {
    let y = resample_mono(&audio.mono(), audio.sr, SR);
    if y.iter().all(|v| *v == 0.0) {
        return BeatGrid { beats_per_bar: 4, tempo: 120.0, method: "dsp-beats".into(), ..Default::default() };
    }
    let env = onset_strength(&y, SR, HOP, 1, 1);
    let tempo = estimate_tempo(&env, 120.0);
    let frames = track_dp(&env, tempo, 100.0);
    let fr = SR as f64 / HOP as f64;
    let beats: Vec<f64> = frames.iter().map(|&f| f as f64 / fr).collect();
    if beats.len() < 2 {
        return BeatGrid { downbeats: beats.iter().take(1).copied().collect(), beats, beats_per_bar: 4, tempo, method: "dsp-beats".into() };
    }
    // bar phase: beats with the most low-frequency (kick/bass) onset energy
    let spec = stft(&y, 2048, HOP, SR);
    let low_bins = (200.0 * 2048.0 / SR as f64) as usize;
    let mag = spec.magnitude();
    let mut low_env = vec![0.0f64; mag.len()];
    for t in 1..mag.len() {
        low_env[t] = (0..low_bins)
            .map(|k| ((1.0 + mag[t][k]).ln() - (1.0 + mag[t - 1][k]).ln()).max(0.0) as f64)
            .sum();
    }
    let strength: Vec<f64> = frames
        .iter()
        .map(|&f| low_env[f.saturating_sub(2)..(f + 3).min(low_env.len())].iter().copied().fold(0.0, f64::max))
        .collect();
    let m = meter(&strength) as usize;
    let phase = (0..m)
        .max_by(|&a, &b| {
            let mean = |p: usize| {
                let v: Vec<f64> = strength.iter().skip(p).step_by(m).copied().collect();
                v.iter().sum::<f64>() / v.len().max(1) as f64
            };
            mean(a).partial_cmp(&mean(b)).unwrap()
        })
        .unwrap_or(0);
    let downbeats = beats.iter().skip(phase).step_by(m).copied().collect();
    let tempo = 60.0 / crate::dsp::util::median_f64(&beats.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
    BeatGrid { beats, downbeats, beats_per_bar: m as u32, tempo, method: "dsp-beats".into() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_track_tempo() {
        let sr = 22050u32;
        let bpm = 100.0;
        let mut y = vec![0.0f32; sr as usize * 20];
        let period = (60.0 / bpm * sr as f64) as usize;
        let mut i = 0;
        while i + 200 < y.len() {
            for k in 0..200 {
                y[i + k] = ((k as f32) * 0.7).sin() * (-(k as f32) / 40.0).exp();
            }
            i += period;
        }
        let g = track(&Audio::from_mono(y, sr));
        assert!((g.tempo - bpm).abs() < 2.0, "tempo {}", g.tempo);
        assert!(g.beats.len() > 25);
    }
}
