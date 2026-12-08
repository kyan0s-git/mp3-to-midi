//! Predominant-melody f0 for signals with several voices (Melodia-style):
//! harmonic-sum salience on a CQT, then a Viterbi path that charges for pitch
//! jumps. [`hybrid`] keeps pYIN's finer pitch wherever both agree.

use rayon::prelude::*;

use super::{range, F0Curve};
use crate::audio::resample_mono;
use crate::dsp::util::{interp, max_filter};
use crate::poly::{compressed_cqt, harmonic_sum, BPS, HOP, SR};
use crate::types::{hz_to_midi, midi_to_hz, Audio};

pub fn predominant_f0(audio: &Audio, role: &str, tuning_cents: f64) -> F0Curve {
    let (fmin, fmax) = range(role);
    let lo = hz_to_midi(fmin).floor() as i32;
    let hi = hz_to_midi(fmax).ceil() as i32;
    let y = resample_mono(&audio.mono(), audio.sr, SR);
    let (x, times) = compressed_cqt(&y, lo, hi, 6, tuning_cents);
    let t_n = times.len();
    let n_cand = ((hi - lo) as usize * BPS + 1).min(x.len());
    let mut sal = harmonic_sum(&x, n_cand, 6);
    // require energy at the fundamental itself
    let xmax: Vec<f32> = (0..t_n).map(|t| x.iter().map(|r| r[t]).fold(0.0f32, f32::max).max(1e-9)).collect();
    for (b, row) in sal.iter_mut().enumerate() {
        for t in 0..t_n {
            if x[b][t] <= 0.08 * xmax[t] {
                row[t] = 0.0;
            }
        }
    }
    let frame_peak: Vec<f32> = (0..t_n).map(|t| sal.iter().map(|r| r[t]).fold(0.0f32, f32::max)).collect();
    let b_n = n_cand;
    let (jump_cost, max_jump) = (0.12f32, 3.0f32);
    let trans: Vec<f32> = (0..b_n).map(|d| -(jump_cost * d as f32).min(max_jump)).collect();

    let log_e = |b: usize, t: usize| (sal[b][t] / (frame_peak[t] + 1e-9) + 1e-3).ln();
    let mut delta: Vec<f32> = (0..b_n).map(|b| log_e(b, 0)).collect();
    let mut back: Vec<Vec<u16>> = vec![vec![0; b_n]; t_n];
    for t in 1..t_n {
        let prev = &delta;
        let (bp, nd): (Vec<u16>, Vec<f32>) = (0..b_n)
            .into_par_iter()
            .map(|b| {
                let mut best = f32::NEG_INFINITY;
                let mut arg = 0usize;
                for (a, &pv) in prev.iter().enumerate() {
                    let v = pv + trans[a.abs_diff(b)];
                    if v > best {
                        best = v;
                        arg = a;
                    }
                }
                (arg as u16, best + log_e(b, t))
            })
            .unzip();
        back[t] = bp;
        delta = nd;
    }
    let mut path = vec![0usize; t_n];
    if t_n > 0 {
        path[t_n - 1] = (0..b_n).max_by(|&a, &b| delta[a].partial_cmp(&delta[b]).unwrap()).unwrap_or(0);
        for t in (1..t_n).rev() {
            path[t - 1] = back[t][path[t]] as usize;
        }
    }
    let local = max_filter(&frame_peak, ((3.0 * SR as f64 / HOP as f64) as usize).max(1));
    let mut f0 = vec![f64::NAN; t_n];
    let mut prob = vec![0.0f32; t_n];
    let mut rms = vec![0.0f32; t_n];
    for t in 0..t_n {
        let k = path[t].clamp(1, b_n.saturating_sub(2).max(1));
        let (a, b, c) = (sal[k - 1][t], sal[k][t], sal[(k + 1).min(b_n - 1)][t]);
        let den = a - 2.0 * b + c;
        let shift = if den.abs() > 1e-9 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
        let midi = lo as f64 + tuning_cents / 100.0 + (k as f64 + shift as f64) / BPS as f64;
        let conf = sal[path[t]][t] / (local[t] + 1e-9);
        prob[t] = conf.clamp(0.0, 1.0);
        if conf > 0.25 {
            f0[t] = midi_to_hz(midi);
        }
        let m = x.iter().map(|r| r[t]).sum::<f32>() / x.len() as f32;
        rms[t] = m * m;
    }
    F0Curve { times, f0, voiced_prob: prob, rms }
}

/// pYIN pitch where it agrees with the predominant melody, the melody
/// elsewhere; voicing comes from the melody tracker (pYIN alone may follow a
/// harmony voice). Output is on pYIN's grid.
pub fn hybrid(pyin: &F0Curve, melody: &F0Curve, agree_semitones: f64) -> F0Curve {
    let mm: Vec<f64> = melody.midi().iter().map(|v| if v.is_finite() { *v } else { -1000.0 }).collect();
    let mv: Vec<f64> = melody.f0.iter().map(|v| if v.is_finite() { 1.0 } else { 0.0 }).collect();
    let mp: Vec<f64> = melody.voiced_prob.iter().map(|&v| v as f64).collect();
    let pm = pyin.midi();
    let mut f0 = vec![f64::NAN; pyin.times.len()];
    let mut prob = vec![0.0f32; pyin.times.len()];
    for (i, &t) in pyin.times.iter().enumerate() {
        let m_mid = interp(t, &melody.times, &mm);
        let voiced = interp(t, &melody.times, &mv) > 0.5;
        if !voiced {
            continue;
        }
        let use_pyin = pm[i].is_finite() && (pm[i] - m_mid).abs() <= agree_semitones;
        let mid = if use_pyin { pm[i] } else { m_mid };
        f0[i] = midi_to_hz(mid);
        prob[i] = pyin.voiced_prob[i].max(interp(t, &melody.times, &mp) as f32);
    }
    F0Curve { times: pyin.times.clone(), f0, voiced_prob: prob, rms: pyin.rms.clone() }
}
