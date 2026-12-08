//! Probabilistic YIN (Mauch & Dixon 2014), following librosa.pyin.

use rayon::prelude::*;
use realfft::RealFftPlanner;

use super::{frame_rms, F0Curve};
use crate::audio::resample_mono;
use crate::types::Audio;

pub struct PyinParams {
    pub fmin: f64,
    pub fmax: f64,
    pub sr: u32,
    pub hop: usize,
    pub frame_length: usize,
    pub n_thresholds: usize,
    pub beta: (u32, u32),
    pub boltzmann: f64,
    pub resolution: f64,
    pub max_transition_rate: f64,
    pub switch_prob: f64,
    pub no_trough_prob: f64,
}

impl PyinParams {
    pub fn new(fmin: f64, fmax: f64) -> Self {
        PyinParams {
            fmin,
            fmax,
            sr: 16000,
            hop: 160,
            // need >= ~2 periods of fmin in a frame
            frame_length: if fmin >= 60.0 { 1024 } else { 2048 },
            n_thresholds: 100,
            beta: (2, 18),
            boltzmann: 2.0,
            resolution: 0.1,
            max_transition_rate: 35.92,
            switch_prob: 0.01,
            no_trough_prob: 0.01,
        }
    }
}

fn beta_cdf_int(x: f64, a: u32, b: u32) -> f64 {
    // I_x(a, b) for integers: sum_{j=a}^{a+b-1} C(n, j) x^j (1-x)^(n-j), n = a+b-1
    let n = a + b - 1;
    let mut s = 0.0;
    for j in a..=n {
        let mut c = 1.0f64;
        for i in 0..j {
            c *= (n - i) as f64 / (i + 1) as f64;
        }
        s += c * x.powi(j as i32) * (1.0 - x).powi((n - j) as i32);
    }
    s
}

pub fn pyin(audio: &Audio, p: &PyinParams) -> F0Curve {
    let y = resample_mono(&audio.mono(), audio.sr, p.sr);
    pyin_signal(&y, p)
}

pub fn pyin_signal(y: &[f32], p: &PyinParams) -> F0Curve {
    let sr = p.sr as f64;
    let fl = p.frame_length;
    let wl = fl / 2;
    let hop = p.hop;
    let n_frames = 1 + y.len() / hop;
    let min_period = (sr / p.fmax).floor() as usize;
    let max_period = ((sr / p.fmin).ceil() as usize).min(fl - wl - 1);
    let n_tau = max_period - min_period + 1;

    // thresholds and beta prior
    let thresholds: Vec<f64> = (0..=p.n_thresholds).map(|i| i as f64 / p.n_thresholds as f64).collect();
    let cdf: Vec<f64> = thresholds.iter().map(|&t| beta_cdf_int(t, p.beta.0, p.beta.1)).collect();
    let beta_probs: Vec<f64> = cdf.windows(2).map(|w| w[1] - w[0]).collect();
    let n_bps = (1.0 / p.resolution).ceil() as usize;
    let n_pitch = (12.0 * n_bps as f64 * (p.fmax / p.fmin).log2()).floor() as usize + 1;

    // padded signal (constant zeros, centred)
    let half = fl / 2;
    let fft_len = (2 * fl).next_power_of_two();
    let fwd = RealFftPlanner::<f64>::new().plan_fft_forward(fft_len);
    let inv = RealFftPlanner::<f64>::new().plan_fft_inverse(fft_len);

    // observation probabilities over 2*n_pitch states, per frame
    let per_frame: Vec<(Vec<(usize, f64)>, f64)> = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let start = (t * hop) as isize - half as isize;
            let frame: Vec<f64> = (0..fl)
                .map(|i| {
                    let j = start + i as isize;
                    if j >= 0 && (j as usize) < y.len() {
                        y[j as usize] as f64
                    } else {
                        0.0
                    }
                })
                .collect();
            // difference function d(tau) = E(0) + E(tau) - 2 r(tau), window wl
            let mut a = vec![0.0f64; fft_len];
            a[..fl].copy_from_slice(&frame);
            let mut b = vec![0.0f64; fft_len];
            b[..wl].copy_from_slice(&frame[..wl]);
            let mut fa = fwd.make_output_vec();
            let mut fb = fwd.make_output_vec();
            fwd.process(&mut a, &mut fa).unwrap();
            fwd.process(&mut b, &mut fb).unwrap();
            let mut prod: Vec<_> = fa.iter().zip(&fb).map(|(x, y)| x * y.conj()).collect();
            prod[0].im = 0.0;
            let l = prod.len() - 1;
            prod[l].im = 0.0;
            let mut r = inv.make_output_vec();
            inv.process(&mut prod, &mut r).unwrap();
            let norm = 1.0 / fft_len as f64;
            // r[tau] = sum_{j<wl} x[j] x[j+tau]
            let mut cs = vec![0.0f64; fl + 1];
            for i in 0..fl {
                cs[i + 1] = cs[i] + frame[i] * frame[i];
            }
            let energy = |tau: usize| cs[tau + wl] - cs[tau];
            let e0 = energy(0);
            let d: Vec<f64> = (0..=max_period).map(|tau| (e0 + energy(tau) - 2.0 * r[tau] * norm).max(0.0)).collect();
            // cumulative mean normalised difference for tau in [min_period, max_period]
            let mut cum = 0.0;
            let mut cmnd = vec![1.0f64; max_period + 1];
            for tau in 1..=max_period {
                cum += d[tau];
                cmnd[tau] = d[tau] / (cum / tau as f64 + 1e-30);
            }
            let yin: Vec<f64> = (min_period..=max_period).map(|tau| cmnd[tau]).collect();
            // parabolic shifts
            let mut shift = vec![0.0f64; n_tau];
            for i in 1..n_tau.saturating_sub(1) {
                let pa = (yin[i - 1] + yin[i + 1] - 2.0 * yin[i]) / 2.0;
                let pb = (yin[i + 1] - yin[i - 1]) / 2.0;
                if pb.abs() < pa.abs() {
                    shift[i] = -pb / (2.0 * pa);
                }
            }
            // troughs
            let mut troughs: Vec<usize> = vec![];
            if n_tau > 1 && yin[0] < yin[1] {
                troughs.push(0);
            }
            for i in 1..n_tau {
                let right = if i + 1 < n_tau { yin[i + 1] } else { yin[i] };
                if yin[i] < yin[i - 1] && yin[i] <= right {
                    troughs.push(i);
                }
            }
            if troughs.is_empty() {
                return (vec![], 0.0);
            }
            let nth = beta_probs.len();
            let heights: Vec<f64> = troughs.iter().map(|&i| yin[i]).collect();
            let mut probs = vec![0.0f64; troughs.len()];
            for th in 0..nth {
                let thr = thresholds[th + 1];
                let below: Vec<usize> = (0..troughs.len()).filter(|&k| heights[k] < thr).collect();
                let n_tr = below.len();
                if n_tr == 0 {
                    continue;
                }
                let lam = p.boltzmann;
                let zn = (1.0 - (-lam).exp()) / (1.0 - (-lam * n_tr as f64).exp());
                for (pos, &k) in below.iter().enumerate() {
                    probs[k] += zn * (-lam * pos as f64).exp() * beta_probs[th];
                }
            }
            let gmin = (0..troughs.len()).min_by(|&a, &b| heights[a].partial_cmp(&heights[b]).unwrap()).unwrap();
            let n_below_min = (0..nth).filter(|&th| heights[gmin] >= thresholds[th + 1]).count();
            probs[gmin] += p.no_trough_prob * beta_probs[..n_below_min].iter().sum::<f64>();

            let mut obs: Vec<(usize, f64)> = vec![];
            for (k, &ti) in troughs.iter().enumerate() {
                if probs[k] <= 0.0 {
                    continue;
                }
                let period = (min_period + ti) as f64 + shift[ti];
                let f0 = sr / period;
                let bin = (12.0 * n_bps as f64 * (f0 / p.fmin).log2()).round().clamp(0.0, n_pitch as f64 - 1.0) as usize;
                // librosa assigns (last one wins for identical bins)
                if let Some(e) = obs.iter_mut().find(|e| e.0 == bin) {
                    e.1 = probs[k];
                } else {
                    obs.push((bin, probs[k]));
                }
            }
            let voiced: f64 = obs.iter().map(|e| e.1).sum::<f64>().clamp(0.0, 1.0);
            (obs, voiced)
        })
        .collect();

    // Viterbi over voiced/unvoiced x pitch bins with a banded triangular transition.
    let max_semi = (p.max_transition_rate * 12.0 * hop as f64 / sr).round() as usize;
    let width = max_semi * n_bps + 1;
    let hw = width / 2;
    // triangular window (scipy.signal.triang, symmetric)
    let tri: Vec<f64> = (0..width)
        .map(|n| {
            let m = width as f64;
            if width % 2 == 1 {
                1.0 - (n as f64 - (m - 1.0) / 2.0).abs() / ((m + 1.0) / 2.0)
            } else {
                1.0 - (2.0 * n as f64 - m + 1.0).abs() / m
            }
        })
        .collect();
    // row-normalised local transition T[i][j] for |i-j|<=hw (no wrap): log values
    let local: Vec<Vec<f64>> = (0..n_pitch)
        .map(|i| {
            let lo = i.saturating_sub(hw);
            let hi = (i + hw).min(n_pitch - 1);
            let w: Vec<f64> = (lo..=hi).map(|j| tri[j + hw - i]).collect();
            let s: f64 = w.iter().sum();
            w.into_iter().map(|v| (v / s).ln()).collect()
        })
        .collect();
    let ls = p.switch_prob.ln();
    let lk = (1.0 - p.switch_prob).ln();
    let ns = 2 * n_pitch;
    let log_obs = |t: usize, s: usize| -> f64 {
        let (obs, voiced) = &per_frame[t];
        if s >= n_pitch {
            ((1.0 - voiced) / n_pitch as f64).max(1e-300).ln()
        } else {
            obs.iter().find(|e| e.0 == s).map_or(f64::NEG_INFINITY, |e| e.1.max(1e-300).ln())
        }
    };
    let mut delta: Vec<f64> = (0..ns)
        .map(|s| {
            let init = if s >= n_pitch { (1.0 / n_pitch as f64).ln() } else { f64::NEG_INFINITY };
            init + log_obs(0, s)
        })
        .collect();
    let mut back: Vec<Vec<u32>> = Vec::with_capacity(n_frames);
    back.push(vec![0; ns]);
    for t in 1..n_frames {
        let (bp, nd): (Vec<u32>, Vec<f64>) = (0..ns)
            .into_par_iter()
            .map(|s| {
                let i = s % n_pitch;
                let to_voiced = s < n_pitch;
                let lo = i.saturating_sub(hw);
                let hi = (i + hw).min(n_pitch - 1);
                let mut best = f64::NEG_INFINITY;
                let mut arg = 0u32;
                for j in lo..=hi {
                    // from state j (voiced) or j+n_pitch (unvoiced): T[j][i]
                    let jl = j.saturating_sub(hw);
                    let tji = local[j][i - jl];
                    for (from, sw) in [(j, to_voiced), (j + n_pitch, !to_voiced)] {
                        let v = delta[from] + tji + if sw { lk } else { ls };
                        if v > best {
                            best = v;
                            arg = from as u32;
                        }
                    }
                }
                (arg, best + log_obs(t, s))
            })
            .unzip();
        delta = nd;
        back.push(bp);
    }
    let mut state = (0..ns).max_by(|&a, &b| delta[a].partial_cmp(&delta[b]).unwrap()).unwrap();
    let mut states = vec![0usize; n_frames];
    for t in (0..n_frames).rev() {
        states[t] = state;
        if t > 0 {
            state = back[t][state] as usize;
        }
    }
    let times: Vec<f64> = (0..n_frames).map(|t| (t * hop) as f64 / sr).collect();
    let f0: Vec<f64> = states
        .iter()
        .map(|&s| if s < n_pitch { p.fmin * 2f64.powf((s % n_pitch) as f64 / (12.0 * n_bps as f64)) } else { f64::NAN })
        .collect();
    let voiced_prob: Vec<f32> = per_frame.iter().map(|e| e.1 as f32).collect();
    let rms = frame_rms(y, fl, hop, n_frames);
    F0Curve { times, f0, voiced_prob, rms }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_a_glide_and_silence() {
        let sr = 16000u32;
        let mut y = vec![];
        let mut ph = 0.0f64;
        for i in 0..sr as usize {
            let f = 220.0 * 2f64.powf(i as f64 / sr as f64 * 0.5); // 220 -> 311 Hz
            ph += 2.0 * std::f64::consts::PI * f / sr as f64;
            y.push((0.5 * ph.sin() + 0.2 * (2.0 * ph).sin()) as f32);
        }
        y.extend(vec![0.0; 8000]);
        let c = pyin_signal(&y, &PyinParams::new(65.0, 1100.0));
        let m = c.midi();
        let i = 50; // 0.5 s: f = 220*2^0.25
        let want = crate::types::hz_to_midi(220.0 * 2f64.powf(0.25));
        assert!((m[i] - want).abs() < 0.2, "{} vs {want}", m[i]);
        assert!(m[m.len() - 5].is_nan());
    }
}
