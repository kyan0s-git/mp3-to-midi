//! Onset strength (log-mel spectral flux, as in librosa) and onset picking.

use rayon::prelude::*;

use super::stft::stft;
use super::util::peak_pick;

fn hz_to_mel(f: f64) -> f64 {
    // Slaney
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// Slaney-normalised triangular mel filterbank: n_mels x (n_fft/2+1).
pub fn mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * sr as f64 / n_fft as f64).collect();
    let (mmin, mmax) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (n_mels + 1) as f64)).collect();
    (0..n_mels)
        .map(|m| {
            let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = 2.0 / (hi - lo);
            fft_freqs
                .iter()
                .map(|&f| {
                    let up = (f - lo) / (c - lo);
                    let down = (hi - f) / (hi - c);
                    (up.min(down).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// Log-power mel spectrogram (dB, top_db=80), frame-major.
pub fn log_mel(x: &[f32], sr: u32, n_fft: usize, hop: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let spec = stft(x, n_fft, hop, sr);
    let fb = mel_filterbank(sr, n_fft, n_mels, 0.0, sr as f64 / 2.0);
    let mut m: Vec<Vec<f32>> = spec
        .frames
        .par_iter()
        .map(|f| {
            let p: Vec<f32> = f.iter().map(|c| c.norm_sqr()).collect();
            fb.iter().map(|w| w.iter().zip(&p).map(|(a, b)| a * b).sum::<f32>()).collect()
        })
        .collect();
    let mut top = f32::MIN;
    for f in m.iter_mut() {
        for v in f.iter_mut() {
            *v = 10.0 * v.max(1e-10).log10();
            top = top.max(*v);
        }
    }
    for f in m.iter_mut() {
        for v in f.iter_mut() {
            *v = v.max(top - 80.0);
        }
    }
    m
}

/// librosa.onset.onset_strength(y, sr, hop_length, lag, max_size) with n_fft=2048, 128 mels.
pub fn onset_strength(x: &[f32], sr: u32, hop: usize, lag: usize, max_size: usize) -> Vec<f32> {
    let n_fft = 2048;
    let s = log_mel(x, sr, n_fft, hop, 128);
    let n = s.len();
    let reference: Vec<Vec<f32>> = if max_size <= 1 {
        s.clone()
    } else {
        s.iter()
            .map(|f| {
                let h = max_size / 2;
                (0..f.len())
                    .map(|k| {
                        let lo = k.saturating_sub(h);
                        let hi = (k + h + 1).min(f.len());
                        f[lo..hi].iter().copied().fold(f32::MIN, f32::max)
                    })
                    .collect()
            })
            .collect()
    };
    let mut env = vec![0.0f32; n];
    for t in lag..n {
        let d: f32 = s[t].iter().zip(&reference[t - lag]).map(|(a, b)| (a - b).max(0.0)).sum::<f32>();
        env[t] = d / s[t].len() as f32;
    }
    // librosa pads by lag + n_fft/(2*hop) frames on the left (centering), then trims.
    let pad = lag + n_fft / (2 * hop);
    let mut out = vec![0.0f32; pad.min(n)];
    out.extend_from_slice(&env[lag.min(n)..]);
    out.truncate(n);
    out.resize(n, 0.0);
    out
}

/// Note onsets (seconds), as librosa.onset.onset_detect on `onset_strength(lag=2, max_size=3)`.
pub fn detect_onsets(x: &[f32], sr: u32, hop: usize, delta: f32) -> Vec<f64> {
    if x.iter().all(|v| *v == 0.0) {
        return vec![];
    }
    let mut env = onset_strength(x, sr, hop, 2, 3);
    let mn = env.iter().copied().fold(f32::MAX, f32::min);
    for v in env.iter_mut() {
        *v -= mn;
    }
    let mx = env.iter().copied().fold(0.0f32, f32::max);
    if mx > 0.0 {
        for v in env.iter_mut() {
            *v /= mx;
        }
    }
    let fr = sr as f64 / hop as f64;
    let pre_max = (0.03 * fr) as usize;
    let post_max = 1;
    let pre_avg = (0.10 * fr) as usize;
    let post_avg = (0.10 * fr) as usize + 1;
    let wait = (0.05 * fr) as usize;
    peak_pick(&env, pre_max, post_max, pre_avg, post_avg, delta, wait)
        .into_iter()
        .map(|i| i as f64 / fr)
        .collect()
}
