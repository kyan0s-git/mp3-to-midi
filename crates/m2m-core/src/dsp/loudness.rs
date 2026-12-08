//! Perceptual loudness (ITU-R BS.1770 K-weighting) envelopes.

use crate::types::Audio;

#[derive(Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 3],
}

impl Biquad {
    fn high_shelf(fs: f64, fc: f64, gain_db: f64, q: f64) -> Self {
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let sa = 2.0 * a.sqrt() * alpha;
        let b = [
            a * ((a + 1.0) + (a - 1.0) * c + sa),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - sa),
        ];
        let a_ = [(a + 1.0) - (a - 1.0) * c + sa, 2.0 * ((a - 1.0) - (a + 1.0) * c), (a + 1.0) - (a - 1.0) * c - sa];
        Self::norm(b, a_)
    }
    fn high_pass(fs: f64, fc: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let b = [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0];
        let a = [1.0 + alpha, -2.0 * c, 1.0 - alpha];
        Self::norm(b, a)
    }
    fn norm(b: [f64; 3], a: [f64; 3]) -> Self {
        Biquad { b: [b[0] / a[0], b[1] / a[0], b[2] / a[0]], a: [1.0, a[1] / a[0], a[2] / a[0]] }
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0, 0.0, 0.0);
        x.iter()
            .map(|&v| {
                let v = v as f64;
                let y = self.b[0] * v + self.b[1] * x1 + self.b[2] * x2 - self.a[1] * y1 - self.a[2] * y2;
                x2 = x1;
                x1 = v;
                y2 = y1;
                y1 = y;
                y as f32
            })
            .collect()
    }
}

fn k_weight(x: &[f32], sr: u32) -> Vec<f32> {
    let fs = sr as f64;
    let shelf = Biquad::high_shelf(fs, 1500.0, 4.0, std::f64::consts::FRAC_1_SQRT_2);
    let hp = Biquad::high_pass(fs, 38.0, 0.5);
    hp.run(&shelf.run(x))
}

/// Loudness envelope in LUFS-like dB (K-weighted mean square summed over
/// channels, -0.691 dB offset), `window` seconds long every `hop` seconds,
/// windows centred on frame times `i*hop`.
#[derive(Clone, Debug)]
pub struct Envelope {
    pub hop: f64,
    pub db: Vec<f32>,
}

impl Envelope {
    pub fn at(&self, t: f64) -> f32 {
        if self.db.is_empty() {
            return -120.0;
        }
        let i = ((t / self.hop).round().max(0.0) as usize).min(self.db.len() - 1);
        self.db[i]
    }
    /// Max over [t0, t1].
    pub fn max_in(&self, t0: f64, t1: f64) -> f32 {
        if self.db.is_empty() {
            return -120.0;
        }
        let a = ((t0 / self.hop).floor().max(0.0) as usize).min(self.db.len() - 1);
        let b = ((t1 / self.hop).ceil().max(0.0) as usize).min(self.db.len() - 1);
        self.db[a..=b.max(a)].iter().copied().fold(-120.0, f32::max)
    }
    pub fn times(&self) -> Vec<f64> {
        (0..self.db.len()).map(|i| i as f64 * self.hop).collect()
    }
}

pub fn envelope(a: &Audio, window: f64, hop: f64) -> Envelope {
    let sr = a.sr;
    let n = a.len();
    let mut power = vec![0.0f64; n + 1]; // cumulative sum of summed channel power
    let weighted: Vec<Vec<f32>> = a.channels.iter().map(|c| k_weight(c, sr)).collect();
    for i in 0..n {
        let p: f64 = weighted.iter().map(|c| (c[i] as f64).powi(2)).sum();
        power[i + 1] = power[i] + p;
    }
    let w = ((window * sr as f64) as usize).max(1);
    let h = (hop * sr as f64).max(1.0);
    let frames = (n as f64 / h).ceil() as usize + 1;
    let db = (0..frames)
        .map(|f| {
            let c = (f as f64 * h) as isize;
            let lo = (c - (w / 2) as isize).clamp(0, n as isize) as usize;
            let hi = (c + (w / 2) as isize).clamp(0, n as isize) as usize;
            if hi <= lo {
                return -120.0;
            }
            let ms = (power[hi] - power[lo]) / (hi - lo) as f64;
            (-0.691 + 10.0 * ms.max(1e-12).log10()).max(-120.0) as f32
        })
        .collect();
    Envelope { hop, db }
}

/// Gated integrated loudness (BS.1770-4), in LUFS.
pub fn integrated(a: &Audio) -> f64 {
    let e = envelope(a, 0.4, 0.1);
    let abs: Vec<f64> = e.db.iter().map(|&v| v as f64).filter(|&v| v > -70.0).collect();
    if abs.is_empty() {
        return -70.0;
    }
    let lin = |v: &[f64]| 10.0 * (v.iter().map(|x| 10f64.powf(x / 10.0)).sum::<f64>() / v.len() as f64).log10();
    let rel = lin(&abs) - 10.0;
    let gated: Vec<f64> = abs.into_iter().filter(|&v| v > rel).collect();
    if gated.is_empty() {
        return -70.0;
    }
    lin(&gated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_scale_1k_sine_is_about_minus_3_lufs() {
        let sr = 48000;
        let x: Vec<f32> = (0..sr * 3).map(|i| (2.0 * std::f32::consts::PI * 997.0 * i as f32 / sr as f32).sin()).collect();
        let l = integrated(&Audio::from_mono(x, sr));
        assert!((l - (-3.01)).abs() < 0.3, "{l}");
    }
}
