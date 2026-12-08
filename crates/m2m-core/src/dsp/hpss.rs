//! Harmonic/percussive separation by median filtering (Fitzgerald 2010),
//! with librosa-style soft masks and margins.

use rayon::prelude::*;

use super::cqt::transpose;
use super::stft::Spectrogram;
use super::util::median_filter;

pub struct Masks {
    /// frame-major masks matching the spectrogram layout
    pub harmonic: Vec<Vec<f32>>,
    pub percussive: Vec<Vec<f32>>,
}

/// Soft masks for a magnitude spectrogram (frame-major).
pub fn hpss_masks(mag: &[Vec<f32>], kernel: usize, margin_h: f32, margin_p: f32) -> Masks {
    let n_bins = mag.first().map_or(0, |f| f.len());
    // harmonic: median across time (per bin)
    let by_bin = transpose(mag, n_bins);
    let h_bin: Vec<Vec<f32>> = by_bin.par_iter().map(|row| median_filter(row, kernel)).collect();
    let h = transpose(&h_bin, mag.len());
    // percussive: median across frequency (per frame)
    let p: Vec<Vec<f32>> = mag.par_iter().map(|f| median_filter(f, kernel)).collect();
    let soft = |x: f32, r: f32| {
        let (x2, r2) = (x * x, r * r);
        if x2 + r2 <= 1e-20 {
            0.5
        } else {
            x2 / (x2 + r2)
        }
    };
    let harmonic = h
        .par_iter()
        .zip(&p)
        .map(|(hf, pf)| hf.iter().zip(pf).map(|(&a, &b)| soft(a, b * margin_h)).collect())
        .collect();
    let percussive = h
        .par_iter()
        .zip(&p)
        .map(|(hf, pf)| hf.iter().zip(pf).map(|(&a, &b)| soft(b, a * margin_p)).collect())
        .collect();
    Masks { harmonic, percussive }
}

pub fn apply_mask(spec: &Spectrogram, mask: &[Vec<f32>]) -> Spectrogram {
    let frames = spec
        .frames
        .par_iter()
        .zip(mask)
        .map(|(f, m)| f.iter().zip(m).map(|(c, &w)| c * w).collect())
        .collect();
    Spectrogram { frames, ..spec.clone() }
}

/// Harmonic part of a mono signal.
pub fn harmonic(x: &[f32], sr: u32) -> Vec<f32> {
    let spec = super::stft(x, 2048, 512, sr);
    let masks = hpss_masks(&spec.magnitude(), 31, 1.0, 1.0);
    super::istft(&apply_mask(&spec, &masks.harmonic), x.len())
}
