//! Constant-Q transform via sparse spectral kernels (Brown & Puckette 1992).
//!
//! Each bin k is a Hann-windowed complex exponential at f_k = fmin * 2^(k/bpo)
//! with length Q*sr/f_k. Kernels are transformed once into the frequency
//! domain, sparsified, and applied to the FFT of each frame. Responses are
//! L1-normalised (a sinusoid gives the same magnitude in every bin) and then
//! multiplied by sqrt(N_k), like librosa's `cqt(scale=True)`.

use rayon::prelude::*;
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

pub struct CqtKernel {
    pub fmin: f64,
    pub bins_per_octave: usize,
    pub n_bins: usize,
    pub sr: u32,
    fft_len: usize,
    /// Per bin: (first fft bin, weights).
    kernels: Vec<(usize, Vec<Complex32>)>,
}

impl CqtKernel {
    pub fn new(sr: u32, fmin: f64, n_bins: usize, bins_per_octave: usize) -> Self {
        let q = 1.0 / (2f64.powf(1.0 / bins_per_octave as f64) - 1.0);
        let lengths: Vec<f64> =
            (0..n_bins).map(|k| q * sr as f64 / (fmin * 2f64.powf(k as f64 / bins_per_octave as f64))).collect();
        let fft_len = (lengths[0].ceil() as usize).next_power_of_two();
        let planner_fft = RealFftPlanner::<f32>::new().plan_fft_forward(fft_len);
        let kernels: Vec<(usize, Vec<Complex32>)> = (0..n_bins)
            .into_par_iter()
            .map(|k| {
                let f = fmin * 2f64.powf(k as f64 / bins_per_octave as f64);
                let n = lengths[k].ceil() as usize;
                // Real and imaginary parts transformed separately with the real FFT,
                // then combined: K = FFT(re) + i*FFT(im).
                let mut re = vec![0.0f32; fft_len];
                let mut im = vec![0.0f32; fft_len];
                let start = (fft_len - n) / 2;
                let mut l1 = 0.0f64;
                let w: Vec<f64> = (0..n)
                    .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
                    .collect();
                for &v in &w {
                    l1 += v;
                }
                for i in 0..n {
                    let t = (i as f64 - n as f64 / 2.0) / sr as f64;
                    let ph = 2.0 * std::f64::consts::PI * f * t;
                    let a = w[i] / l1 * (n as f64).sqrt();
                    re[start + i] = (a * ph.cos()) as f32;
                    im[start + i] = (a * ph.sin()) as f32;
                }
                let mut sr_ = planner_fft.make_output_vec();
                let mut si_ = planner_fft.make_output_vec();
                planner_fft.process(&mut re, &mut sr_).unwrap();
                planner_fft.process(&mut im, &mut si_).unwrap();
                // Positive-frequency part of the complex kernel's spectrum.
                let spec: Vec<Complex32> =
                    sr_.iter().zip(&si_).map(|(a, b)| Complex32::new(a.re - b.im, a.im + b.re)).collect();
                let peak = spec.iter().map(|c| c.norm()).fold(0.0f32, f32::max);
                let thr = 0.0054 * peak;
                let first = spec.iter().position(|c| c.norm() > thr).unwrap_or(0);
                let last = spec.iter().rposition(|c| c.norm() > thr).unwrap_or(0);
                // store conjugate for the inner product, scaled by 1/fft_len
                let s = 1.0 / fft_len as f32;
                let weights = spec[first..=last].iter().map(|c| c.conj() * s).collect();
                (first, weights)
            })
            .collect();
        CqtKernel { fmin, bins_per_octave, n_bins, sr, fft_len, kernels }
    }

    /// Magnitude CQT, bin-major: out[k][t]. Frames centred at t*hop.
    pub fn magnitude(&self, x: &[f32], hop: usize) -> Vec<Vec<f32>> {
        let n_frames = 1 + x.len() / hop;
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(self.fft_len);
        let half = (self.fft_len / 2) as isize;
        let frames: Vec<Vec<f32>> = (0..n_frames)
            .into_par_iter()
            .map_init(
                || (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec()),
                |(inp, out, scratch), t| {
                    let start = (t * hop) as isize - half;
                    for (i, v) in inp.iter_mut().enumerate() {
                        let j = start + i as isize;
                        *v = if j >= 0 && (j as usize) < x.len() { x[j as usize] } else { 0.0 };
                    }
                    fft.process_with_scratch(inp, out, scratch).unwrap();
                    self.kernels
                        .iter()
                        .map(|(first, w)| {
                            let mut acc = Complex32::new(0.0, 0.0);
                            for (i, k) in w.iter().enumerate() {
                                acc += out[first + i] * k;
                            }
                            // The analytic kernel only sees positive frequencies: x2 for a real input.
                            2.0 * acc.norm()
                        })
                        .collect()
                },
            )
            .collect();
        transpose(&frames, self.n_bins)
    }

    pub fn freq(&self, k: f64) -> f64 {
        self.fmin * 2f64.powf(k / self.bins_per_octave as f64)
    }
}

pub fn transpose(frames: &[Vec<f32>], n_bins: usize) -> Vec<Vec<f32>> {
    let t = frames.len();
    (0..n_bins).into_par_iter().map(|k| (0..t).map(|i| frames[i][k]).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoid_peaks_in_right_bin() {
        let sr = 22050;
        let f = 440.0;
        let x: Vec<f32> = (0..sr * 2).map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin()).collect();
        // bins centred on semitones from A2 (110 Hz), 3 bins per semitone
        let k = CqtKernel::new(sr, 110.0, 36 * 3, 36);
        let c = k.magnitude(&x, 256);
        let mid = c[0].len() / 2;
        let (best, _) = c.iter().enumerate().map(|(i, b)| (i, b[mid])).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        assert_eq!(best, 72); // two octaves above 110 Hz
    }
}
