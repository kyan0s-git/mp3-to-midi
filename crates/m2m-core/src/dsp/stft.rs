//! Short-time Fourier transform (Hann window, centred frames, zero padding).

use rayon::prelude::*;
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

pub fn hann(n: usize) -> Vec<f32> {
    // periodic Hann (matches scipy.signal.get_window('hann', n, fftbins=True))
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect()
}

/// Complex spectrogram stored frame-major: `frames[t][k]`, k in 0..=n_fft/2.
#[derive(Clone)]
pub struct Spectrogram {
    pub frames: Vec<Vec<Complex32>>,
    pub n_fft: usize,
    pub hop: usize,
    pub sr: u32,
}

impl Spectrogram {
    pub fn n_frames(&self) -> usize {
        self.frames.len()
    }
    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
    pub fn bin_hz(&self, k: usize) -> f32 {
        k as f32 * self.sr as f32 / self.n_fft as f32
    }
    /// Magnitudes, frame-major.
    pub fn magnitude(&self) -> Vec<Vec<f32>> {
        self.frames.par_iter().map(|f| f.iter().map(|c| c.norm()).collect()).collect()
    }
    pub fn times(&self) -> Vec<f64> {
        (0..self.n_frames()).map(|t| (t * self.hop) as f64 / self.sr as f64).collect()
    }
}

/// Centred STFT (frames centred at t*hop, zero-padded edges).
pub fn stft(x: &[f32], n_fft: usize, hop: usize, sr: u32) -> Spectrogram {
    let n_frames = 1 + x.len() / hop;
    let win = hann(n_fft);
    let half = (n_fft / 2) as isize;
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n_fft);
    let frames = (0..n_frames)
        .into_par_iter()
        .map_init(
            || (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec()),
            |(inp, out, scratch), t| {
                let start = (t * hop) as isize - half;
                for (i, v) in inp.iter_mut().enumerate() {
                    let j = start + i as isize;
                    *v = if j >= 0 && (j as usize) < x.len() { x[j as usize] * win[i] } else { 0.0 };
                }
                fft.process_with_scratch(inp, out, scratch).expect("fft");
                out.clone()
            },
        )
        .collect();
    Spectrogram { frames, n_fft, hop, sr }
}

/// Inverse of [`stft`] by weighted overlap-add; returns `length` samples.
pub fn istft(spec: &Spectrogram, length: usize) -> Vec<f32> {
    let n_fft = spec.n_fft;
    let hop = spec.hop;
    let win = hann(n_fft);
    let ifft = RealFftPlanner::<f32>::new().plan_fft_inverse(n_fft);
    let half = n_fft / 2;
    let total = length + n_fft;
    let mut out = vec![0.0f32; total];
    let mut norm = vec![0.0f32; total];
    let mut buf = ifft.make_input_vec();
    let mut res = ifft.make_output_vec();
    let mut scratch = ifft.make_scratch_vec();
    let scale = 1.0 / n_fft as f32;
    for (t, frame) in spec.frames.iter().enumerate() {
        buf.copy_from_slice(frame);
        // DC and Nyquist bins must be real for the inverse real FFT.
        buf[0].im = 0.0;
        let last = buf.len() - 1;
        buf[last].im = 0.0;
        ifft.process_with_scratch(&mut buf, &mut res, &mut scratch).expect("ifft");
        let start = t * hop; // index into `out`, which is offset by `half`
        for i in 0..n_fft {
            let p = start + i;
            if p < total {
                out[p] += res[i] * scale * win[i];
                norm[p] += win[i] * win[i];
            }
        }
    }
    (0..length)
        .map(|i| {
            let p = i + half;
            if norm[p] > 1e-8 {
                out[p] / norm[p]
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_roundtrip() {
        let x: Vec<f32> = (0..10000).map(|i| ((i as f32) * 0.013).sin() + 0.3 * ((i as f32) * 0.21).cos()).collect();
        let s = stft(&x, 1024, 256, 22050);
        let y = istft(&s, x.len());
        let err: f32 = x.iter().zip(&y).skip(600).take(8000).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err < 1e-3, "max err {err}");
    }
}
