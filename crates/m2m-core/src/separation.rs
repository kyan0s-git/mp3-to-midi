//! Model-free separation fallback (neural separators run in the Python worker).
//!
//! * drums  = percussive part of HPSS
//! * bass   = harmonic part below 250 Hz
//! * vocals = harmonic, centre-panned bins in the vocal band (stereo
//!   panning-index mask; no effect on mono input)
//! * other  = harmonic part minus bass and vocals

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::dsp::hpss::hpss_masks;
use crate::dsp::stft::{istft, stft, Spectrogram};
use crate::types::Audio;

const N_FFT: usize = 2048;
const HOP: usize = 512;

pub fn dsp_separate(audio: &Audio) -> BTreeMap<String, Audio> {
    let n = audio.len();
    let sr = audio.sr;
    let specs: Vec<Spectrogram> = audio.channels.par_iter().map(|c| stft(c, N_FFT, HOP, sr)).collect();
    let masks: Vec<_> = specs.par_iter().map(|s| hpss_masks(&s.magnitude(), 31, 1.0, 2.0)).collect();
    let n_bins = N_FFT / 2 + 1;
    let freqs: Vec<f32> = (0..n_bins).map(|k| k as f32 * sr as f32 / N_FFT as f32).collect();
    let n_frames = specs[0].n_frames();
    // centre-ness per (frame, bin) from the harmonic parts of L and R
    let centre: Vec<Vec<f32>> = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            (0..n_bins)
                .map(|k| {
                    let vocal_band = freqs[k] > 150.0 && freqs[k] < 7000.0;
                    if !vocal_band {
                        return 0.0;
                    }
                    if specs.len() < 2 {
                        return 1.0;
                    }
                    let l = specs[0].frames[t][k] * masks[0].harmonic[t][k];
                    let r = specs[1].frames[t][k] * masks[1].harmonic[t][k];
                    let sim = 2.0 * (l * r.conj()).norm() / (l.norm_sqr() + r.norm_sqr() + 1e-12);
                    sim.powi(4)
                })
                .collect()
        })
        .collect();
    let mut out: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    for (c, spec) in specs.iter().enumerate() {
        let m = &masks[c];
        let make = |f: &(dyn Fn(usize, usize) -> f32 + Sync)| -> Vec<f32> {
            let frames = (0..n_frames)
                .into_par_iter()
                .map(|t| (0..n_bins).map(|k| spec.frames[t][k] * f(t, k)).collect())
                .collect();
            istft(&Spectrogram { frames, ..spec.clone() }, n)
        };
        let bass_band = |k: usize| if freqs[k] < 250.0 { 1.0 } else { 0.0 };
        out.entry("drums".into()).or_default().push(make(&|t, k| m.percussive[t][k]));
        out.entry("bass".into()).or_default().push(make(&|t, k| m.harmonic[t][k] * bass_band(k)));
        out.entry("vocals".into()).or_default().push(make(&|t, k| m.harmonic[t][k] * centre[t][k] * (1.0 - bass_band(k))));
        out.entry("other".into())
            .or_default()
            .push(make(&|t, k| m.harmonic[t][k] * (1.0 - bass_band(k)) * (1.0 - centre[t][k])));
    }
    out.into_iter().map(|(k, v)| (k, Audio::new(v, sr))).collect()
}

/// Lead = centre of the vocal stem, backing = side content (panned harmonies).
pub fn split_mid_side(vocals: &Audio) -> (Audio, Audio) {
    (Audio::from_mono(vocals.mono(), vocals.sr), Audio::from_mono(vocals.side(), vocals.sr))
}
