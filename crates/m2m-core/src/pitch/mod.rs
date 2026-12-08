//! Monophonic pitch tracking and segmentation into notes.

pub mod melody;
pub mod pyin;
pub mod segment;

use serde::{Deserialize, Serialize};

use crate::types::hz_to_midi;

/// Typical f0 ranges per role, in Hz.
pub fn range(role: &str) -> (f64, f64) {
    match role {
        "voice" => (65.0, 1100.0),
        "bass" => (30.0, 400.0),
        _ => (50.0, 2000.0),
    }
}

/// A frame-wise f0 curve. `f0` is NaN where unvoiced.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct F0Curve {
    pub times: Vec<f64>,
    pub f0: Vec<f64>,
    pub voiced_prob: Vec<f32>,
    /// Frame RMS (linear) of the analysed signal.
    pub rms: Vec<f32>,
}

impl F0Curve {
    pub fn hop(&self) -> f64 {
        if self.times.len() > 1 {
            self.times[1] - self.times[0]
        } else {
            0.01
        }
    }
    pub fn midi(&self) -> Vec<f64> {
        self.f0.iter().map(|&f| if f.is_finite() && f > 0.0 { hz_to_midi(f) } else { f64::NAN }).collect()
    }
}

/// Frame RMS like librosa.feature.rms(center=True, pad_mode="constant").
pub fn frame_rms(y: &[f32], frame_length: usize, hop: usize, n_frames: usize) -> Vec<f32> {
    let mut cs = vec![0.0f64; y.len() + 1];
    for (i, v) in y.iter().enumerate() {
        cs[i + 1] = cs[i] + (*v as f64) * (*v as f64);
    }
    let half = frame_length / 2;
    (0..n_frames)
        .map(|t| {
            let c = t * hop;
            let lo = c.saturating_sub(half).min(y.len());
            let hi = (c + half).min(y.len());
            (((cs[hi] - cs[lo]) / frame_length as f64).sqrt()) as f32
        })
        .collect()
}
