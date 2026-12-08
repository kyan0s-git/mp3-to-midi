//! Global key estimation (Krumhansl-Kessler profiles on chroma).

use serde::{Deserialize, Serialize};

use crate::audio::resample_mono;
use crate::dsp::cqt::CqtKernel;
use crate::dsp::hpss;
use crate::types::{Audio, Note};

pub const PITCH_NAMES: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const MAJOR: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
const MAJOR_SCALE: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR_SCALE: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Key {
    pub tonic: i32,
    pub minor: bool,
    pub confidence: f64,
}

impl Key {
    pub fn name(&self) -> String {
        format!("{} {}", PITCH_NAMES[self.tonic.rem_euclid(12) as usize], if self.minor { "minor" } else { "major" })
    }
    pub fn scale(&self) -> Vec<i32> {
        let s = if self.minor { MINOR_SCALE } else { MAJOR_SCALE };
        s.iter().map(|x| (self.tonic + x).rem_euclid(12)).collect()
    }
    /// Scale-degree index 0..6, or None if chromatic.
    pub fn degree(&self, pitch: i32) -> Option<i32> {
        self.scale().iter().position(|&pc| pc == pitch.rem_euclid(12)).map(|i| i as i32)
    }
    pub fn parse(name: &str) -> Option<Key> {
        let mut it = name.split_whitespace();
        let tonic = it.next()?;
        let mode = it.next().unwrap_or("major");
        let alias = match tonic {
            "C#" => "Db",
            "D#" => "Eb",
            "Gb" => "F#",
            "G#" => "Ab",
            "A#" => "Bb",
            t => t,
        };
        let t = PITCH_NAMES.iter().position(|&p| p == alias)? as i32;
        Some(Key { tonic: t, minor: mode.starts_with("min"), confidence: 0.0 })
    }
    /// MIDI key signature: (sharps(+)/flats(-), minor)
    pub fn midi_signature(&self) -> (i8, bool) {
        // major key accidentals by tonic pitch class (flat spellings for Db, Eb, Ab, Bb, F)
        const MAJ: [i8; 12] = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5];
        let rel_major = if self.minor { (self.tonic + 3).rem_euclid(12) } else { self.tonic.rem_euclid(12) };
        (MAJ[rel_major as usize], self.minor)
    }
}

fn corr(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let ma = a.iter().sum::<f64>() / 12.0;
    let mb = b.iter().sum::<f64>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma).powi(2);
        db += (b[i] - mb).powi(2);
    }
    num / (da * db).sqrt().max(1e-12)
}

pub fn best_key(chroma: &[f64; 12]) -> Key {
    let mut scores: Vec<(f64, i32, bool)> = vec![];
    for (minor, prof) in [(false, MAJOR), (true, MINOR)] {
        for t in 0..12 {
            let mut rolled = [0.0; 12];
            for i in 0..12 {
                rolled[(i + t) % 12] = prof[i];
            }
            scores.push((corr(chroma, &rolled), t as i32, minor));
        }
    }
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    Key { tonic: scores[0].1, minor: scores[0].2, confidence: (scores[0].0 - scores[1].0).max(0.0) }
}

/// Chroma of the harmonic part (CQT, 36 bins/octave from C1, 7 octaves),
/// shifted by the reference tuning.
pub fn chroma(audio: &Audio, tuning_cents: f64) -> [f64; 12] {
    let sr = 22050;
    let y = resample_mono(&audio.mono(), audio.sr, sr);
    let h = hpss::harmonic(&y, sr);
    let fmin = 32.703195662574829 * 2f64.powf(tuning_cents / 1200.0) * 2f64.powf(-1.0 / 36.0);
    let k = CqtKernel::new(sr, fmin, 36 * 7, 36);
    let c = k.magnitude(&h, 2048);
    let n = c.first().map_or(0, |r| r.len());
    let mut out = [0.0; 12];
    for t in 0..n {
        let mut frame = [0.0f64; 12];
        for (b, row) in c.iter().enumerate() {
            frame[(b / 3) % 12] += row[t] as f64;
        }
        let mx = frame.iter().copied().fold(0.0, f64::max);
        if mx > 0.0 {
            for i in 0..12 {
                out[i] += frame[i] / mx;
            }
        }
    }
    out
}

pub fn estimate(audio: &Audio, tuning_cents: f64) -> Key {
    let c = chroma(audio, tuning_cents);
    let s: f64 = c.iter().sum();
    let norm: [f64; 12] = std::array::from_fn(|i| c[i] / s.max(1e-12));
    best_key(&norm)
}

pub fn from_notes(notes: &[Note]) -> Option<Key> {
    if notes.is_empty() {
        return None;
    }
    let mut h = [0.0; 12];
    for n in notes {
        h[n.pitch.rem_euclid(12) as usize] += n.duration();
    }
    Some(best_key(&h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_and_parse() {
        assert_eq!(Key::parse("A minor").unwrap().midi_signature(), (0, true));
        assert_eq!(Key::parse("Eb major").unwrap().midi_signature(), (-3, false));
        assert_eq!(Key::parse("F# minor").unwrap().midi_signature(), (3, true));
        let mut h = [0.0; 12];
        for pc in [7, 9, 11, 0, 2, 4, 6] {
            h[pc] = 1.0;
        }
        h[7] = 3.0;
        assert_eq!(best_key(&h).name(), "G major");
    }
}
