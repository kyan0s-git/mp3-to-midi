//! Core data model shared by every pipeline stage.

use serde::{Deserialize, Serialize};

/// Multichannel float audio, one `Vec` per channel.
#[derive(Clone, Debug, Default)]
pub struct Audio {
    pub channels: Vec<Vec<f32>>,
    pub sr: u32,
}

impl Audio {
    pub fn new(channels: Vec<Vec<f32>>, sr: u32) -> Self {
        let n = channels.iter().map(|c| c.len()).max().unwrap_or(0);
        let channels = channels
            .into_iter()
            .map(|mut c| {
                c.resize(n, 0.0);
                c
            })
            .collect();
        Audio { channels, sr }
    }

    pub fn from_mono(x: Vec<f32>, sr: u32) -> Self {
        Audio { channels: vec![x], sr }
    }

    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, |c| c.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn n_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn duration(&self) -> f64 {
        self.len() as f64 / self.sr.max(1) as f64
    }

    /// Average of all channels.
    pub fn mono(&self) -> Vec<f32> {
        match self.channels.len() {
            0 => vec![],
            1 => self.channels[0].clone(),
            k => {
                let mut out = vec![0.0f32; self.len()];
                for c in &self.channels {
                    for (o, v) in out.iter_mut().zip(c) {
                        *o += *v;
                    }
                }
                let s = 1.0 / k as f32;
                out.iter_mut().for_each(|v| *v *= s);
                out
            }
        }
    }

    /// (L-R)/2; zero for mono input.
    pub fn side(&self) -> Vec<f32> {
        if self.channels.len() < 2 {
            return vec![0.0; self.len()];
        }
        self.channels[0].iter().zip(&self.channels[1]).map(|(l, r)| 0.5 * (l - r)).collect()
    }

    pub fn rms(&self) -> f64 {
        let n: usize = self.channels.iter().map(|c| c.len()).sum();
        if n == 0 {
            return 0.0;
        }
        let s: f64 = self.channels.iter().flat_map(|c| c.iter()).map(|&v| (v as f64) * (v as f64)).sum();
        (s / n as f64 + 1e-24).sqrt()
    }

    pub fn rms_db(&self) -> f64 {
        20.0 * self.rms().max(1e-9).log10()
    }

    /// Sum of several stems (channel counts and lengths may differ).
    pub fn sum(items: &[&Audio]) -> Option<Audio> {
        let first = items.first()?;
        let n = items.iter().map(|a| a.len()).max().unwrap_or(0);
        let ch = items.iter().map(|a| a.n_channels()).max().unwrap_or(1);
        let mut acc = vec![vec![0.0f32; n]; ch];
        for a in items {
            for (c, out) in acc.iter_mut().enumerate() {
                let src = &a.channels[c.min(a.n_channels() - 1)];
                for (o, v) in out.iter_mut().zip(src) {
                    *o += *v;
                }
            }
        }
        Some(Audio { channels: acc, sr: first.sr })
    }
}

/// A note event. `pitch` is a MIDI key number in 12-TET; `detune_cents` is the
/// offset of the intended scale degree from that key (always 0 in 12-TET mode).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Note {
    pub pitch: i32,
    pub onset: f64,
    pub offset: f64,
    pub velocity: u8,
    pub confidence: f32,
    /// Measured intonation: deviation of the performed pitch from the assigned
    /// scale degree, in cents (after reference-tuning correction).
    #[serde(default)]
    pub cents: f32,
    /// Scale-degree offset from the 12-TET key (non-12-TET tunings only).
    #[serde(default)]
    pub detune_cents: f32,
    /// Expressive pitch curve: (time s, cents relative to pitch+detune).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bend: Option<Vec<(f64, f32)>>,
    #[serde(default)]
    pub sources: Vec<String>,
}

impl Note {
    pub fn new(pitch: i32, onset: f64, offset: f64, velocity: u8, confidence: f32, source: &str) -> Self {
        Note {
            pitch,
            onset,
            offset,
            velocity,
            confidence,
            cents: 0.0,
            detune_cents: 0.0,
            bend: None,
            sources: vec![source.to_string()],
        }
    }

    pub fn duration(&self) -> f64 {
        self.offset - self.onset
    }

    pub fn overlap(&self, other: &Note) -> f64 {
        (self.offset.min(other.offset) - self.onset.max(other.onset)).max(0.0)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    LeadVocal,
    Harmony,
    BackingVocal,
    Melody,
    Bass,
    Drums,
    Piano,
    Guitar,
    Other,
}

impl Role {
    /// General MIDI program (0-based) used for playback.
    pub fn program(self) -> u8 {
        match self {
            Role::LeadVocal => 53,
            Role::Harmony | Role::BackingVocal => 52,
            Role::Melody => 73,
            Role::Bass => 33,
            Role::Piano => 0,
            Role::Guitar => 27,
            Role::Other => 48,
            Role::Drums => 0,
        }
    }

    /// Parts whose loudness keeps changing during a held note (voices, bowed
    /// or blown instruments) get a CC11 expression curve.
    pub fn sustained(self) -> bool {
        matches!(self, Role::LeadVocal | Role::Harmony | Role::BackingVocal | Role::Melody)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Role::LeadVocal => "lead_vocal",
            Role::Harmony => "harmony",
            Role::BackingVocal => "backing_vocal",
            Role::Melody => "melody",
            Role::Bass => "bass",
            Role::Drums => "drums",
            Role::Piano => "piano",
            Role::Guitar => "guitar",
            Role::Other => "other",
        }
    }
}

/// A dynamic marking or hairpin placed in a part (also written to the MIDI file
/// as a text event).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DynamicMark {
    pub time: f64,
    /// "pp", "mf", "cresc.", "dim.", "sfz" ...
    pub text: String,
    /// Loudness relative to the part's reference, in dB.
    pub level_db: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub name: String,
    pub role: Role,
    pub notes: Vec<Note>,
    pub program: u8,
    pub is_drum: bool,
    /// CC11 expression points (time s, value 0-127).
    #[serde(default)]
    pub expression: Vec<(f64, u8)>,
    #[serde(default)]
    pub dynamics: Vec<DynamicMark>,
    #[serde(default)]
    pub meta: serde_json::Value,
}

impl Part {
    pub fn new(name: &str, role: Role, notes: Vec<Note>) -> Self {
        Part {
            name: name.to_string(),
            role,
            notes,
            program: role.program(),
            is_drum: role == Role::Drums,
            expression: vec![],
            dynamics: vec![],
            meta: serde_json::Value::Null,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Section {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Transcription {
    pub parts: Vec<Part>,
    pub duration: f64,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub beats_per_bar: u32,
    pub tempo_bpm: f64,
    pub key: Option<String>,
    pub sections: Vec<Section>,
    /// Name of the tuning system the notes are expressed in.
    pub tuning: String,
    pub report: serde_json::Value,
}

impl Transcription {
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.name == name)
    }
}

pub fn hz_to_midi(hz: f64) -> f64 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

pub fn midi_to_hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

pub fn db(x: f64) -> f64 {
    20.0 * x.max(1e-12).log10()
}
