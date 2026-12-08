//! mp3-to-midi core: decode -> separate -> transcribe -> analyse -> MIDI.
//!
//! Everything except the neural models is implemented here in Rust. Neural
//! models (Demucs, RoFormer, CREPE, Basic Pitch, piano transcription, Beat
//! This!) run in an optional Python worker, see [`ml`].

pub mod audio;
pub mod beats;
pub mod drums;
pub mod dsp;
pub mod dynamics;
pub mod fusion;
pub mod harmony;
pub mod hungarian;
pub mod key;
pub mod midi;
pub mod ml;
pub mod pipeline;
pub mod pitch;
pub mod poly;
pub mod separation;
pub mod tuning;
pub mod types;

pub use pipeline::{transcribe, Event, Instrument, Options, Output, Preset, Progress};
pub use tuning::TuningSystem;
pub use types::{Audio, Note, Part, Role, Transcription};
