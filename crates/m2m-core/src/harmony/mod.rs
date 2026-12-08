//! Backing vocals -> harmony voices, labelled by their interval to the lead.

pub mod classify;
pub mod voices;

pub use classify::{analyze_voice, interval_label, lead_doubling_ratio, scale_steps, section_summary, VoiceAnalysis};
pub use voices::{assign_voices, assign_voices_to_lead, split_lead_doubles, sync_to_lead};
