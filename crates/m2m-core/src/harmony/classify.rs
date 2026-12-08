//! Label harmony voices relative to the lead ("3rd above", "octave double", ...).
//! Intervals are measured in scale steps of the detected key, so a diatonic
//! third counts once whether it is 3 or 4 semitones.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::key::Key;
use crate::types::{Note, Section};

const ORDINALS: [&str; 7] = ["", "2nd", "3rd", "4th", "5th", "6th", "7th"];
const SEMI_TO_STEPS: [i32; 12] = [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6];

pub fn scale_steps(upper: i32, lower: i32, key: Option<&Key>) -> i32 {
    if let Some(k) = key {
        if let (Some(du), Some(dl)) = (k.degree(upper), k.degree(lower)) {
            let iu = du + 7 * (upper - k.tonic).div_euclid(12);
            let il = dl + 7 * (lower - k.tonic).div_euclid(12);
            return iu - il;
        }
    }
    let semis = upper - lower;
    let sign = if semis >= 0 { 1 } else { -1 };
    let a = semis.abs();
    sign * (7 * (a / 12) + SEMI_TO_STEPS[(a % 12) as usize])
}

pub fn interval_label(steps: i32) -> String {
    if steps == 0 {
        return "unison".into();
    }
    let dir = if steps > 0 { "above" } else { "below" };
    let (oct, rem) = (steps.abs() / 7, steps.abs() % 7);
    if rem == 0 {
        return if oct == 1 { format!("octave {dir}") } else { format!("{oct} octaves {dir}") };
    }
    let base = ORDINALS[rem as usize];
    if oct == 0 {
        format!("{base} {dir}")
    } else {
        format!("{base} {dir} (+{oct} oct)")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoiceAnalysis {
    pub label: String,
    /// "harmony" or "backing_vocal"
    pub role: String,
    pub steps: Option<i32>,
    pub consistency: f64,
    pub lead_overlap: f64,
    pub histogram: BTreeMap<String, f64>,
}

pub fn analyze_voice(voice: &[Note], lead: &[Note], key: Option<&Key>) -> VoiceAnalysis {
    let total = voice.iter().map(|n| n.duration()).sum::<f64>().max(1e-9);
    let mut weights: BTreeMap<i32, f64> = BTreeMap::new();
    for n in voice {
        for l in lead {
            let ov = n.overlap(l);
            if ov > 0.0 {
                *weights.entry(scale_steps(n.pitch, l.pitch, key)).or_default() += ov;
            }
        }
    }
    let overlapped: f64 = weights.values().sum();
    let lead_overlap = overlapped / total;
    let mut ranked: Vec<(i32, f64)> = weights.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.abs().cmp(&b.0.abs())));
    let histogram = ranked
        .iter()
        .map(|(s, w)| (interval_label(*s), ((w / overlapped.max(1e-9)) * 1000.0).round() / 1000.0))
        .collect();
    if lead_overlap < 0.3 || ranked.is_empty() {
        return VoiceAnalysis { label: "response / ad-lib".into(), role: "backing_vocal".into(), steps: None, consistency: 0.0, lead_overlap, histogram };
    }
    let (steps, w) = ranked[0];
    let consistency = w / overlapped;
    let mut label = if steps == 0 { "unison double".to_string() } else { interval_label(steps) };
    if consistency < 0.5 {
        label = format!("free harmony (mostly {label})");
    }
    let mean = |ns: &[Note]| ns.iter().map(|n| n.duration()).sum::<f64>() / ns.len().max(1) as f64;
    let mut role = "harmony".to_string();
    if mean(voice) > 1.8 * mean(lead) && voice.len() < lead.len() {
        label = format!("pad ({label})");
        role = "backing_vocal".into();
    }
    VoiceAnalysis { label, role, steps: Some(steps), consistency, lead_overlap, histogram }
}

/// Share of the lead's sung time doubled at unison.
pub fn lead_doubling_ratio(lead: &[Note], doubles: &[Note]) -> f64 {
    let total: f64 = lead.iter().map(|n| n.duration()).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let covered: f64 = lead
        .iter()
        .map(|l| l.duration().min(doubles.iter().filter(|d| d.pitch == l.pitch).map(|d| l.overlap(d)).sum()))
        .sum();
    covered / total
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectionHarmony {
    pub start: f64,
    pub end: f64,
    pub section: String,
    pub harmonies: Vec<String>,
}

pub fn section_summary(lead: &[Note], voices: &[Vec<Note>], key: Option<&Key>, sections: &[Section]) -> Vec<SectionHarmony> {
    let clip = |ns: &[Note], s: f64, e: f64| -> Vec<Note> { ns.iter().filter(|n| n.onset < e && n.offset > s).cloned().collect() };
    sections
        .iter()
        .map(|sec| {
            let ls = clip(lead, sec.start, sec.end);
            let harmonies = voices
                .iter()
                .filter_map(|v| {
                    let vs = clip(v, sec.start, sec.end);
                    (vs.len() >= 2 && !ls.is_empty()).then(|| analyze_voice(&vs, &ls, key).label)
                })
                .collect();
            SectionHarmony { start: (sec.start * 1000.0).round() / 1000.0, end: sec.end, section: sec.name.clone(), harmonies }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_and_labels() {
        let c = Key::parse("C major");
        assert_eq!(scale_steps(64, 60, c.as_ref()), 2); // E over C: 3rd
        assert_eq!(scale_steps(65, 62, c.as_ref()), 2); // F over D: minor 3rd still a 3rd
        assert_eq!(interval_label(2), "3rd above");
        assert_eq!(interval_label(-3), "4th below");
        assert_eq!(interval_label(7), "octave above");
        assert_eq!(interval_label(9), "3rd above (+1 oct)");
    }
}
