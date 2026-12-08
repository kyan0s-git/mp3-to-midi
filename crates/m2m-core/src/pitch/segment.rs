//! Monophonic f0 curve -> notes.
//!
//! 1. Smooth the pitch curve (~120 ms) so vibrato does not trigger note changes.
//! 2. Hysteresis: inside a voiced run, a new note starts only when the smoothed
//!    pitch stays > `switch_semitones` away for `switch_time`; the boundary is
//!    then moved back to where the raw pitch actually crosses over.
//! 3. Split repeated same-pitch notes at energy dips and detected onsets.
//! 4. Note pitch = median of the stable middle of the segment after removing
//!    the recording's reference-tuning offset, rounded to the nearest semitone
//!    (with a key-aware tie-break when the singer sits between two keys).
//! 5. The deviation from that semitone is kept as measured intonation (`cents`)
//!    and, optionally, as a pitch-bend curve.

use super::F0Curve;
use crate::dsp::util::{median_f64, nan_moving_average};
use crate::types::Note;

#[derive(Clone)]
pub struct SegmentParams {
    pub min_note: f64,
    pub switch_semitones: f64,
    pub switch_time: f64,
    pub smooth_time: f64,
    pub merge_gap: f64,
    pub energy_split_db: f64,
    pub silence_db: f64,
    pub tail_db: f64,
    /// Reference tuning of the recording in cents relative to A=440.
    pub tuning_cents: f64,
    pub key_pitch_classes: Option<Vec<i32>>,
    pub onsets: Vec<f64>,
    pub with_bend: bool,
}

impl Default for SegmentParams {
    fn default() -> Self {
        SegmentParams {
            min_note: 0.06,
            switch_semitones: 0.7,
            switch_time: 0.05,
            smooth_time: 0.12,
            merge_gap: 0.04,
            energy_split_db: 6.0,
            silence_db: -50.0,
            tail_db: 4.0,
            tuning_cents: 0.0,
            key_pitch_classes: None,
            onsets: vec![],
            with_bend: true,
        }
    }
}

fn voiced_runs(mask: &[bool]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut i = 0;
    while i < mask.len() {
        if mask[i] {
            let s = i;
            while i < mask.len() && mask[i] {
                i += 1;
            }
            out.push((s, i));
        } else {
            i += 1;
        }
    }
    out
}

/// Frames inside a voiced run where a new note starts on the same pitch: a dip
/// of `depth` dB on both sides, or a sharp re-attack (the level climbing
/// `depth - 1.5` dB within `fast` frames, about 0.1 s) after a decaying note.
fn energy_splits(rms_db: &[f64], lo: usize, hi: usize, depth: f64, win: usize, fast: usize, min_len: usize) -> Vec<usize> {
    let mut splits: Vec<usize> = vec![];
    if hi - lo < 2 * min_len {
        return splits;
    }
    let seg = &rms_db[lo..hi];
    for i in min_len..seg.len() - min_len {
        if seg[i] > seg[i - 1] || seg[i] > seg[i + 1] {
            continue;
        }
        let left = seg[i.saturating_sub(win)..i].iter().copied().fold(f64::MIN, f64::max);
        let right = seg[i + 1..(i + 1 + win).min(seg.len())].iter().copied().fold(f64::MIN, f64::max);
        let rise = seg[i + 1..(i + 1 + fast).min(seg.len())].iter().copied().fold(f64::MIN, f64::max) - seg[i];
        let dip = left - seg[i] >= depth && right - seg[i] >= depth;
        if (dip || rise >= depth - 1.5) && splits.last().is_none_or(|&l| lo + i - l >= min_len) {
            splits.push(lo + i);
        }
    }
    splits
}

pub fn f0_to_notes(curve: &F0Curve, p: &SegmentParams, source: &str) -> Vec<Note> {
    let hop = curve.hop();
    let n = curve.times.len();
    if n == 0 {
        return vec![];
    }
    // pitch relative to the recording's own tuning grid
    let off = p.tuning_cents / 100.0;
    let midi: Vec<f64> = curve.midi().into_iter().map(|m| m - off).collect();
    let rms_db: Vec<f64> = curve.rms.iter().map(|&r| 20.0 * (r.max(1e-6) as f64).log10()).collect();
    let voiced: Vec<bool> = (0..n).map(|i| midi[i].is_finite() && rms_db[i] > p.silence_db).collect();
    let smooth_w = ((p.smooth_time / hop).round() as usize).max(1);
    let masked: Vec<f64> = (0..n).map(|i| if voiced[i] { midi[i] } else { f64::NAN }).collect();
    let smooth = nan_moving_average(&masked, smooth_w);
    let switch_frames = ((p.switch_time / hop).round() as usize).max(1);
    let min_frames = ((p.min_note / hop).round() as usize).max(1);

    let mut segments: Vec<(usize, usize, bool)> = vec![];
    for (lo, hi) in voiced_runs(&voiced) {
        let mut bounds = vec![lo];
        let mut q = smooth[lo].round();
        let mut count = 0usize;
        for i in lo..hi {
            if (smooth[i] - q).abs() > p.switch_semitones {
                count += 1;
                if count >= switch_frames {
                    let mut start = i + 1 - count;
                    let new_q = median_f64(&smooth[start..=i]).round();
                    let from = (bounds[bounds.len() - 1] + 1).max(start.saturating_sub(smooth_w));
                    for j in from..=i {
                        if midi[j].is_finite() && (midi[j] - new_q).abs() < (midi[j] - q).abs() {
                            start = j;
                            break;
                        }
                    }
                    if start > bounds[bounds.len() - 1] {
                        bounds.push(start);
                    }
                    q = new_q;
                    count = 0;
                }
            } else {
                count = 0;
            }
        }
        bounds.push(hi);
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            let mut cuts = energy_splits(&rms_db, a, b, p.energy_split_db, ((0.1 / hop) as usize).max(2), ((0.1 / hop) as usize).max(1), min_frames);
            if !p.onsets.is_empty() {
                for &t in &p.onsets {
                    let k = curve.times.partition_point(|&v| v < t);
                    if a + min_frames <= k && k + min_frames <= b && cuts.iter().all(|&c| k.abs_diff(c) >= min_frames) {
                        cuts.push(k);
                    }
                }
                cuts.sort_unstable();
            }
            let mut pts = vec![a];
            pts.extend(cuts);
            pts.push(b);
            for (j, w2) in pts.windows(2).enumerate() {
                segments.push((w2[0], w2[1], j > 0));
            }
        }
    }

    // absorb too-short segments into a contiguous predecessor (glides)
    let mut merged: Vec<(usize, usize, bool)> = vec![];
    for (s, e, es) in segments {
        if e - s < min_frames {
            if let Some(last) = merged.last_mut() {
                if last.1 == s {
                    last.1 = e;
                    continue;
                }
            }
        }
        merged.push((s, e, es));
    }
    let segments: Vec<_> = merged.into_iter().filter(|(s, e, _)| e - s >= min_frames).collect();

    let voiced_db: Vec<f32> = (0..n).filter(|&i| voiced[i]).map(|i| rms_db[i] as f32).collect();
    let ref_db = if voiced_db.is_empty() { 0.0 } else { crate::dsp::util::percentile(&voiced_db, 95.0) as f64 };
    let mut notes: Vec<Note> = vec![];
    for (s, e, esplit) in segments {
        let len = e - s;
        let trim = len / 5;
        let core: Vec<f64> = if len - 2 * trim >= 1 { &midi[s + trim..e - trim] } else { &midi[s..e] }
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if core.is_empty() {
            continue;
        }
        let est = median_f64(&core);
        let mut pitch = est.round() as i32;
        if let Some(kpc) = &p.key_pitch_classes {
            if !kpc.contains(&pitch.rem_euclid(12)) && (est - pitch as f64).abs() > 0.3 {
                let alt = pitch + if est > pitch as f64 { 1 } else { -1 };
                if kpc.contains(&alt.rem_euclid(12)) {
                    pitch = alt;
                }
            }
        }
        let body_db = median_f64(&rms_db[s..e]);
        let (mut st, mut et) = (s, e);
        let max_lead = s + (0.06 / hop) as usize;
        while st < max_lead && et - st > min_frames && rms_db[st] < body_db - p.tail_db {
            st += 1;
        }
        while et - st > min_frames && rms_db[et - 1] < body_db - p.tail_db {
            et -= 1;
        }
        let onset = (curve.times[st] - hop / 2.0).max(0.0);
        let offset = curve.times[et - 1] + hop / 2.0;
        let seg_db = rms_db[s..e].iter().sum::<f64>() / len as f64;
        let velocity = (100.0 + 2.0 * (seg_db - ref_db)).clamp(20.0, 127.0) as u8;
        let conf = (curve.voiced_prob[s..e].iter().sum::<f32>() / len as f32).clamp(0.0, 1.0);
        let bend = if p.with_bend { Some(bend_curve(&curve.times[s..e], &midi[s..e], pitch)) } else { None };
        let cents = ((est - pitch as f64) * 100.0) as f32;

        if let Some(prev) = notes.last_mut() {
            if prev.pitch == pitch && !esplit && onset - prev.offset <= p.merge_gap {
                prev.offset = offset;
                if let (Some(pb), Some(b)) = (prev.bend.as_mut(), bend) {
                    pb.extend(b);
                }
                continue;
            }
        }
        let mut note = Note::new(pitch, onset, offset, velocity, conf, source);
        note.bend = bend;
        note.cents = cents;
        notes.push(note);
    }
    absorb_glides(notes)
}

/// A short fragment between two notes whose pitch lies between theirs is the
/// voice (or the analysis window) travelling from one note to the next, not a
/// note: give its time to the note it leads into.
fn absorb_glides(notes: Vec<Note>) -> Vec<Note> {
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    let mut i = 0;
    while i < notes.len() {
        let n = &notes[i];
        if i > 0 && i + 1 < notes.len() {
            let (prev, next) = (out.last().unwrap_or(&notes[i - 1]), &notes[i + 1]);
            let touching = n.onset - prev.offset < 0.03 && next.onset - n.offset < 0.03;
            let between = (prev.pitch < n.pitch && n.pitch < next.pitch) || (prev.pitch > n.pitch && n.pitch > next.pitch);
            if n.duration() < 0.13 && touching && between {
                let mut nx = next.clone();
                nx.onset = n.onset;
                out.push(nx);
                i += 2;
                continue;
            }
        }
        out.push(n.clone());
        i += 1;
    }
    out
}

fn bend_curve(times: &[f64], midi: &[f64], pitch: i32) -> Vec<(f64, f32)> {
    let mut out = vec![];
    let mut last: Option<f32> = None;
    for (&t, &m) in times.iter().zip(midi) {
        if !m.is_finite() {
            continue;
        }
        let c = ((m - pitch as f64) * 100.0).clamp(-1200.0, 1200.0) as f32;
        if last.is_none_or(|l| (c - l).abs() >= 4.0) {
            out.push((t, (c * 10.0).round() / 10.0));
            last = Some(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(midi: &[f64], hop: f64) -> F0Curve {
        F0Curve {
            times: (0..midi.len()).map(|i| i as f64 * hop).collect(),
            f0: midi.iter().map(|&m| if m.is_nan() { f64::NAN } else { crate::types::midi_to_hz(m) }).collect(),
            voiced_prob: vec![1.0; midi.len()],
            rms: vec![0.1; midi.len()],
        }
    }

    #[test]
    fn two_notes_with_vibrato_and_detuned_reference() {
        // 30 cents sharp band (A=447.7): notes sung at 60.3 and 62.3
        let mut m = vec![];
        for i in 0..50 {
            m.push(60.3 + 0.3 * (i as f64 * 0.6).sin());
        }
        for i in 0..50 {
            m.push(62.3 + 0.3 * (i as f64 * 0.6).sin());
        }
        let c = curve(&m, 0.01);
        let notes = f0_to_notes(&c, &SegmentParams { tuning_cents: 30.0, ..Default::default() }, "t");
        assert_eq!(notes.iter().map(|n| n.pitch).collect::<Vec<_>>(), vec![60, 62]);
        assert!(notes[0].cents.abs() < 10.0);
        assert!((notes[1].onset - 0.5).abs() < 0.04);
    }
}
