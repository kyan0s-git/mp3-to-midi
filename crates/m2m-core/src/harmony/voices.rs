//! Group backing-vocal notes into monophonic harmony voices.

use std::collections::BTreeMap;

use super::classify::scale_steps;
use crate::hungarian;
use crate::key::Key;
use crate::types::Note;

/// (harmony notes, doubles): a double sits on the lead's pitch while the lead sings it.
pub fn split_lead_doubles(backing: Vec<Note>, lead: &[Note], min_overlap: f64) -> (Vec<Note>, Vec<Note>) {
    let mut harmony = vec![];
    let mut doubles = vec![];
    for n in backing {
        let shared: f64 = lead.iter().filter(|l| l.pitch == n.pitch).map(|l| n.overlap(l)).sum();
        if n.duration() > 0.0 && shared / n.duration() >= min_overlap {
            doubles.push(n);
        } else {
            harmony.push(n);
        }
    }
    (harmony, doubles)
}

/// Voice-leading assignment: notes starting together form a slice; each slice
/// is matched to the existing voices by the Hungarian algorithm on pitch
/// distance. Returns voices ordered from highest to lowest.
pub fn assign_voices(notes: &[Note], max_voices: usize) -> Vec<Vec<Note>> {
    let (slice_tol, new_cost, overlap_tol) = (0.06, 6.0, 0.03);
    let mut ordered: Vec<Note> = notes.to_vec();
    ordered.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(b.pitch.cmp(&a.pitch)));
    let mut voices: Vec<Vec<Note>> = vec![];
    let mut i = 0;
    while i < ordered.len() {
        let mut j = i + 1;
        while j < ordered.len() && ordered[j].onset - ordered[i].onset <= slice_tol {
            j += 1;
        }
        let mut chunk: Vec<Note> = ordered[i..j].to_vec();
        chunk.sort_by(|a, b| b.pitch.cmp(&a.pitch));
        i = j;
        let n_new = chunk.len().min(max_voices.saturating_sub(voices.len()));
        let cols = voices.len() + n_new;
        if cols == 0 {
            continue;
        }
        let cost: Vec<Vec<f64>> = chunk
            .iter()
            .enumerate()
            .map(|(a, note)| {
                let mut row: Vec<f64> = voices
                    .iter()
                    .map(|v| {
                        let last = v.last().unwrap();
                        let busy = last.offset - overlap_tol > note.onset;
                        let gap = (note.onset - last.offset).max(0.0);
                        (note.pitch - last.pitch).abs() as f64 + gap.min(4.0) * 0.5 + if busy { 50.0 } else { 0.0 }
                    })
                    .collect();
                row.extend((0..n_new).map(|_| new_cost + a as f64 * 1e-3));
                row
            })
            .collect();
        let pairs = hungarian::assign(&cost);
        let before = voices.len();
        let mut created: BTreeMap<usize, Note> = BTreeMap::new();
        let mut assigned = vec![false; chunk.len()];
        for (a, c) in pairs {
            assigned[a] = true;
            if c < before {
                voices[c].push(chunk[a].clone());
            } else {
                created.insert(c, chunk[a].clone());
            }
        }
        for (_, n) in created {
            voices.push(vec![n]);
        }
        for (a, note) in chunk.iter().enumerate() {
            if !assigned[a] && !voices.is_empty() {
                let v = (0..voices.len()).min_by_key(|&v| (note.pitch - voices[v].last().unwrap().pitch).abs()).unwrap();
                voices[v].push(note.clone());
            }
        }
    }
    for v in voices.iter_mut() {
        v.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap());
    }
    let avg = |v: &Vec<Note>| {
        let w: f64 = v.iter().map(|n| n.duration() + 1e-3).sum();
        v.iter().map(|n| n.pitch as f64 * (n.duration() + 1e-3)).sum::<f64>() / w
    };
    voices.sort_by(|a, b| avg(b).partial_cmp(&avg(a)).unwrap());
    voices
}

/// Re-articulate a voice on the lead's onsets when it sings the lead's rhythm
/// (polyphonic analysis smears repeated same-pitch syllables into one note).
pub fn sync_to_lead(voice: Vec<Note>, lead: &[Note]) -> Vec<Note> {
    let (align_tol, min_aligned, min_piece) = (0.07, 0.5, 0.1);
    if voice.is_empty() || lead.is_empty() {
        return voice;
    }
    let mut lead_sorted: Vec<&Note> = lead.iter().collect();
    lead_sorted.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap());
    let aligned = voice
        .iter()
        .filter(|n| lead_sorted.iter().any(|l| (l.onset - n.onset).abs() <= align_tol))
        .count() as f64
        / voice.len() as f64;
    if aligned < min_aligned {
        return voice;
    }
    let mut out = vec![];
    for n in voice {
        let cuts: Vec<&&Note> = lead_sorted.iter().filter(|l| n.onset + min_piece < l.onset && l.onset < n.offset - min_piece).collect();
        let mut start = n.onset;
        for l in cuts {
            let prev_off = lead_sorted.iter().filter(|p| p.offset <= l.onset).map(|p| p.offset).fold(f64::MIN, f64::max);
            let prev_off = if prev_off == f64::MIN { l.onset } else { prev_off };
            let end = if start + min_piece <= prev_off && prev_off <= l.onset { prev_off } else { l.onset };
            let mut piece = n.clone();
            piece.onset = start;
            piece.offset = end;
            piece.bend = None;
            out.push(piece);
            start = l.onset;
        }
        let mut last = n.clone();
        last.onset = start;
        out.push(last);
    }
    out
}

fn lead_at<'a>(note: &Note, lead: &'a [Note]) -> Option<&'a Note> {
    let mut best: Option<&Note> = None;
    let mut best_ov = 0.0;
    for l in lead {
        if l.onset >= note.offset {
            break;
        }
        let ov = note.overlap(l);
        if ov > best_ov {
            best = Some(l);
            best_ov = ov;
        }
    }
    best.filter(|_| best_ov >= 0.3 * note.duration())
}

/// Group harmony notes by their scale-step interval to the lead (parallel
/// harmony lines); notes with no concurrent lead note fall back to
/// voice-leading assignment.
pub fn assign_voices_to_lead(notes: &[Note], lead: &[Note], key: Option<&Key>, max_voices: usize) -> Vec<Vec<Note>> {
    let min_share = 0.1;
    let mut lead_sorted = lead.to_vec();
    lead_sorted.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap());
    let rel: Vec<Option<i32>> = notes.iter().map(|n| lead_at(n, &lead_sorted).map(|l| scale_steps(n.pitch, l.pitch, key))).collect();
    let mut weights: BTreeMap<i32, f64> = BTreeMap::new();
    for (n, r) in notes.iter().zip(&rel) {
        if let Some(s) = r {
            *weights.entry(*s).or_default() += n.duration();
        }
    }
    let total: f64 = weights.values().sum();
    if total == 0.0 {
        return assign_voices(notes, max_voices);
    }
    let mut ranked: Vec<(i32, f64)> = weights.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut centres: Vec<i32> = vec![];
    for (s, w) in ranked {
        if centres.len() >= max_voices || w < min_share * total {
            break;
        }
        if centres.iter().all(|c| (s - c).abs() > 1) {
            centres.push(s);
        }
    }
    centres.sort_by(|a, b| b.cmp(a));
    let mut lines: Vec<Vec<Note>> = vec![vec![]; centres.len()];
    let mut unplaced = vec![];
    let mut order: Vec<usize> = (0..notes.len()).collect();
    order.sort_by(|&a, &b| notes[a].onset.partial_cmp(&notes[b].onset).unwrap());
    for i in order {
        let n = &notes[i];
        let Some(s) = rel[i] else {
            unplaced.push(n.clone());
            continue;
        };
        let mut cand: Vec<usize> = (0..centres.len()).collect();
        cand.sort_by_key(|&c| ((s - centres[c]).abs(), c));
        let mut placed = false;
        for c in cand {
            if lines[c].last().is_none_or(|l| l.offset - 0.03 <= n.onset) {
                lines[c].push(n.clone());
                placed = true;
                break;
            }
        }
        if !placed {
            unplaced.push(n.clone());
        }
    }
    let extra = if unplaced.is_empty() { vec![] } else { assign_voices(&unplaced, max_voices.saturating_sub(centres.len()).max(1)) };
    lines.into_iter().filter(|v| !v.is_empty()).chain(extra).collect()
}
