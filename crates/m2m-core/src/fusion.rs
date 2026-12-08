//! Combining note lists: consensus between models, de-duplication, bleed removal.

use std::collections::HashMap;

use crate::types::{Note, Part};

/// Greedy one-to-one matching by pitch and onset proximity -> index pairs.
pub fn match_notes(a: &[Note], b: &[Note], onset_tol: f64) -> Vec<(usize, usize)> {
    let mut by_pitch: HashMap<i32, Vec<usize>> = HashMap::new();
    for (j, n) in b.iter().enumerate() {
        by_pitch.entry(n.pitch).or_default().push(j);
    }
    let mut order: Vec<usize> = (0..a.len()).collect();
    order.sort_by(|&x, &y| a[x].onset.partial_cmp(&a[y].onset).unwrap());
    let mut used = vec![false; b.len()];
    let mut pairs = vec![];
    for i in order {
        let n = &a[i];
        let mut best: Option<usize> = None;
        let mut best_d = onset_tol;
        for &j in by_pitch.get(&n.pitch).map(|v| v.as_slice()).unwrap_or(&[]) {
            let d = (b[j].onset - n.onset).abs();
            if !used[j] && d <= best_d {
                best = Some(j);
                best_d = d;
            }
        }
        if let Some(j) = best {
            used[j] = true;
            pairs.push((i, j));
        }
    }
    pairs
}

/// Merge same-pitch notes that really overlap (by more than 30 ms) or, with a
/// positive `gap`, sit within `gap` seconds of each other. Notes that merely
/// touch are repeated notes - a re-sung syllable, a re-struck key - and stay
/// separate.
pub fn merge_duplicates(notes: Vec<Note>, gap: f64) -> Vec<Note> {
    const MIN_OVERLAP: f64 = 0.03;
    let mut sorted = notes;
    sorted.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(a.pitch.cmp(&b.pitch)));
    let mut out: Vec<Note> = vec![];
    let mut last: HashMap<i32, usize> = HashMap::new();
    for n in sorted {
        if let Some(&k) = last.get(&n.pitch) {
            let prev = &mut out[k];
            let reach = if gap > 0.0 { prev.offset + gap } else { prev.offset - MIN_OVERLAP };
            if n.onset < reach {
                prev.offset = prev.offset.max(n.offset);
                prev.velocity = prev.velocity.max(n.velocity);
                prev.confidence = prev.confidence.max(n.confidence);
                for s in n.sources {
                    if !prev.sources.contains(&s) {
                        prev.sources.push(s);
                    }
                }
                continue;
            }
        }
        last.insert(n.pitch, out.len());
        out.push(n);
    }
    out
}

/// Fuse several transcriptions of the same stem: a note survives when at least
/// `min_votes` lists contain it (same pitch, onset within `onset_tol`) or one
/// list reports it with confidence >= `keep_confidence`.
pub fn consensus(lists: &[Vec<Note>], min_votes: usize, keep_confidence: f32, onset_tol: f64) -> Vec<Note> {
    let lists: Vec<&Vec<Note>> = lists.iter().filter(|l| !l.is_empty()).collect();
    match lists.len() {
        0 => return vec![],
        1 => return lists[0].clone(),
        _ => {}
    }
    let mut pool: Vec<(usize, &Note)> = lists.iter().enumerate().flat_map(|(k, l)| l.iter().map(move |n| (k, n))).collect();
    pool.sort_by(|a, b| a.1.onset.partial_cmp(&b.1.onset).unwrap());
    let mut taken = vec![false; pool.len()];
    let mut fused = vec![];
    for i in 0..pool.len() {
        if taken[i] {
            continue;
        }
        let (k, n) = pool[i];
        taken[i] = true;
        let mut group = vec![n];
        let mut seen = vec![k];
        for j in i + 1..pool.len() {
            let (k2, m) = pool[j];
            if m.onset - n.onset > onset_tol {
                break;
            }
            if !taken[j] && !seen.contains(&k2) && m.pitch == n.pitch {
                group.push(m);
                seen.push(k2);
                taken[j] = true;
            }
        }
        let votes = group.len();
        if votes < min_votes && group.iter().map(|x| x.confidence).fold(0.0, f32::max) < keep_confidence {
            continue;
        }
        let med = |f: &dyn Fn(&Note) -> f64| {
            let v: Vec<f64> = group.iter().map(|x| f(x)).collect();
            crate::dsp::util::median_f64(&v)
        };
        let mut note = n.clone();
        note.onset = med(&|x| x.onset);
        note.offset = med(&|x| x.offset);
        note.velocity = (group.iter().map(|x| x.velocity as f64).sum::<f64>() / votes as f64) as u8;
        let mc = group.iter().map(|x| x.confidence).sum::<f32>() / votes as f32;
        note.confidence = (mc * (0.7 + 0.3 * votes as f32 / lists.len() as f32)).min(1.0);
        note.bend = group.iter().find_map(|x| x.bend.clone());
        note.sources = group.iter().flat_map(|x| x.sources.iter().cloned()).collect();
        note.sources.sort();
        note.sources.dedup();
        fused.push(note);
    }
    fused
}

/// Keep notes in [lo, hi]; octave-fold near misses (octave errors).
pub fn fit_range(notes: Vec<Note>, lo: i32, hi: i32) -> Vec<Note> {
    notes
        .into_iter()
        .filter_map(|mut n| {
            while n.pitch < lo && n.pitch + 12 <= hi {
                n.pitch += 12;
            }
            while n.pitch > hi && n.pitch - 12 >= lo {
                n.pitch -= 12;
            }
            (lo..=hi).contains(&n.pitch).then_some(n)
        })
        .collect()
}

/// Drop a note from a part when another part has the same note clearly louder
/// (separation bleed). Returns the number of notes removed.
pub fn remove_cross_stem_bleed(parts: &mut [Part], idx: &[usize], onset_tol: f64, ratio: f64) -> usize {
    let mut removed = 0;
    for &a in idx {
        for &b in idx {
            if a == b || parts[a].notes.is_empty() || parts[b].notes.is_empty() {
                continue;
            }
            let pairs = match_notes(&parts[a].notes, &parts[b].notes, onset_tol);
            let drop: Vec<usize> = pairs
                .into_iter()
                .filter(|&(i, j)| parts[b].notes[j].velocity as f64 >= ratio * parts[a].notes[i].velocity as f64)
                .map(|(i, _)| i)
                .collect();
            if !drop.is_empty() {
                removed += drop.len();
                let keep: Vec<Note> = parts[a].notes.iter().enumerate().filter(|(i, _)| !drop.contains(i)).map(|(_, n)| n.clone()).collect();
                parts[a].notes = keep;
            }
        }
    }
    removed
}
