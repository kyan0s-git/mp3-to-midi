//! Dynamics: note velocities from perceptual loudness, dynamic markings
//! (pp ... ff, cresc./dim., sfz accents) and CC11 expression curves.
//!
//! Velocity follows the usual synth convention that gain in dB is about
//! 40*log10(v/127): a note 12 dB softer than the part's loud reference plays
//! at half the velocity. The reference itself is placed from the part's
//! loudness relative to the whole song, so a part that stays soft throughout
//! keeps soft velocities instead of being normalised up to forte.

use serde::{Deserialize, Serialize};

use crate::dsp::loudness::Envelope;
use crate::dsp::util::{percentile, median};
use crate::types::{DynamicMark, Note, Role};

/// Velocity bands used for markings (Finale/Sibelius playback defaults).
pub const MARKS: [(&str, u8); 8] = [("ppp", 16), ("pp", 33), ("p", 49), ("mp", 64), ("mf", 80), ("f", 96), ("ff", 112), ("fff", 127)];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynamicsParams {
    /// dB of loudness change per halving/doubling of velocity (40*log10 law -> 12 dB).
    pub db_per_octave: f64,
    /// Velocity given to the part's loud reference level (95th percentile).
    pub ref_velocity: f64,
    /// How strongly a part's overall level vs. the song's loudest moment lowers its reference.
    pub global_weight: f64,
    pub min_velocity: u8,
}

impl Default for DynamicsParams {
    fn default() -> Self {
        DynamicsParams { db_per_octave: 12.0, ref_velocity: 100.0, global_weight: 0.5, min_velocity: 12 }
    }
}

pub fn mark_for(velocity: f64) -> &'static str {
    let mut best = MARKS[0];
    for m in MARKS {
        if (velocity - m.1 as f64).abs() < (velocity - best.1 as f64).abs() {
            best = m;
        }
    }
    best.0
}

/// Loudness of a note's attack: max of the envelope over the first 80 ms
/// (or the note, if shorter), minus the envelope just before the onset when
/// the note re-articulates on top of a sustained sound.
fn note_level(env: &Envelope, n: &Note) -> f32 {
    let end = n.onset + n.duration().clamp(0.03, 0.08);
    env.max_in(n.onset, end)
}

/// Recompute velocities for a part from its stem's loudness envelope.
///
/// `poly_share`: for polyphonic parts, each note's provisional velocity
/// (activation strength) splits the shared stem loudness between simultaneous notes.
pub fn assign_velocities(notes: &mut [Note], env: &Envelope, song_ref_db: f32, poly: bool, p: &DynamicsParams) {
    if notes.is_empty() {
        return;
    }
    let mut levels: Vec<f32> = notes
        .iter()
        .map(|n| {
            let mut l = note_level(env, n);
            if poly {
                // provisional velocity encodes relative salience (40..127): spread +-6 dB
                l += (n.velocity as f32 - 100.0) / 87.0 * 6.0;
            }
            l
        })
        .collect();
    // ignore silent / missing envelope values
    for l in levels.iter_mut() {
        if !l.is_finite() {
            *l = -70.0;
        }
    }
    let part_ref = percentile(&levels, 95.0);
    // The part's loud level vs. the song's: a part that never gets loud keeps a lower reference.
    let rel_song = (part_ref - song_ref_db).min(0.0) as f64;
    let ref_vel = (p.ref_velocity + p.global_weight * rel_song * 127.0 / (p.db_per_octave * 6.0)).clamp(45.0, 118.0);
    for (n, l) in notes.iter_mut().zip(&levels) {
        let rel = (*l - part_ref) as f64;
        let v = ref_vel * 2f64.powf(rel / p.db_per_octave);
        n.velocity = v.round().clamp(p.min_velocity as f64, 127.0) as u8;
    }
}

/// Dynamic markings from the velocity contour. The median velocity is taken
/// over ~one-bar windows every half bar; a new marking is written when the
/// level settles in a different band for two consecutive windows. Gradual
/// moves of two or more bands get a "cresc."/"dim." where the move starts, and
/// isolated accents >= 10 dB above their neighbours get "sfz".
pub fn markings(notes: &[Note], beat_len: f64) -> Vec<DynamicMark> {
    if notes.len() < 4 {
        return vec![];
    }
    let mut sorted: Vec<&Note> = notes.iter().collect();
    sorted.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap());
    let win = (4.0 * beat_len).clamp(1.0, 4.0);
    let vdb = |v: f64| 40.0 * (v.max(1.0) / 127.0).log10();
    let rank = |s: &str| MARKS.iter().position(|m| m.0 == s).unwrap_or(0) as i32;
    let end = sorted.last().map_or(0.0, |n| n.onset);
    // (window start, band, median velocity)
    let mut wins: Vec<(f64, &'static str, f64)> = vec![];
    let mut t = sorted[0].onset;
    while t <= end {
        let v: Vec<f32> = sorted.iter().filter(|n| n.onset >= t && n.onset < t + win).map(|n| n.velocity as f32).collect();
        if !v.is_empty() {
            let m = median(&v) as f64;
            wins.push((t, mark_for(m), m));
        }
        t += win / 2.0;
    }
    // pass 1: accepted band changes (window index, band rank), with hysteresis:
    // a one-band move must clear the band boundary by a margin and be confirmed
    // by the next window (or be the last window); bigger moves count at once
    let mut changes: Vec<(usize, usize)> = vec![];
    for k in 0..wins.len() {
        let (_, band, m) = wins[k];
        let r = rank(band) as usize;
        let Some(&(_, cur)) = changes.last() else {
            changes.push((k, r));
            continue;
        };
        if r == cur {
            continue;
        }
        let boundary = (MARKS[cur].1 as f64 + MARKS[r].1 as f64) / 2.0;
        let clear = (m - boundary).abs() >= 4.0;
        let dir = (r as i32 - cur as i32).signum();
        let confirmed = k + 1 == wins.len() || (rank(wins[k + 1].1) - cur as i32).signum() == dir;
        if (r as i32 - cur as i32).abs() >= 2 || (clear && confirmed) {
            changes.push((k, r));
        }
    }
    // pass 2: chains of same-direction changes close together are one gradual
    // move: "cresc."/"dim." where it starts, the target dynamic where it ends
    let mut out: Vec<DynamicMark> = vec![];
    let mark = |k: usize, text: &str| DynamicMark { time: wins[k].0, text: text.to_string(), level_db: vdb(wins[k].2) as f32 };
    let (k0, r0) = changes[0];
    out.push(mark(k0, MARKS[r0].0));
    let mut i = 1;
    while i < changes.len() {
        let dir = (changes[i].1 as i32 - changes[i - 1].1 as i32).signum();
        let mut j = i;
        while j + 1 < changes.len() && (changes[j + 1].1 as i32 - changes[j].1 as i32).signum() == dir && changes[j + 1].0 - changes[j].0 <= 3 {
            j += 1;
        }
        let from = changes[i - 1].1 as i32;
        let (kend, rend) = changes[j];
        let total = (rend as i32 - from).abs();
        // the motion starts where the level last stopped moving the other way
        let mut ks = changes[i].0;
        while ks > changes[i - 1].0 && (wins[ks].2 - wins[ks - 1].2) * dir as f64 > 0.5 {
            ks -= 1;
        }
        // a sudden change still smears over ~2 overlapping windows; a hairpin
        // needs the level to keep moving for longer than that
        if total >= 2 && kend - ks >= 3 {
            let prev = out.last().map_or(f64::MIN, |d| d.time);
            let mut h = mark(ks, if dir > 0 { "cresc." } else { "dim." });
            h.time = h.time.max(prev + 1e-3);
            out.push(h);
        }
        out.push(mark(kend, MARKS[rend].0));
        i = j + 1;
    }
    for (k, n) in sorted.iter().enumerate() {
        let lo = k.saturating_sub(4);
        let hi = (k + 5).min(sorted.len());
        let neigh: Vec<f32> = (lo..hi).filter(|&j| j != k).map(|j| sorted[j].velocity as f32).collect();
        if neigh.len() >= 4 && n.velocity >= 90 && vdb(n.velocity as f64) - vdb(median(&neigh) as f64) >= 10.0 {
            out.push(DynamicMark { time: n.onset, text: "sfz".into(), level_db: vdb(n.velocity as f64) as f32 });
        }
    }
    out.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
    out
}

/// CC11 expression for sustained monophonic parts: the loudness inside each
/// held note relative to its attack (110 = attack level, leaving ~2.5 dB of
/// headroom for swells), reset before each note-on.
pub fn expression_curve(notes: &[Note], env: &Envelope, role: Role) -> Vec<(f64, u8)> {
    if !role.sustained() {
        return vec![];
    }
    let base = 110.0;
    let mut out: Vec<(f64, u8)> = vec![];
    for n in notes {
        out.push((n.onset, base as u8));
        if n.duration() < 0.4 {
            continue;
        }
        let attack = note_level(env, n) as f64;
        let mut last = base as u8;
        let mut t = n.onset + 0.1;
        while t < n.offset - 0.05 {
            let rel = env.at(t) as f64 - attack;
            let v = (base * 10f64.powf(rel / 40.0)).round().clamp(1.0, 127.0) as u8;
            if v.abs_diff(last) >= 3 {
                out.push((t, v));
                last = v;
            }
            t += 0.05;
        }
    }
    out
}

/// Song-level dynamics summary for the report/UI: loudness curve per bar-ish window.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Summary {
    pub integrated_lufs: f64,
    pub loudness_range_db: f64,
    /// (time, short-term loudness dB) every 0.5 s
    pub curve: Vec<(f64, f32)>,
}

pub fn summary(env: &Envelope, integrated: f64) -> Summary {
    let step = (0.5 / env.hop).round().max(1.0) as usize;
    let curve: Vec<(f64, f32)> = env.db.iter().enumerate().step_by(step).map(|(i, &v)| ((i as f64 * env.hop * 100.0).round() / 100.0, (v * 10.0).round() / 10.0)).collect();
    let gated: Vec<f32> = env.db.iter().copied().filter(|&v| v > (integrated as f32 - 20.0)).collect();
    let lra = if gated.is_empty() { 0.0 } else { (percentile(&gated, 95.0) - percentile(&gated, 10.0)) as f64 };
    Summary { integrated_lufs: (integrated * 10.0).round() / 10.0, loudness_range_db: (lra * 10.0).round() / 10.0, curve }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_follows_loudness() {
        // envelope: 0-2 s at -10 dB, 2-4 s at -22 dB
        let env = Envelope { hop: 0.01, db: (0..400).map(|i| if i < 200 { -10.0 } else { -22.0 }).collect() };
        let mut notes: Vec<Note> = (0..8).map(|i| Note::new(60, i as f64 * 0.5, i as f64 * 0.5 + 0.4, 80, 1.0, "t")).collect();
        assert_eq!(mark_for(80.0), "mf");
        assign_velocities(&mut notes, &env, -10.0, false, &DynamicsParams::default());
        assert_eq!(notes[0].velocity, 100);
        assert_eq!(notes[7].velocity, 50);
        let marks = markings(&notes, 0.5);
        assert!(marks.iter().any(|m| m.text == "f" || m.text == "ff"), "{marks:?}");
    }

    fn ramp(vels: &[u8], step: f64) -> Vec<Note> {
        vels.iter().enumerate().map(|(i, &v)| Note::new(60, i as f64 * step, i as f64 * step + step * 0.9, v, 1.0, "t")).collect()
    }

    fn texts(m: &[DynamicMark]) -> Vec<String> {
        m.iter().map(|d| d.text.clone()).collect()
    }

    #[test]
    fn steady_level_gets_one_marking() {
        let v: Vec<u8> = (0..40).map(|i| 78 + (i * 7 % 5) as u8).collect();
        assert_eq!(texts(&markings(&ramp(&v, 0.25), 0.5)), vec!["mf"]);
    }

    #[test]
    fn subito_change_is_marked_without_hairpin() {
        let mut v = vec![35u8; 24];
        v.extend(vec![100u8; 24]);
        let t = texts(&markings(&ramp(&v, 0.25), 0.5));
        assert_eq!(t.first().map(String::as_str), Some("pp"));
        assert!(t.iter().any(|x| x == "f"), "{t:?}");
        assert!(!t.iter().any(|x| x == "cresc."), "{t:?}");
    }

    #[test]
    fn gradual_crescendo_gets_hairpin() {
        let v: Vec<u8> = (0..64).map(|i| (30 + i * 75 / 63) as u8).collect();
        let t = texts(&markings(&ramp(&v, 0.25), 0.5));
        assert!(t.iter().any(|x| x == "cresc."), "{t:?}");
        assert!(t.last().is_some_and(|x| x == "f" || x == "ff"), "{t:?}");
    }
}
