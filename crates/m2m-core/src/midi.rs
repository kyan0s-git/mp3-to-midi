//! Standard MIDI File (type 1) export.
//!
//! * Conductor track: a tempo map that follows the detected beats (bars line
//!   up in a DAW even when the performance drifts), time and key signature,
//!   section markers, and optional fine-tuning to the recording's reference.
//! * One named track per part with a General MIDI program, dynamics as text
//!   events, CC11 expression, drums on channel 10.
//! * 12-TET (default): integer notes, no pitch bend at all.
//!   12-TET expressive: slides/vibrato as pitch bend (RPN 0 sets the range).
//!   Other tunings: each note gets a channel of its own (MPE-style rotation)
//!   with a pitch bend for its scale degree, so chords stay in tune.

use std::path::Path;

use anyhow::Result;
use midly::num::{u14, u15, u24, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, PitchBend, Smf, Timing, TrackEvent, TrackEventKind};

use crate::key::Key;
use crate::tuning::TuningSystem;
use crate::types::{Note, Part, Transcription};

pub const PPQ: u16 = 480;
const DRUM_CH: u8 = 9;
const BEND_RANGE: u8 = 2; // semitones

pub struct TempoMap {
    secs: Vec<f64>,
    ticks: Vec<f64>,
    last_spb: f64,
}

impl TempoMap {
    /// The first downbeat lands on a bar line; anything before it is a pickup.
    pub fn new(beats: &[f64], downbeats: &[f64], beats_per_bar: u32, fallback_bpm: f64) -> Self {
        let mut b: Vec<f64> = beats.to_vec();
        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
        b.dedup_by(|x, y| (*x - *y).abs() < 1e-4);
        if b.len() < 2 {
            let spb = 60.0 / fallback_bpm.max(1.0);
            b = vec![0.0, spb];
        }
        let tpb = PPQ as f64;
        let bar = beats_per_bar.max(1) as f64 * tpb;
        let pre_ticks = b[0] / (b[1] - b[0]) * tpb;
        let j = downbeats.first().map_or(0, |&d| crate::dsp::util::nearest_index(&b, d)) as f64;
        let m = ((j * tpb + pre_ticks - 1e-6) / bar).ceil();
        let first = m * bar - j * tpb;
        let mut secs = vec![];
        let mut ticks = vec![];
        if b[0] > 0.0 {
            secs.push(0.0);
            ticks.push(0.0);
        }
        for (i, &t) in b.iter().enumerate() {
            secs.push(t);
            ticks.push(first + i as f64 * tpb);
        }
        // a pickup shorter than the space before the first beat: keep ticks monotonic
        if ticks.len() > 1 && ticks[1] < ticks[0] {
            ticks[0] = 0.0;
        }
        let last_spb = b[b.len() - 1] - b[b.len() - 2];
        TempoMap { secs, ticks, last_spb }
    }

    pub fn to_ticks(&self, t: f64) -> u32 {
        let last = *self.secs.last().unwrap();
        let v = if t <= last {
            crate::dsp::util::interp(t, &self.secs, &self.ticks)
        } else {
            self.ticks.last().unwrap() + (t - last) / self.last_spb * PPQ as f64
        };
        v.round().max(0.0) as u32
    }

    /// (tick, microseconds per quarter)
    pub fn tempo_events(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = vec![];
        for i in 0..self.secs.len().saturating_sub(1) {
            let (s0, s1, k0, k1) = (self.secs[i], self.secs[i + 1], self.ticks[i], self.ticks[i + 1]);
            if k1 > k0 {
                let us = ((s1 - s0) / ((k1 - k0) / PPQ as f64) * 1e6).round() as u32;
                out.push((k0.round() as u32, us.clamp(1, 0xFF_FFFF)));
            }
        }
        out.push((self.ticks.last().unwrap().round() as u32, ((self.last_spb * 1e6).round() as u32).clamp(1, 0xFF_FFFF)));
        let mut dedup: Vec<(u32, u32)> = vec![];
        for e in out {
            if dedup.last().is_none_or(|l| l.1 != e.1) {
                dedup.push(e);
            }
        }
        dedup
    }
}

#[derive(Clone)]
pub struct ExportOptions {
    pub tuning: TuningSystem,
    /// Retune all channels (RPN 1) by this many cents so playback matches the recording.
    pub match_reference_cents: Option<f64>,
    pub write_expression: bool,
    pub write_dynamics_text: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions { tuning: TuningSystem::TwelveTet, match_reference_cents: None, write_expression: true, write_dynamics_text: true }
    }
}

/// (tick, order, event) — order puts note-offs before note-ons at the same tick.
type Timed<'a> = (u32, u8, TrackEventKind<'a>);

fn ch(c: u8) -> u4 {
    u4::new(c & 0x0F)
}
fn midi_msg(c: u8, m: MidiMessage) -> TrackEventKind<'static> {
    TrackEventKind::Midi { channel: ch(c), message: m }
}
fn cc(c: u8, ctrl: u8, v: u8) -> TrackEventKind<'static> {
    midi_msg(c, MidiMessage::Controller { controller: u7::new(ctrl & 0x7F), value: u7::new(v.min(127)) })
}
fn bend_ev(c: u8, cents: f32) -> TrackEventKind<'static> {
    let v = ((cents as f64) / (BEND_RANGE as f64 * 100.0) * 8192.0).round().clamp(-8192.0, 8191.0) as i16;
    midi_msg(c, MidiMessage::PitchBend { bend: PitchBend(u14::new((v + 8192) as u16)) })
}
fn rpn(c: u8, msb: u8, lsb: u8, data_msb: u8, data_lsb: u8) -> Vec<TrackEventKind<'static>> {
    vec![cc(c, 101, msb), cc(c, 100, lsb), cc(c, 6, data_msb), cc(c, 38, data_lsb), cc(c, 101, 127), cc(c, 100, 127)]
}
fn text(s: &str) -> TrackEventKind<'_> {
    TrackEventKind::Meta(MetaMessage::Text(s.as_bytes()))
}
fn track_name(s: &str) -> TrackEventKind<'_> {
    TrackEventKind::Meta(MetaMessage::TrackName(s.as_bytes()))
}
fn marker(s: &str) -> TrackEventKind<'_> {
    TrackEventKind::Meta(MetaMessage::Marker(s.as_bytes()))
}

fn finish(mut ev: Vec<Timed<'_>>) -> Vec<TrackEvent<'_>> {
    ev.sort_by_key(|e| (e.0, e.1));
    let mut now = 0u32;
    let mut out: Vec<TrackEvent> = ev
        .into_iter()
        .map(|(t, _, kind)| {
            let d = t - now;
            now = t;
            TrackEvent { delta: u28::new(d), kind }
        })
        .collect();
    out.push(TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::EndOfTrack) });
    out
}

/// MIDI cannot overlap the same key on one channel: end the earlier note first.
fn non_overlapping(notes: &[Note]) -> Vec<Note> {
    let mut v: Vec<Note> = notes.iter().filter(|n| (0..=127).contains(&n.pitch)).cloned().collect();
    v.sort_by(|a, b| a.onset.partial_cmp(&b.onset).unwrap().then(a.pitch.cmp(&b.pitch)));
    let mut last: std::collections::HashMap<i32, usize> = Default::default();
    for i in 0..v.len() {
        if let Some(&j) = last.get(&v[i].pitch) {
            if v[j].offset > v[i].onset {
                v[j].offset = (v[i].onset).max(v[j].onset + 1e-3);
            }
        }
        last.insert(v[i].pitch, i);
    }
    v
}

struct ChannelPool {
    busy_until: Vec<u32>,
    program: Vec<Option<u8>>,
}

impl ChannelPool {
    fn new() -> Self {
        ChannelPool { busy_until: vec![0; 16], program: vec![None; 16] }
    }
    fn pick(&mut self, on: u32, off: u32, program: u8) -> u8 {
        let free: Vec<u8> = (0..16u8).filter(|&c| c != DRUM_CH && self.busy_until[c as usize] <= on).collect();
        let c = free
            .iter()
            .copied()
            .find(|&c| self.program[c as usize] == Some(program))
            .or_else(|| free.first().copied())
            .unwrap_or_else(|| (0..16u8).filter(|&c| c != DRUM_CH).min_by_key(|&c| self.busy_until[c as usize]).unwrap());
        self.busy_until[c as usize] = off;
        c
    }
}

pub fn to_smf<'a>(tr: &'a Transcription, parts: &[&'a Part], opt: &ExportOptions) -> Smf<'a> {
    let tmap = TempoMap::new(&tr.beats, &tr.downbeats, tr.beats_per_bar, tr.tempo_bpm);
    let mut tracks: Vec<Vec<TrackEvent<'a>>> = vec![];

    // ---- conductor
    let mut cond: Vec<Timed<'a>> = vec![(0, 0, track_name("Conductor"))];
    for (tick, us) in tmap.tempo_events() {
        cond.push((tick, 1, TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us)))));
    }
    cond.push((0, 0, TrackEventKind::Meta(MetaMessage::TimeSignature(tr.beats_per_bar.clamp(1, 32) as u8, 2, 24, 8))));
    if let Some(k) = tr.key.as_deref().and_then(Key::parse) {
        let (acc, minor) = k.midi_signature();
        cond.push((0, 0, TrackEventKind::Meta(MetaMessage::KeySignature(acc, minor))));
    }
    for s in &tr.sections {
        cond.push((tmap.to_ticks(s.start), 2, marker(&s.name)));
    }
    let microtonal = !opt.tuning.is_12tet();
    let expressive = opt.tuning == TuningSystem::TwelveTetExpressive;
    // Channel setup for every melodic channel in the conductor (bend range, fine tuning).
    let needs_bend_range = microtonal || (expressive && parts.iter().any(|p| p.notes.iter().any(|n| n.bend.is_some())));
    for c in (0..16u8).filter(|&c| c != DRUM_CH) {
        if needs_bend_range {
            for e in rpn(c, 0, 0, BEND_RANGE, 0) {
                cond.push((0, 0, e));
            }
        }
        if let Some(cents) = opt.match_reference_cents {
            let v = (8192.0 + cents.clamp(-100.0, 100.0) / 100.0 * 8192.0).round().clamp(0.0, 16383.0) as u16;
            for e in rpn(c, 0, 1, (v >> 7) as u8, (v & 0x7F) as u8) {
                cond.push((0, 0, e));
            }
        }
    }
    tracks.push(finish(cond));

    // ---- parts
    let mut pool = ChannelPool::new();
    let mut next_fixed = (0u8..16).filter(|&c| c != DRUM_CH);
    for part in parts {
        let mut ev: Vec<Timed<'a>> = vec![(0, 0, track_name(&part.name))];
        let notes = non_overlapping(&part.notes);
        if part.is_drum {
            for n in &notes {
                let on = tmap.to_ticks(n.onset);
                let off = tmap.to_ticks(n.offset).max(on + 1);
                ev.push((on, 3, midi_msg(DRUM_CH, MidiMessage::NoteOn { key: u7::new(n.pitch as u8), vel: u7::new(n.velocity.clamp(1, 127)) })));
                ev.push((off, 1, midi_msg(DRUM_CH, MidiMessage::NoteOff { key: u7::new(n.pitch as u8), vel: u7::new(0) })));
            }
        } else if microtonal {
            // one channel per sounding note so each can carry its own bend
            let mut prog_sent: Vec<Option<u8>> = vec![None; 16];
            for n in &notes {
                let on = tmap.to_ticks(n.onset);
                let off = tmap.to_ticks(n.offset).max(on + 1);
                let c = pool.pick(on, off, part.program);
                if prog_sent[c as usize] != Some(part.program) || pool.program[c as usize] != Some(part.program) {
                    ev.push((on, 2, midi_msg(c, MidiMessage::ProgramChange { program: u7::new(part.program & 0x7F) })));
                    prog_sent[c as usize] = Some(part.program);
                    pool.program[c as usize] = Some(part.program);
                }
                ev.push((on, 2, bend_ev(c, n.detune_cents)));
                if let Some(b) = &n.bend {
                    for &(t, cents) in b {
                        let tick = tmap.to_ticks(t);
                        if tick > on && tick < off {
                            ev.push((tick, 4, bend_ev(c, n.detune_cents + cents)));
                        }
                    }
                }
                ev.push((on, 3, midi_msg(c, MidiMessage::NoteOn { key: u7::new(n.pitch as u8), vel: u7::new(n.velocity.clamp(1, 127)) })));
                ev.push((off, 1, midi_msg(c, MidiMessage::NoteOff { key: u7::new(n.pitch as u8), vel: u7::new(0) })));
            }
        } else {
            let c = next_fixed.next().unwrap_or(15);
            ev.push((0, 0, midi_msg(c, MidiMessage::ProgramChange { program: u7::new(part.program & 0x7F) })));
            let has_bend = expressive && notes.iter().any(|n| n.bend.is_some());
            for n in &notes {
                let on = tmap.to_ticks(n.onset);
                let off = tmap.to_ticks(n.offset).max(on + 1);
                if has_bend {
                    ev.push((on, 2, bend_ev(c, 0.0)));
                    if let Some(b) = &n.bend {
                        for &(t, cents) in b {
                            let tick = tmap.to_ticks(t);
                            if tick >= on && tick < off {
                                ev.push((tick, 4, bend_ev(c, cents)));
                            }
                        }
                    }
                }
                ev.push((on, 3, midi_msg(c, MidiMessage::NoteOn { key: u7::new(n.pitch as u8), vel: u7::new(n.velocity.clamp(1, 127)) })));
                ev.push((off, 1, midi_msg(c, MidiMessage::NoteOff { key: u7::new(n.pitch as u8), vel: u7::new(0) })));
            }
            if opt.write_expression {
                for &(t, v) in &part.expression {
                    ev.push((tmap.to_ticks(t), 2, cc(c, 11, v)));
                }
            }
        }
        if opt.write_dynamics_text {
            for d in &part.dynamics {
                ev.push((tmap.to_ticks(d.time), 2, text(&d.text)));
            }
        }
        tracks.push(finish(ev));
    }
    Smf { header: Header::new(Format::Parallel, Timing::Metrical(u15::new(PPQ))), tracks }
}

pub fn write(tr: &Transcription, parts: &[&Part], path: &Path, opt: &ExportOptions) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let smf = to_smf(tr, parts, opt);
    smf.save(path)?;
    Ok(())
}

pub fn to_bytes(tr: &Transcription, parts: &[&Part], opt: &ExportOptions) -> Result<Vec<u8>> {
    let mut buf = vec![];
    to_smf(tr, parts, opt).write_std(&mut buf)?;
    Ok(buf)
}

/// Read a MIDI file back as (track name, notes in seconds, pitch-bend count).
pub fn read_notes(bytes: &[u8]) -> Result<Vec<(String, Vec<Note>, usize)>> {
    let smf = Smf::parse(bytes)?;
    let ppq = match smf.header.timing {
        Timing::Metrical(t) => t.as_int() as f64,
        _ => 480.0,
    };
    let mut tempos: Vec<(u64, u32)> = vec![];
    for tr in &smf.tracks {
        let mut tick = 0u64;
        for e in tr {
            tick += e.delta.as_int() as u64;
            if let TrackEventKind::Meta(MetaMessage::Tempo(t)) = e.kind {
                tempos.push((tick, t.as_int()));
            }
        }
    }
    tempos.sort();
    if tempos.first().is_none_or(|t| t.0 != 0) {
        tempos.insert(0, (0, 500_000));
    }
    let to_sec = |t: u64| {
        let (mut sec, mut last, mut tempo) = (0.0, 0u64, tempos[0].1);
        for &(ct, us) in &tempos[1..] {
            if ct > t {
                break;
            }
            sec += (ct - last) as f64 * tempo as f64 / 1e6 / ppq;
            last = ct;
            tempo = us;
        }
        sec + (t - last) as f64 * tempo as f64 / 1e6 / ppq
    };
    let mut out = vec![];
    for tr in &smf.tracks {
        let mut tick = 0u64;
        let mut name = String::new();
        let mut active: std::collections::HashMap<(u8, u8), (u64, u8)> = Default::default();
        let mut notes = vec![];
        let mut bends = 0;
        for e in tr {
            tick += e.delta.as_int() as u64;
            match e.kind {
                TrackEventKind::Meta(MetaMessage::TrackName(n)) => name = String::from_utf8_lossy(n).into_owned(),
                TrackEventKind::Midi { channel, message } => match message {
                    MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                        active.insert((channel.as_int(), key.as_int()), (tick, vel.as_int()));
                    }
                    MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                        if let Some((s, v)) = active.remove(&(channel.as_int(), key.as_int())) {
                            notes.push(Note::new(key.as_int() as i32, to_sec(s), to_sec(tick), v, 1.0, "midi"));
                        }
                    }
                    MidiMessage::PitchBend { .. } => bends += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        out.push((name, notes, bends));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Role, Section};

    fn tr() -> Transcription {
        let beats: Vec<f64> = (0..16).map(|i| 0.3 + i as f64 * 0.5).collect();
        let mut lead = Part::new("Lead", Role::LeadVocal, vec![]);
        let mut n = Note::new(60, 0.3, 0.8, 90, 1.0, "t");
        n.bend = Some(vec![(0.4, 30.0), (0.5, -20.0)]);
        lead.notes.push(n);
        lead.notes.push(Note::new(64, 0.8, 1.3, 70, 1.0, "t"));
        Transcription {
            parts: vec![lead, Part::new("Drums", Role::Drums, vec![Note::new(36, 0.3, 0.35, 100, 1.0, "d")])],
            duration: 8.0,
            downbeats: vec![0.3, 2.3],
            beats,
            beats_per_bar: 4,
            tempo_bpm: 120.0,
            key: Some("C major".into()),
            sections: vec![Section { start: 0.3, end: 4.0, name: "verse".into() }],
            ..Default::default()
        }
    }

    #[test]
    fn roundtrip_times_and_no_bends_in_strict_mode() {
        let t = tr();
        let parts: Vec<&Part> = t.parts.iter().collect();
        let bytes = to_bytes(&t, &parts, &ExportOptions::default()).unwrap();
        let back = read_notes(&bytes).unwrap();
        let lead = back.iter().find(|x| x.0 == "Lead").unwrap();
        assert_eq!(lead.1.len(), 2);
        assert!((lead.1[0].onset - 0.3).abs() < 0.01 && (lead.1[1].offset - 1.3).abs() < 0.01);
        assert_eq!(lead.2, 0, "strict 12-TET must not write pitch bend");
        let ex = ExportOptions { tuning: TuningSystem::TwelveTetExpressive, ..Default::default() };
        let back = read_notes(&to_bytes(&t, &parts, &ex).unwrap()).unwrap();
        assert!(back.iter().find(|x| x.0 == "Lead").unwrap().2 > 0);
    }

    #[test]
    fn microtonal_chord_uses_separate_channels() {
        let mut t = tr();
        let mut a = Note::new(60, 0.3, 1.0, 80, 1.0, "t");
        a.detune_cents = 50.0;
        let b = Note::new(64, 0.3, 1.0, 80, 1.0, "t");
        t.parts = vec![Part::new("Oud", Role::Other, vec![a, b])];
        let parts: Vec<&Part> = t.parts.iter().collect();
        let smf = to_smf(&t, &parts, &ExportOptions { tuning: TuningSystem::Edo(24), ..Default::default() });
        let chans: std::collections::HashSet<u8> = smf.tracks[1]
            .iter()
            .filter_map(|e| match e.kind {
                TrackEventKind::Midi { channel, message: MidiMessage::NoteOn { .. } } => Some(channel.as_int()),
                _ => None,
            })
            .collect();
        assert_eq!(chans.len(), 2);
    }
}
