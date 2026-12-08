//! End-to-end tuning checks on synthesized melodies with known pitches.

use std::path::PathBuf;
use std::sync::Arc;

use m2m_core::{audio, transcribe, Audio, Instrument, Options, Preset, TuningSystem};

/// A sung-like line: harmonic tone, +-12 cent vibrato, 0.45 s per note.
fn melody(pitches: &[f64], a4: f64) -> Audio {
    let sr = 44100u32;
    let mut y = vec![];
    for &p in pitches {
        let f = a4 * 2f64.powf((p - 69.0) / 12.0);
        let n = (0.45 * sr as f64) as usize;
        let mut phase = 0.0f64;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let inst = f * 2f64.powf(0.12 / 12.0 * (2.0 * std::f64::consts::PI * 5.5 * t).sin());
            phase += 2.0 * std::f64::consts::PI * inst / sr as f64;
            let env = (t / 0.03).min(1.0) * (-1.5 * t).exp();
            let v: f64 = [1.0, 0.5, 0.3, 0.2, 0.1].iter().enumerate().map(|(k, a)| a * ((k + 1) as f64 * phase).sin()).sum();
            y.push((0.3 * env * v) as f32);
        }
    }
    Audio::new(vec![y.clone(), y], sr)
}

fn run(a: &Audio, name: &str, tuning: &str) -> m2m_core::Output {
    let dir = std::env::temp_dir().join(format!("m2m-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wav: PathBuf = dir.join("in.wav");
    audio::write_wav(a, &wav).unwrap();
    let opt = Options { preset: Preset::Fast, instrument: Instrument::Voice, tuning: TuningSystem::parse(tuning).unwrap(), ..Default::default() };
    let out = transcribe(&wav, Some(&dir.join("out")), opt, Arc::new(|_| {})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    out
}

fn lead(out: &m2m_core::Output) -> Vec<(i32, f32)> {
    out.transcription.parts.iter().filter(|p| p.role == m2m_core::Role::LeadVocal).flat_map(|p| p.notes.iter().map(|n| (n.pitch, n.cents))).collect()
}

#[test]
fn band_tuned_to_432_lands_on_the_right_keys() {
    let seq: Vec<f64> = [60.0, 62.0, 64.0, 65.0, 67.0, 69.0, 71.0, 72.0, 71.0, 69.0, 67.0, 65.0, 64.0, 62.0, 60.0].repeat(2);
    let out = run(&melody(&seq, 432.0), "432", "12tet");
    assert!((out.reference.a4_hz - 432.0).abs() < 1.5, "A4 {}", out.reference.a4_hz);
    let got: Vec<i32> = lead(&out).iter().map(|x| x.0).collect();
    let want: Vec<i32> = seq.iter().map(|&p| p as i32).collect();
    assert_eq!(got, want);
    assert!(!out.transcription.report["tuning"]["intonation"]["microtonal"].as_bool().unwrap());
}

#[test]
fn quarter_tones_are_flagged_and_kept_only_when_asked() {
    // Rast-like line with E and B half-flat
    let seq: Vec<f64> = [60.0, 62.0, 63.5, 65.0, 67.0, 69.0, 70.5, 72.0, 70.5, 69.0, 67.0, 65.0, 63.5, 62.0, 60.0].repeat(2);
    let a = melody(&seq, 440.0);
    let strict = run(&a, "qt12", "12tet");
    assert!((strict.reference.a4_hz - 440.0).abs() < 1.5, "A4 {}", strict.reference.a4_hz);
    assert!(strict.transcription.report["tuning"]["intonation"]["microtonal"].as_bool().unwrap());
    assert!(strict.transcription.parts.iter().all(|p| p.notes.iter().all(|n| n.bend.is_none())));
    assert_eq!(lead(&strict).len(), seq.len());

    let edo = run(&a, "qt24", "24edo");
    let notes = lead(&edo);
    assert_eq!(notes.len(), seq.len());
    // in 24-EDO every note sits on its step
    assert!(notes.iter().all(|(_, c)| c.abs() < 15.0), "{notes:?}");
}
