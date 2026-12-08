//! `mp3-to-midi` command line.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use m2m_core::pipeline::{self, component_status, Event, Instrument, Options, Preset};
use m2m_core::TuningSystem;

#[derive(Parser)]
#[command(name = "mp3-to-midi", version, about = "Transcribe a song (any audio file) into a multi-track MIDI file")]
struct Cli {
    /// Audio file (mp3, wav, flac, ogg, m4a, ...)
    input: Option<PathBuf>,
    /// Output directory (default: <input name>_midi next to the input)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// fast (built-in DSP only), balanced (Demucs, Basic Pitch, piano model, Beat This!) or max
    #[arg(short, long, default_value = "balanced")]
    preset: String,
    /// 12tet (default: piano-playable, no pitch bend), 12tet-expressive, <N>edo, scala:<file.scl>
    #[arg(long, default_value = "12tet")]
    tuning: String,
    /// Force the reference pitch (A4 in Hz) instead of estimating it from the recording
    #[arg(long)]
    a4: Option<f64>,
    /// Retune the MIDI channels to the recording's reference so it plays in tune with it
    #[arg(long)]
    match_recording_pitch: bool,
    /// Allow notes outside the 88 piano keys
    #[arg(long)]
    no_piano_range: bool,
    /// Skip CC11 expression curves
    #[arg(long)]
    no_expression: bool,
    /// Instrument hint for solo recordings: auto, piano, guitar, voice
    #[arg(long, default_value = "auto")]
    instrument: String,
    /// Maximum number of harmony voices to extract
    #[arg(long, default_value_t = 3)]
    harmony_voices: usize,
    /// Only use components whose licenses allow commercial use
    #[arg(long)]
    commercial_safe: bool,
    /// Also write the separated stems as WAV
    #[arg(long)]
    stems: bool,
    /// Override a stage's component, e.g. --use separation=dsp --use poly=salience
    #[arg(long = "use", value_name = "STAGE=NAME")]
    uses: Vec<String>,
    /// Treat INPUT as a directory of pre-separated stems (vocals.wav, bass.wav, ...)
    #[arg(long)]
    stems_dir: bool,
    /// List components, their availability and licenses
    #[arg(long)]
    list_components: bool,
    /// Machine-readable progress (JSON lines) on stderr
    #[arg(long)]
    json_progress: bool,
    #[arg(short, long)]
    quiet: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.list_components {
        let w = m2m_core::ml::Worker::discover();
        match &w {
            Some(w) => println!("python worker: {}", w.python.display()),
            None => println!("python worker: not found (neural components unavailable)"),
        }
        for c in component_status(w.as_ref()) {
            println!(
                "  {:<11} {:<12} {:<4} {:<42} {}",
                c["stage"].as_str().unwrap_or(""),
                c["name"].as_str().unwrap_or(""),
                if c["available"].as_bool().unwrap_or(false) { "yes" } else { "no" },
                c["license"].as_str().unwrap_or(""),
                c["description"].as_str().unwrap_or("")
            );
        }
        return Ok(());
    }
    let Some(input) = cli.input.clone() else {
        anyhow::bail!("no input file (see --help)");
    };
    let mut overrides = BTreeMap::new();
    for u in &cli.uses {
        let (k, v) = u.split_once('=').ok_or_else(|| anyhow::anyhow!("--use expects STAGE=NAME, got '{u}'"))?;
        overrides.insert(k.to_string(), v.to_string());
    }
    let opt = Options {
        preset: Preset::parse(&cli.preset)?,
        tuning: TuningSystem::parse(&cli.tuning)?,
        a4_hz: cli.a4,
        match_recording_pitch: cli.match_recording_pitch,
        piano_range: !cli.no_piano_range,
        max_harmony_voices: cli.harmony_voices,
        commercial_safe: cli.commercial_safe,
        instrument: match cli.instrument.as_str() {
            "piano" => Instrument::Piano,
            "guitar" => Instrument::Guitar,
            "voice" | "vocals" => Instrument::Voice,
            _ => Instrument::Auto,
        },
        save_stems: cli.stems,
        expression: !cli.no_expression,
        overrides,
    };
    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = input.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "song".into());
        input.with_file_name(format!("{stem}_midi"))
    });
    let quiet = cli.quiet;
    let json = cli.json_progress;
    let progress: pipeline::Progress = Arc::new(move |e: Event| {
        if json {
            eprintln!("{}", serde_json::to_string(&e).unwrap_or_default());
            return;
        }
        if quiet {
            return;
        }
        match e {
            Event::Stage { name, index, total } => eprintln!("[{index}/{total}] {name}"),
            Event::Log { level, message } => {
                if level == "warn" {
                    eprintln!("    ! {message}");
                } else {
                    eprintln!("    {message}");
                }
            }
            Event::Done { seconds } => eprintln!("done in {seconds:.1} s"),
        }
        let _ = std::io::stderr().flush();
    });
    let result = if cli.stems_dir {
        pipeline::transcribe_stems_dir(&input, &out, opt, progress)?
    } else {
        pipeline::transcribe(&input, Some(&out), opt, progress)?
    };
    let tr = &result.transcription;
    if !quiet {
        println!("{}", out.join("song.mid").display());
        println!(
            "key {} | {:.1} BPM {}/4 | A4 = {:.1} Hz | {}",
            tr.key.as_deref().unwrap_or("?"),
            tr.tempo_bpm,
            tr.beats_per_bar,
            result.reference.a4_hz,
            tr.tuning
        );
        for p in &tr.parts {
            let dyn_: Vec<String> = p.dynamics.iter().filter(|d| !d.text.contains('.') && d.text != "sfz").map(|d| d.text.clone()).collect();
            let mut dd = dyn_.clone();
            dd.dedup();
            println!("  {:<34} {:>5} notes  {}", p.name, p.notes.len(), dd.iter().take(6).cloned().collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}
