//! Bridge to the Python ML worker (`python -m mp3_to_midi.worker`).
//!
//! Only neural models live in Python: Demucs / RoFormer separation, CREPE,
//! Basic Pitch, the high-resolution piano model and Beat This!. Audio goes
//! over as WAV files in a scratch directory; the worker answers with one JSON
//! object per line on stdout (`{"event":"log",...}` then `{"event":"result",...}`).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::audio::{read_wav, write_wav};
use crate::pitch::F0Curve;
use crate::types::{Audio, Note};

#[derive(Clone, Debug)]
pub struct Worker {
    pub python: PathBuf,
    pub pythonpath: Option<PathBuf>,
}

fn find_upwards(start: &Path, rel: &str) -> Option<PathBuf> {
    let mut dir = Some(start);
    while let Some(d) = dir {
        let p = d.join(rel);
        if p.exists() {
            return Some(p);
        }
        dir = d.parent();
    }
    None
}

impl Worker {
    /// Locate a Python interpreter that can run the worker:
    /// `$M2M_PYTHON`, a `.venv` next to the repo/executable, then `python3`.
    pub fn discover() -> Option<Worker> {
        static CACHE: OnceLock<Option<Worker>> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf()));
                let cwd = std::env::current_dir().ok();
                let roots: Vec<PathBuf> = [cwd, exe_dir].into_iter().flatten().collect();
                let pythonpath = std::env::var_os("M2M_PYTHONPATH").map(PathBuf::from).or_else(|| {
                    roots.iter().find_map(|r| find_upwards(r, "python/mp3_to_midi/worker.py")).map(|p| p.parent().unwrap().parent().unwrap().to_path_buf())
                });
                let mut candidates: Vec<PathBuf> = vec![];
                if let Some(p) = std::env::var_os("M2M_PYTHON") {
                    candidates.push(PathBuf::from(p));
                }
                for r in &roots {
                    if let Some(v) = find_upwards(r, ".venv/bin/python") {
                        candidates.push(v);
                    }
                }
                candidates.push(PathBuf::from("python3"));
                candidates.into_iter().find_map(|py| {
                    let w = Worker { python: py, pythonpath: pythonpath.clone() };
                    w.command(&["probe"]).output().ok().filter(|o| o.status.success()).map(|_| w)
                })
            })
            .clone()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(&self.python);
        c.arg("-m").arg("mp3_to_midi.worker").args(args);
        if let Some(pp) = &self.pythonpath {
            let joined = match std::env::var_os("PYTHONPATH") {
                Some(old) => {
                    let mut s = pp.clone().into_os_string();
                    s.push(":");
                    s.push(old);
                    s
                }
                None => pp.clone().into_os_string(),
            };
            c.env("PYTHONPATH", joined);
        }
        c.env("PYTHONUNBUFFERED", "1");
        c
    }

    /// Run a task; `log` receives the worker's progress lines.
    pub fn run(&self, task: &str, args: &[&str], log: &dyn Fn(&str)) -> Result<Value> {
        let mut all = vec![task];
        all.extend_from_slice(args);
        let mut child = self
            .command(&all)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("start {}", self.python.display()))?;
        let stderr = child.stderr.take().unwrap();
        let err_thread = std::thread::spawn(move || {
            let mut tail: Vec<String> = vec![];
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                tail.push(line);
                if tail.len() > 40 {
                    tail.remove(0);
                }
            }
            tail.join("\n")
        });
        let mut result: Option<Value> = None;
        for line in BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            match v.get("event").and_then(|e| e.as_str()) {
                Some("log") => log(v.get("message").and_then(|m| m.as_str()).unwrap_or("")),
                Some("result") => result = Some(v),
                Some("error") => bail!("{task}: {}", v.get("message").and_then(|m| m.as_str()).unwrap_or("worker error")),
                _ => {}
            }
        }
        let status = child.wait()?;
        let stderr_tail = err_thread.join().unwrap_or_default();
        match result {
            Some(r) if status.success() => Ok(r),
            _ => bail!("worker task '{task}' failed ({status}): {}", stderr_tail.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")),
        }
    }

    /// Which Python components are importable (and their weights' status).
    pub fn probe(&self) -> BTreeMap<String, bool> {
        let mut out = BTreeMap::new();
        if let Ok(v) = self.run("probe", &[], &|_| {}) {
            if let Some(m) = v.get("available").and_then(|a| a.as_object()) {
                for (k, b) in m {
                    out.insert(k.clone(), b.as_bool().unwrap_or(false));
                }
            }
        }
        out
    }
}

pub struct Scratch {
    pub dir: PathBuf,
    owned: bool,
}

impl Scratch {
    pub fn new(base: Option<&Path>) -> Result<Scratch> {
        let (dir, owned) = match base {
            Some(b) => (b.to_path_buf(), false),
            None => {
                let d = std::env::temp_dir().join(format!("m2m-{}-{}", std::process::id(), rand_suffix()));
                (d, true)
            }
        };
        std::fs::create_dir_all(&dir)?;
        Ok(Scratch { dir, owned })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

fn rand_suffix() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) ^ 0x9E37_79B9
}

/// Neural source separation. `model`: htdemucs | htdemucs_6s | roformer.
pub fn separate(w: &Worker, audio: &Audio, model: &str, scratch: &Path, log: &dyn Fn(&str)) -> Result<BTreeMap<String, Audio>> {
    let dir = scratch.join(format!("sep-{model}"));
    std::fs::create_dir_all(&dir)?;
    let input = dir.join("mix.wav");
    write_wav(audio, &input)?;
    let r = w.run("separate", &["--input", input.to_str().unwrap(), "--output", dir.to_str().unwrap(), "--model", model], log)?;
    let stems = r.get("stems").and_then(|s| s.as_object()).ok_or_else(|| anyhow!("no stems in worker result"))?;
    let mut out = BTreeMap::new();
    for (name, path) in stems {
        let p = PathBuf::from(path.as_str().unwrap_or_default());
        let a = read_wav(&p)?;
        out.insert(name.clone(), crate::audio::resample(&a, audio.sr));
    }
    Ok(out)
}

/// Lead / backing vocal split with a karaoke model: (lead, backing).
pub fn karaoke(w: &Worker, vocals: &Audio, scratch: &Path, log: &dyn Fn(&str)) -> Result<(Audio, Audio)> {
    let mut stems = separate(w, vocals, "karaoke", scratch, log)?;
    let lead = stems.remove("lead").ok_or_else(|| anyhow!("karaoke: no lead stem"))?;
    let backing = stems.remove("backing").ok_or_else(|| anyhow!("karaoke: no backing stem"))?;
    Ok((lead, backing))
}

pub fn crepe(w: &Worker, audio: &Audio, fmin: f64, fmax: f64, scratch: &Path, log: &dyn Fn(&str)) -> Result<F0Curve> {
    let input = scratch.join("crepe-in.wav");
    write_wav(&Audio::from_mono(crate::audio::resample_mono(&audio.mono(), audio.sr, 16000), 16000), &input)?;
    let r = w.run("crepe", &["--input", input.to_str().unwrap(), "--fmin", &fmin.to_string(), "--fmax", &fmax.to_string()], log)?;
    let arr = |k: &str| -> Vec<f64> { r.get(k).and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()).unwrap_or_default() };
    let times = arr("times");
    let f0 = arr("f0");
    let prob: Vec<f32> = arr("periodicity").into_iter().map(|v| v as f32).collect();
    let y = crate::audio::resample_mono(&audio.mono(), audio.sr, 16000);
    let rms = crate::pitch::frame_rms(&y, 1024, 160, times.len());
    Ok(F0Curve { times, f0, voiced_prob: prob, rms })
}

fn notes_from(v: &Value, source: &str) -> Vec<Note> {
    v.get("notes")
        .and_then(|n| n.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|n| {
                    let pitch = n.get("pitch")?.as_i64()? as i32;
                    let onset = n.get("onset")?.as_f64()?;
                    let offset = n.get("offset")?.as_f64()?;
                    let vel = n.get("velocity").and_then(|x| x.as_f64()).unwrap_or(80.0);
                    let conf = n.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.8) as f32;
                    let mut note = Note::new(pitch, onset, offset, vel.clamp(1.0, 127.0) as u8, conf, source);
                    note.cents = n.get("cents").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                    note.bend = n.get("bend").and_then(|b| b.as_array()).map(|b| {
                        b.iter().filter_map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()? as f32))).collect()
                    });
                    Some(note)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Polyphonic note transcription: model = basic-pitch | piano.
pub fn transcribe_notes(w: &Worker, audio: &Audio, model: &str, fmin_midi: i32, fmax_midi: i32, scratch: &Path, log: &dyn Fn(&str)) -> Result<Vec<Note>> {
    let input = scratch.join(format!("{model}-in.wav"));
    write_wav(&Audio::from_mono(audio.mono(), audio.sr), &input)?;
    let r = w.run(model, &["--input", input.to_str().unwrap(), "--fmin", &fmin_midi.to_string(), "--fmax", &fmax_midi.to_string()], log)?;
    Ok(notes_from(&r, model))
}

pub fn beat_this(w: &Worker, audio: &Audio, scratch: &Path, log: &dyn Fn(&str)) -> Result<(Vec<f64>, Vec<f64>)> {
    let input = scratch.join("beats-in.wav");
    write_wav(&Audio::from_mono(crate::audio::resample_mono(&audio.mono(), audio.sr, 22050), 22050), &input)?;
    let r = w.run("beats", &["--input", input.to_str().unwrap()], log)?;
    let arr = |k: &str| -> Vec<f64> { r.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default() };
    let (b, d) = (arr("beats"), arr("downbeats"));
    if b.len() < 2 {
        bail!("beat model returned {} beats", b.len());
    }
    Ok((b, d))
}
