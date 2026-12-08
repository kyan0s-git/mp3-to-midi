//! Audio decoding (Symphonia, with an ffmpeg fallback), resampling and WAV I/O.

use std::fs::File;
use std::path::Path;
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;

use crate::types::Audio;

pub const DEFAULT_SR: u32 = 44100;

/// Decode any supported file (mp3, flac, wav, ogg/vorbis, aac/m4a, ...) to
/// float samples, then resample to `sr` and up/down-mix to `channels`.
pub fn load(path: &Path, sr: u32, channels: usize) -> Result<Audio> {
    if !path.exists() {
        bail!("file not found: {}", path.display());
    }
    let decoded = match decode_symphonia(path) {
        Ok(a) if !a.is_empty() => a,
        first => match decode_ffmpeg(path) {
            Ok(a) => a,
            Err(e) => {
                let why = first.err().map(|e| e.to_string()).unwrap_or_else(|| "no samples".into());
                bail!("could not decode {}: {why}; ffmpeg fallback: {e}", path.display())
            }
        },
    };
    Ok(resample(&remix(decoded, channels), sr))
}

fn decode_symphonia(path: &Path) -> Result<Audio> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = Box::new(File::open(path)?);
    let mss = MediaSourceStream::new(file, Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| anyhow!("no audio track"))?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("no audio codec parameters"))?
        .clone();
    let track_id = track.id;
    let mut decoder =
        symphonia::default::get_codecs().make_audio_decoder(&params, &AudioDecoderOptions::default())?;

    let mut chans: Vec<Vec<f32>> = vec![];
    let mut sr = params.sample_rate.unwrap_or(0);
    let mut planar: Vec<Vec<f32>> = vec![];
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = buf.spec();
                sr = spec.rate();
                let n_ch = spec.channels().count().max(1);
                if chans.is_empty() {
                    chans = vec![Vec::new(); n_ch];
                }
                buf.copy_to_vecs_planar::<f32>(&mut planar);
                for (c, plane) in planar.iter().enumerate().take(chans.len()) {
                    chans[c].extend_from_slice(plane);
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    if sr == 0 {
        bail!("unknown sample rate");
    }
    Ok(Audio::new(chans, sr))
}

fn decode_ffmpeg(path: &Path) -> Result<Audio> {
    let sr = DEFAULT_SR;
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", &sr.to_string(), "-"])
        .output()
        .context("ffmpeg not available")?;
    if !out.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    let data: Vec<f32> =
        out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let l = data.iter().step_by(2).copied().collect();
    let r = data.iter().skip(1).step_by(2).copied().collect();
    Ok(Audio::new(vec![l, r], sr))
}

/// Up/down-mix to `channels` (1 or 2). Extra channels are averaged.
pub fn remix(a: Audio, channels: usize) -> Audio {
    match (a.n_channels(), channels) {
        (n, c) if n == c => a,
        (_, 1) => Audio::from_mono(a.mono(), a.sr),
        (1, 2) => {
            let c = a.channels[0].clone();
            Audio::new(vec![c.clone(), c], a.sr)
        }
        (_, 2) => Audio::new(vec![a.channels[0].clone(), a.channels[1].clone()], a.sr),
        _ => a,
    }
}

/// Band-limited resampling: windowed-sinc interpolation (Kaiser window,
/// 32 zero crossings per side), cut-off at 0.95 of the lower Nyquist.
pub fn resample(a: &Audio, sr: u32) -> Audio {
    if a.sr == sr || a.is_empty() {
        return Audio { channels: a.channels.clone(), sr };
    }
    let channels = a.channels.par_iter().map(|c| resample_channel(c, a.sr, sr)).collect();
    Audio { channels, sr }
}

pub fn resample_mono(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    resample_channel(x, from, to)
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..50 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

fn resample_channel(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    const ZC: usize = 32; // zero crossings per side
    const OVERSAMPLE: usize = 512; // table resolution per zero crossing
    let ratio = to as f64 / from as f64;
    let cutoff = 0.95 * ratio.min(1.0); // relative to input Nyquist
    let beta = 8.6;
    let i0b = bessel_i0(beta);
    // Precomputed kernel: h(t) for t in [0, ZC] (input-sample units scaled by cutoff).
    let table_len = ZC * OVERSAMPLE + 1;
    let table: Vec<f64> = (0..table_len)
        .map(|i| {
            let t = i as f64 / OVERSAMPLE as f64; // in zero-crossing units
            let sinc = if t == 0.0 { 1.0 } else { (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t) };
            let w = bessel_i0(beta * (1.0 - (t / ZC as f64).powi(2)).max(0.0).sqrt()) / i0b;
            sinc * w
        })
        .collect();
    let n_out = ((x.len() as f64) * ratio).round() as usize;
    let half = (ZC as f64 / cutoff).ceil() as i64; // input samples per side
    (0..n_out)
        .into_par_iter()
        .map(|j| {
            let t = j as f64 / ratio; // position in input samples
            let center = t.floor() as i64;
            let mut acc = 0.0f64;
            for k in (center - half + 1)..=(center + half) {
                if k < 0 || k as usize >= x.len() {
                    continue;
                }
                let d = ((t - k as f64) * cutoff).abs(); // zero-crossing units
                if d >= ZC as f64 {
                    continue;
                }
                let pos = d * OVERSAMPLE as f64;
                let i = pos as usize;
                let frac = pos - i as f64;
                let h = table[i] + (table[(i + 1).min(table_len - 1)] - table[i]) * frac;
                acc += x[k as usize] as f64 * h;
            }
            (acc * cutoff) as f32
        })
        .collect()
}

pub fn write_wav(a: &Audio, path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let spec = hound::WavSpec {
        channels: a.n_channels().max(1) as u16,
        sample_rate: a.sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for i in 0..a.len() {
        for c in &a.channels {
            w.write_sample(c[i])?;
        }
    }
    w.finalize()?;
    Ok(())
}

/// Read a WAV file (any PCM/float format) without resampling.
pub fn read_wav(path: &Path) -> Result<Audio> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels as usize;
    let data: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let mut chans = vec![Vec::with_capacity(data.len() / ch.max(1)); ch];
    for (i, v) in data.into_iter().enumerate() {
        chans[i % ch].push(v);
    }
    Ok(Audio::new(chans, spec.sample_rate))
}

/// Encode a 16-bit mono preview WAV in memory (used by the UI for waveform/playback).
pub fn wav_bytes_16(a: &Audio) -> Result<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let spec = hound::WavSpec {
            channels: a.n_channels().max(1) as u16,
            sample_rate: a.sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut cursor, spec)?;
        for i in 0..a.len() {
            for c in &a.channels {
                w.write_sample((c[i].clamp(-1.0, 1.0) * 32767.0) as i16)?;
            }
        }
        w.finalize()?;
    }
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_keeps_sine_frequency_and_level() {
        let sr = 44100;
        let x: Vec<f32> = (0..sr).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin()).collect();
        let y = resample_mono(&x, sr, 16000);
        assert_eq!(y.len(), 16000);
        let rms = (y[1000..15000].iter().map(|v| v * v).sum::<f32>() / 14000.0).sqrt();
        assert!((rms - 0.7071).abs() < 0.01, "rms {rms}");
        // zero crossings ~ 2*440 per second
        let zc = y[..16000].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((zc as i32 - 440).abs() <= 2, "zc {zc}");
    }
}
