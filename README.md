# mp3-to-midi

Turns a recording into multi-track MIDI that you can play. Each part gets its own track:
- lead vocal
- each harmony voice, labelled by its interval to the lead
- a derived melody line
- bass
- drums
- piano, guitar and everything else

By default every note lands on one of the 88 piano keys, with no pitch bends and no microtones. Velocities and
dynamic markings (*pp* to *ff*, *cresc.*, *dim.*, *sfz*) follow the loudness you hear.

The transcription engine is written in Rust. Neural models (separation, pitch, piano, beat) run in a small Python
worker that the Rust binary calls. A local web app shows each stage as it runs, then a piano roll you can play
against the recording.

The design follows the research in [`research/`](research/README.md).

## Results

### Piano: MAESTRO v3 (6 recordings, 30 s each)

[`eval/bench.py`](eval/bench.py) scores against the aligned ground-truth MIDI:
- **Note F1:** onset within 50 ms and exact pitch.
- **Velocity r:** correlation of matched notes' velocities.
- **Dynamics r:** correlation of the dynamic level every 2 s, the contour a reader marks as *p* or *f*.
- **Band ±1:** share of 2-second windows whose marking is within one band of the truth's.

Every recording was also run pitch-shifted +35 and −45 cents, to test that an out-of-tune recording still lands
on the right keys.

| Preset | Detune | Note F1 | Velocity r | Dynamics r | Band ±1 | Pitch bends |
|---|---:|---:|---:|---:|---:|---:|
| balanced | 0 | **0.957** | **0.96** | **0.98** | 1.00 | 0 |
| balanced | +35 cents | 0.956 | 0.96 | 0.98 | 1.00 | 0 |
| balanced | −45 cents | 0.955 | 0.96 | 0.98 | 1.00 | 0 |
| fast (no models) | 0 | 0.306 | 0.50 | 0.65 | 0.92 | 0 |
| fast (no models) | +35 cents | 0.310 | 0.50 | 0.67 | 0.95 | 0 |

The reference pitch is measured from the recording: A4 is estimated at 449.6 Hz for +35 cents (true 448.9 Hz) and
429.3 Hz for −45 cents (true 428.7 Hz). The piano model then runs on audio retuned to A440, so detuning costs
nothing. Full tables: [`eval/results/`](eval/results).

### Stress set: real songs across genres

Thirteen Creative Commons and public-domain recordings from the Internet Archive, 40 s from each, chosen to
break things:
- a dense pop mix
- a rap vocal that must not turn into melody spam
- distorted metal guitars
- a jazz guitar trio
- deep house
- a symphony orchestra
- Bach's Goldberg Variations on solo piano
- a cappella voice
- chant
- oud in a maqam mode
- world music

There is no ground truth for these songs, so the check is what a player would notice. The audio is not committed;
[`eval/corpus.py`](eval/corpus.py) fetches them.

| Check (13 songs, balanced preset) | Result |
|---|---|
| Reported as 12-TET (no microtone warning) | 13 / 13 |
| Pitch bends written | 0 |
| Notes outside the 88 piano keys | 0 |
| Measured reference pitch | A4 = 433 to 447 Hz; the deep house track is tuned flat and still lands on the keys |
| Phantom parts from separation leakage | none after the residue gate (see below) |

This set found three bugs, all now fixed:
- **False microtone warnings.** Basic Pitch reports pitch in 33-cent bins with a timbre-dependent bias of one bin.
  Jazz, metal, deep house and orchestra were flagged as microtonal (quarter-tone share 0.5 to 0.8). Bends are now
  measured against the clip-wide median bin, and intonation is judged only from fine-pitch trackers.
- **Noise read as microtones.** A pitch tracker on a weak stem spreads evenly across −50 to +50 cents, which
  should not count as quarter tones. A track is flagged only when the time near ±50 cents clearly outweighs the
  time at 20 to 35 cents.
- **Phantom parts.** The symphony grew a "Lead Vocal", the jazz trio and the oud track grew vocal harmonies, and the a
  cappella track grew an "Other" part. A stem whose loud moments stay more than 16 dB (voice) or 22 dB
  (instruments) below the loudest stem is now treated as separation residue.

Known weak spots on this set:
- The rock song's tempo reads 200 BPM, likely double time.
- The key of the solo a cappella line is ambiguous (confidence near zero).

Full table: [`eval/results/stress-balanced.md`](eval/results/stress-balanced.md).

### Tuning checks (tests)

`cargo test` synthesizes melodies with known pitches, including vibrato:
- A band tuned to A = 432 Hz comes out on the right keys, and the A4 estimate is within 1.5 Hz.
- A maqam-style line with E and B half-flat is flagged as microtonal in 12-TET mode: 24% of its time sits on
  quarter tones. The output is snapped with no pitch bends. With `--tuning 24edo`, every note sits on its
  quarter-tone step.

## Install

| | Mac and Linux | Windows |
| --- | --- | --- |
| Install | `sh setup.sh` | `powershell -ExecutionPolicy Bypass -File setup.ps1` |
| Upgrade | `sh upgrade.sh` | `powershell -ExecutionPolicy Bypass -File upgrade.ps1` |

Run these in this folder. Setup builds the program, tests it, installs it for your user account with the neural models (2 to 6 GB) and then deletes the build files and downloaded packages. `--no-ai` (`-NoAI`) leaves the models out. Rust and Node are used if you have them; otherwise it downloads copies and deletes those too. Upgrading keeps the models unless they changed, and does nothing when there is nothing new; `--check` (`-Check`) only looks.

### By hand

Requirements: Rust 1.80+, Node 20+ (only to build the interface), and Python 3.10+ for the neural models.

```bash
# 1. the engine and the command line tool
cargo build --release                      # target/release/mp3-to-midi, target/release/mp3-to-midi-app

# 2. the interface (embedded into mp3-to-midi-app at build time)
(cd ui && npm install && npm run build) && cargo build --release -p m2m-app

# 3. neural models (optional, but they are what makes "balanced" and "max" good)
python -m venv .venv && . .venv/bin/activate
pip install -e ".[demucs,crepe,beat-this,piano]"
pip install --no-deps basic-pitch && pip install onnxruntime pretty_midi resampy   # Basic Pitch via ONNX
pip install audio-separator                 # only for --preset max (karaoke lead/backing split)
```

The binary finds the Python worker by itself. It tries `$M2M_PYTHON`, then a `.venv` next to the checkout, then
`python3`. Without Python, every stage falls back to its built-in DSP version. `ffmpeg` on the PATH is used as a
fallback decoder for formats the Rust decoder can't read.

## Use

### The app

```bash
target/release/mp3-to-midi-app            # http://127.0.0.1:7878  (--port to change)
```

Drop in a song, pick a quality preset and a tuning, and watch the stages run. The result page has:
- a piano roll you can play, against the recording, the MIDI or both
- a dynamics lane with the engraved markings of the selected part
- per-part downloads and a zip of everything
- reports on tuning, dynamics and analysis

Jobs are kept in `~/.local/share/mp3-to-midi/jobs` (set `M2M_DATA_DIR` to change it).

### The command line

```bash
mp3-to-midi song.mp3                         # -> song_midi/
mp3-to-midi song.mp3 -p max --stems          # best quality, also write the separated stems
mp3-to-midi recital.flac --instrument piano  # solo recordings
mp3-to-midi song.mp3 --tuning 12tet-expressive   # keep pitch bends for slides and vibrato
mp3-to-midi oud.mp3 --tuning 24edo           # keep quarter tones (MPE-style per-note channels)
mp3-to-midi song.mp3 --tuning scala:rast.scl # any Scala scale
mp3-to-midi song.mp3 --a4 432                # force the reference pitch
mp3-to-midi song.mp3 --match-recording-pitch # retune the MIDI channels to play along with the recording
mp3-to-midi --list-components                # what is installed, and each license
```

Output folder:

```
song.mid            all parts, Type-1 MIDI: tempo map, time and key signature, dynamics as text events
parts/*.mid         one file per part
report.json         components used, tuning and intonation, dynamics, harmony analysis, timings, warnings
transcription.json  every note with its measured cents, velocity and source
stems/*.wav         separated stems (with --stems)
```

### Presets

| Stage | `fast` | `balanced` (default) | `max` |
|---|---|---|---|
| separation | HPSS + panning masks | Demucs (4 stems) | Demucs (6 stems, adds piano and guitar) |
| lead/backing vocals | mid/side | mid/side | Mel-RoFormer karaoke model |
| lead pitch | pYIN | pYIN | CREPE |
| instruments | CQT harmonic salience | Basic Pitch | Basic Pitch |
| piano (solo or stem) | salience | piano model (Kong et al.) with velocities | same |
| beats | tempogram + DP | Beat This! | Beat This! |

Each stage falls back to the next option when a model is missing or fails, and `report.json` records what ran.
`--commercial-safe` skips components whose weights are licensed for research only.

## How tuning works

1. **Reference pitch.** Spectral peaks across the recording vote on where the semitone grid sits. This takes the
   strongest mode of the deviations rather than their average, so quarter tones or blue notes can't drag the
   grid off. Then the vocal and bass notes refine the estimate.
2. **Neural models run at A440.** If the recording is off by more than a few cents, the audio is resampled onto
   A440 before Basic Pitch or the piano model sees it, and note times are scaled back.
3. **Quantise.** Each note's pitch is the median of its stable middle. It is snapped to the nearest key, and the
   distance is kept as `cents` in `transcription.json`. Out-of-key notes that sit near a boundary lean towards the
   key of the song.
4. **Check.** The intonation report says how far the notes sat from their keys. If more than 20% of the
   time sits near quarter tones, the song is flagged as possibly microtonal and the report suggests `--tuning 24edo`.
5. **Export.** Strict 12-TET writes no pitch bends at all, and folds notes outside A0–C8 by octaves. Other tunings
   give each sounding note its own channel and a pitch bend (MPE style).

## How dynamics work

- **Loudness.** Each part's loudness comes from its own stem, as K-weighted (ITU BS.1770) short-term loudness.
- **Velocity.** Velocity follows the common synth law: a note 12 dB below the part's loud level plays at half
  velocity. A part that never gets loud keeps lower velocities, because its reference is set by its level
  relative to the whole song. The piano model measures velocity itself, and those values are kept.
- **Markings.** Markings come from the median velocity over about one bar, with hysteresis. A one-band move must
  clear the band edge by a margin and hold. A sustained move over two or more bands becomes *cresc.* or *dim.*;
  a sudden one doesn't. Isolated accents get *sfz*.
- **Expression.** Held vocal and string notes get CC11 curves for swells inside the note.
- **Silent stretches.** Notes are only kept where their own stem is audible. Separation residue in silent
  stretches otherwise turns into ghost notes.

## Layout

| Path | What |
|---|---|
| `crates/m2m-core` | the engine: decoding, STFT/CQT, pYIN, multi-pitch salience, drums (NNLS), beats, key, tuning, dynamics, harmony voices, fusion, MIDI export, pipeline |
| `crates/m2m-cli` | `mp3-to-midi` |
| `crates/m2m-app` | `mp3-to-midi-app`: job queue, SSE progress, downloads, embedded interface |
| `ui/` | Svelte interface |
| `python/mp3_to_midi/worker.py` | neural model worker, JSON lines over stdout |
| `eval/` | corpus download (`corpus.py`) and benchmarks (`bench.py`) |
| `research/` | the research this is based on |

## Test

```bash
cargo test --release        # unit tests and end-to-end tuning tests
pytest -q tests             # the Python worker's protocol
python eval/corpus.py       # download MAESTRO excerpts and the stress set (not committed: licenses and size)
python eval/bench.py maestro --preset balanced --detune 35,-45
python eval/bench.py stress --preset balanced
```

## Known limits

- **Dense mixes without models.** The `fast` preset has no neural separation, so parts leak into each other. Use
  `balanced` for real songs.
- **Harmony voices** are grouped by their interval to the lead. Close-voiced choirs and stacked ad-libs still
  get split imperfectly.
- **Drums** are kick, snare and hi-hat only.
- **Microtonal music** is detected and can be kept with an EDO or Scala tuning. The default output still snaps
  it, which is the point of a piano-playable file. Detection reads the voice and bass lines. Quarter tones that
  only a chordal instrument plays (an oud or synth with no singer) go unflagged, because the note model resolves
  pitch in third-of-a-semitone bins.
- **Tempo** can come out at double or half time on fast rock (the stress set's rock song reads 200 BPM, likely double time).
