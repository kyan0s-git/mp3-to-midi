"""ML worker for the Rust pipeline: runs the neural models, nothing else.

Usage (called by the `mp3-to-midi` binary, not meant for humans):

    python -m mp3_to_midi.worker probe
    python -m mp3_to_midi.worker separate --input mix.wav --output DIR --model htdemucs|htdemucs_6s|karaoke
    python -m mp3_to_midi.worker crepe --input voice16k.wav --fmin 65 --fmax 1100
    python -m mp3_to_midi.worker basic-pitch --input x.wav --fmin 21 --fmax 108
    python -m mp3_to_midi.worker piano --input x.wav
    python -m mp3_to_midi.worker beats --input x.wav

Protocol: one JSON object per stdout line. `{"event": "log", "message": ...}`
for progress, then exactly one `{"event": "result", ...}` (or `"error"`).
Library chatter is redirected to stderr so stdout stays machine-readable.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

_OUT = sys.stdout


def emit(event: str, **kw) -> None:
    _OUT.write(json.dumps({"event": event, **kw}) + "\n")
    _OUT.flush()


def log(msg: str) -> None:
    emit("log", message=msg)


def read_wav(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.T.copy(), sr  # (channels, samples)


def write_wav(path: Path, x: np.ndarray, sr: int) -> str:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32).T, sr, subtype="FLOAT")
    return str(path)


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


# --- tasks -------------------------------------------------------------------

def probe(_args) -> dict:
    mods = ["torch", "demucs", "audio_separator", "torchcrepe", "basic_pitch", "piano_transcription_inference", "beat_this"]
    avail = {m: _has(m) for m in mods}
    # Basic Pitch needs one of its runtimes; we use ONNX.
    if avail["basic_pitch"]:
        avail["basic_pitch"] = _has("onnxruntime")
    for m in ("demucs", "torchcrepe", "piano_transcription_inference", "beat_this"):
        avail[m] = avail[m] and avail["torch"]
    return {"available": avail, "python": sys.version.split()[0]}


def separate(args) -> dict:
    out = Path(args.output)
    x, sr = read_wav(args.input)
    if args.model in ("htdemucs", "htdemucs_6s"):
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        log(f"loading {args.model}")
        model = get_model(args.model)
        model.eval()
        if sr != model.samplerate:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=model.samplerate, axis=-1)
            sr = model.samplerate
        if x.shape[0] == 1:
            x = np.repeat(x, 2, axis=0)
        wav = torch.from_numpy(np.ascontiguousarray(x[:2]))
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        log(f"separating {x.shape[1] / sr:.0f} s with {args.model}")
        t0 = time.time()
        with torch.no_grad():
            sources = apply_model(model, ((wav - mean) / std)[None], device="cuda" if torch.cuda.is_available() else "cpu",
                                  shifts=1, split=True, overlap=0.25, progress=False)[0]
        sources = sources * std + mean
        log(f"separated in {time.time() - t0:.0f} s")
        stems = {name: write_wav(out / f"{name}.wav", s.cpu().numpy(), sr) for name, s in zip(model.sources, sources)}
        return {"stems": stems}
    if args.model == "karaoke":
        from audio_separator.separator import Separator

        model_file = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
        log(f"loading {model_file}")
        logging.getLogger("audio_separator").setLevel(logging.WARNING)
        sep = Separator(output_dir=str(out), output_format="WAV", log_level=logging.WARNING)
        sep.load_model(model_filename=model_file)
        files = sep.separate(args.input)
        stems = {}
        for f in files:
            p = Path(f) if Path(f).is_absolute() else out / f
            name = p.name.lower()
            # karaoke models call the lead "vocals" and everything else "instrumental"
            if "(instrumental)" in name or "(other)" in name:
                stems["backing"] = str(p)
            elif "(vocals)" in name:
                stems["lead"] = str(p)
        if set(stems) != {"lead", "backing"}:
            raise RuntimeError(f"unexpected karaoke outputs: {files}")
        return {"stems": stems}
    raise ValueError(f"unknown separation model {args.model}")


def crepe(args) -> dict:
    import torch
    import torchcrepe

    x, sr = read_wav(args.input)
    y = torch.from_numpy(x.mean(axis=0))[None]
    hop = sr // 100
    log("running CREPE")
    f0, per = torchcrepe.predict(y, sr, hop, float(args.fmin), float(args.fmax), model=args.crepe_model, batch_size=1024,
                                 device="cuda" if torch.cuda.is_available() else "cpu", return_periodicity=True)
    per = torchcrepe.filter.median(per, 3)[0].numpy()
    f0 = torchcrepe.filter.mean(f0, 3)[0].numpy()
    f0 = np.where(per > 0.21, f0, np.nan)
    times = np.arange(len(f0)) * hop / sr
    nan_to_none = lambda a: [None if not np.isfinite(v) else round(float(v), 3) for v in a]  # noqa: E731
    return {"times": [round(float(t), 4) for t in times], "f0": nan_to_none(f0),
            "periodicity": [round(float(p), 3) for p in per]}


def basic_pitch(args) -> dict:
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model, predict
    finally:
        root.setLevel(level)
    onnx = Path(str(ICASSP_2022_MODEL_PATH)).with_suffix(".onnx")
    to_hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)  # noqa: E731
    log("running Basic Pitch")
    with contextlib.redirect_stdout(sys.stderr):
        _, _, events = predict(args.input, Model(str(onnx)) if onnx.exists() else ICASSP_2022_MODEL_PATH,
                               onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80.0,
                               minimum_frequency=to_hz(int(args.fmin)), maximum_frequency=to_hz(int(args.fmax)),
                               multiple_pitch_bends=False, melodia_trick=True)
    # Contour bends come in whole bins (1/3 semitone) and the argmax is biased by
    # a bin or so depending on timbre. The input has already been retuned to
    # A440, so the clip-wide median bin is the grid: measure bends against it.
    # Single-bin wobble is quantisation noise, not intonation.
    fr = 22050 / 256
    medians = [float(np.median(b)) for *_, b in events if b]
    offset = float(np.median(medians)) if medians else 0.0
    notes = []
    for start, end, pitch, amp, bends in events:
        bend = None
        cents = 0.0
        if bends:
            b = np.asarray(bends, dtype=float) - offset
            b[np.abs(b) <= 1.0] = 0.0
            c = b * 100.0 / 3.0  # 3 bins per semitone
            cents = float(np.median(c))
            if np.any(c != 0.0):
                bend = [[round(float(start + i / fr), 4), round(float(v), 1)] for i, v in enumerate(c)]
        notes.append({"pitch": int(pitch), "onset": float(start), "offset": float(end),
                      "velocity": float(np.clip(amp * 127 * 1.5, 1, 127)), "confidence": float(np.clip(amp * 1.5, 0, 1)),
                      "cents": cents, "bend": bend})
    return {"notes": notes}


def piano(args) -> dict:
    import torch
    from piano_transcription_inference import PianoTranscription, sample_rate

    import librosa

    x, sr = read_wav(args.input)
    y = x.mean(axis=0)
    if sr != sample_rate:
        y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
    log("running piano transcription")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    with contextlib.redirect_stdout(sys.stderr):
        model = PianoTranscription(device="cuda" if torch.cuda.is_available() else "cpu")
        tmp = Path(args.input).with_suffix(".piano.mid")
        out = model.transcribe(y, str(tmp))
    notes = [{"pitch": int(e["midi_note"]), "onset": float(e["onset_time"]), "offset": float(e["offset_time"]),
              "velocity": float(e["velocity"]), "confidence": 0.95}
             for e in out["est_note_events"]]
    pedals = [[float(e["onset_time"]), float(e["offset_time"])] for e in out.get("est_pedal_events", [])]
    return {"notes": notes, "pedals": pedals}


def beats(args) -> dict:
    import torch
    from beat_this.inference import Audio2Beats

    x, sr = read_wav(args.input)
    log("running Beat This!")
    with contextlib.redirect_stdout(sys.stderr):
        a2b = Audio2Beats(checkpoint_path="final0", device="cuda" if torch.cuda.is_available() else "cpu", dbn=False)
        b, d = a2b(x.mean(axis=0), sr)
    return {"beats": [float(v) for v in b], "downbeats": [float(v) for v in d]}


TASKS = {"probe": probe, "separate": separate, "crepe": crepe, "basic-pitch": basic_pitch, "piano": piano, "beats": beats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mp3_to_midi.worker")
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--fmin", default="21")
    ap.add_argument("--fmax", default="108")
    ap.add_argument("--crepe-model", default="full")
    args = ap.parse_args(argv)
    # Everything the libraries print goes to stderr; stdout is the protocol channel.
    sys.stdout = sys.stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    try:
        result = TASKS[args.task](args)
    except Exception as exc:  # noqa: BLE001 - reported to the Rust side
        emit("error", message=f"{exc.__class__.__name__}: {exc}")
        return 1
    emit("result", **result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
