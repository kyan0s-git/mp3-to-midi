"""Benchmark the Rust transcriber on real recordings.

    python eval/bench.py maestro --preset balanced --n 6        # piano: notes + dynamics
    python eval/bench.py maestro --detune 35,-45                # 12-TET snapping on detuned audio
    python eval/bench.py stress --preset balanced               # pop/rock/metal/maqam/... sanity report

MAESTRO pieces are cut to --dur seconds from --start; ground truth comes from
the aligned MIDI. Scores:

* note F1 (onset within 50 ms, pitch exact) - mir_eval
* velocity r: Pearson correlation of matched notes' velocities
* dynamics r: correlation of the per-2 s median velocity (the "dynamic
  level" contour a reader would mark as p/mf/f) between estimate and truth
* band acc: share of 2 s windows whose dynamic marking (ppp..fff, Finale
  bands) is within one band of the truth's, after removing the global offset
  (a recording's absolute level is not observable; its contour is)
* bends: pitch-bend messages in song.mid (must be 0 in strict 12-TET)

Results go to eval/results/<suite>-<preset>.md (and .json).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("M2M_DATA", Path.home() / "data"))
CACHE = DATA / "bench"
BIN = ROOT / "target" / "release" / "mp3-to-midi"
MARKS = [("ppp", 16), ("pp", 33), ("p", 49), ("mp", 64), ("mf", 80), ("f", 96), ("ff", 112), ("fff", 127)]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def excerpt(src: Path, dst: Path, start: float, dur: float, cents: float = 0.0) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        af = []
        if cents:
            # resample-based pitch shift (tempo changes by the same tiny ratio; the
            # ground truth is scaled accordingly)
            f = 2 ** (cents / 1200)
            af = ["-af", f"aresample=44100,asetrate={44100 * f:.3f},aresample=44100"]
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(dur * (2 ** (cents / 1200)) if cents else dur),
             "-i", str(src), "-ac", "2", "-ar", "44100", *af, str(dst)])
    return dst


def transcribe(wav: Path, out: Path, preset: str, extra: list[str]) -> tuple[dict, float]:
    t0 = time.time()
    if not (out / "transcription.json").exists():
        run([str(BIN), str(wav), "-o", str(out), "-p", preset, "-q", *extra])
    return json.loads((out / "transcription.json").read_text()), time.time() - t0


def est_notes(tr: dict) -> list[tuple[int, float, float, int]]:
    return [(n["pitch"], n["onset"], n["offset"], n["velocity"])
            for p in tr["parts"] if not p["is_drum"] and p["role"] != "melody" for n in p["notes"]]


def count_bends(mid: Path) -> int:
    import mido

    return sum(1 for tr in mido.MidiFile(str(mid)).tracks for m in tr if m.type == "pitchwheel")


def gt_notes(midi: Path, start: float, dur: float, time_scale: float = 1.0) -> list[tuple[int, float, float, int]]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi))
    out = []
    for inst in pm.instruments:
        for n in inst.notes:
            if start <= n.start < start + dur:
                out.append((n.pitch, (n.start - start) / time_scale, (min(n.end, start + dur) - start) / time_scale, n.velocity))
    return out


def window_levels(notes, dur: float, win: float = 2.0) -> np.ndarray:
    edges = np.arange(0, dur, win)
    lv = []
    for t in edges:
        v = [n[3] for n in notes if t <= n[1] < t + win]
        lv.append(np.median(v) if v else np.nan)
    return np.array(lv, dtype=float)


def band(v: float) -> int:
    return int(np.argmin([abs(v - m[1]) for m in MARKS]))


def score_piano(ref, est, dur: float) -> dict:
    import mir_eval

    def arr(ns):
        if not ns:
            return np.zeros((0, 2)), np.zeros(0)
        iv = np.array([[n[1], max(n[2], n[1] + 0.01)] for n in ns])
        hz = 440.0 * 2 ** ((np.array([n[0] for n in ns]) - 69) / 12)
        return iv, hz

    ri, rp = arr(ref)
    ei, ep = arr(est)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
    match = mir_eval.transcription.match_notes(ri, rp, ei, ep, offset_ratio=None)
    rv = np.array([ref[i][3] for i, _ in match], float)
    ev = np.array([est[j][3] for _, j in match], float)
    vel_r = float(np.corrcoef(rv, ev)[0, 1]) if len(match) > 5 and ev.std() > 0 else float("nan")
    lr, le = window_levels(ref, dur), window_levels(est, dur)
    ok = ~np.isnan(lr) & ~np.isnan(le)
    dyn_r = float(np.corrcoef(lr[ok], le[ok])[0, 1]) if ok.sum() > 3 and le[ok].std() > 0 and lr[ok].std() > 0 else float("nan")
    # band accuracy after removing the global offset (median difference)
    off = np.median(le[ok] - lr[ok]) if ok.any() else 0.0
    acc = float(np.mean([abs(band(a - off) - band(b)) <= 1 for a, b in zip(le[ok], lr[ok])])) if ok.any() else float("nan")
    exact = float(np.mean([band(a - off) == band(b) for a, b in zip(le[ok], lr[ok])])) if ok.any() else float("nan")
    return {"p": p, "r": r, "f1": f, "vel_r": vel_r, "dyn_r": dyn_r, "band_exact": exact, "band_within1": acc,
            "n_ref": len(ref), "n_est": len(est)}


def maestro(args) -> list[dict]:
    pieces = sorted((DATA / "maestro").glob("*.flac"))[: args.n]
    detunes = [0.0] + [float(c) for c in args.detune.split(",") if c]
    rows = []
    for flac in pieces:
        midi = flac.with_suffix(".midi")
        for cents in detunes:
            tag = f"{flac.stem.split("AUDIO_")[-1]}_{args.start:g}s{'' if not cents else f'_{cents:+g}c'}"
            wav = excerpt(flac, CACHE / "maestro" / f"{tag}.wav", args.start, args.dur, cents)
            out = CACHE / "out" / f"maestro-{args.preset}{args.tag}" / tag
            tr, secs = transcribe(wav, out, args.preset, args.extra)
            # the shifted audio plays `f` times faster: truth times divide by f
            f = 2 ** (cents / 1200)
            ref = gt_notes(midi, args.start, args.dur * f, time_scale=f)
            s = score_piano(ref, est_notes(tr), args.dur)
            s.update(piece=flac.stem[-24:], detune=cents, secs=round(secs, 1), bends=count_bends(out / "song.mid"),
                     a4=tr["report"]["tuning"]["reference_a4_hz"], marks=sum(len(p["dynamics"]) for p in tr["parts"]))
            rows.append(s)
            print(f"{s['piece']:<26} {cents:+5.0f}c  F1 {s['f1']:.3f}  vel r {s['vel_r']:.2f}  dyn r {s['dyn_r']:.2f}  "
                  f"band {s['band_exact']:.2f}/{s['band_within1']:.2f}  A4 {s['a4']:.1f}  bends {s['bends']}  {secs:.0f}s", flush=True)
    return rows


def stress(args) -> list[dict]:
    rows = []
    for mp3 in sorted((DATA / "stress").glob("*.mp3")):
        wav = excerpt(mp3, CACHE / "stress" / f"{mp3.stem}_{args.start:g}s.wav", args.start, args.dur)
        out = CACHE / "out" / f"stress-{args.preset}{args.tag}" / mp3.stem
        try:
            tr, secs = transcribe(wav, out, args.preset, args.extra)
        except subprocess.CalledProcessError as e:
            print(f"{mp3.stem}: FAILED {e.stderr.decode()[-400:]}")
            rows.append({"track": mp3.stem, "error": e.stderr.decode()[-400:]})
            continue
        rep = tr["report"]
        into = rep["tuning"]["intonation"]
        pitched = [n for p in tr["parts"] if not p["is_drum"] for n in p["notes"]]
        row = {
            "track": mp3.stem, "secs": round(secs, 1), "key": (rep.get("key") or {}).get("name"),
            "tempo": rep["tempo_bpm"], "a4": rep["tuning"]["reference_a4_hz"],
            "parts": {p["name"]: len(p["notes"]) for p in tr["parts"]},
            "out_of_piano": sum(1 for n in pitched if not 21 <= n["pitch"] <= 108),
            "bends": count_bends(out / "song.mid"), "microtonal": into["microtonal"],
            "quarter_tone_share": round(into["quarter_tone_share"], 3), "verdict": into["verdict"],
            "warnings": rep["warnings"],
        }
        rows.append(row)
        print(f"{row['track']:<34} {secs:5.0f}s key {row['key']!s:<9} {row['tempo']:6.1f} BPM  A4 {row['a4']:.1f}  "
              f"micro {row['microtonal']!s:<5} qt {row['quarter_tone_share']:.2f}  bends {row['bends']}  "
              f"parts {row['parts']}", flush=True)
    return rows


def write(rows: list[dict], name: str, args) -> None:
    res = ROOT / "eval" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{name}.json").write_text(json.dumps(rows, indent=1))
    lines = [f"# {name}", "", f"`python eval/bench.py {' '.join(sys.argv[1:])}`", ""]
    if args.suite == "maestro":
        lines += ["| piece | detune | F1 | P | R | vel r | dyn r | band exact | band ±1 | A4 est | bends | time |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['piece']} | {r['detune']:+.0f}c | {r['f1']:.3f} | {r['p']:.3f} | {r['r']:.3f} | {r['vel_r']:.2f} | "
                         f"{r['dyn_r']:.2f} | {r['band_exact']:.2f} | {r['band_within1']:.2f} | {r['a4']:.1f} | {r['bends']} | {r['secs']:.0f}s |")
        for d in sorted({r["detune"] for r in rows}):
            sub = [r for r in rows if r["detune"] == d]
            m = lambda k: np.nanmean([r[k] for r in sub])  # noqa: E731
            lines.append(f"| **mean** | {d:+.0f}c | **{m('f1'):.3f}** | {m('p'):.3f} | {m('r'):.3f} | **{m('vel_r'):.2f}** | "
                         f"**{m('dyn_r'):.2f}** | {m('band_exact'):.2f} | {m('band_within1'):.2f} | | {sum(r['bends'] for r in sub)} | |")
    else:
        lines += ["| track | key | BPM | A4 | microtonal | quarter-tone share | bends | outside piano | parts (notes) | time |",
                  "|---|---|---:|---:|---|---:|---:|---:|---|---:|"]
        for r in rows:
            if "error" in r:
                lines.append(f"| {r['track']} | error | | | | | | | | |")
                continue
            parts = ", ".join(f"{k} {v}" for k, v in r["parts"].items())
            lines.append(f"| {r['track']} | {r['key']} | {r['tempo']:.0f} | {r['a4']:.1f} | {'yes' if r['microtonal'] else 'no'} | "
                         f"{r['quarter_tone_share']:.2f} | {r['bends']} | {r['out_of_piano']} | {parts} | {r['secs']:.0f}s |")
    (res / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {res / name}.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["maestro", "stress"])
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--start", type=float, default=30.0)
    ap.add_argument("--dur", type=float, default=30.0)
    ap.add_argument("--detune", default="")
    ap.add_argument("--tag", default="", help="suffix for output/cache names (e.g. after a code change)")
    ap.add_argument("--fresh", action="store_true", help="ignore cached transcriptions")
    ap.add_argument("extra", nargs="*", help="extra CLI flags after --")
    args = ap.parse_args()
    if not BIN.exists():
        sys.exit("build first: cargo build --release")
    if args.fresh:
        import shutil

        shutil.rmtree(CACHE / "out" / f"{args.suite}-{args.preset}{args.tag}", ignore_errors=True)
    rows = maestro(args) if args.suite == "maestro" else stress(args)
    write(rows, f"{args.suite}-{args.preset}{args.tag}", args)


if __name__ == "__main__":
    main()
