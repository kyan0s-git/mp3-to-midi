"""Fetch the real-recording evaluation corpus.

Nothing here is committed: audio lands in ``$M2M_DATA`` (default ``~/data``).
Two kinds of material:

* **Ground truth sets** (note-level annotations): MAESTRO v3 test excerpts
  (real piano, with velocities), GuitarSet (real guitar), the Choral Singing
  Dataset (real SATB choir, per-singer f0/notes), BabySlakh (multi-instrument
  mixes rendered from MIDI), MUSDB18 7-second excerpts (real pop/rock stems).
* **Stress recordings** (no annotations; checked for sanity: microtone leakage,
  key/tempo plausibility, resynthesis similarity): Creative Commons and public
  domain tracks from the Internet Archive chosen to break things — distorted
  metal, rap, dense baroque counterpoint, orchestra, oud/maqam, Gregorian chant,
  a cappella, lo-fi jazz.

Run:  python eval/corpus.py [--only maestro,stress] [--maestro 10]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(os.environ.get("M2M_DATA", Path.home() / "data"))

ZENODO = {
    "choral": ("2649950", ["ChoralSingingDataset.zip"]),
    "guitarset": ("3371780", ["annotation.zip", "audio_mono-mic.zip"]),
    "babyslakh": ("4603870", ["babyslakh_16k.tar.gz"]),
    "musdb7": ("3270814", ["MUSDB18-7-STEMS.zip"]),
}

MAESTRO_HF = "https://huggingface.co/datasets/DreamyWanderer/MAESTRO-v3.0-FLAC"

# (archive.org identifier, category, what it stresses)
STRESS = [
    ("jamendo-623766", "pop", "modern pop production, lead vocal over dense mix"),
    ("jamendo-148243", "pop", "female pop vocal, French"),
    ("jamendo-619716", "metal", "distorted guitars, power chords, double kick"),
    ("jamendo-112606", "rock", "indie rock band"),
    ("jamendo-633454", "hiphop", "rap: unpitched vocal must not become melody spam"),
    ("jamendo-118676", "jazz", "jazz guitar, extended chords, swing"),
    ("jamendo-325002", "electronic", "synth bass, sidechain, four-on-the-floor"),
    ("jamendo-122630", "acapella", "solo a cappella vocal"),
    ("jamendo-167291", "chant", "Gregorian canon: unaccompanied voices, free rhythm"),
    ("jamendo-616789", "maqam", "oud, Middle-Eastern modes (possible microtones)"),
    ("jamendo-260678", "world", "South-Asian vocal with ornaments and percussion"),
    ("OpenGoldbergVariations", "baroque", "dense two/three-voice piano counterpoint"),
    ("SymphonyNo.5", "orchestra", "full symphony orchestra, wide dynamics"),
]


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get {url} -> {dest}")
    subprocess.run(["curl", "-sSL", "--retry", "4", "-o", str(dest), url], check=True)
    return dest


def get_zenodo(name: str) -> None:
    rec, files = ZENODO[name]
    root = DATA / name
    for f in files:
        p = fetch(f"https://zenodo.org/api/records/{rec}/files/{f}/content", root / f)
        marker = root / f".{f}.extracted"
        if marker.exists():
            continue
        print(f"  extract {p.name}")
        if f.endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                z.extractall(root)
        else:
            with tarfile.open(p) as t:
                t.extractall(root, filter="data")
        marker.touch()


def get_maestro(n: int) -> None:
    api = MAESTRO_HF.replace("/datasets/", "/api/datasets/") + "/tree/main/data/test/2018"
    items = json.load(urllib.request.urlopen(api))
    flacs = sorted(i["path"] for i in items if i["path"].endswith(".flac"))[:n]
    for path in flacs:
        for ext in (".flac", ".midi"):
            p = path[: -len(".flac")] + ext
            fetch(f"{MAESTRO_HF}/resolve/main/{p}", DATA / "maestro" / Path(p).name)


def _seconds(length: str | None) -> float:
    """archive.org lengths come as '299.5' or '04:59'."""
    if not length:
        return 1e9
    secs = 0.0
    for part in str(length).split(":"):
        secs = secs * 60 + float(part)
    return secs


def _archive_audio(identifier: str) -> tuple[str, dict]:
    meta = json.load(urllib.request.urlopen(f"https://archive.org/metadata/{identifier}"))
    files = [f for f in meta.get("files", []) if f["name"].lower().endswith((".mp3", ".ogg", ".flac"))]
    files.sort(key=lambda f: (not f["name"].lower().endswith(".mp3"), _seconds(f.get("length")) < 60))
    if not files:
        raise RuntimeError(f"no audio in {identifier}")
    f = files[0]
    info = {"title": meta["metadata"].get("title"), "license": meta["metadata"].get("licenseurl"),
            "file": f["name"]}
    return f"https://archive.org/download/{identifier}/{urllib.request.quote(f['name'])}", info


def get_stress() -> None:
    root = DATA / "stress"
    manifest = []
    for ident, cat, why in STRESS:
        try:
            url, info = _archive_audio(ident)
            ext = Path(info["file"]).suffix.lower()
            path = fetch(url, root / f"{cat}__{ident}{ext}")
            manifest.append({"id": ident, "category": cat, "stresses": why, "path": str(path), **info})
        except Exception as e:  # keep going; the corpus is best-effort
            print(f"  skip {ident}: {e}")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="maestro,stress," + ",".join(ZENODO))
    ap.add_argument("--maestro", type=int, default=10)
    a = ap.parse_args()
    for part in a.only.split(","):
        print(f"[{part}]")
        if part == "maestro":
            get_maestro(a.maestro)
        elif part == "stress":
            get_stress()
        elif part in ZENODO:
            get_zenodo(part)


if __name__ == "__main__":
    main()
