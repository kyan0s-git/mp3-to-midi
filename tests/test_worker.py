"""The Python worker speaks JSON lines on stdout; the Rust side depends on it."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> list[dict]:
    p = subprocess.run([sys.executable, "-m", "mp3_to_midi.worker", *args], capture_output=True, text=True,
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin"})
    return [json.loads(line) for line in p.stdout.splitlines() if line.strip()]


def test_probe_reports_components():
    events = run("probe")
    assert events[-1]["event"] == "result"
    assert set(events[-1]["available"]) >= {"demucs", "torchcrepe", "basic_pitch", "beat_this"}


def test_errors_are_reported_as_events(tmp_path):
    events = run("beats", "--input", str(tmp_path / "missing.wav"))
    assert events[-1]["event"] == "error"
    assert all(e["event"] in {"log", "error"} for e in events)
