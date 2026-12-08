"""Python side of mp3-to-midi: the neural-model worker used by the Rust binary.

The transcription pipeline itself lives in the Rust crates (`crates/`); this
package only wraps models that have no Rust equivalent (Demucs, RoFormer
karaoke, CREPE, Basic Pitch, piano transcription, Beat This!).
"""

__version__ = "0.2.0"
