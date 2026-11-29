"""Reference output of the Python app's phase vocoder, for test_stretch.

Run from the Python app's environment (it imports backing_track_generator):

    cd ../backing_track_generator
    .venv/bin/python ../backing_track_generator_cpp/tests/data/make_stretch_reference.py \
        ../backing_track_generator_cpp/tests/data

Writes stretch_input.wav (float) and stretch_<semitones>_<speed>_<profile>.flac.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from backing_track_generator.stretch import profile_for, shift

SR = 44100
CASES = [(0, 80, "drums"), (3, 90, "vocals"), (-5, 125, "bass"), (0, 100, "other"), (12, 50, "other")]


def make_input() -> np.ndarray:
    """1 s of stereo: two tones (the right channel slightly delayed), noise, three hits."""
    rng = np.random.default_rng(7)
    t = np.arange(SR) / SR
    left = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 330 * t)
    right = 0.15 * np.sin(2 * np.pi * 220 * (t - 0.0004)) + 0.1 * np.sin(2 * np.pi * 330 * (t - 0.0004))
    x = np.stack([left, right], axis=1) + 0.02 * rng.standard_normal((SR, 2))
    for p in (SR // 4, SR // 2, 3 * SR // 4):
        n = 3000
        hit = rng.standard_normal(n) * np.exp(-np.arange(n) / 500) * 0.25
        x[p:p + n] += hit[:, None]
    return x.astype(np.float32)


def main(out: Path) -> None:
    x = make_input()
    sf.write(out / "stretch_input.wav", x, SR, subtype="FLOAT")
    for semitones, speed, name in CASES:
        y = shift(x, SR, semitones, speed, profile_for(name))
        assert np.abs(y).max() < 1.0
        sf.write(out / f"stretch_{semitones}_{speed}_{name}.flac", y, SR, subtype="PCM_24")
        print(semitones, speed, name, y.shape)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
