"""Reference data for test_beat_this.

Run from the Python app's environment (it has torch and beat_this):

    cd ../backing_track_generator
    .venv/bin/python ../backing_track_generator_cpp/tests/data/make_beat_reference.py \\
        ../backing_track_generator_cpp/tests/data

Writes:
- tiny.ckpt: a small torch.save checkpoint (views, offsets, int64, nested
  values), for the checkpoint reader.
- beat_input.flac: 12 s of a synthetic drum pattern at 125 BPM, at 22050 Hz
  (beat_this' rate: no resampling involved).
- beat_reference.json: for that input, beat_this' spectrogram at a few frames,
  its logits (final0, one chunk), and the beats and downbeats.
"""

import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from beat_this.inference import Audio2Beats

SR = 22050
SPECT_FRAMES = [0, 1, 2, 100, 301, 599]


def tiny_checkpoint(path: Path) -> None:
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 4
    sd = OrderedDict()
    sd["model.a"] = torch.tensor([[1.5, -2.0, 3.25], [0.0, 1e-3, -7.0]])
    sd["model.view"] = base.t()  # non-contiguous: strides (1, 6)
    sd["model.slice"] = base[1:3, 2:5]  # an offset into the storage
    sd["model.scalar"] = torch.tensor(42.0)
    sd["model.count"] = torch.tensor(7, dtype=torch.int64)
    torch.save({"state_dict": sd, "epoch": 3, "hyper_parameters": {"dim": 512, "rate": 0.5, "name": "x", "flags": [True, None]}},
               path)


def drums(seconds: float = 12.0, bpm: float = 125.0) -> np.ndarray:
    rng = np.random.default_rng(3)
    n = int(SR * seconds)
    x = np.zeros(n)
    beat = 60.0 / bpm
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
    snare = rng.standard_normal(len(t)) * np.exp(-t * 25) * 0.5
    hat = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 120) * 0.15
    bass_t = np.arange(int(beat * SR)) / SR
    for k in range(int(seconds / beat)):
        i = int((0.3 + k * beat) * SR)
        if i + len(t) > n:
            break
        x[i:i + len(t)] += kick * (1.0 if k % 4 == 0 else 0.6) if k % 2 == 0 else snare
        for h in (0, 0.5):
            j = int((0.3 + (k + h) * beat) * SR)
            x[j:j + len(hat)] += hat[: max(0, min(len(hat), n - j))]
        note = [55, 55, 82.4, 73.4][(k // 4) % 4]
        x[i:i + len(bass_t)] += 0.2 * np.sin(2 * np.pi * note * bass_t)[: n - i] * np.exp(-bass_t * 2)[: n - i]
    x = 0.5 * x / np.abs(x).max()
    return np.stack([x, x], axis=1)


def main(out: Path) -> None:
    tiny_checkpoint(out / "tiny.ckpt")
    sf.write(out / "beat_input.flac", drums(), SR, subtype="PCM_24")
    audio, sr = sf.read(out / "beat_input.flac", dtype="float32", always_2d=True)
    a2b = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    spect = a2b.signal2spect(audio, sr)
    beat, down = a2b.spect2frames(spect)
    beats, downbeats = a2b.frames2beats(beat, down)
    ref = {
        "frames": int(spect.shape[0]),
        "spect": {str(f): [float(v) for v in spect[f]] for f in SPECT_FRAMES},
        "beat_logits": [float(v) for v in beat],
        "downbeat_logits": [float(v) for v in down],
        "beats": [float(v) for v in beats],
        "downbeats": [float(v) for v in downbeats],
    }
    (out / "beat_reference.json").write_text(json.dumps(ref))
    print(f"{spect.shape[0]} frames, {len(beats)} beats, {len(downbeats)} downbeats")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
