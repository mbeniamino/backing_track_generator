# Changelog (C++ version)

Each `## <version>` section is published as the notes of that version's GitHub
pre-release (see the `Windows (C++)` workflow): write it before tagging
`cpp-v<version>`.

## 0.1.0

First release of the C++ version, **Benji's Backing Track Generator**: the
Python app rewritten as a single native program, with the same features and
file formats (projects open in either version).

- **No Python or PyTorch:** a much smaller installer. Separation (Demucs htdemucs_6s) and
  beat detection (beat_this) are C++ ports that read the official model files.
- **Real-time transposition and speed:** changes are heard while playing,
  within a fraction of a second; rendering uses the same processing.
- Installs per user (no administrator rights) next to the Python version, with
  its own settings and cache folders: stems separated by the Python version are
  separated again once.
- The models (55 MB and 81 MB) are downloaded on first use.
- Needs a 64-bit CPU with AVX2 (most x86 CPUs since 2013–2015); on an older CPU
  it says so and exits.
- m4a, aac, opus and other formats libsndfile can't read need `ffmpeg` in the
  `PATH`; WAV, FLAC, MP3 and Ogg work without it.
