# Changelog

Each `## <version>` section is published as the notes of that version's GitHub
Release (see the `Windows (C++)` workflow): write it before tagging
`v<version>`. Versions up to 0.2.0 were the Python version: their changelog is
on the `python` branch.

## 0.4.0

- **Benji's Live Backing Track** (`backing-track-live`, only on Linux with
  PipeWire, not in the Windows installer): a second app that separates whatever
  the computer is playing, live, to mute, solo, change the volume of and
  transpose its instruments, about two seconds behind the player (on a 12-core
  CPU); and mixes in an instrument or microphone with LV2 effects (guitarix,
  Neural Amp Modeler, …) at no latency added to the sound card's.
- **Separation is almost twice as fast**, with the same result.
- **Transposition in steps of half a semitone** (a quarter of a tone) instead of
  a whole one. Version 0.3.0 opens projects saved with a half step at their
  original pitch.

## 0.3.0

**Benji's Backing Track Generator** replaces the Python version: the app
rewritten as a single native program in C++, with the same features and file
formats (projects open in either version). The Python version is deprecated;
its code stays on the `python` branch.

- **No Python or PyTorch:** a 24 MB installer instead of 139 MB. Separation
  (Demucs htdemucs_6s) and beat detection (beat_this) are C++ ports that read
  the official model files.
- **Real-time transposition and speed:** changes are heard while playing,
  within a fraction of a second; rendering uses the same processing.
- It installs per user (no administrator rights) under its new name, next to
  the Python version, with its own settings and cache folders: songs separated
  by the Python version are separated again once. Uninstall the Python version
  from Windows' Settings › Apps when you no longer need it.
- The models (55 MB and 81 MB) are downloaded on first use.
- Needs a 64-bit CPU with AVX2 (most x86 CPUs since 2013–2015); on an older CPU
  it says so and exits.
- m4a, aac, opus and other formats libsndfile can't read need `ffmpeg` in the
  `PATH`; WAV, FLAC, MP3 and Ogg work without it.

## 0.1.0 (C++ pre-release, tag cpp-v0.1.0)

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
