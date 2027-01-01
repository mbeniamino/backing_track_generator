# Backing Track Generator (C++) — Implementation Plan

A C++ port of `../backing_track_generator` (Python/PySide6). Same features, same
project format; source separation with code taken from
[demucs.cpp](https://github.com/sevagh/demucs.cpp) instead of PyTorch.

## Decisions

- **Language/build:** C++20, CMake, Qt 6.
- **Dependencies, kept to a minimum:**
  - Qt 6: Widgets for the UI; Core (JSON, atomic files with `QSaveFile`,
    standard paths, processes) and Network (Hugging Face downloads) for the rest.
  - libsndfile (read/write WAV, FLAC, MP3, Ogg), with an `ffmpeg` subprocess for
    other formats (m4a, aac, …), as in the Python app.
  - PortAudio for playback.
  - Copied into the repo (`third_party/`), not external dependencies:
    - **demucs.cpp**: only the htdemucs (v4) inference code, modified (see below).
    - **Eigen**: the headers demucs.cpp needs (the `Eigen/` tree plus the
      `unsupported` Tensor, FFT, MatrixFunctions, SpecialFunctions modules), at
      the commit demucs.cpp was tested against.
- **Separation model:** `htdemucs_6s`, loaded directly from the official
  safetensors on Hugging Face (`adefossez/HTDemucs-6s`): no conversion step, no
  PyTorch, no third-party mirror. Downloaded on first use into the app's cache.
- **Beat detection:** beat_this (the Python app's detector), ported to C++
  (`src/core/beat_this`), with its official "final0" checkpoint read directly
  (a minimal reader of torch.save files: no conversion, no PyTorch, no
  third-party mirror). Downloaded on first use from JKU (pinned by SHA-256);
  an existing torch hub copy (the Python app's) is used as is. Grids record
  `"detector": "beat_this/final0"`, like the Python app's. (Milestones 1–6 used
  a fixed 120 BPM stub; its grids are recognised and redone.)
- **Folders:** the app has its own, separate from the Python app's:
  `~/.config/backing-track-generator-cpp/`, `~/.cache/backing-track-generator-cpp/`
  (`stems/` for separations, `models/` for the weights).
- **File formats:** `project.json`, the stem cache (`manifest.json` + FLAC) and
  `beats.json` stay identical to the Python app's, so projects open in either.
- **Windows:** later. Nothing platform-specific beyond what Qt and the libraries cover.

## Licensing

The project is MIT. demucs.cpp is MIT (Copyright (c) 2023 Sevag H); Demucs, which
it ports, is MIT (Meta Platforms); beat_this, whose inference is ported, and its
weights are MIT (JKU Linz), its transformer following Phil Wang's BS-RoFormer and
rotary-embedding-torch (MIT); Eigen is MPL-2.0 (the copied files carry
only MPL-2.0, BSD and Apache-2.0 notices, all permissive; the MINPACK-licensed
module is not copied).

- `third_party/demucs_cpp/LICENSE` and `third_party/eigen/COPYING.*` are kept
  verbatim; each `third_party/*/README.md` records the upstream commit, what was
  copied and what was changed. Copied demucs.cpp files carry a header saying so.
- `THIRD_PARTY_NOTICES.md` collects every notice (also Qt, libsndfile, PortAudio);
  it is installed with the binaries and shown in Help › About, since the MIT
  notice must accompany "substantial portions" of the code, binaries included.

## demucs.cpp: what is taken and how it changes

Taken from `src/` (upstream commit `4edae49`): dsp, conv, layers, lstm, encdec,
crosstransformer, model_load, model_inference, model_apply, model, tensor.
Not taken: the v3 (`hdemucs_mmi`) code, the CLI programs, libnyquist, the wasm build.

Changes:
1. v3 code removed.
2. No console output; errors are exceptions with a message.
3. Progress as a fraction, plus cancellation (checked inside the per-segment layer loop).
4. Weights loaded by tensor name from any source (the app feeds it the safetensors);
   every expected tensor must be present.
5. The 7.8 s segments are processed in parallel (one set of buffers per worker): same
   result as the sequential overlap-add.
6. The mix's DC offset is shared out between the stems (as the Python app does), so
   the stems still sum to the mix.
7. The random time shift comes from a seeded generator (reproducible).
8. Portable compiler flags (no `-march=native`).

Input at other sample rates is resampled to 44.1 kHz with the windowed-sinc
resampler ported from `stretch.py`.

## Architecture

```
CMakeLists.txt
third_party/demucs_cpp/   # modified demucs.cpp (MIT)
third_party/eigen/        # Eigen headers (MPL-2.0)
src/core/                 # library, QtCore only (no widgets): testable headless
  paths, fsutil           # app folders; atomic file/dir replacement
  audio_io                # libsndfile + ffmpeg decoding, 24-bit FLAC with gain
  safetensors             # reader for the Demucs weights (mmap)
  model_files             # model download/update (QtNetwork): Demucs, beat_this
  separation              # Separator: demucs in a worker thread, progress, cancel; stem cache
  beats                   # BeatGrid, corrections, clicks, count-in; detectBeats()
  beat_this               # beat_this port: log-mel spectrogram, network, peak picking
  torch_checkpoint        # reads torch.save files (zip + a minimal pickle machine)
  stretch                 # phase vocoder + resampler (offline and streaming)
  realtime                # renders stems ahead of the playhead
  transpose               # offline processing of all stems, LRU by (semitones, speed)
  engine                  # PortAudio stream, mixer, playhead, loop, mute/solo
  project, render, cache, peaks
src/ui/                   # Qt Widgets: main window, timeline, track lanes, dialogs
src/app/main.cpp
tools/btg-separate        # command-line separation (testing, benchmarks)
tools/btg-beats, btg-play # beat detection; playback with transpose/speed/metronome
tests/                    # QtTest, ported from the Python tests
```

## Milestones

1. **Separation + benchmark** (go/no-go): third_party code, safetensors loader,
   `btg-separate`. Compare stems with the Python app's (SDR) and time a 4-minute song.
   *Done* (speed: optimised, see below). Results (Ryzen 9 7900, 12 cores / 24 threads,
   "Instant Karma!", 202.7 s):
   - Parity with PyTorch Demucs, same input and time shift (60 s excerpt): SDR
     drums 62, vocals 64, bass 55, guitar 44, piano 34 dB (quiet stem), every
     1-second window ≥ 40 dB: float precision. Needed fix: pad the last segment
     with real audio like PyTorch (zeros upstream gave 14–31 dB at the end).
   - Speed as copied: **115.7 s** vs **22.3 s** for PyTorch (5.2× slower).
   - After the optimisation pass (see `third_party/demucs_cpp/README.md`, change 8):
     **33.8 s** baseline x86-64 (1.5× PyTorch), **27.7 s** with `BTG_ARCH=x86-64-v3`
     (1.24×); SDR vs PyTorch over the whole song 65–68 dB on the loud stems.
   - After the second pass (change 10, made for the live app): 1.9× faster again
     (128 s of audio: 15.9 s before, 8.5 s after).
   - Memory: ~1.4 GB + ~0.5 GB per worker. Default workers: one per physical
     core (12 → 7.5 GB here; 24 workers were no faster and took 13.6 GB),
     capped to half the available memory.
   - CPU target: x86-64-v3 for now (decided). Per-worker memory could be reduced
     further.
2. **Core, no UI:** paths, fsutil, audio_io, project, cache, peaks, beats (stub), render.
   *Done.* Also: the stem cache and the whole separation job (`stem_cache`:
   load → separate → beats → write, atomically), `track` (mute/solo rules),
   `settings` (settings.ini), `timefmt`. The Python tests are ported (except the
   Hugging Face model-cache ones, which belong to milestone 6). Checked against
   real data: a stem cache folder written by the Python app loads, with its
   beat_this grid. Builds default to `BTG_ARCH=x86-64-v3`.
3. **DSP:** stretch, transpose, realtime — checked against reference output of the
   Python implementation.
   *Done.* Same output as the Python implementation: 114–131 dB SDR on five
   pitch/speed/profile cases (`tests/data`, made by `make_stretch_reference.py`;
   the 24-bit references cap it at ~130 dB). FFT: Eigen's (already in the repo;
   no new dependency). Speed: the real-time session renders 6 tracks at +3 st /
   90 % at 26x real time; offline transposition 1.5x faster than the Python app.
   ThreadSanitizer: no races in the session or the offline transposition.
   Not ported: the session's error-reporting test (it monkeypatches the shifter).
   Pitch fractions come from a table (the Python app's `limit_denominator(512)`
   values for -12..12 semitones), checked by a test.
4. **Engine** (PortAudio): mixing, mute/solo, loop, crossfades, count-in.
   *Done.* `engine` ports engine.py: buffers or a StreamSession, 10 ms gain
   ramps and crossfades, sample-accurate loop, deferred seeks, seamless
   setting switches, count-in. The audio callback never destroys sessions or
   large buffers (a graveyard emptied by the control calls) and doesn't
   allocate in the steady state; sessions pre-build their resampling kernel.
   40 tests (the Python ones except two that monkeypatch the shifter), plus a
   real-device check; ThreadSanitizer finds nothing in our code. Underruns are
   counted (`underruns()`). `tools/btg-play` plays a file, stem cache folder or
   project with transpose/speed/loop/metronome/count-in, for listening tests
   (0 underruns on a real song). Cosmetic: alsa-lib prints device-probing
   messages to stderr when PortAudio starts.
5. **UI:** main window, timeline, lanes, cache dialog, settings.
   *Done.* `src/ui` ports ui/*.py (theme, timeline with zoom/pan/bars/loop
   editing, track lanes, cache dialog, main window with every menu, shortcut and
   toolbar control) and `src/app` is the `backing-track-generator` executable.
   Separation runs in a thread (no subprocess: no GIL to avoid); the beat stub
   runs inline, so separated songs get their metronome right away. Dialogs go
   through `Prompts` so tests can script them. 47 UI tests (offscreen), ported
   from test_ui.py except the model-update, failure-injection and fake-beat-job
   tests. Checked end to end: a real song separated in the window (28 s),
   screenshots look like the Python app. The model is looked up in
   $BTG_MODEL_DIR, the app's models/ folder, then an existing Hugging Face
   download (`model_files`); downloading it is milestone 6.
6. **Model download/update**, cache management.
   *Done.* `model_files` talks to the Hub with QtNetwork ($HF_ENDPOINT honoured):
   one API request for the file list and hashes; downloads into a staging
   folder, every file verified (SHA-256 for the weights, git blob hash for the
   yaml), then swapped in as a whole as `models/<model>/` with revision.json, so
   an interrupted or corrupt download never breaks the installed model and
   updates leave no old versions behind. First separation downloads the model
   (progress in the status bar, cancellable); Tracks › Check for separation
   model updates compares hashes (a README change isn't an update) and
   downloads on request; the cache dialog shows the installed version. An
   existing Hugging Face download (the Python app's) is used as is. Tests run
   against a local fake Hub (tests/fake_hub.h); checked against the real Hub
   too (download, verification, separation, update check).
7. **Beat detection:** beat_this in place of the stub.
   *Done.* `torch_checkpoint` reads the official checkpoint (zip, stored
   entries, zip64; the pickle opcodes torch.save uses; tensors with any
   strides/offset; anything else is an error). `beat_this` ports the
   inference: torchaudio's log-mel spectrogram (Slaney mel scale,
   frame-length normalisation), the network (frontend with frequency/time
   attention, 6 RoFormer layers with interleaved rotary embedding, gated
   attention, SumHead), 30 s chunks merged "keep first", minimal peak picking.
   Parity with Python: every stage within float precision on the same input
   (relative error 2–5e-7); the only other difference is the resampler: soxr in
   Python, so beat detection uses its own filter with soxr's response (cutoff
   0.957, 100 zero crossings, Kaiser 12.5), which brings the logits within ~0.3.
   On six songs the Python app had analysed, the same beats and downbeats
   (every one within a frame, none extra). Speed: ~2 s for a 4–5 minute song
   (spectrogram 0.25 s, network ~2 s on 12 threads), vs a few seconds in
   Python. Borderline peaks can still differ (one downbeat in 154 on a test
   song). In the app: a background job (`BeatJob`, cancelled when the tracks
   change) on the sum of the tracks, as the Python app's; the separation job
   detects on the original mix. Tests: the checkpoint reader on a small
   torch.save file, the spectrogram and network against reference output
   (`tests/data/make_beat_reference.py`; the network test needs the checkpoint:
   `$BTG_BEAT_MODEL` or an installed copy), downloads against the fake server,
   UI tests with an injected detector. `tools/btg-beats` runs detection alone
   (and dumps the stages for comparisons).
8. **Packaging** (Linux; Windows later).
   *Done.* `cmake --install` puts the binary, a `.desktop` entry (opens audio
   files; validated), hicolor icons (16–512 px, drawn at build time from the
   in-code icon by `btg-make-icons`) and the docs (README, LICENSE, notices)
   in place; the command-line tools with `BTG_INSTALL_TOOLS=ON`. Help › About
   shows the version and the notices and license, embedded in the binary (Qt
   resources), so they travel with it. `packaging/arch/PKGBUILD` builds the
   source tree into an Arch package (tests run in `check()`; LTO off; Arch's
   hardening flags cost nothing measurable: separation 27.9 s vs 27.7 s).
   README.md: build, install, usage, files, models, tools.
   Then: renamed "Benji's Backing Track Generator", application id
   `eu.beniamino.benjisbtg` (the .desktop, icon and AppStream file names, the
   Wayland app id; `BTG_APP_ID` in CMake, `AppName`/`AppId` in
   `src/ui/app_info.h`). The binary, the app's folders and the file formats
   keep their names (existing caches and settings stay valid). AppStream
   metainfo (validates). An `x86-64-v2`–`v4` build checks
   the CPU before anything else runs (`src/app/cpu_check.cpp`, compiled for
   baseline x86-64) and exits with a message instead of SIGILL (checked
   under `qemu-x86_64 -cpu Nehalem`). `packaging/appimage/build-appimage.sh`:
   AppImage with linuxdeploy + its Qt plugin and appimagetool (pinned, SHA-256
   checked), PortAudio 19.7.0 built ALSA-only (the system one links the JACK
   client, which must not be bundled). Fixed on the way: linuxdeploy's bundled
   strip fails on Arch's libraries (`.relr.dyn`): NO_STRIP; started through
   linuxdeploy's AppRun symlink, Qt 6.12 looks for qt.conf next to the
   symlink and finds no plugins: AppRun is a script; the Qt plugin leaves out
   Wayland's shell integrations: copied in; image format plugins (and Qt
   Pdf/Svg) dropped; appimagetool's AppStream check fails on any warning
   (then: the missing homepage): skipped (`--no-appstream`). 47 MB. The AppDir starts and
   shows its window on headless Weston, both Wayland (xdg-shell) and X11
   (Xwayland). Windows (then): built with MSYS2 UCRT64 (`packaging/windows/build.sh`,
   NSIS installer, per user, beside the Python version; 24 MB) by the
   `Windows (C++)` workflow, which runs the tests with both models, installs,
   starts and uninstalls the program on a clean runner, and publishes a tag
   `cpp-v<version>` as a pre-release (cpp-v0.1.0 published; from 0.3.0, when
   the C++ version replaced the Python one on main, tags `v<version>` and
   normal releases; the Python version is on the `python` branch). Found on the
   way: renders failed on Windows (QTemporaryFile::close() keeps the file
   open, and Windows can't rename an open file); the separation test, skipped
   without the model, had not passed a beat detector since milestone 7.
   Not done: a portable
   AppImage build on an old distribution (the AppImage needs the build
   system's glibc or newer).

## The live app (`src/live`, `backing-track-live`)

Decided with the user (2027-01-01): a second program; LV2 effects first (the
guitarix plugins installed are LV2), VST3 later behind the same `Effect`
interface; a delay of about 6 s for the songs at first, then reduced (see below);
minimum latency for the captured input only. No metronome, no speed change
(impossible live).

- **Streaming separation** (`song_pipeline`): every hop (0.75 s) a 7.8 s segment
  ending at the newest audio is separated; its last 0.75 s are used, with a 50 ms
  crossfade and 0.1 s of later audio as context. The first version took one core
  per segment (4.5 s), with 5 in parallel, for a delay of 7 s. Now all cores work
  on one segment (`third_party/demucs_cpp/src/team.hpp`): ~0.4 s on the Ryzen 9
  7900, and delay = 0.75 + 0.05 + 0.1 + 0.4 + 0.3 of buffers + a margin = 1.9 s.
  - The app measures the computer's speed at the start (1-2 s) and chooses the hop
    and the delay (`tune()`); "auto" in the delay box.
  - The decoder only processes the last 3 s. Against the offline stems (five
    songs) this changes the stems a song really has by about 0.5 dB at most,
    better or worse; nearly silent ones (below -50 dB) get a few dB more residue.
  - The last 0.1 s of a segment are worse (e.g. drums 6-10 dB SDR instead of
    17-22), hence the context; more than that brings nothing.
  - Measured on a separate PipeWire: 1.9 s, no interruptions, also with 12 other
    busy programs; ~4.7 cores and 1.5 GB used (before: ~2.9 cores, 2.6 GB). A
    longer hop would use less processor for more delay (`MinHopS`).
- **Transposition:** the same `StreamShifter`, reading the stems' recent past
  through `ShifterInput`. Mute, solo and volume are applied at the output, not
  before the delay.
- **Volume** (decided with the user): the sink always passes the audio at 100 %
  (`softVolumes`); the volume it shows is tied to the output device's, so the
  volume keys keep working and act at once, on songs and input alike. A sound
  card's volume is set on its active route, as desktops do; other sinks' on the
  node.
- **PipeWire** (`pw_audio`): a stream that is a sink (the default one while
  running), a stream to the output device that never falls back to the default
  (ours: a feedback loop), and a filter for the input linked to the devices'
  ports, all in one `node.group`, so one clock drives them and the delay stays
  constant. The filter adds 0 samples to the input (measured); killing the
  program restores the default output (WirePlumber).
- **LV2** (`lv2_host`): with lilv. Everything plugins do outside the audio callback
  takes one process-wide lock: they share FFTW, whose planner isn't thread-safe
  (guitarix's workers crashed without it). All 115 guitarix/gxplugins effects
  installed pass a processing test. Six effects (amp, cabinet, reverbs) take
  ~20 % of a 64-frame block while separating, without xruns.
- Tested on a separate PipeWire instance with virtual devices, and by the user on
  the real ones.

Next: VST3. The delay could only get much shorter with a GPU or a smaller model.

## Risks

- **Separation speed:** upstream reports ~10 min single-threaded / ~4 min with 4
  threads for a 4-minute song on 16 cores, vs 1–3 min with PyTorch. Measured in
  milestone 1 before going further.
- **Numerical parity** with PyTorch: upstream reports SDR practically identical; checked
  in milestone 1.
