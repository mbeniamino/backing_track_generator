# Benji's Backing Track Generator

A desktop app that turns a song into a backing track: it splits the audio into
instrument/voice tracks, lets you mute, solo, loop, transpose them and change their speed, and
saves the result as a project or renders it to a single audio file.

Application id `eu.beniamino.benjisbtg`. A single native program in C++: no
Python or PyTorch. It replaces the Python version (up to 0.2.0), which is
deprecated and kept on the
[`python` branch](https://github.com/mbeniamino/backing_track_generator/tree/python);
the file formats are the same.

- **Separation** with [Demucs](https://github.com/facebookresearch/demucs)
  (`htdemucs_6s`: vocals, guitar, piano, bass, drums, other), running locally
  on the CPU with code from [demucs.cpp](https://github.com/sevagh/demucs.cpp)
  (about 15-20 s for a 4-minute song on a 12-core CPU). The model is downloaded
  on first use.
- **Transposition** by ±12 semitones, in steps of half a semitone, without changing tempo, and **speed**
  from 50 % to 150 % without changing pitch, with a built-in phase vocoder
  (phase-locked, with sharp transients for drums and formant preservation for
  vocals) that processes the tracks in real time while they play: changes are
  heard within a fraction of a second. Rendering to a file uses the same
  processing offline.
- **Metronome and count-in** from beats detected with a C++ port of
  [beat_this](https://github.com/CPJKU/beat_this): the clicks follow the song's
  actual beats, so tempo drift and tempo changes are tracked.

## Building

Requirements: a C++20 compiler (GCC or Clang), CMake 3.21+, Ninja (or
make), Qt 6.5+ (Core, Network, Widgets), libsndfile, PortAudio. Optional at run
time: `ffmpeg`, to open formats libsndfile can't read (m4a, aac, opus, …).
Eigen, demucs.cpp and the beat_this port are in the source tree.

On Arch Linux: `pacman -S --needed base-devel cmake ninja qt6-base libsndfile portaudio ffmpeg`

On Debian/Ubuntu: `apt install build-essential cmake ninja-build qt6-base-dev libsndfile1-dev portaudio19-dev ffmpeg`

```sh
cmake -S . -B build -G Ninja            # Release by default
cmake --build build
ctest --test-dir build                  # optional: the tests (headless)
./build/src/app/backing-track-generator
```

Options (`-D<name>=<value>`):

| Option | Default | |
|---|---|---|
| `BTG_ARCH` | `x86-64-v3` | CPU target (`-march`). The default needs AVX2 (x86 CPUs since about 2013–2015). `native`: this machine only. Empty: any x86-64 CPU, about 20 % slower separation. On an older CPU, an `x86-64-v2`–`v4` build exits with a message saying so. |
| `BTG_BUILD_LIVE` | `ON` if possible | Build the live app (Linux; see below). |
| `BTG_BUILD_TESTS` | `ON` | Build the tests. |
| `BTG_INSTALL_TOOLS` | `OFF` | Also install the command-line tools (see below). |
| `BTG_DESKTOP_INTEGRATION` | `ON` on Linux | Install the menu entry, icons and AppStream metadata. |

## Installing

```sh
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
sudo cmake --install build              # or: cmake --install build --prefix ~/.local
```

This installs:

```
bin/backing-track-generator
bin/backing-track-live                                         (BTG_BUILD_LIVE=ON)
share/applications/eu.beniamino.benjisbtg.desktop
share/metainfo/eu.beniamino.benjisbtg.metainfo.xml            (AppStream: software centres)
share/icons/hicolor/<size>/apps/eu.beniamino.benjisbtg.png    (16 to 512 px)
share/doc/backing-track-generator/README.md, LICENSE, THIRD_PARTY_NOTICES.md
bin/btg-separate, btg-beats, btg-play                          (BTG_INSTALL_TOOLS=ON)
```

The menu entry opens audio files (it can be chosen in "Open with"). With a
`~/.local` prefix, the menu picks it up once `~/.local/share` is in
`XDG_DATA_DIRS` (it is by default on most desktops).

### Arch Linux package

```sh
cd packaging/arch
makepkg -si                             # builds, runs the tests, installs
```

The PKGBUILD builds the source tree it sits in, with the command-line tools.
`BTG_ARCH= makepkg -si` builds for any x86-64 CPU.

### AppImage

```sh
packaging/appimage/build-appimage.sh            # -> build-appimage/Benjis-Backing-Track-Generator-<version>-x86_64.AppImage
```

A single file that runs on most Linux systems without installing anything
(`chmod +x` it, then run it). The script builds the app and runs the tests,
downloads the AppImage tools at pinned versions (checked against their
SHA-256) into `build-appimage/tools`, and bundles Qt, libsndfile and a
PortAudio built without JACK; audio goes through the system's ALSA library,
so PipeWire and PulseAudio work as for other ALSA programs. It needs, besides
the app's build dependencies, `curl` and the ALSA headers (`alsa-lib` on Arch,
`libasound2-dev` on Debian/Ubuntu). The AppImage needs a glibc at least as new
as the build system's (built on Arch today: glibc 2.44, as even `sinh` and
`atan2f` got new symbol versions there), and libstdc++ from GCC 13 or newer:
for a release, build it on the oldest distribution it should run on.

### Windows

The installer (`BenjisBackingTrackGenerator-<version>-Setup.exe`, on the
[releases page](https://github.com/mbeniamino/backing_track_generator/releases))
installs per user, without administrator rights, next to the Python version
if that is installed. Settings: `%APPDATA%\backing-track-generator-cpp`;
cache and models: `%LOCALAPPDATA%\backing-track-generator-cpp`.

It is built with MSYS2 (UCRT64) by `packaging/windows/build.sh`, which lists
the packages it needs; the `Windows (C++)` GitHub workflow builds it, runs the
tests (with both models), installs, starts and uninstalls it on a clean
Windows, and on a tag `v<version>` publishes it as a release with the notes
from `CHANGELOG.md`.

## Running

```sh
backing-track-generator                 # empty window
backing-track-generator song.mp3        # open a song (separation starts automatically)
backing-track-generator my-project/     # open a saved project
```

## Using it

| Action | How |
|---|---|
| Open a song / project | Ctrl+O / Ctrl+Shift+O, or drop it on the window |
| Separate into tracks | automatic on open; Tracks → Separate (Ctrl+E) if cancelled |
| Play / pause, stop | Space, Home (Stop returns to the loop start while looping) |
| Go to the beginning | Ctrl+Home (Play from there counts in when Count-in is on) |
| Jump | click on a waveform or the ruler (drag on a waveform to scrub); clicking outside the loop clears it |
| Zoom / scroll | mouse wheel on a waveform or the ruler zooms around the pointer; middle-drag, Shift+wheel or a horizontal wheel scrolls; Z shows the whole song again; while playing, the view follows the playhead until you scroll away |
| Mute / solo a track | M / S buttons; Ctrl+click S solos only that track; Ctrl+R resets |
| Track volume | slider in the track header (−∞ to +6 dB); double-click resets to 0 dB |
| Set a loop | drag on the time ruler; drag on the bar numbers to loop whole bars; drag the loop edges on the time ruler to adjust; `[` / `]` set start / end at the playhead (if the playhead is outside the new loop, it jumps to the loop start) |
| Toggle / clear the loop | L / Shift+L |
| Transpose (half a semitone at a time) | toolbar − / + buttons, `+` / `-` keys, `0` to reset |
| Speed (tempo) | toolbar − / + buttons in 5 % steps, `.` / `,` keys, Ctrl+0 to reset; the ruler, loop and beats stay in song time, and the metronome and count-in follow the new tempo |
| Metronome | the top track, muted when a song is opened: unmute it to hear the click (mute / solo / volume like the others); accented on beat 1 |
| Count-in | metronome button in the toolbar or C: one bar of clicks before playback starts, at the tempo where you start |
| Bars | numbered under the time ruler, with bar lines on the waveforms (beat lines too when zoomed in); click a bar number to jump to the start of that bar; drag over the bar numbers to loop those whole bars |
| Fix the beats | Beats menu: double / halve tempo (Ctrl+Shift+↑/↓), bar start one beat earlier / later (Ctrl+Shift+←/→), clicks on the off-beat, reset |
| Save project | Ctrl+S / Ctrl+Shift+S |
| Render to one file | File → Render mix (Ctrl+Shift+E) or Render loop region; WAV, FLAC, MP3 or Ogg |

While looping, Play always starts inside the loop.

Rendering contains exactly what you hear (mute/solo, volume, transposition and speed). If the
mix would clip, it is lowered as a whole instead (the status bar says by how much).

## Files

The app keeps its own folders, separate from the Python app's; projects and
stem folders are in the same format, so they open in either app.

- **Projects** are folders: `project.json` (settings) plus `tracks/*.flac`
  (24-bit, original pitch; usable on their own).
- **Separated stems** are cached in `~/.cache/backing-track-generator-cpp/stems/`
  (about 100–150 MB per song), so reopening a song is instant. Tracks → Manage
  cache lists them (size, last used) and deletes the ones you no longer need.
  The cache has a size limit (5 GB by default, changeable there, or "No limit"):
  after each separation, the songs not used for the longest time are removed
  until it fits; the open song is never removed.
- **Beats** are detected once per song (a few seconds) and stored with the cached
  stems (`beats.json`) and in projects, together with your corrections.
- **Settings**: `~/.config/backing-track-generator-cpp/settings.ini`.
- **Models**, downloaded on first use into `~/.cache/backing-track-generator-cpp/models/`
  and checked against their published hashes:
  - the separation model (`htdemucs_6s/`, 55 MB) from Hugging Face
    (`adefossez/HTDemucs-6s`). Tracks → Check for separation model updates
    downloads a newer version on request.
  - the beat detection model (`beat_this/final0.ckpt`, 81 MB) from JKU Linz, as
    beat_this itself downloads it.

  Copies the Python app already downloaded (Hugging Face cache, torch hub
  cache) are used instead, with no download.

Environment variables: `BTG_MODEL_DIR` (a folder with `htdemucs_6s.yaml` and its
weights) and `BTG_BEAT_MODEL` (a `final0.ckpt`) use those files instead;
`HF_ENDPOINT`, `HF_HOME`, `TORCH_HOME` and `XDG_CACHE_HOME`/`XDG_CONFIG_HOME` are
honoured as usual.

## The live app

`backing-track-live` (Linux with PipeWire and WirePlumber) does the same to
whatever the computer is playing: a browser, a music player, a game. Press
Start (or run `backing-track-live --start`) and the sound of every program goes
through the app, to the output device chosen at the top. Stop, or closing the
window, puts the previous default output back (so does the system, should the
app crash).

- **Output volume:** the slider at the top is the output device's own volume,
  for everything you hear. While the app runs the volume keys set it too: the
  app's sink shows the device's volume, and passes the songs on at full level.
- **What's playing:** mute, solo and volume of each instrument (immediate) and
  transposition by ±12 semitones, in steps of half a semitone. The separated sound comes out about 2 s after
  the player's (on a 12-core CPU; more on slower ones): pausing or skipping is
  heard that much later, and a video's picture is ahead of its sound. *Auto*
  is the shortest delay that is safe for the computer, measured at the start;
  with a shorter one, or if the computer can't keep up, the sound is
  interrupted and the delay grows by itself. Separating keeps about 5 cores
  busy and takes about 1.5 GB of memory (nothing is separated in silence).
- **Your input:** a microphone or instrument, one channel or stereo, through a
  chain of LV2 effects, mixed with the songs in the output device. It doesn't
  go through the separation: the app adds no latency to the sound card's.
  *Block* asks PipeWire for smaller (faster) or larger (safer) blocks, for the
  whole computer while the app runs. *Window* opens a plugin's own window
  (X11, through XWayland on Wayland), *Controls* lists all its controls, and
  files such as Neural Amp Modeler's models.

Programs set to a specific output device, instead of the default one, don't go
through the app. Settings and effects are kept in
`~/.config/backing-track-generator-cpp/live.json`.

It is built if the development files of PipeWire (1.0+), lilv, LV2 and X11 are
there (`BTG_BUILD_LIVE`); on Arch: `pacman -S --needed libpipewire lilv lv2 libx11`,
on Debian/Ubuntu: `apt install libpipewire-0.3-dev liblilv-dev lv2-dev libx11-dev`.
It is not in the AppImage.

## Command-line tools

Built with the app (installed with `BTG_INSTALL_TOOLS=ON`), for testing and benchmarks:

```sh
btg-separate song.flac out/                    # stems + manifest.json (the stem cache format)
btg-beats song.flac                            # beats in seconds ("*": downbeats), tempo
btg-play song.flac --semitones 3 --speed 90 --metronome
btg-play ~/.cache/backing-track-generator-cpp/stems/<song>/ --solo vocals --loop 30,45
```

`--help` lists each tool's options.

## Development

```sh
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build
```

Some tests need the models and skip without them: `test_separation`
(`BTG_MODEL_DIR=<folder>`) and part of `test_beat_this` (`BTG_BEAT_MODEL=<file>`,
or an installed copy). Reference data from the Python implementation is made by
the scripts in `tests/data/`.

See `PLAN.md` for the design, the decisions and the measurements, and
`third_party/*/README.md` for what was taken from demucs.cpp and Eigen and how it
was changed.

## License

MIT — see [LICENSE](LICENSE). Third-party code and models:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (also in Help → About).
