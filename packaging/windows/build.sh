#!/usr/bin/env bash
# Builds the Windows installer, on Windows, in an MSYS2 UCRT64 shell:
#
#   pacman -S --needed mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,pkgconf,qt6-base,libsndfile,portaudio,nsis}
#   packaging/windows/build.sh [BUILD_DIR]          (default: build-windows)
#
# Output: BUILD_DIR/BenjisBackingTrackGenerator-<version>-Setup.exe
#
# Builds the app and runs the tests (BTG_MODEL_DIR / BTG_BEAT_MODEL, when set,
# enable the model tests), then gathers the program with everything it needs
# into BUILD_DIR/stage: Qt's DLLs and plugins, libsndfile, PortAudio and the
# libraries they use, the GCC runtime; and packs that folder with NSIS.
#
# Environment: BTG_ARCH (CPU target, as in CMake; default x86-64-v3), JOBS.

set -euo pipefail

src=$(cd "$(dirname "$0")/../.." && pwd)
build=$(mkdir -p "${1:-$src/build-windows}" && cd "${1:-$src/build-windows}" && pwd)
jobs=${JOBS:-$(nproc)}
version=$(sed -n 's/^project(backing_track_generator VERSION \([0-9.]*\).*/\1/p' "$src/CMakeLists.txt")
prefix=${MINGW_PREFIX:?run this in an MSYS2 UCRT64 (or MINGW64/CLANG64) shell}

log() { printf '\033[1m==> %s\033[0m\n' "$*"; }

# --- build and test ----------------------------------------------------------

log "Building"
cmake -S "$src" -B "$build/app" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBTG_ARCH="${BTG_ARCH-x86-64-v3}"
cmake --build "$build/app" -j"$jobs"

log "Testing"
QT_QPA_PLATFORM=offscreen ctest --test-dir "$build/app" --output-on-failure -j"$jobs"

# --- the program folder ------------------------------------------------------

log "Gathering the program and its libraries"
stage=$build/stage
rm -rf "$stage"
mkdir -p "$stage"
cp "$build/app/src/app/backing-track-generator.exe" "$build/app/src/app/app.ico" "$stage/"
# Text files for Notepad: CRLF line ends.
sed 's/$/\r/' "$src/LICENSE" > "$stage/LICENSE.txt"
sed 's/$/\r/' "$src/THIRD_PARTY_NOTICES.md" > "$stage/THIRD_PARTY_NOTICES.txt"

# Qt plugins: the Windows platform, the Windows 11 / Vista style, and the TLS
# backend on Windows' own TLS (Schannel: no OpenSSL to ship) for the model
# downloads. Found through qt.conf.
qtplugins=$prefix/share/qt6/plugins
mkdir -p "$stage/plugins"
for p in platforms/qwindows.dll styles/qmodernwindowsstyle.dll tls/qschannelbackend.dll; do
    if [[ -f $qtplugins/$p ]]; then
        mkdir -p "$stage/plugins/$(dirname "$p")"
        cp "$qtplugins/$p" "$stage/plugins/$p"
    elif [[ $p == platforms/* || $p == tls/* ]]; then
        echo "error: Qt plugin $p not found in $qtplugins" >&2
        exit 1
    fi
done
printf '[Paths]\r\nPrefix = .\r\nPlugins = plugins\r\n' > "$stage/qt.conf"

# Every DLL the program and the plugins load from the MSYS2 prefix (not the
# system's own), until nothing new turns up.
prefix_win=$(cygpath -u "$prefix")
while :; do
    added=0
    while read -r dll; do
        name=$(basename "$dll")
        if [[ ! -f $stage/$name ]]; then
            cp "$dll" "$stage/"
            added=1
        fi
    done < <(find "$stage" -iname '*.dll' -o -iname '*.exe' | while read -r f; do
                 ldd "$f" | awk -v p="$prefix_win/" 'index($3, p) == 1 { print $3 }'
             done | sort -u)
    [[ $added == 0 ]] && break
done
ls "$stage"

# (Whether the folder is complete is checked by starting the installed program
# on a Windows without MSYS2: the CI's test-installer job.)

# --- installer ---------------------------------------------------------------

log "Running NSIS"
setup=$build/BenjisBackingTrackGenerator-$version-Setup.exe
makensis=$(command -v makensis || echo "/c/Program Files (x86)/NSIS/makensis.exe")
"$makensis" -V2 -DVERSION="$version" -DSTAGE="$(cygpath -w "$stage")" -DOUTFILE="$(cygpath -w "$setup")" \
    "$(cygpath -w "$src/packaging/windows/installer.nsi")"
log "Done: $setup ($(du -h "$setup" | cut -f1))"
