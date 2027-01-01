#!/bin/bash
# Builds Benji's Backing Track Generator as an AppImage, from the source tree
# this script is in:
#
#   packaging/appimage/build-appimage.sh [BUILD_DIR]      (default: build-appimage)
#
# Output: BUILD_DIR/Benjis-Backing-Track-Generator-<version>-x86_64.AppImage
# (and BUILD_DIR/build.log, everything the script printed)
#
# Needs the build dependencies of the app (README.md), curl and the PortAudio
# build tools (a C compiler, make, the ALSA headers). The AppImage tools
# (linuxdeploy, its Qt plugin, appimagetool and the AppImage runtime) are
# downloaded at pinned versions into BUILD_DIR/tools and checked against
# their SHA-256 hashes; nothing is installed on the system.
#
# The AppImage contains the app with Qt, libsndfile and their libraries. Not
# bundled, taken from the system as usual: glibc, libstdc++, the graphics
# stack and libasound (ALSA, which reaches PipeWire or PulseAudio through the
# system's ALSA configuration). PortAudio is built here without JACK, as the
# system's copy links the JACK client library, which must not be bundled.
#
# The AppImage runs on systems with a glibc at least as new as the build
# system's: build on the oldest system it has to run on.
#
# Environment: BTG_ARCH (CPU target, as in CMake; default x86-64-v3),
# QMAKE (Qt's qmake; default qmake6 or qmake), JOBS.

set -euo pipefail

src=$(cd "$(dirname "$0")/../.." && pwd)
build=$(mkdir -p "${1:-$src/build-appimage}" && cd "${1:-$src/build-appimage}" && pwd)
tools=$build/tools
jobs=${JOBS:-$(nproc)}
app_id=eu.beniamino.benjisbtg
version=$(sed -n 's/^project(backing_track_generator VERSION \([0-9.]*\).*/\1/p' "$src/CMakeLists.txt")
output=$build/Benjis-Backing-Track-Generator-$version-x86_64.AppImage
exec > >(tee "$build/build.log") 2>&1
trap 'echo "error: failed (line $LINENO); full output in $build/build.log"' ERR

# --- pinned downloads --------------------------------------------------------

fetch() { # URL FILE SHA256
    if [ ! -f "$tools/$2" ] || ! echo "$3  $tools/$2" | sha256sum -c --status; then
        echo "Downloading $2"
        curl -fsSL --retry 3 -o "$tools/$2.part" "$1"
        if ! echo "$3  $tools/$2.part" | sha256sum -c --status; then
            echo "error: $2 does not match its pinned SHA-256" >&2
            rm -f "$tools/$2.part"
            exit 1
        fi
        mv "$tools/$2.part" "$tools/$2"
    fi
}

mkdir -p "$tools"
fetch https://github.com/linuxdeploy/linuxdeploy/releases/download/1-alpha-20251107-1/linuxdeploy-x86_64.AppImage \
    linuxdeploy-x86_64.AppImage c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d
fetch https://github.com/linuxdeploy/linuxdeploy-plugin-qt/releases/download/1-alpha-20250213-1/linuxdeploy-plugin-qt-x86_64.AppImage \
    linuxdeploy-plugin-qt-x86_64.AppImage 15106be885c1c48a021198e7e1e9a48ce9d02a86dd0a1848f00bdbf3c1c92724
fetch https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage \
    appimagetool-x86_64.AppImage ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
fetch https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 \
    runtime-x86_64 2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
fetch https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz \
    pa_stable_v190700_20210406.tgz 47efbf42c77c19a05d22e627d42873e991ec0c1357219c0d74ce6a2948cb2def
chmod +x "$tools"/*.AppImage
# The tools are AppImages themselves: run them without FUSE (works in containers too).
export APPIMAGE_EXTRACT_AND_RUN=1

# --- PortAudio, ALSA only ----------------------------------------------------

pa=$build/portaudio
if [ ! -f "$pa/lib/pkgconfig/portaudio-2.0.pc" ]; then
    echo "Building PortAudio (ALSA only)"
    rm -rf "$build/portaudio-src"
    mkdir -p "$build/portaudio-src"
    tar -xzf "$tools/pa_stable_v190700_20210406.tgz" -C "$build/portaudio-src" --strip-components=1
    (cd "$build/portaudio-src" &&
        ./configure --prefix="$pa" --with-alsa --without-jack --without-oss --disable-static >/dev/null &&
        make -j"$jobs" >/dev/null &&
        make install >/dev/null)
fi

# --- the app -----------------------------------------------------------------

PKG_CONFIG_PATH=$pa/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
export PKG_CONFIG_PATH
cmake -S "$src" -B "$build/app" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr \
    -DBTG_ARCH="${BTG_ARCH-x86-64-v3}" \
    -DBTG_BUILD_LIVE=OFF `# it needs the system's own PipeWire and LV2 plugins` \
    -DBTG_DESKTOP_INTEGRATION=ON
cmake --build "$build/app" -j"$jobs"
LD_LIBRARY_PATH=$pa/lib ctest --test-dir "$build/app" --output-on-failure -j"$jobs"

appdir=$build/AppDir
rm -rf "$appdir"
DESTDIR=$appdir cmake --install "$build/app" --strip >/dev/null

# --- bundle and pack ---------------------------------------------------------

qmake=${QMAKE:-$(command -v qmake6 || command -v qmake)}
plugins=$("$qmake" -query QT_INSTALL_PLUGINS)
# The Wayland platform plugin (its name changed in Qt 6.10), besides X11's.
if [ -f "$plugins/platforms/libqwayland.so" ]; then
    wayland=libqwayland.so
else
    wayland=libqwayland-generic.so
fi
# Its shell, decoration and graphics plugins, which linuxdeploy-plugin-qt
# leaves out (without xdg-shell, no window opens on Wayland). Copied before
# linuxdeploy runs, which then bundles their dependencies too.
for dir in wayland-shell-integration wayland-decoration-client wayland-graphics-integration-client; do
    if [ -d "$plugins/$dir" ]; then
        mkdir -p "$appdir/usr/plugins/$dir"
        cp "$plugins/$dir"/*.so "$appdir/usr/plugins/$dir/"
    fi
done

# NO_STRIP: linuxdeploy's own strip is older than the system's and fails on
# libraries linked with newer binutils (".relr.dyn"); distribution libraries
# are stripped already, and the app was stripped on install above.
NO_STRIP=1 QMAKE=$qmake EXTRA_PLATFORM_PLUGINS=$wayland \
LD_LIBRARY_PATH=$pa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
    "$tools/linuxdeploy-x86_64.AppImage" --appdir "$appdir" \
    --executable "$appdir/usr/bin/backing-track-generator" \
    --desktop-file "$appdir/usr/share/applications/$app_id.desktop" \
    --icon-file "$appdir/usr/share/icons/hicolor/256x256/apps/$app_id.png" \
    --plugin qt

# Image format plugins: the app reads no images (its icons are drawn in code,
# PNG support is built into Qt), and they bring Qt Pdf and Qt Svg along.
rm -rf "$appdir/usr/plugins/imageformats"
rm -f "$appdir/usr/lib/libQt6Pdf.so"* "$appdir/usr/lib/libQt6Svg.so"*

# AppRun: a script, not linuxdeploy's symlink to the binary. Started through a
# symlink, Qt (6.12) takes the symlink's folder as the application's and
# misses qt.conf, so it finds none of its plugins. (The hook linuxdeploy-plugin-qt
# writes only selects a GTK theme plugin that is not bundled: dropped.)
rm -rf "$appdir/AppRun" "$appdir/AppRun.wrapped" "$appdir/apprun-hooks"
cat > "$appdir/AppRun" <<'APPRUN'
#!/bin/sh
here=$(dirname "$(readlink -f "$0")")
exec "$here/usr/bin/backing-track-generator" "$@"
APPRUN
chmod +x "$appdir/AppRun"

# Never bundle these: they must match the system (sound server, audio drivers).
for lib in libjack libpipewire libpulse; do
    if ls "$appdir/usr/lib/$lib".so* >/dev/null 2>&1; then
        echo "error: $lib was bundled" >&2
        exit 1
    fi
done

# Every bundled binary must find its libraries (in the AppDir or the system).
missing=$(find "$appdir/usr" -type f \( -name '*.so*' -o -path '*/bin/*' \) -exec ldd {} + 2>/dev/null | grep 'not found' | sort -u || true)
if [ -n "$missing" ]; then
    echo "error: unresolved libraries:" >&2
    echo "$missing" >&2
    exit 1
fi

# --no-appstream: the AppStream file is validated in the source tree
# (appimagetool's check fails on any warning, even informational ones).
ARCH=x86_64 VERSION=$version "$tools/appimagetool-x86_64.AppImage" --no-appstream \
    --runtime-file "$tools/runtime-x86_64" "$appdir" "$output"

echo "Built $output"
