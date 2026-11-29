#pragma once

#include <QString>

namespace btg::paths {

// Per-user folders, following each platform's convention:
// - Linux and others: $XDG_CONFIG_HOME (~/.config) and $XDG_CACHE_HOME (~/.cache);
// - Windows: %APPDATA% for settings, %LOCALAPPDATA% for caches.
// The XDG variables win on every platform when set, so tests (and users) can
// redirect both folders the same way everywhere.

inline const QString AppDir = QStringLiteral("backing-track-generator-cpp");

QString configDir();
QString cacheDir();

} // namespace btg::paths
