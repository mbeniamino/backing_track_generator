#include "paths.h"

#include <QDir>

namespace btg::paths {

namespace {

QString base(const char *xdgVar, [[maybe_unused]] const char *windowsVar, const char *fallback)
{
    QString value = qEnvironmentVariable(xdgVar);
#ifdef _WIN32
    if (value.isEmpty())
        value = qEnvironmentVariable(windowsVar);
#endif
    return value.isEmpty() ? QDir::home().filePath(QString::fromLatin1(fallback)) : value;
}

} // namespace

QString configDir()
{
    return QDir(base("XDG_CONFIG_HOME", "APPDATA", ".config")).filePath(AppDir);
}

QString cacheDir()
{
    return QDir(base("XDG_CACHE_HOME", "LOCALAPPDATA", ".cache")).filePath(AppDir);
}

} // namespace btg::paths
