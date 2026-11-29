#include "cache.h"

#include "fsutil.h"
#include "stem_cache.h"

#include <QDir>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>

namespace btg::cache {

namespace {

QString rootOr(const QString &root)
{
    return QFileInfo(root.isEmpty() ? stemCacheRoot() : root).absoluteFilePath();
}

} // namespace

std::vector<CachedSong> listCachedSongs(const QString &root)
{
    std::vector<CachedSong> songs;
    const QDir dir(rootOr(root));
    for (const QFileInfo &d : dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::Hidden)) {
        const QFileInfo manifest(QDir(d.absoluteFilePath()).filePath(ManifestFile));
        if (d.fileName().startsWith(QLatin1Char('.')) || !manifest.isFile())
            continue;
        QJsonObject meta;
        QFile f(manifest.absoluteFilePath());
        if (f.open(QIODevice::ReadOnly))
            meta = QJsonDocument::fromJson(f.readAll()).object();
        CachedSong s;
        s.path = d.absoluteFilePath();
        s.source = meta.value(QLatin1String("source")).toString(d.fileName());
        if (s.source.isEmpty())
            s.source = d.fileName();
        s.model = meta.value(QLatin1String("model")).toString(QStringLiteral("?"));
        s.size = fs::dirSize(s.path);
        s.lastUsed = manifest.lastModified(); // loadStems() touches the manifest
        songs.push_back(std::move(s));
    }
    std::stable_sort(songs.begin(), songs.end(),
                     [](const CachedSong &a, const CachedSong &b) { return a.lastUsed > b.lastUsed; });
    return songs;
}

QStringList leftovers(const QString &root)
{
    QStringList out;
    const QDir dir(rootOr(root));
    for (const QFileInfo &d : dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::Hidden, QDir::Name))
        if (d.fileName().startsWith(QLatin1String(".tmp-")) || d.fileName().startsWith(QLatin1String(".old-")))
            out << d.absoluteFilePath();
    return out;
}

qint64 deletePaths(const QStringList &paths)
{
    qint64 freed = 0;
    for (const QString &p : paths) {
        if (QFileInfo(p).isDir()) {
            freed += fs::dirSize(p);
            QDir(p).removeRecursively();
        }
    }
    return freed;
}

std::vector<CachedSong> planLimit(std::optional<qint64> limit, const QSet<QString> &keep, const QString &root)
{
    std::vector<CachedSong> remove;
    if (!limit)
        return remove;
    QSet<QString> kept;
    for (const QString &k : keep)
        kept.insert(QFileInfo(k).absoluteFilePath());
    const std::vector<CachedSong> songs = listCachedSongs(root); // most recent first
    qint64 total = 0;
    for (const CachedSong &s : songs)
        total += s.size;
    for (auto it = songs.rbegin(); it != songs.rend() && total > *limit; ++it) { // oldest first
        if (kept.contains(it->path))
            continue;
        remove.push_back(*it);
        total -= it->size;
    }
    return remove;
}

std::vector<CachedSong> enforceLimit(std::optional<qint64> limit, const QSet<QString> &keep, const QString &root)
{
    std::vector<CachedSong> remove = planLimit(limit, keep, root);
    QStringList paths;
    for (const CachedSong &s : remove)
        paths << s.path;
    deletePaths(paths);
    return remove;
}

QString formatSize(qint64 bytes)
{
    if (bytes < 1024)
        return QStringLiteral("%1 B").arg(bytes);
    double n = double(bytes) / 1024;
    for (const char *unit : {"KB", "MB"}) {
        if (n < 1024)
            return QStringLiteral("%1 %2").arg(n, 0, 'f', 1).arg(QLatin1String(unit));
        n /= 1024;
    }
    return QStringLiteral("%1 GB").arg(n, 0, 'f', 1);
}

} // namespace btg::cache
