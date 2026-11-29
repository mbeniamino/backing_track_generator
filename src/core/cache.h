#pragma once

#include <QDateTime>
#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>
#include <vector>

namespace btg::cache {

// Inspecting and cleaning the cache of separated stems (stem_cache.h).

struct CachedSong
{
    QString path;
    QString source; // original file name
    QString model;
    qint64 size = 0; // bytes
    QDateTime lastUsed;
};

// Cached separations, most recently used first. `root` defaults to stemCacheRoot().
std::vector<CachedSong> listCachedSongs(const QString &root = {});

// Temporary folders left by an interrupted separation or write (only safe to
// delete while no separation is running).
QStringList leftovers(const QString &root = {});

// Delete cache folders; returns the bytes freed.
qint64 deletePaths(const QStringList &paths);

// Songs to delete so the cached separations fit in `limit` bytes: least
// recently used first, never anything in `keep` (e.g. the open song).
// nullopt means no limit.
std::vector<CachedSong> planLimit(std::optional<qint64> limit, const QSet<QString> &keep = {},
                                  const QString &root = {});

// Delete what planLimit() selects; returns it.
std::vector<CachedSong> enforceLimit(std::optional<qint64> limit, const QSet<QString> &keep = {},
                                     const QString &root = {});

QString formatSize(qint64 bytes);

} // namespace btg::cache
