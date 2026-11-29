#pragma once

#include "errors.h"

#include <QByteArray>
#include <QString>

#include <filesystem>

namespace btg::fs {

class FsError : public Error
{
public:
    using Error::Error;
};

std::filesystem::path toPath(const QString &path);

// Rename `src` to `dst`, replacing it. On Windows a rename fails while another
// process (antivirus, indexer, media player) briefly holds a file open: this
// retries for up to ~1 s. Throws FsError.
void replace(const QString &src, const QString &dst);

// Give `path` the permissions a plain create would have (0666 / 0777 minus the
// umask): temporary files and folders are created private (0600 / 0700), and
// that would survive the rename into place. No-op on Windows.
void setDefaultMode(const QString &path, bool isDir = false);

// Write a file atomically (temporary file next to it, then rename).
void writeFileAtomic(const QString &path, const QByteArray &data);

// Total size of the regular files under `path` (symlinks not followed).
qint64 dirSize(const QString &path);

// A temporary folder next to `dest`. commit() makes it `dest` (replacing an
// existing one); without commit() (e.g. an exception) it is removed and `dest`
// is untouched. The swap is two renames: a crash leaves the old or the new
// folder in place, plus at most a stray .old-* / .tmp-* sibling.
class StagedDir
{
public:
    explicit StagedDir(const QString &dest);
    ~StagedDir();
    StagedDir(const StagedDir &) = delete;
    StagedDir &operator=(const StagedDir &) = delete;

    const QString &path() const { return m_tmp; }
    QString filePath(const QString &name) const;
    void commit();

private:
    QString m_dest;
    QString m_tmp;
    bool m_done = false;
};

} // namespace btg::fs
