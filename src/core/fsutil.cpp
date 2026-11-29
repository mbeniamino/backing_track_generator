#include "fsutil.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QTemporaryDir>

#include <chrono>
#include <thread>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace btg::fs {

namespace {

#ifndef _WIN32
// Reading the umask means setting it: done once, at startup, before any
// worker threads create files.
const mode_t Umask = [] {
    const mode_t m = ::umask(0022);
    ::umask(m);
    return m;
}();
#endif

// A fresh, empty path next to `dest` for a temporary folder ("<prefix><name>-XXXXXX").
QString makeTempDir(const QString &dest, const QString &prefix)
{
    const QFileInfo fi(dest);
    QTemporaryDir tmp(fi.absoluteDir().filePath(prefix + fi.fileName() + QStringLiteral("-XXXXXX")));
    if (!tmp.isValid())
        throw FsError(QStringLiteral("Could not create a folder in %1: %2")
                          .arg(QDir::toNativeSeparators(fi.absolutePath()), tmp.errorString()));
    tmp.setAutoRemove(false);
    return tmp.path();
}

} // namespace

std::filesystem::path toPath(const QString &path)
{
#ifdef _WIN32
    return std::filesystem::path(path.toStdWString());
#else
    return std::filesystem::path(QFile::encodeName(path).toStdString());
#endif
}

void replace(const QString &src, const QString &dst)
{
#ifdef _WIN32
    constexpr int retries[] = {50, 100, 200, 300, 400};
#else
    constexpr int retries[] = {0};
#endif
    std::error_code ec;
    for (int delay : retries) {
        std::filesystem::rename(toPath(src), toPath(dst), ec);
        if (!ec)
            return;
        if (ec != std::errc::permission_denied || delay == 0)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    }
    if (ec)
        throw FsError(QStringLiteral("Could not move %1 to %2: %3")
                          .arg(QDir::toNativeSeparators(src), QDir::toNativeSeparators(dst),
                               QString::fromLocal8Bit(ec.message().c_str())));
}

void setDefaultMode([[maybe_unused]] const QString &path, [[maybe_unused]] bool isDir)
{
#ifndef _WIN32
    ::chmod(QFile::encodeName(path).constData(), (isDir ? 0777 : 0666) & ~Umask);
#endif
}

void writeFileAtomic(const QString &path, const QByteArray &data)
{
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly) || f.write(data) != data.size() || !f.commit())
        throw FsError(QStringLiteral("Could not write %1: %2").arg(QDir::toNativeSeparators(path), f.errorString()));
}

qint64 dirSize(const QString &path)
{
    qint64 total = 0;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(toPath(path), ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec) && !it->is_symlink(ec))
            total += qint64(it->file_size(ec));
    }
    return total;
}

StagedDir::StagedDir(const QString &dest) : m_dest(QFileInfo(dest).absoluteFilePath())
{
    if (!QDir().mkpath(QFileInfo(m_dest).absolutePath()))
        throw FsError(QStringLiteral("Could not create %1").arg(QDir::toNativeSeparators(QFileInfo(m_dest).absolutePath())));
    m_tmp = makeTempDir(m_dest, QStringLiteral(".tmp-"));
    setDefaultMode(m_tmp, true);
}

StagedDir::~StagedDir()
{
    if (!m_done)
        QDir(m_tmp).removeRecursively();
}

QString StagedDir::filePath(const QString &name) const
{
    return QDir(m_tmp).filePath(name);
}

void StagedDir::commit()
{
    QString old;
    if (QFileInfo::exists(m_dest)) {
        old = makeTempDir(m_dest, QStringLiteral(".old-"));
        QDir().rmdir(old);
        replace(m_dest, old);
    }
    try {
        replace(m_tmp, m_dest);
    } catch (...) {
        if (!old.isEmpty())
            replace(old, m_dest); // put the old one back
        throw;
    }
    m_done = true;
    if (!old.isEmpty())
        QDir(old).removeRecursively();
}

} // namespace btg::fs
