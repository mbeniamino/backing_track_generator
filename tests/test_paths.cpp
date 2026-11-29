#include "fsutil.h"
#include "paths.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QTest>

#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace btg;

namespace {

void touch(const QString &path, const QByteArray &data = {})
{
    QFile f(path);
    QVERIFY(f.open(QIODevice::WriteOnly));
    f.write(data);
}

QByteArray readAll(const QString &path)
{
    QFile f(path);
    return f.open(QIODevice::ReadOnly) ? f.readAll() : QByteArray();
}

#ifndef _WIN32
int mode(const QString &path)
{
    struct stat st{};
    ::stat(QFile::encodeName(path).constData(), &st);
    return int(st.st_mode & 07777);
}
#endif

} // namespace

class TestPaths : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void xdgVariablesWin()
    {
        QTemporaryDir tmp;
        qputenv("XDG_CONFIG_HOME", tmp.filePath(QStringLiteral("c")).toLocal8Bit());
        qputenv("XDG_CACHE_HOME", tmp.filePath(QStringLiteral("k")).toLocal8Bit());
        QCOMPARE(paths::configDir(), tmp.filePath(QStringLiteral("c/")) + paths::AppDir);
        QCOMPARE(paths::cacheDir(), tmp.filePath(QStringLiteral("k/")) + paths::AppDir);
    }

    void defaults()
    {
        qunsetenv("XDG_CONFIG_HOME");
        qunsetenv("XDG_CACHE_HOME");
#ifndef _WIN32
        QCOMPARE(paths::configDir(), QDir::home().filePath(QStringLiteral(".config/")) + paths::AppDir);
        QCOMPARE(paths::cacheDir(), QDir::home().filePath(QStringLiteral(".cache/")) + paths::AppDir);
#endif
        // Its own folders, not the Python app's.
        QVERIFY(paths::cacheDir().endsWith(QStringLiteral("backing-track-generator-cpp")));
    }

    void replaceOverwrites()
    {
        QTemporaryDir tmp;
        touch(tmp.filePath(QStringLiteral("a")), "new");
        touch(tmp.filePath(QStringLiteral("b")), "old");
        fs::replace(tmp.filePath(QStringLiteral("a")), tmp.filePath(QStringLiteral("b")));
        QCOMPARE(readAll(tmp.filePath(QStringLiteral("b"))), QByteArray("new"));
        QVERIFY(!QFile::exists(tmp.filePath(QStringLiteral("a"))));
        QVERIFY_THROWS_EXCEPTION(fs::FsError, fs::replace(tmp.filePath(QStringLiteral("missing")),
                                                          tmp.filePath(QStringLiteral("b"))));
    }

    void stagedDirReplacesOrLeavesUntouched()
    {
        QTemporaryDir tmp;
        const QString dest = tmp.filePath(QStringLiteral("project"));
        {
            fs::StagedDir s(dest);
            touch(s.filePath(QStringLiteral("one")));
            s.commit();
        }
        QVERIFY(QFile::exists(dest + QStringLiteral("/one")));
        {
            fs::StagedDir s(dest);
            touch(s.filePath(QStringLiteral("two")));
            s.commit();
        }
        QVERIFY(!QFile::exists(dest + QStringLiteral("/one")));
        QVERIFY(QFile::exists(dest + QStringLiteral("/two")));
        try {
            fs::StagedDir s(dest);
            touch(s.filePath(QStringLiteral("three")));
            throw std::runtime_error("fail");
        } catch (const std::runtime_error &) {
        }
        QVERIFY(QFile::exists(dest + QStringLiteral("/two")));
        QVERIFY(!QFile::exists(dest + QStringLiteral("/three")));
        // no .tmp-* / .old-* left over
        QCOMPARE(QDir(tmp.path()).entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden),
                 QStringList{QStringLiteral("project")});
    }

#ifndef _WIN32
    void atomicWritesGetDefaultPermissions()
    {
        QTemporaryDir tmp;
        touch(tmp.filePath(QStringLiteral("plain")));
        QVERIFY(QDir(tmp.path()).mkdir(QStringLiteral("plain-dir")));
        fs::writeFileAtomic(tmp.filePath(QStringLiteral("settings.json")), "{}");
        {
            fs::StagedDir s(tmp.filePath(QStringLiteral("project")));
            touch(s.filePath(QStringLiteral("a.txt")));
            s.commit();
        }
        QCOMPARE(mode(tmp.filePath(QStringLiteral("settings.json"))), mode(tmp.filePath(QStringLiteral("plain"))));
        QCOMPARE(mode(tmp.filePath(QStringLiteral("project"))), mode(tmp.filePath(QStringLiteral("plain-dir"))));
    }
#endif

    void dirSize()
    {
        QTemporaryDir tmp;
        QDir(tmp.path()).mkpath(QStringLiteral("a/b"));
        touch(tmp.filePath(QStringLiteral("a/x")), QByteArray(100, 'x'));
        touch(tmp.filePath(QStringLiteral("a/b/y")), QByteArray(50, 'y'));
        QCOMPARE(fs::dirSize(tmp.filePath(QStringLiteral("a"))), qint64(150));
    }
};

QTEST_GUILESS_MAIN(TestPaths)
#include "test_paths.moc"
