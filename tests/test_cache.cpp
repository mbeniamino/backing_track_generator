#include "cache.h"
#include "fsutil.h"
#include "stem_cache.h"

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QTest>

#include <chrono>
#include <filesystem>

using namespace btg;

namespace {

constexpr int SR = 44100;

Stem stem(const QString &name, float value, std::size_t frames = 1000)
{
    Stem s{name, AudioBuffer(frames, SR)};
    std::fill(s.audio.samples.begin(), s.audio.samples.end(), value);
    return s;
}

void setMtime(const QString &path, double secondsAgo)
{
    std::filesystem::last_write_time(
        fs::toPath(path), std::filesystem::file_time_type::clock::now() -
                              std::chrono::duration_cast<std::filesystem::file_time_type::duration>(
                                  std::chrono::duration<double>(secondsAgo)));
}

} // namespace

class TestCache : public QObject
{
    Q_OBJECT

    QTemporaryDir m_tmp;

    // A cached separation of a fake song whose content is its name.
    QString cacheSong(const QString &name, std::size_t frames = 1000)
    {
        const QString src = m_tmp.filePath(name);
        QFile f(src);
        if (!f.open(QIODevice::WriteOnly))
            qFatal("cannot write %s", qPrintable(src));
        f.write(name.toUtf8());
        f.close();
        const QString d = cacheDirFor(src);
        writeStems(d, {stem(QStringLiteral("bass"), 0.0f, frames)}, SR, name, QStringLiteral("htdemucs_6s"));
        return d;
    }

private Q_SLOTS:
    void init()
    {
        QVERIFY(m_tmp.isValid());
        QDir(m_tmp.path()).removeRecursively();
        QDir().mkpath(m_tmp.path());
        qputenv("XDG_CACHE_HOME", m_tmp.filePath(QStringLiteral("xdg")).toLocal8Bit());
    }

    // ----- stem cache -------------------------------------------------------------

    void writeLoadRoundtripRestoresHotStems()
    {
        const QString d = m_tmp.filePath(QStringLiteral("abc-model"));
        writeStems(d, {stem(QStringLiteral("drums"), 0.25f), stem(QStringLiteral("vocals"), 1.6f),
                       stem(QStringLiteral("bass"), -0.5f)},
                   SR, QStringLiteral("song.mp3"), QStringLiteral("m"));
        QVERIFY(isCached(d));
        const LoadedStems loaded = loadStems(d);
        QCOMPARE(loaded.sampleRate, SR);
        QStringList names;
        for (const Stem &s : loaded.stems)
            names << s.name;
        QCOMPARE(names, (QStringList{QStringLiteral("vocals"), QStringLiteral("bass"), QStringLiteral("drums")}));
        const float expected[] = {1.6f, -0.5f, 0.25f}; // >1.0 survives FLAC
        for (int i = 0; i < 3; ++i)
            for (float v : loaded.stems[i].audio.samples)
                QVERIFY(std::abs(v - expected[i]) < 1e-4f);
        QFile mf(QDir(d).filePath(ManifestFile));
        QVERIFY(mf.open(QIODevice::ReadOnly));
        const QJsonObject m = QJsonDocument::fromJson(mf.readAll()).object();
        QCOMPARE(m.value(QStringLiteral("source")).toString(), QStringLiteral("song.mp3"));
        QCOMPARE(m.value(QStringLiteral("model")).toString(), QStringLiteral("m"));
    }

    void writeReplacesExisting()
    {
        const QString d = m_tmp.filePath(QStringLiteral("x"));
        writeStems(d, {stem(QStringLiteral("drums"), 0.1f)}, SR, QStringLiteral("a"), QStringLiteral("m"));
        writeStems(d, {stem(QStringLiteral("bass"), 0.1f)}, SR, QStringLiteral("a"), QStringLiteral("m"),
                   stubBeats(AudioBuffer(5 * SR, SR)));
        QCOMPARE(QDir(d).entryList(QDir::Files, QDir::Name),
                 (QStringList{QStringLiteral("bass.flac"), BeatsFileName, ManifestFile}));
        QVERIFY(readBeatsFile(QDir(d).filePath(BeatsFileName)));
    }

    void sortUnknownStemsLast()
    {
        std::vector<Stem> stems{stem(QStringLiteral("zither"), 0), stem(QStringLiteral("drums"), 0),
                                stem(QStringLiteral("vocals"), 0)};
        sortStems(stems);
        QCOMPARE(stems[0].name, QStringLiteral("vocals"));
        QCOMPARE(stems[1].name, QStringLiteral("drums"));
        QCOMPARE(stems[2].name, QStringLiteral("zither"));
    }

    void cacheDirDependsOnContentAndModel()
    {
        const QString a = m_tmp.filePath(QStringLiteral("a.wav")), b = m_tmp.filePath(QStringLiteral("b.wav"));
        for (auto [p, c] : {std::pair{a, "one"}, std::pair{b, "two"}}) {
            QFile f(p);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(c);
        }
        const QString root = m_tmp.path();
        QVERIFY(cacheDirFor(a, QStringLiteral("m"), root) != cacheDirFor(b, QStringLiteral("m"), root));
        QVERIFY(cacheDirFor(a, QStringLiteral("m"), root) != cacheDirFor(a, QStringLiteral("n"), root));
        QCOMPARE(cacheDirFor(a, QStringLiteral("m"), root), cacheDirFor(a, QStringLiteral("m"), root));
        // sha256("one")[:32]
        QCOMPARE(QFileInfo(cacheDirFor(a, QStringLiteral("m"), root)).fileName(),
                 QStringLiteral("7692c3ad3540bb803c020b3aee66cd88-m"));
    }

    // ----- cache management -------------------------------------------------------------

    void listSizesAndLastUsed()
    {
        const QString a = cacheSong(QStringLiteral("a.mp3"));
        const QString b = cacheSong(QStringLiteral("b.mp3"), 50000);
        setMtime(QDir(a).filePath(ManifestFile), 3600);
        setMtime(QDir(b).filePath(ManifestFile), 3660);
        auto songs = cache::listCachedSongs();
        QCOMPARE(songs.size(), std::size_t(2));
        QCOMPARE(songs[0].source, QStringLiteral("a.mp3")); // most recent first
        QCOMPARE(songs[1].source, QStringLiteral("b.mp3"));
        QVERIFY(songs[1].size > songs[0].size && songs[0].size > 0);
        QCOMPARE(songs[0].model, QStringLiteral("htdemucs_6s"));

        loadStems(b); // using a song marks it as recently used
        songs = cache::listCachedSongs();
        QCOMPARE(songs[0].source, QStringLiteral("b.mp3"));
    }

    void leftoversAndDelete()
    {
        const QString a = cacheSong(QStringLiteral("a.mp3"));
        const QDir root = QFileInfo(a).absoluteDir();
        root.mkpath(QStringLiteral(".tmp-x-123"));
        QFile f(root.filePath(QStringLiteral(".tmp-x-123/f")));
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write(QByteArray(100, '0'));
        f.close();
        root.mkpath(QStringLiteral("random-dir-without-manifest"));
        const QStringList left = cache::leftovers();
        QCOMPARE(left.size(), 1);
        QCOMPARE(QFileInfo(left[0]).fileName(), QStringLiteral(".tmp-x-123"));
        QCOMPARE(cache::listCachedSongs().size(), std::size_t(1));
        const qint64 freed = cache::deletePaths(QStringList{a} + cache::leftovers());
        QVERIFY(freed > 100);
        QVERIFY(cache::listCachedSongs().empty() && cache::leftovers().isEmpty());
    }

    void emptyCache()
    {
        QVERIFY(cache::listCachedSongs().empty() && cache::leftovers().isEmpty());
    }

    void formatSize()
    {
        QCOMPARE(cache::formatSize(512), QStringLiteral("512 B"));
        QCOMPARE(cache::formatSize(1536), QStringLiteral("1.5 KB"));
        QCOMPARE(cache::formatSize(250LL << 20), QStringLiteral("250.0 MB"));
        QCOMPARE(cache::formatSize(3LL << 30), QStringLiteral("3.0 GB"));
    }

    void limitRemovesLeastRecentlyUsedButKeepsOpen()
    {
        QMap<QString, QString> dirs;
        const QStringList names{QStringLiteral("old.mp3"), QStringLiteral("mid.mp3"), QStringLiteral("new.mp3"),
                                QStringLiteral("open.mp3")};
        for (int i = 0; i < names.size(); ++i) {
            dirs[names[i]] = cacheSong(names[i], 20000);
            const double ago = names[i] == QLatin1String("open.mp3") ? 5000 : 1000 - i * 100; // open: the oldest
            setMtime(QDir(dirs[names[i]]).filePath(ManifestFile), ago);
        }
        const qint64 size = cache::listCachedSongs()[0].size;
        const QSet<QString> keep{dirs[QStringLiteral("open.mp3")]};

        QVERIFY(cache::planLimit(std::nullopt).empty());
        QVERIFY(cache::planLimit(10 * size).empty());
        auto sources = [](const std::vector<cache::CachedSong> &v) {
            QStringList out;
            for (const auto &s : v)
                out << s.source;
            return out;
        };
        QCOMPARE(sources(cache::planLimit(qint64(2.5 * size), keep)),
                 (QStringList{QStringLiteral("old.mp3"), QStringLiteral("mid.mp3")}));
        QCOMPARE(sources(cache::enforceLimit(qint64(2.5 * size), keep)),
                 (QStringList{QStringLiteral("old.mp3"), QStringLiteral("mid.mp3")}));
        QStringList left = sources(cache::listCachedSongs());
        left.sort();
        QCOMPARE(left, (QStringList{QStringLiteral("new.mp3"), QStringLiteral("open.mp3")}));
        // Even a limit of 0 never removes the kept song.
        cache::enforceLimit(0, keep);
        QCOMPARE(sources(cache::listCachedSongs()), QStringList{QStringLiteral("open.mp3")});
    }
};

QTEST_GUILESS_MAIN(TestCache)
#include "test_cache.moc"
