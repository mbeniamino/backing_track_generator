#include "project.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <QTest>

#include <random>

using namespace btg;

namespace {

constexpr int SR = 44100;

ProjectSettings settings()
{
    ProjectSettings s;
    s.sampleRate = SR;
    s.tracks = {{QStringLiteral("vocals"), true, false, 1.0},
                {QStringLiteral("drums"), false, true, 1.0},
                {QStringLiteral("other/stuff"), false, false, 1.0}};
    s.sourceName = QStringLiteral("song.mp3");
    s.sourcePath = QStringLiteral("/music/song.mp3");
    s.separated = true;
    s.model = QStringLiteral("htdemucs_6s");
    s.transpose = -3;
    s.speed = 85;
    s.loop = std::make_pair(1.5, 4.25);
    s.loopEnabled = true;
    s.position = 2.0;
    s.beats = QJsonObject{{QStringLiteral("beats"), QJsonArray{0.5, 1.0, 1.5}},
                          {QStringLiteral("downbeats"), QJsonArray{0.5}},
                          {QStringLiteral("corrections"),
                           QJsonObject{{QStringLiteral("tempo"), 1}, {QStringLiteral("half_beat"), false},
                                       {QStringLiteral("bar_offset"), 0}}}};
    s.metronome = QJsonObject{{QStringLiteral("mute"), true}, {QStringLiteral("solo"), false},
                              {QStringLiteral("gain"), 0.5}};
    return s;
}

std::vector<std::shared_ptr<const AudioBuffer>> datas(int n = 3, std::size_t frames = 1000)
{
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<std::shared_ptr<const AudioBuffer>> out;
    for (int i = 0; i < n; ++i) {
        auto a = std::make_shared<AudioBuffer>(frames, SR);
        for (float &v : a->samples)
            v = dist(rng);
        if (i == 0)
            a->samples[20] = a->samples[21] = 1.7f; // louder than full scale: must survive FLAC
        out.push_back(a);
    }
    return out;
}

QJsonObject readDoc(const QString &dir)
{
    QFile f(QDir(dir).filePath(ProjectFileName));
    if (!f.open(QIODevice::ReadOnly))
        qFatal("cannot read %s", qPrintable(f.fileName()));
    return QJsonDocument::fromJson(f.readAll()).object();
}

void writeDoc(const QString &dir, const QJsonObject &doc)
{
    QFile f(QDir(dir).filePath(ProjectFileName));
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate))
        qFatal("cannot write %s", qPrintable(f.fileName()));
    f.write(QJsonDocument(doc).toJson());
}

QStringList trackFiles(const QString &dir)
{
    return QDir(QDir(dir).filePath(TracksDir)).entryList(QDir::Files, QDir::Name);
}

} // namespace

class TestProject : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void roundtrip()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("proj"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        QVERIFY(isProject(d) && isProject(QDir(d).filePath(ProjectFileName)));
        QCOMPARE(QDir(tmp.path()).entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden),
                 QStringList{QStringLiteral("proj")});

        const LoadedProject p = loadProject(QDir(d).filePath(ProjectFileName));
        QCOMPARE(p.directory, d);
        QVERIFY(p.settings == settings());
        for (std::size_t i = 0; i < a.size(); ++i)
            for (std::size_t k = 0; k < a[i]->samples.size(); ++k)
                QVERIFY(std::abs(a[i]->samples[k] - p.datas[i].samples[k]) < 1e-5f);
        // Track files are plain audio files with safe names.
        QCOMPARE(trackFiles(d), (QStringList{QStringLiteral("drums.flac"), QStringLiteral("other_stuff.flac"),
                                             QStringLiteral("vocals.flac")}));
    }

    void settingsOnlyResaveKeepsTracks()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("proj"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        const QDateTime before = QFileInfo(QDir(d).filePath(QStringLiteral("tracks/vocals.flac"))).lastModified();
        ProjectSettings s = settings();
        s.transpose = -2.5;
        s.loop.reset();
        s.loopEnabled = false;
        s.position = 0;
        saveProject(d, s, nullptr);
        const LoadedProject p = loadProject(d);
        QCOMPARE(p.settings.transpose, -2.5);
        QVERIFY(!p.settings.loop && !p.settings.loopEnabled);
        QCOMPARE(QFileInfo(QDir(d).filePath(QStringLiteral("tracks/vocals.flac"))).lastModified(), before);
    }

    void settingsOnlyResaveRejectsDifferentTracks()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("proj"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        ProjectSettings s = settings();
        s.tracks = {{QStringLiteral("song")}};
        QVERIFY_THROWS_EXCEPTION(ProjectError, saveProject(d, s, nullptr));
    }

    void fullResaveReplacesOldTracks()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("proj"));
        ProjectSettings one = settings();
        one.tracks = {{QStringLiteral("song")}};
        one.separated = false;
        const auto a1 = datas(1);
        saveProject(d, one, &a1);
        const auto a3 = datas();
        saveProject(d, settings(), &a3);
        QVERIFY(!QFile::exists(QDir(d).filePath(QStringLiteral("tracks/song.flac"))));
        QCOMPARE(loadProject(d).datas.size(), std::size_t(3));
    }

    void refusesToOverwriteNonProjectFolder()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("photos"));
        QDir().mkpath(d);
        QFile cat(QDir(d).filePath(QStringLiteral("cat.jpg")));
        QVERIFY(cat.open(QIODevice::WriteOnly));
        cat.write("meow");
        cat.close();
        const auto a = datas();
        QVERIFY_THROWS_EXCEPTION(ProjectError, saveProject(d, settings(), &a));
        QVERIFY(cat.exists());
        const QString empty = tmp.filePath(QStringLiteral("empty"));
        QDir().mkpath(empty);
        saveProject(empty, settings(), &a); // an empty folder is fine
        QVERIFY(isProject(empty));
    }

    void duplicateTrackNamesGetDistinctFiles()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("p"));
        ProjectSettings s = settings();
        s.tracks = {{QStringLiteral("a")}, {QStringLiteral("A")}, {QStringLiteral("a")}};
        const auto a = datas();
        saveProject(d, s, &a);
        QCOMPARE(trackFiles(d).size(), 3);
        QCOMPARE(loadProject(d).datas.size(), std::size_t(3));
    }

    void unknownKeysPreserved()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("p"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        QJsonObject doc = readDoc(d);
        doc.insert(QStringLiteral("future_feature"), QJsonObject{{QStringLiteral("x"), 1}});
        writeDoc(d, doc);
        const LoadedProject p = loadProject(d);
        saveProject(d, p.settings, nullptr);
        QCOMPARE(readDoc(d).value(QStringLiteral("future_feature")).toObject(), (QJsonObject{{QStringLiteral("x"), 1}}));
    }

    void badProjects_data()
    {
        QTest::addColumn<int>("which");
        QTest::addColumn<QString>("match");
        QTest::newRow("format") << 0 << QStringLiteral("not a backing track project");
        QTest::newRow("version") << 1 << QStringLiteral("newer version");
        QTest::newRow("sample rate") << 2 << QStringLiteral("malformed");
        QTest::newRow("no tracks") << 3 << QStringLiteral("no tracks");
        QTest::newRow("missing file") << 4 << QStringLiteral("Missing");
    }

    void badProjects()
    {
        QFETCH(int, which);
        QFETCH(QString, match);
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("p"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        QJsonObject doc = readDoc(d);
        switch (which) {
        case 0: doc.insert(QStringLiteral("format"), QStringLiteral("other")); break;
        case 1: doc.insert(QStringLiteral("version"), 99); break;
        case 2: doc.remove(QStringLiteral("sample_rate")); break;
        case 3: doc.insert(QStringLiteral("tracks"), QJsonArray()); break;
        case 4: {
            QJsonArray tracks = doc.value(QStringLiteral("tracks")).toArray();
            QJsonObject t = tracks[0].toObject();
            t.insert(QStringLiteral("file"), QStringLiteral("tracks/missing.flac"));
            tracks[0] = t;
            doc.insert(QStringLiteral("tracks"), tracks);
            break;
        }
        }
        writeDoc(d, doc);
        try {
            loadProject(d);
            QFAIL("no error");
        } catch (const ProjectError &e) {
            QVERIFY2(e.message().contains(match), qPrintable(e.message()));
        }
    }

    void notJson()
    {
        QTemporaryDir tmp;
        QFile f(tmp.filePath(ProjectFileName));
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("{nope");
        f.close();
        try {
            loadProject(tmp.path());
            QFAIL("no error");
        } catch (const ProjectError &e) {
            QVERIFY(e.message().contains(QStringLiteral("Cannot read")));
        }
        try {
            loadProject(tmp.filePath(QStringLiteral("nothing")));
            QFAIL("no error");
        } catch (const ProjectError &e) {
            QVERIFY(e.message().contains(QStringLiteral("No project")));
        }
    }

    void speedDefaultsTo100ForOldProjects()
    {
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("proj"));
        const auto a = datas();
        saveProject(d, settings(), &a);
        QJsonObject doc = readDoc(d);
        QCOMPARE(doc.value(QStringLiteral("speed")).toInt(), 85);
        doc.remove(QStringLiteral("speed"));
        writeDoc(d, doc);
        QCOMPARE(loadProject(d).settings.speed, 100);
    }

    void readsPythonAppProjectLayout()
    {
        // The Python app writes the same keys (with json.dumps' layout and key order).
        QTemporaryDir tmp;
        const QString d = tmp.filePath(QStringLiteral("py"));
        const auto a = datas(1);
        ProjectSettings s = settings();
        s.tracks = {{QStringLiteral("song")}};
        saveProject(d, s, &a);
        const QByteArray py = R"({
  "format": "backing-track-generator-project",
  "version": 1,
  "source": {"name": "song.mp3", "path": null},
  "separated": false,
  "model": null,
  "sample_rate": 44100,
  "transpose": 2,
  "speed": 100,
  "loop": null,
  "position": 0.0,
  "beats": null,
  "metronome": null,
  "tracks": [{"name": "song", "mute": false, "solo": false, "gain": 1.0, "file": "tracks/song.flac", "file_gain": 1.0}]
}
)";
        QFile f(QDir(d).filePath(ProjectFileName));
        QVERIFY(f.open(QIODevice::WriteOnly | QIODevice::Truncate));
        f.write(py);
        f.close();
        const LoadedProject p = loadProject(d);
        QCOMPARE(p.settings.transpose, 2.0);
        QVERIFY(!p.settings.sourcePath && !p.settings.model && !p.settings.beats && !p.settings.loop);
        QVERIFY(p.settings.extra.isEmpty());
    }
};

QTEST_GUILESS_MAIN(TestProject)
#include "test_project.moc"
