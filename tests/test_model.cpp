// Finding, downloading and updating the separation model, against a fake Hub.

#include "fake_hub.h"
#include "model_files.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <QTest>
#include <QTimer>

using namespace btg;

namespace {

void writeFile(const QString &path, const QByteArray &data)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly))
        qFatal("cannot write %s", qPrintable(path));
    f.write(data);
}

QByteArray readFile(const QString &path)
{
    QFile f(path);
    return f.open(QIODevice::ReadOnly) ? f.readAll() : QByteArray();
}

} // namespace

class TestModel : public QObject
{
    Q_OBJECT

    std::unique_ptr<QTemporaryDir> m_tmp;
    std::unique_ptr<FakeHub> m_hub;
    QString tmp(const QString &name) const { return m_tmp->filePath(name); }

private Q_SLOTS:
    void init()
    {
        m_tmp = std::make_unique<QTemporaryDir>();
        qputenv("XDG_CACHE_HOME", tmp(QStringLiteral("cache")).toLocal8Bit());
        qputenv("HF_HOME", tmp(QStringLiteral("hf")).toLocal8Bit());
        qunsetenv("HF_HUB_CACHE");
        qunsetenv("BTG_MODEL_DIR");
        m_hub = std::make_unique<FakeHub>();
        m_hub->setModel(QStringLiteral("abc"), QByteArray(300000, 'w'));
        qputenv("HF_ENDPOINT", m_hub->url().toLocal8Bit());
    }

    // ----- the beat detection model ---------------------------------------------------

    void beatModelLookup()
    {
        qputenv("TORCH_HOME", tmp(QStringLiteral("torch")).toLocal8Bit());
        qunsetenv("BTG_BEAT_MODEL");
        QVERIFY(findBeatModel().isEmpty());
        const QString torchHub = tmp(QStringLiteral("torch/hub/checkpoints/beat_this-final0.ckpt"));
        QCOMPARE(torchHubBeatModelPath(), torchHub);
        writeFile(torchHub, "t");
        QCOMPARE(findBeatModel(), torchHub); // the Python app's download
        writeFile(appBeatModelPath(), "a");
        QVERIFY(appBeatModelPath().startsWith(tmp(QStringLiteral("cache"))));
        QCOMPARE(findBeatModel(), appBeatModelPath()); // the app's own first
        QCOMPARE(ensureBeatModel(), appBeatModelPath()); // no download
        writeFile(tmp(QStringLiteral("mine.ckpt")), "m");
        qputenv("BTG_BEAT_MODEL", tmp(QStringLiteral("mine.ckpt")).toLocal8Bit());
        QCOMPARE(findBeatModel(), tmp(QStringLiteral("mine.ckpt")));
        qunsetenv("BTG_BEAT_MODEL");
        qunsetenv("TORCH_HOME");
    }

    void verifiedDownload()
    {
        const QByteArray content(200000, 'c');
        const QString sha = QString::fromLatin1(QCryptographicHash::hash(content, QCryptographicHash::Sha256).toHex());
        m_hub->files[QStringLiteral("final0.ckpt")] = content;
        const QUrl url(m_hub->url() + QStringLiteral("/cdn/final0.ckpt"));
        const QString dest = tmp(QStringLiteral("models/beat/final0.ckpt"));
        std::vector<double> fractions;
        downloadVerifiedFile(url, dest, sha, content.size(), QStringLiteral("x"), [&](std::optional<double> f, const QString &) {
            if (f)
                fractions.push_back(*f);
        }, QStringLiteral("Downloading"));
        QCOMPARE(readFile(dest), content);
        QVERIFY(!fractions.empty() && fractions.back() == 1.0);
        QVERIFY(std::is_sorted(fractions.begin(), fractions.end()));

        // Corrupt, short, unreachable: an error, and the installed file stays as it was.
        m_hub->corrupt = true;
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, downloadVerifiedFile(url, dest, sha, content.size(), QStringLiteral("x"), {}, {}));
        m_hub->corrupt = false;
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, downloadVerifiedFile(url, dest, sha, content.size() + 1, QStringLiteral("x"), {}, {}));
        m_hub->fail = true;
        try {
            downloadVerifiedFile(url, dest, sha, content.size(), QStringLiteral("the beat model server"), {}, {});
            QFAIL("no error");
        } catch (const ModelUpdateError &e) {
            QVERIFY2(e.message().startsWith(QStringLiteral("Could not reach the beat model server")), qPrintable(e.message()));
        }
        m_hub->fail = false;
        QCOMPARE(readFile(dest), content);
        QCOMPARE(QDir(tmp(QStringLiteral("models"))).entryList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::Hidden),
                 QStringList{QStringLiteral("beat")}); // no staging folders left behind

        // Cancelling a stalled download.
        m_hub->stall = true;
        CancelFlag cancel{false};
        QTimer::singleShot(300, [&] { cancel = true; });
        QVERIFY_THROWS_EXCEPTION(Cancelled, downloadVerifiedFile(url, dest, sha, content.size(), QStringLiteral("x"), {}, {}, &cancel));
        m_hub->stall = false;
    }

    void beatModelDownload()
    {
        // The real checkpoint's hash is pinned: anything else is rejected.
        qputenv("TORCH_HOME", tmp(QStringLiteral("torch")).toLocal8Bit());
        qputenv("BTG_BEAT_MODEL_URL", (m_hub->url() + QStringLiteral("/cdn/final0.ckpt")).toLocal8Bit());
        m_hub->files[QStringLiteral("final0.ckpt")] = "not the real checkpoint";
        QCOMPARE(beatModelUrl(), m_hub->url() + QStringLiteral("/cdn/final0.ckpt"));
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, ensureBeatModel());
        QVERIFY(findBeatModel().isEmpty());
        qunsetenv("BTG_BEAT_MODEL_URL");
        qunsetenv("TORCH_HOME");
        QVERIFY(beatModelUrl().startsWith(QStringLiteral("https://cloud.cp.jku.at/")));
    }

    void basics()
    {
        QCOMPARE(repoIdFor(QStringLiteral("htdemucs_6s")), QStringLiteral("adefossez/HTDemucs-6s"));
        QCOMPARE(repoIdFor(QStringLiteral("htdemucs")), QStringLiteral("adefossez/HTDemucs"));
        QCOMPARE(repoIdFor(QStringLiteral("hdemucs_mmi")), QStringLiteral("adefossez/Demucs-hdemucs_mmi"));
        QCOMPARE(gitBlobSha1("hello\n"), QStringLiteral("ce013625030ba8dba906f756967f9e9ca394464a")); // git hash-object
        qputenv("HF_ENDPOINT", "https://example.org/");
        QCOMPARE(hubEndpoint(), QStringLiteral("https://example.org"));
        qunsetenv("HF_ENDPOINT");
        QCOMPARE(hubEndpoint(), QStringLiteral("https://huggingface.co"));
    }

    void findsTheModelInOrder()
    {
        QVERIFY(findModelDir().isEmpty() && !installedModel());
        // a Hugging Face download (e.g. the Python app's): refs/main names the snapshot
        const QString repo = tmp(QStringLiteral("hf/hub/models--adefossez--HTDemucs-6s"));
        const QString snap = repo + QStringLiteral("/snapshots/2222222222222222222222222222222222222222");
        writeFile(repo + QStringLiteral("/refs/main"), "2222222222222222222222222222222222222222");
        writeFile(snap + QStringLiteral("/htdemucs_6s.yaml"), "models: ['abc']\n");
        writeFile(snap + QStringLiteral("/abc.safetensors"), QByteArray(1000, 'x'));
        QCOMPARE(findModelDir(), snap);
        auto m = installedModel();
        QVERIFY(m && !m->appOwned && m->revision == QLatin1String("2222222222222222222222222222222222222222"));
        QCOMPARE(m->size, qint64(1000 + 16));
        // the app's own copy wins over it
        writeFile(appModelDir() + QStringLiteral("/htdemucs_6s.yaml"), "models: ['abc']\n");
        QCOMPARE(findModelDir(), appModelDir());
        QVERIFY(installedModel()->appOwned);
        // and BTG_MODEL_DIR over both
        writeFile(tmp(QStringLiteral("mine/htdemucs_6s.yaml")), "models: ['abc']\n");
        qputenv("BTG_MODEL_DIR", tmp(QStringLiteral("mine")).toLocal8Bit());
        QCOMPARE(findModelDir(), tmp(QStringLiteral("mine")));
        qunsetenv("BTG_MODEL_DIR");
    }

    void checkBeforeAnyDownload()
    {
        const ModelUpdateInfo info = checkForUpdate();
        QVERIFY(!info.downloaded && !info.updateAvailable());
        QCOMPARE(info.remoteRevision, m_hub->revision);
        QCOMPARE(info.repoId, QStringLiteral("adefossez/HTDemucs-6s"));
    }

    void downloadsVerifiesAndInstalls()
    {
        std::vector<double> fractions;
        const QString rev = downloadModel(DefaultModel, [&](std::optional<double> f, const QString &) {
            if (f)
                fractions.push_back(*f);
        });
        QCOMPARE(rev, m_hub->revision);
        const QDir dir(appModelDir());
        QCOMPARE(readFile(dir.filePath(QStringLiteral("abc.safetensors"))), m_hub->files[QStringLiteral("abc.safetensors")]);
        QCOMPARE(readFile(dir.filePath(QStringLiteral("htdemucs_6s.yaml"))), m_hub->files[QStringLiteral("htdemucs_6s.yaml")]);
        QVERIFY(!QFile::exists(dir.filePath(QStringLiteral("README.md")))); // only what the model uses
        const auto m = installedModel();
        QVERIFY(m && m->appOwned && m->revision == m_hub->revision && m->size == 300000 + 16);
        QVERIFY(!fractions.empty() && std::is_sorted(fractions.begin(), fractions.end()) && fractions.back() == 1.0);
        // went through the redirect, like the real CDN
        QVERIFY(m_hub->requests.contains(QStringLiteral("/cdn/abc.safetensors")));
        // nothing left over next to it
        QCOMPARE(QDir(QFileInfo(appModelDir()).absolutePath()).entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden),
                 QStringList{QStringLiteral("htdemucs_6s")});

        const ModelUpdateInfo info = checkForUpdate(); // then: up to date
        QVERIFY(info.downloaded && !info.updateAvailable() && info.localRevision == m_hub->revision);
    }

    void updatesAreDetectedByContent()
    {
        downloadModel();
        // A new commit that only changes the README isn't an update.
        m_hub->revision = QStringLiteral("2222222222222222222222222222222222222222");
        m_hub->files[QStringLiteral("README.md")] = "# changed\n";
        QVERIFY(!checkForUpdate().updateAvailable());
        // New weights are.
        m_hub->files[QStringLiteral("abc.safetensors")] = QByteArray(400000, 'v');
        ModelUpdateInfo info = checkForUpdate();
        QVERIFY(info.updateAvailable());
        QCOMPARE(info.changedFiles, QStringList{QStringLiteral("abc.safetensors")});
        QCOMPARE(info.downloadBytes, qint64(400000));
        QCOMPARE(info.remoteRevision, m_hub->revision);
        // A new bag listing new weights: the yaml and the new file count.
        m_hub->setModel(QStringLiteral("def"), QByteArray(500000, 'd'));
        info = checkForUpdate();
        QVERIFY(info.changedFiles.contains(QStringLiteral("htdemucs_6s.yaml")));
        QCOMPARE(info.downloadBytes, qint64(m_hub->files[QStringLiteral("htdemucs_6s.yaml")].size() + 500000));
        // Updating replaces the folder: the old weights are gone.
        downloadModel();
        QVERIFY(QFile::exists(QDir(appModelDir()).filePath(QStringLiteral("def.safetensors"))));
        QVERIFY(!QFile::exists(QDir(appModelDir()).filePath(QStringLiteral("abc.safetensors"))));
        QVERIFY(!checkForUpdate().updateAvailable());
    }

    void corruptDownloadKeepsTheInstalledModel()
    {
        downloadModel();
        m_hub->revision = QStringLiteral("3333333333333333333333333333333333333333");
        m_hub->files[QStringLiteral("abc.safetensors")] = QByteArray(300000, 'z');
        m_hub->corrupt = true;
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, downloadModel());
        QCOMPARE(readFile(QDir(appModelDir()).filePath(QStringLiteral("abc.safetensors"))), QByteArray(300000, 'w'));
        QCOMPARE(installedModel()->revision, QStringLiteral("1111111111111111111111111111111111111111"));
    }

    void networkErrorsAreReported()
    {
        m_hub->fail = true;
        try {
            checkForUpdate();
            QFAIL("no error");
        } catch (const ModelUpdateError &e) {
            QVERIFY2(e.message().contains(QStringLiteral("Could not reach Hugging Face")), qPrintable(e.message()));
        }
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, downloadModel());
        QVERIFY(!installedModel());
        qputenv("HF_ENDPOINT", "http://127.0.0.1:9"); // nothing listening
        QVERIFY_THROWS_EXCEPTION(ModelUpdateError, checkForUpdate());
    }

    void cancelStopsADownload()
    {
        m_hub->stall = true;
        CancelFlag cancel{false};
        QTimer::singleShot(300, [&] { cancel = true; });
        QVERIFY_THROWS_EXCEPTION(Cancelled, downloadModel(DefaultModel, {}, &cancel));
        QVERIFY(!installedModel());
        QCOMPARE(QDir(tmp(QStringLiteral("cache/backing-track-generator-cpp/models")))
                     .entryList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden),
                 QStringList()); // the staging folder is gone
    }

    void ensureModelDownloadsOnlyWhenMissing()
    {
        QCOMPARE(ensureModel(), appModelDir());
        const qsizetype requests = m_hub->requests.size();
        QCOMPARE(ensureModel(), appModelDir());
        QCOMPARE(m_hub->requests.size(), requests); // no network when installed
    }
};

QTEST_GUILESS_MAIN(TestModel)
#include "test_model.moc"
