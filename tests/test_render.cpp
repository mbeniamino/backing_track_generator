#include "audio_io.h"
#include "render.h"

#include <QDir>
#include <QTemporaryDir>
#include <QTest>

#include <cmath>
#include <numbers>

#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace btg;

namespace {

constexpr int SR = 44100;

std::shared_ptr<const AudioBuffer> tone(double freq, double value = 0.2, double seconds = 1.0)
{
    auto a = std::make_shared<AudioBuffer>(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a->frames(); ++i)
        a->samples[2 * i] = a->samples[2 * i + 1] =
            float(value * std::sin(2 * std::numbers::pi * freq * double(i) / SR));
    return a;
}

std::vector<Track> tracks()
{
    return {{QStringLiteral("vocals"), tone(440)}, {QStringLiteral("bass"), tone(110)},
            {QStringLiteral("drums"), tone(220)}};
}

double maxDiff(const std::vector<float> &a, const std::vector<float> &b, float scale = 1.0f)
{
    double m = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, double(std::abs(a[i] - scale * b[i])));
    return m;
}

double rms(const std::vector<float> &v)
{
    double s = 0;
    for (float x : v)
        s += double(x) * x;
    return std::sqrt(s / double(v.size()));
}

} // namespace

class TestRender : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void audibleTracksRules()
    {
        std::vector<Track> ts = tracks();
        ts[1].mute = true;
        QCOMPARE(audibleTracks(ts), (std::vector<int>{0, 2}));
        ts[1].solo = true; // solo overrides mute
        QCOMPARE(audibleTracks(ts), (std::vector<int>{1}));
    }

    void mixRespectsMuteSoloGain()
    {
        std::vector<Track> ts = tracks();
        ts[0].mute = true;
        ts[2].gain = 0.5f;
        AudioBuffer expected(SR, SR);
        for (std::size_t i = 0; i < expected.samples.size(); ++i)
            expected.samples[i] = ts[1].audio->samples[i] + 0.5f * ts[2].audio->samples[i];
        QVERIFY(maxDiff(mixTracks(ts, SR).samples, expected.samples) < 1e-6);
        ts[0].solo = true; // only vocals
        QVERIFY(maxDiff(mixTracks(ts, SR).samples, ts[0].audio->samples) < 1e-6);
    }

    void mixRangeAndNothingAudible()
    {
        std::vector<Track> ts = tracks();
        QCOMPARE(mixTracks(ts, SR, 1000, 3000).frames(), std::size_t(2000));
        for (Track &t : ts)
            t.mute = true;
        QVERIFY_THROWS_EXCEPTION(RenderError, mixTracks(ts, SR));
    }

    void formats_data()
    {
        QTest::addColumn<QString>("ext");
        for (const char *e : {"wav", "flac", "mp3", "ogg"})
            QTest::newRow(e) << QString::fromLatin1(e);
    }

    void formats()
    {
        QFETCH(QString, ext);
        QTemporaryDir tmp;
        std::vector<Track> ts = tracks();
        ts[0].mute = true;
        const QString out = tmp.filePath(QStringLiteral("mix.") + ext);
        RenderResult res;
        try {
            res = renderMix(ts, SR, out);
        } catch (const Error &e) {
            QFAIL(qPrintable(e.message()));
        }
        QVERIFY(QFileInfo(out).isFile());
        QCOMPARE(res.tracks, (QStringList{QStringLiteral("bass"), QStringLiteral("drums")}));
        QCOMPARE(res.gainDb, 0.0);
        const AudioBuffer data = loadAudio(out);
        QCOMPARE(data.sampleRate, SR);
        const AudioBuffer ref = mixTracks(ts, SR);
        if (ext == QLatin1String("wav") || ext == QLatin1String("flac")) {
            QCOMPARE(data.frames(), ref.frames());
            QVERIFY(maxDiff(data.samples, ref.samples) < 1e-5);
        } else { // lossy: right length (within encoder padding) and similar energy
            QVERIFY(std::abs(long(data.frames()) - SR) < 4096);
            QVERIFY(std::abs(rms(data.samples) / rms(ref.samples) - 1.0) < 0.1);
        }
        // no temporary files left
        QCOMPARE(QDir(tmp.path()).entryList(QDir::Files | QDir::Hidden), QStringList{QStringLiteral("mix.") + ext});
    }

    void range()
    {
        QTemporaryDir tmp;
        const RenderResult res = renderMix(tracks(), SR, tmp.filePath(QStringLiteral("loop.wav")), 0.25, 0.75);
        QCOMPARE(res.seconds, 0.5);
        QCOMPARE(loadAudio(tmp.filePath(QStringLiteral("loop.wav"))).frames(), std::size_t(SR / 2));
    }

    void loudMixIsScaledNotClipped()
    {
        QTemporaryDir tmp;
        std::vector<Track> ts = {{QStringLiteral("a"), tone(110, 0.8)}, {QStringLiteral("b"), tone(110, 0.8)}};
        const RenderResult res = renderMix(ts, SR, tmp.filePath(QStringLiteral("loud.wav")));
        const AudioBuffer data = loadAudio(tmp.filePath(QStringLiteral("loud.wav")));
        float peak = 0, refPeak = 0;
        const AudioBuffer ref = mixTracks(ts, SR);
        for (float v : data.samples)
            peak = std::max(peak, std::abs(v));
        for (float v : ref.samples)
            refPeak = std::max(refPeak, std::abs(v));
        QVERIFY(std::abs(peak - RenderCeiling) < 1e-3);
        QVERIFY(std::abs(res.gainDb - 20 * std::log10(RenderCeiling / refPeak)) < 0.01);
        // shape preserved: a scaled sine, not a clipped one
        QVERIFY(maxDiff(data.samples, ref.samples, RenderCeiling / refPeak) < 1e-4);
    }

    void badExtensionAndUnwritable()
    {
        QTemporaryDir tmp;
        QVERIFY_THROWS_EXCEPTION(RenderError, renderMix(tracks(), SR, tmp.filePath(QStringLiteral("mix.xyz"))));
        QVERIFY_THROWS_EXCEPTION(RenderError,
                                 renderMix(tracks(), SR, tmp.filePath(QStringLiteral("missing-dir/mix.wav"))));
    }

#ifndef _WIN32
    void renderedFileHasDefaultPermissions()
    {
        QTemporaryDir tmp;
        QFile plain(tmp.filePath(QStringLiteral("plain")));
        QVERIFY(plain.open(QIODevice::WriteOnly));
        plain.close();
        const RenderResult res = renderMix(tracks(), SR, tmp.filePath(QStringLiteral("mix.wav")));
        struct stat a{}, b{};
        ::stat(QFile::encodeName(res.path).constData(), &a);
        ::stat(QFile::encodeName(plain.fileName()).constData(), &b);
        QCOMPARE(a.st_mode & 07777, b.st_mode & 07777);
    }
#endif
};

QTEST_GUILESS_MAIN(TestRender)
#include "test_render.moc"
