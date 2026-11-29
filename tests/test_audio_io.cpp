#include "audio_io.h"

#include <QTemporaryDir>
#include <QTest>

#include <cmath>

using namespace btg;

class TestAudioIo : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void flacRoundTrip()
    {
        QTemporaryDir dir;
        AudioBuffer a(1000, 44100);
        for (std::size_t i = 0; i < a.frames(); ++i) {
            a.samples[2 * i] = 0.5f * std::sin(float(i) * 0.01f);
            a.samples[2 * i + 1] = -0.25f;
        }
        const QString path = dir.filePath(QStringLiteral("a.flac"));
        QCOMPARE(writeFlac(path, a), 1.0);
        const AudioBuffer b = loadAudio(path);
        QCOMPARE(b.sampleRate, 44100);
        QCOMPARE(b.frames(), a.frames());
        for (std::size_t i = 0; i < a.samples.size(); ++i)
            QVERIFY(std::abs(a.samples[i] - b.samples[i]) < 1e-6f);
    }

    void flacScalesAudioAboveFullScale()
    {
        QTemporaryDir dir;
        AudioBuffer a(100, 44100);
        a.samples[10] = 1.5f;
        a.samples[11] = -0.75f;
        const QString path = dir.filePath(QStringLiteral("loud.flac"));
        const double gain = writeFlac(path, a);
        QVERIFY(gain > 1.5 && gain < 1.51);
        const AudioBuffer b = loadAudioScaled(path, gain);
        QVERIFY(std::abs(b.samples[10] - 1.5f) < 1e-5f);
        QVERIFY(std::abs(b.samples[11] + 0.75f) < 1e-5f);
    }

    void monoBecomesStereo()
    {
        const float mono[] = {0.1f, 0.2f, 0.3f};
        const AudioBuffer s = toStereo(mono, 3, 1, 22050);
        QCOMPARE(s.frames(), std::size_t(3));
        QCOMPARE(s.samples[2], 0.2f);
        QCOMPARE(s.samples[3], 0.2f);
    }

    void extraChannelsAreDropped()
    {
        const float quad[] = {1, 2, 3, 4, 5, 6, 7, 8};
        const AudioBuffer s = toStereo(quad, 2, 4, 48000);
        QCOMPARE(s.samples, (std::vector<float>{1, 2, 5, 6}));
    }

    void missingFile()
    {
        QVERIFY_THROWS_EXCEPTION(AudioLoadError, loadAudio(QStringLiteral("/nonexistent/song.mp3")));
    }

    void garbageFile()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("junk.xyz"));
        QFile f(path);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("not audio at all");
        f.close();
        QVERIFY_THROWS_EXCEPTION(AudioLoadError, loadAudio(path));
    }
};

QTEST_GUILESS_MAIN(TestAudioIo)
#include "test_audio_io.moc"
