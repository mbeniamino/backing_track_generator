// End-to-end separation with the real model. Skipped unless BTG_MODEL_DIR
// points to a folder with htdemucs_6s.yaml and its .safetensors.

#include "audio_io.h"
#include "beats.h"
#include "separation.h"
#include "stem_cache.h"

#include <QDir>
#include <QTemporaryDir>

#include <QTest>

#include <cmath>
#include <numbers>
#include <thread>

using namespace btg;

namespace {

// A few seconds of a bass-like tone plus clicks: enough to run every stage.
AudioBuffer testMix(double seconds, int sr = 44100)
{
    const std::size_t n = std::size_t(seconds * sr);
    AudioBuffer a(n, sr);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = double(i) / sr;
        double v = 0.3 * std::sin(2 * std::numbers::pi * 55 * t);
        if (std::fmod(t, 0.5) < 0.01)
            v += 0.5 * std::sin(2 * std::numbers::pi * 2000 * t);
        a.samples[2 * i] = float(v);
        a.samples[2 * i + 1] = float(0.8 * v);
    }
    return a;
}

} // namespace

class TestSeparation : public QObject
{
    Q_OBJECT

    std::unique_ptr<SeparationModel> model;

private Q_SLOTS:
    void initTestCase()
    {
        const QString dir = qEnvironmentVariable("BTG_MODEL_DIR");
        if (dir.isEmpty())
            QSKIP("BTG_MODEL_DIR not set");
        model = std::make_unique<SeparationModel>(dir);
    }

    void sources()
    {
        QCOMPARE(model->sources(), (QStringList{QStringLiteral("drums"), QStringLiteral("bass"),
                                                QStringLiteral("other"), QStringLiteral("vocals"),
                                                QStringLiteral("guitar"), QStringLiteral("piano")}));
        QCOMPARE(model->sampleRate(), 44100);
    }

    void stemsSumToTheMix()
    {
        // 20 s: three overlapping segments, separated in parallel.
        const AudioBuffer mix = testMix(20);
        std::vector<double> fractions;
        const auto stems = model->separate(mix, {3, 1}, [&](std::optional<double> f, const QString &) {
            if (f)
                fractions.push_back(*f);
        });
        QCOMPARE(stems.size(), std::size_t(6));
        double err = 0, peak = 0;
        for (std::size_t i = 0; i < mix.samples.size(); ++i) {
            double sum = 0;
            for (const Stem &s : stems)
                sum += s.audio.samples[i];
            err = std::max(err, std::abs(sum - mix.samples[i]));
            peak = std::max(peak, double(std::abs(mix.samples[i])));
        }
        // Demucs' outputs don't sum exactly to the input, but close: on this
        // mix PyTorch Demucs is off by 0.0589 at most (peak 0.80), this port by 0.0601.
        QVERIFY2(err < 0.1 * peak, qPrintable(QString::number(err)));
        QVERIFY(!fractions.empty());
        QVERIFY(std::is_sorted(fractions.begin(), fractions.end()));
        QCOMPARE(fractions.back(), 1.0);
    }

    // The live app's single segments: the same stems as a whole separation,
    // except for its time shift and the context at the edges.
    void segmentMatchesTheWhole()
    {
        const int n = SegmentSeparator::segmentFrames(), first = n / 2, used = 44100;
        const AudioBuffer mix = testMix(double(n) / 44100 + 0.01);
        const auto whole = model->separate(mix, {2, 0});
        SegmentSeparator separator(std::make_shared<const SeparationModel>(qEnvironmentVariable("BTG_MODEL_DIR")));
        const std::vector<float> part = separator.run(mix.samples.data(), first, used);
        QCOMPARE(part.size(), std::size_t(6 * 2 * used));
        double signal = 0, error = 0;
        for (std::size_t s = 0; s < 6; ++s)
            for (int i = 0; i < 2 * used; ++i) {
                const double a = whole[s].audio.samples[2 * std::size_t(first) + i], b = part[s * 2 * used + i];
                signal += a * a;
                error += (a - b) * (a - b);
            }
        QVERIFY2(signal > 30 * error, qPrintable(QString::number(signal / error)));
        // The same with several threads, to the last bit.
        for (int threads : {2, 5}) {
            SegmentSeparator parallel(std::make_shared<const SeparationModel>(qEnvironmentVariable("BTG_MODEL_DIR")),
                                      threads);
            QVERIFY(parallel.run(mix.samples.data(), first, used) == part);
            CancelFlag cancelled = true;
            QVERIFY_THROWS_EXCEPTION(Cancelled, parallel.run(mix.samples.data(), first, used, &cancelled));
            QVERIFY(parallel.run(mix.samples.data(), first, used) == part);
        }
        // Silence stays silent.
        const std::vector<float> zeros(std::size_t(n) * 2, 0.0f);
        for (float v : separator.run(zeros.data(), 0, 100))
            QCOMPARE(v, 0.0f);
    }

    void parallelMatchesSequential()
    {
        const AudioBuffer mix = testMix(17);
        const auto a = model->separate(mix, {1, 7});
        const auto b = model->separate(mix, {4, 7});
        for (std::size_t s = 0; s < a.size(); ++s)
            QCOMPARE(a[s].audio.samples, b[s].audio.samples);
    }

    void resamplesInput()
    {
        AudioBuffer mix = testMix(3, 48000);
        const auto stems = model->separate(mix, {2, 0});
        QCOMPARE(stems[0].audio.sampleRate, 44100);
        QCOMPARE(stems[0].audio.frames(), std::size_t(3 * 44100));
    }

    void separateToCacheWritesStemsAndBeats()
    {
        QTemporaryDir tmp;
        const QString song = tmp.filePath(QStringLiteral("song.flac"));
        writeFlac(song, testMix(9));
        const QString dir = cacheDirFor(song, DefaultModel, tmp.filePath(QStringLiteral("stems")));
        QStringList messages;
        // The real beat model with BTG_BEAT_MODEL, else the stub detector.
        const QString beatModel = qEnvironmentVariable("BTG_BEAT_MODEL");
        const BeatDetectFn detect = [beatModel](const AudioBuffer &mix, const ProgressFn &p, const CancelFlag *c) {
            return beatModel.isEmpty() ? stubBeats(mix) : detectBeats(mix, beatModel, p, c);
        };
        separateToCache(song, dir, qEnvironmentVariable("BTG_MODEL_DIR"), DefaultModel, {4, 0},
                        [&](std::optional<double>, const QString &m) {
                            if (messages.isEmpty() || messages.last() != m)
                                messages << m;
                        },
                        nullptr, detect);
        QVERIFY(isCached(dir));
        QVERIFY(readBeatsFile(QDir(dir).filePath(BeatsFileName)));
        QCOMPARE(messages.first(), QStringLiteral("Loading audio…"));
        QCOMPARE(messages.last(), QStringLiteral("Writing stems…"));
        const LoadedStems loaded = loadStems(dir);
        QStringList names;
        for (const Stem &s : loaded.stems)
            names << s.name;
        QCOMPARE(names, StemOrder);
        QCOMPARE(loaded.stems[0].audio.frames(), std::size_t(9 * 44100));
    }

    void cancel()
    {
        CancelFlag flag{false};
        const AudioBuffer mix = testMix(20);
        QVERIFY_THROWS_EXCEPTION(Cancelled, model->separate(mix, {2, 0}, [&](std::optional<double> f, const QString &) {
            if (f && *f > 0.1)
                flag = true;
        }, &flag));
    }
};

QTEST_GUILESS_MAIN(TestSeparation)
#include "test_separation.moc"
