// The live app: the song pipeline (with a fake separator), the effect chain
// with installed LV2 plugins (skipped without them), and the window.

#include "live_window.h"
#include "lv2_host.h"
#include "ring.h"
#include "song_pipeline.h"

#include <QCheckBox>
#include <QFile>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <QTest>

#include <cmath>
#include <numbers>

using namespace btg;
using namespace btg::live;

namespace {

constexpr const char *GxAmp = "http://guitarix.sourceforge.net/plugins/gx_amp#GUITARIX";

// Two stems: 1/4 and 3/4 of the mix, so that they sum to it.
std::vector<float> split(const float *in, int first, int n)
{
    std::vector<float> out(std::size_t(n) * 4);
    for (int i = 0; i < 2 * n; ++i) {
        out[i] = in[2 * first + i] * 0.25f;
        out[2 * n + i] = in[2 * first + i] * 0.75f;
    }
    return out;
}

PipelineConfig smallConfig()
{
    PipelineConfig c;
    c.stems = {QStringLiteral("guitar"), QStringLiteral("other")};
    c.segmentFrames = 44100;
    c.workers = 3;
    c.hop = 6000;
    c.crossfade = 1000;
    c.context = 2000;
    c.delayS = 0.8;
    return c;
}

double noiseAt(long long i) // reproducible, different at every sample
{
    std::uint32_t x = std::uint32_t(i) * 2654435761u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    return double(x) / 4294967296.0 - 0.5;
}

// Feed the pipeline as a sound card would, `block` frames in and out at a
// time, at `speed` times real time; returns the left channel of the output.
std::vector<float> play(SongPipeline &p, long long &t, int blocks, const std::function<double(long long)> &signal,
                        double speed = 1.0, const std::function<void(int)> &before = {})
{
    constexpr int block = 441;
    std::vector<float> in(2 * block), out(2 * block), left;
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < blocks; ++b) {
        if (before)
            before(b);
        for (int i = 0; i < block; ++i, ++t)
            in[2 * i] = in[2 * i + 1] = float(signal(t));
        p.push(in.data(), block);
        p.pull(out.data(), block);
        for (int i = 0; i < block; ++i)
            left.push_back(out[2 * i]);
        std::this_thread::sleep_until(t0 + std::chrono::duration<double>((b + 1) * 0.01 / speed));
    }
    return left;
}

// The delay (frames) at which `out` from `from` on equals the noise, or -1.
long long findDelay(const std::vector<float> &out, std::size_t from, float gain = 1.0f)
{
    for (long long d = 0; d < (long long)from; ++d) {
        bool same = true;
        for (std::size_t i = from; same && i < from + 200; ++i)
            same = std::abs(out[i] - gain * noiseAt((long long)i - d)) < 1e-3;
        if (same)
            return d;
    }
    return -1;
}

double frequency(const std::vector<float> &x, std::size_t from, std::size_t n) // by zero crossings
{
    int crossings = 0;
    for (std::size_t i = from + 1; i < from + n; ++i)
        crossings += x[i - 1] < 0 && x[i] >= 0;
    return crossings * double(SongRate) / double(n);
}

} // namespace

class TestLive : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void ring()
    {
        Ring<int> r(8);
        const int a[5] = {1, 2, 3, 4, 5};
        int b[5] = {};
        for (int round = 0; round < 5; ++round) { // wraps around
            QVERIFY(r.write(a, 5));
            QVERIFY(!r.write(a, 5));
            QVERIFY(r.read(b, 5));
            QCOMPARE(b[4], 5);
            QVERIFY(!r.read(b, 1));
        }
    }

    // The stems, in pieces from several threads, add up to the input exactly,
    // at the chosen delay.
    void pipelineReconstructs()
    {
        SongPipeline p(smallConfig(), [](int, const float *in, int first, int n, const CancelFlag *) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200)); // longer than a hop
            return split(in, first, n);
        });
        long long t = 0;
        const auto out = play(p, t, 300, noiseAt);
        const long long d = findDelay(out, 2 * SongRate);
        QVERIFY(d > 0);
        QVERIFY2(std::abs(d - 0.8 * SongRate) < 0.15 * SongRate, qPrintable(QString::number(d)));
        for (std::size_t i = 2 * SongRate; i < out.size(); ++i)
            QVERIFY(std::abs(out[i] - noiseAt((long long)i - d)) < 1e-3);
        QCOMPARE(p.interruptions(), 0);
        QVERIFY(std::abs(p.delay() * SongRate - double(d)) < 0.05 * SongRate);
    }

    void muteSoloAndVolumeAreImmediate()
    {
        SongPipeline p(smallConfig(), [](int, const float *in, int first, int n, const CancelFlag *) {
            return split(in, first, n);
        });
        long long t = 0;
        auto level = [&](const std::vector<float> &x) { return x.back(); };
        const auto one = [](long long) { return 0.8; };
        QVERIFY(std::abs(level(play(p, t, 150, one)) - 0.8f) < 1e-4);
        p.setMute(1, true);
        QVERIFY(std::abs(level(play(p, t, 3, one)) - 0.2f) < 1e-4);
        QVERIFY(p.audible(0) && !p.audible(1));
        p.setSolo(1, true); // solo wins over mute, as in the main app
        QVERIFY(std::abs(level(play(p, t, 3, one)) - 0.6f) < 1e-4);
        p.setGain(1, 0.5f);
        QVERIFY(std::abs(level(play(p, t, 3, one)) - 0.3f) < 1e-4);
        p.setMasterGain(0.0f);
        QVERIFY(std::abs(level(play(p, t, 3, one))) < 1e-6);
        QVERIFY(p.takePeak(1) > 0.29f);
    }

    void transposes()
    {
        SongPipeline p(smallConfig(), [](int, const float *in, int first, int n, const CancelFlag *) {
            return split(in, first, n);
        });
        long long t = 0;
        const auto sine = [](long long i) { return 0.5 * std::sin(2 * std::numbers::pi * 440 * double(i) / SongRate); };
        const auto before = play(p, t, 200, sine);
        QVERIFY(std::abs(frequency(before, SongRate, SongRate / 2) - 440) < 4);
        p.setSemitones(12);
        const auto up = play(p, t, 120, sine);
        QVERIFY(std::abs(frequency(up, SongRate / 2, SongRate / 2) - 880) < 6);
        p.setSemitones(0.5);
        const auto half = play(p, t, 200, sine);
        QVERIFY(std::abs(frequency(half, SongRate / 2, SongRate) - 440 * std::pow(2, 0.5 / 12)) < 2);
        p.setSemitones(0);
        const auto after = play(p, t, 120, sine);
        QVERIFY(std::abs(frequency(after, SongRate / 2, SongRate / 2) - 440) < 4);
        QCOMPARE(p.interruptions(), 0);
        for (const auto &x : {before, up, after}) // no clicks when switching
            for (std::size_t i = 1; i < x.size(); ++i)
                QVERIFY(std::abs(x[i] - x[i - 1]) < 0.12);
    }

    // Late segments: a pause, then everything again, with a longer delay.
    void lateSegmentsLengthenTheDelay()
    {
        std::atomic<int> sleepMs{50};
        PipelineConfig config = smallConfig();
        config.workers = 10; // enough for segments of 0.9 s: late, but not too slow
        SongPipeline p(config, [&](int, const float *in, int first, int n, const CancelFlag *) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
            return split(in, first, n);
        });
        long long t = 0;
        auto all = play(p, t, 200, noiseAt);
        sleepMs = 900;
        auto more = play(p, t, 500, noiseAt);
        all.insert(all.end(), more.begin(), more.end());
        QVERIFY(p.interruptions() >= 1);
        QVERIFY(p.playing());
        const long long d = findDelay(all, all.size() - 2000);
        QVERIFY2(d > 0.9 * SongRate, qPrintable(QString::number(d)));
    }

    // The hop and the delay leave enough time for the segments.
    void tuning()
    {
        PipelineConfig fast, slow;
        tune(fast, 0.1);
        tune(slow, 2.0);
        QCOMPARE(fast.hop, int(MinHopS * SongRate));
        QVERIFY(fast.delayS < 2.0);
        QVERIFY(slow.hop > 2.0 * SongRate);
        QVERIFY(slow.delayS > 2 * 2.0 + CrossfadeS + ContextS);

        // Played with segments as slow as measured: no interruptions.
        PipelineConfig config = smallConfig();
        tune(config, 0.3);
        SongPipeline p(config, [](int, const float *in, int first, int n, const CancelFlag *) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return split(in, first, n);
        });
        long long t = 0;
        const auto out = play(p, t, 500, noiseAt);
        QCOMPARE(p.interruptions(), 0LL);
        const long long d = findDelay(out, out.size() - 2000);
        QVERIFY2(std::abs(d - config.delayS * SongRate) < 0.15 * SongRate, qPrintable(QString::number(d)));
    }

    void delayCanBeChanged()
    {
        SongPipeline p(smallConfig(), [](int, const float *in, int first, int n, const CancelFlag *) {
            return split(in, first, n);
        });
        long long t = 0;
        auto all = play(p, t, 150, noiseAt);
        for (double target : {2.5, 2.0}) {
            p.setDelay(target);
            const auto more = play(p, t, 300, noiseAt);
            all.insert(all.end(), more.begin(), more.end());
            const long long d = findDelay(all, all.size() - 2000);
            QVERIFY2(std::abs(d - target * SongRate) < 0.15 * SongRate, qPrintable(QString::number(d)));
        }
    }

    void silenceIsNotSeparated()
    {
        std::atomic<int> calls{0};
        SongPipeline p(smallConfig(), [&](int, const float *in, int first, int n, const CancelFlag *) {
            ++calls;
            return split(in, first, n);
        });
        long long t = 0;
        play(p, t, 200, [](long long) { return 0.0; });
        QCOMPARE(calls.load(), 0);
        play(p, t, 50, noiseAt);
        QVERIFY(calls.load() > 0);
    }

    void separationErrorsAreReported()
    {
        SongPipeline p(smallConfig(), [](int, const float *, int, int, const CancelFlag *) -> std::vector<float> {
            throw Error(QStringLiteral("broken"));
        });
        long long t = 0;
        play(p, t, 150, noiseAt);
        QCOMPARE(p.error(), QStringLiteral("broken"));
    }

    // Every guitarix plugin installed loads, processes and keeps its settings.
    void guitarixPlugins()
    {
        Lv2Host host;
        int tested = 0;
        for (const EffectInfo &e : host.effects()) {
            if (!e.id.contains(QLatin1String("guitarix"), Qt::CaseInsensitive))
                continue;
            EffectPtr effect = host.load(e.id, 48000, 128);
            std::vector<float> l(128), r(128);
            float peak = 0;
            for (int b = 0; b < 100; ++b) {
                for (int i = 0; i < 128; ++i)
                    l[i] = r[i] = 0.3f * std::sin(2 * std::numbers::pi_v<float> * 220 * float(b * 128 + i) / 48000);
                bool stereo = false;
                effect->process(l.data(), r.data(), 128, stereo);
                QCOMPARE(stereo, e.outputs > 1);
                for (int i = 0; i < 128; ++i) {
                    QVERIFY2(std::isfinite(l[i]), qPrintable(e.name));
                    peak = std::max(peak, std::abs(l[i]));
                }
            }
            QVERIFY2(peak < 100, qPrintable(e.name));
            QVERIFY2(!effect->saveState().isEmpty(), qPrintable(e.name));
            ++tested;
        }
        if (!tested)
            QSKIP("No guitarix plugins installed.");
        qInfo("%d plugins", tested);
    }

    void effectStateAndChain()
    {
        Lv2Host host;
        const auto &all = host.effects();
        if (std::none_of(all.begin(), all.end(), [](const EffectInfo &e) { return e.id == QLatin1String(GxAmp); }))
            QSKIP("gx_amp isn't installed.");
        EffectPtr a = host.load(QString::fromLatin1(GxAmp), 48000, 64), b = host.load(a->info().id, 48000, 64);
        const EffectParam *number = nullptr;
        for (const EffectParam &p : a->params())
            if (p.kind == EffectParam::Kind::Number && !number)
                number = &p;
        QVERIFY(number);
        const float v = number->min + 0.3f * (number->max - number->min);
        a->setValue(number->index, v);
        b->restoreState(a->saveState());
        QVERIFY(std::abs(b->value(number->index) - v) < 1e-4);

        EffectChain chain;
        chain.set({a});
        std::vector<float> l(64, 0.1f), r(64, 0.1f);
        bool stereo = false;
        a->bypass = true;
        chain.process(l.data(), r.data(), 64, stereo);
        QCOMPARE(l[63], 0.1f);
        a->bypass = false;
        chain.process(l.data(), r.data(), 64, stereo);
        QVERIFY(l[63] != 0.1f);
        QVERIFY_THROWS_EXCEPTION(EffectError, host.load(QStringLiteral("urn:none"), 48000, 64));
    }

    // Plugins computing filters in their workers at the same time (they share
    // FFTW's planner, which isn't thread-safe).
    void workersDontCollide()
    {
        Lv2Host host;
        std::vector<EffectPtr> amps;
        try {
            for (int i = 0; i < 6; ++i)
                amps.push_back(host.load(QString::fromLatin1(GxAmp), 48000, 64));
        } catch (const EffectError &) {
            QSKIP("gx_amp isn't installed.");
        }
        std::vector<float> l(64), r(64);
        for (int b = 0; b < 300; ++b) {
            for (const EffectPtr &a : amps) {
                if (b % 20 == 0) // new tone stack and cabinet: new filters
                    for (const EffectParam &p : a->params())
                        if (p.kind != EffectParam::Kind::File)
                            a->setValue(p.index, p.min + (p.max - p.min) * float((b / 20) % 5) / 4);
                bool stereo = true;
                a->process(l.data(), r.data(), 64, stereo);
            }
            if (b == 100)
                amps.push_back(host.load(QString::fromLatin1(GxAmp), 48000, 64));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    void windowKeepsItsSettings()
    {
        QTemporaryDir dir;
        const QString file = dir.filePath(QStringLiteral("live.json"));
        bool amp = false;
        {
            LiveWindow w(file);
            QVERIFY(!w.isRunning());
            try {
                w.addEffect(QString::fromLatin1(GxAmp), {}, true);
                amp = true;
            } catch (const EffectError &) {
            }
            w.saveSettings();
        }
        QFile f(file);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QVERIFY(QJsonDocument::fromJson(f.readAll()).isObject());
        LiveWindow w(file);
        QCOMPARE(w.effectCount(), amp ? 1 : 0);
        if (amp) {
            QVERIFY(w.effects()[0]->bypass);
            w.removeEffect(0);
            QCOMPARE(w.effectCount(), 0);
        }
    }
};

int main(int argc, char **argv)
{
    qputenv("QT_QPA_PLATFORM", "offscreen");
    qputenv("PIPEWIRE_REMOTE", "btg-test-none"); // never the user's sound
    QApplication app(argc, argv);
    TestLive test;
    return QTest::qExec(&test, argc, argv);
}

#include "test_live.moc"
