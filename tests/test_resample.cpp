#include "resample.h"

#include <QTest>

#include <cmath>
#include <numbers>

using namespace btg;

namespace {

AudioBuffer sine(double freq, int sr, std::size_t frames)
{
    AudioBuffer a(frames, sr);
    for (std::size_t i = 0; i < frames; ++i) {
        const float v = float(std::sin(2 * std::numbers::pi * freq * double(i) / sr));
        a.samples[2 * i] = v;
        a.samples[2 * i + 1] = -v;
    }
    return a;
}

} // namespace

class TestResample : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void lengthAndRate()
    {
        const AudioBuffer out = resampleTo(sine(440, 48000, 48001), 44100);
        QCOMPARE(out.sampleRate, 44100);
        QCOMPARE(out.frames(), std::size_t((48001LL * 147 + 159) / 160)); // ceil
    }

    void sameRateIsUnchanged()
    {
        const AudioBuffer in = sine(440, 44100, 100);
        QCOMPARE(resampleTo(in, 44100).samples, in.samples);
    }

    void sineSurvives()
    {
        // 1 kHz at 48 kHz -> 44.1 kHz: compare with the ideal sine, away from the edges.
        const AudioBuffer out = resampleTo(sine(1000, 48000, 48000), 44100);
        double err = 0;
        for (std::size_t i = 1000; i < out.frames() - 1000; ++i) {
            const double ideal = std::sin(2 * std::numbers::pi * 1000 * double(i) / 44100);
            err = std::max(err, std::abs(out.samples[2 * i] - ideal));
            QVERIFY(std::abs(out.samples[2 * i] + out.samples[2 * i + 1]) < 1e-6);
        }
        QVERIFY2(err < 1e-3, qPrintable(QString::number(err)));
    }

    void aboveNewNyquistIsRemoved()
    {
        // 30 kHz is well above 22.05 kHz: it must not alias back into the band.
        // (The Python implementation gives 1.07e-5 here; just above the cutoff,
        // in the transition band, e.g. 23 kHz from 48 kHz, both give 0.0193.)
        const AudioBuffer out = resampleTo(sine(30000, 96000, 96000), 44100);
        double peak = 0;
        for (std::size_t i = 1000; i < out.frames() - 1000; ++i)
            peak = std::max(peak, double(std::abs(out.samples[2 * i])));
        QVERIFY2(peak < 1e-4, qPrintable(QString::number(peak)));
    }

    void cancel()
    {
        CancelFlag flag{true};
        QVERIFY_THROWS_EXCEPTION(Cancelled, resampleTo(sine(440, 48000, 1000), 44100, &flag));
    }
};

QTEST_GUILESS_MAIN(TestResample)
#include "test_resample.moc"
