#include "transpose.h"

#include <QTest>

#include <unsupported/Eigen/FFT>

#include <chrono>
#include <cmath>
#include <numbers>
#include <thread>

using namespace btg;

namespace {

constexpr int SR = 44100;

AudioPtr sine(double freq, double seconds = 1.0)
{
    auto a = std::make_shared<AudioBuffer>(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a->frames(); ++i)
        a->samples[2 * i] = a->samples[2 * i + 1] =
            float(0.4 * std::sin(2 * std::numbers::pi * freq * double(i) / SR));
    return a;
}

// Strongest frequency of frames [from, to) of the left channel (Hann window, zero-padded 8x).
double dominantFreq(const AudioBuffer &x, std::size_t from, std::size_t to)
{
    const std::size_t len = to - from;
    std::size_t n = 1;
    while (n < 8 * len)
        n *= 2;
    std::vector<double> w(n, 0.0);
    for (std::size_t i = 0; i < len; ++i)
        w[i] = x.samples[2 * (from + i)] * (0.5 - 0.5 * std::cos(2 * std::numbers::pi * double(i) / double(len - 1)));
    Eigen::FFT<double> fft;
    fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
    std::vector<std::complex<double>> spec(n / 2 + 1);
    fft.fwd(spec.data(), w.data(), Eigen::Index(n));
    std::size_t best = 0;
    for (std::size_t k = 1; k < spec.size(); ++k)
        if (std::abs(spec[k]) > std::abs(spec[best]))
            best = k;
    return double(best) * SR / double(n);
}

} // namespace

class TestTranspose : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void originalIsIdentity()
    {
        const AudioPtr data = sine(220);
        QCOMPARE(transposeTracks({{QStringLiteral("a"), data}}, 0, 100)[0], data); // the same buffer
    }

    void transposesPitchAndKeepsLength_data()
    {
        QTest::addColumn<double>("semitones");
        for (double s : {-5.0, 0.5, 3.0, 12.0})
            QTest::newRow(qPrintable(QString::number(s))) << s;
    }

    void transposesPitchAndKeepsLength()
    {
        QFETCH(double, semitones);
        const std::vector<NamedAudio> tracks{{QStringLiteral("bass"), sine(220)}, {QStringLiteral("vocals"), sine(330)}};
        std::vector<double> fractions;
        const auto out = transposeTracks(tracks, semitones, 100, [&](double f) { fractions.push_back(f); });
        const double ratio = std::pow(2.0, semitones / 12.0);
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            QCOMPARE(out[i]->frames(), tracks[i].audio->frames());
            const double src = dominantFreq(*tracks[i].audio, SR / 4, SR - SR / 4);
            const double res = dominantFreq(*out[i], SR / 4, SR - SR / 4);
            QVERIFY2(std::abs(res / (src * ratio) - 1) < 0.02, qPrintable(QString::number(res)));
        }
        QVERIFY(std::is_sorted(fractions.begin(), fractions.end()));
        QCOMPARE(fractions.back(), 1.0);
    }

    void cancelStopsQuickly()
    {
        CancelFlag cancel{false};
        std::vector<NamedAudio> tracks;
        for (int i = 0; i < 4; ++i)
            tracks.push_back({QStringLiteral("t%1").arg(i), sine(220, 60)});
        std::thread timer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            cancel = true;
        });
        const auto t0 = std::chrono::steady_clock::now();
        QVERIFY_THROWS_EXCEPTION(Cancelled, transposeTracks(tracks, 4, 100, {}, &cancel));
        timer.join();
        QVERIFY(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)); // a full run takes far longer
    }

    void speedChangesLengthNotPitch_data()
    {
        QTest::addColumn<int>("speed");
        QTest::addColumn<double>("semitones");
        for (auto [sp, se] : {std::pair{80, 0}, {125, 0}, {70, 2}, {50, 12}, {150, -12}})
            QTest::newRow(qPrintable(QStringLiteral("%1 %2").arg(sp).arg(se))) << sp << double(se);
    }

    void speedChangesLengthNotPitch()
    {
        QFETCH(int, speed);
        QFETCH(double, semitones);
        const AudioPtr src = sine(220);
        const AudioPtr out = transposeTracks({{QStringLiteral("bass"), src}}, semitones, speed)[0];
        QCOMPARE((long long)out->frames(), processedLength((long long)src->frames(), speed));
        QVERIFY(std::abs(double(out->frames()) - double(src->frames()) * 100 / speed) <= 1);
        const double f = dominantFreq(*out, SR / 4, out->frames() - SR / 4);
        QVERIFY2(std::abs(f / (220 * std::pow(2.0, semitones / 12.0)) - 1) < 0.02, qPrintable(QString::number(f)));
    }

    void cacheLru()
    {
        auto zeros = std::make_shared<AudioBuffer>(4, SR);
        TranspositionCache c({{QStringLiteral("a"), zeros}}, 2);
        QCOMPARE((*c.get(OriginalVersion))[0], AudioPtr(zeros));
        auto v = [](float x) {
            auto a = std::make_shared<AudioBuffer>(4, SR);
            std::fill(a->samples.begin(), a->samples.end(), x);
            return std::vector<AudioPtr>{a};
        };
        c.put({1, 100}, v(1));
        c.put({2, 100}, v(2));
        QVERIFY(c.get({1, 100})); // touch 1 so 2 is the oldest
        c.put({0, 80}, v(3));
        QVERIFY(!c.get({2, 100}) && c.get({1, 100}) && c.get({0, 80}));
        QCOMPARE(c.cached(), (std::vector<Version>{OriginalVersion, {1, 100}, {0, 80}}));
    }
};

QTEST_GUILESS_MAIN(TestTranspose)
#include "test_transpose.moc"
