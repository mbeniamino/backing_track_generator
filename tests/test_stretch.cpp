// The phase vocoder and resampler: ported from the Python app's tests, plus a
// comparison with the Python implementation's output (tests/data, made by
// make_stretch_reference.py).

#include "audio_io.h"
#include "resample.h"
#include "stretch.h"

#include <QDir>
#include <QTest>

#include <unsupported/Eigen/FFT>

#include <cmath>
#include <numbers>
#include <random>

using namespace btg;

namespace {

constexpr int SR = 44100;
constexpr double Pi = std::numbers::pi;

AudioBuffer tone(std::initializer_list<double> freqs, double seconds = 1.0)
{
    AudioBuffer a(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a.frames(); ++i) {
        double v = 0;
        for (double f : freqs)
            v += std::sin(2 * Pi * f * double(i) / SR);
        a.samples[2 * i] = a.samples[2 * i + 1] = float(v * 0.4 / double(freqs.size()));
    }
    return a;
}

std::vector<double> channel(const AudioBuffer &a, int c, std::size_t from = 0, std::size_t to = SIZE_MAX)
{
    to = std::min(to, a.frames());
    std::vector<double> out;
    for (std::size_t i = from; i < to; ++i)
        out.push_back(a.samples[2 * i + c]);
    return out;
}

double rms(const std::vector<double> &v)
{
    double s = 0;
    for (double x : v)
        s += x * x;
    return std::sqrt(s / double(std::max<std::size_t>(v.size(), 1)));
}

double sdrDb(const AudioBuffer &ref, const AudioBuffer &est)
{
    double s = 0, e = 0;
    for (std::size_t i = 0; i < std::min(ref.samples.size(), est.samples.size()); ++i) {
        s += double(ref.samples[i]) * ref.samples[i];
        const double d = double(ref.samples[i]) - est.samples[i];
        e += d * d;
    }
    return 10 * std::log10(s / std::max(e, 1e-30));
}

// Spectrum magnitude of a Hann-windowed signal, zero-padded to a power of two;
// scaled so a sine of amplitude A gives a peak of about A.
struct Spectrum
{
    std::vector<double> mag;
    double binHz;
};

Spectrum spectrum(const std::vector<double> &x, bool sineScale = true)
{
    std::size_t n = 1;
    while (n < x.size())
        n *= 2;
    std::vector<double> w(n, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) // numpy.hanning (symmetric)
        w[i] = x[i] * (0.5 - 0.5 * std::cos(2 * Pi * double(i) / double(x.size() - 1)));
    Eigen::FFT<double> fft;
    fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
    std::vector<std::complex<double>> spec(n / 2 + 1);
    fft.fwd(spec.data(), w.data(), Eigen::Index(n));
    Spectrum s{std::vector<double>(spec.size()), double(SR) / double(n)};
    for (std::size_t k = 0; k < spec.size(); ++k)
        s.mag[k] = std::abs(spec[k]) * (sineScale ? 4.0 / double(x.size()) : 1.0);
    return s;
}

QString dataFile(const QString &name)
{
    return QDir(QStringLiteral(BTG_TEST_DATA_DIR)).filePath(name);
}

// Drum-like hits: decaying noise bursts every 0.5 s.
std::pair<AudioBuffer, std::vector<long>> hits(double seconds = 3.0)
{
    std::mt19937 rng(0);
    std::normal_distribution<float> nd;
    AudioBuffer x(std::size_t(SR * seconds), SR);
    std::vector<long> starts;
    for (long p = SR / 4; p < long(x.frames()) - SR / 2; p += SR / 2) {
        starts.push_back(p);
        for (long i = 0; i < 4000; ++i) {
            const float v = nd(rng) * float(std::exp(-double(i) / 600));
            x.samples[2 * (p + i)] += v;
            x.samples[2 * (p + i) + 1] += v;
        }
    }
    return {x, starts};
}

double attackToPreEchoDb(const AudioBuffer &y, const std::vector<long> &starts, double ratio)
{
    double post = 0, pre = 0;
    for (long p : starts) {
        const long q = long(p * ratio);
        for (long i = q; i < q + 441; ++i)
            post += double(y.samples[2 * i]) * y.samples[2 * i];
        for (long i = q - 1323; i < q; ++i)
            pre += double(y.samples[2 * i]) * y.samples[2 * i];
    }
    return 10 * std::log10(post / pre);
}

} // namespace

class TestStretch : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void pitchFractionIsAccurate()
    {
        for (double s = -12; s <= 12; s += stretch::SemitoneStep) {
            const PitchFraction f = pitchFraction(s);
            const double cents = 1200 * std::log2(f.value()) - 100 * s;
            QVERIFY2(std::abs(cents) < 0.03 && f.den <= 512, qPrintable(QString::number(s)));
        }
        QVERIFY(pitchFraction(0).isUnity());
        QCOMPARE(pitchFraction(12).value(), 2.0);
    }

    void windowSizes()
    {
        QCOMPARE(windowSize(SR, profileFor(QStringLiteral("other"))), 2048);
        QCOMPARE(windowSize(SR, profileFor(QStringLiteral("drums"))), 1024);
        QCOMPARE(windowSize(SR, profileFor(QStringLiteral("bass"))), 4096);
        QVERIFY(profileFor(QStringLiteral("vocals")).formant);
    }

    void resampleIsClean_data()
    {
        QTest::addColumn<int>("up");
        QTest::addColumn<int>("down");
        for (auto [u, d] : {std::pair{37, 44}, {44, 37}, {1, 2}, {2, 1}, {89, 84}})
            QTest::newRow(qPrintable(QStringLiteral("%1/%2").arg(u).arg(d))) << u << d;
    }

    void resampleIsClean()
    {
        QFETCH(int, up);
        QFETCH(int, down);
        const AudioBuffer x = tone({1000.0});
        const AudioBuffer y = resample(x, up, down);
        QCOMPARE((long long)y.frames(), ((long long)x.frames() * up + down - 1) / down);
        std::vector<double> err, ideal;
        for (std::size_t n = 2000; n + 2000 < y.frames(); ++n) {
            const double v = 0.4 * std::sin(2 * Pi * 1000 * double(n) * down / (double(up) * SR));
            ideal.push_back(v);
            err.push_back(y.samples[2 * n] - v);
        }
        QVERIFY2(20 * std::log10(rms(err) / rms(ideal)) < -80, qPrintable(QString::number(rms(err))));
    }

    void resampleRemovesWhatWouldAlias()
    {
        const AudioBuffer y = resample(tone({15000.0}, 0.5), 1, 2); // above the new Nyquist
        QVERIFY(rms(channel(y, 0, 1000, y.frames() - 1000)) < 1e-4);
    }

    void stretchKeepsPitchAndLevel_data()
    {
        QTest::addColumn<double>("ratio");
        QTest::addColumn<QString>("profile");
        for (double r : {0.5, 0.8, 1.0, 1.25, 2.0, 4.0})
            for (const char *p : {"other", "drums", "bass"})
                QTest::newRow(qPrintable(QStringLiteral("%1 %2").arg(r).arg(QLatin1String(p))))
                    << r << QString::fromLatin1(p);
    }

    void stretchKeepsPitchAndLevel()
    {
        QFETCH(double, ratio);
        QFETCH(QString, profile);
        // The drums window (23 ms) can't separate partials 110 Hz apart cleanly:
        // space them wider there.
        const bool drums = profile == QLatin1String("drums");
        const double p1 = drums ? 440 : 220, p2 = drums ? 660 : 330;
        const AudioBuffer x = tone({p1, p2});
        const AudioBuffer y = timeStretch(x, ratio, profileFor(profile));
        QCOMPARE((long long)y.frames(), (long long)std::nearbyint(double(x.frames()) * ratio));
        const Spectrum s = spectrum(channel(y, 0, y.frames() / 8, y.frames() - y.frames() / 8));
        double elsewhere = 0;
        for (std::size_t k = 0; k < s.mag.size(); ++k) {
            const double f = double(k) * s.binHz;
            if (std::abs(f - p1) > 25 && std::abs(f - p2) > 25)
                elsewhere = std::max(elsewhere, s.mag[k]);
        }
        for (double p : {p1, p2}) { // each partial where it was, at about its level (0.2)
            double best = 0, bestF = 0;
            for (std::size_t k = 0; k < s.mag.size(); ++k) {
                const double f = double(k) * s.binHz;
                if (std::abs(f - p) < 10 && s.mag[k] > best) {
                    best = s.mag[k];
                    bestF = f;
                }
            }
            QVERIFY2(std::abs(best - 0.2) < 0.04, qPrintable(QString::number(best)));
            QVERIFY2(std::abs(bestF - p) <= 2 + s.binHz / 2, qPrintable(QString::number(bestF)));
        }
        QVERIFY2(elsewhere < 0.2 / 100, qPrintable(QString::number(elsewhere))); // nothing above -40 dB
    }

    void unitRatioIsNearlyTransparent()
    {
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        AudioBuffer x(SR, SR);
        for (float &v : x.samples)
            v = nd(rng);
        const AudioBuffer y = timeStretch(x, 1.0, {0.046, false});
        QVERIFY(sdrDb(x, y) > 40);
    }

    void stereoImageIsPreserved()
    {
        // Right channel = left delayed by 0.5 ms: the inter-channel phase must survive.
        AudioBuffer x(SR, SR);
        for (std::size_t i = 0; i < x.frames(); ++i) {
            const double t = double(i) / SR;
            x.samples[2 * i] = float(std::sin(2 * Pi * 440 * t));
            x.samples[2 * i + 1] = float(std::sin(2 * Pi * 440 * (t - 0.0005)));
        }
        const AudioBuffer y = timeStretch(x, 1.5);
        // phase of the 440 Hz component in each channel (correlation with a complex exponential)
        std::complex<double> l, r;
        for (std::size_t i = SR / 4; i < y.frames() - SR / 4; ++i) {
            const std::complex<double> e = std::polar(1.0, -2 * Pi * 440 * double(i) / SR);
            l += double(y.samples[2 * i]) * e;
            r += double(y.samples[2 * i + 1]) * e;
        }
        const double lag = std::arg(l / r);
        QVERIFY2(std::abs(lag - 2 * Pi * 440 * 0.0005) < 0.05, qPrintable(QString::number(lag)));
    }

    void transientResetSharpensAttacks_data()
    {
        QTest::addColumn<double>("ratio");
        for (double r : {0.8, 1.19, 1.5})
            QTest::newRow(qPrintable(QString::number(r))) << r;
    }

    void transientResetSharpensAttacks()
    {
        QFETCH(double, ratio);
        const auto [x, starts] = hits();
        const StretchProfile drums = profileFor(QStringLiteral("drums"));
        const AudioBuffer with = timeStretch(x, ratio, drums);
        const AudioBuffer without = timeStretch(x, ratio, {drums.windowS, false});
        QVERIFY(attackToPreEchoDb(with, starts, ratio) > attackToPreEchoDb(without, starts, ratio) + 1);
    }

    void formantsStayInPlace()
    {
        // A buzzy "voice": harmonics of 150 Hz shaped by a formant at 800 Hz.
        AudioBuffer x(SR, SR);
        std::vector<double> v(SR, 0.0);
        double peak = 0;
        for (int i = 0; i < SR; ++i) {
            const double t = double(i) / SR;
            for (int h = 1; h < 40; ++h)
                v[i] += std::exp(-std::pow((h * 150.0 - 800) / 300, 2)) * std::sin(2 * Pi * h * 150 * t);
            peak = std::max(peak, std::abs(v[i]));
        }
        for (int i = 0; i < SR; ++i)
            x.samples[2 * i] = x.samples[2 * i + 1] = float(0.2 * v[i] / peak);

        auto formantPeak = [](const AudioBuffer &y) {
            const auto inner = channel(y, 0, SR / 4, y.frames() - SR / 4);
            const Spectrum s = spectrum(inner, false);
            // smooth over the harmonics to see the envelope: 400 bins of the
            // unpadded spectrum, as in the Python test
            const double widthHz = 400.0 * SR / double(inner.size());
            const int w = std::max(1, int(widthHz / s.binHz));
            double best = 0, bestF = 0, acc = 0;
            for (std::size_t k = 0; k < s.mag.size(); ++k) {
                acc += s.mag[k];
                if (k >= std::size_t(w))
                    acc -= s.mag[k - w];
                const double f = (double(k) - w / 2.0) * s.binHz;
                if (acc > best) {
                    best = acc;
                    bestF = f;
                }
            }
            return bestF;
        };
        const int up = 5;
        const double plain = formantPeak(shift(x, up, 100, profileFor(QStringLiteral("other"))));
        const double kept = formantPeak(shift(x, up, 100, profileFor(QStringLiteral("vocals"))));
        const double moved = 800 * std::pow(2.0, up / 12.0);
        QVERIFY2(std::abs(plain / moved - 1) < 0.1, qPrintable(QString::number(plain))); // moved with pitch
        QVERIFY2(std::abs(kept / 800 - 1) < 0.1, qPrintable(QString::number(kept))); // stayed
    }

    void shiftReportsProgressAndCancels()
    {
        const AudioBuffer x = tone({220.0}, 5.0);
        std::vector<double> seen;
        shift(x, 3, 90, {}, nullptr, [&](double f) { seen.push_back(f); });
        QVERIFY(std::is_sorted(seen.begin(), seen.end()));
        QVERIFY(std::abs(seen.back() - 1.0) < 1e-6);
        CancelFlag cancel{true};
        QVERIFY_THROWS_EXCEPTION(Cancelled, shift(x, 3, 90, {}, &cancel));
    }

    void tinyInputs()
    {
        QCOMPARE(timeStretch(AudioBuffer(10, SR), 2.0).frames(), std::size_t(20));
        QCOMPARE(timeStretch(AudioBuffer(3, SR), 0.5).frames(), std::size_t(2));
        for (float v : shift(AudioBuffer(100, SR), 4, 80).samples)
            QVERIFY(std::isfinite(v));
    }

    // ----- streaming -------------------------------------------------------------------

    void streamFromStartMatchesOffline_data()
    {
        QTest::addColumn<int>("semitones");
        QTest::addColumn<int>("speed");
        QTest::addColumn<QString>("name");
        QTest::newRow("0 80 drums") << 0 << 80 << QStringLiteral("drums");
        QTest::newRow("3 90 vocals") << 3 << 90 << QStringLiteral("vocals");
        QTest::newRow("-5 125 bass") << -5 << 125 << QStringLiteral("bass");
        QTest::newRow("0 100 other") << 0 << 100 << QStringLiteral("other");
        QTest::newRow("12 50 other") << 12 << 50 << QStringLiteral("other");
    }

    void streamFromStartMatchesOffline()
    {
        QFETCH(int, semitones);
        QFETCH(int, speed);
        QFETCH(QString, name);
        std::mt19937 rng(2);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        auto x = std::make_shared<AudioBuffer>(2 * SR, SR);
        for (float &v : x->samples)
            v = nd(rng);
        const StretchProfile profile = profileFor(name);
        const AudioBuffer offline = shift(*x, semitones, speed, profile);
        StreamShifter sh(x, semitones, speed, profile);
        const long sizes[] = {1, 1023, 4096, 333, 8192}; // any read sizes
        std::vector<float> streamed;
        for (int i = 0; (long)streamed.size() / 2 < (long)offline.frames() - 4096; ++i) {
            const auto part = sh.read(sizes[i % 5]);
            streamed.insert(streamed.end(), part.begin(), part.end());
        }
        // the very end differs (the offline output is cut there)
        const std::size_t n = std::min(streamed.size() / 2, offline.frames() - 200);
        double worst = 0;
        for (std::size_t i = 0; i < 2 * n; ++i)
            worst = std::max(worst, double(std::abs(streamed[i] - offline.samples[i])));
        QVERIFY2(worst < 1e-5, qPrintable(QString::number(worst)));
    }

    void streamFromMiddleSoundsTheSame_data()
    {
        QTest::addColumn<int>("semitones");
        QTest::addColumn<int>("speed");
        QTest::newRow("0 75") << 0 << 75;
        QTest::newRow("4 100") << 4 << 100;
        QTest::newRow("-7 140") << -7 << 140;
    }

    void streamFromMiddleSoundsTheSame()
    {
        QFETCH(int, semitones);
        QFETCH(int, speed);
        auto x = std::make_shared<AudioBuffer>(tone({220.0, 330.0}, 4.0));
        const AudioBuffer offline = shift(*x, semitones, speed);
        const long long start = (long long)offline.frames() / 2;
        AudioBuffer streamed(SR / 2, SR);
        StreamShifter(x, semitones, speed, {}, start).read(SR / 2, streamed.samples.data());
        AudioBuffer ref(SR / 2, SR);
        std::copy_n(offline.samples.begin() + 2 * start, SR, ref.samples.begin());
        const std::size_t warm = 4096; // fresh phases: the first window differs
        const auto a = channel(streamed, 0, warm), b = channel(ref, 0, warm);
        QVERIFY(std::abs(rms(a) / rms(b) - 1) < 0.03);
        const Spectrum sa = spectrum(a), sb = spectrum(b);
        // correlation of the two magnitude spectra
        double ma = 0, mb = 0;
        for (std::size_t k = 0; k < sa.mag.size(); ++k) {
            ma += sa.mag[k];
            mb += sb.mag[k];
        }
        ma /= double(sa.mag.size());
        mb /= double(sb.mag.size());
        double sab = 0, saa = 0, sbb = 0;
        for (std::size_t k = 0; k < sa.mag.size(); ++k) {
            sab += (sa.mag[k] - ma) * (sb.mag[k] - mb);
            saa += (sa.mag[k] - ma) * (sa.mag[k] - ma);
            sbb += (sb.mag[k] - mb) * (sb.mag[k] - mb);
        }
        QVERIFY(sab / std::sqrt(saa * sbb) > 0.99);
    }

    // ----- against the Python implementation -------------------------------------------------

    void matchesPythonImplementation_data()
    {
        streamFromStartMatchesOffline_data();
    }

    void matchesPythonImplementation()
    {
        QFETCH(int, semitones);
        QFETCH(int, speed);
        QFETCH(QString, name);
        const AudioBuffer x = loadAudio(dataFile(QStringLiteral("stretch_input.wav")));
        const AudioBuffer ref =
            loadAudio(dataFile(QStringLiteral("stretch_%1_%2_%3.flac").arg(semitones).arg(speed).arg(name)));
        const AudioBuffer y = shift(x, semitones, speed, profileFor(name));
        QCOMPARE(y.frames(), ref.frames());
        const double sdr = sdrDb(ref, y);
        qInfo("SDR vs Python: %.1f dB", sdr);
        // Measured 114-131 dB (the 24-bit FLAC references limit it to ~130 dB).
        QVERIFY2(sdr > 100, qPrintable(QString::number(sdr)));
    }
};

QTEST_GUILESS_MAIN(TestStretch)
#include "test_stretch.moc"
