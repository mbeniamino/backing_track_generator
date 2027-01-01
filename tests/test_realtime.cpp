// The real-time rendering session (the engine tests come with the engine).

#include "realtime.h"
#include "stretch.h"

#include <QTest>

#include <chrono>
#include <cmath>
#include <functional>
#include <numbers>
#include <random>
#include <thread>

using namespace btg;

namespace {

constexpr int SR = 44100;

AudioPtr tone(double freq, double seconds = 4.0, double level = 0.3)
{
    auto a = std::make_shared<AudioBuffer>(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a->frames(); ++i)
        a->samples[2 * i] = a->samples[2 * i + 1] =
            float(level * std::sin(2 * std::numbers::pi * freq * double(i) / SR));
    return a;
}

std::unique_ptr<StreamSession> sessionFor(const std::vector<NamedAudio> &tracks, double semitones, int speed,
                                          long long start = 0)
{
    const long long length = processedLength((long long)tracks[0].audio->frames(), speed);
    return std::make_unique<StreamSession>(tracks, SR, semitones, speed, length, start);
}

bool waitFor(const std::function<bool()> &cond, double timeoutS = 10.0)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutS);
    while (!cond()) {
        if (std::chrono::steady_clock::now() > deadline)
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

} // namespace

class TestRealtime : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void rendersAheadAndMatchesTheShifter()
    {
        const std::vector<NamedAudio> tracks{{QStringLiteral("bass"), tone(110)}, {QStringLiteral("vocals"), tone(440)}};
        auto s = sessionFor(tracks, 3, 90, SR);
        // primed before any request
        QVERIFY(waitFor([&] { return s->available(SR) >= (long long)(realtime::PrimeS * SR); }));
        s->setWants(SR); // the playhead is there: render further ahead
        QVERIFY(waitFor([&] { return s->available(SR) >= (long long)(realtime::AheadS * SR); }));
        const auto expected =
            StreamShifter(tracks[1].audio, 3, 90, profileFor(QStringLiteral("vocals")), SR).read(5000);
        std::vector<float> got(10000);
        s->read(1, SR, 5000, got.data());
        for (std::size_t i = 0; i < got.size(); ++i)
            QVERIFY(std::abs(got[i] - expected[i]) < 1e-6f);
        QCOMPARE(s->available(SR - 1), 0LL); // nothing before where it started
        std::vector<float> none(200, 1.0f);
        s->read(0, 0, 100, none.data());
        QVERIFY(std::all_of(none.begin(), none.end(), [](float v) { return v == 0.0f; })); // not ready: zeros
    }

    void followsThePlayheadAndDropsWhatIsntWanted()
    {
        auto s = sessionFor({{QStringLiteral("other"), tone(220)}}, 0, 100);
        QVERIFY(waitFor([&] { return s->available(0) > 0; }));
        s->setWants(2 * SR); // a seek far away: a new segment there
        QVERIFY(waitFor([&] { return s->available(2 * SR) > 0; }));
        QVERIFY(waitFor([&] { return s->available(0) == 0; })); // the old one dropped
        s->setWants(2 * SR, {SR / 2}); // e.g. the loop start: primed too
        QVERIFY(waitFor([&] { return s->available(SR / 2) >= (long long)(realtime::PrimeS * SR); }));
        QVERIFY(s->available(2 * SR) > 0);
    }

    void stopsAtItsEnd()
    {
        auto s = sessionFor({{QStringLiteral("other"), tone(220, 1.0)}}, 0, 100, SR - 3000);
        QVERIFY(waitFor([&] { return s->available(SR - 3000) == 3000; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        QCOMPARE(s->available(SR - 3000), 3000LL);
        QCOMPARE(s->available(SR), 0LL);
    }

    void closeStopsRendering()
    {
        auto s = sessionFor({{QStringLiteral("other"), tone(220)}}, 2, 100);
        QVERIFY(waitFor([&] { return s->available(0) > 0; }));
        s->close();
        QVERIFY(s->closed());
        QCOMPARE(s->available(0), 0LL);
        QVERIFY(!s->error());
    }

    void sixTracksRenderFasterThanRealTime()
    {
        // A whole song's worth of stems at a pitch and speed change: the session
        // must keep up with playback with plenty of margin.
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<NamedAudio> tracks;
        for (const char *name : {"vocals", "guitar", "piano", "other", "bass", "drums"}) {
            auto a = std::make_shared<AudioBuffer>(std::size_t(12 * SR), SR);
            for (float &v : a->samples)
                v = nd(rng);
            tracks.push_back({QString::fromLatin1(name), a});
        }
        auto s = sessionFor(tracks, 3, 90);
        const auto t0 = std::chrono::steady_clock::now();
        long long pos = 0;
        const long long target = 8 * SR; // keep moving the playhead to the end of what's ready
        while (pos < target) {
            s->setWants(pos);
            pos += std::max(0LL, s->available(pos) - 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            QVERIFY(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(8)); // real time at worst
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        qInfo("6 tracks, +3 st, 90 %%: %.1f s of audio in %.2f s (%.1fx real time)", double(target) / SR, seconds,
              double(target) / SR / seconds);
        QVERIFY(double(target) / SR / seconds > 2.0);
    }
};

QTEST_GUILESS_MAIN(TestRealtime)
#include "test_realtime.moc"
