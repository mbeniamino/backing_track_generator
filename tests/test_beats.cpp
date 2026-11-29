#include "beat_this.h"
#include "beats.h"

#include <QTemporaryDir>
#include <QTest>

#include <algorithm>
#include <cmath>

using namespace btg;

namespace {

constexpr int SR = 8000;

bool near(double a, double b, double tol = 1e-6)
{
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

bool allNear(const std::vector<double> &a, const std::vector<double> &b)
{
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!near(a[i], b[i], 1e-8))
            return false;
    return true;
}

BeatGrid steady(double bpm = 120.0, int n = 32, double start = 0.5, int perBar = 4, int pickup = 0)
{
    const double ibi = 60 / bpm;
    std::vector<double> beats, downs;
    for (int i = 0; i < n; ++i)
        beats.push_back(start + ibi * i);
    for (int i = pickup; i < n; i += perBar)
        downs.push_back(beats[i]);
    return BeatGrid(beats, downs);
}

std::vector<double> sub(const std::vector<double> &v, std::initializer_list<int> idx)
{
    std::vector<double> out;
    for (int i : idx)
        out.push_back(v[i]);
    return out;
}

float peakAt(const AudioBuffer &a, std::size_t onset, std::size_t len = 200)
{
    float p = 0;
    for (std::size_t i = onset; i < std::min(a.frames(), onset + len); ++i)
        p = std::max(p, std::abs(a.samples[2 * i]));
    return p;
}

std::vector<float> countInPeaks(const CountIn &ci)
{
    std::vector<float> peaks;
    for (int k = 0; k < 4; ++k)
        peaks.push_back(peakAt(ci.audio, std::size_t(std::lround(k * 0.5 * SR))));
    return peaks;
}

} // namespace

class TestBeats : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void beatNumbersWithPickupAndThreeFour()
    {
        const BeatGrid g = steady(120, 10, 0.5, 4, 2); // two pickup beats, then 4/4
        QCOMPARE(g.beatNumbers(), (std::vector<int>{3, 4, 1, 2, 3, 4, 1, 2, 3, 4}));
        const BeatGrid w = steady(120, 9, 0.5, 3);
        QCOMPARE(w.beatNumbers(), (std::vector<int>{1, 2, 3, 1, 2, 3, 1, 2, 3}));
        QCOMPARE(w.beatsPerBarAt(w.beats()[4]), 3);
        const BeatGrid none(steady(120, 6).beats(), {});
        QCOMPARE(none.beatNumbers(), (std::vector<int>{1, 2, 3, 4, 1, 2}));
    }

    void tempoFollowsChanges()
    {
        std::vector<double> beats;
        for (int i = 0; i < 20; ++i)
            beats.push_back(0.5 * i); // 120 BPM
        const double last = beats.back();
        for (int i = 1; i <= 20; ++i)
            beats.push_back(last + 0.4 * i); // then 150 BPM
        std::vector<double> downs;
        for (std::size_t i = 0; i < beats.size(); i += 4)
            downs.push_back(beats[i]);
        const BeatGrid g(beats, downs);
        QVERIFY(near(g.tempoAt(3.0), 120));
        QVERIFY(near(g.tempoAt(beats[30]), 150));
        QVERIFY(near(g.tempoAt(1000), 150)); // past the end: last tempo
        QVERIFY(near(g.tempoAt(-5), 120));
    }

    void doubleAndHalve()
    {
        const BeatGrid g = steady(120, 9);
        const BeatGrid d = applyCorrections(g, {1, false, 0});
        QCOMPARE(d.size(), std::size_t(17));
        QVERIFY(near(d.tempoAt(2), 240));
        QVERIFY(allNear(d.downbeats(), g.downbeats())); // bars unchanged
        const std::vector<int> nums = d.beatNumbers();
        QCOMPARE(std::vector<int>(nums.begin(), nums.begin() + 9), (std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 1}));

        const BeatGrid h = applyCorrections(steady(120, 16, 0.5, 4, 1), {-1, false, 0});
        QVERIFY(near(h.tempoAt(3), 60));
        for (double db : h.downbeats()) // downbeats kept on the grid
            QVERIFY(std::any_of(h.beats().begin(), h.beats().end(), [&](double b) { return near(b, db, 1e-9); }));
        QCOMPARE(h.downbeats().size(), std::size_t(4));
    }

    void halfBeatAndBarOffset()
    {
        const BeatGrid g = steady(120, 9);
        const BeatGrid s = applyCorrections(g, {0, true, 0});
        std::vector<double> expected;
        for (std::size_t i = 0; i + 1 < g.size(); ++i)
            expected.push_back(g.beats()[i] + 0.25);
        QVERIFY(allNear(s.beats(), expected));
        QVERIFY(allNear(s.downbeats(), {g.downbeats()[0] + 0.25, g.downbeats()[1] + 0.25}));
        const BeatGrid o = applyCorrections(g, {0, false, 1});
        QVERIFY(allNear(o.downbeats(), sub(g.beats(), {1, 5})));
        const std::vector<int> nums = o.beatNumbers();
        QCOMPARE(std::vector<int>(nums.begin(), nums.begin() + 6), (std::vector<int>{4, 1, 2, 3, 4, 1}));
        const BeatGrid back = applyCorrections(g, {0, false, -1});
        QVERIFY(allNear(back.downbeats(), sub(g.beats(), {3, 7})));
    }

    void correctionsRoundtripAndClamp()
    {
        const Corrections c{1, true, -2};
        QCOMPARE(Corrections::fromJson(c.toJson()), c);
        QCOMPARE(Corrections::fromJson(QJsonObject{{QStringLiteral("tempo"), 9}}).tempo, 2);
        QVERIFY(Corrections::fromJson({}).isIdentity());
    }

    void fillGapsTest()
    {
        std::vector<double> beats;
        for (int i = 0; i < 8; ++i)
            beats.push_back(0.5 * i);
        for (int i = 4; i < 12; ++i)
            beats.push_back(3.5 + 0.5 * i); // 1.5 s hole after 3.5 s
        std::vector<double> downs;
        for (std::size_t i = 0; i < beats.size(); i += 4)
            downs.push_back(beats[i]);
        const BeatGrid g = fillGaps(BeatGrid(beats, downs));
        for (std::size_t i = 0; i + 1 < g.size(); ++i)
            QVERIFY(near(g.beats()[i + 1] - g.beats()[i], 0.5, 1e-9));
        std::vector<double> rubato;
        double t = 0;
        for (double d : {0.5, 0.55, 0.6, 0.62, 0.58, 0.5, 0.52})
            rubato.push_back(t += d);
        const BeatGrid r(rubato, {0.5});
        QCOMPARE(fillGaps(r).size(), r.size()); // normal variation isn't a gap
    }

    void effectiveGridCombines()
    {
        QCOMPARE(effectiveGrid(steady(120, 8), {1, false, 0}).size(), std::size_t(15));
    }

    void beatsFileRoundtrip()
    {
        QTemporaryDir tmp;
        const BeatGrid g = steady(120, 12, 0.5, 4, 1);
        writeBeatsFile(tmp.filePath(QStringLiteral("beats.json")), g);
        QString detector;
        const auto r = readBeatsFile(tmp.filePath(QStringLiteral("beats.json")), &detector);
        QVERIFY(r && allNear(r->beats(), g.beats()) && allNear(r->downbeats(), g.downbeats()));
        QCOMPARE(detector, BeatDetector);
        QFile bad(tmp.filePath(QStringLiteral("bad.json")));
        QVERIFY(bad.open(QIODevice::WriteOnly));
        bad.write("{nope");
        bad.close();
        QVERIFY(!readBeatsFile(bad.fileName()));
        QVERIFY(!readBeatsFile(tmp.filePath(QStringLiteral("missing.json"))));
    }

    void clicksLandOnBeatsWithAccents()
    {
        const BeatGrid g = steady(120, 8, 0.25);
        const AudioBuffer audio = metronomeAudio(g, SR * 5, SR);
        QCOMPARE(audio.frames(), std::size_t(SR * 5));
        std::vector<float> peaks;
        for (double b : g.beats())
            peaks.push_back(peakAt(audio, std::size_t(std::lround(b * SR))));
        for (float p : peaks)
            QVERIFY(p > 0.1f);
        QVERIFY(peaks[0] > peaks[1] && peaks[4] > peaks[5]); // beat 1 accented
        const long first = std::lround(g.beats()[0] * SR);
        for (long i = 0; i < first - 1; ++i)
            QCOMPARE(audio.samples[2 * i], 0.0f); // silence before the first beat
        // Clicks partly outside the buffer are clipped, not wrapped around.
        const AudioBuffer edge = renderClicks({-0.01, 0.999}, {true, false}, SR, SR);
        QCOMPARE(edge.frames(), std::size_t(SR));
        QVERIFY(peakAt(edge, 0, 10) > 0);
    }

    void countInFromSongStart()
    {
        const BeatGrid g = steady(120, 16, 0.5);
        const CountIn ci = countIn(g, 0.0, SR);
        QCOMPARE(ci.beats, 4);
        QVERIFY(near(ci.tempo, 120));
        QVERIFY(near(ci.start, 0.5 - 2.0)); // 4 beats before the first beat
        const auto peaks = countInPeaks(ci);
        QVERIFY(peaks[0] > peaks[1]); // "1 2 3 4": accent on 1
        for (float p : peaks)
            QVERIFY(p > 0.1f);
    }

    void countInMidBarCountsToTheRightBeat()
    {
        const BeatGrid g = steady(120, 16, 0.0);
        const CountIn ci = countIn(g, g.beats()[6] - 0.01, SR); // entering on beat 3 of bar 2
        QVERIFY(near(ci.start, g.beats()[6] - 2.0));
        const auto peaks = countInPeaks(ci);
        QCOMPARE(std::max_element(peaks.begin(), peaks.end()) - peaks.begin(), 2); // "3 4 1 2"
    }

    void countInBeforeALateFirstBeatLeadsIntoTheStart()
    {
        const BeatGrid g = steady(120, 16, 5.0); // 5 s intro before the beat comes in
        const CountIn ci = countIn(g, 0.0, SR);
        QVERIFY(near(ci.start, -2.0) && ci.beats == 4);
        const auto peaks = countInPeaks(ci);
        QCOMPARE(std::max_element(peaks.begin(), peaks.end()) - peaks.begin(), 0);
        QVERIFY(near(countIn(g, 3.5, SR).start, 3.0)); // within a bar of the beat: unchanged
    }

    void countInThreeFourAndErrors()
    {
        const BeatGrid g = steady(90, 12, 0.5, 3);
        QCOMPARE(countIn(g, 0.0, SR).beats, 3);
        QCOMPARE(countIn(g, 0.0, SR, 2).beats, 6);
        QVERIFY_THROWS_EXCEPTION(BeatError, countIn(BeatGrid({1.0}, {1.0}), 0.0, SR));
    }

    void detectorStub()
    {
        const BeatGrid g = stubBeats(AudioBuffer(std::size_t(10.2 * 44100), 44100));
        QCOMPARE(g.size(), std::size_t(21)); // 0, 0.5, ..., 10.0
        QVERIFY(near(g.tempoAt(5), 120));
        QCOMPARE(g.downbeats().size(), std::size_t(6)); // every 4th beat: 4/4
        QCOMPARE(g.beatsPerBarAt(3.0), 4);
        QVERIFY_THROWS_EXCEPTION(BeatError, stubBeats(AudioBuffer(44100, 44100))); // 1 s: too short
        // its grids are recognised (to be redone), by detector or by shape
        QVERIFY(isStubGrid(g) && isStubGrid(g, StubBeatDetector) && !isStubGrid(g, BeatDetector));
        QVERIFY(isStubGrid(steady(120, 12), StubBeatDetector));
        QVERIFY(!isStubGrid(steady(120, 12, 0.25))); // a real 120 BPM song doesn't start exactly at 0
        QVERIFY(isStubGrid(steady(120, 12, 0.0)));
        QVERIFY(!isStubGrid(steady(121, 12, 0.0)));
        QVERIFY(!isStubGrid(steady(120, 12, 0.0, 3))); // 3/4
    }

    // beat_this' chunking and peak picking (values from the Python implementation)
    void chunking()
    {
        QCOMPARE(beat_this::chunkStarts(3001), (std::vector<int>{-6, 1482, 1507}));
        QCOMPARE(beat_this::chunkStarts(1488), (std::vector<int>{-6}));
        QCOMPARE(beat_this::chunkStarts(1489), (std::vector<int>{-6, -5}));
        QCOMPARE(beat_this::chunkStarts(100), (std::vector<int>{-6}));
        QCOMPARE(beat_this::chunkStarts(4464), (std::vector<int>{-6, 1482, 2970}));
    }

    void peakPicking()
    {
        beat_this::Logits l;
        l.beat.assign(200, -5.0f);
        l.downbeat.assign(200, -5.0f);
        l.beat[10] = 2; // a peak
        l.beat[12] = 1; // within 3 frames of a higher one: not a peak
        l.beat[50] = l.beat[51] = 3; // a plateau: adjacent peaks, merged to 50.5
        l.beat[100] = 0.0f; // not above 0
        l.beat[150] = 1;
        l.downbeat[48] = 2; // nearest beat: 50.5
        l.downbeat[52] = 1.5f; // also 50.5: merged
        l.downbeat[149] = 1;
        std::vector<double> beats, downbeats;
        beat_this::pickPeaks(l, &beats, &downbeats);
        QVERIFY(allNear(beats, {10 / 50.0, 50.5 / 50.0, 150 / 50.0}));
        QVERIFY(allNear(downbeats, {50.5 / 50.0, 150 / 50.0}));
    }
};

QTEST_GUILESS_MAIN(TestBeats)
#include "test_beats.moc"
