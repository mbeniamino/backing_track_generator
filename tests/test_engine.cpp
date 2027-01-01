// The playback engine, driven without an audio device (renderBlock), ported
// from the Python app's test_core.py and test_realtime.py.

#include "engine.h"

#include <QTest>

#include <unsupported/Eigen/FFT>

#include <chrono>
#include <cmath>
#include <functional>
#include <numbers>
#include <thread>

using namespace btg;

namespace {

constexpr double Pi = std::numbers::pi;

AudioPtr constAudio(float value, std::size_t frames, int sr)
{
    auto a = std::make_shared<AudioBuffer>(frames, sr);
    std::fill(a->samples.begin(), a->samples.end(), value);
    return a;
}

Track constTrack(const char *name, float value, std::size_t frames = 100, int sr = 1000)
{
    return Track{QString::fromLatin1(name), constAudio(value, frames, sr)};
}

// Each frame's value is its index / frames, so the output reveals the read position.
Track rampTrack(std::size_t frames, int sr = 1000)
{
    auto a = std::make_shared<AudioBuffer>(frames, sr);
    for (std::size_t i = 0; i < frames; ++i)
        a->samples[2 * i] = a->samples[2 * i + 1] = float(i) / float(frames);
    return Track{QStringLiteral("r"), a};
}

AudioPtr sineAudio(int sr, double seconds, double freq, double phase = 0, bool cosine = false)
{
    auto a = std::make_shared<AudioBuffer>(std::size_t(sr * seconds), sr);
    for (std::size_t i = 0; i < a->frames(); ++i) {
        const double arg = 2 * Pi * freq * double(i) / sr + phase;
        a->samples[2 * i] = a->samples[2 * i + 1] = float(0.5 * (cosine ? std::cos(arg) : std::sin(arg)));
    }
    return a;
}

std::unique_ptr<AudioEngine> makeEngine(std::vector<Track> tracks, int sr = 1000)
{
    auto eng = std::make_unique<AudioEngine>(false);
    eng->load(std::move(tracks), sr);
    return eng;
}

std::unique_ptr<AudioEngine> sineEngine(int sr = 8000, double seconds = 1.0, double freq = 100.0)
{
    return makeEngine({Track{QStringLiteral("s"), sineAudio(sr, seconds, freq)}}, sr);
}

// Render exactly `frames` frames (the last block may be shorter); returns the left channel.
std::vector<float> render(AudioEngine &eng, long long frames, int block = 64)
{
    std::vector<float> left, buf;
    while (frames > 0) {
        const int n = int(std::min<long long>(block, frames));
        buf.assign(2 * std::size_t(n), 0.0f);
        eng.renderBlock(buf.data(), n);
        for (int i = 0; i < n; ++i)
            left.push_back(buf[2 * i]);
        frames -= n;
    }
    return left;
}

float maxStep(const std::vector<float> &x)
{
    float m = 0;
    for (std::size_t i = 1; i < x.size(); ++i)
        m = std::max(m, std::abs(x[i] - x[i - 1]));
    return m;
}

std::vector<float> concat(std::vector<float> a, const std::vector<float> &b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

AudioPtr impulses(std::size_t length, std::initializer_list<int> at, float value = 1.0f)
{
    auto a = std::make_shared<AudioBuffer>(length, 1000);
    for (int i : at)
        a->samples[2 * i] = a->samples[2 * i + 1] = value;
    return a;
}

bool near(double a, double b, double tol = 1e-6)
{
    return std::abs(a - b) <= tol;
}

// ----- real-time helpers -----
constexpr int SR = 44100;
constexpr int Block = 1024;

AudioPtr tone(double freq, double seconds = 4.0, double level = 0.3)
{
    auto a = std::make_shared<AudioBuffer>(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a->frames(); ++i)
        a->samples[2 * i] = a->samples[2 * i + 1] = float(level * std::sin(2 * Pi * freq * double(i) / SR));
    return a;
}

std::vector<NamedAudio> loadTones(AudioEngine &eng, double seconds = 4.0)
{
    std::vector<NamedAudio> tracks{{QStringLiteral("bass"), tone(110, seconds)},
                                   {QStringLiteral("vocals"), tone(440, seconds)}};
    eng.load({Track{tracks[0].name, tracks[0].audio}, Track{tracks[1].name, tracks[1].audio}}, SR);
    return tracks;
}

std::shared_ptr<StreamSession> sessionFor(const std::vector<NamedAudio> &tracks, double semitones, int speed,
                                          long long start = 0)
{
    const long long length = processedLength((long long)tracks[0].audio->frames(), speed);
    return std::make_shared<StreamSession>(tracks, SR, semitones, speed, length, start);
}

// Run the audio callback for `seconds`, paced like a sound card.
std::vector<float> play(AudioEngine &eng, double seconds, bool paced = true)
{
    std::vector<float> left, buf(2 * Block);
    for (int b = 0; b < int(seconds * SR / Block); ++b) {
        eng.renderBlock(buf.data(), Block);
        for (int i = 0; i < Block; ++i)
            left.push_back(buf[2 * i]);
        if (paced)
            std::this_thread::sleep_for(std::chrono::microseconds(1'000'000LL * Block / SR));
    }
    return left;
}

// 256-frame windows of silence in a tone that should be continuous.
int dropouts(const std::vector<float> &y, std::size_t start = 0)
{
    int count = 0;
    for (std::size_t w = start; w + 256 <= y.size(); w += 256) {
        float m = 0;
        for (std::size_t i = w; i < w + 256; ++i)
            m = std::max(m, std::abs(y[i]));
        count += m < 0.05f;
    }
    return count;
}

std::size_t firstSound(const std::vector<float> &y)
{
    for (std::size_t i = 0; i < y.size(); ++i)
        if (std::abs(y[i]) > 1e-3f)
            return i;
    return y.size();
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

class TestEngine : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    // ----- basics ------------------------------------------------------------------

    void silentWhenPaused()
    {
        auto eng = makeEngine({constTrack("a", 0.5f)});
        std::vector<float> out(20, 1.0f);
        eng->renderBlock(out.data(), 10);
        QVERIFY(std::all_of(out.begin(), out.end(), [](float v) { return v == 0; }));
        QCOMPARE(eng->position(), 0.0);
    }

    void mixesAndAdvances()
    {
        auto eng = makeEngine({constTrack("a", 0.1f), constTrack("b", 0.2f)});
        eng->play();
        for (float v : render(*eng, 10, 10))
            QVERIFY(near(v, 0.3, 1e-6));
        QVERIFY(near(eng->position(), 10 / 1000.0));
    }

    void respectsMute()
    {
        Track b = constTrack("b", 0.2f);
        b.mute = true;
        auto eng = makeEngine({constTrack("a", 0.1f), b});
        eng->play();
        for (float v : render(*eng, 10, 10))
            QVERIFY(near(v, 0.1, 1e-6));
    }

    void clips()
    {
        auto eng = makeEngine({constTrack("a", 0.8f), constTrack("b", 0.8f)});
        eng->play();
        const auto out = render(*eng, 4, 4);
        QCOMPARE(*std::max_element(out.begin(), out.end()), 1.0f);
    }

    void endOfTrackStopsAndZeroFillsTail()
    {
        auto eng = makeEngine({constTrack("a", 0.5f, 15)});
        eng->play();
        render(*eng, 10, 10);
        const auto out = render(*eng, 10, 10);
        QVERIFY(!eng->isPlaying());
        for (int i = 0; i < 5; ++i)
            QVERIFY(near(out[i], 0.5));
        for (int i = 5; i < 10; ++i)
            QCOMPARE(out[i], 0.0f);
        eng->play(); // at the end: restarts from the beginning
        QCOMPARE(eng->position(), 0.0);
    }

    void seekClampsAndStopRewinds()
    {
        auto eng = makeEngine({constTrack("a", 0.5f, 100)});
        eng->seek(-1);
        QCOMPARE(eng->position(), 0.0);
        eng->seek(10);
        QVERIFY(near(eng->position(), eng->duration()));
        eng->seek(0.05);
        eng->play();
        eng->stop();
        QVERIFY(eng->position() == 0 && !eng->isPlaying());
    }

    void loadPadsShorterTracks()
    {
        auto eng = makeEngine({constTrack("a", 0.1f, 50), constTrack("b", 0.1f, 80)});
        for (const Track &t : eng->tracks())
            QCOMPARE(t.audio->frames(), std::size_t(80));
        QVERIFY(near(eng->duration(), 0.08));
    }

    // ----- mute / solo / volume -----------------------------------------------------------

    void muteFadesOutWithoutClick()
    {
        auto eng = makeEngine({constTrack("a", 0.5f, 1000)}); // SR 1000 -> 10-frame ramp
        eng->play();
        render(*eng, 5, 5);
        eng->setMute(0, true);
        auto out = render(*eng, 20, 20);
        QVERIFY(out[0] < 0.5f && out[0] > 0.4f); // starts just below full level
        for (int i = 1; i < 20; ++i)
            QVERIFY(out[i] <= out[i - 1]); // monotonic fade
        for (int i = 10; i < 20; ++i)
            QCOMPARE(out[i], 0.0f); // silent after 10 ms
        eng->setMute(0, false);
        out = render(*eng, 20, 20);
        QVERIFY(out[0] < 0.1f && near(out.back(), 0.5));
    }

    void soloAndExclusiveSolo()
    {
        auto eng = makeEngine({constTrack("a", 0.1f), constTrack("b", 0.2f), constTrack("c", 0.4f)});
        eng->setSolo(0, true);
        eng->setSolo(1, true);
        QCOMPARE(eng->audibleIndices(), (std::set<int>{0, 1}));
        eng->setSolo(2, true, true);
        QCOMPARE(eng->audibleIndices(), (std::set<int>{2}));
        eng->setMute(0, true);
        eng->resetMuteSolo();
        QCOMPARE(eng->audibleIndices(), (std::set<int>{0, 1, 2}));
    }

    void soloedMixAfterRamp()
    {
        auto eng = makeEngine({constTrack("a", 0.1f, 200), constTrack("b", 0.2f, 200)});
        eng->setSolo(1, true);
        eng->play();
        const auto out = render(*eng, 50, 50);
        for (int i = 20; i < 50; ++i)
            QVERIFY(near(out[i], 0.2, 1e-5)); // only b once a has faded
    }

    void setGainScalesOutput()
    {
        auto eng = makeEngine({constTrack("a", 0.4f, 1000)});
        eng->play();
        render(*eng, 10);
        eng->setGain(0, 0.5f);
        const auto out = render(*eng, 100);
        QVERIFY(near(out.back(), 0.2, 1e-6)); // after the 10 ms ramp
        for (std::size_t i = 1; i < out.size(); ++i)
            QVERIFY(out[i] - out[i - 1] <= 1e-7f); // ramped down, no jump up
    }

    // ----- loop -------------------------------------------------------------------------

    void loopWrapsAndStaysInside()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(0.2, 0.5);
        eng->seek(0.2);
        eng->play();
        std::set<int> distinct;
        for (int i = 0; i < 50; ++i) {
            render(*eng, 37, 37); // block size not aligned with the loop
            const double p = eng->position();
            QVERIFY(0.2 <= p && p < 0.5);
            distinct.insert(int(std::lround(p * 1000)));
        }
        QVERIFY(eng->isPlaying() && distinct.size() > 5);
    }

    void loopAudioAfterCrossfadeIsFromLoopStart()
    {
        auto eng = makeEngine({rampTrack(1000)}); // crossfade = 10 frames at SR 1000
        eng->setLoop(0.2, 0.5);
        eng->seek(0.2);
        eng->play();
        const auto out = render(*eng, 400, 400);
        for (int i = 0; i < 300; ++i)
            QVERIFY(near(out[i], (200 + i) / 1000.0));
        for (int i = 310; i < 400; ++i) // after the crossfade: from loop start + 10
            QVERIFY(near(out[i], (210 + i - 310) / 1000.0));
    }

    void playOutsideLoopStartsAtLoopStart()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(0.3, 0.6);
        for (double outside : {0.0, 0.6, 0.9}) {
            eng->pause();
            eng->seek(outside);
            eng->play();
            QVERIFY(near(eng->position(), 0.3));
        }
        eng->pause();
        eng->seek(0.45); // inside: unchanged
        eng->play();
        QVERIFY(near(eng->position(), 0.45));
    }

    void seekPastLoopWhilePlayingPlaysOut()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(0.3, 0.6);
        eng->seek(0.3);
        eng->play();
        eng->seek(0.8); // an explicit seek outside the loop is honoured
        render(*eng, 300);
        QVERIFY(!eng->isPlaying() && near(eng->position(), 1.0));
    }

    void jumpIntoLoop()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->seek(0.1);
        eng->jumpIntoLoop(); // no loop: nothing happens
        QVERIFY(near(eng->position(), 0.1));
        eng->setLoop(0.3, 0.6);
        eng->jumpIntoLoop();
        QVERIFY(near(eng->position(), 0.3));
        eng->seek(0.5);
        eng->jumpIntoLoop(); // already inside
        QVERIFY(near(eng->position(), 0.5));
        eng->setLoopEnabled(false);
        eng->seek(0.9);
        eng->jumpIntoLoop(); // loop off
        QVERIFY(near(eng->position(), 0.9));
    }

    void loopDisabledOrTooShortDoesNotWrap()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(0.2, 0.5, false);
        eng->play();
        render(*eng, 600);
        QVERIFY(near(eng->position(), 0.6));
        eng->setLoop(0.7, 0.75); // 50 ms < MinLoopSeconds
        QVERIFY(!eng->loopActive());
        render(*eng, 400);
        QVERIFY(!eng->isPlaying());
    }

    void setLoopNormalisesOrderAndClamps()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(5.0, 0.4);
        QVERIFY(eng->loopActive());
        eng->seek(0.4);
        eng->play();
        render(*eng, 2000);
        QVERIFY(0.4 <= eng->position() && eng->position() < 1.0 && eng->isPlaying());
    }

    void stopRewindsToLoopStartWhenLooping()
    {
        auto eng = makeEngine({rampTrack(1000)});
        eng->setLoop(0.3, 0.6);
        eng->seek(0.45);
        eng->stop();
        QVERIFY(near(eng->position(), 0.3));
        eng->setLoopEnabled(false);
        eng->stop();
        QCOMPARE(eng->position(), 0.0);
    }

    void loopWrapHasNoDiscontinuity()
    {
        auto eng = sineEngine();
        eng->play();
        const float natural = maxStep(render(*eng, 100));
        eng->stop();
        eng->setLoop(0.1, 0.3537); // not a whole number of cycles: a hard jump without crossfade
        eng->seek(0.1);
        eng->play();
        QVERIFY(maxStep(render(*eng, 16000)) < 1.5f * natural); // a hard cut would jump by up to ~1.0
    }

    void seekWhilePlayingIsCrossfaded()
    {
        auto eng = sineEngine();
        eng->play();
        const auto a = render(*eng, 1000);
        const float natural = maxStep(a);
        eng->seek(0.6123);
        QVERIFY(maxStep(concat(a, render(*eng, 1000))) < 1.5f * natural);
    }

    // ----- swapAudio (offline transposition) ---------------------------------------------------

    void swapAudioKeepsTransportAndCrossfades()
    {
        auto eng = sineEngine();
        eng->setLoop(0.2, 0.8);
        eng->seek(0.3);
        eng->play();
        const auto a = render(*eng, 800);
        const float natural = maxStep(a);
        const double pos = eng->position();
        const AudioPtr other = sineAudio(8000, 1.0, 100, 1.0, true); // another phase: a hard switch would jump
        eng->swapAudio({other});
        QVERIFY(eng->position() == pos && eng->isPlaying() && eng->loopActive());
        const auto b = render(*eng, 800);
        QVERIFY(maxStep(concat(a, b)) < 1.5f * natural);
        const long p = std::lround(pos * 8000);
        for (int i = 200; i < 800; ++i)
            QVERIFY(near(b[i], other->samples[2 * (p + i)]));
        QVERIFY(!eng->hasTailData(0)); // old audio released after the crossfade
    }

    void swapAudioAtNewSpeedKeepsSongTime()
    {
        auto eng = sineEngine(); // 1 s at 8000 Hz
        eng->setLoop(0.2, 0.8);
        eng->seek(0.5);
        eng->play();
        render(*eng, 80);
        const double pos = eng->position();
        eng->swapAudio({constAudio(0.0f, 10000, 8000)}, 0.8); // slower: 1.25 s of audio
        QVERIFY(eng->speed() == 0.8 && eng->frames() == 10000);
        QVERIFY(near(eng->duration(), 1.0)); // song time is unchanged
        QVERIFY(near(eng->position(), pos, 1e-3) && eng->isPlaying() && eng->loopActive());
        render(*eng, 2000); // a quarter of a second of real time covers only 0.2 s of the song
        QVERIFY(near(eng->position(), pos + 0.2, 1e-3));
        eng->seek(0.6);
        QVERIFY(near(eng->position(), 0.6, 1e-3));
        render(*eng, 2000); // the loop end (song time 0.8) is at frame 8000 of the slower audio
        QVERIFY(near(eng->position(), 0.2, 1e-3));
        eng->swapAudio({constAudio(0.0f, 8000, 8000)}, 1.0); // back to the original tempo
        QVERIFY(eng->frames() == 8000 && near(eng->position(), 0.2, 1e-3));
    }

    void loadResetsSpeed()
    {
        auto eng = makeEngine({constTrack("a", 0.1f, 100)});
        eng->swapAudio({constAudio(1.0f, 50, 1000)}, 2.0);
        QVERIFY(eng->frames() == 50 && near(eng->duration(), 0.1));
        eng->load({constTrack("a", 0.1f, 100)}, 1000);
        QVERIFY(eng->speed() == 1.0 && eng->frames() == 100);
    }

    void swapAudioFitsLengthAndChecksCount()
    {
        auto eng = makeEngine({constTrack("a", 0.1f, 100)});
        eng->swapAudio({constAudio(1.0f, 80, 1000)});
        AudioPtr d = eng->tracks()[0].audio;
        QCOMPARE(d->frames(), std::size_t(100));
        QVERIFY(std::all_of(d->samples.begin() + 160, d->samples.end(), [](float v) { return v == 0; }));
        eng->swapAudio({constAudio(1.0f, 120, 1000)});
        QCOMPARE(eng->tracks()[0].audio->frames(), std::size_t(100));
        QVERIFY_THROWS_EXCEPTION(Error, eng->swapAudio({}));
    }

    void stopReleasesTailData()
    {
        auto eng = sineEngine();
        eng->play();
        render(*eng, 100);
        eng->swapAudio({std::make_shared<AudioBuffer>(*eng->tracks()[0].audio)});
        QVERIFY(eng->hasTailData(0));
        eng->stop();
        QVERIFY(!eng->hasTailData(0));
    }

    // ----- count-in and track management -------------------------------------------------------

    void countInPlaysBeforeSongThenOverlaps()
    {
        auto eng = makeEngine({constTrack("song", 0.1f, 1000)});
        eng->seek(0.5);
        eng->playWithCountIn(impulses(400, {0, 100, 200, 300, 350}), 0.2); // starts 0.3 s before the playhead
        QVERIFY(eng->countingIn() && near(eng->countInRemaining(), 0.3));
        const auto out = render(*eng, 400, 64);
        // First 300 frames: only clicks, the song hasn't started.
        QVERIFY(out[0] == 1.0f && out[100] == 1.0f && out[200] == 1.0f);
        QCOMPARE(*std::max_element(out.begin() + 1, out.begin() + 100), 0.0f);
        QVERIFY(!eng->countingIn() && near(eng->position(), 0.6));
        // Then the song, with the remaining clicks on top at the right song time.
        QVERIFY(near(out[300], 1.0, 1e-6) && near(out[301], 0.1, 0.02) && near(out[350], 1.0, 1e-6));
    }

    void countInAfterPlayheadWaits()
    {
        auto eng = makeEngine({constTrack("song", 0.0f, 1000)});
        eng->seek(0.0);
        eng->playWithCountIn(impulses(100, {0, 50}), 0.3); // the clicks begin later in the song
        QVERIFY(!eng->countingIn());
        const auto out = render(*eng, 400);
        QCOMPARE(*std::max_element(out.begin(), out.begin() + 300), 0.0f);
        QVERIFY(out[300] == 1.0f && out[350] == 1.0f);
    }

    void countInCancelledByPauseSeekAndLoopWrap()
    {
        for (int action = 0; action < 3; ++action) {
            auto eng = makeEngine({constTrack("song", 0.0f, 1000)});
            eng->seek(0.5);
            eng->playWithCountIn(impulses(400, {0, 390}), 0.2);
            render(*eng, 50);
            if (action == 0)
                eng->pause();
            else if (action == 1)
                eng->seek(0.1);
            else
                eng->stop();
            QVERIFY(!eng->countingIn() && eng->countInRemaining() == 0);
            eng->play();
            const auto out = render(*eng, 500);
            QVERIFY(std::all_of(out.begin(), out.end(), [](float v) { return v == 0; })); // no stray clicks
        }
        auto eng = makeEngine({constTrack("song", 0.0f, 1000)});
        eng->setLoop(0.2, 0.4);
        eng->seek(0.2);
        eng->playWithCountIn(impulses(400, {399}), 0.1); // the last click would land after the wrap
        const auto out = render(*eng, 600);
        QVERIFY(std::all_of(out.begin() + 100, out.end(), [](float v) { return v == 0; }));
    }

    void countInRespectsLoopStart()
    {
        auto eng = makeEngine({constTrack("song", 0.0f, 1000)});
        eng->setLoop(0.6, 0.9);
        eng->seek(0.1); // outside the loop: play starts at 0.6
        QVERIFY(near(eng->startPosition(), 0.6));
        eng->playWithCountIn(impulses(200, {0}), 0.4);
        QVERIFY(near(eng->countInRemaining(), 0.2) && near(eng->position(), 0.6));
    }

    void addReplaceRemoveTrackWhilePlaying()
    {
        auto eng = makeEngine({constTrack("a", 0.1f, 1000)});
        eng->play();
        render(*eng, 100);
        Track click = constTrack("click", 0.2f, 500);
        click.kind = Track::Kind::Metronome;
        const int i = eng->addTrack(click);
        QCOMPARE(i, 1);
        QVERIFY(eng->tracks()[1].audio->frames() == 1000 && eng->tracks()[1].kind == Track::Kind::Metronome);
        auto out = render(*eng, 100);
        QVERIFY(out[0] < 0.3f && near(out.back(), 0.3, 1e-6)); // faded in
        eng->setTrackData(1, constAudio(0.3f, 2000, 1000));
        QCOMPARE(eng->tracks()[1].audio->frames(), std::size_t(1000));
        QVERIFY(near(render(*eng, 10).back(), 0.4, 1e-6));
        eng->removeTrack(1);
        QVERIFY(eng->trackCount() == 1 && near(render(*eng, 10).back(), 0.1, 1e-6));
    }

    // ----- real time (StreamSession) -----------------------------------------------------------

    void playsTransposedInRealTime()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng);
        eng.setStream(sessionFor(tracks, 12, 80), 0.8);
        QVERIFY(eng.frames() == std::lround(4 * SR / 0.8) && eng.speed() == 0.8);
        eng.play();
        const auto y = play(eng, 1.0);
        const std::size_t first = firstSound(y);
        QVERIFY(first < SR * 0.2); // starts quickly
        QCOMPARE(dropouts(y, first + 2048), 0);
        // an octave up: the strongest components are at 220 and 880 Hz
        std::size_t n = 1;
        while (n < y.size() - first)
            n *= 2;
        std::vector<double> w(n, 0.0);
        const std::size_t len = y.size() - first;
        for (std::size_t i = 0; i < len; ++i)
            w[i] = y[first + i] * (0.5 - 0.5 * std::cos(2 * Pi * double(i) / double(len - 1)));
        Eigen::FFT<double> fft;
        fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
        std::vector<std::complex<double>> spec(n / 2 + 1);
        fft.fwd(spec.data(), w.data(), Eigen::Index(n));
        double peak = 0;
        for (const auto &c : spec)
            peak = std::max(peak, std::abs(c));
        for (std::size_t k = 0; k < spec.size(); ++k) {
            if (std::abs(spec[k]) > 0.3 * peak) {
                const double f = std::round(double(k) * SR / double(n) / 10) * 10;
                QVERIFY2(f == 220 || f == 880, qPrintable(QString::number(f)));
            }
        }
        // the playhead advanced at 80 % of real time, minus the start-up wait
        QVERIFY(near(eng.position(), 0.8 * double(y.size() - first) / SR, 0.03));
    }

    void seekWhilePlayingWaitsForItsAudio()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng);
        eng.setStream(sessionFor(tracks, 0, 125), 1.25);
        eng.play();
        play(eng, 0.3);
        eng.seek(3.0);
        QVERIFY(near(eng.position(), 3.0, 1e-3)); // reported right away
        const auto y = play(eng, 0.5);
        QCOMPARE(dropouts(y), 0); // the old position kept playing until the jump
        QVERIFY(3.0 < eng.position() && eng.position() < 3.0 + 0.5 * 1.25 + 0.05);
    }

    void loopWrapsWithoutDropouts()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng);
        eng.setStream(sessionFor(tracks, -3, 110), 1.1);
        eng.setLoop(1.0, 1.6);
        eng.seek(1.2);
        eng.play();
        const auto y = play(eng, 2.0);
        QCOMPARE(dropouts(y, firstSound(y) + 2048), 0);
        QVERIFY(1.0 <= eng.position() && eng.position() < 1.6);
    }

    void switchingSettingsWhilePlayingIsSeamless()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng);
        eng.setStream(sessionFor(tracks, 2, 100), 1.0);
        eng.play();
        play(eng, 0.3);
        const double before = eng.position();
        const auto next = sessionFor(tracks, -2, 80, std::lround(before * SR / 0.8));
        eng.setStream(next, 0.8);
        QVERIFY(eng.switchPending()); // the old setting plays until the new one is ready
        const auto y = play(eng, 0.6);
        QVERIFY(!eng.switchPending() && eng.streamSession() == next && eng.speed() == 0.8);
        QCOMPARE(dropouts(y), 0);
        QVERIFY(!eng.hasTailSession()); // crossfade over: the old session released
        QVERIFY(near(eng.position(), before + 0.6 * 0.9, 0.15)); // song time continuous across the tempo change

        eng.swapAudio({tracks[0].audio, tracks[1].audio}, 1.0); // back to the original buffers
        QVERIFY(!eng.streamSession() && eng.speed() == 1.0);
        play(eng, 0.05);
        QVERIFY(next->closed());
    }

    void songEndStopsPlayback()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng, 1.0);
        eng.setStream(sessionFor(tracks, 1, 150), 1.5);
        eng.seek(0.8);
        eng.play();
        play(eng, 0.6);
        QVERIFY(!eng.isPlaying() && near(eng.position(), 1.0, 0.01));
    }

    void loadingNewTracksClosesTheSession()
    {
        AudioEngine eng(false);
        const auto tracks = loadTones(eng);
        const auto s = sessionFor(tracks, 2, 100);
        eng.setStream(s, 1.0);
        loadTones(eng);
        QVERIFY(s->closed() && !eng.streamSession());
    }

    void realDeviceOpensIfThereIsOne()
    {
        // With an output device the stream opens and runs; without one the
        // engine reports why and still works (silently).
        AudioEngine eng(true);
        eng.load({Track{QStringLiteral("s"), tone(440, 0.5, 0.0)}}, SR); // silent: nothing audible
        eng.play();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (eng.deviceError().isEmpty())
            QVERIFY(eng.position() > 0.05); // the callback advanced the playhead
        else
            qInfo("no audio device: %s", qPrintable(eng.deviceError()));
    }
};

QTEST_GUILESS_MAIN(TestEngine)
#include "test_engine.moc"
