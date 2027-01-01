// The UI, ported from the Python app's test_ui.py. Runs on the offscreen platform.

#include "about_dialog.h"
#include "app_info.h"
#include "audio_io.h"
#include "fake_hub.h"
#include "cache_dialog.h"
#include "main_window.h"
#include "project.h"
#include "render.h"
#include "stem_cache.h"
#include "theme.h"
#include "timeline.h"
#include "track_lane.h"

#include <QAction>
#include <QApplication>
#include <QComboBox>
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QMouseEvent>
#include <QPushButton>
#include <QStatusBar>
#include <QTemporaryDir>
#include <QTextBrowser>
#include <QTest>
#include <QToolButton>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <unsupported/Eigen/FFT>

#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <functional>
#include <numbers>
#include <thread>

using namespace btg;

namespace {

constexpr int SR = 44100;
constexpr double Pi = std::numbers::pi;

// Scripted answers for dialogs, and a record of what was shown.
struct ScriptedPrompts : Prompts
{
    QString savePath, saveFilter;
    QString lastSaveDefault;
    std::deque<QMessageBox::StandardButton> answers; // for question(); default when empty
    QMessageBox::StandardButton defaultAnswer = QMessageBox::Discard;
    QStringList asked, criticals, warnings, infos;

    QString openFile(QWidget *, const QString &, const QString &, const QString &) override { return {}; }
    std::pair<QString, QString> saveFile(QWidget *, const QString &, const QString &dir, const QString &,
                                         QFileDialog::Options) override
    {
        lastSaveDefault = dir;
        return {savePath, saveFilter};
    }
    QMessageBox::StandardButton question(QWidget *, const QString &title, const QString &text,
                                         QMessageBox::StandardButtons, QMessageBox::StandardButton) override
    {
        asked << title;
        lastQuestion = text;
        if (answers.empty())
            return defaultAnswer;
        const auto a = answers.front();
        answers.pop_front();
        return a;
    }
    void critical(QWidget *, const QString &, const QString &text) override { criticals << text; }
    void warning(QWidget *, const QString &, const QString &text) override { warnings << text; }
    void information(QWidget *, const QString &title, const QString &text) override
    {
        infos << title;
        infoTexts << text;
    }
    QStringList infoTexts;
    QString lastQuestion;
};

AudioPtr constAudio(float v, std::size_t frames)
{
    auto a = std::make_shared<AudioBuffer>(frames, SR);
    std::fill(a->samples.begin(), a->samples.end(), v);
    return a;
}

AudioBuffer tone(double freq, double seconds, double level = 0.3)
{
    AudioBuffer a(std::size_t(SR * seconds), SR);
    for (std::size_t i = 0; i < a.frames(); ++i)
        a.samples[2 * i] = a.samples[2 * i + 1] = float(level * std::sin(2 * Pi * freq * double(i) / SR));
    return a;
}

QString makeSong(const QString &dir, double seconds = 2.0, const QString &name = QStringLiteral("song.wav"))
{
    const QString path = QDir(dir).filePath(name);
    const AudioBuffer a = tone(220, seconds, 0.5);
    writeAudio(path, a.samples.data(), a.frames(), SR, AudioFormat::Wav);
    return path;
}

void cacheStems(const QString &song, std::vector<Stem> stems, std::optional<BeatGrid> beats = std::nullopt)
{
    writeStems(cacheDirFor(song), stems, SR, QFileInfo(song).fileName(), DefaultModel, beats);
}

Stem constStem(const char *name, float v, std::size_t frames)
{
    return {QString::fromLatin1(name), *constAudio(v, frames)};
}

QStringList names(const std::vector<Track> &tracks)
{
    QStringList out;
    for (const Track &t : tracks)
        out << t.name;
    return out;
}

void drag(QWidget *w, double x0, double x1, int steps = 5)
{
    const double y = w->height() / 2.0;
    auto send = [&](QEvent::Type type, double x, Qt::MouseButtons buttons) {
        QMouseEvent ev(type, QPointF(x, y), w->mapToGlobal(QPointF(x, y)), Qt::LeftButton, buttons, Qt::NoModifier);
        QApplication::sendEvent(w, &ev);
    };
    send(QEvent::MouseButtonPress, x0, Qt::LeftButton);
    for (int i = 1; i <= steps; ++i)
        send(QEvent::MouseMove, x0 + (x1 - x0) * i / steps, Qt::LeftButton);
    send(QEvent::MouseButtonRelease, x1, Qt::NoButton);
}

bool waitUntil(const std::function<bool()> &cond, double timeoutS = 30.0)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutS);
    while (!cond()) {
        if (std::chrono::steady_clock::now() > deadline)
            return false;
        QApplication::processEvents();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

bool near(double a, double b, double tol = 1e-6)
{
    return std::abs(a - b) <= tol;
}

QJsonObject readJson(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    return QJsonDocument::fromJson(f.readAll()).object();
}

void writeJson(const QString &path, const QJsonObject &o)
{
    QFile f(path);
    if (f.open(QIODevice::WriteOnly | QIODevice::Truncate))
        f.write(QJsonDocument(o).toJson());
}

// Play `seconds` from the current position, paced like a sound card; the left channel.
std::vector<float> heard(MainWindow &win, double seconds)
{
    std::vector<float> left, block(2048);
    win.engine().play();
    for (int b = 0; b < int(seconds * SR / 1024); ++b) {
        win.engine().renderBlock(block.data(), 1024);
        for (int i = 0; i < 1024; ++i)
            left.push_back(block[2 * i]);
        std::this_thread::sleep_for(std::chrono::microseconds(1'000'000LL * 1024 / SR));
    }
    win.engine().pause();
    return left;
}

double maxAbs(const std::vector<float> &v, std::size_t from = 0, std::size_t to = SIZE_MAX)
{
    double m = 0;
    for (std::size_t i = from; i < std::min(to, v.size()); ++i)
        m = std::max(m, double(std::abs(v[i])));
    return m;
}

} // namespace

class TestUi : public QObject
{
    Q_OBJECT

    std::unique_ptr<QTemporaryDir> m_tmp;
    std::shared_ptr<ScriptedPrompts> m_prompts;
    QString tmp(const QString &name = {}) const { return name.isEmpty() ? m_tmp->path() : m_tmp->filePath(name); }

    std::unique_ptr<MainWindow> makeWindow()
    {
        auto win = std::make_unique<MainWindow>(std::make_unique<AudioEngine>(false), m_prompts);
        // the old stub instead of the network: instant and predictable
        win->setBeatDetector([](const AudioBuffer &mix, const ProgressFn &, const CancelFlag *) { return stubBeats(mix); });
        win->resize(1000, 500);
        win->show();
        QApplication::processEvents();
        return win;
    }

    static void waitForBeats(const MainWindow &win)
    {
        QVERIFY(waitUntil([&] { return !win.beatsRunning(); }, 30));
        QApplication::processEvents();
    }

    std::unique_ptr<MainWindow> loadedWindow(double seconds = 10.0)
    {
        auto win = makeWindow();
        win->openFile(makeSong(tmp(), seconds), false);
        QApplication::processEvents();
        return win;
    }

    // A separated song (bass 110 Hz, vocals 440 Hz), loaded from the cache.
    std::unique_ptr<MainWindow> stemsWindow(double seconds = 2.0)
    {
        const QString song = makeSong(tmp(), seconds);
        cacheStems(song, {{QStringLiteral("bass"), tone(110, seconds)}, {QStringLiteral("vocals"), tone(440, seconds)}});
        auto win = makeWindow();
        win->openFile(song); // cache hit: stems load immediately
        QApplication::processEvents();
        return win;
    }

    // A cached separation (bass + vocals) with a steady 120 BPM grid from 0.25 s.
    QString beatsSong(double seconds = 4.0, bool withBeats = true)
    {
        const QString song = makeSong(tmp(), seconds);
        std::vector<double> beats;
        for (double b = 0.25; b < seconds - 0.1; b += 0.5)
            beats.push_back(b);
        std::vector<double> downs;
        for (std::size_t i = 0; i < beats.size(); i += 4)
            downs.push_back(beats[i]);
        const std::size_t frames = std::size_t(SR * seconds);
        cacheStems(song, {constStem("bass", 0.05f, frames), constStem("vocals", 0.02f, frames)},
                   withBeats ? std::optional<BeatGrid>(BeatGrid(beats, downs)) : std::nullopt);
        return song;
    }

private Q_SLOTS:
    void init()
    {
        m_tmp = std::make_unique<QTemporaryDir>();
        qputenv("XDG_CACHE_HOME", tmp(QStringLiteral("cache")).toLocal8Bit());
        qputenv("XDG_CONFIG_HOME", tmp(QStringLiteral("config")).toLocal8Bit());
        // never the real Hugging Face cache or the network
        qputenv("HF_HOME", tmp(QStringLiteral("hf")).toLocal8Bit());
        qputenv("HF_ENDPOINT", "http://127.0.0.1:9");
        qputenv("TORCH_HOME", tmp(QStringLiteral("torch")).toLocal8Bit());
        qputenv("BTG_BEAT_MODEL_URL", "http://127.0.0.1:9/final0.ckpt");
        qunsetenv("BTG_BEAT_MODEL");
        qunsetenv("BTG_MODEL_DIR");
        m_prompts = std::make_shared<ScriptedPrompts>();
    }

    // ----- opening, playing ----------------------------------------------------------

    void openSeekPlay()
    {
        auto win = makeWindow();
        win->openFile(makeSong(tmp()), false);
        QApplication::processEvents();
        QCOMPARE(win->lanes().size(), std::size_t(1));
        QVERIFY(near(win->timeline()->duration(), 2.0));
        WaveformView *wave = win->lanes()[0]->waveform();
        Q_EMIT win->timeline()->seekRequested(win->timeline()->xToTime(wave->width() / 2.0, wave->width()));
        QVERIFY(near(win->engine().position(), 1.0, 0.01));
        win->actPlay->trigger();
        QVERIFY(win->engine().isPlaying() && win->actPlay->text() == QLatin1String("Pause"));
        win->actStop->trigger();
        QVERIFY(win->engine().position() == 0 && !win->engine().isPlaying());
        wave->grab(); // exercises the paint path
        win->ruler()->grab();
    }

    void openUsesCachedStemsAndKeepsPosition()
    {
        const QString song = makeSong(tmp());
        cacheStems(song, {constStem("drums", 0.1f, 88200), constStem("vocals", 0.2f, 88200)});
        auto win = makeWindow();
        win->openFile(song, false);
        win->engine().seek(1.5);
        win->engine().play();
        QVERIFY(win->actSeparate->isEnabled());
        win->startSeparation(); // cache hit: stems load immediately
        QApplication::processEvents();
        QVERIFY(!win->separationRunning());
        // (stems without a beat grid get one in the background: a metronome too)
        waitForBeats(*win);
        QCOMPARE(names(win->engine().tracks()),
                 (QStringList{QStringLiteral("vocals"), QStringLiteral("drums"), QStringLiteral("metronome")}));
        QCOMPARE(win->lanes().size(), std::size_t(3));
        int visible = 0; // the original's lane is gone from the layout, not just scheduled for deletion
        for (TrackLane *l : win->findChildren<TrackLane *>())
            visible += l->isVisible();
        QCOMPARE(visible, 3);
        QVERIFY(near(win->engine().position(), 1.5, 0.01) && win->engine().isPlaying());
        QVERIFY(!win->actSeparate->isEnabled());
    }

    void lanesShareVerticalScale()
    {
        const QString song = makeSong(tmp());
        cacheStems(song, {constStem("drums", 0.5f, 88200), constStem("vocals", 0.01f, 88200)});
        auto win = makeWindow();
        win->openFile(song);
        for (int i : {0, 1}) // the song's tracks (the metronome has its own scale)
            QVERIFY(near(win->lanes()[i]->waveform()->referencePeak(), 0.5, 1e-3));
    }

    void muteSoloButtons()
    {
        const QString song = makeSong(tmp());
        cacheStems(song, {constStem("vocals", 0.1f, 88200), constStem("bass", 0.1f, 88200), constStem("drums", 0.1f, 88200)});
        auto win = makeWindow();
        win->openFile(song);
        TrackLane *vocals = win->lanes()[0], *bass = win->lanes()[1], *drums = win->lanes()[2];
        auto active = [&] { // the song's tracks (the metronome lane is the 4th, muted by default)
            QList<bool> a;
            for (int i = 0; i < 3; ++i)
                a << win->lanes()[i]->waveform()->active();
            return a;
        };
        QVERIFY(active() == (QList<bool>{true, true, true}));
        QTest::mouseClick(vocals->muteButton(), Qt::LeftButton);
        QVERIFY(win->engine().tracks()[0].mute && active() == (QList<bool>{false, true, true}));
        QTest::mouseClick(bass->soloButton(), Qt::LeftButton);
        QTest::mouseClick(drums->soloButton(), Qt::LeftButton);
        QVERIFY(win->engine().audibleIndices() == (std::set<int>{1, 2}) && active() == (QList<bool>{false, true, true}));
        // Ctrl+click: exclusive solo clears the other solos (and their buttons).
        QTest::mouseClick(vocals->soloButton(), Qt::LeftButton, Qt::ControlModifier);
        QVERIFY(win->engine().audibleIndices() == (std::set<int>{0}) && active() == (QList<bool>{true, false, false}));
        QVERIFY(!bass->soloButton()->isChecked() && !drums->soloButton()->isChecked());
        QVERIFY(vocals->muteButton()->isChecked()); // solo overrides mute but keeps it set
        win->actResetMs->trigger();
        QVERIFY(active() == (QList<bool>{true, true, true}));
        for (TrackLane *l : win->lanes())
            QVERIFY(!l->muteButton()->isChecked() && !l->soloButton()->isChecked());
        QVERIFY(!win->actResetMs->isEnabled());
    }

    // ----- loop ----------------------------------------------------------------------

    void rulerClickSeeksAndDragSetsLoop()
    {
        auto win = loadedWindow();
        QWidget *ruler = win->ruler();
        Timeline *tl = win->timeline();
        const double w = ruler->width();
        QVERIFY(!win->actLoop->isEnabled());
        drag(ruler, w * 0.5, w * 0.5, 0); // plain click
        QVERIFY(!tl->loop() && near(win->engine().position(), 5.0, 0.05));
        drag(ruler, w * 0.6, w * 0.2); // right to left
        QVERIFY(near(tl->loop()->first, 2.0, 0.05) && near(tl->loop()->second, 6.0, 0.05));
        QVERIFY(tl->loopEnabled() && win->actLoop->isChecked() && win->engine().loopActive());
        QVERIFY(win->loopLabel()->text().contains(QStringLiteral("0:02.0")));
        drag(ruler, w * 0.6, w * 0.8); // the end edge from 6 s to 8 s
        QVERIFY(near(tl->loop()->first, 2.0, 0.05) && near(tl->loop()->second, 8.0, 0.05));
        drag(ruler, w * 0.2, w * 0.9); // the start edge past the end: edges swap roles
        QVERIFY(near(tl->loop()->first, 8.0, 0.05) && near(tl->loop()->second, 9.0, 0.05));
        win->actLoop->trigger();
        QVERIFY(!tl->loopEnabled() && !win->engine().loopActive() && win->loopLabel()->text().contains(QStringLiteral("(off)")));
        win->actLoop->trigger();
        QVERIFY(win->engine().loopActive());
        win->ruler()->grab();
        win->lanes()[0]->waveform()->grab();
        win->actLoopClear->trigger();
        QVERIFY(!tl->loop() && !win->engine().loopActive() && !win->actLoop->isEnabled());
    }

    void clickOutsideLoopClearsIt()
    {
        auto win = loadedWindow();
        QWidget *ruler = win->ruler();
        WaveformView *wave = win->lanes()[0]->waveform();
        Timeline *tl = win->timeline();
        const double w = ruler->width();
        drag(ruler, w * 0.2, w * 0.6); // loop 2 s – 6 s
        QVERIFY(tl->loopEnabled());
        drag(ruler, w * 0.4, w * 0.4, 0); // click inside: the loop stays
        QVERIFY(tl->loop() && near(win->engine().position(), 4.0, 0.05));
        drag(wave, wave->width() * 0.5, wave->width() * 0.5, 0);
        QVERIFY(tl->loop() && near(win->engine().position(), 5.0, 0.05));
        drag(ruler, w * 0.8, w * 0.8, 0); // click outside on the ruler
        QVERIFY(!tl->loop() && !win->engine().loopActive());
        QVERIFY(near(win->engine().position(), 8.0, 0.05)); // not pulled back into the loop
        drag(ruler, w * 0.2, w * 0.6);
        win->actLoop->trigger(); // a loop switched off is cleared too
        drag(wave, wave->width() * 0.1, wave->width() * 0.1, 0);
        QVERIFY(!tl->loop() && near(win->engine().position(), 1.0, 0.05));
    }

    void tinyRulerDragIsAClick()
    {
        auto win = loadedWindow();
        const double w = win->ruler()->width();
        drag(win->ruler(), w * 0.30, w * 0.30 + 4); // past the drag threshold, but shorter than a loop
        QVERIFY(!win->timeline()->loop());
        QVERIFY(near(win->engine().position(), 3.0, 0.1));
    }

    void loopInOutAtPlayhead()
    {
        auto win = loadedWindow();
        win->engine().seek(3.0);
        win->actLoopIn->trigger();
        QVERIFY(near(win->timeline()->loop()->first, 3.0) && near(win->timeline()->loop()->second, 10.0));
        win->engine().seek(5.0);
        win->actLoopOut->trigger();
        QVERIFY(near(win->timeline()->loop()->first, 3.0) && near(win->timeline()->loop()->second, 5.0));
        QVERIFY(win->engine().loopActive());
        win->engine().seek(4.0);
        win->actStop->trigger();
        QVERIFY(near(win->engine().position(), 3.0));
    }

    void loopSurvivesStemSwap()
    {
        const QString song = makeSong(tmp(), 4.0);
        cacheStems(song, {constStem("bass", 0.1f, SR * 4)});
        auto win = makeWindow();
        win->openFile(song, false);
        win->timeline()->setLoop(1.0, 2.0, true);
        win->startSeparation();
        QVERIFY(near(win->timeline()->loop()->first, 1.0) && near(win->timeline()->loop()->second, 2.0));
        QVERIFY(win->timeline()->loopEnabled() && win->engine().loopActive());
    }

    void definingLoopMovesPlayheadIntoIt()
    {
        auto win = loadedWindow();
        const double w = win->ruler()->width();
        win->engine().seek(1.0);
        drag(win->ruler(), w * 0.4, w * 0.6); // loop 4-6 s, playhead at 1 s
        QVERIFY(near(win->engine().position(), 4.0, 0.05));
        win->engine().seek(8.0);
        drag(win->ruler(), w * 0.6, w * 0.7); // move the end edge: the playhead outside still
        QVERIFY(near(win->engine().position(), 4.0, 0.05));
        win->actLoop->trigger(); // off
        win->engine().seek(9.0);
        QVERIFY(near(win->engine().position(), 9.0));
        win->actLoop->trigger(); // on again: into the loop
        QVERIFY(near(win->engine().position(), 4.0, 0.05));
        win->engine().seek(5.0); // inside: edits keep the playhead where it is
        drag(win->ruler(), w * 0.4, w * 0.3);
        QVERIFY(near(win->engine().position(), 5.0));
    }

    void loopDragDoesNotJumpUntilRelease()
    {
        auto win = loadedWindow();
        QWidget *r = win->ruler();
        const double w = r->width(), y = r->height() / 2.0;
        win->engine().seek(1.0);
        auto send = [&](QEvent::Type type, double x, Qt::MouseButtons buttons) {
            QMouseEvent ev(type, QPointF(x, y), r->mapToGlobal(QPointF(x, y)), Qt::LeftButton, buttons, Qt::NoModifier);
            QApplication::sendEvent(r, &ev);
        };
        send(QEvent::MouseButtonPress, w * 0.4, Qt::LeftButton);
        send(QEvent::MouseMove, w * 0.6, Qt::LeftButton);
        QVERIFY(near(win->engine().position(), 1.0)); // mid-drag: not yet
        send(QEvent::MouseButtonRelease, w * 0.6, Qt::NoButton);
        QVERIFY(near(win->engine().position(), 4.0, 0.05));
    }

    // ----- transposition and speed ---------------------------------------------------------

    void rapidChangesOnlyApplyTheFinalValue()
    {
        auto win = stemsWindow();
        for (int i = 0; i < 4; ++i)
            win->actTransposeDown->trigger();
        QCOMPARE(win->transposeSpin()->value(), -2.0);
        QCOMPARE(win->semitones(), 0.0); // debounce: nothing started yet
        QVERIFY(waitUntil([&] { return win->semitones() == -2; }));
        const auto s = win->engine().streamSession();
        QVERIFY(s && s->semitones() == -2 && s->speed() == 100);
    }

    void transposeSurvivesStemSwapAndResetsOnNewFile()
    {
        const QString song = makeSong(tmp(), 2.0);
        cacheStems(song, {constStem("bass", 0.1f, 88200)});
        auto win = makeWindow();
        win->openFile(song, false);
        win->transposeSpin()->setValue(2);
        QVERIFY(waitUntil([&] { return win->semitones() == 2; }));
        win->startSeparation(); // stems arrive at original pitch: re-rendered at +2
        waitForBeats(*win);
        QCOMPARE(names(win->engine().tracks()), (QStringList{QStringLiteral("bass"), QStringLiteral("metronome")}));
        QCOMPARE(win->transposeSpin()->value(), 2.0);
        QVERIFY(waitUntil([&] { return win->semitones() == 2; }));
        QCOMPARE(win->originals()[0].name, QStringLiteral("bass"));
        QDir(tmp()).mkdir(QStringLiteral("other"));
        win->openFile(makeSong(tmp(QStringLiteral("other")), 1.0), false);
        QVERIFY(win->transposeSpin()->value() == 0 && win->semitones() == 0);
    }

    void speedChangeKeepsSongTimeAndRendersStretched()
    {
        auto win = stemsWindow();
        win->timeline()->setLoop(0.5, 1.5, true);
        win->engine().seek(0.7);
        win->actSpeedDown->trigger();
        win->actSpeedDown->trigger();
        QVERIFY(win->speedSpin()->value() == 90 && win->speed() == 100); // debounced
        QVERIFY(waitUntil([&] { return win->speed() == 90; }));
        QCOMPARE(win->semitones(), 0.0);
        QCOMPARE(win->engine().frames(), std::llround(88200 / 0.9));
        QVERIFY(near(win->engine().duration(), 2.0) && near(win->timeline()->duration(), 2.0));
        QVERIFY(near(win->engine().position(), 0.7, 0.01) && win->engine().loopActive());
        // Renders at the new speed: the loop (1 s of song) lasts 1 / 0.9 s.
        const auto loopFile = win->renderToFile(true, tmp(QStringLiteral("loop.wav")));
        QVERIFY(loopFile);
        QVERIFY(std::abs(double(loadAudio(*loopFile).frames()) - SR / 0.9) <= 2);
        const auto all = win->renderToFile(false, tmp(QStringLiteral("all.wav")));
        QCOMPARE((long long)loadAudio(*all).frames(), win->engine().frames());
        // Combined with a transposition; then saved and reopened.
        win->transposeSpin()->setValue(-1.5);
        QVERIFY(waitUntil([&] { return win->semitones() == -1.5; }));
        QCOMPARE(win->speed(), 90);
        QVERIFY(win->engine().streamSession()->semitones() == -1.5 && win->engine().streamSession()->speed() == 90);
        m_prompts->savePath = tmp(QStringLiteral("proj"));
        QVERIFY(win->saveProjectAs());
        win.reset();

        auto win2 = makeWindow();
        QVERIFY(win2->openProject(tmp(QStringLiteral("proj"))));
        QVERIFY(win2->speedSpin()->value() == 90 && win2->transposeSpin()->value() == -1.5);
        for (const NamedAudio &t : win2->originals())
            QCOMPARE(t.audio->frames(), std::size_t(88200)); // saved at the original tempo
        QVERIFY(waitUntil([&] { return win2->speed() == 90 && win2->semitones() == -1.5; }));
        win2->actSpeedReset->trigger();
        win2->applyTranspose();
        QVERIFY(waitUntil([&] { return win2->speed() == 100; }));
        QCOMPARE(win2->engine().frames(), 88200LL);
    }

    void realtimePlaybackIsTransposed()
    {
        auto win = stemsWindow(); // bass 110 Hz + vocals 440 Hz
        win->timeline()->setLoop(0.5, 1.5, true);
        win->engine().seek(0.6);
        win->transposeSpin()->setValue(12);
        win->speedSpin()->setValue(80);
        win->applyTranspose();
        QVERIFY(win->engine().streamSession()->waitReady(std::llround(0.6 * SR / 0.8)));
        const auto audio = heard(*win, 1.0);
        std::size_t n = 1;
        while (n < audio.size())
            n *= 2;
        std::vector<double> w(n, 0.0);
        for (std::size_t i = 0; i < audio.size(); ++i)
            w[i] = audio[i] * (0.5 - 0.5 * std::cos(2 * Pi * double(i) / double(audio.size() - 1)));
        Eigen::FFT<double> fft;
        fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
        std::vector<std::complex<double>> spec(n / 2 + 1);
        fft.fwd(spec.data(), w.data(), Eigen::Index(n));
        double peak = 0;
        for (const auto &c : spec)
            peak = std::max(peak, std::abs(c));
        for (std::size_t k = 0; k < spec.size(); ++k)
            if (std::abs(spec[k]) > 0.3 * peak) { // an octave up
                const double f = std::round(double(k) * SR / double(n) / 10) * 10;
                QVERIFY2(f == 220 || f == 880, qPrintable(QString::number(f)));
            }
        QVERIFY(near(win->engine().position(), 0.6 + 0.8, 0.1)); // 80 % of real time
        QVERIFY(win->engine().loopActive());
    }

    // ----- projects ----------------------------------------------------------------------

    void projectSaveAndReopen()
    {
        auto win = stemsWindow();
        const QString song = win->sourcePath();
        std::vector<AudioPtr> originals;
        for (const NamedAudio &t : win->originals())
            originals.push_back(t.audio);
        win->lanes()[0]->muteButton()->click();
        win->lanes()[1]->soloButton()->click();
        win->timeline()->setLoop(0.5, 1.5, false);
        win->engine().seek(1.25);
        win->transposeSpin()->setValue(2);
        QVERIFY(waitUntil([&] { return win->semitones() == 2; }));
        m_prompts->savePath = tmp(QStringLiteral("My Project"));
        QVERIFY(win->actSave->isEnabled());
        win->actSave->trigger(); // no project yet: Save As
        const QString proj = tmp(QStringLiteral("My Project"));
        QVERIFY(QFileInfo(QDir(proj).filePath(ProjectFileName)).isFile());
        QCOMPARE(QDir(QDir(proj).filePath(TracksDir)).entryList({QStringLiteral("*.flac")}).size(), 2);
        QVERIFY(win->windowTitle().startsWith(QStringLiteral("My Project —")));
        win.reset();

        auto win2 = makeWindow();
        QVERIFY(win2->openProject(proj));
        const auto tracks = win2->engine().tracks();
        QVERIFY(tracks[0].name == QLatin1String("vocals") && tracks[0].mute && !tracks[0].solo);
        QVERIFY(tracks[1].name == QLatin1String("bass") && !tracks[1].mute && tracks[1].solo);
        QVERIFY(near(win2->timeline()->loop()->first, 0.5) && !win2->timeline()->loopEnabled());
        QVERIFY(near(win2->engine().position(), 1.25, 0.01));
        QVERIFY(win2->separated() && win2->sourcePath() == song);
        QCOMPARE(win2->transposeSpin()->value(), 2.0);
        for (std::size_t i = 0; i < originals.size(); ++i) // saved at the original pitch
            for (std::size_t k = 0; k < originals[i]->samples.size(); k += 97)
                QVERIFY(near(win2->originals()[i].audio->samples[k], originals[i]->samples[k], 1e-5));
        QVERIFY(waitUntil([&] { return win2->semitones() == 2; }));
        QVERIFY(!win2->isDirty() && !win2->windowTitle().contains(QLatin1Char('*')));
        win2->close();
        QVERIFY(m_prompts->asked.isEmpty()); // nothing unsaved: no prompts
    }

    void settingsChangeMarksDirtyAndResavesJsonOnly()
    {
        auto win = stemsWindow();
        m_prompts->savePath = tmp(QStringLiteral("p"));
        QVERIFY(win->saveProjectAs());
        const QString tracksDir = tmp(QStringLiteral("p/tracks"));
        auto mtimes = [&] {
            QStringList out;
            for (const QFileInfo &f : QDir(tracksDir).entryInfoList(QDir::Files, QDir::Name))
                out << f.fileName() + QString::number(f.lastModified().toMSecsSinceEpoch());
            return out;
        };
        const QStringList before = mtimes();
        win->lanes()[1]->muteButton()->click();
        QVERIFY(win->isDirty() && win->windowTitle().contains(QStringLiteral("p* —")));
        win->actSave->trigger();
        QVERIFY(!win->isDirty() && !win->windowTitle().contains(QLatin1Char('*')));
        QCOMPARE(mtimes(), before);
        const QJsonArray tracks = readJson(tmp(QStringLiteral("p/project.json"))).value(QStringLiteral("tracks")).toArray();
        QVERIFY(!tracks[0].toObject().value(QStringLiteral("mute")).toBool() &&
                tracks[1].toObject().value(QStringLiteral("mute")).toBool());
    }

    void closeWithUnsavedChangesPrompts()
    {
        auto win = stemsWindow();
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        win->lanes()[0]->soloButton()->click();
        m_prompts->defaultAnswer = QMessageBox::Cancel;
        win->close();
        QVERIFY(win->isVisible() && m_prompts->asked == QStringList{QStringLiteral("Unsaved changes")});
        m_prompts->defaultAnswer = QMessageBox::Save;
        win->close();
        QVERIFY(!win->isVisible() && !win->isDirty());
        QVERIFY(readJson(tmp(QStringLiteral("p/project.json")))
                    .value(QStringLiteral("tracks")).toArray()[0].toObject().value(QStringLiteral("solo")).toBool());
    }

    void unseparatedProjectGetsStemsOnNextSave()
    {
        const QString song = makeSong(tmp(), 2.0);
        auto win = makeWindow();
        win->openFile(song, false);
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        QCOMPARE(QDir(tmp(QStringLiteral("p/tracks"))).entryList(QDir::Files), QStringList{QStringLiteral("song.flac")});
        cacheStems(song, {constStem("bass", 0.1f, 88200), constStem("drums", 0.2f, 88200)});
        win->startSeparation();
        QVERIFY(win->isDirty());
        win->saveProject();
        QCOMPARE(QDir(tmp(QStringLiteral("p/tracks"))).entryList(QDir::Files, QDir::Name),
                 (QStringList{QStringLiteral("bass.flac"), QStringLiteral("drums.flac")}));
        win.reset();
        auto win2 = makeWindow();
        win2->openPath(tmp(QStringLiteral("p"))); // a folder works too
        const QStringList n = names(win2->engine().tracks());
        QVERIFY(n.mid(0, 2) == (QStringList{QStringLiteral("bass"), QStringLiteral("drums")}) && win2->separated());
        QVERIFY(!win2->actSeparate->isEnabled());
    }

    void unseparatedProjectWithMovedSourceSeparatesSavedTrack()
    {
        QDir(tmp()).mkdir(QStringLiteral("music"));
        const QString song = makeSong(tmp(QStringLiteral("music")), 1.0);
        auto win = makeWindow();
        win->openFile(song, false);
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        win.reset();
        QFile::remove(song);
        auto win2 = makeWindow();
        win2->openProject(tmp(QStringLiteral("p/project.json")));
        QCOMPARE(win2->sourcePath(), tmp(QStringLiteral("p/tracks/song.flac")));
        QVERIFY(win2->actSeparate->isEnabled());
    }

    void openBadProjectShowsError()
    {
        writeJson(tmp(QStringLiteral("project.json")), {});
        auto win = makeWindow();
        QVERIFY(!win->openProject(tmp()));
        QCOMPARE(m_prompts->criticals.size(), 1);
    }

    // ----- render ------------------------------------------------------------------------

    void renderAudibleTracksAndLoop()
    {
        auto win = stemsWindow(); // vocals (440 Hz), bass (110 Hz)
        const AudioPtr bass = win->engine().tracks()[1].audio;
        win->lanes()[0]->muteButton()->click();
        QVERIFY(win->actRender->isEnabled() && !win->actRenderLoop->isEnabled());
        // A name without extension + the MP3 filter: .mp3 appended.
        m_prompts->savePath = tmp(QStringLiteral("out"));
        m_prompts->saveFilter = QStringLiteral("MP3 (*.mp3)");
        win->actRender->trigger();
        QVERIFY(QFileInfo(tmp(QStringLiteral("out.mp3"))).isFile());
        QVERIFY(m_prompts->lastSaveDefault.endsWith(QStringLiteral("song - backing.wav")));
        const QString msg = win->statusBar()->currentMessage();
        QVERIFY(msg.contains(QStringLiteral("bass")) && !msg.contains(QStringLiteral("vocals")));
        win->timeline()->setLoop(0.5, 1.5, true);
        QVERIFY(win->actRenderLoop->isEnabled());
        const auto path = win->renderToFile(true, tmp(QStringLiteral("loop.wav")));
        const AudioBuffer data = loadAudio(*path);
        QCOMPARE(data.frames(), std::size_t(44100));
        for (std::size_t i = 0; i < data.samples.size(); ++i) // only bass, only the loop
            QVERIFY(near(data.samples[i], bass->samples[2 * 22050 + i], 1e-5));
    }

    void renderUsesCurrentTranspositionAndWaitsForIt()
    {
        auto win = stemsWindow();
        win->transposeSpin()->setValue(4);
        QVERIFY(!win->renderToFile(false, tmp(QStringLiteral("early.wav")))); // still pending
        QVERIFY(m_prompts->infos == QStringList{QStringLiteral("Transposition in progress")});
        QVERIFY(!QFile::exists(tmp(QStringLiteral("early.wav"))));
        QVERIFY(waitUntil([&] { return win->semitones() == 4; }));
        const auto path = win->renderToFile(false, tmp(QStringLiteral("t.wav")));
        QVERIFY(path);
        const AudioBuffer data = loadAudio(*path);
        // rendered offline with the same processing as the real-time playback
        const auto expected = transposeTracks(win->originals(), 4);
        for (std::size_t i = 0; i < data.samples.size(); i += 13)
            QVERIFY(near(data.samples[i], expected[0]->samples[i] + expected[1]->samples[i], 1e-4));
    }

    void renderNothingAudibleShowsError()
    {
        auto win = stemsWindow();
        for (int i : {0, 1}) // the song's tracks (the metronome lane is muted by default)
            win->lanes()[i]->muteButton()->click();
        QVERIFY(!win->renderToFile(false, tmp(QStringLiteral("x.wav"))));
        QVERIFY(m_prompts->criticals.value(0).contains(QStringLiteral("no track is audible")));
    }

    // ----- volume --------------------------------------------------------------------------

    void volumeSlider()
    {
        auto win = stemsWindow();
        TrackLane *lane = win->lanes()[1]; // bass
        lane->volume()->setValue(-6);
        QVERIFY(near(win->engine().tracks()[1].gain, std::pow(10.0, -6 / 20.0), 1e-6));
        QVERIFY(lane->gainLabel()->text() == QLatin1String("-6 dB") && near(lane->waveform()->gain(), 0.501, 1e-3));
        lane->volume()->setValue(GainMinDb); // the bottom of the range: silent
        QVERIFY(win->engine().tracks()[1].gain == 0.0f && lane->gainLabel()->text() == QStringLiteral("−∞ dB"));
        QTest::mouseDClick(lane->volume(), Qt::LeftButton, {}, QPoint(5, lane->volume()->height() / 2));
        QVERIFY(lane->volume()->value() == 0 && win->engine().tracks()[1].gain == 1.0f);
        // saved in the project, restored on the slider
        lane->volume()->setValue(-12);
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        const auto path = win->renderToFile(false, tmp(QStringLiteral("mix.wav")));
        const AudioBuffer data = loadAudio(*path);
        const auto tracks = win->engine().tracks();
        for (std::size_t i = 0; i < data.samples.size(); i += 11)
            QVERIFY(near(data.samples[i], tracks[0].audio->samples[i] + tracks[1].audio->samples[i] * dbToGain(-12), 1e-4));
        win.reset();
        auto win2 = makeWindow();
        win2->openProject(tmp(QStringLiteral("p")));
        QVERIFY(win2->lanes()[1]->volume()->value() == -12 && win2->lanes()[1]->gainLabel()->text() == QLatin1String("-12 dB"));
        QVERIFY(near(win2->engine().tracks()[1].gain, dbToGain(-12), 1e-6));
        QVERIFY(gainToDb(0.0f) == GainMinDb && gainToDb(1.0f) == 0 && gainToDb(100.0f) == 6);
    }

    void themeApplies()
    {
        theme::applyTheme(*qApp);
        for (const char *kind : {"play", "pause", "stop", "loop", "open", "save", "split", "metronome", "start"})
            QVERIFY(!theme::icon(QString::fromLatin1(kind)).isNull());
        QVERIFY(theme::trackColor(QStringLiteral("vocals"), 0) != theme::trackColor(QStringLiteral("bass"), 1));
        QVERIFY(theme::trackColor(QStringLiteral("zither"), 0) != theme::trackColor(QStringLiteral("kazoo"), 1));
        QVERIFY(!theme::appIcon().isNull());
        auto win = makeWindow();
        win->grab();
    }

    // ----- the separation model ----------------------------------------------------------

    void checkModelUpdatesFlow()
    {
        FakeHub hub;
        hub.setModel(QStringLiteral("abc"), QByteArray(100000, 'w'));
        qputenv("HF_ENDPOINT", hub.url().toLocal8Bit());
        auto win = makeWindow();
        auto run = [&] {
            m_prompts->infos.clear();
            m_prompts->warnings.clear();
            m_prompts->asked.clear();
            win->actCheckModel->trigger();
            QVERIFY(!win->actCheckModel->isEnabled());
            QVERIFY(waitUntil([&] { return !win->modelTaskRunning(); }, 10));
            QVERIFY(win->actCheckModel->isEnabled());
        };
        auto lastInfo = [&] { return m_prompts->infoTexts.value(m_prompts->infoTexts.size() - 1); };

        run(); // nothing installed
        QVERIFY(lastInfo().contains(QStringLiteral("hasn't been downloaded yet")));
        downloadModel();
        run();
        QCOMPARE(lastInfo(), QStringLiteral("The separation model is up to date (revision 11111111)."));
        hub.fail = true;
        run();
        QVERIFY(m_prompts->warnings.value(0).contains(QStringLiteral("Could not reach Hugging Face")));
        hub.fail = false;

        hub.revision = QStringLiteral("2222222222222222222222222222222222222222");
        hub.files[QStringLiteral("abc.safetensors")] = QByteArray(55'000'000 / 1000, 'v');
        m_prompts->answers = {QMessageBox::No};
        run();
        QVERIFY(m_prompts->lastQuestion.contains(QStringLiteral("Changed files: abc.safetensors")));
        QCOMPARE(installedModel()->revision, QStringLiteral("1111111111111111111111111111111111111111")); // declined

        m_prompts->answers = {QMessageBox::Yes};
        run(); // the check, then the download it starts
        QVERIFY(waitUntil([&] { return !win->modelTaskRunning() && lastInfo().contains(QStringLiteral("updated")); }, 10));
        QCOMPARE(lastInfo(), QStringLiteral("The separation model was updated (revision 22222222).\nIt will be used for "
                                            "songs separated from now on."));
        QCOMPARE(installedModel()->revision, hub.revision);

        AppSettings settings; // the cache dialog shows it
        CacheDialog dlg(nullptr, settings, m_prompts);
        QVERIFY(dlg.modelLabel()->text().contains(QStringLiteral("version 22222222")));
        QVERIFY(dlg.modelLabel()->text().contains(QStringLiteral("downloaded by this app")));
    }

    void firstSeparationDownloadsTheModel()
    {
        // Separating with no model installed downloads it first. (The fake model's
        // weights aren't a real network: loading them then fails, cleanly.)
        FakeHub hub;
        hub.setModel(QStringLiteral("abc"), QByteArray(1000, 'w'));
        qputenv("HF_ENDPOINT", hub.url().toLocal8Bit());
        auto win = makeWindow();
        QStringList messages;
        win->openFile(makeSong(tmp(), 1.0));
        QVERIFY(win->separationRunning());
        QVERIFY(waitUntil([&] { return !win->separationRunning(); }, 30));
        QVERIFY(installedModel() && installedModel()->appOwned);
        QCOMPARE(m_prompts->warnings.size(), 1);
        QVERIFY2(m_prompts->warnings[0].contains(QStringLiteral("not a valid model file")), qPrintable(m_prompts->warnings[0]));
        QCOMPARE(win->lanes().size(), std::size_t(1)); // the original audio is still loaded
    }

    // ----- cache dialog --------------------------------------------------------------------

    void cacheDialog()
    {
        QStringList dirs;
        for (const char *name : {"one.mp3", "two.mp3", "three.mp3"}) {
            const QString src = tmp(QString::fromLatin1(name));
            QFile f(src);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(name);
            f.close();
            writeStems(cacheDirFor(src), {constStem("bass", 0, 1000)}, SR, QString::fromLatin1(name), DefaultModel);
            dirs << cacheDirFor(src);
        }
        const QString leftover = QFileInfo(dirs[0]).absoluteDir().filePath(QStringLiteral(".tmp-crash-1"));
        QDir().mkpath(leftover);
        AppSettings settings;

        CacheDialog busy(nullptr, settings, m_prompts, {}, true); // a separation's temp folder is not offered
        QVERIFY(busy.leftovers().isEmpty() && !busy.summary()->text().contains(QStringLiteral("left over")));

        CacheDialog dlg(nullptr, settings, m_prompts, dirs[1]);
        QVERIFY(dlg.tree()->topLevelItemCount() == 3 && dlg.summary()->text().contains(QStringLiteral("3 songs")));
        QVERIFY(dlg.summary()->text().contains(QStringLiteral("left over")));
        int target = -1;
        bool openMarked = false;
        for (int i = 0; i < 3; ++i) {
            openMarked = openMarked || dlg.tree()->topLevelItem(i)->text(0) == QLatin1String("two.mp3   (open now)");
            if (dlg.tree()->topLevelItem(i)->text(0).startsWith(QLatin1String("one")))
                target = i;
        }
        QVERIFY(openMarked && !dlg.deleteSelectedButton()->isEnabled());
        dlg.tree()->topLevelItem(target)->setSelected(true);
        m_prompts->answers = {QMessageBox::No};
        dlg.deleteSelectedButton()->click();
        QVERIFY(QFileInfo::exists(dirs[0]));
        dlg.tree()->topLevelItem(target)->setSelected(true);
        m_prompts->answers = {QMessageBox::Yes};
        dlg.deleteSelectedButton()->click();
        QVERIFY(!QFileInfo::exists(dirs[0]) && dlg.tree()->topLevelItemCount() == 2 && dlg.freed() > 0);
        m_prompts->answers = {QMessageBox::Yes};
        dlg.deleteAllButton()->click();
        for (const QString &d : dirs)
            QVERIFY(!QFileInfo::exists(d));
        QVERIFY(!QFileInfo::exists(leftover) && dlg.tree()->topLevelItemCount() == 0 && !dlg.deleteAllButton()->isEnabled());
    }

    void cacheDialogEnterNeverDeletes()
    {
        const QString src = tmp(QStringLiteral("x.mp3"));
        QFile f(src);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("x");
        f.close();
        const QString d = cacheDirFor(src);
        writeStems(d, {constStem("bass", 0, 10)}, SR, QStringLiteral("x.mp3"), QStringLiteral("m"));
        AppSettings settings;
        m_prompts->defaultAnswer = QMessageBox::Yes;
        CacheDialog dlg(nullptr, settings, m_prompts);
        dlg.show();
        dlg.tree()->topLevelItem(0)->setSelected(true);
        QTest::keyClick(&dlg, Qt::Key_Return);
        QVERIFY(QFileInfo::exists(d) && !dlg.isVisible()); // Enter closed the dialog, deleted nothing
    }

    void cacheLimitSettingInDialog()
    {
        AppSettings settings;
        QCOMPARE(settings.cacheLimit(), std::optional<qint64>(DefaultCacheLimit));
        QStringList dirs;
        for (int i = 0; i < 3; ++i) {
            const QString name = QStringLiteral("%1.mp3").arg(QChar(u'a' + i));
            const QString src = tmp(name);
            QFile f(src);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(name.toUtf8());
            f.close();
            const QString d = cacheDirFor(src);
            writeStems(d, {constStem("bass", 0, 5000)}, SR, name, QStringLiteral("m"));
            std::filesystem::last_write_time( // a oldest, c newest
                std::filesystem::path(QFile::encodeName(QDir(d).filePath(ManifestFile)).toStdString()),
                std::filesystem::file_time_type::clock::now() - std::chrono::seconds(100 - i));
            dirs << d;
        }
        qint64 size = 0;
        for (const auto &s : cache::listCachedSongs())
            size = std::max(size, s.size);
        // fits two songs: written in settings.ini by hand, so the dialog offers it as a choice
        const qint64 small = qint64(2.5 * size);
        CacheDialog dlg(nullptr, settings, m_prompts, dirs[0]); // a.mp3 is open
        QCOMPARE(dlg.limit()->currentText(), QStringLiteral("5.0 GB"));
        dlg.limit()->setCurrentIndex(dlg.limit()->findData(QStringLiteral("none"))); // no limit: nothing to remove
        QVERIFY(!settings.cacheLimit() && m_prompts->asked.isEmpty());

        settings.setCacheLimit(small);
        CacheDialog dlg2(nullptr, settings, m_prompts, dirs[0]);
        settings.setCacheLimit(std::nullopt);
        dlg2.limit()->setCurrentIndex(dlg2.limit()->findData(QStringLiteral("none")));
        // Two songs fit: the least recently used one that isn't open (b.mp3) must go.
        m_prompts->answers = {QMessageBox::No};
        dlg2.limit()->setCurrentIndex(dlg2.limit()->findData(small));
        QVERIFY(m_prompts->lastQuestion.contains(QStringLiteral("b.mp3")) && !m_prompts->lastQuestion.contains(QStringLiteral("a.mp3")));
        QVERIFY(!settings.cacheLimit() && dlg2.limit()->currentData().toString() == QLatin1String("none")); // reverted
        for (const QString &d : dirs)
            QVERIFY(QFileInfo::exists(d));
        m_prompts->answers = {QMessageBox::Yes};
        dlg2.limit()->setCurrentIndex(dlg2.limit()->findData(small));
        QCOMPARE(settings.cacheLimit(), std::optional<qint64>(small));
        QVERIFY(QFileInfo::exists(dirs[0]) && !QFileInfo::exists(dirs[1]) && QFileInfo::exists(dirs[2]));
        QVERIFY(dlg2.freed() > 0 && dlg2.tree()->topLevelItemCount() == 2);
        QCOMPARE(AppSettings().cacheLimit(), std::optional<qint64>(small)); // persisted
    }

    void limitEnforcedAfterSeparation()
    {
        auto win = stemsWindow(); // its stems are cached
        const QString other = tmp(QStringLiteral("other.mp3"));
        QFile f(other);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("other");
        f.close();
        const QString oldDir = cacheDirFor(other);
        writeStems(oldDir, {constStem("bass", 0, 1000)}, SR, QStringLiteral("other.mp3"), QStringLiteral("m"));
        std::filesystem::last_write_time(std::filesystem::path(QFile::encodeName(QDir(oldDir).filePath(ManifestFile)).toStdString()),
                                         std::filesystem::file_time_type::clock::now() - std::chrono::hours(1000));
        win->settings().setCacheLimit(1); // bytes: everything but the open song must go
        win->onSeparationFinished(cacheDirFor(win->sourcePath()));
        QVERIFY(!QFileInfo::exists(oldDir) && QFileInfo::exists(cacheDirFor(win->sourcePath())));
        QVERIFY(win->statusBar()->currentMessage().contains(QStringLiteral("removed 1 song")));
    }

    // ----- beats, metronome, count-in --------------------------------------------------------

    void metronomeTrackFromCachedBeats()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        const auto tracks = win->engine().tracks();
        QCOMPARE(names(tracks), (QStringList{QStringLiteral("vocals"), QStringLiteral("bass"), QStringLiteral("metronome")}));
        QVERIFY(tracks[2].kind == Track::Kind::Metronome);
        QCOMPARE(win->lanesLayout()->itemAt(0)->widget(), win->lanes()[2]); // shown at the top
        QVERIFY(near(tracks[2].gain, 0.7, 1e-6));
        const auto &click = tracks[2].audio->samples; // clicks on the beats
        double m = 0;
        for (std::size_t i = std::size_t(0.25 * SR); i < std::size_t(0.25 * SR) + 400; ++i)
            m = std::max(m, double(std::abs(click[2 * i])));
        QVERIFY(m > 0.1);
        for (std::size_t i = 0; i < std::size_t(0.24 * SR); ++i)
            QCOMPARE(click[2 * i], 0.0f);
        QVERIFY(win->actCountIn->isEnabled() && win->actTempoDouble->isEnabled());
        win->engine().seek(0.8);
        win->refresh();
        QCOMPARE(win->beatLabel()->text(), QStringLiteral("Bar 1.2  ·  120 BPM"));
        QVERIFY(near(win->lanes()[2]->waveform()->referencePeak(), win->lanes()[2]->waveform()->peak()));
        // muted by default; mute / volume work like any track
        QVERIFY(tracks[2].mute && win->lanes()[2]->muteButton()->isChecked() && !win->lanes()[2]->waveform()->active());
        win->lanes()[2]->muteButton()->click();
        QVERIFY(!win->engine().tracks()[2].mute);
    }

    void transpositionLeavesMetronomeAlone()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        const AudioPtr click = win->engine().tracks()[2].audio;
        QCOMPARE(win->originals().size(), std::size_t(2));
        std::vector<AudioPtr> shifted;
        for (const NamedAudio &t : win->originals()) {
            auto a = std::make_shared<AudioBuffer>(*t.audio);
            for (float &v : a->samples)
                v *= 0.5f;
            shifted.push_back(a);
        }
        win->swapAudio(shifted);
        QCOMPARE(win->engine().tracks()[2].audio, click); // the same buffer
        QCOMPARE(win->engine().tracks()[0].audio, shifted[0]);
    }

    void beatCorrectionsRegenerateMetronome()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        const AudioPtr before = win->engine().tracks()[2].audio;
        win->engine().seek(1.0);
        win->actTempoDouble->trigger();
        QVERIFY(near(win->beatGrid()->tempoAt(1.0), 240));
        QVERIFY(win->engine().tracks()[2].audio->samples != before->samples);
        QVERIFY(win->lanes().size() == 3 && win->lanesLayout()->itemAt(0)->widget() == win->lanes()[2]);
        win->actBarLater->trigger();
        win->actHalfBeat->trigger();
        QVERIFY(win->beatCorrections() == (Corrections{1, true, 1}));
        win->actBeatsReset->trigger();
        QVERIFY(win->engine().tracks()[2].audio->samples == before->samples);
        QVERIFY(!win->actHalfBeat->isChecked());
    }

    void goToBeginningThenPlayCountsIn()
    {
        auto win = makeWindow();
        QVERIFY(!win->actToStart->isEnabled());
        win->openFile(beatsSong());
        QVERIFY(win->actToStart->isEnabled());
        win->actCountIn->setChecked(true);
        win->engine().seek(2.0);
        win->actToStart->trigger();
        QVERIFY(win->engine().position() == 0.0 && !win->engine().isPlaying());
        win->actPlay->trigger();
        QVERIFY(win->engine().countingIn() && near(win->engine().countInRemaining(), 1.75, 0.01));
        win->engine().pause();
    }

    void countInBeforePlayback()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        QVERIFY(win->engine().tracks()[2].mute); // the count-in plays even with the metronome muted
        win->actCountIn->setChecked(true);
        win->engine().seek(0.0);
        win->actPlay->trigger();
        QVERIFY(win->engine().countingIn() && win->engine().isPlaying());
        // first beat at 0.25 s, 4 beats at 0.5 s: the count-in starts at -1.75 s
        QVERIFY(near(win->engine().countInRemaining(), 1.75, 0.01));
        win->refresh();
        QVERIFY(win->timeLabel()->text().contains(QStringLiteral("count-in")));
        std::vector<float> out(2 * std::size_t(SR * 1.75));
        win->engine().renderBlock(out.data(), int(SR * 1.75));
        double m = 0;
        for (int i = 0; i < 400; ++i)
            m = std::max(m, double(std::abs(out[2 * i])));
        QVERIFY(m > 0.1); // the "1" click
        QVERIFY(!win->engine().countingIn() && near(win->engine().position(), 0.0, 0.001));
        win->actPlay->trigger(); // pause: no count-in involved
        win->actCountIn->setChecked(false);
        win->actPlay->trigger();
        QVERIFY(!win->engine().countingIn());
        QVERIFY(!AppSettings().countIn());
    }

    void beatsSavedInProjectAndRestored()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        win->actTempoHalve->trigger();
        win->lanes()[2]->volume()->setValue(-10);
        win->lanes()[2]->soloButton()->click();
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        QCOMPARE(QDir(tmp(QStringLiteral("p/tracks"))).entryList(QDir::Files, QDir::Name),
                 (QStringList{QStringLiteral("bass.flac"), QStringLiteral("vocals.flac")}));
        const QJsonObject doc = readJson(tmp(QStringLiteral("p/project.json")));
        QCOMPARE(doc.value(QStringLiteral("tracks")).toArray().size(), 2);
        QCOMPARE(doc.value(QStringLiteral("beats")).toObject().value(QStringLiteral("corrections")).toObject().value(QStringLiteral("tempo")).toInt(), -1);
        QVERIFY(doc.value(QStringLiteral("metronome")).toObject().value(QStringLiteral("solo")).toBool());
        win.reset();
        auto win2 = makeWindow();
        win2->openProject(tmp(QStringLiteral("p")));
        QCOMPARE(names(win2->engine().tracks()), (QStringList{QStringLiteral("vocals"), QStringLiteral("bass"), QStringLiteral("metronome")}));
        const Track m = win2->engine().tracks()[2];
        QVERIFY(m.solo && near(m.gain, std::pow(10.0, -10 / 20.0), 1e-6));
        QVERIFY(win2->beatCorrections().tempo == -1 && near(win2->beatGrid()->tempoAt(1.0), 60));
        QVERIFY(!win2->isDirty());
    }

    void missingBeatsAreDetected()
    {
        // Stems without beats.json: detected in the background, and stored.
        const QString song = beatsSong(4.0, false);
        auto win = makeWindow();
        win->openFile(song);
        waitForBeats(*win);
        QCOMPARE(names(win->engine().tracks()).last(), QStringLiteral("metronome"));
        QString detector;
        QVERIFY(readBeatsFile(QDir(cacheDirFor(song)).filePath(BeatsFileName), &detector));
        QCOMPARE(detector, BeatDetector);
        QVERIFY(near(win->beatGrid()->tempoAt(1.0), 120));
        QVERIFY(win->statusBar()->currentMessage().startsWith(QStringLiteral("Beats detected: about 120 BPM")));
        // A project saved without beats gets them, and becomes dirty.
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        QJsonObject doc = readJson(tmp(QStringLiteral("p/project.json")));
        doc.insert(QStringLiteral("beats"), QJsonValue::Null);
        writeJson(tmp(QStringLiteral("p/project.json")), doc);
        win.reset();
        auto win2 = makeWindow();
        win2->openProject(tmp(QStringLiteral("p")));
        QVERIFY(!win2->isDirty());
        waitForBeats(*win2);
        QVERIFY(win2->metronomeIndex() && win2->isDirty());
        win2->setDirty(false);
    }

    void stubGridsAreRedone()
    {
        // Grids from the old stub detector, in the stem cache or a project, are detected again.
        auto at100 = [](const AudioBuffer &mix, const ProgressFn &, const CancelFlag *) {
            std::vector<double> beats, downs;
            for (int i = 0; 0.3 + 0.6 * i < mix.seconds(); ++i) {
                beats.push_back(0.3 + 0.6 * i);
                if (i % 4 == 0)
                    downs.push_back(beats.back());
            }
            return BeatGrid(beats, downs);
        };
        const QString song = beatsSong(6.0, false);
        const QString beatsFile = QDir(cacheDirFor(song)).filePath(BeatsFileName);
        writeBeatsFile(beatsFile, stubBeats(AudioBuffer(6 * SR, SR)), StubBeatDetector);
        auto win = makeWindow();
        win->setBeatDetector(at100);
        win->openFile(song);
        waitForBeats(*win);
        QVERIFY(near(win->beatGrid()->tempoAt(2.0), 100));
        QString detector;
        QVERIFY(readBeatsFile(beatsFile, &detector) && detector == BeatDetector);

        // A project with the stub's grid (and corrections made on it): redone, corrections dropped.
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        QJsonObject doc = readJson(tmp(QStringLiteral("p/project.json")));
        QJsonObject beats = stubBeats(AudioBuffer(6 * SR, SR)).toJson();
        beats.insert(QStringLiteral("corrections"), Corrections{1, false, 0}.toJson());
        doc.insert(QStringLiteral("beats"), beats);
        writeJson(tmp(QStringLiteral("p/project.json")), doc);
        win.reset();
        auto win2 = makeWindow();
        win2->setBeatDetector(at100);
        win2->openProject(tmp(QStringLiteral("p")));
        waitForBeats(*win2);
        QVERIFY(near(win2->beatGrid()->tempoAt(2.0), 100));
        QVERIFY(win2->beatCorrections().isIdentity() && win2->isDirty());
        win2->setDirty(false);
    }

    void beatDetectionFailsOrIsCancelled()
    {
        const QString song = beatsSong(4.0, false);
        auto win = makeWindow();
        win->setBeatDetector([](const AudioBuffer &, const ProgressFn &progress, const CancelFlag *) -> BeatGrid {
            progress(0.5, QStringLiteral("Detecting beats…"));
            throw BeatError(QStringLiteral("No clear beat found in this song."));
        });
        win->openFile(song);
        waitForBeats(*win);
        QVERIFY(!win->metronomeIndex() && !win->beatGrid());
        QCOMPARE(win->statusBar()->currentMessage(), QStringLiteral("No metronome: No clear beat found in this song."));
        QVERIFY(!QFileInfo::exists(QDir(cacheDirFor(song)).filePath(BeatsFileName)));

        // A detection still running when the tracks change (or the window closes) is cancelled.
        auto slow = [](const AudioBuffer &, const ProgressFn &, const CancelFlag *cancel) -> BeatGrid {
            while (!*cancel)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            throw Cancelled();
        };
        win->setBeatDetector(slow);
        win->openFile(song);
        QVERIFY(win->beatsRunning());
        win->openFile(makeSong(tmp(), 2.0, QStringLiteral("other.wav")), false);
        QVERIFY(!win->beatsRunning() && !win->beatGrid());
        QApplication::processEvents();
        QVERIFY(!win->metronomeIndex());
        win->openFile(song);
        QVERIFY(win->beatsRunning());
        const auto t0 = std::chrono::steady_clock::now();
        win.reset();
        QVERIFY(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    }

    void aboutShowsTheNotices()
    {
        auto win = makeWindow();
        win->actAbout->trigger();
        win->actAbout->trigger(); // raises the open one
        const auto dialogs = win->findChildren<AboutDialog *>();
        QCOMPARE(dialogs.size(), 1);
        QVERIFY(dialogs[0]->isVisible() && !dialogs[0]->isModal());
        QCOMPARE(AboutDialog::version(), QStringLiteral(BTG_VERSION));
        QVERIFY(!AboutDialog::version().isEmpty());
        QCOMPARE(AppName, QStringLiteral("Benji's Backing Track Generator"));
        QCOMPARE(AppId, QStringLiteral("eu.beniamino.benjisbtg"));
        QCOMPARE(dialogs[0]->windowTitle(), QStringLiteral("About ") + AppName);
        QCOMPARE(win->windowTitle(), AppName);
        // the notices travel inside the binary
        const QString notices = dialogs[0]->notices()->toPlainText();
        for (const char *name : {"demucs.cpp", "beat_this", "Phil Wang", "Eigen", "Meta Platforms", "Sevag H", "Ross Bencina"})
            QVERIFY2(notices.contains(QLatin1String(name)), name);
        QVERIFY(AboutDialog::licenseText().startsWith(QStringLiteral("MIT License")));
        dialogs[0]->grab();
        dialogs[0]->close();
        QApplication::processEvents();
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QVERIFY(win->findChildren<AboutDialog *>().isEmpty());
    }

    void renderIncludesAudibleMetronome()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        win->lanes()[2]->muteButton()->click(); // unmute (muted by default)
        const auto a = win->renderToFile(false, tmp(QStringLiteral("a.wav")));
        QVERIFY(win->statusBar()->currentMessage().contains(QStringLiteral("metronome")));
        win->lanes()[2]->muteButton()->click();
        const auto b = win->renderToFile(false, tmp(QStringLiteral("b.wav")));
        const AudioBuffer da = loadAudio(*a), db = loadAudio(*b);
        double m = 0;
        for (std::size_t i = 0; i < da.samples.size(); ++i)
            m = std::max(m, double(std::abs(da.samples[i] - db.samples[i])));
        QVERIFY(m > 0.1);
    }

    void projectKeepsUnmutedMetronome()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        QVERIFY(win->engine().tracks()[2].mute);
        win->lanes()[2]->muteButton()->click();
        m_prompts->savePath = tmp(QStringLiteral("p"));
        win->saveProjectAs();
        win.reset();
        auto win2 = makeWindow();
        win2->openProject(tmp(QStringLiteral("p")));
        QVERIFY(!win2->engine().tracks()[2].mute); // the saved state wins over the default
    }

    void speedRegeneratesMetronomeAndCountIn()
    {
        auto win = makeWindow();
        win->openFile(beatsSong());
        win->speedSpin()->setValue(80);
        win->applyTranspose();
        QCOMPARE(win->speed(), 80);
        const AudioPtr click = win->engine().tracks()[2].audio;
        QCOMPARE((long long)click->frames(), win->engine().frames());
        QCOMPARE(win->engine().frames(), std::llround(4 * SR / 0.8));
        const std::size_t first = std::size_t(0.25 / 0.8 * SR); // the first beat at the slower tempo
        for (std::size_t i = 0; i + 50 < first; ++i)
            QCOMPARE(click->samples[2 * i], 0.0f);
        double m = 0;
        for (std::size_t i = first; i < first + 400; ++i)
            m = std::max(m, double(std::abs(click->samples[2 * i])));
        QVERIFY(m > 0.1);
        win->engine().seek(0.8);
        win->refresh();
        QCOMPARE(win->beatLabel()->text(), QStringLiteral("Bar 1.2  ·  96 BPM"));
        win->actTempoDouble->trigger(); // corrections regenerate it at the playing tempo too
        QCOMPARE((long long)win->engine().tracks()[2].audio->frames(), win->engine().frames());
        win->actBeatsReset->trigger();
        win->actCountIn->setChecked(true); // the count-in follows the slower tempo
        win->engine().seek(0.0);
        win->actPlay->trigger();
        QVERIFY(win->engine().countingIn() && near(win->engine().countInRemaining(), 1.75 / 0.8, 0.01));
        win->engine().pause();
    }

    // ----- timeline -------------------------------------------------------------------------

    void timelineZoomPanAndFollow()
    {
        Timeline tl;
        tl.setDuration(100.0);
        QVERIFY(tl.view() == (Timeline::Loop{0.0, 100.0}) && !tl.zoomed());
        tl.zoom(0.5, 50.0); // the anchor stays put on screen
        QVERIFY(near(tl.view().first, 25.0) && near(tl.view().second, 75.0));
        QVERIFY(near(tl.xToTime(500, 1000), 50.0) && near(tl.timeToX(25.0, 1000), 0.0));
        tl.pan(-100); // clamped to the song
        QVERIFY(near(tl.view().first, 0.0) && near(tl.view().second, 50.0));
        tl.pan(1000);
        QVERIFY(near(tl.view().first, 50.0) && near(tl.view().second, 100.0));
        tl.zoom(1e-6, 60.0);
        QVERIFY(near(tl.view().second - tl.view().first, MinViewSeconds));
        tl.zoom(1e6, 60.0);
        QVERIFY(tl.view() == (Timeline::Loop{0.0, 100.0}));
        // Playback running off the right edge pages the view along...
        tl.zoom(0.1, 0.0);
        QVERIFY(near(tl.view().first, 0.0) && near(tl.view().second, 10.0));
        tl.setPosition(9.9);
        tl.setPosition(10.1);
        QVERIFY(near(tl.view().first, 10.1) && near(tl.view().second, 20.1));
        // ...but not once the user has scrolled away from the playhead.
        tl.pan(30);
        tl.setPosition(10.3);
        QVERIFY(near(tl.view().first, 40.1) && near(tl.view().second, 50.1));
        tl.setDuration(50.0); // a new song shows all of it
        QVERIFY(tl.view() == (Timeline::Loop{0.0, 50.0}));
    }

    void wheelZoomAndMiddleDragPan()
    {
        auto win = makeWindow();
        win->openFile(makeSong(tmp(), 10.0), false);
        QApplication::processEvents();
        WaveformView *wave = win->lanes()[0]->waveform();
        Timeline *tl = win->timeline();
        const QPointF mid(wave->width() / 2.0, wave->height() / 2.0);
        auto wheel = [&](int dy, Qt::KeyboardModifiers mods = Qt::NoModifier) {
            QWheelEvent ev(mid, wave->mapToGlobal(mid), QPoint(), QPoint(0, dy), Qt::NoButton, mods, Qt::NoScrollPhase, false);
            QApplication::sendEvent(wave, &ev);
        };
        for (int i = 0; i < 3; ++i)
            wheel(120);
        const auto [start, end] = tl->view();
        QVERIFY(end - start < 10.0);
        QVERIFY(near((start + end) / 2, 5.0, 0.01)); // zoomed around the cursor
        wave->grab();
        win->ruler()->grab();
        auto mouse = [&](QEvent::Type type, double x, Qt::MouseButtons buttons) {
            const QPointF pos(x, mid.y());
            QMouseEvent ev(type, pos, wave->mapToGlobal(pos), Qt::MiddleButton, buttons, Qt::NoModifier);
            QApplication::sendEvent(wave, &ev);
        };
        const double span = end - start;
        const double position = win->engine().position();
        mouse(QEvent::MouseButtonPress, mid.x(), Qt::MiddleButton);
        mouse(QEvent::MouseMove, mid.x() - wave->width() / 4.0, Qt::MiddleButton);
        mouse(QEvent::MouseButtonRelease, mid.x() - wave->width() / 4.0, Qt::NoButton);
        QVERIFY(near(tl->view().first, start + span / 4, 1e-6)); // dragged the song left
        QCOMPARE(win->engine().position(), position); // panning does not seek
        wheel(120, Qt::ShiftModifier); // Shift+wheel scrolls
        QVERIFY(tl->view().first < start + span / 4);
        QVERIFY(win->actZoomReset->isEnabled() && win->actZoomReset->shortcut().toString() == QLatin1String("Z"));
        win->actZoomReset->trigger();
        QVERIFY(tl->view() == (Timeline::Loop{0.0, 10.0}) && !win->actZoomReset->isEnabled());
        wheel(120);
        for (int i = 0; i < 20; ++i)
            wheel(-120);
        QVERIFY(near(tl->view().first, 0.0) && near(tl->view().second, 10.0));
    }

    void barsShownOnTheTimeline()
    {
        auto win = loadedWindow(10.0);
        Timeline *tl = win->timeline();
        BarRuler *bars = win->barRuler();
        QVERIFY(bars->isVisible() && tl->downbeats().empty()); // not separated: no beats yet

        bars->grab();
        std::vector<double> beats, downs;
        for (double b = 0.5; b < 10.0; b += 0.5)
            beats.push_back(b);
        for (std::size_t i = 0; i < beats.size(); i += 4)
            downs.push_back(beats[i]);
        win->setBeats(BeatGrid(beats, downs), {});
        QCOMPARE(tl->downbeats().size(), downs.size());
        QList<int> numbers;
        for (const auto &[n, t] : tl->visibleBars(bars->width()))
            numbers << n;
        QCOMPARE(numbers, (QList<int>{1, 2, 3, 4, 5}));
        QVERIFY(tl->barStride(20) > 1);
        QVERIFY(!tl->visibleBeats(bars->width()).empty() && tl->visibleBeats(20).empty());
        tl->zoom(0.25, 5.0);
        numbers.clear(); // view 3.75 s – 6.25 s: bar 2 labelled at the left edge, bar 4 out of view
        for (const auto &[n, t] : tl->visibleBars(bars->width()))
            numbers << n;
        QCOMPARE(numbers, (QList<int>{2, 3}));
        bars->grab();
        win->lanes()[0]->waveform()->grab();
        tl->resetView();
        const double w = bars->width();
        drag(bars, w * 0.48, w * 0.48, 0); // 4.8 s, in bar 3 (4.5 s – 6.5 s)
        QVERIFY(near(win->engine().position(), 4.5, 0.01));
        drag(bars, w * 0.02, w * 0.02, 0); // before bar 1: the song start
        QVERIFY(near(win->engine().position(), 0.0, 0.01));
    }

    void barRulerDragLoopsWholeBars()
    {
        auto win = loadedWindow(10.0);
        Timeline *tl = win->timeline();
        BarRuler *bars = win->barRuler();
        std::vector<double> beats, downs;
        for (double b = 0.5; b < 10.0; b += 0.5)
            beats.push_back(b);
        for (std::size_t i = 0; i < beats.size(); i += 4)
            downs.push_back(beats[i]); // bars start at 0.5, 2.5, 4.5, 6.5, 8.5
        win->setBeats(BeatGrid(beats, downs), {});
        const double w = bars->width();
        drag(bars, w * 0.30, w * 0.10); // from inside bar 2 back to inside bar 1: bars 1–2
        QVERIFY(near(tl->loop()->first, 0.5) && near(tl->loop()->second, 4.5));
        QVERIFY(tl->loopEnabled() && win->engine().loopActive());
        QVERIFY(0.5 <= win->engine().position() && win->engine().position() <= 4.5);
        drag(bars, w * 0.90, w * 0.95); // inside one bar: that bar; the last runs to the end
        QVERIFY(near(tl->loop()->first, 8.5) && near(tl->loop()->second, 10.0));
        drag(bars, w * 0.92, w * 0.92, 0); // a plain click jumps to the bar start (inside: kept)
        QVERIFY(tl->loop() && near(win->engine().position(), 8.5, 0.01));
    }

    void rasterizeWaveformCoverageAndGradient()
    {
        const QColor edge(255, 0, 0, 255), core(0, 0, 255, 255);
        const QImage img = rasterizeWaveform({2.0f, 0.0f, 4.5f}, {6.0f, 10.0f, 5.0f}, 10, edge, core);
        QVERIFY(img.width() == 3 && img.height() == 10);
        auto alpha = [&](int x, int y) { return qAlpha(img.pixel(x, y)); };
        const int col0[] = {0, 0, 255, 255, 255, 255, 0, 0, 0, 0}; // rows 2..5 covered
        for (int y = 0; y < 10; ++y)
            QCOMPARE(alpha(0, y), col0[y]);
        for (int y = 0; y < 10; ++y)
            QCOMPARE(alpha(1, y), 255); // full height
        QVERIFY(alpha(2, 4) == 128 && alpha(2, 3) + alpha(2, 5) == 0); // half a pixel: anti-aliased
        // the edge color (red) at the top and bottom, the core (blue) in the middle
        QVERIFY(qRed(img.pixel(1, 0)) > 200 && qBlue(img.pixel(1, 0)) < 50);
        QVERIFY(qRed(img.pixel(1, 9)) > 200 && qBlue(img.pixel(1, 9)) < 50);
        QVERIFY(qBlue(img.pixel(1, 5)) > 200 && qRed(img.pixel(1, 5)) < 50);
    }
};

int main(int argc, char **argv)
{
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    TestUi test;
    return QTest::qExec(&test, argc, argv);
}

#include "test_ui.moc"
