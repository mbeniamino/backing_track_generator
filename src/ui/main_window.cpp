#include "main_window.h"

#include "audio_io.h"
#include "cache.h"
#include "cache_dialog.h"
#include "about_dialog.h"
#include "app_info.h"
#include "jobs.h"
#include "model_files.h"
#include "project.h"
#include "realtime.h"
#include "render.h"
#include "stem_cache.h"
#include "theme.h"
#include "timefmt.h"
#include "track_lane.h"

#include <QAction>
#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QEventLoop>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QLabel>
#include <QMenuBar>
#include <QMimeData>
#include <QProgressBar>
#include <QProgressDialog>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QVBoxLayout>

#include <cmath>

namespace btg {

namespace {

const QString AudioFilter = QStringLiteral(
    "Audio files (*.wav *.flac *.mp3 *.ogg *.m4a *.aac *.opus *.aiff *.aif);;All files (*)");
constexpr int UiRefreshMs = 30;
constexpr int TransposeDebounceMs = 100; // wait for the user to stop clicking before switching
const QString Metronome = QStringLiteral("metronome");
constexpr float MetronomeDefaultGain = 0.7f; // about -3 dB

// Shows the wait cursor for its lifetime.
struct WaitCursor
{
    WaitCursor() { QApplication::setOverrideCursor(Qt::WaitCursor); }
    ~WaitCursor() { QApplication::restoreOverrideCursor(); }
};

QString completeStem(const QString &path)
{
    return QFileInfo(path).completeBaseName();
}

} // namespace

// ----- spin boxes -------------------------------------------------------------------

SemitoneSpinBox::SemitoneSpinBox()
{
    setRange(MinSemitones, MaxSemitones);
    setDecimals(1);
    setSingleStep(SemitoneStep);
    setSuffix(QStringLiteral(" st"));
    setFocusPolicy(Qt::NoFocus);
    setAlignment(Qt::AlignCenter);
    setToolTip(QStringLiteral("Transpose all tracks, in steps of half a semitone (+ / − keys, 0 to reset)"));
}

QString SemitoneSpinBox::textFromValue(double value) const
{
    return value ? QStringLiteral("%1%2").arg(value > 0 ? QStringLiteral("+") : QString()).arg(value)
                 : QStringLiteral("0");
}

double SemitoneSpinBox::valueFromText(const QString &text) const
{
    return QString(text).remove(QStringLiteral("st")).trimmed().replace(QLatin1Char(','), QLatin1Char('.')).toDouble();
}

SpeedSpinBox::SpeedSpinBox()
{
    setRange(MinSpeed, MaxSpeed);
    setSingleStep(SpeedStep);
    setValue(100);
    setSuffix(QStringLiteral("%"));
    setFocusPolicy(Qt::NoFocus);
    setAlignment(Qt::AlignCenter);
    setToolTip(QStringLiteral("Speed of all tracks, keeping the pitch (. / , keys, Ctrl+0 to reset)"));
}

// ----- construction -----------------------------------------------------------------

MainWindow::MainWindow(std::unique_ptr<AudioEngine> engine, PromptsPtr prompts)
    : m_engine(engine ? std::move(engine) : std::make_unique<AudioEngine>()),
      m_prompts(prompts ? std::move(prompts) : std::make_shared<Prompts>())
{
    setWindowTitle(AppName);
    resize(1200, 700);
    setAcceptDrops(true);

    m_timeline = new Timeline(this);
    connect(m_timeline, &Timeline::seekRequested, this, &MainWindow::onSeek);
    connect(m_timeline, &Timeline::loopChanged, this, &MainWindow::onLoopChanged);
    connect(m_timeline, &Timeline::loopCommitted, this, &MainWindow::onLoopCommitted);

    m_transposeTimer = new QTimer(this);
    m_transposeTimer->setSingleShot(true);
    m_transposeTimer->setInterval(TransposeDebounceMs);
    connect(m_transposeTimer, &QTimer::timeout, this, &MainWindow::applyTranspose);

    buildActions();
    buildUi();

    m_refreshTimer = new QTimer(this);
    connect(m_refreshTimer, &QTimer::timeout, this, &MainWindow::refresh);
    m_refreshTimer->start(UiRefreshMs);
    updateActions();
    if (!m_engine->deviceError().isEmpty())
        QTimer::singleShot(0, this, [this] {
            m_prompts->warning(this, QStringLiteral("No audio output"),
                               m_engine->deviceError() + QStringLiteral("\n\nPlayback will be silent."));
        });
}

MainWindow::~MainWindow()
{
    if (m_job)
        delete m_job.data();
    if (m_beatJob)
        delete m_beatJob.data();
    m_refreshTimer->stop();
    m_engine->close();
}

void MainWindow::buildActions()
{
    auto action = [this](const QString &text, auto slot, const QKeySequence &key = {}, const QIcon &icon = {}) {
        auto *a = new QAction(icon, text, this);
        if (!key.isEmpty())
            a->setShortcut(key);
        connect(a, &QAction::triggered, this, slot);
        return a;
    };
    actOpen = action(QStringLiteral("&Open audio…"), [this] {
        const QString path = m_prompts->openFile(this, QStringLiteral("Open audio file"), QString(), AudioFilter);
        if (!path.isEmpty())
            openFile(path);
    }, QKeySequence::Open, theme::icon(QStringLiteral("open")));

    m_iconPlay = theme::icon(QStringLiteral("play"), theme::Accent.lighter(130));
    m_iconPause = theme::icon(QStringLiteral("pause"), theme::Accent.lighter(130));
    actPlay = action(QStringLiteral("Play"), &MainWindow::onPlayPause, QKeySequence(Qt::Key_Space), m_iconPlay);
    actPlay->setShortcutContext(Qt::ApplicationShortcut);
    actStop = action(QStringLiteral("Stop"), &MainWindow::onStop, QKeySequence(Qt::Key_Home),
                     theme::icon(QStringLiteral("stop")));
    actToStart = action(QStringLiteral("Go to &beginning"), &MainWindow::onToStart, QKeySequence(QStringLiteral("Ctrl+Home")),
                        theme::icon(QStringLiteral("start")));
    actToStart->setToolTip(QStringLiteral("Go to the beginning of the song (Ctrl+Home)"));

    actLoop = new QAction(theme::icon(QStringLiteral("loop"), theme::Loop), QStringLiteral("&Loop"), this);
    actLoop->setCheckable(true);
    actLoop->setShortcut(Qt::Key_L);
    actLoop->setToolTip(QStringLiteral("Toggle looping (L). Drag on the ruler to set the loop region."));
    connect(actLoop, &QAction::toggled, m_timeline, &Timeline::setLoopEnabled);

    actCountIn = new QAction(theme::icon(QStringLiteral("metronome")), QStringLiteral("&Count-in"), this);
    actCountIn->setCheckable(true);
    actCountIn->setChecked(m_settings.countIn());
    actCountIn->setShortcut(Qt::Key_C);
    actCountIn->setToolTip(QStringLiteral("Count-in (C): one bar of clicks before playback starts"));
    connect(actCountIn, &QAction::toggled, this, [this](bool on) { m_settings.setCountIn(on); });

    actTempoDouble = action(QStringLiteral("&Double tempo"), [this] { correctBeats(+1, 0, std::nullopt); },
                            QKeySequence(QStringLiteral("Ctrl+Shift+Up")));
    actTempoHalve = action(QStringLiteral("&Halve tempo"), [this] { correctBeats(-1, 0, std::nullopt); },
                           QKeySequence(QStringLiteral("Ctrl+Shift+Down")));
    actBarEarlier = action(QStringLiteral("Bar starts one beat &earlier"), [this] { correctBeats(0, -1, std::nullopt); },
                           QKeySequence(QStringLiteral("Ctrl+Shift+Left")));
    actBarLater = action(QStringLiteral("Bar starts one beat &later"), [this] { correctBeats(0, +1, std::nullopt); },
                         QKeySequence(QStringLiteral("Ctrl+Shift+Right")));
    actHalfBeat = new QAction(QStringLiteral("Clicks on the &off-beat (shift by half a beat)"), this);
    actHalfBeat->setCheckable(true);
    connect(actHalfBeat, &QAction::toggled, this, [this](bool on) { correctBeats(0, 0, on); });
    actBeatsReset = action(QStringLiteral("&Reset beat corrections"), &MainWindow::resetBeatCorrections);
    m_beatActions = {actTempoDouble, actTempoHalve, actBarEarlier, actBarLater, actHalfBeat, actBeatsReset};

    actLoopIn = action(QStringLiteral("Set loop &start at playhead"), &MainWindow::setLoopStartHere,
                       QKeySequence(Qt::Key_BracketLeft));
    actLoopOut = action(QStringLiteral("Set loop &end at playhead"), &MainWindow::setLoopEndHere,
                        QKeySequence(Qt::Key_BracketRight));
    actLoopClear = action(QStringLiteral("&Clear loop"), [this] { m_timeline->clearLoop(); },
                          QKeySequence(QStringLiteral("Shift+L")));

    actZoomReset = action(QStringLiteral("Show the &whole song (reset zoom)"), [this] { m_timeline->resetView(); },
                          QKeySequence(Qt::Key_Z));
    actZoomReset->setEnabled(false);
    connect(m_timeline, &Timeline::viewChanged, this, [this] { actZoomReset->setEnabled(m_timeline->zoomed()); });

    actTransposeUp = action(QStringLiteral("Transpose &up"), [this] { m_transposeSpin->stepUp(); });
    actTransposeUp->setShortcuts({QKeySequence(QStringLiteral("+")), QKeySequence(QStringLiteral("="))});
    actTransposeDown = action(QStringLiteral("Transpose &down"), [this] { m_transposeSpin->stepDown(); },
                              QKeySequence(QStringLiteral("-")));
    actTransposeReset = action(QStringLiteral("&Reset transpose"), [this] { m_transposeSpin->setValue(0); },
                               QKeySequence(QStringLiteral("0")));
    actSpeedUp = action(QStringLiteral("Speed u&p"), [this] { m_speedSpin->stepUp(); }, QKeySequence(QStringLiteral(".")));
    actSpeedDown = action(QStringLiteral("Slo&w down"), [this] { m_speedSpin->stepDown(); },
                          QKeySequence(QStringLiteral(",")));
    actSpeedReset = action(QStringLiteral("Reset spee&d"), [this] { m_speedSpin->setValue(100); },
                           QKeySequence(QStringLiteral("Ctrl+0")));

    actSeparate = action(QStringLiteral("&Separate into stems"), &MainWindow::startSeparation,
                         QKeySequence(QStringLiteral("Ctrl+E")), theme::icon(QStringLiteral("split")));
    actSeparate->setToolTip(QStringLiteral("Split the song into instrument/voice tracks with Demucs"));
    actResetMs = action(QStringLiteral("&Reset mute/solo"), &MainWindow::resetMuteSolo, QKeySequence(QStringLiteral("Ctrl+R")));
    actResetMs->setEnabled(false);

    actOpenProject = action(QStringLiteral("Open &project…"), [this] {
        const QString path = m_prompts->openFile(this, QStringLiteral("Open project"),
                                                 m_projectDir.value_or(QDir::homePath()),
                                                 QStringLiteral("Backing track project (project.json)"));
        if (!path.isEmpty())
            openProject(path);
    }, QKeySequence(QStringLiteral("Ctrl+Shift+O")));
    actSave = action(QStringLiteral("&Save project"), &MainWindow::saveProject, QKeySequence::Save,
                     theme::icon(QStringLiteral("save")));
    actSaveAs = action(QStringLiteral("Save project &as…"), &MainWindow::saveProjectAs,
                       QKeySequence(QStringLiteral("Ctrl+Shift+S")));
    actRender = action(QStringLiteral("&Render mix…"), [this] { renderToFile(false); },
                       QKeySequence(QStringLiteral("Ctrl+Shift+E")));
    actRender->setToolTip(QStringLiteral("Render the audible tracks (with transposition and speed) to one audio file"));
    actRenderLoop = action(QStringLiteral("Render &loop region…"), [this] { renderToFile(true); });
    actCheckModel = action(QStringLiteral("Check for separation model &updates…"), &MainWindow::checkModelUpdates);
    actCheckModel->setToolTip(QStringLiteral("Check Hugging Face for a newer version of the Demucs model"));
    actManageCache = action(QStringLiteral("&Manage cache…"), &MainWindow::manageCache);
    actManageCache->setToolTip(QStringLiteral("See and delete cached separations; see the installed model"));
    actQuit = action(QStringLiteral("&Quit"), [this] { close(); }, QKeySequence::Quit);
    actAbout = action(QStringLiteral("&About %1").arg(AppName), &MainWindow::showAbout);

    QMenu *file = menuBar()->addMenu(QStringLiteral("&File"));
    file->addActions({actOpen, actOpenProject});
    file->addSeparator();
    file->addActions({actSave, actSaveAs});
    file->addSeparator();
    file->addActions({actRender, actRenderLoop});
    file->addSeparator();
    file->addAction(actQuit);
    QMenu *tracks = menuBar()->addMenu(QStringLiteral("T&racks"));
    tracks->addActions({actSeparate, actResetMs});
    tracks->addSeparator();
    tracks->addActions({actCheckModel, actManageCache});
    QMenu *transport = menuBar()->addMenu(QStringLiteral("&Transport"));
    transport->addActions({actPlay, actStop, actToStart});
    transport->addSeparator();
    transport->addActions({actLoop, actLoopIn, actLoopOut, actLoopClear, actCountIn});
    transport->addSeparator();
    transport->addActions({actTransposeUp, actTransposeDown, actTransposeReset});
    transport->addSeparator();
    transport->addActions({actSpeedUp, actSpeedDown, actSpeedReset});
    QMenu *beats = menuBar()->addMenu(QStringLiteral("&Beats"));
    beats->addAction(actCountIn);
    beats->addSeparator();
    for (QAction *a : m_beatActions)
        beats->addAction(a);
    QMenu *view = menuBar()->addMenu(QStringLiteral("&View"));
    view->addAction(actZoomReset);
    QMenu *help = menuBar()->addMenu(QStringLiteral("&Help"));
    help->addAction(actAbout);
}

void MainWindow::showAbout()
{
    if (auto *open = findChild<AboutDialog *>()) {
        open->raise();
        open->activateWindow();
        return;
    }
    auto *dialog = new AboutDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->show();
}

void MainWindow::buildUi()
{
    QToolBar *tb = addToolBar(QStringLiteral("Transport"));
    tb->setMovable(false);
    tb->setIconSize(QSize(22, 22));
    tb->addActions({actOpen, actSave, actSeparate});
    tb->addSeparator();
    tb->addActions({actToStart, actPlay, actStop, actLoop, actCountIn});
    tb->addSeparator();
    m_timeLabel = new QLabel;
    m_timeLabel->setObjectName(QStringLiteral("timeDisplay"));
    m_timeLabel->setTextFormat(Qt::RichText);
    tb->addWidget(m_timeLabel);
    tb->addSeparator();
    m_transposeSpin = new SemitoneSpinBox;
    connect(m_transposeSpin, &QDoubleSpinBox::valueChanged, this, &MainWindow::onTransposeValueChanged);
    m_speedSpin = new SpeedSpinBox;
    connect(m_speedSpin, &QSpinBox::valueChanged, this, &MainWindow::onTransposeValueChanged);
    const std::tuple<QString, QAbstractSpinBox *, QAction *, QAction *> groups[] = {
        {QStringLiteral("TRANSPOSE"), m_transposeSpin, actTransposeDown, actTransposeUp},
        {QStringLiteral("SPEED"), m_speedSpin, actSpeedDown, actSpeedUp},
    };
    for (const auto &[title, spin, down, up] : groups) {
        auto *caption = new QLabel(title);
        caption->setObjectName(QStringLiteral("toolbarCaption"));
        tb->addWidget(caption);
        for (auto [act, text] : {std::pair{down, QStringLiteral("−")}, {up, QStringLiteral("+")}}) {
            if (act == up)
                tb->addWidget(spin);
            auto *button = new QToolButton;
            button->setText(text);
            button->setToolTip(act->text().remove(QLatin1Char('&')));
            button->setObjectName(QStringLiteral("stepButton"));
            button->setFocusPolicy(Qt::NoFocus);
            connect(button, &QToolButton::clicked, act, &QAction::trigger);
            tb->addWidget(button);
            m_stepButtons.push_back(button);
        }
        tb->addSeparator();
    }
    m_beatLabel = new QLabel;
    m_beatLabel->setObjectName(QStringLiteral("beatDisplay"));
    m_beatLabel->setToolTip(QStringLiteral("Bar.beat and tempo at the playhead (from the beat grid)"));
    tb->addWidget(m_beatLabel);
    m_loopLabel = new QLabel;
    m_loopLabel->setObjectName(QStringLiteral("loopDisplay"));
    tb->addWidget(m_loopLabel);

    auto *central = new QWidget;
    auto *outer = new QVBoxLayout(central);
    outer->setContentsMargins(10, 10, 10, 10);
    outer->setSpacing(6);
    auto *rulerRow = new QHBoxLayout;
    rulerRow->setContentsMargins(0, 0, 0, 0);
    rulerRow->setSpacing(0);
    rulerRow->addSpacing(HeaderOffset);
    auto *rulers = new QVBoxLayout;
    rulers->setContentsMargins(0, 0, 0, 0);
    rulers->setSpacing(2);
    m_ruler = new TimeRuler(m_timeline);
    m_barRuler = new BarRuler(m_timeline);
    for (QWidget *r : {static_cast<QWidget *>(m_ruler), static_cast<QWidget *>(m_barRuler)}) {
        r->hide(); // shown once something is loaded
        rulers->addWidget(r);
    }
    rulerRow->addLayout(rulers, 1);
    outer->addLayout(rulerRow);

    m_lanesLayout = new QVBoxLayout;
    m_lanesLayout->setContentsMargins(0, 0, 0, 0);
    m_lanesLayout->setSpacing(6);
    outer->addLayout(m_lanesLayout, 1);
    m_placeholder = new QLabel(QStringLiteral("Drop a song here\n\nor press Ctrl+O to open one"));
    m_placeholder->setObjectName(QStringLiteral("placeholder"));
    m_placeholder->setAlignment(Qt::AlignCenter);
    m_lanesLayout->addWidget(m_placeholder);
    setCentralWidget(central);
    updateTimeLabel();

    // separation progress, in the status bar while a job runs
    m_sepLabel = new QLabel;
    m_sepProgress = new QProgressBar;
    m_sepProgress->setFixedWidth(220);
    m_sepProgress->setTextVisible(true);
    m_sepCancel = new QToolButton;
    m_sepCancel->setText(QStringLiteral("Cancel"));
    connect(m_sepCancel, &QToolButton::clicked, this, &MainWindow::cancelSeparation);
    for (QWidget *w : {static_cast<QWidget *>(m_sepLabel), static_cast<QWidget *>(m_sepProgress),
                       static_cast<QWidget *>(m_sepCancel)}) {
        statusBar()->addPermanentWidget(w);
        w->hide();
    }
}

// ----- loading -------------------------------------------------------------------------

void MainWindow::openFile(const QString &path, bool separate)
{
    if (!confirmDiscard())
        return;
    cancelSeparation();
    AudioBuffer data;
    {
        WaitCursor wait;
        try {
            data = loadAudio(path);
        } catch (const AudioLoadError &e) {
            m_prompts->critical(this, QStringLiteral("Cannot open file"), e.message());
            return;
        }
        const int sr = data.sampleRate;
        setTracks({Track{completeStem(path), std::make_shared<AudioBuffer>(std::move(data))}}, sr);
    }
    m_sourcePath = QFileInfo(path).absoluteFilePath();
    m_sourceName = QFileInfo(path).fileName();
    m_separated = false;
    m_projectDir.reset();
    m_projectSavedGeneration.reset();
    m_projectExtra = {};
    setDirty(false);
    statusBar()->showMessage(QStringLiteral("Loaded %1 (%2 Hz, %3)")
                                 .arg(m_sourceName)
                                 .arg(m_engine->sampleRate())
                                 .arg(formatTime(m_engine->duration())),
                             5000);
    if (separate)
        startSeparation();
    updateActions();
}

// A new track set. keepTransport: same song (original -> stems), so keep
// position, play state, loop, transposition and speed.
void MainWindow::setTracks(std::vector<Track> tracks, int sampleRate, bool keepTransport)
{
    const double position = m_engine->position();
    const bool playing = m_engine->isPlaying();
    const auto loop = m_timeline->loop();
    const bool loopOn = m_timeline->loopEnabled();
    clearBeats();
    m_engine->load(std::move(tracks), sampleRate);
    rebuildLanes(); // resets the timeline, including the loop
    if (keepTransport) {
        if (loop)
            m_timeline->setLoop(loop->first, loop->second, loopOn);
        m_engine->seek(position);
        if (playing)
            m_engine->play();
    }
    resetTransposition(keepTransport);
    setDirty(true);
    refresh();
}

void MainWindow::openPath(const QString &path)
{
    if (isProject(path))
        openProject(path);
    else
        openFile(path);
}

// ----- projects ------------------------------------------------------------------------

void MainWindow::setDirty(bool dirty)
{
    m_dirty = dirty;
    updateTitle();
}

void MainWindow::updateTitle()
{
    const QString name = m_projectDir ? QFileInfo(*m_projectDir).fileName() : m_sourceName;
    const QString star = m_dirty && m_projectDir ? QStringLiteral("*") : QString();
    setWindowTitle(name.isEmpty() ? AppName : QStringLiteral("%1%2 — %3").arg(name, star, AppName));
}

// Before replacing what's open: offer to save a project with unsaved changes.
bool MainWindow::confirmDiscard()
{
    if (!m_projectDir || !m_dirty)
        return true;
    const auto answer = m_prompts->question(
        this, QStringLiteral("Unsaved changes"),
        QStringLiteral("Save changes to the project \"%1\"?").arg(QFileInfo(*m_projectDir).fileName()),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Save);
    if (answer == QMessageBox::Save)
        return saveProject();
    return answer == QMessageBox::Discard;
}

bool MainWindow::saveProject()
{
    if (!m_engine->isLoaded())
        return false;
    if (!m_projectDir)
        return saveProjectAs();
    return writeProject(*m_projectDir, m_projectSavedGeneration != m_trackGeneration);
}

bool MainWindow::saveProjectAs()
{
    if (!m_engine->isLoaded())
        return false;
    QString start = m_projectDir.value_or(QString());
    if (start.isEmpty())
        start = m_sourcePath.isEmpty() ? QDir::homePath()
                                       : QFileInfo(m_sourcePath).absoluteDir().filePath(completeStem(m_sourcePath));
    auto [path, selected] = m_prompts->saveFile(this, QStringLiteral("Save project as (a folder will be created)"), start,
                                                QStringLiteral("Project folder (*)"), QFileDialog::DontConfirmOverwrite);
    if (path.isEmpty())
        return false;
    QString target = QFileInfo(path).absoluteFilePath();
    if (QFileInfo(target).fileName() == ProjectFileName)
        target = QFileInfo(target).absolutePath();
    if (target != m_projectDir.value_or(QString()) && isProject(target)) {
        if (m_prompts->question(this, QStringLiteral("Replace project?"),
                                QStringLiteral("\"%1\" is already a project. Replace it?").arg(QFileInfo(target).fileName()))
            != QMessageBox::Yes)
            return false;
    }
    return writeProject(target, true);
}

bool MainWindow::writeProject(const QString &directory, bool tracks)
{
    ProjectSettings s;
    s.sampleRate = m_engine->sampleRate();
    for (const Track &t : m_engine->tracks())
        if (t.kind == Track::Kind::Audio)
            s.tracks.push_back({t.name, t.mute, t.solo, t.gain});
    s.sourceName = m_sourceName;
    if (!m_sourcePath.isEmpty())
        s.sourcePath = m_sourcePath;
    s.separated = m_separated;
    if (m_separated)
        s.model = DefaultModel;
    s.transpose = m_transposeSpin->value();
    s.speed = m_speedSpin->value();
    s.loop = m_timeline->loop();
    s.loopEnabled = m_timeline->loop() && m_timeline->loopEnabled();
    s.position = m_engine->position();
    if (m_beatsDetected) {
        QJsonObject beats = m_beatsDetected->toJson();
        beats.insert(QStringLiteral("corrections"), m_beatCorrections.toJson());
        s.beats = beats;
    }
    s.metronome = metronomeState();
    s.extra = m_projectExtra;

    std::vector<AudioPtr> datas;
    for (const NamedAudio &t : originals())
        datas.push_back(t.audio);
    try {
        WaitCursor wait;
        btg::saveProject(directory, s, tracks ? &datas : nullptr);
    } catch (const Error &e) {
        m_prompts->critical(this, QStringLiteral("Cannot save project"), e.message());
        return false;
    }
    m_projectDir = QFileInfo(directory).absoluteFilePath();
    m_projectSavedGeneration = m_trackGeneration;
    setDirty(false);
    statusBar()->showMessage(QStringLiteral("Saved project %1").arg(QDir::toNativeSeparators(directory)), 5000);
    return true;
}

bool MainWindow::openProject(const QString &path)
{
    if (!confirmDiscard())
        return false;
    cancelSeparation();
    LoadedProject p;
    {
        WaitCursor wait;
        try {
            p = loadProject(path);
        } catch (const ProjectError &e) {
            m_prompts->critical(this, QStringLiteral("Cannot open project"), e.message());
            return false;
        }
        std::vector<Track> tracks;
        for (std::size_t i = 0; i < p.datas.size(); ++i) {
            const TrackSettings &ts = p.settings.tracks[i];
            Track t{ts.name, std::make_shared<AudioBuffer>(std::move(p.datas[i]))};
            t.mute = ts.mute;
            t.solo = ts.solo;
            t.gain = float(ts.gain);
            tracks.push_back(std::move(t));
        }
        setTracks(std::move(tracks), p.settings.sampleRate);
        if (p.settings.loop)
            m_timeline->setLoop(p.settings.loop->first, p.settings.loop->second, p.settings.loopEnabled);
        m_engine->seek(p.settings.position);
        m_transposeSpin->setValue(p.settings.transpose);
        m_speedSpin->setValue(p.settings.speed);
        applyTranspose(); // no need to wait for the debounce
        m_metronomeSettings = p.settings.metronome;
        if (p.settings.beats && !p.settings.beats->value(QLatin1String("beats")).toArray().isEmpty()) {
            const BeatGrid grid = BeatGrid::fromJson(*p.settings.beats);
            if (!isStubGrid(grid)) // (the stub's grid, and its corrections, are redone)
                setBeats(grid, Corrections::fromJson(p.settings.beats->value(QLatin1String("corrections")).toObject()));
        }
    }
    m_separated = p.settings.separated;
    m_sourceName = p.settings.sourceName.isEmpty() ? QFileInfo(p.directory).fileName() : p.settings.sourceName;
    QString source = p.settings.sourcePath.value_or(QString());
    if (source.isEmpty() || !QFileInfo(source).isFile()) {
        // Not separated and the original moved: separate the saved track instead.
        const QStringList saved = QDir(QDir(p.directory).filePath(TracksDir))
                                      .entryList({QStringLiteral("*.flac")}, QDir::Files, QDir::Name);
        source = !saved.isEmpty() && !p.settings.separated
                     ? QDir(QDir(p.directory).filePath(TracksDir)).filePath(saved.first())
                     : QString();
    }
    m_sourcePath = source;
    m_projectDir = p.directory;
    m_projectSavedGeneration = m_trackGeneration;
    m_projectExtra = p.settings.extra;
    setDirty(false);
    if (!m_beatsDetected) // saved before it had beats
        detectMissingBeats({}, true);
    updateActions();
    refresh();
    statusBar()->showMessage(QStringLiteral("Opened project %1").arg(QDir::toNativeSeparators(p.directory)), 5000);
    return true;
}

// ----- render ----------------------------------------------------------------------------

std::optional<QString> MainWindow::renderToFile(bool loopOnly, const QString &givenPath)
{
    if (!m_engine->isLoaded())
        return std::nullopt;
    if (Version{m_semitones, m_speed} != targetVersion()) {
        m_prompts->information(this, QStringLiteral("Transposition in progress"),
                               QStringLiteral("Please wait until the transposition or speed change has finished, then "
                                              "render again."));
        return std::nullopt;
    }
    if (loopOnly && !m_timeline->loopValid())
        return std::nullopt;
    const auto tracks = tracksForRender();
    if (!tracks)
        return std::nullopt;
    const std::optional<Timeline::Loop> loop = loopOnly ? m_timeline->loop() : std::nullopt;
    QString path = givenPath;
    if (path.isEmpty()) {
        path = askRenderPath(loop);
        if (path.isEmpty())
            return std::nullopt;
    }
    // The tracks play at the current speed: convert the loop from song time.
    std::optional<double> a, b;
    if (loop) {
        a = loop->first * 100 / m_speed;
        b = loop->second * 100 / m_speed;
    }
    RenderResult result;
    try {
        WaitCursor wait;
        result = renderMix(*tracks, m_engine->sampleRate(), path, a, b);
    } catch (const Error &e) {
        m_prompts->critical(this, QStringLiteral("Render failed"), e.message());
        return std::nullopt;
    }
    m_lastRenderDir = QFileInfo(result.path).absolutePath();
    QString msg = QStringLiteral("Rendered %1 (%2) to %3")
                      .arg(formatTime(result.seconds), result.tracks.join(QStringLiteral(", ")),
                           QFileInfo(result.path).fileName());
    if (result.gainDb < 0)
        msg += QStringLiteral("; level lowered %1 dB to avoid clipping").arg(-result.gainDb, 0, 'f', 1);
    statusBar()->showMessage(msg, 10000);
    return result.path;
}

// The tracks as heard. Real-time playback has no rendered audio: the song's
// tracks are rendered now (same processing, offline). nullopt if cancelled.
std::optional<std::vector<Track>> MainWindow::tracksForRender()
{
    std::vector<Track> tracks = m_engine->tracks();
    if (m_semitones == 0 && m_speed == 100)
        return tracks;
    const Version version{m_semitones, m_speed};
    auto datas = m_transposeCache->get(version);
    if (!datas) {
        datas = renderOffline(version);
        if (!datas)
            return std::nullopt;
        m_transposeCache->put(version, *datas);
    }
    std::size_t k = 0;
    for (Track &t : tracks)
        if (t.kind == Track::Kind::Audio)
            t.audio = (*datas)[k++];
    return tracks;
}

std::optional<std::vector<AudioPtr>> MainWindow::renderOffline(Version version)
{
    TransposeJob job(m_transposeCache->originals(), version.first, version.second);
    QProgressDialog dialog(QStringLiteral("Rendering the transposition and speed change…"), QStringLiteral("Cancel"), 0,
                           1000, this);
    dialog.setWindowTitle(QStringLiteral("Render mix"));
    dialog.setWindowModality(Qt::WindowModal);
    dialog.setMinimumDuration(300);
    QEventLoop loop;
    bool ok = false;
    QString error;
    connect(&job, &TransposeJob::progress, &dialog, [&](double f) { dialog.setValue(int(f * 1000)); });
    connect(&job, &TransposeJob::finished, this, [&] { ok = true; });
    connect(&job, &TransposeJob::failed, this, [&](const QString &m) { error = m; });
    connect(&job, &TransposeJob::done, &loop, &QEventLoop::quit);
    connect(&dialog, &QProgressDialog::canceled, &job, [&] { job.cancel(); });
    job.start();
    loop.exec();
    dialog.close();
    if (!error.isEmpty())
        m_prompts->critical(this, QStringLiteral("Render failed"), error);
    if (!ok)
        return std::nullopt;
    return job.result();
}

QString MainWindow::askRenderPath(const std::optional<Timeline::Loop> &loop)
{
    QString stem = completeStem(m_sourceName);
    if (stem.isEmpty())
        stem = m_projectDir ? QFileInfo(*m_projectDir).fileName() : QStringLiteral("mix");
    QString name = stem + QStringLiteral(" - backing");
    if (m_semitones)
        name += QStringLiteral(" %1%2st").arg(m_semitones > 0 ? QStringLiteral("+") : QString()).arg(m_semitones);
    if (m_speed != 100)
        name += QStringLiteral(" %1%").arg(m_speed);
    if (loop)
        name += QStringLiteral(" %1-%2").arg(formatTime(loop->first, false).replace(QLatin1Char(':'), QLatin1Char('.')),
                                             formatTime(loop->second, false).replace(QLatin1Char(':'), QLatin1Char('.')));
    QString directory = m_lastRenderDir;
    if (directory.isEmpty())
        directory = m_sourcePath.isEmpty() ? QDir::homePath() : QFileInfo(m_sourcePath).absolutePath();
    auto [path, selected] = m_prompts->saveFile(this, loop ? QStringLiteral("Render loop region") : QStringLiteral("Render mix"),
                                                QDir(directory).filePath(name + QStringLiteral(".wav")), audioFileFilters());
    if (path.isEmpty())
        return {};
    if (!formatForPath(path)) {
        // Take the extension from the chosen filter, e.g. "MP3 (*.mp3)".
        const qsizetype star = selected.indexOf(QLatin1Char('*')), close = selected.indexOf(QLatin1Char(')'));
        path += star >= 0 && close > star ? selected.mid(star + 1, close - star - 1) : QStringLiteral(".wav");
    }
    return path;
}

// ----- model updates ------------------------------------------------------------------------
// Separation never goes online once the model is installed: this is the only
// way updates arrive.

void MainWindow::checkModelUpdates()
{
    if (m_modelTaskRunning)
        return;
    auto info = std::make_shared<ModelUpdateInfo>();
    startModelTask(QStringLiteral("Checking for separation model updates…"),
                   [info] { *info = checkForUpdate(DefaultModel); },
                   [this, info] { onModelChecked(*info); });
}

void MainWindow::startModelTask(const QString &message, std::function<void()> work, std::function<void()> onSuccess)
{
    m_modelTaskRunning = true;
    actCheckModel->setEnabled(false);
    statusBar()->showMessage(message);
    runInBackground(this, std::move(work), [this, onSuccess = std::move(onSuccess)](const QString &error) {
        m_modelTaskRunning = false;
        actCheckModel->setEnabled(true);
        statusBar()->clearMessage();
        if (!error.isEmpty())
            m_prompts->warning(this, QStringLiteral("Model update"), error);
        else
            onSuccess();
    });
}

void MainWindow::onModelChecked(const ModelUpdateInfo &info)
{
    if (!info.downloaded) {
        m_prompts->information(this, QStringLiteral("Model update"),
                               QStringLiteral("The separation model (%1) hasn't been downloaded yet.\nIt will be "
                                              "downloaded automatically the first time a song is separated.")
                                   .arg(info.repoId));
        return;
    }
    const QString local = info.localRevision.isEmpty() ? QStringLiteral("unknown") : info.localRevision.left(8);
    if (!info.updateAvailable()) {
        m_prompts->information(this, QStringLiteral("Model update"),
                               QStringLiteral("The separation model is up to date (revision %1).").arg(local));
        return;
    }
    const QString size = info.downloadBytes
                             ? QStringLiteral(" (about %1 MB)").arg(std::llround(info.downloadBytes / 1e6))
                             : QString();
    const auto answer = m_prompts->question(
        this, QStringLiteral("Model update"),
        QStringLiteral("A newer version of the separation model is available%1.\n\nInstalled: %2   Latest: %3\n"
                       "Changed files: %4\n\nDownload it now? Songs separated before keep their current tracks.")
            .arg(size, local, info.remoteRevision.left(8), info.changedFiles.join(QStringLiteral(", "))));
    if (answer != QMessageBox::Yes)
        return;
    auto revision = std::make_shared<QString>();
    startModelTask(QStringLiteral("Downloading separation model update…"),
                   [revision, model = info.model] { *revision = downloadModel(model); },
                   [this, revision] {
                       statusBar()->showMessage(
                           QStringLiteral("Separation model updated to revision %1").arg(revision->left(8)), 8000);
                       m_prompts->information(this, QStringLiteral("Model update"),
                                              QStringLiteral("The separation model was updated (revision %1).\nIt "
                                                             "will be used for songs separated from now on.")
                                                  .arg(revision->left(8)));
                   });
}

// ----- cache ------------------------------------------------------------------------------

void MainWindow::manageCache()
{
    QString current;
    if (m_separated && QFileInfo(m_sourcePath).isFile())
        current = cacheDirFor(m_sourcePath);
    CacheDialog dialog(this, m_settings, m_prompts, current, m_job != nullptr);
    dialog.exec();
    if (dialog.freed())
        statusBar()->showMessage(QStringLiteral("Freed %1 of cache").arg(cache::formatSize(dialog.freed())), 8000);
}

void MainWindow::enforceCacheLimit(const QString &keep)
{
    // The cache only grows when a song is separated: trim it then.
    const auto removed = cache::enforceLimit(m_settings.cacheLimit(), {keep});
    if (!removed.empty()) {
        qint64 size = 0;
        for (const auto &s : removed)
            size += s.size;
        statusBar()->showMessage(QStringLiteral("Cache limit: removed %1 song(s) not used recently (%2)")
                                     .arg(removed.size())
                                     .arg(cache::formatSize(size)),
                                 10000);
    }
}

// ----- transposition and speed -------------------------------------------------------------
// Both are processed together; "transposition" covers both.

const std::vector<NamedAudio> &MainWindow::originals() const
{
    static const std::vector<NamedAudio> none;
    return m_transposeCache ? m_transposeCache->originals() : none;
}

Version MainWindow::targetVersion() const
{
    return {m_transposeSpin->value(), m_speedSpin->value()};
}

void MainWindow::setControls(double semitones, int speed)
{
    const QSignalBlocker a(m_transposeSpin), b(m_speedSpin);
    m_transposeSpin->setValue(semitones);
    m_speedSpin->setValue(speed);
}

// A new track set at original pitch and tempo: start over, re-applying the
// current values if they should be kept.
void MainWindow::resetTransposition(bool keepValue)
{
    ++m_trackGeneration;
    std::vector<NamedAudio> audio;
    for (const Track &t : m_engine->tracks())
        if (t.kind == Track::Kind::Audio)
            audio.push_back({t.name, t.audio});
    m_transposeCache = std::make_unique<TranspositionCache>(std::move(audio));
    m_semitones = 0;
    m_speed = 100;
    if (!keepValue)
        setControls(0, 100);
    applyTranspose();
}

void MainWindow::onTransposeValueChanged()
{
    setDirty(true);
    m_transposeTimer->start(); // (re)start the debounce
}

void MainWindow::applyTranspose()
{
    m_transposeTimer->stop();
    const Version target = targetVersion();
    if (m_transposeCache && target != Version{m_semitones, m_speed})
        applyRealtime(target);
}

void MainWindow::applyOriginal()
{
    std::vector<AudioPtr> datas;
    for (const NamedAudio &t : originals())
        datas.push_back(t.audio);
    swapAudio(datas, 100);
    m_semitones = 0;
    m_speed = 100;
}

// Play `version` processed in real time (the original: no processing).
void MainWindow::applyRealtime(Version version)
{
    if (version == OriginalVersion) {
        applyOriginal();
        return;
    }
    const auto [semitones, speed] = version;
    const int sr = m_engine->sampleRate();
    const long long start = std::llround(m_engine->position() * sr * 100 / speed);
    auto session = std::make_shared<StreamSession>(originals(), sr, semitones, speed,
                                                   m_engine->framesAt(speed / 100.0), start);
    std::vector<AudioPtr> others = otherAudio(speed);
    const std::vector<Track> tracks = m_engine->tracks();
    for (std::size_t i = 0; i < tracks.size(); ++i)
        if (tracks[i].kind == Track::Kind::Audio)
            others[i] = nullptr; // from the session
    m_engine->setStream(std::move(session), speed / 100.0, others);
    m_semitones = semitones;
    m_speed = speed;
    m_streamErrorShown = false;
}

// Audio for the tracks that aren't processed: the metronome is regenerated for
// a new tempo rather than stretched.
std::vector<AudioPtr> MainWindow::otherAudio(int speed)
{
    std::vector<AudioPtr> out;
    for (const Track &t : m_engine->tracks()) {
        if (t.kind == Track::Kind::Metronome && speed != m_speed && m_beatGrid)
            out.push_back(metronomeAudioAt(speed));
        else
            out.push_back(t.audio);
    }
    return out;
}

void MainWindow::swapAudio(const std::vector<AudioPtr> &datas, std::optional<int> speed)
{
    const int sp = speed.value_or(m_speed);
    std::vector<AudioPtr> next = otherAudio(sp);
    const std::vector<Track> tracks = m_engine->tracks();
    std::size_t k = 0;
    for (std::size_t i = 0; i < tracks.size(); ++i)
        if (tracks[i].kind == Track::Kind::Audio)
            next[i] = datas[k++];
    m_engine->swapAudio(next, sp / 100.0);
}

// Real-time processing stopped: back to the original audio.
void MainWindow::onRealtimeFailed(const QString &message)
{
    setControls(0, 100);
    applyOriginal();
    m_prompts->warning(this, QStringLiteral("Transpose failed"), message);
}

// ----- separation ----------------------------------------------------------------------------

void MainWindow::startSeparation()
{
    if (m_sourcePath.isEmpty() || m_job || m_separated)
        return;
    QString stemDir;
    try {
        stemDir = cacheDirFor(m_sourcePath);
    } catch (const Error &e) {
        m_prompts->warning(this, QStringLiteral("Separation failed"), e.message());
        return;
    }
    if (isCached(stemDir)) {
        loadStemsFrom(stemDir);
        return;
    }
    m_job = new SeparationJob(m_sourcePath, stemDir, m_beatDetector, this);
    connect(m_job, &SeparationJob::progress, this, &MainWindow::onSeparationProgress);
    connect(m_job, &SeparationJob::finished, this, &MainWindow::onSeparationFinished);
    connect(m_job, &SeparationJob::failed, this, &MainWindow::onSeparationFailed);
    m_job->start();
    onSeparationProgress(-1, QStringLiteral("Starting separation…"));
    for (QWidget *w : {static_cast<QWidget *>(m_sepLabel), static_cast<QWidget *>(m_sepProgress),
                       static_cast<QWidget *>(m_sepCancel)})
        w->show();
    updateActions();
}

void MainWindow::cancelSeparation()
{
    if (m_job) {
        m_job->cancel();
        finishJob();
        statusBar()->showMessage(QStringLiteral("Separation cancelled"), 5000);
    }
}

void MainWindow::finishJob()
{
    if (m_job) {
        m_job->cancel(); // joins the (finished) thread
        m_job->deleteLater();
        m_job = nullptr;
    }
    for (QWidget *w : {static_cast<QWidget *>(m_sepLabel), static_cast<QWidget *>(m_sepProgress),
                       static_cast<QWidget *>(m_sepCancel)})
        w->hide();
    updateActions();
}

void MainWindow::onSeparationProgress(double fraction, const QString &message)
{
    if (sender() && sender() != m_job.data())
        return; // a cancelled job's last messages
    m_sepLabel->setText(message);
    if (fraction < 0) {
        m_sepProgress->setRange(0, 0); // busy indicator
    } else {
        m_sepProgress->setRange(0, 1000);
        m_sepProgress->setValue(int(fraction * 1000));
    }
}

void MainWindow::onSeparationFinished(const QString &stemDir)
{
    if (sender() && sender() != m_job.data())
        return;
    finishJob();
    loadStemsFrom(stemDir);
    enforceCacheLimit(stemDir);
}

void MainWindow::onSeparationFailed(const QString &message)
{
    if (sender() && sender() != m_job.data())
        return;
    finishJob();
    m_prompts->warning(this, QStringLiteral("Separation failed"),
                       QStringLiteral("Could not separate the tracks; the original audio is still loaded.\n\n%1").arg(message));
}

void MainWindow::loadStemsFrom(const QString &stemDir)
{
    std::size_t count = 0;
    {
        WaitCursor wait;
        try {
            LoadedStems loaded = loadStems(stemDir);
            std::vector<Track> tracks;
            for (Stem &s : loaded.stems)
                tracks.push_back({s.name, std::make_shared<AudioBuffer>(std::move(s.audio))});
            count = tracks.size();
            setTracks(std::move(tracks), loaded.sampleRate, true);
        } catch (const Error &e) {
            m_prompts->warning(this, QStringLiteral("Cannot load stems"),
                               QStringLiteral("%1: %2").arg(QDir::toNativeSeparators(stemDir), e.message()));
            return;
        }
    }
    m_separated = true;
    updateActions();
    statusBar()->showMessage(QStringLiteral("Separated into %1 tracks").arg(count), 5000);
    const QString beatsFile = QDir(stemDir).filePath(BeatsFileName);
    QString detector;
    const auto grid = readBeatsFile(beatsFile, &detector);
    if (grid && !isStubGrid(*grid, detector))
        setBeats(*grid, {});
    else // detection failed, the stems came from elsewhere, or the stub made them
        detectMissingBeats(beatsFile);
}

void MainWindow::rebuildLanes()
{
    for (TrackLane *lane : m_lanes) {
        // Detach now: deleteLater() alone only acts once the event loop runs.
        m_lanesLayout->removeWidget(lane);
        lane->hide();
        lane->deleteLater();
    }
    m_lanes.clear();
    m_placeholder->hide();
    m_ruler->show();
    m_barRuler->show();
    m_timeline->setDuration(m_engine->duration());
    m_timeline->setPosition(0.0);
    const std::vector<Track> tracks = m_engine->tracks();
    for (std::size_t i = 0; i < tracks.size(); ++i)
        m_lanes.push_back(makeLane(int(i), tracks[i]));
    syncLanes();
    updateReferencePeaks();
    updateTimeLabel();
}

TrackLane *MainWindow::makeLane(int i, const Track &track)
{
    auto *lane = new TrackLane(m_timeline, track.name, *track.audio, theme::trackColor(track.name, i));
    connect(lane, &TrackLane::gainChanged, this, [this, i](float gain) { onGain(i, gain); });
    connect(lane, &TrackLane::muteToggled, this, [this, i](bool mute) { onMute(i, mute); });
    connect(lane, &TrackLane::soloToggled, this, [this, i](bool solo, bool exclusive) { onSolo(i, solo, exclusive); });
    if (track.kind == Track::Kind::Audio) {
        m_lanesLayout->addWidget(lane, 1);
    } else { // the metronome sits at the top
        lane->setToolTip(QStringLiteral("Generated from the beat grid; corrections are in the Beats menu"));
        m_lanesLayout->insertWidget(0, lane, 1);
    }
    return lane;
}

// Song tracks share one vertical scale; the metronome has its own.
void MainWindow::updateReferencePeaks()
{
    const std::vector<Track> tracks = m_engine->tracks();
    float reference = 0;
    for (std::size_t i = 0; i < tracks.size() && i < m_lanes.size(); ++i)
        if (tracks[i].kind == Track::Kind::Audio)
            reference = std::max(reference, m_lanes[i]->waveform()->peak());
    for (std::size_t i = 0; i < tracks.size() && i < m_lanes.size(); ++i)
        m_lanes[i]->waveform()->setReferencePeak(tracks[i].kind == Track::Kind::Audio ? reference
                                                                                       : m_lanes[i]->waveform()->peak());
}

// ----- beats & metronome ------------------------------------------------------------------

void MainWindow::clearBeats()
{
    cancelBeats();
    m_beatsDetected.reset();
    m_beatCorrections = {};
    m_beatGrid.reset();
    m_beatNumbers.clear();
    m_timeline->setBeatGrid();
    m_metronomeSettings.reset();
    const QSignalBlocker block(actHalfBeat);
    actHalfBeat->setChecked(false);
}

// No beat grid yet: detect it in the background, storing it in `beatsFile`
// when given (the stem cache).
void MainWindow::detectMissingBeats(const QString &beatsFile, bool forProject)
{
    cancelBeats();
    std::vector<AudioPtr> audio;
    for (const Track &t : m_engine->tracks())
        if (t.kind == Track::Kind::Audio)
            audio.push_back(t.audio);
    if (audio.empty() || !m_beatDetector)
        return;
    BeatJob *job = new BeatJob(std::move(audio), beatsFile, m_beatDetector, this);
    m_beatJob = job;
    const int generation = m_trackGeneration;
    connect(job, &BeatJob::progress, this, [this, job](double fraction, const QString &message) {
        if (job != m_beatJob)
            return;
        statusBar()->showMessage(fraction < 0 ? message : QStringLiteral("%1 %2%").arg(message).arg(int(fraction * 100)));
    });
    connect(job, &BeatJob::finished, this, [this, job, generation, forProject] {
        if (job != m_beatJob)
            return;
        const BeatGrid grid = job->grid();
        cancelBeats();
        if (generation != m_trackGeneration)
            return;
        setBeats(grid, m_beatCorrections);
        if (forProject)
            setDirty(true); // the project gains its beats on the next save
        statusBar()->showMessage(
            QStringLiteral("Beats detected: about %1 BPM").arg(std::lround(grid.tempoAt(m_engine->position()))), 6000);
    });
    connect(job, &BeatJob::failed, this, [this, job](const QString &message) {
        if (job != m_beatJob)
            return;
        cancelBeats();
        statusBar()->showMessage(QStringLiteral("No metronome: %1").arg(message), 10000);
    });
    job->start();
    statusBar()->showMessage(QStringLiteral("Detecting beats…"));
}

void MainWindow::cancelBeats()
{
    if (m_beatJob) {
        m_beatJob->cancel(); // waits for the thread
        m_beatJob->deleteLater();
        m_beatJob = nullptr;
    }
}

std::optional<int> MainWindow::metronomeIndex() const
{
    const std::vector<Track> tracks = m_engine->tracks();
    for (std::size_t i = 0; i < tracks.size(); ++i)
        if (tracks[i].kind == Track::Kind::Metronome)
            return int(i);
    return std::nullopt;
}

std::optional<QJsonObject> MainWindow::metronomeState() const
{
    const auto idx = metronomeIndex();
    if (!idx)
        return m_metronomeSettings;
    const Track t = m_engine->tracks()[*idx];
    return QJsonObject{{QStringLiteral("mute"), t.mute}, {QStringLiteral("solo"), t.solo}, {QStringLiteral("gain"), t.gain}};
}

// Install a beat grid: (re)generate the metronome track and its lane.
void MainWindow::setBeats(const BeatGrid &detected, const Corrections &corrections)
{
    m_beatsDetected = detected;
    m_beatCorrections = corrections;
    {
        const QSignalBlocker block(actHalfBeat);
        actHalfBeat->setChecked(corrections.halfBeat);
    }
    m_beatGrid = effectiveGrid(detected, corrections);
    m_beatNumbers = m_beatGrid->beatNumbers();
    m_timeline->setBeatGrid(m_beatGrid->beats(), m_beatGrid->downbeats());
    AudioPtr audio = metronomeAudioAt(m_speed);

    if (const auto idx = metronomeIndex()) {
        m_engine->setTrackData(*idx, audio);
        TrackLane *old = m_lanes[*idx];
        m_lanesLayout->removeWidget(old);
        old->hide();
        old->deleteLater();
        m_lanes[*idx] = makeLane(*idx, m_engine->tracks()[*idx]);
    } else {
        const QJsonObject s = m_metronomeSettings.value_or(QJsonObject());
        // Muted by default for a newly opened song; projects keep their saved state.
        Track track{Metronome, audio};
        track.kind = Track::Kind::Metronome;
        track.mute = s.value(QLatin1String("mute")).toBool(true);
        track.solo = s.value(QLatin1String("solo")).toBool(false);
        track.gain = float(s.value(QLatin1String("gain")).toDouble(MetronomeDefaultGain));
        const int i = m_engine->addTrack(track);
        m_lanes.push_back(makeLane(i, track));
    }
    syncLanes();
    updateReferencePeaks();
    updateActions();
    updateBeatLabel();
}

// The beat grid in the time of audio played at `speed` %.
BeatGrid MainWindow::playbackGrid(int speed) const
{
    if (speed == 100)
        return *m_beatGrid;
    const double s = speed / 100.0;
    std::vector<double> beats, downs;
    for (double b : m_beatGrid->beats())
        beats.push_back(b / s);
    for (double d : m_beatGrid->downbeats())
        downs.push_back(d / s);
    return BeatGrid(beats, downs);
}

// Metronome clicks for the whole song played at `speed` %.
AudioPtr MainWindow::metronomeAudioAt(int speed) const
{
    const int sr = m_engine->sampleRate();
    const long long frames = processedLength(std::llround(m_engine->duration() * sr), speed);
    return std::make_shared<AudioBuffer>(metronomeAudio(playbackGrid(speed), std::size_t(frames), sr));
}

void MainWindow::correctBeats(int tempo, int barOffset, std::optional<bool> halfBeat)
{
    if (!m_beatsDetected)
        return;
    const Corrections c = m_beatCorrections;
    const Corrections next{std::clamp(c.tempo + tempo, -2, 2), halfBeat.value_or(c.halfBeat), c.barOffset + barOffset};
    if (next != c) {
        setBeats(*m_beatsDetected, next);
        setDirty(true);
        statusBar()->showMessage(QStringLiteral("Beats: %1 BPM").arg(m_beatGrid->tempoAt(m_engine->position()), 0, 'f', 0),
                                 4000);
    }
}

void MainWindow::resetBeatCorrections()
{
    if (m_beatsDetected && !m_beatCorrections.isIdentity()) {
        setBeats(*m_beatsDetected, {});
        setDirty(true);
    }
}

// ----- loop --------------------------------------------------------------------------------

void MainWindow::onLoopChanged()
{
    setDirty(true);
    const auto &loop = m_timeline->loop();
    if (loop)
        m_engine->setLoop(loop->first, loop->second, m_timeline->loopEnabled());
    else
        m_engine->setLoopEnabled(false);
    {
        const QSignalBlocker block(actLoop);
        actLoop->setChecked(m_timeline->loopEnabled());
    }
    updateActions();
    if (!loop)
        m_loopLabel->setText(QString());
    else
        m_loopLabel->setText(QStringLiteral("Loop %1 – %2%3")
                                 .arg(formatTime(loop->first), formatTime(loop->second),
                                      m_timeline->loopEnabled() ? QString() : QStringLiteral("  (off)")));
}

// A loop was just defined or switched on: bring the playhead into it.
void MainWindow::onLoopCommitted()
{
    m_engine->jumpIntoLoop();
    refresh();
}

void MainWindow::setLoopStartHere()
{
    const double pos = m_engine->position();
    const auto &loop = m_timeline->loop();
    const double end = loop && loop->second > pos ? loop->second : m_timeline->duration();
    m_timeline->setLoop(pos, end, true);
}

void MainWindow::setLoopEndHere()
{
    const double pos = m_engine->position();
    const auto &loop = m_timeline->loop();
    const double start = loop && loop->first < pos ? loop->first : 0.0;
    m_timeline->setLoop(start, pos, true);
}

// ----- mute / solo ----------------------------------------------------------------------------

void MainWindow::onMute(int index, bool mute)
{
    m_engine->setMute(index, mute);
    setDirty(true);
    syncLanes();
}

void MainWindow::onSolo(int index, bool solo, bool exclusive)
{
    m_engine->setSolo(index, solo, exclusive);
    setDirty(true);
    syncLanes();
}

void MainWindow::onGain(int index, float gain)
{
    m_engine->setGain(index, gain);
    setDirty(true);
}

void MainWindow::resetMuteSolo()
{
    m_engine->resetMuteSolo();
    setDirty(true);
    syncLanes();
}

// Make every lane's buttons and greying match the engine.
void MainWindow::syncLanes()
{
    const std::set<int> audible = m_engine->audibleIndices();
    const std::vector<Track> tracks = m_engine->tracks();
    bool any = false;
    for (std::size_t i = 0; i < tracks.size() && i < m_lanes.size(); ++i) {
        m_lanes[i]->setState(tracks[i].mute, tracks[i].solo, audible.count(int(i)) > 0, tracks[i].gain);
        any = any || tracks[i].mute || tracks[i].solo;
    }
    actResetMs->setEnabled(any);
}

// ----- drag & drop -----------------------------------------------------------------------------

void MainWindow::dragEnterEvent(QDragEnterEvent *event)
{
    if (event->mimeData()->hasUrls())
        event->acceptProposedAction();
}

void MainWindow::dropEvent(QDropEvent *event)
{
    for (const QUrl &url : event->mimeData()->urls())
        if (url.isLocalFile()) {
            openPath(url.toLocalFile());
            return;
        }
}

// ----- transport -------------------------------------------------------------------------------

void MainWindow::onPlayPause()
{
    if (m_engine->isPlaying() || !actCountIn->isChecked() || !m_beatGrid)
        m_engine->toggle();
    else
        playWithCountIn();
    refresh();
}

void MainWindow::playWithCountIn()
{
    const double s = m_speed / 100.0; // the clicks follow the playing tempo
    CountIn ci;
    try {
        ci = countIn(playbackGrid(m_speed), m_engine->startPosition() / s, m_engine->sampleRate());
    } catch (const BeatError &) {
        m_engine->play();
        return;
    }
    const auto idx = metronomeIndex();
    const float gain = idx ? m_engine->tracks()[*idx].gain : MetronomeDefaultGain;
    // The count-in plays even with the metronome track muted (that's the point).
    for (float &v : ci.audio.samples)
        v *= std::max(gain, 0.3f);
    m_engine->playWithCountIn(std::make_shared<AudioBuffer>(std::move(ci.audio)), ci.start * s);
}

void MainWindow::onStop()
{
    m_engine->stop();
    refresh();
}

// Playhead to 0 (keeps playing if playing; Play from there counts in).
void MainWindow::onToStart()
{
    m_engine->seek(0.0);
    refresh();
}

void MainWindow::onSeek(double seconds)
{
    m_engine->seek(seconds);
    refresh();
}

void MainWindow::refresh()
{
    if (const auto error = m_engine->streamError(); error && !m_streamErrorShown) {
        m_streamErrorShown = true;
        onRealtimeFailed(*error);
    }
    m_timeline->setPosition(m_engine->position());
    const bool playing = m_engine->isPlaying();
    actPlay->setIcon(playing ? m_iconPause : m_iconPlay);
    actPlay->setText(playing ? QStringLiteral("Pause") : QStringLiteral("Play"));
    updateTimeLabel();
}

void MainWindow::updateTimeLabel()
{
    const QString dim = QStringLiteral("<span style='color:%1; font-size:11pt; font-weight:400'>").arg(theme::TextDim.name());
    if (m_engine->countingIn())
        m_timeLabel->setText(QStringLiteral("<span style='color:%1'>−%2</span>%3 count-in</span>")
                                 .arg(theme::Loop.name())
                                 .arg(m_engine->countInRemaining(), 0, 'f', 1)
                                 .arg(dim));
    else
        m_timeLabel->setText(QStringLiteral("%1%2 / %3</span>")
                                 .arg(formatTime(m_engine->position()), dim, formatTime(m_engine->duration())));
    updateBeatLabel();
}

void MainWindow::updateBeatLabel()
{
    if (!m_beatGrid || m_beatGrid->size() < 2) {
        m_beatLabel->setText(QString());
        return;
    }
    const double pos = m_engine->position();
    const auto &beats = m_beatGrid->beats();
    const long i = long(std::upper_bound(beats.begin(), beats.end(), pos + 0.02) - beats.begin()) - 1;
    const double tempo = m_beatGrid->tempoAt(pos) * m_speed / 100; // as heard
    if (i < 0) {
        m_beatLabel->setText(QStringLiteral("Bar –  ·  %1 BPM").arg(tempo, 0, 'f', 0));
        return;
    }
    const auto &downs = m_beatGrid->downbeats();
    const long bar = long(std::upper_bound(downs.begin(), downs.end(), beats[i] + 1e-3) - downs.begin());
    m_beatLabel->setText(QStringLiteral("Bar %1.%2  ·  %3 BPM")
                             .arg(std::max(bar, 1L))
                             .arg(m_beatNumbers[i])
                             .arg(tempo, 0, 'f', 0));
}

void MainWindow::updateActions()
{
    const bool loaded = m_engine->isLoaded();
    for (QAction *a : {actPlay, actStop, actToStart, actLoopIn, actLoopOut})
        a->setEnabled(loaded);
    actLoop->setEnabled(m_timeline->loopValid());
    actLoopClear->setEnabled(m_timeline->loop().has_value());
    actSeparate->setEnabled(!m_sourcePath.isEmpty() && !m_job && !m_separated);
    for (QAction *a : {actTransposeUp, actTransposeDown, actTransposeReset, actSpeedUp, actSpeedDown, actSpeedReset,
                       actSave, actSaveAs, actRender})
        a->setEnabled(loaded);
    m_transposeSpin->setEnabled(loaded);
    m_speedSpin->setEnabled(loaded);
    for (QToolButton *b : m_stepButtons)
        b->setEnabled(loaded);
    actRenderLoop->setEnabled(loaded && m_timeline->loopValid());
    const bool hasBeats = m_beatsDetected.has_value();
    actCountIn->setEnabled(hasBeats);
    for (QAction *a : m_beatActions)
        a->setEnabled(hasBeats);
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (!confirmDiscard()) {
        event->ignore();
        return;
    }
    cancelSeparation();
    m_refreshTimer->stop();
    m_engine->pause();
    QMainWindow::closeEvent(event);
}

} // namespace btg
