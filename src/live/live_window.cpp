#include "live_window.h"

#include "fsutil.h"
#include "jobs.h"
#include "lv2_host.h"
#include "model_files.h"
#include "paths.h"
#include "separation.h"
#include "theme.h"
#include "track_lane.h"

#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPainter>
#include <QPointer>
#include <QPushButton>
#include <QScrollArea>
#include <QStatusBar>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <cmath>
#include <chrono>
#include <random>

namespace btg::live {

namespace {

constexpr int TickMs = 40;
constexpr int InputGainMaxDb = 30;
constexpr double AutoDelay = MinDelayS - 0.1; // the delay setting's lowest value

// The time this computer takes to separate a segment.
double measureSegment(SegmentSeparator &separator, const PipelineConfig &config, const CancelFlag *cancel)
{
    std::minstd_rand random(1);
    std::uniform_real_distribution<float> noise(-0.1f, 0.1f);
    std::vector<float> in(std::size_t(config.segmentFrames) * 2);
    for (float &v : in)
        v = noise(random);
    const int used = config.hop + config.crossfade;
    double best = 1e9;
    // The first is slower: the memory is new, and the processor may be idling.
    for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        separator.run(in.data(), config.segmentFrames - config.context - used, used, cancel);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

QLabel *caption(const QString &text)
{
    auto *l = new QLabel(text);
    l->setObjectName(QStringLiteral("toolbarCaption"));
    return l;
}

QToolButton *smallButton(const QString &text, const QString &tooltip)
{
    auto *b = new QToolButton;
    b->setText(text);
    b->setToolTip(tooltip);
    return b;
}

// A panel like the main app's track headers.
QFrame *panel(const QString &name, const QColor &edge)
{
    auto *f = new QFrame;
    f->setObjectName(name);
    f->setStyleSheet(QStringLiteral("QFrame#%1 { background: %2; border: 1px solid %3; border-left: 4px solid %4; "
                                    "border-radius: 8px; }")
                         .arg(name, theme::Panel.name(), theme::Border.name(), edge.name()));
    return f;
}

QString formatValue(const EffectParam &p, float v)
{
    for (const auto &[value, label] : p.choices)
        if (std::abs(value - v) < 1e-4f)
            return label;
    QString s = p.kind == EffectParam::Kind::Integer ? QString::number(std::lround(v)) : QString::number(v, 'g', 4);
    return p.unit.isEmpty() ? s : s + QLatin1Char(' ') + p.unit;
}

} // namespace

// ----- Meter ------------------------------------------------------------------------

Meter::Meter(const QColor &color, QWidget *parent) : QWidget(parent), m_color(color)
{
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
}

void Meter::setPeak(float peak)
{
    const double db = peak > 0 ? std::max(-60.0, 20 * std::log10(double(peak))) : -60.0;
    const double shown = std::max(db, m_db - 1.2); // 30 dB per second
    const int clipped = peak > 1.0f ? 25 : std::max(0, m_clipped - 1);
    if (shown != m_db || clipped != m_clipped) {
        m_db = std::max(-60.0, shown);
        m_clipped = clipped;
        update();
    }
}

void Meter::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.setPen(Qt::NoPen);
    p.setBrush(theme::LaneBg);
    p.drawRoundedRect(rect(), 3, 3);
    const double w = width() * std::clamp((m_db + 60) / 60, 0.0, 1.0);
    if (w >= 1) {
        p.setBrush(m_clipped ? QColor(0xff, 0x4d, 0x4d) : m_color);
        p.drawRoundedRect(QRectF(0, 0, w, height()), 3, 3);
    }
}

// ----- LiveWindow ---------------------------------------------------------------------

const QStringList &LiveWindow::stemNames()
{
    static const QStringList names{QStringLiteral("vocals"), QStringLiteral("guitar"), QStringLiteral("piano"),
                                   QStringLiteral("other"),  QStringLiteral("bass"),   QStringLiteral("drums")};
    return names;
}

LiveWindow::LiveWindow(const QString &settingsFile, QWidget *parent)
    : QMainWindow(parent),
      m_settingsFile(settingsFile.isEmpty() ? QDir(paths::configDir()).filePath(QStringLiteral("live.json")) : settingsFile)
{
    setWindowTitle(AppName);
    m_audio = std::make_unique<PwAudio>();
    m_host = std::make_unique<Lv2Host>();

    auto *content = new QWidget;
    auto *layout = new QVBoxLayout(content);
    layout->setSpacing(10);
    layout->addWidget(buildTop());
    layout->addWidget(buildSongs());
    layout->addWidget(buildInput());
    layout->addStretch();
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidget(content);
    setCentralWidget(scroll);
    resize(860, 820);

    loadSettings();
    connect(m_audio.get(), &PwAudio::devicesChanged, this, &LiveWindow::fillDevices);
    connect(m_audio.get(), &PwAudio::outputVolumeChanged, this, &LiveWindow::showOutputVolume);
    connect(m_audio.get(), &PwAudio::failed, this, [this](const QString &message) {
        stop();
        showError(message);
    });
    m_timer = new QTimer(this);
    connect(m_timer, &QTimer::timeout, this, &LiveWindow::tick);
    m_timer->start(TickMs);
    if (const QString e = m_audio->connectionError(); !e.isEmpty()) {
        m_startButton->setEnabled(false);
        statusBar()->showMessage(e);
    }
}

LiveWindow::~LiveWindow()
{
    if (m_loading)
        *m_loading = true;
    m_audio->disconnect(this);
    m_audio.reset(); // no audio callback from here on
    // The widgets' callbacks hold effects, which must go before the host.
    qDeleteAll(findChildren<QDialog *>(Qt::FindDirectChildrenOnly));
    delete takeCentralWidget();
}

QWidget *LiveWindow::buildTop()
{
    auto *w = new QWidget;
    auto *row = new QHBoxLayout(w);
    row->setContentsMargins(0, 0, 0, 0);
    m_startButton = new QPushButton(QStringLiteral("Start"));
    m_startButton->setDefault(true);
    m_startButton->setMinimumWidth(110);
    m_startButton->setToolTip(QStringLiteral("Route the computer's sound through the app"));
    connect(m_startButton, &QPushButton::clicked, this, [this] { isRunning() || m_loading ? stop() : start(); });
    row->addWidget(m_startButton);
    row->addWidget(caption(QStringLiteral("OUTPUT")));
    m_output = new QComboBox;
    m_output->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    connect(m_output, &QComboBox::currentIndexChanged, this, [this] {
        if (m_filling)
            return;
        if (isRunning())
            start(); // on the new device
        else
            m_audio->setOutput(m_output->currentData().toString());
    });
    row->addWidget(m_output, 1);
    m_outputMute = toggleButton(QStringLiteral("M"), theme::Mute, QStringLiteral("Mute the output device"));
    connect(m_outputMute, &QToolButton::toggled, this, [this](bool on) { m_audio->setOutputMuted(on); });
    row->addWidget(m_outputMute);
    m_outputVolume = new QSlider(Qt::Horizontal);
    m_outputVolume->setRange(0, 100);
    m_outputVolume->setMinimumWidth(150);
    m_outputVolume->setToolTip(QStringLiteral("The output device's volume: everything you hear, songs and input. The "
                                              "volume keys set it too while the app runs."));
    connect(m_outputVolume, &QSlider::valueChanged, this, [this](int percent) {
        m_audio->setOutputVolume(float(percent) / 100);
        m_outputPercent->setText(QStringLiteral("%1 %").arg(percent));
    });
    row->addWidget(m_outputVolume);
    m_outputPercent = new QLabel;
    m_outputPercent->setMinimumWidth(46);
    row->addWidget(m_outputPercent);
    return w;
}

QWidget *LiveWindow::buildSongs()
{
    auto *f = panel(QStringLiteral("songs"), theme::Accent);
    auto *grid = new QGridLayout(f);
    grid->setHorizontalSpacing(10);
    grid->setVerticalSpacing(8);

    auto *head = new QHBoxLayout;
    auto *title = new QLabel(QStringLiteral("What's playing"));
    title->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 12pt;"));
    head->addWidget(title);
    head->addSpacing(10);
    m_songInfo = new QLabel;
    m_songInfo->setStyleSheet(QStringLiteral("color: %1;").arg(theme::TextDim.name()));
    head->addWidget(m_songInfo, 1);
    head->addWidget(caption(QStringLiteral("TRANSPOSE")));
    auto *down = smallButton(QStringLiteral("−"), QStringLiteral("Half a semitone down"));
    auto *up = smallButton(QStringLiteral("+"), QStringLiteral("Half a semitone up"));
    for (QToolButton *b : {down, up})
        b->setObjectName(QStringLiteral("stepButton"));
    m_semitones = new QDoubleSpinBox;
    m_semitones->setRange(MinSemitones, MaxSemitones);
    m_semitones->setDecimals(1);
    m_semitones->setSingleStep(SemitoneStep);
    m_semitones->setSuffix(QStringLiteral(" st"));
    m_semitones->setAlignment(Qt::AlignCenter);
    connect(down, &QToolButton::clicked, m_semitones, &QDoubleSpinBox::stepDown);
    connect(up, &QToolButton::clicked, m_semitones, &QDoubleSpinBox::stepUp);
    connect(m_semitones, &QDoubleSpinBox::valueChanged, this, [this](double v) {
        if (m_songs)
            m_songs->setSemitones(v);
    });
    head->addWidget(down);
    head->addWidget(m_semitones);
    head->addWidget(up);
    head->addWidget(caption(QStringLiteral("DELAY")));
    m_delay = new QDoubleSpinBox;
    m_delay->setRange(AutoDelay, MaxDelayS);
    m_delay->setSpecialValueText(QStringLiteral("auto"));
    m_delay->setSingleStep(0.1);
    m_delay->setDecimals(1);
    m_delay->setSuffix(QStringLiteral(" s"));
    m_delay->setValue(AutoDelay);
    m_delay->setKeyboardTracking(false);
    m_delay->setToolTip(QStringLiteral("How long after a player the separated sound comes out (auto: as short as "
                                       "this computer can, measured at the start). Too short for this "
                                       "computer: the sound is interrupted, and the delay grows by itself."));
    connect(m_delay, &QDoubleSpinBox::valueChanged, this, [this] {
        if (m_songs)
            m_songs->setDelay(chosenDelay());
    });
    head->addWidget(m_delay);
    auto *resync = smallButton(QStringLiteral("Resync"), QStringLiteral("Return to the chosen delay"));
    connect(resync, &QToolButton::clicked, this, [this] {
        if (m_songs)
            m_songs->setDelay(chosenDelay());
    });
    head->addWidget(resync);
    grid->addLayout(head, 0, 0, 1, 6);

    for (int i = 0; i < stemNames().size(); ++i) {
        const QString name = stemNames()[i];
        const QColor color = theme::trackColor(name, i);
        Lane lane;
        lane.title = new QLabel(name.left(1).toUpper() + name.mid(1));
        lane.title->setStyleSheet(QStringLiteral("font-weight: 700; color: %1;").arg(color.name()));
        lane.title->setMinimumWidth(70);
        lane.mute = toggleButton(QStringLiteral("M"), theme::Mute, QStringLiteral("Mute"));
        lane.solo = toggleButton(QStringLiteral("S"), theme::Solo,
                                 QStringLiteral("Solo (Ctrl+click: solo only this track)"));
        lane.volume = new VolumeSlider(color);
        lane.gain = new QLabel(formatDb(0));
        lane.gain->setMinimumWidth(54);
        lane.meter = new Meter(color);
        connect(lane.mute, &QToolButton::toggled, this, &LiveWindow::applyStems);
        connect(lane.solo, &QToolButton::toggled, this, [this, i](bool on) {
            if (on && QApplication::keyboardModifiers() & Qt::ControlModifier)
                for (int k = 0; k < int(m_lanes.size()); ++k)
                    if (k != i) {
                        const QSignalBlocker block(m_lanes[k].solo);
                        m_lanes[k].solo->setChecked(false);
                    }
            applyStems();
        });
        connect(lane.volume, &QSlider::valueChanged, this, [this, label = lane.gain](int db) {
            label->setText(formatDb(db));
            applyStems();
        });
        const int r = i + 1;
        grid->addWidget(lane.title, r, 0);
        grid->addWidget(lane.mute, r, 1);
        grid->addWidget(lane.solo, r, 2);
        grid->addWidget(lane.volume, r, 3);
        grid->addWidget(lane.gain, r, 4);
        grid->addWidget(lane.meter, r, 5);
        m_lanes.push_back(lane);
    }
    const int r = int(m_lanes.size()) + 1;
    grid->addWidget(new QLabel(QStringLiteral("All")), r, 0);
    m_master = new VolumeSlider(theme::Accent);
    auto *label = new QLabel(formatDb(0));
    connect(m_master, &QSlider::valueChanged, this, [this, label](int db) {
        label->setText(formatDb(db));
        applyStems();
    });
    grid->addWidget(m_master, r, 3);
    grid->addWidget(label, r, 4);
    grid->setColumnStretch(3, 2);
    grid->setColumnStretch(5, 3);
    return f;
}

QWidget *LiveWindow::buildInput()
{
    auto *f = panel(QStringLiteral("input"), theme::Solo);
    auto *layout = new QVBoxLayout(f);
    layout->setSpacing(8);

    auto *head = new QHBoxLayout;
    auto *title = new QLabel(QStringLiteral("Your input"));
    title->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 12pt;"));
    head->addWidget(title);
    m_input = new QComboBox;
    m_input->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    connect(m_input, &QComboBox::currentIndexChanged, this, [this] {
        if (m_filling)
            return;
        fillChannels();
        applyInput();
    });
    head->addWidget(m_input, 1);
    m_channel = new QComboBox;
    m_channel->setToolTip(QStringLiteral("The device's channel to use"));
    connect(m_channel, &QComboBox::currentIndexChanged, this, [this] {
        if (!m_filling)
            applyInput();
    });
    head->addWidget(m_channel);
    head->addWidget(caption(QStringLiteral("BLOCK")));
    m_block = new QComboBox;
    m_block->setToolTip(QStringLiteral("Smaller blocks: less latency, more risk of clicks. Applies to the whole "
                                       "computer while the app runs."));
    m_block->addItem(QStringLiteral("System"), 0);
    for (int n : {32, 64, 128, 256, 512})
        m_block->addItem(QString::number(n), n);
    connect(m_block, &QComboBox::currentIndexChanged, this,
            [this] { m_audio->setBlockFrames(m_block->currentData().toInt()); });
    head->addWidget(m_block);
    layout->addLayout(head);

    auto *grid = new QGridLayout;
    grid->setHorizontalSpacing(10);
    auto slider = [&](int row, const QString &name, int maxDb, Meter *&meter, std::function<void()> changed) {
        auto *s = new VolumeSlider(theme::Solo);
        s->setMaximum(maxDb);
        auto *value = new QLabel(formatDb(0));
        value->setMinimumWidth(54);
        meter = new Meter(theme::Solo);
        connect(s, &QSlider::valueChanged, this, [value, changed = std::move(changed)](int db) {
            value->setText(formatDb(db));
            changed();
        });
        grid->addWidget(new QLabel(name), row, 0);
        grid->addWidget(s, row, 2);
        grid->addWidget(value, row, 3);
        grid->addWidget(meter, row, 4);
        return s;
    };
    m_inputGain = slider(0, QStringLiteral("Gain"), InputGainMaxDb, m_inputMeter,
                         [this] { m_audio->setInputGain(dbToGain(m_inputGain->value())); });
    m_inputMute = toggleButton(QStringLiteral("M"), theme::Mute, QStringLiteral("Mute"));
    auto level = [this] {
        m_audio->setInputLevel(m_inputMute->isChecked() ? 0.0f : dbToGain(m_inputLevel->value()));
    };
    m_inputLevel = slider(1, QStringLiteral("Level"), GainMaxDb, m_outputMeter, level);
    connect(m_inputMute, &QToolButton::toggled, this, level);
    grid->addWidget(m_inputMute, 1, 1);
    grid->setColumnStretch(2, 2);
    grid->setColumnStretch(4, 3);
    layout->addLayout(grid);

    m_chainLayout = new QVBoxLayout;
    m_chainLayout->setSpacing(4);
    layout->addLayout(m_chainLayout);
    auto *bottom = new QHBoxLayout;
    auto *add = new QPushButton(QStringLiteral("Add effect…"));
    connect(add, &QPushButton::clicked, this, &LiveWindow::chooseEffect);
    bottom->addWidget(add);
    m_inputInfo = new QLabel;
    m_inputInfo->setStyleSheet(QStringLiteral("color: %1;").arg(theme::TextDim.name()));
    m_inputInfo->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    bottom->addWidget(m_inputInfo, 1);
    layout->addLayout(bottom);
    return f;
}

// ----- devices -----

void LiveWindow::fillDevices()
{
    m_filling = true;
    auto fill = [](QComboBox *box, const std::vector<AudioDevice> &devices, const QString &wanted,
                   const QString &none) {
        box->clear();
        if (!none.isEmpty())
            box->addItem(none, QString());
        for (const AudioDevice &d : devices)
            box->addItem(d.description, d.name);
        int at = box->findData(wanted);
        if (at < 0 && !wanted.isEmpty()) { // unplugged: it is used again when it is back
            box->addItem(wanted + QStringLiteral(" (not connected)"), wanted);
            at = box->count() - 1;
        }
        box->setCurrentIndex(std::max(at, 0));
    };
    const QString output = m_output->count() ? m_output->currentData().toString()
                                             : m_saved.value(QLatin1String("output")).toString();
    const QString input = m_input->count() ? m_input->currentData().toString()
                                           : m_saved.value(QLatin1String("input")).toString();
    fill(m_output, m_audio->outputs(), output.isEmpty() ? m_audio->defaultOutput() : output, {});
    fill(m_input, m_audio->inputs(), input, QStringLiteral("None"));
    m_filling = false;
    m_audio->setOutput(m_output->currentData().toString());
    showOutputVolume();
    fillChannels();
}

void LiveWindow::showOutputVolume()
{
    const float volume = m_audio->outputVolume();
    for (QWidget *w : std::initializer_list<QWidget *>{m_outputMute, m_outputVolume})
        w->setEnabled(volume >= 0);
    const QSignalBlocker blockMute(m_outputMute), blockVolume(m_outputVolume);
    m_outputMute->setChecked(m_audio->outputMuted());
    if (m_outputVolume->isSliderDown())
        return;
    const int percent = int(std::lround(std::max(volume, 0.0f) * 100)); // may be over 100
    m_outputVolume->setValue(percent);
    m_outputPercent->setText(volume < 0 ? QString() : QStringLiteral("%1 %").arg(percent));
}

void LiveWindow::fillChannels()
{
    m_filling = true;
    const QVariant wanted = m_channel->count() ? m_channel->currentData()
                                               : QVariant(m_saved.value(QLatin1String("channel")).toInt(-1));
    m_channel->clear();
    for (const AudioDevice &d : m_audio->inputs())
        if (d.name == m_input->currentData().toString()) {
            if (d.channels.size() >= 2)
                m_channel->addItem(QStringLiteral("Stereo"), -1);
            for (int i = 0; i < d.channels.size(); ++i)
                m_channel->addItem(d.channels.size() == 1 ? QStringLiteral("Mono") : d.channels[i], i);
        }
    m_channel->setCurrentIndex(std::max(0, m_channel->findData(wanted)));
    m_channel->setEnabled(m_channel->count() > 1);
    m_filling = false;
}

void LiveWindow::applyInput()
{
    m_audio->setInput(m_input->currentData().toString(), m_channel->count() ? m_channel->currentData().toInt() : -1);
}

// ----- songs -----

void LiveWindow::applyStems()
{
    updateLanes();
    if (!m_songs)
        return;
    for (int i = 0; i < int(m_lanes.size()); ++i) {
        const int stem = int(m_songs->stems().indexOf(stemNames()[i]));
        if (stem < 0)
            continue;
        m_songs->setMute(stem, m_lanes[i].mute->isChecked());
        m_songs->setSolo(stem, m_lanes[i].solo->isChecked());
        m_songs->setGain(stem, dbToGain(m_lanes[i].volume->value()));
    }
    m_songs->setMasterGain(dbToGain(m_master->value()));
}

void LiveWindow::updateLanes()
{
    const bool anySolo = std::any_of(m_lanes.begin(), m_lanes.end(), [](const Lane &l) { return l.solo->isChecked(); });
    for (int i = 0; i < int(m_lanes.size()); ++i) {
        const Lane &l = m_lanes[i];
        const bool audible = anySolo ? l.solo->isChecked() : !l.mute->isChecked();
        l.title->setStyleSheet(QStringLiteral("font-weight: 700; color: %1;")
                                   .arg((audible ? theme::trackColor(stemNames()[i], i) : theme::Inactive).name()));
    }
}

bool LiveWindow::isRunning() const { return m_audio->running(); }

void LiveWindow::setBusy(const QString &message)
{
    m_startButton->setText(!message.isEmpty() ? QStringLiteral("Cancel")
                           : isRunning()      ? QStringLiteral("Stop")
                                              : QStringLiteral("Start"));
    if (message.isEmpty())
        statusBar()->clearMessage();
    else
        statusBar()->showMessage(message);
}

void LiveWindow::showError(const QString &message)
{
    QMessageBox::warning(this, AppName, message);
}

void LiveWindow::start()
{
    if (m_loading)
        return;
    if (m_songs) { // running: only the output changes
        ready(m_songs);
        return;
    }
    // The model and the buffers take a moment.
    struct Result
    {
        std::shared_ptr<SongPipeline> songs;
    };
    auto result = std::make_shared<Result>();
    auto cancel = std::make_shared<CancelFlag>(false);
    m_loading = cancel;
    setBusy(QStringLiteral("Loading the separation model…"));
    PipelineConfig config;
    QPointer<LiveWindow> self(this);
    auto work = [result, cancel, config, self]() mutable {
        const QString dir = ensureModel(
            DefaultModel,
            [self](std::optional<double> f, const QString &message) {
                const QString text = f ? QStringLiteral("%1 %2 %").arg(message).arg(int(*f * 100)) : message;
                QMetaObject::invokeMethod(
                    qApp,
                    [self, text] {
                        if (self && self->m_loading)
                            self->setBusy(text);
                    },
                    Qt::QueuedConnection);
            },
            cancel.get());
        auto model = std::make_shared<const SeparationModel>(dir);
        checkCancel(cancel.get());
        auto separator =
            std::make_shared<SegmentSeparator>(model, SegmentSeparator::defaultThreads(), lowerPriority);
        config.stems = model->sources();
        config.segmentFrames = SegmentSeparator::segmentFrames();
        tune(config, measureSegment(*separator, config, cancel.get()));
        result->songs = std::make_shared<SongPipeline>(
            config, [separator](int, const float *in, int first, int n, const CancelFlag *stop) {
                return separator->run(in, first, n, stop);
            });
    };
    runInBackground(this, work, [this, result, cancel](const QString &error) {
        if (*cancel)
            return; // stopped meanwhile; possibly started again
        m_loading.reset();
        setBusy({});
        if (!error.isEmpty())
            showError(error);
        else
            ready(result->songs);
    });
}

double LiveWindow::chosenDelay() const
{
    return m_delay->value() < MinDelayS ? m_songs->configuredDelay() : m_delay->value();
}

void LiveWindow::ready(std::shared_ptr<SongPipeline> songs)
{
    m_songs = std::move(songs);
    m_errorShown = false;
    applyStems();
    m_songs->setSemitones(m_semitones->value());
    m_songs->setDelay(chosenDelay());
    applyInput();
    try {
        m_audio->start(m_output->currentData().toString(), m_songs, m_chain);
    } catch (const Error &e) {
        m_songs.reset();
        setBusy({});
        showError(e.message());
        return;
    }
    setBusy({});
}

void LiveWindow::stop()
{
    if (m_loading) {
        *m_loading = true;
        m_loading.reset();
    }
    m_audio->stop();
    m_songs.reset();
    setBusy({});
}

// ----- effects -----

void LiveWindow::addEffect(const QString &uri, const QString &state, bool bypass)
{
    const int block = m_audio->blockFrames() > 0 ? m_audio->blockFrames() : 128;
    EffectPtr effect = m_host->load(uri, m_audio->graphRate(), block);
    if (!state.isEmpty())
        effect->restoreState(state);
    effect->bypass = bypass;
    m_effects.push_back(std::move(effect));
    updateChain();
}

void LiveWindow::removeEffect(int index)
{
    m_effects.at(std::size_t(index))->hideWindow();
    m_effects.erase(m_effects.begin() + index);
    updateChain();
}

void LiveWindow::moveEffect(int index, int by)
{
    const int to = index + by;
    if (to < 0 || to >= effectCount())
        return;
    std::swap(m_effects[index], m_effects[to]);
    updateChain();
}

void LiveWindow::updateChain()
{
    m_chain->set(m_effects);
    while (QLayoutItem *item = m_chainLayout->takeAt(0)) {
        item->widget()->hide();
        item->widget()->deleteLater(); // possibly called from one of its buttons
        delete item;
    }
    for (int i = 0; i < effectCount(); ++i) {
        const EffectPtr effect = m_effects[i];
        auto *w = new QFrame;
        w->setObjectName(QStringLiteral("effect"));
        w->setStyleSheet(QStringLiteral("QFrame#effect { background: %1; border: 1px solid %2; border-radius: 6px; }")
                             .arg(theme::Raised.name(), theme::Border.name()));
        auto *row = new QHBoxLayout(w);
        row->setContentsMargins(8, 3, 4, 3);
        auto *on = new QCheckBox(effect->info().name);
        on->setChecked(!effect->bypass);
        on->setToolTip(QStringLiteral("Off: the signal skips this effect"));
        connect(on, &QCheckBox::toggled, this, [effect](bool checked) { effect->bypass = !checked; });
        row->addWidget(on, 1);
        auto button = [&](const QString &text, const QString &tooltip, std::function<void()> f) {
            QToolButton *b = smallButton(text, tooltip);
            connect(b, &QToolButton::clicked, this, std::move(f));
            row->addWidget(b);
            return b;
        };
        if (effect->hasWindow())
            button(QStringLiteral("Window"), QStringLiteral("The plugin's own window"), [this, effect] {
                try {
                    effect->windowVisible() ? effect->hideWindow() : effect->showWindow();
                } catch (const Error &e) {
                    showError(e.message());
                }
            });
        button(QStringLiteral("Controls"), QStringLiteral("All the plugin's controls"),
               [this, effect] { editEffect(effect); });
        button(QStringLiteral("↑"), QStringLiteral("Earlier"), [this, i] { moveEffect(i, -1); })->setEnabled(i > 0);
        button(QStringLiteral("↓"), QStringLiteral("Later"), [this, i] { moveEffect(i, 1); })
            ->setEnabled(i + 1 < effectCount());
        button(QStringLiteral("✕"), QStringLiteral("Remove"), [this, i] { removeEffect(i); });
        m_chainLayout->addWidget(w);
    }
}

void LiveWindow::chooseEffect()
{
    QDialog dialog(this);
    dialog.setWindowTitle(QStringLiteral("Add effect"));
    dialog.resize(560, 560);
    auto *layout = new QVBoxLayout(&dialog);
    auto *search = new QLineEdit;
    search->setPlaceholderText(QStringLiteral("Search: name, maker or kind"));
    search->setClearButtonEnabled(true);
    layout->addWidget(search);
    auto *list = new QListWidget;
    for (const EffectInfo &e : m_host->effects()) {
        QStringList details;
        for (const QString &s : {e.category, e.maker})
            if (!s.isEmpty())
                details << s;
        details << QStringLiteral("%1 in, %2 out").arg(e.inputs).arg(e.outputs);
        auto *item = new QListWidgetItem(e.name + QStringLiteral("   (") + details.join(QStringLiteral(", "))
                                         + QLatin1Char(')'));
        item->setData(Qt::UserRole, e.id);
        item->setToolTip(e.id);
        list->addItem(item);
    }
    layout->addWidget(list, 1);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    buttons->button(QDialogButtonBox::Ok)->setText(QStringLiteral("Add"));
    layout->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    connect(list, &QListWidget::itemDoubleClicked, &dialog, &QDialog::accept);
    connect(search, &QLineEdit::textChanged, list, [list](const QString &text) {
        const QStringList words = text.split(QLatin1Char(' '), Qt::SkipEmptyParts);
        QListWidgetItem *first = nullptr;
        for (int i = 0; i < list->count(); ++i) {
            QListWidgetItem *item = list->item(i);
            // The URI too: guitarix's plugins are often called just "Gx…".
            const QString in = item->text() + QLatin1Char(' ') + item->toolTip();
            const bool match = std::all_of(words.begin(), words.end(), [&](const QString &w) {
                return in.contains(w, Qt::CaseInsensitive);
            });
            item->setHidden(!match);
            if (match && !first)
                first = item;
        }
        list->setCurrentItem(first);
    });
    search->setFocus();
    if (dialog.exec() != QDialog::Accepted || !list->currentItem() || list->currentItem()->isHidden())
        return;
    try {
        addEffect(list->currentItem()->data(Qt::UserRole).toString());
    } catch (const Error &e) {
        showError(e.message());
    }
}

// Every parameter of a plugin, for those without a window (or for precise values).
void LiveWindow::editEffect(const EffectPtr &effect)
{
    auto *dialog = new QDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowTitle(effect->info().name);
    dialog->resize(480, 520);
    auto *outer = new QVBoxLayout(dialog);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto *page = new QWidget;
    auto *form = new QFormLayout(page);
    scroll->setWidget(page);
    outer->addWidget(scroll);

    // Values may also change in the plugin's window: refresh what is shown.
    auto *timer = new QTimer(dialog);
    for (const EffectParam &p : effect->params()) {
        const int index = p.index;
        switch (p.kind) {
        case EffectParam::Kind::File: {
            auto *button = new QPushButton;
            auto show = [button, effect, id = p.fileId] {
                const QString path = effect->file(id);
                button->setText(path.isEmpty() ? QStringLiteral("Choose…") : QFileInfo(path).fileName());
                button->setToolTip(path);
            };
            show();
            connect(button, &QPushButton::clicked, dialog, [dialog, effect, show, id = p.fileId, name = p.name] {
                const QString now = effect->file(id);
                const QString path = QFileDialog::getOpenFileName(
                    dialog, name, now.isEmpty() ? QDir::homePath() : QFileInfo(now).path());
                if (path.isEmpty())
                    return;
                effect->setFile(id, path);
                show();
            });
            form->addRow(p.name, button);
            break;
        }
        case EffectParam::Kind::Toggle: {
            auto *box = new QCheckBox;
            auto show = [box, effect, index] {
                const QSignalBlocker block(box);
                box->setChecked(effect->value(index) > 0);
            };
            show();
            connect(box, &QCheckBox::toggled, dialog, [effect, index](bool on) { effect->setValue(index, on); });
            connect(timer, &QTimer::timeout, box, show);
            form->addRow(p.name, box);
            break;
        }
        case EffectParam::Kind::Choice: {
            auto *box = new QComboBox;
            for (const auto &[value, label] : p.choices)
                box->addItem(label, value);
            auto show = [box, effect, index, choices = p.choices] {
                const float v = effect->value(index);
                int best = 0;
                for (int i = 1; i < int(choices.size()); ++i)
                    if (std::abs(choices[i].first - v) < std::abs(choices[best].first - v))
                        best = i;
                const QSignalBlocker block(box);
                if (!box->view()->isVisible())
                    box->setCurrentIndex(best);
            };
            show();
            connect(box, &QComboBox::currentIndexChanged, dialog,
                    [box, effect, index] { effect->setValue(index, box->currentData().toFloat()); });
            connect(timer, &QTimer::timeout, box, show);
            form->addRow(p.name, box);
            break;
        }
        case EffectParam::Kind::Number:
        case EffectParam::Kind::Integer: {
            const bool integer = p.kind == EffectParam::Kind::Integer;
            const int steps = integer ? std::clamp(int(std::lround(p.max - p.min)), 1, 10000) : 1000;
            auto toValue = [p, steps, integer](int s) {
                const double f = double(s) / steps;
                const double v = p.logarithmic ? p.min * std::pow(double(p.max) / p.min, f) : p.min + f * (p.max - p.min);
                return float(integer ? std::round(v) : v);
            };
            auto toStep = [p, steps](float v) {
                if (!(p.max > p.min))
                    return 0;
                const double f = p.logarithmic ? std::log(std::max(v, p.min) / p.min) / std::log(double(p.max) / p.min)
                                               : (v - p.min) / (p.max - p.min);
                return int(std::lround(std::clamp(f, 0.0, 1.0) * steps));
            };
            auto *slider = new QSlider(Qt::Horizontal);
            slider->setRange(0, steps);
            auto *label = new QLabel;
            label->setMinimumWidth(90);
            auto show = [slider, label, effect, p, index, toStep] {
                const float v = effect->value(index);
                label->setText(formatValue(p, v));
                const QSignalBlocker block(slider);
                if (!slider->isSliderDown())
                    slider->setValue(toStep(v));
            };
            show();
            connect(slider, &QSlider::valueChanged, dialog, [effect, index, toValue, label, p](int s) {
                effect->setValue(index, toValue(s));
                label->setText(formatValue(p, toValue(s)));
            });
            connect(timer, &QTimer::timeout, slider, show);
            auto *reset = smallButton(QStringLiteral("↺"), QStringLiteral("Default value"));
            connect(reset, &QToolButton::clicked, dialog, [effect, index, def = p.def, show] {
                effect->setValue(index, def);
                show();
            });
            auto *row = new QHBoxLayout;
            row->addWidget(slider, 1);
            row->addWidget(label);
            row->addWidget(reset);
            form->addRow(p.name, row);
            break;
        }
        }
    }
    timer->start(100);
    dialog->show();
}

// ----- state -----

void LiveWindow::tick()
{
    m_inputMeter->setPeak(m_audio->takeInputPeak());
    m_outputMeter->setPeak(m_audio->takeOutputPeak());
    for (int i = 0; i < int(m_lanes.size()); ++i) {
        const int stem = m_songs ? int(m_songs->stems().indexOf(stemNames()[i])) : -1;
        m_lanes[i].meter->setPeak(stem < 0 ? 0.0f : m_songs->takePeak(stem));
    }
    if (++m_ticks % 10)
        return;
    const float load = m_audio->takeLoad();
    if (isRunning() && m_audio->inputRate() > 0) {
        int latency = 0;
        for (const EffectPtr &e : m_effects)
            if (!e->bypass)
                latency += e->latencyFrames();
        const double ms = 1000.0 / m_audio->inputRate();
        m_inputInfo->setText(QStringLiteral("Block %1 ms · effects %2 ms · load %3 %")
                                 .arg(m_audio->blockFrames() * ms, 0, 'f', 1)
                                 .arg(latency * ms, 0, 'f', 1)
                                 .arg(int(std::lround(load * 100))));
        m_inputInfo->setToolTip(QStringLiteral("Latency: a few blocks, plus the sound card's converters, plus the "
                                               "effects' own. Load: the time the effects take, of the time they have."));
    } else {
        m_inputInfo->clear();
    }
    if (isRunning() && m_songs) {
        QString text = m_songs->playing() ? QStringLiteral("%1 s behind").arg(m_songs->delay(), 0, 'f', 1)
                                          : QStringLiteral("Filling the buffers…");
        if (const long long n = m_songs->interruptions(); n > 0)
            text += QStringLiteral(" · interrupted %1×").arg(n);
        m_songInfo->setText(text);
        m_songInfo->setToolTip(QStringLiteral("The last 7.8 s segment took %1 s to separate.")
                                   .arg(m_songs->segmentSeconds(), 0, 'f', 2));
        if (const QString e = m_songs->error(); !e.isEmpty() && !m_errorShown) {
            m_errorShown = true;
            statusBar()->showMessage(e);
        }
    } else {
        m_songInfo->clear();
    }
}

void LiveWindow::loadSettings()
{
    QFile f(m_settingsFile);
    if (f.open(QIODevice::ReadOnly))
        m_saved = QJsonDocument::fromJson(f.readAll()).object();
    auto number = [this](const char *key, double def) { return m_saved.value(QLatin1String(key)).toDouble(def); };
    m_semitones->setValue(std::round(number("semitones", 0) * 2) / 2);
    m_delay->setValue(number("songDelay", AutoDelay));
    m_master->setValue(int(number("volume", 0)));
    m_inputGain->setValue(int(number("input_gain", 0)));
    m_inputLevel->setValue(int(number("input_level", 0)));
    m_inputMute->setChecked(m_saved.value(QLatin1String("input_mute")).toBool());
    m_block->setCurrentIndex(std::max(0, m_block->findData(int(number("block", 0)))));
    const QJsonObject stems = m_saved.value(QLatin1String("stems")).toObject();
    for (int i = 0; i < int(m_lanes.size()); ++i) {
        const QJsonObject s = stems.value(stemNames()[i]).toObject();
        m_lanes[i].mute->setChecked(s.value(QLatin1String("mute")).toBool());
        m_lanes[i].solo->setChecked(s.value(QLatin1String("solo")).toBool());
        m_lanes[i].volume->setValue(s.value(QLatin1String("volume")).toInt(0));
    }
    fillDevices();
    applyInput();
    QStringList failed;
    for (const QJsonValue &v : m_saved.value(QLatin1String("effects")).toArray()) {
        const QJsonObject e = v.toObject();
        try {
            addEffect(e.value(QLatin1String("id")).toString(), e.value(QLatin1String("state")).toString(),
                      e.value(QLatin1String("bypass")).toBool());
        } catch (const Error &error) {
            failed << error.message();
        }
    }
    if (!failed.isEmpty())
        statusBar()->showMessage(failed.join(QLatin1Char(' ')));
}

void LiveWindow::saveSettings()
{
    QJsonObject stems;
    for (int i = 0; i < int(m_lanes.size()); ++i)
        stems[stemNames()[i]] = QJsonObject{{QStringLiteral("mute"), m_lanes[i].mute->isChecked()},
                                            {QStringLiteral("solo"), m_lanes[i].solo->isChecked()},
                                            {QStringLiteral("volume"), m_lanes[i].volume->value()}};
    QJsonArray effects;
    for (const EffectPtr &e : m_effects)
        effects.append(QJsonObject{{QStringLiteral("format"), e->info().format},
                                   {QStringLiteral("id"), e->info().id},
                                   {QStringLiteral("bypass"), e->bypass.load()},
                                   {QStringLiteral("state"), e->saveState()}});
    const QJsonObject o{
        {QStringLiteral("output"), m_output->currentData().toString()},
        {QStringLiteral("input"), m_input->currentData().toString()},
        {QStringLiteral("channel"), m_channel->count() ? m_channel->currentData().toInt() : -1},
        {QStringLiteral("block"), m_block->currentData().toInt()},
        {QStringLiteral("semitones"), m_semitones->value()},
        {QStringLiteral("songDelay"), m_delay->value()},
        {QStringLiteral("volume"), m_master->value()},
        {QStringLiteral("input_gain"), m_inputGain->value()},
        {QStringLiteral("input_level"), m_inputLevel->value()},
        {QStringLiteral("input_mute"), m_inputMute->isChecked()},
        {QStringLiteral("stems"), stems},
        {QStringLiteral("effects"), effects},
    };
    QDir().mkpath(QFileInfo(m_settingsFile).path());
    fs::writeFileAtomic(m_settingsFile, QJsonDocument(o).toJson());
}

void LiveWindow::closeEvent(QCloseEvent *event)
{
    stop();
    for (const EffectPtr &e : m_effects)
        e->hideWindow();
    try {
        saveSettings();
    } catch (const std::exception &e) {
        qWarning("The settings could not be saved: %s", e.what());
    }
    event->accept();
}

} // namespace btg::live
