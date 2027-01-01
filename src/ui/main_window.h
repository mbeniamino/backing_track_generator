#pragma once

// Main application window.

#include "beats.h"
#include "engine.h"
#include "model_files.h"
#include "prompts.h"
#include "settings.h"
#include "timeline.h"
#include "transpose.h"

#include <QJsonObject>
#include <QMainWindow>
#include <QPointer>
#include <QDoubleSpinBox>
#include <QSpinBox>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

class QAction;
class QLabel;
class QProgressBar;
class QToolButton;
class QVBoxLayout;

namespace btg {

class BarRuler;
class BeatJob;
class SeparationJob;
class TimeRuler;
class TrackLane;

// Shows +3 / 0 / -2.5. Takes no keyboard focus, so Space keeps playing/pausing.
class SemitoneSpinBox : public QDoubleSpinBox
{
    Q_OBJECT

public:
    SemitoneSpinBox();

protected:
    QString textFromValue(double value) const override;
    double valueFromText(const QString &text) const override;
};

// Speed as a percentage of the original tempo; takes no keyboard focus.
class SpeedSpinBox : public QSpinBox
{
    Q_OBJECT

public:
    SpeedSpinBox();
};

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    // engine: null = a real one with audio output. prompts: null = real dialogs.
    explicit MainWindow(std::unique_ptr<AudioEngine> engine = nullptr, PromptsPtr prompts = nullptr);
    ~MainWindow() override;

    // ----- opening --------------------------------------------------------
    // Load a song as one track, then (by default) split it into stems:
    // instantly if cached, otherwise in the background.
    void openFile(const QString &path, bool separate = true);
    bool openProject(const QString &path);
    void openPath(const QString &path); // a project (folder or project.json) or an audio file

    // ----- separation ------------------------------------------------------
    void startSeparation();
    void cancelSeparation();
    bool separationRunning() const { return m_job != nullptr; }
    void onSeparationFinished(const QString &stemDir);

    // ----- projects and render ------------------------------------------------
    bool saveProject();
    bool saveProjectAs();
    // Render what is audible (mute/solo, transposition, speed) to one file;
    // asks for the name unless `path` is given. Returns the file, if written.
    std::optional<QString> renderToFile(bool loopOnly = false, const QString &path = {});
    void manageCache();
    void showAbout(); // non-modal
    // Ask Hugging Face whether the model has a newer version; offer to download it.
    void checkModelUpdates();
    bool modelTaskRunning() const { return m_modelTaskRunning; }

    // ----- transport ------------------------------------------------------------
    void setLoopStartHere();
    void setLoopEndHere();
    void resetMuteSolo();
    void applyTranspose(); // apply the controls' values now (no debounce)

    // ----- beats -------------------------------------------------------------
    void setBeats(const BeatGrid &detected, const Corrections &corrections);
    // How beats are detected (tests replace the model with the stub).
    void setBeatDetector(BeatDetectFn detect) { m_beatDetector = std::move(detect); }
    bool beatsRunning() const { return m_beatJob != nullptr; }
    const std::optional<BeatGrid> &beatGrid() const { return m_beatGrid; }
    const Corrections &beatCorrections() const { return m_beatCorrections; }
    std::optional<int> metronomeIndex() const;

    // ----- state, for tests and the UI ------------------------------------------------
    AudioEngine &engine() const { return *m_engine; }
    Timeline *timeline() const { return m_timeline; }
    const std::vector<TrackLane *> &lanes() const { return m_lanes; }
    QVBoxLayout *lanesLayout() const { return m_lanesLayout; }
    TimeRuler *ruler() const { return m_ruler; }
    BarRuler *barRuler() const { return m_barRuler; }
    SemitoneSpinBox *transposeSpin() const { return m_transposeSpin; }
    SpeedSpinBox *speedSpin() const { return m_speedSpin; }
    QLabel *timeLabel() const { return m_timeLabel; }
    QLabel *loopLabel() const { return m_loopLabel; }
    QLabel *beatLabel() const { return m_beatLabel; }
    double semitones() const { return m_semitones; } // as heard
    int speed() const { return m_speed; } // as heard, percent
    bool isDirty() const { return m_dirty; }
    void setDirty(bool dirty);
    bool separated() const { return m_separated; }
    const QString &sourcePath() const { return m_sourcePath; }
    const std::vector<NamedAudio> &originals() const;
    AppSettings &settings() { return m_settings; }
    // Swap in processed audio for the song's tracks (offline), at `speed` %.
    void swapAudio(const std::vector<AudioPtr> &datas, std::optional<int> speed = std::nullopt);
    void refresh();

    QAction *actOpen, *actOpenProject, *actSave, *actSaveAs, *actRender, *actRenderLoop, *actQuit;
    QAction *actPlay, *actStop, *actToStart, *actLoop, *actLoopIn, *actLoopOut, *actLoopClear, *actCountIn;
    QAction *actTransposeUp, *actTransposeDown, *actTransposeReset, *actSpeedUp, *actSpeedDown, *actSpeedReset;
    QAction *actTempoDouble, *actTempoHalve, *actBarEarlier, *actBarLater, *actHalfBeat, *actBeatsReset;
    QAction *actSeparate, *actResetMs, *actCheckModel, *actManageCache, *actZoomReset, *actAbout;

protected:
    void closeEvent(QCloseEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event) override;
    void dropEvent(QDropEvent *event) override;

private:
    void buildActions();
    void buildUi();
    void setTracks(std::vector<Track> tracks, int sampleRate, bool keepTransport = false);
    bool confirmDiscard();
    void updateTitle();
    bool writeProject(const QString &directory, bool tracks);
    std::optional<std::vector<Track>> tracksForRender();
    std::optional<std::vector<AudioPtr>> renderOffline(Version version);
    QString askRenderPath(const std::optional<Timeline::Loop> &loop);

    Version targetVersion() const;
    void setControls(double semitones, int speed);
    void resetTransposition(bool keepValue);
    void onTransposeValueChanged();
    void applyOriginal();
    void applyRealtime(Version version);
    std::vector<AudioPtr> otherAudio(int speed);
    void onRealtimeFailed(const QString &message);

    void startModelTask(const QString &message, std::function<void()> work, std::function<void()> onSuccess);
    void onModelChecked(const ModelUpdateInfo &info);
    void finishJob();
    void onSeparationProgress(double fraction, const QString &message);
    void onSeparationFailed(const QString &message);
    void enforceCacheLimit(const QString &keep);
    void loadStemsFrom(const QString &stemDir);
    void rebuildLanes();
    TrackLane *makeLane(int index, const Track &track);
    void updateReferencePeaks();

    void clearBeats();
    // In the background; `forProject`: the project gains its beats (unsaved).
    void detectMissingBeats(const QString &beatsFile, bool forProject = false);
    void cancelBeats();
    std::optional<QJsonObject> metronomeState() const;
    BeatGrid playbackGrid(int speed) const;
    AudioPtr metronomeAudioAt(int speed) const;
    void correctBeats(int tempo, int barOffset, std::optional<bool> halfBeat);
    void resetBeatCorrections();

    void onLoopChanged();
    void onLoopCommitted();
    void onMute(int index, bool mute);
    void onSolo(int index, bool solo, bool exclusive);
    void onGain(int index, float gain);
    void syncLanes();

    void onPlayPause();
    void playWithCountIn();
    void onStop();
    void onToStart();
    void onSeek(double seconds);
    void updateTimeLabel();
    void updateBeatLabel();
    void updateActions();

    std::unique_ptr<AudioEngine> m_engine;
    PromptsPtr m_prompts;
    AppSettings m_settings;
    Timeline *m_timeline;
    std::vector<TrackLane *> m_lanes;
    QString m_sourcePath, m_sourceName;
    // Project: where it's saved, which track set its files hold, unsaved changes.
    std::optional<QString> m_projectDir;
    std::optional<int> m_projectSavedGeneration;
    QJsonObject m_projectExtra;
    bool m_dirty = false;
    QString m_lastRenderDir;
    bool m_separated = false;
    QPointer<SeparationJob> m_job;
    BeatDetectFn m_beatDetector = defaultBeatDetector();
    QPointer<BeatJob> m_beatJob;
    bool m_modelTaskRunning = false;
    // Transposition and speed, played processed in real time. The cache holds
    // the originals of the current track set plus versions rendered offline.
    std::unique_ptr<TranspositionCache> m_transposeCache;
    double m_semitones = 0;
    int m_speed = 100; // applied to the engine
    bool m_streamErrorShown = false;
    int m_trackGeneration = 0; // bumps whenever the track set changes
    QTimer *m_transposeTimer;
    QTimer *m_refreshTimer;
    // Beats: as detected, the user's corrections, the resulting grid.
    std::optional<BeatGrid> m_beatsDetected;
    Corrections m_beatCorrections;
    std::optional<BeatGrid> m_beatGrid;
    std::vector<int> m_beatNumbers;
    std::optional<QJsonObject> m_metronomeSettings; // mute/solo/gain to apply when the track appears

    // widgets
    TimeRuler *m_ruler;
    BarRuler *m_barRuler;
    QVBoxLayout *m_lanesLayout;
    QLabel *m_placeholder, *m_timeLabel, *m_loopLabel, *m_beatLabel;
    SemitoneSpinBox *m_transposeSpin;
    SpeedSpinBox *m_speedSpin;
    std::vector<QToolButton *> m_stepButtons;
    std::vector<QAction *> m_beatActions;
    QLabel *m_sepLabel;
    QProgressBar *m_sepProgress;
    QToolButton *m_sepCancel;
    QIcon m_iconPlay, m_iconPause;
};

} // namespace btg
