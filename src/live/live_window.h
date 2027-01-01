#pragma once

// The live app's window: the songs' tracks, the captured input and its effects.

#include "effect.h"
#include "pw_audio.h"
#include "song_pipeline.h"

#include <QJsonObject>
#include <QMainWindow>

#include <functional>
#include <memory>
#include <vector>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QSlider;
class QSpinBox;
class QTimer;
class QToolButton;
class QVBoxLayout;

namespace btg {
class VolumeSlider;
}

namespace btg::live {

class Lv2Host;

inline const QString AppName = QStringLiteral("Benji's Live Backing Track");

// A horizontal level meter, -60 to 0 dB, with a falling bar.
class Meter : public QWidget
{
    Q_OBJECT

public:
    explicit Meter(const QColor &color, QWidget *parent = nullptr);
    void setPeak(float peak); // call regularly: the bar falls between peaks
    QSize sizeHint() const override { return {160, 10}; }

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    QColor m_color;
    double m_db = -60;
    int m_clipped = 0; // updates left showing that it clipped
};

class LiveWindow : public QMainWindow
{
    Q_OBJECT

public:
    // settingsFile: default <configDir>/live.json.
    explicit LiveWindow(const QString &settingsFile = {}, QWidget *parent = nullptr);
    ~LiveWindow() override;

    bool isRunning() const;
    void start();
    void stop();

    // The model's source names, in the order shown.
    static const QStringList &stemNames();

    int effectCount() const { return int(m_effects.size()); }
    void addEffect(const QString &uri, const QString &state = {}, bool bypass = false);
    void removeEffect(int index);
    void moveEffect(int index, int by);
    const std::vector<EffectPtr> &effects() const { return m_effects; }
    void saveSettings();

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    struct Lane
    {
        QToolButton *mute, *solo;
        VolumeSlider *volume;
        QLabel *title, *gain;
        Meter *meter;
    };

    QWidget *buildTop();
    QWidget *buildSongs();
    QWidget *buildInput();
    void loadSettings();
    void fillDevices();
    void fillChannels();
    void applyInput();
    void showOutputVolume();
    void applyStems(); // the controls' values to the pipeline
    void updateLanes();
    void updateChain();
    void chooseEffect();
    void editEffect(const EffectPtr &effect);
    void tick();
    void setBusy(const QString &message); // empty: not busy
    void showError(const QString &message);
    double chosenDelay() const; // m_delay, or the automatic one (while running)
    void ready(std::shared_ptr<SongPipeline> songs);

    const QString m_settingsFile;
    QJsonObject m_saved; // as loaded (devices not connected now keep their entry)

    std::unique_ptr<Lv2Host> m_host; // outlives the effects
    std::vector<EffectPtr> m_effects;
    std::shared_ptr<EffectChain> m_chain = std::make_shared<EffectChain>();
    std::shared_ptr<SongPipeline> m_songs;
    std::unique_ptr<PwAudio> m_audio;
    std::shared_ptr<CancelFlag> m_loading; // while the model is being prepared
    bool m_filling = false; // the device lists are being filled

    QPushButton *m_startButton;
    QSlider *m_outputVolume; // the device's, in %
    QLabel *m_outputPercent;
    QToolButton *m_outputMute;
    QComboBox *m_output, *m_input, *m_channel, *m_block;
    QDoubleSpinBox *m_semitones;
    QDoubleSpinBox *m_delay;
    std::vector<Lane> m_lanes;
    VolumeSlider *m_master, *m_inputGain, *m_inputLevel;
    QToolButton *m_inputMute;
    Meter *m_inputMeter, *m_outputMeter;
    QLabel *m_inputInfo, *m_songInfo;
    QVBoxLayout *m_chainLayout;
    QTimer *m_timer;
    int m_ticks = 0;
    bool m_errorShown = false;
};

} // namespace btg::live
