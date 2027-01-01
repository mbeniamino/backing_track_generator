#pragma once

// A track lane: header (color, name, Mute/Solo, volume) plus the waveform.

#include "audio.h"
#include "peaks.h"
#include "timeline.h"

#include <QColor>
#include <QImage>
#include <QPixmap>
#include <QSlider>

#include <memory>
#include <optional>

class QLabel;
class QToolButton;

namespace btg {

constexpr int HeaderWidth = 196;
constexpr int LaneGap = 6; // between header and waveform
constexpr int HeaderOffset = HeaderWidth + LaneGap; // where the waveform (and time axis) starts
constexpr int Corner = 8;
constexpr int GainMinDb = -40; // the volume slider's minimum means silent
constexpr int GainMaxDb = 6;

float dbToGain(int db);
int gainToDb(float gain);
QString formatDb(int db);

// Fill each column between top[i] and bottom[i] (pixel coordinates) with a
// vertical gradient (`edge` at the top and bottom of the image, `core` in the
// middle), anti-aliased by pixel coverage: a premultiplied ARGB32 image.
QImage rasterizeWaveform(const std::vector<float> &top, const std::vector<float> &bottom, int height,
                         const QColor &edge, const QColor &core);

// A track's waveform as a filled, gradient-shaded shape in the track's color,
// cached in a pixmap so that playhead repaints are a blit plus a line.
class WaveformView : public TimelineWidget
{
    Q_OBJECT

public:
    WaveformView(Timeline *timeline, const AudioBuffer &data, const QColor &color, QWidget *parent = nullptr);

    float peak() const;
    float referencePeak() const { return m_referencePeak; }
    // A common vertical scale across lanes, so loudness compares visually.
    void setReferencePeak(float peak);
    void setActive(bool active); // inactive (not audible) tracks are greyed
    bool active() const { return m_active; }
    void setGain(float gain); // the drawn height follows the volume
    float gain() const { return m_gain; }

protected:
    void onViewChanged() override { invalidate(); }
    void onGridChanged() override { invalidate(); }
    void resizeEvent(QResizeEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    void invalidate();
    QPixmap renderCache();

    std::vector<Peak> m_peaks;
    float m_referencePeak;
    QColor m_color;
    bool m_active = true;
    float m_gain = 1.0f;
    std::optional<QPixmap> m_cache;
};

// Volume in whole dB; double-click resets to 0 dB.
class VolumeSlider : public QSlider
{
    Q_OBJECT

public:
    explicit VolumeSlider(const QColor &color);

protected:
    void mouseDoubleClickEvent(QMouseEvent *event) override;
};

// A small checkable button (Mute, Solo), filled with `color` when checked.
QToolButton *toggleButton(const QString &text, const QColor &color, const QString &tooltip);

// No outer margins: the waveform starts exactly HeaderOffset px from the left,
// lined up with the rulers and the other lanes.
class TrackLane : public QWidget
{
    Q_OBJECT

public:
    TrackLane(Timeline *timeline, const QString &name, const AudioBuffer &data, const QColor &color,
              QWidget *parent = nullptr);

    // Reflect engine state without emitting signals.
    void setState(bool mute, bool solo, bool audible, std::optional<float> gain = std::nullopt);

    QToolButton *muteButton() const { return m_mute; }
    QToolButton *soloButton() const { return m_solo; }
    VolumeSlider *volume() const { return m_volume; }
    QLabel *gainLabel() const { return m_gainLabel; }
    WaveformView *waveform() const { return m_waveform; }

Q_SIGNALS:
    void muteToggled(bool mute);
    void soloToggled(bool solo, bool exclusive); // exclusive: Ctrl+click
    void gainChanged(float gain);

private:
    QToolButton *m_mute, *m_solo;
    VolumeSlider *m_volume;
    QLabel *m_gainLabel;
    WaveformView *m_waveform;
};

} // namespace btg
