#pragma once

// Shared timeline state (duration, playhead, loop, visible range, beat grid)
// and the time and bar ruler widgets.

#include <QObject>
#include <QWidget>

#include <optional>
#include <utility>
#include <vector>

class QPainter;

namespace btg {

constexpr double MinViewSeconds = 1.0; // deepest zoom: this much time across the widget

// Time axis shared by the ruler and all track lanes. The loop is kept even when
// disabled, so it can be toggled back on; it is nullopt when no region is set.
// The view is the part of the song shown across the widgets: all of it until
// the user zooms in.
class Timeline : public QObject
{
    Q_OBJECT

public:
    using Loop = std::pair<double, double>;

    explicit Timeline(QObject *parent = nullptr);

    double duration() const { return m_duration; }
    double position() const { return m_position; }
    void setDuration(double seconds);
    void setPosition(double seconds);

    const std::optional<Loop> &loop() const { return m_loop; }
    bool loopEnabled() const { return m_loopEnabled && loopValid(); }
    bool loopValid() const;
    // commit = false while the user is still dragging; enabled: nullopt keeps it.
    void setLoop(double start, double end, std::optional<bool> enabled = std::nullopt, bool commit = true);
    void setLoopEnabled(bool enabled);
    void clearLoop();

    // Beat and bar start times (seconds); empty clears them.
    const std::vector<double> &beats() const { return m_beats; }
    const std::vector<double> &downbeats() const { return m_downbeats; } // bar n starts at downbeats[n - 1]
    void setBeatGrid(std::vector<double> beats = {}, std::vector<double> downbeats = {});
    double barStart(double t) const; // start of the bar containing t (0 before the first bar)
    double barEnd(double t) const; // end of that bar (next bar start, or the song end)
    int barStride(int width) const; // number every n-th bar so the numbers fit
    std::vector<std::pair<int, double>> visibleBars(int width) const; // (number, start) in view
    std::vector<double> visibleBeats(int width) const; // empty when too close together

    Loop view() const { return {m_viewStart, m_viewStart + m_viewSpan}; }
    bool zoomed() const { return m_viewSpan < m_duration; }
    bool inView(double t) const;
    // Scale the view span by factor (< 1 zooms in), keeping `anchor` in place on screen.
    void zoom(double factor, double anchor);
    void pan(double seconds);
    void resetView();

    double xToTime(double x, int width) const;
    double timeToX(double t, int width) const;

Q_SIGNALS:
    void durationChanged(double seconds);
    void positionChanged(double seconds);
    void seekRequested(double seconds);
    void loopChanged(); // any change, including every step of a drag
    void loopCommitted(); // an edit is complete (drag released, key, toggle)
    void viewChanged();
    void gridChanged();

private:
    bool setViewStart(double start); // whether the view moved (viewChanged emitted)

    double m_duration = 0, m_position = 0;
    std::optional<Loop> m_loop;
    bool m_loopEnabled = false;
    double m_viewStart = 0, m_viewSpan = 0;
    std::vector<double> m_beats, m_downbeats;
    double m_barLength = 0; // typical bar length, seconds
};

// Base for widgets drawn on the timeline: click/drag to seek, wheel to zoom,
// middle-drag to pan, playhead and loop updates. Subclasses customise the other
// buttons through onPress / onMove / onRelease.
class TimelineWidget : public QWidget
{
    Q_OBJECT

public:
    explicit TimelineWidget(Timeline *timeline, QWidget *parent = nullptr);
    Timeline *timeline() const { return m_timeline; }

protected:
    virtual void onViewChanged() { update(); }
    virtual void onGridChanged() { update(); }
    virtual void onPress(QMouseEvent *event);
    virtual void onMove(QMouseEvent *event);
    virtual void onRelease(QMouseEvent *) {}

    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

    void clickAt(double x); // a click (not a drag) at x: jump there
    // Jump to t; clicking outside the loop clears it first, so the jump isn't pulled back into it.
    void clickTime(double t);
    void seekTo(double x);
    double xOf(double t) const;
    double playheadX() const;
    void paintGrid(QPainter &p) const;
    void paintLoop(QPainter &p, bool edges = true) const;

private:
    Timeline *m_timeline;
    std::optional<std::pair<double, double>> m_panAnchor; // (press x, view start)
    QCursor m_idleCursor;
};

enum class Drag { None, Pending, New, Start, End };

// Time ruler. Click: seek. Drag: create a loop. Drag a loop edge: adjust it.
class TimeRuler : public TimelineWidget
{
    Q_OBJECT

public:
    explicit TimeRuler(Timeline *timeline, QWidget *parent = nullptr);

protected:
    void onPress(QMouseEvent *event) override;
    void onMove(QMouseEvent *event) override;
    void onRelease(QMouseEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    Drag edgeAt(double x) const;
    Drag m_drag = Drag::None;
    double m_anchorX = 0;
};

// Bar numbers from the beat grid. Click: jump to the start of a bar. Drag:
// loop the bars dragged over (whole bars).
class BarRuler : public TimelineWidget
{
    Q_OBJECT

public:
    explicit BarRuler(Timeline *timeline, QWidget *parent = nullptr);

protected:
    void onPress(QMouseEvent *event) override;
    void onMove(QMouseEvent *event) override;
    void onRelease(QMouseEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    double timeAt(double x) const;
    Drag m_drag = Drag::None;
    double m_anchorX = 0;
};

} // namespace btg
