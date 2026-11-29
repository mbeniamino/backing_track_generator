#include "timeline.h"

#include "engine.h"
#include "theme.h"
#include "timefmt.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace btg {

namespace {

// Candidate tick spacings in seconds; the smallest giving enough room is used.
constexpr double TickSteps[] = {0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600};
constexpr int MinTickPx = 70;
constexpr int EdgeGrabPx = 5; // how close to a loop edge a press grabs it
constexpr int DragThresholdPx = 3; // movement that turns a ruler click into a loop drag
constexpr double WheelZoom = 0.8; // view span factor per wheel notch (120 units) towards you
constexpr double WheelPan = 0.1; // fraction of the view panned per horizontal / Shift+wheel notch
constexpr int BarStrides[] = {1, 2, 4, 8, 16, 32, 64, 128}; // bars per numbered bar line
constexpr int MinBarLabelPx = 28;
constexpr int MinBeatPx = 14; // beat lines only when this far apart

QColor withAlpha(QColor c, int a)
{
    c.setAlpha(a);
    return c;
}

const QColor LoopFillEnabled = withAlpha(theme::Loop, 24);
const QColor LoopFillDisabled(140, 145, 160, 28);
const QColor BarLine = withAlpha(theme::TextDim, 55);
const QColor BeatLine = withAlpha(theme::TextDim, 22);

long searchRight(const std::vector<double> &v, double x)
{
    return long(std::upper_bound(v.begin(), v.end(), x) - v.begin());
}

long searchLeft(const std::vector<double> &v, double x)
{
    return long(std::lower_bound(v.begin(), v.end(), x) - v.begin());
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace

// ----- Timeline -------------------------------------------------------------------

Timeline::Timeline(QObject *parent) : QObject(parent) {}

void Timeline::setDuration(double seconds)
{
    m_duration = std::max(seconds, 0.0);
    m_loop.reset();
    m_loopEnabled = false;
    m_viewStart = 0;
    m_viewSpan = m_duration;
    Q_EMIT durationChanged(m_duration);
    Q_EMIT loopChanged();
    Q_EMIT viewChanged();
}

void Timeline::setPosition(double seconds)
{
    if (seconds == m_position)
        return;
    const bool wasVisible = inView(m_position);
    m_position = seconds;
    // Follow the playhead when it leaves the view (playback running off the
    // edge, loop wrap, back to start), but not after the user panned away.
    if (wasVisible && !inView(seconds))
        setViewStart(seconds);
    Q_EMIT positionChanged(seconds);
}

bool Timeline::loopValid() const
{
    return m_loop && m_loop->second - m_loop->first >= engine::MinLoopSeconds;
}

void Timeline::setLoop(double start, double end, std::optional<bool> enabled, bool commit)
{
    const double a = std::min(start, end), b = std::max(start, end);
    m_loop = Loop{std::clamp(a, 0.0, m_duration), std::clamp(b, 0.0, m_duration)};
    if (enabled)
        m_loopEnabled = *enabled;
    Q_EMIT loopChanged();
    if (commit)
        Q_EMIT loopCommitted();
}

void Timeline::setLoopEnabled(bool enabled)
{
    if (enabled != m_loopEnabled) {
        m_loopEnabled = enabled;
        Q_EMIT loopChanged();
        Q_EMIT loopCommitted();
    }
}

void Timeline::clearLoop()
{
    m_loop.reset();
    m_loopEnabled = false;
    Q_EMIT loopChanged();
}

void Timeline::setBeatGrid(std::vector<double> beats, std::vector<double> downbeats)
{
    m_beats = std::move(beats);
    m_downbeats = std::move(downbeats);
    m_barLength = 0;
    if (m_downbeats.size() > 1) {
        std::vector<double> d;
        for (std::size_t i = 1; i < m_downbeats.size(); ++i)
            d.push_back(m_downbeats[i] - m_downbeats[i - 1]);
        m_barLength = median(d);
    }
    Q_EMIT gridChanged();
}

double Timeline::barStart(double t) const
{
    const long i = searchRight(m_downbeats, t) - 1;
    return i >= 0 ? m_downbeats[i] : 0.0;
}

double Timeline::barEnd(double t) const
{
    const long i = searchRight(m_downbeats, t);
    return i < long(m_downbeats.size()) ? m_downbeats[i] : m_duration;
}

int Timeline::barStride(int width) const
{
    if (m_barLength <= 0 || m_viewSpan <= 0)
        return BarStrides[std::size(BarStrides) - 1];
    const double barPx = m_barLength / m_viewSpan * width;
    for (int n : BarStrides)
        if (n * barPx >= MinBarLabelPx)
            return n;
    return BarStrides[std::size(BarStrides) - 1];
}

std::vector<std::pair<int, double>> Timeline::visibleBars(int width) const
{
    std::vector<std::pair<int, double>> out;
    if (m_downbeats.empty())
        return out;
    const int stride = barStride(width);
    const auto [start, end] = view();
    long first = std::max(searchRight(m_downbeats, start) - 1, 0L);
    first -= first % stride;
    const long last = searchRight(m_downbeats, end);
    for (long i = first; i < last; i += stride)
        out.emplace_back(int(i + 1), m_downbeats[i]);
    return out;
}

std::vector<double> Timeline::visibleBeats(int width) const
{
    if (m_beats.size() < 2 || m_viewSpan <= 0)
        return {};
    const auto [start, end] = view();
    const long lo = searchLeft(m_beats, start), hi = searchLeft(m_beats, end);
    std::vector<double> seen(m_beats.begin() + lo, m_beats.begin() + hi);
    if (seen.size() < 2)
        return {};
    std::vector<double> d;
    for (std::size_t i = 1; i < seen.size(); ++i)
        d.push_back(seen[i] - seen[i - 1]);
    if (median(d) / m_viewSpan * width < MinBeatPx)
        return {};
    return seen;
}

bool Timeline::inView(double t) const
{
    const auto [start, end] = view();
    return start <= t && t <= end;
}

void Timeline::zoom(double factor, double anchor)
{
    if (m_duration <= 0)
        return;
    const double minSpan = std::min(MinViewSeconds, m_duration);
    const double span = std::min(std::max(m_viewSpan * factor, minSpan), m_duration);
    if (span == m_viewSpan)
        return;
    const double frac = m_viewSpan > 0 ? (anchor - m_viewStart) / m_viewSpan : 0.0;
    m_viewSpan = span;
    if (!setViewStart(anchor - frac * span))
        Q_EMIT viewChanged();
}

void Timeline::pan(double seconds)
{
    setViewStart(m_viewStart + seconds);
}

void Timeline::resetView()
{
    m_viewSpan = m_duration;
    if (!setViewStart(0.0))
        Q_EMIT viewChanged();
}

bool Timeline::setViewStart(double start)
{
    start = std::clamp(start, 0.0, std::max(m_duration - m_viewSpan, 0.0));
    if (start == m_viewStart)
        return false;
    m_viewStart = start;
    Q_EMIT viewChanged();
    return true;
}

double Timeline::xToTime(double x, int width) const
{
    if (width <= 0 || m_viewSpan <= 0)
        return 0.0;
    return m_viewStart + std::clamp(x / width, 0.0, 1.0) * m_viewSpan;
}

double Timeline::timeToX(double t, int width) const
{
    if (m_viewSpan <= 0)
        return 0.0;
    return (t - m_viewStart) / m_viewSpan * width;
}

// ----- TimelineWidget -------------------------------------------------------------------

TimelineWidget::TimelineWidget(Timeline *timeline, QWidget *parent) : QWidget(parent), m_timeline(timeline)
{
    connect(timeline, &Timeline::positionChanged, this, [this] { update(); });
    connect(timeline, &Timeline::durationChanged, this, [this] { update(); });
    connect(timeline, &Timeline::loopChanged, this, [this] { update(); });
    connect(timeline, &Timeline::viewChanged, this, [this] { onViewChanged(); });
    connect(timeline, &Timeline::gridChanged, this, [this] { onGridChanged(); });
    setCursor(Qt::IBeamCursor);
    m_idleCursor = cursor();
}

void TimelineWidget::wheelEvent(QWheelEvent *event)
{
    Timeline *tl = m_timeline;
    if (tl->duration() <= 0)
        return;
    int dx = event->angleDelta().x(), dy = event->angleDelta().y();
    if ((event->modifiers() & Qt::ShiftModifier) && dx == 0)
        std::swap(dx, dy); // Shift+wheel pans
    if (std::abs(dx) > std::abs(dy)) {
        const auto [start, end] = tl->view();
        tl->pan(-dx / 120.0 * WheelPan * (end - start));
    } else if (dy) {
        tl->zoom(std::pow(WheelZoom, dy / 120.0), tl->xToTime(event->position().x(), width()));
    }
    event->accept();
}

void TimelineWidget::mousePressEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton) {
        if (m_timeline->duration() > 0) {
            m_panAnchor = std::make_pair(event->position().x(), m_timeline->view().first);
            m_idleCursor = cursor();
            setCursor(Qt::ClosedHandCursor);
        }
    } else if (!m_panAnchor) {
        onPress(event);
    }
}

void TimelineWidget::mouseMoveEvent(QMouseEvent *event)
{
    if (m_panAnchor) {
        const auto [x0, start0] = *m_panAnchor;
        if (width() > 0) {
            const auto [start, end] = m_timeline->view();
            m_timeline->pan(start0 - (event->position().x() - x0) / width() * (end - start) - start);
        }
    } else {
        onMove(event);
    }
}

void TimelineWidget::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton) {
        if (m_panAnchor) {
            m_panAnchor.reset();
            setCursor(m_idleCursor);
        }
    } else if (!m_panAnchor) {
        onRelease(event);
    }
}

void TimelineWidget::onPress(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton)
        clickAt(event->position().x());
}

void TimelineWidget::onMove(QMouseEvent *event)
{
    if (event->buttons() & Qt::LeftButton)
        seekTo(event->position().x());
}

void TimelineWidget::clickAt(double x)
{
    if (m_timeline->duration() > 0)
        clickTime(m_timeline->xToTime(x, width()));
}

void TimelineWidget::clickTime(double t)
{
    const auto &loop = m_timeline->loop();
    if (loop && !(loop->first <= t && t <= loop->second))
        m_timeline->clearLoop();
    Q_EMIT m_timeline->seekRequested(t);
}

void TimelineWidget::seekTo(double x)
{
    if (m_timeline->duration() > 0)
        Q_EMIT m_timeline->seekRequested(m_timeline->xToTime(x, width()));
}

double TimelineWidget::xOf(double t) const
{
    return m_timeline->timeToX(t, width());
}

double TimelineWidget::playheadX() const
{
    return xOf(m_timeline->position());
}

void TimelineWidget::paintGrid(QPainter &p) const
{
    const int h = height();
    p.setPen(QPen(BeatLine, 1));
    for (double t : m_timeline->visibleBeats(width()))
        p.drawLine(QPointF(xOf(t), 0), QPointF(xOf(t), h));
    p.setPen(QPen(BarLine, 1));
    for (const auto &[n, t] : m_timeline->visibleBars(width()))
        p.drawLine(QPointF(xOf(t), 0), QPointF(xOf(t), h));
}

void TimelineWidget::paintLoop(QPainter &p, bool edges) const
{
    const auto &loop = m_timeline->loop();
    if (!loop)
        return;
    const double x0 = xOf(loop->first), x1 = xOf(loop->second);
    const bool enabled = m_timeline->loopEnabled();
    p.fillRect(QRectF(x0, 0, x1 - x0, height()), enabled ? LoopFillEnabled : LoopFillDisabled);
    if (edges) {
        p.setPen(QPen(withAlpha(theme::Loop, enabled ? 200 : 80), 1.5, enabled ? Qt::SolidLine : Qt::DashLine));
        for (double x : {x0, x1})
            p.drawLine(QPointF(x, 0), QPointF(x, height()));
    }
}

// ----- TimeRuler ---------------------------------------------------------------------------

TimeRuler::TimeRuler(Timeline *timeline, QWidget *parent) : TimelineWidget(timeline, parent)
{
    setFixedHeight(28);
    setMouseTracking(true);
    setCursor(Qt::ArrowCursor);
    setToolTip(QStringLiteral("Click to jump (outside the loop: also clears it) · drag to set a loop · "
                              "drag loop edges to adjust\nWheel: zoom · middle-drag or Shift+wheel: scroll"));
}

Drag TimeRuler::edgeAt(double x) const
{
    const auto &loop = timeline()->loop();
    if (!loop)
        return Drag::None;
    const double d0 = std::abs(x - xOf(loop->first)), d1 = std::abs(x - xOf(loop->second));
    if (std::min(d0, d1) > EdgeGrabPx)
        return Drag::None;
    return d0 <= d1 ? Drag::Start : Drag::End;
}

void TimeRuler::onPress(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton || timeline()->duration() <= 0)
        return;
    const double x = event->position().x();
    const Drag edge = edgeAt(x);
    m_drag = edge != Drag::None ? edge : Drag::Pending;
    m_anchorX = x;
}

void TimeRuler::onMove(QMouseEvent *event)
{
    const double x = event->position().x();
    Timeline *tl = timeline();
    if (m_drag == Drag::None) {
        setCursor(edgeAt(x) != Drag::None ? Qt::SizeHorCursor : Qt::ArrowCursor);
        return;
    }
    const double t = tl->xToTime(x, width());
    if (m_drag == Drag::Pending && std::abs(x - m_anchorX) >= DragThresholdPx)
        m_drag = Drag::New;
    if (m_drag == Drag::New) {
        tl->setLoop(tl->xToTime(m_anchorX, width()), t, true, false);
    } else if (m_drag == Drag::Start || m_drag == Drag::End) {
        auto [start, end] = *tl->loop();
        (m_drag == Drag::Start ? start : end) = t;
        if (start > end) // dragged one edge past the other: swap roles
            m_drag = m_drag == Drag::Start ? Drag::End : Drag::Start;
        tl->setLoop(start, end, std::nullopt, false);
    }
}

void TimeRuler::onRelease(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton)
        return;
    const Drag drag = std::exchange(m_drag, Drag::None);
    if (drag == Drag::Pending) {
        clickAt(event->position().x());
    } else if (drag == Drag::New && !timeline()->loopValid()) {
        timeline()->clearLoop(); // too short to be a loop: treat as a click
        seekTo(event->position().x());
    } else if (drag == Drag::New || drag == Drag::Start || drag == Drag::End) {
        Q_EMIT timeline()->loopCommitted();
    }
}

void TimeRuler::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const int w = width(), h = height();
    QPainterPath bg;
    bg.addRoundedRect(QRectF(0, 0, w, h), 6, 6);
    p.fillPath(bg, theme::Panel);
    const double duration = timeline()->duration();
    if (duration <= 0)
        return;
    p.setClipPath(bg);

    paintLoop(p, false);
    if (const auto &loop = timeline()->loop()) { // edge handles: flags hanging from the top
        const QColor color = timeline()->loopEnabled() ? theme::Loop : withAlpha(theme::Loop, 110);
        p.setPen(Qt::NoPen);
        p.setBrush(color);
        const double x0 = xOf(loop->first), x1 = xOf(loop->second);
        p.drawPolygon(QPolygonF({QPointF(x0, 0), QPointF(x0 + 8, 0), QPointF(x0, 9)}));
        p.drawPolygon(QPolygonF({QPointF(x1, 0), QPointF(x1 - 8, 0), QPointF(x1, 9)}));
        p.setPen(QPen(color, 1.5));
        p.drawLine(QPointF(x0, 0), QPointF(x0, h));
        p.drawLine(QPointF(x1, 0), QPointF(x1, h));
    }

    const auto [viewStart, viewEnd] = timeline()->view();
    const double pxPerS = w / (viewEnd - viewStart);
    double step = TickSteps[std::size(TickSteps) - 1];
    for (double s : TickSteps)
        if (s * pxPerS >= MinTickPx) {
            step = s;
            break;
        }
    QFont font = p.font();
    font.setPointSizeF(font.pointSizeF() * 0.8);
    p.setFont(font);
    p.setPen(QPen(withAlpha(theme::TextDim, 90), 1));
    const double last = std::min(viewEnd, duration);
    for (long i = long(viewStart / (step / 4)); i <= long(last / (step / 4)); ++i) { // minor ticks
        const double x = xOf(i * step / 4);
        p.drawLine(QPointF(x, h - 4), QPointF(x, h));
    }
    for (long i = long(viewStart / step);; ++i) { // from the tick at or left of the view start
        const double t = i * step;
        if (t > last)
            break;
        const double x = xOf(t);
        p.setPen(QPen(theme::TextDim, 1));
        p.drawLine(QPointF(x, h - 9), QPointF(x, h));
        p.drawText(QRectF(x + 4, 0, 100, h - 5), Qt::AlignVCenter, formatTime(t, step < 1));
    }

    const double x = playheadX();
    p.setPen(Qt::NoPen);
    p.setBrush(withAlpha(theme::Playhead, 60));
    p.drawPolygon(QPolygonF({QPointF(x - 9, 0), QPointF(x + 9, 0), QPointF(x, 14)}));
    p.setBrush(theme::Playhead);
    p.drawPolygon(QPolygonF({QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x, 10)}));
    p.setPen(QPen(theme::Playhead, 1.5));
    p.drawLine(QPointF(x, 0), QPointF(x, h));
}

// ----- BarRuler ----------------------------------------------------------------------------

BarRuler::BarRuler(Timeline *timeline, QWidget *parent) : TimelineWidget(timeline, parent)
{
    setFixedHeight(18);
    setCursor(Qt::ArrowCursor);
    setToolTip(QStringLiteral("Bars (from the beat grid) · click to jump to the start of a bar · drag to loop "
                              "whole bars\nWheel: zoom · middle-drag or Shift+wheel: scroll"));
}

double BarRuler::timeAt(double x) const
{
    return timeline()->xToTime(x, width());
}

void BarRuler::onPress(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton && timeline()->duration() > 0 && !timeline()->downbeats().empty()) {
        m_drag = Drag::Pending;
        m_anchorX = event->position().x();
    }
}

void BarRuler::onMove(QMouseEvent *event)
{
    const double x = event->position().x();
    if (m_drag == Drag::Pending && std::abs(x - m_anchorX) >= DragThresholdPx)
        m_drag = Drag::New;
    if (m_drag == Drag::New) {
        const double a = std::min(timeAt(m_anchorX), timeAt(x)), b = std::max(timeAt(m_anchorX), timeAt(x));
        timeline()->setLoop(timeline()->barStart(a), timeline()->barEnd(b), true, false);
    }
}

void BarRuler::onRelease(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton)
        return;
    const Drag drag = std::exchange(m_drag, Drag::None);
    if (drag == Drag::Pending) {
        clickTime(timeline()->barStart(timeAt(event->position().x())));
    } else if (drag == Drag::New) {
        if (timeline()->loopValid())
            Q_EMIT timeline()->loopCommitted();
        else
            timeline()->clearLoop();
    }
}

void BarRuler::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const int w = width(), h = height();
    QPainterPath bg;
    bg.addRoundedRect(QRectF(0, 0, w, h), 5, 5);
    p.fillPath(bg, theme::LaneBg);
    Timeline *tl = timeline();
    if (tl->duration() <= 0)
        return;
    p.setClipPath(bg);
    paintLoop(p, false);

    const auto [start, end] = tl->view();
    const auto &downs = tl->downbeats();
    const long lo = searchLeft(downs, start), hi = searchLeft(downs, end);
    if (tl->barStride(w) > 1 && hi - lo < w / 4) { // unnumbered bars, while not too dense
        p.setPen(QPen(withAlpha(theme::TextDim, 70), 1));
        for (long i = lo; i < hi; ++i)
            p.drawLine(QPointF(xOf(downs[i]), h - 4), QPointF(xOf(downs[i]), h));
    }
    QFont font = p.font();
    font.setPointSizeF(font.pointSizeF() * 0.75);
    p.setFont(font);
    for (const auto &[number, t] : tl->visibleBars(w)) {
        const double x = xOf(t);
        p.setPen(QPen(theme::TextDim, 1));
        p.drawLine(QPointF(x, 0), QPointF(x, h));
        p.setPen(theme::Text);
        p.drawText(QRectF(x + 3, 0, 60, h), Qt::AlignVCenter, QString::number(number));
    }
    p.setPen(QPen(theme::Playhead, 1.5));
    p.drawLine(QPointF(playheadX(), 0), QPointF(playheadX(), h));
}

} // namespace btg
