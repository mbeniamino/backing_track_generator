#include "track_lane.h"

#include "theme.h"

#include <QApplication>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace btg {

float dbToGain(int db)
{
    return db <= GainMinDb ? 0.0f : float(std::pow(10.0, db / 20.0));
}

int gainToDb(float gain)
{
    if (gain <= 0)
        return GainMinDb;
    return int(std::nearbyint(std::clamp(20 * std::log10(double(gain)), double(GainMinDb), double(GainMaxDb))));
}

QString formatDb(int db)
{
    if (db <= GainMinDb)
        return QStringLiteral("−∞ dB");
    if (db == 0)
        return QStringLiteral("0 dB");
    return QStringLiteral("%1%2 dB").arg(db > 0 ? QStringLiteral("+") : QString()).arg(db);
}

QImage rasterizeWaveform(const std::vector<float> &top, const std::vector<float> &bottom, int height,
                         const QColor &edge, const QColor &core)
{
    const int width = int(top.size());
    QImage image(std::max(width, 1), std::max(height, 1), QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    auto premul = [](const QColor &c) {
        const float a = c.alpha() / 255.0f;
        return std::array<float, 4>{c.blue() * a, c.green() * a, c.red() * a, float(c.alpha())}; // BGRA
    };
    const auto e = premul(edge), k = premul(core);
    for (int row = 0; row < height; ++row) {
        const float t = std::abs((row + 0.5f) / (height / 2.0f) - 1.0f); // 0 in the middle, 1 at the edges
        std::array<float, 4> g;
        for (int c = 0; c < 4; ++c)
            g[c] = k[c] * (1 - t) + e[c] * t;
        uchar *line = image.scanLine(row);
        for (int x = 0; x < width; ++x) {
            const float coverage = std::clamp(std::min(row + 1.0f, bottom[x]) - std::max(float(row), top[x]), 0.0f, 1.0f);
            if (coverage <= 0)
                continue;
            for (int c = 0; c < 4; ++c)
                line[4 * x + c] = uchar(coverage * g[c] + 0.5f);
        }
    }
    return image;
}

// ----- WaveformView ------------------------------------------------------------------

WaveformView::WaveformView(Timeline *timeline, const AudioBuffer &data, const QColor &color, QWidget *parent)
    : TimelineWidget(timeline, parent), m_peaks(computePeaks(data)), m_color(color)
{
    m_referencePeak = peak();
    setMinimumHeight(56);
}

float WaveformView::peak() const
{
    float p = 0;
    for (const Peak &pk : m_peaks)
        p = std::max({p, std::abs(pk.min), std::abs(pk.max)});
    return p;
}

void WaveformView::setReferencePeak(float peak)
{
    m_referencePeak = peak;
    invalidate();
}

void WaveformView::setActive(bool active)
{
    if (active != m_active) {
        m_active = active;
        invalidate();
    }
}

void WaveformView::setGain(float gain)
{
    if (gain != m_gain) {
        m_gain = gain;
        invalidate();
    }
}

void WaveformView::invalidate()
{
    m_cache.reset();
    update();
}

void WaveformView::resizeEvent(QResizeEvent *event)
{
    m_cache.reset();
    TimelineWidget::resizeEvent(event);
}

QPixmap WaveformView::renderCache()
{
    const qreal dpr = devicePixelRatioF();
    const int w = std::max(int(width() * dpr), 1), h = std::max(int(height() * dpr), 1);
    QPixmap pm(w, h);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing);
    QPainterPath clip;
    clip.addRoundedRect(QRectF(0, 0, w, h), Corner * dpr, Corner * dpr);
    p.fillPath(clip, theme::LaneBg);
    p.setClipPath(clip);
    p.save();
    p.scale(dpr, dpr);
    paintGrid(p); // behind the waveform
    p.restore();

    const QColor color = m_active ? m_color : theme::Inactive;
    const double mid = h / 2.0;
    QColor centre = color;
    centre.setAlpha(45);
    p.setPen(QPen(centre, dpr));
    p.drawLine(QLineF(0, mid, w, mid));

    const double duration = timeline()->duration();
    const auto [start, end] = timeline()->view();
    const std::vector<Peak> cols =
        duration > 0 ? resamplePeaks(m_peaks, w, start / duration, end / duration) : resamplePeaks(m_peaks, w);
    const double scale = (h / 2.0 - 2 * dpr) / std::max(double(m_referencePeak), 1e-6) * 0.95 * m_gain;
    std::vector<float> top(w), bottom(w);
    for (int x = 0; x < w; ++x) {
        top[x] = float(std::clamp(mid - cols[x].max * scale, 0.0, double(h)));
        bottom[x] = float(std::clamp(mid - cols[x].min * scale, 0.0, double(h)));
        bottom[x] = std::max(bottom[x], top[x] + float(0.6 * dpr)); // silent stretches still show a hairline
    }
    QColor edge = color.lighter(135), core = color;
    core.setAlpha(m_active ? 235 : 140);
    edge.setAlpha(m_active ? 255 : 150);
    if (timeline()->zoomed()) {
        // Zooming and scrolling re-render often: the fast coverage rasteriser.
        p.drawImage(0, 0, rasterizeWaveform(top, bottom, h, edge, core));
    } else {
        // The whole song: re-rendered rarely, so the smoother polygon is affordable.
        QPolygonF shape;
        shape.reserve(2 * w);
        for (int x = 0; x < w; ++x)
            shape << QPointF(x + 0.5, top[x]);
        for (int x = w - 1; x >= 0; --x)
            shape << QPointF(x + 0.5, bottom[x]);
        QLinearGradient grad(0, 0, 0, h);
        grad.setColorAt(0.0, edge);
        grad.setColorAt(0.5, core);
        grad.setColorAt(1.0, edge);
        p.setPen(Qt::NoPen);
        p.setBrush(grad);
        p.drawPolygon(shape);
    }
    p.end();
    pm.setDevicePixelRatio(dpr);
    return pm;
}

static void paintPlayhead(QPainter &p, double x, double height)
{
    QColor glow = theme::Playhead;
    glow.setAlpha(50);
    p.setPen(QPen(glow, 5));
    p.drawLine(QLineF(x, 0, x, height));
    p.setPen(QPen(theme::Playhead, 1.5));
    p.drawLine(QLineF(x, 0, x, height));
}

void WaveformView::paintEvent(QPaintEvent *)
{
    if (!m_cache)
        m_cache = renderCache();
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.drawPixmap(0, 0, *m_cache);
    paintLoop(p);
    paintPlayhead(p, playheadX(), height());
}

// ----- VolumeSlider ---------------------------------------------------------------------

VolumeSlider::VolumeSlider(const QColor &color) : QSlider(Qt::Horizontal)
{
    setRange(GainMinDb, GainMaxDb);
    setValue(0);
    setPageStep(3);
    setFocusPolicy(Qt::NoFocus);
    setToolTip(QStringLiteral("Volume (double-click: 0 dB)"));
    setStyleSheet(QStringLiteral(R"(
QSlider { min-height: 18px; }
QSlider::groove:horizontal { height: 4px; background: %1; border-radius: 2px; }
QSlider::sub-page:horizontal { background: %2; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; height: 12px; margin: -5px 0; border-radius: 6px;
                             background: #f4f5f8; border: 2px solid %2; }
QSlider::handle:horizontal:hover { background: #ffffff; }
)")
                      .arg(theme::Border.name(), color.name()));
}

void VolumeSlider::mouseDoubleClickEvent(QMouseEvent *event)
{
    setValue(0);
    event->accept();
}

// ----- TrackLane ------------------------------------------------------------------------------

static QToolButton *toggleButton(const QString &text, const QColor &color, const QString &tooltip)
{
    auto *b = new QToolButton;
    b->setText(text);
    b->setCheckable(true);
    b->setToolTip(tooltip);
    b->setFocusPolicy(Qt::NoFocus); // keep Space for play/pause
    b->setStyleSheet(QStringLiteral(R"(
QToolButton { font-weight: 700; font-size: 9pt; min-width: 26px; max-width: 26px; min-height: 22px;
              border: 1px solid %1; border-radius: 6px; background: %2; color: %3; padding: 0; }
QToolButton:hover { border-color: %4; color: %5; }
QToolButton:checked { background: %4; color: #111; border-color: %4; }
)")
                         .arg(theme::Border.name(), theme::Raised.name(), theme::TextDim.name(), color.name(),
                              theme::Text.name()));
    return b;
}

TrackLane::TrackLane(Timeline *timeline, const QString &name, const AudioBuffer &data, const QColor &color,
                     QWidget *parent)
    : QWidget(parent)
{
    auto *header = new QFrame;
    header->setObjectName(QStringLiteral("trackHeader"));
    header->setFixedWidth(HeaderWidth);
    header->setStyleSheet(QStringLiteral("QFrame#trackHeader { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                                         "stop:0 %1, stop:0.6 %2); border: 1px solid %3; border-left: 4px solid %4; "
                                         "border-radius: %5px; }")
                              .arg(theme::rgba(color, 38), theme::Panel.name(), theme::Border.name(), color.name())
                              .arg(Corner));
    auto *hl = new QVBoxLayout(header);
    hl->setContentsMargins(10, 6, 10, 6);
    hl->setSpacing(4);

    auto *title = new QLabel(name.left(1).toUpper() + name.mid(1));
    title->setToolTip(name);
    title->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 11pt; color: %1; background: transparent; "
                                        "border: none;")
                             .arg(color.name()));
    hl->addWidget(title);

    m_mute = toggleButton(QStringLiteral("M"), theme::Mute, QStringLiteral("Mute"));
    m_solo = toggleButton(QStringLiteral("S"), theme::Solo, QStringLiteral("Solo (Ctrl+click: solo only this track)"));
    connect(m_mute, &QToolButton::toggled, this, &TrackLane::muteToggled);
    connect(m_solo, &QToolButton::toggled, this, [this](bool checked) {
        Q_EMIT soloToggled(checked, bool(QApplication::keyboardModifiers() & Qt::ControlModifier));
    });
    m_gainLabel = new QLabel(formatDb(0));
    m_gainLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    m_gainLabel->setStyleSheet(QStringLiteral("color: %1; font-size: 8pt; background: transparent; border: none;")
                                   .arg(theme::TextDim.name()));
    auto *row = new QHBoxLayout;
    row->setSpacing(4);
    row->addWidget(m_mute);
    row->addWidget(m_solo);
    row->addStretch();
    row->addWidget(m_gainLabel);
    hl->addLayout(row);

    m_volume = new VolumeSlider(color);
    connect(m_volume, &QSlider::valueChanged, this, [this](int db) {
        m_gainLabel->setText(formatDb(db));
        const float gain = dbToGain(db);
        m_waveform->setGain(gain);
        Q_EMIT gainChanged(gain);
    });
    hl->addWidget(m_volume);
    hl->addStretch();

    m_waveform = new WaveformView(timeline, data, color);

    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(LaneGap);
    layout->addWidget(header);
    layout->addWidget(m_waveform, 1);
}

void TrackLane::setState(bool mute, bool solo, bool audible, std::optional<float> gain)
{
    for (auto [button, value] : {std::pair{m_mute, mute}, {m_solo, solo}}) {
        const QSignalBlocker block(button);
        button->setChecked(value);
    }
    if (gain) {
        const int db = gainToDb(*gain);
        {
            const QSignalBlocker block(m_volume);
            m_volume->setValue(db);
        }
        m_gainLabel->setText(formatDb(db));
        m_waveform->setGain(*gain);
    }
    m_waveform->setActive(audible);
}

} // namespace btg
