#include "theme.h"

#include <QMap>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QStyleFactory>

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace btg::theme {

namespace {

const QMap<QString, QColor> &stemColors()
{
    static const QMap<QString, QColor> colors{
        {QStringLiteral("metronome"), QColor(0xd8, 0xdc, 0xe8)}, {QStringLiteral("vocals"), QColor(0xff, 0x5c, 0x8a)},
        {QStringLiteral("guitar"), QColor(0xff, 0x9f, 0x43)},    {QStringLiteral("piano"), QColor(0xff, 0xd9, 0x3d)},
        {QStringLiteral("other"), QColor(0x2e, 0xe6, 0xc5)},     {QStringLiteral("bass"), QColor(0x4d, 0xa3, 0xff)},
        {QStringLiteral("drums"), QColor(0xb0, 0x6b, 0xff)},
    };
    return colors;
}

const QColor ExtraColors[] = {QColor(0x5c, 0xe1, 0xe6), QColor(0xff, 0x6b, 0x6b), QColor(0xa3, 0xe6, 0x35),
                              QColor(0xf4, 0x72, 0xb6), QColor(0x60, 0xa5, 0xfa), QColor(0xfb, 0xbf, 0x24)};

QString n(const QColor &c)
{
    return c.name();
}

QString styleSheet()
{
    const QString mono = QStringLiteral(
        "\"JetBrains Mono\", \"Fira Code\", \"DejaVu Sans Mono\", \"Cascadia Mono\", Consolas, monospace");
    return QStringLiteral(R"(
QMainWindow, QDialog { background: %1; }
QWidget { color: %2; }
QToolTip { background: %3; color: %2; border: 1px solid %4; padding: 4px 6px; border-radius: 4px; }

QMenuBar { background: %3; border-bottom: 1px solid %4; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: %5; border-radius: 4px; }
QMenu { background: %3; border: 1px solid %4; padding: 4px; }
QMenu::item { padding: 5px 24px 5px 12px; border-radius: 4px; }
QMenu::item:selected { background: %6; }
QMenu::item:disabled { color: %7; }
QMenu::separator { height: 1px; background: %4; margin: 4px 8px; }

QToolBar { background: %3; border: none; border-bottom: 1px solid %4; padding: 6px 8px; spacing: 6px; }
QToolBar::separator { width: 1px; background: %4; margin: 4px 6px; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 5px; }
QToolButton:hover { background: %5; border-color: %4; }
QToolButton:pressed { background: %4; }
QToolButton:checked { background: %8; border-color: %9; }

QLabel#timeDisplay { font-family: %10; font-size: 20pt; font-weight: 600; color: %2; background: #0b0c10;
    border: 1px solid %4; border-radius: 8px; padding: 2px 12px; }
QLabel#loopDisplay { font-family: "DejaVu Sans Mono", Consolas, monospace; color: %9; padding: 0 6px; }
QLabel#beatDisplay { font-family: "DejaVu Sans Mono", Consolas, monospace; color: %2; padding: 0 6px; }
QLabel#toolbarCaption { color: %7; font-size: 8pt; font-weight: 600; letter-spacing: 1px; padding-left: 4px; }
QLabel#placeholder { color: %7; font-size: 15pt; }

QAbstractSpinBox { background: #0b0c10; border: 1px solid %4; border-radius: 6px; padding: 4px 6px; min-width: 56px;
           font-size: 11pt; font-weight: 700; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 0px; height: 0px; border: none; image: none; }
QToolButton#stepButton { font-size: 13pt; font-weight: 700; min-width: 26px; max-width: 26px; min-height: 26px;
    padding: 0; background: %5; border: 1px solid %4; }
QToolButton#stepButton:hover { border-color: %11; }

QStatusBar { background: %3; border-top: 1px solid %4; color: %7; }
QStatusBar::item { border: none; }
QProgressBar { background: #0b0c10; border: 1px solid %4; border-radius: 5px; height: 10px; text-align: center;
               font-size: 8pt; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 %11, stop:1 #2ee6c5);
                      border-radius: 4px; }

QPushButton { background: %5; border: 1px solid %4; border-radius: 6px; padding: 5px 14px; }
QPushButton:hover { border-color: %11; }
QPushButton:default { border-color: %11; }
QPushButton:disabled { color: %12; background: %3; border-color: %3; }
)")
        .arg(n(Bg), n(Text), n(Panel), n(Border), n(Raised), rgba(Accent, 70), n(TextDim), rgba(Loop, 50), n(Loop))
        .arg(mono, n(Accent), n(TextDim.darker(140)));
}

void drawIcon(QPainter &p, const QString &kind, const QColor &c)
{
    const QPen pen(c, 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    if (kind == QLatin1String("play")) {
        QPainterPath path(QPointF(8, 5));
        path.lineTo(19, 12);
        path.lineTo(8, 19);
        path.closeSubpath();
        p.setPen(QPen(c, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.setBrush(c);
        p.drawPath(path);
    } else if (kind == QLatin1String("pause")) {
        p.setPen(Qt::NoPen);
        p.setBrush(c);
        p.drawRoundedRect(QRectF(6.5, 5, 4, 14), 1.2, 1.2);
        p.drawRoundedRect(QRectF(13.5, 5, 4, 14), 1.2, 1.2);
    } else if (kind == QLatin1String("stop")) {
        p.setPen(Qt::NoPen);
        p.setBrush(c);
        p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2);
    } else if (kind == QLatin1String("start")) { // go to beginning: a bar and a left-pointing triangle
        p.setPen(Qt::NoPen);
        p.setBrush(c);
        p.drawRoundedRect(QRectF(5, 6, 2.6, 12), 1, 1);
        QPainterPath path(QPointF(19, 6));
        path.lineTo(9, 12);
        path.lineTo(19, 18);
        path.closeSubpath();
        p.drawPath(path);
    } else if (kind == QLatin1String("loop")) {
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        p.drawArc(QRectF(4, 5, 16, 14), 20 * 16, 140 * 16);
        p.drawArc(QRectF(4, 5, 16, 14), 200 * 16, 140 * 16);
        for (double angle : {20.0, 200.0}) { // arrowheads at the ends of the arcs
            const double a = angle * std::numbers::pi / 180, direction = -1;
            const double x = 12 + 8 * std::cos(a), y = 12 - 7 * std::sin(a);
            const double tx = -std::sin(a) * direction, ty = -std::cos(a) * direction;
            const double nx = -ty, ny = tx;
            p.drawLine(QPointF(x, y), QPointF(x + 3.2 * (tx + nx), y + 3.2 * (ty + ny)));
            p.drawLine(QPointF(x, y), QPointF(x + 3.2 * (tx - nx), y + 3.2 * (ty - ny)));
        }
    } else if (kind == QLatin1String("open")) {
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        QPainterPath path(QPointF(3, 18));
        for (auto [x, y] : {std::pair{3, 6}, {9, 6}, {11, 8}, {19, 8}, {19, 10}})
            path.lineTo(x, y);
        path.moveTo(3, 18);
        path.lineTo(6, 11);
        path.lineTo(21, 11);
        path.lineTo(18, 18);
        path.closeSubpath();
        p.drawPath(path);
    } else if (kind == QLatin1String("save")) {
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        QPainterPath path(QPointF(5, 4));
        for (auto [x, y] : {std::pair{16, 4}, {20, 8}, {20, 20}, {4, 20}, {4, 5}})
            path.lineTo(x, y);
        p.drawPath(path);
        p.drawRect(QRectF(8, 4, 7, 5));
        p.drawRect(QRectF(7.5, 13, 9, 7));
    } else if (kind == QLatin1String("metronome")) { // a metronome body with its pendulum
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        QPainterPath body(QPointF(8, 4));
        for (auto [x, y] : {std::pair{16, 4}, {20, 20}, {4, 20}})
            body.lineTo(x, y);
        body.closeSubpath();
        p.drawPath(body);
        p.drawLine(QPointF(6, 16), QPointF(18, 16));
        p.drawLine(QPointF(12, 16), QPointF(17, 6));
        p.setBrush(c);
        p.drawEllipse(QPointF(15.5, 9), 1.6, 1.6);
    } else if (kind == QLatin1String("split")) { // one waveform line fanning out into three
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        p.drawLine(QPointF(3, 12), QPointF(9, 12));
        for (double y : {5.0, 12.0, 19.0}) {
            QPainterPath path(QPointF(9, 12));
            path.cubicTo(QPointF(13, 12), QPointF(13, y), QPointF(17, y));
            p.drawPath(path);
            p.drawEllipse(QPointF(19, y), 1.6, 1.6);
        }
    } else {
        throw std::invalid_argument("unknown icon");
    }
}

} // namespace

QColor trackColor(const QString &name, int index)
{
    return stemColors().value(name.toLower(), ExtraColors[index % 6]);
}

QString rgba(const QColor &c, int alpha)
{
    return QStringLiteral("rgba(%1, %2, %3, %4)").arg(c.red()).arg(c.green()).arg(c.blue()).arg(alpha);
}

void applyTheme(QApplication &app)
{
    app.setStyle(QStyleFactory::create(QStringLiteral("Fusion")));
    QPalette pal;
    const std::pair<QPalette::ColorRole, QColor> roles[] = {
        {QPalette::Window, Bg},        {QPalette::WindowText, Text},     {QPalette::Base, LaneBg},
        {QPalette::AlternateBase, Panel}, {QPalette::Text, Text},       {QPalette::Button, Raised},
        {QPalette::ButtonText, Text},  {QPalette::Highlight, Accent},   {QPalette::HighlightedText, Qt::white},
        {QPalette::ToolTipBase, Panel}, {QPalette::ToolTipText, Text},  {QPalette::PlaceholderText, TextDim},
        {QPalette::Mid, Border},
    };
    for (const auto &[role, color] : roles)
        pal.setColor(role, color);
    for (QPalette::ColorRole role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText})
        pal.setColor(QPalette::Disabled, role, TextDim.darker(130));
    app.setPalette(pal);
    app.setStyleSheet(styleSheet());
}

QIcon icon(const QString &kind, const QColor &color, int size)
{
    QIcon ic;
    for (auto [mode, c] : {std::pair{QIcon::Normal, color}, {QIcon::Disabled, TextDim.darker(150)}}) {
        QPixmap pm(size, size);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        p.setRenderHint(QPainter::Antialiasing);
        p.scale(size / 24.0, size / 24.0); // draw on a 24x24 grid
        drawIcon(p, kind, c);
        p.end();
        ic.addPixmap(pm, mode);
    }
    return ic;
}

QPixmap appIconPixmap(int size)
{
    QPixmap pm(size, size);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing);
    p.scale(size / 24.0, size / 24.0);
    p.setPen(QPen(Accent, 0.6));
    p.setBrush(Panel);
    p.drawRoundedRect(QRectF(0.5, 0.5, 23, 23), 5, 5);
    const double width = size >= 32 ? 2.4 : 3.0; // thicker lines stay visible when tiny
    p.setPen(QPen(Text, width, Qt::SolidLine, Qt::RoundCap));
    p.setBrush(Qt::NoBrush);
    p.drawLine(QPointF(4, 12), QPointF(9, 12));
    for (auto [y, name] : {std::pair{6.0, "vocals"}, {12.0, "guitar"}, {18.0, "bass"}}) {
        const QColor color = stemColors().value(QString::fromLatin1(name));
        p.setPen(QPen(color, width, Qt::SolidLine, Qt::RoundCap));
        QPainterPath path(QPointF(9, 12));
        path.cubicTo(QPointF(13, 12), QPointF(13, y), QPointF(17, y));
        p.drawPath(path);
        p.setPen(Qt::NoPen);
        p.setBrush(color);
        p.drawEllipse(QPointF(19, y), 1.9, 1.9);
        p.setBrush(Qt::NoBrush);
    }
    p.end();
    return pm;
}

QIcon appIcon()
{
    QIcon ic;
    for (int size : {16, 24, 32, 48, 64, 128, 256})
        ic.addPixmap(appIconPixmap(size));
    return ic;
}

} // namespace btg::theme
