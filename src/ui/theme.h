#pragma once

// Visual theme: dark palette, per-track colors, stylesheet and vector icons.

#include <QApplication>
#include <QColor>
#include <QIcon>
#include <QPixmap>
#include <QString>

namespace btg::theme {

inline const QColor Bg{0x10, 0x11, 0x16}; // window
inline const QColor Panel{0x18, 0x1a, 0x21}; // toolbars, headers
inline const QColor LaneBg{0x13, 0x15, 0x1b}; // behind waveforms
inline const QColor Raised{0x22, 0x25, 0x2e}; // buttons
inline const QColor Border{0x2a, 0x2e, 0x39};
inline const QColor Text{0xe7, 0xe9, 0xf0};
inline const QColor TextDim{0x8a, 0x90, 0xa2};
inline const QColor Accent{0x8b, 0x6c, 0xff}; // violet
inline const QColor Playhead{0xff, 0xff, 0xff};
inline const QColor Loop{0xff, 0xb0, 0x20}; // amber
inline const QColor Mute{0xff, 0xb0, 0x20};
inline const QColor Solo{0x3d, 0xdc, 0x97};
inline const QColor Inactive{0x4a, 0x4f, 0x5c};

// Each stem has its own color; other names cycle through extras.
QColor trackColor(const QString &name, int index);
QString rgba(const QColor &c, int alpha);

// Fusion style with a dark palette (consistent whatever the desktop theme).
void applyTheme(QApplication &app);

// Simple vector icons drawn in code: play, pause, stop, start, loop, open, save,
// metronome, split.
QIcon icon(const QString &kind, const QColor &color = Text, int size = 48);

// The app icon: one line fanning out into colored stems, on a dark tile.
QPixmap appIconPixmap(int size);
QIcon appIcon();

} // namespace btg::theme
