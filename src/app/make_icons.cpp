// btg-make-icons DIR: writes the app icon (drawn in code, theme::appIconPixmap)
// as DIR/<n>x<n>/apps/<app id>.png, the hicolor theme layout.
// btg-make-icons --ico FILE: writes it as a Windows .ico (16 to 256 px, each
// image PNG-compressed, as Windows Vista and later read them).
// Run at build time; not installed.

#include "app_info.h"
#include "theme.h"

#include <QBuffer>
#include <QDir>
#include <QFile>
#include <QGuiApplication>
#include <QPixmap>

#include <cstdio>
#include <cstring>
#include <iterator>

namespace {

void put16(QByteArray &b, int v)
{
    b.append(char(v & 0xff)).append(char((v >> 8) & 0xff));
}

void put32(QByteArray &b, qint64 v)
{
    put16(b, int(v & 0xffff));
    put16(b, int((v >> 16) & 0xffff));
}

int writeIco(const QString &path)
{
    const int sizes[] = {16, 20, 24, 32, 40, 48, 64, 256};
    const int count = int(std::size(sizes));
    QList<QByteArray> images;
    for (int size : sizes) {
        QByteArray png;
        QBuffer buf(&png);
        buf.open(QIODevice::WriteOnly);
        if (!btg::theme::appIconPixmap(size).save(&buf, "PNG"))
            return 1;
        images << png;
    }
    QByteArray ico;
    put16(ico, 0); // reserved
    put16(ico, 1); // type: icon
    put16(ico, count);
    qint64 offset = 6 + 16 * count;
    for (int i = 0; i < count; ++i) {
        ico.append(char(sizes[i] == 256 ? 0 : sizes[i])).append(char(sizes[i] == 256 ? 0 : sizes[i])); // 0 = 256
        ico.append(char(0)).append(char(0)); // no palette, reserved
        put16(ico, 1);  // colour planes
        put16(ico, 32); // bits per pixel
        put32(ico, images[i].size());
        put32(ico, offset);
        offset += images[i].size();
    }
    for (const QByteArray &png : images)
        ico += png;
    QFile f(path);
    return f.open(QIODevice::WriteOnly) && f.write(ico) == ico.size() ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
    const bool ico = argc == 3 && std::strcmp(argv[1], "--ico") == 0;
    if (argc != 2 && !ico) {
        std::fprintf(stderr, "usage: btg-make-icons DIR | --ico FILE\n");
        return 2;
    }
    qputenv("QT_QPA_PLATFORM", "offscreen"); // no display needed
    QGuiApplication app(argc, argv);
    if (ico) {
        if (writeIco(QString::fromLocal8Bit(argv[2])) != 0) {
            std::fprintf(stderr, "btg-make-icons: cannot write %s\n", argv[2]);
            return 1;
        }
        return 0;
    }
    const QDir out(QString::fromLocal8Bit(argv[1]));
    for (int size : {16, 22, 24, 32, 48, 64, 128, 256, 512}) {
        const QString dir = QStringLiteral("%1x%1/apps").arg(size);
        if (!out.mkpath(dir) ||
            !btg::theme::appIconPixmap(size).save(out.filePath(dir + QLatin1Char('/') + btg::AppId + QStringLiteral(".png")), "PNG")) {
            std::fprintf(stderr, "btg-make-icons: cannot write %s\n", qPrintable(out.filePath(dir)));
            return 1;
        }
    }
    return 0;
}
