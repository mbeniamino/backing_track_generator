// btg-make-icons DIR: writes the app icon (drawn in code, theme::appIconPixmap)
// as DIR/<n>x<n>/apps/<app id>.png, the hicolor theme layout.
// Run at build time; not installed.

#include "app_info.h"
#include "theme.h"

#include <QDir>
#include <QGuiApplication>
#include <QPixmap>

#include <cstdio>

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: btg-make-icons DIR\n");
        return 2;
    }
    qputenv("QT_QPA_PLATFORM", "offscreen"); // no display needed
    QGuiApplication app(argc, argv);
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
