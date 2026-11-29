// Benji's Backing Track Generator: backing-track-generator [audio file | project]

#include "app_info.h"
#include "main_window.h"
#include "theme.h"

#include <QApplication>
#include <QTimer>

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName(btg::AppName);
    QApplication::setApplicationVersion(QStringLiteral(BTG_VERSION));
    QApplication::setDesktopFileName(btg::AppId); // the .desktop file: window icon on Wayland
    QApplication::setWindowIcon(btg::theme::appIcon());
    btg::theme::applyTheme(app);
    btg::MainWindow window;
    window.show();
    const QStringList args = QApplication::arguments().mid(1);
    if (!args.isEmpty())
        QTimer::singleShot(0, &window, [&window, path = args.first()] { window.openPath(path); });
    return QApplication::exec();
}
