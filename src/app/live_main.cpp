// Benji's Live Backing Track: backing-track-live [--start]

#include "app_info.h"
#include "live_window.h"
#include "theme.h"

#include <QApplication>
#include <QSocketNotifier>
#include <QTimer>

#include <csignal>
#include <sys/socket.h>
#include <unistd.h>

namespace {
int signalPipe[2];
}

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName(btg::live::AppName);
    QApplication::setApplicationVersion(QStringLiteral(BTG_VERSION));
    QApplication::setDesktopFileName(btg::AppId + QStringLiteral(".live"));
    QApplication::setWindowIcon(btg::theme::appIcon());
    btg::theme::applyTheme(app);

    btg::live::LiveWindow window;
    window.show();
    if (QApplication::arguments().contains(QStringLiteral("--start")))
        QTimer::singleShot(0, &window, &btg::live::LiveWindow::start);

    // Ctrl+C, logout, kill: close properly, giving the default output back.
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, signalPipe) == 0) {
        auto *notifier = new QSocketNotifier(signalPipe[1], QSocketNotifier::Read, &app);
        QObject::connect(notifier, &QSocketNotifier::activated, &window, [&window] { window.close(); });
        for (int s : {SIGINT, SIGTERM, SIGHUP})
            std::signal(s, [](int) { [[maybe_unused]] const auto n = write(signalPipe[0], "x", 1); });
    }
    return QApplication::exec();
}
