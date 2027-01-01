#pragma once

// A plain X11 window for a plugin's own interface (they draw in a window of
// the host's). Independent of Qt's platform: on Wayland it uses XWayland.

#include <QObject>
#include <QString>

#include <functional>
#include <memory>

class QTimer;

namespace btg::live {

class PluginWindow : public QObject
{
    Q_OBJECT

public:
    explicit PluginWindow(const QString &title);
    ~PluginWindow() override;

    static bool available(); // is there an X server?
    unsigned long id() const; // the X11 window; 0: couldn't be opened
    void resize(int width, int height);
    void show(); // at the size of the plugin's window inside it
    void setIdle(std::function<void()> idle) { m_idle = std::move(idle); } // ~30 times a second

Q_SIGNALS:
    void closeRequested(); // by the user

private:
    void poll();

    struct X;
    std::unique_ptr<X> m_x;
    QTimer *m_timer;
    std::function<void()> m_idle;
};

} // namespace btg::live
