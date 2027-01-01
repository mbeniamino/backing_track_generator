#include "plugin_window.h"

#include <QTimer>

#include <X11/Xlib.h>
#include <X11/Xutil.h>

namespace btg::live {

struct PluginWindow::X
{
    Display *display = nullptr;
    Window window = 0;
    Atom wmDelete = 0;
};

namespace {
// Plugins' windows come and go on their own: an X error about one of them
// must not end the program, which is Xlib's default.
int ignoreError(Display *, XErrorEvent *)
{
    return 0;
}
} // namespace

bool PluginWindow::available()
{
    static const bool ok = [] {
        Display *d = XOpenDisplay(nullptr);
        if (d)
            XCloseDisplay(d);
        return d != nullptr;
    }();
    return ok;
}

PluginWindow::PluginWindow(const QString &title) : m_x(std::make_unique<X>()), m_timer(new QTimer(this))
{
    m_x->display = XOpenDisplay(nullptr);
    if (!m_x->display)
        return;
    XSetErrorHandler(ignoreError);
    Display *d = m_x->display;
    m_x->window = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, 400, 300, 0, 0, BlackPixel(d, DefaultScreen(d)));
    XSelectInput(d, m_x->window, StructureNotifyMask | SubstructureNotifyMask);
    const QByteArray name = title.toUtf8();
    XStoreName(d, m_x->window, name.constData());
    XChangeProperty(d, m_x->window, XInternAtom(d, "_NET_WM_NAME", False), XInternAtom(d, "UTF8_STRING", False), 8,
                    PropModeReplace, reinterpret_cast<const unsigned char *>(name.constData()), int(name.size()));
    m_x->wmDelete = XInternAtom(d, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(d, m_x->window, &m_x->wmDelete, 1);
    XSync(d, False); // the plugin uses another connection: the window must exist by then
    connect(m_timer, &QTimer::timeout, this, &PluginWindow::poll);
    m_timer->start(33);
}

PluginWindow::~PluginWindow()
{
    if (!m_x->display)
        return;
    XDestroyWindow(m_x->display, m_x->window);
    XCloseDisplay(m_x->display);
}

unsigned long PluginWindow::id() const
{
    return m_x->window;
}

void PluginWindow::resize(int width, int height)
{
    if (!m_x->display || width <= 0 || height <= 0)
        return;
    XResizeWindow(m_x->display, m_x->window, unsigned(width), unsigned(height));
    XFlush(m_x->display);
}

void PluginWindow::show()
{
    if (!m_x->display)
        return;
    Window root, parent, *children = nullptr;
    unsigned count = 0;
    XSync(m_x->display, False);
    if (XQueryTree(m_x->display, m_x->window, &root, &parent, &children, &count) && count > 0) {
        XWindowAttributes a;
        if (XGetWindowAttributes(m_x->display, children[0], &a) && a.width > 1 && a.height > 1)
            XResizeWindow(m_x->display, m_x->window, unsigned(a.width), unsigned(a.height));
        XMapWindow(m_x->display, children[0]);
    }
    if (children)
        XFree(children);
    XMapRaised(m_x->display, m_x->window);
    XFlush(m_x->display);
}

void PluginWindow::poll()
{
    bool close = false;
    while (XPending(m_x->display)) {
        XEvent e;
        XNextEvent(m_x->display, &e);
        if (e.type == ClientMessage && Atom(e.xclient.data.l[0]) == m_x->wmDelete)
            close = true;
    }
    if (close) {
        Q_EMIT closeRequested(); // may delete this
        return;
    }
    if (m_idle)
        m_idle();
}

} // namespace btg::live
