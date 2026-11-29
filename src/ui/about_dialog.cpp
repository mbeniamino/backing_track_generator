#include "about_dialog.h"

#include "app_info.h"
#include "theme.h"

#include <QDialogButtonBox>
#include <QFile>
#include <QHBoxLayout>
#include <QLabel>
#include <QTabWidget>
#include <QTextBrowser>
#include <QVBoxLayout>

namespace btg {

namespace {

QString resource(const char *name)
{
    QFile f(QStringLiteral(":/btg/") + QLatin1String(name));
    return f.open(QIODevice::ReadOnly) ? QString::fromUtf8(f.readAll()) : QString();
}

} // namespace

QString AboutDialog::version()
{
    return QStringLiteral(BTG_VERSION);
}

QString AboutDialog::licenseText()
{
    return resource("LICENSE");
}

QString AboutDialog::noticesText()
{
    return resource("THIRD_PARTY_NOTICES.md");
}

AboutDialog::AboutDialog(QWidget *parent) : QDialog(parent)
{
    setWindowTitle(QStringLiteral("About %1").arg(AppName));
    resize(720, 560);

    auto *icon = new QLabel;
    icon->setPixmap(theme::appIconPixmap(96));
    auto *text = new QLabel(QStringLiteral(
        "<h2>%1 %2</h2>"
        "<p>Turns a song into a backing track: separates it into instrument and voice tracks "
        "(Demucs), lets you mute, solo, loop, transpose them and change their speed, with a "
        "metronome that follows the song's beats (beat_this).</p>"
        "<p>MIT License. It includes code from demucs.cpp and a port of beat_this (both MIT), "
        "and uses Eigen, Qt, libsndfile and PortAudio: see the notices below.</p>")
                                .arg(AppName.toHtmlEscaped(), version()));
    text->setWordWrap(true);
    text->setTextFormat(Qt::RichText);
    auto *head = new QHBoxLayout;
    head->addWidget(icon, 0, Qt::AlignTop);
    head->addWidget(text, 1);

    auto *tabs = new QTabWidget;
    m_notices = new QTextBrowser;
    m_notices->setOpenExternalLinks(true);
    m_notices->setMarkdown(noticesText());
    tabs->addTab(m_notices, QStringLiteral("Third-party notices"));
    auto *license = new QTextBrowser;
    license->setPlainText(licenseText());
    tabs->addTab(license, QStringLiteral("License"));

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);

    auto *layout = new QVBoxLayout(this);
    layout->addLayout(head);
    layout->addWidget(tabs, 1);
    layout->addWidget(buttons);
}

} // namespace btg
