#pragma once

#include <QDialog>

class QTextBrowser;

namespace btg {

// The program's version and purpose, its license, and the third-party notices
// (embedded in the binary: they must accompany it).
class AboutDialog : public QDialog
{
    Q_OBJECT

public:
    explicit AboutDialog(QWidget *parent = nullptr);
    QTextBrowser *notices() const { return m_notices; }

    static QString version();
    // The embedded LICENSE and THIRD_PARTY_NOTICES.md.
    static QString licenseText();
    static QString noticesText();

private:
    QTextBrowser *m_notices;
};

} // namespace btg
