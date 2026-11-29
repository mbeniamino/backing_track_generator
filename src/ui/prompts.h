#pragma once

// File dialogs and message boxes, behind one interface so that tests can
// script the answers.

#include <QFileDialog>
#include <QMessageBox>
#include <QString>

#include <memory>
#include <utility>

namespace btg {

class Prompts
{
public:
    virtual ~Prompts() = default;

    virtual QString openFile(QWidget *parent, const QString &caption, const QString &dir, const QString &filter);
    // (path, selected filter); empty path: cancelled
    virtual std::pair<QString, QString> saveFile(QWidget *parent, const QString &caption, const QString &dir,
                                                 const QString &filter, QFileDialog::Options options = {});
    virtual QMessageBox::StandardButton question(QWidget *parent, const QString &title, const QString &text,
                                                 QMessageBox::StandardButtons buttons = QMessageBox::Yes | QMessageBox::No,
                                                 QMessageBox::StandardButton defaultButton = QMessageBox::NoButton);
    virtual void critical(QWidget *parent, const QString &title, const QString &text);
    virtual void warning(QWidget *parent, const QString &title, const QString &text);
    virtual void information(QWidget *parent, const QString &title, const QString &text);
};

using PromptsPtr = std::shared_ptr<Prompts>;

} // namespace btg
