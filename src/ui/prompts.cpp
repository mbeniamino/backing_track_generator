#include "prompts.h"

namespace btg {

QString Prompts::openFile(QWidget *parent, const QString &caption, const QString &dir, const QString &filter)
{
    return QFileDialog::getOpenFileName(parent, caption, dir, filter);
}

std::pair<QString, QString> Prompts::saveFile(QWidget *parent, const QString &caption, const QString &dir,
                                              const QString &filter, QFileDialog::Options options)
{
    QString selected;
    const QString path = QFileDialog::getSaveFileName(parent, caption, dir, filter, &selected, options);
    return {path, selected};
}

QMessageBox::StandardButton Prompts::question(QWidget *parent, const QString &title, const QString &text,
                                              QMessageBox::StandardButtons buttons,
                                              QMessageBox::StandardButton defaultButton)
{
    return QMessageBox::question(parent, title, text, buttons, defaultButton);
}

void Prompts::critical(QWidget *parent, const QString &title, const QString &text)
{
    QMessageBox::critical(parent, title, text);
}

void Prompts::warning(QWidget *parent, const QString &title, const QString &text)
{
    QMessageBox::warning(parent, title, text);
}

void Prompts::information(QWidget *parent, const QString &title, const QString &text)
{
    QMessageBox::information(parent, title, text);
}

} // namespace btg
