#pragma once

// Tracks > Manage cache: see and delete cached separations, set the size limit.

#include "cache.h"
#include "prompts.h"
#include "settings.h"

#include <QDialog>

class QComboBox;
class QLabel;
class QPushButton;
class QTreeWidget;

namespace btg {

class CacheDialog : public QDialog
{
    Q_OBJECT

public:
    // currentDir: stem folder of the open song (marked, never removed by the
    // limit). separationRunning: temporary folders may be in use, so they
    // aren't offered for deletion.
    CacheDialog(QWidget *parent, AppSettings &settings, PromptsPtr prompts, const QString &currentDir = {},
                bool separationRunning = false);

    qint64 freed() const { return m_freed; }
    void refresh();

    // for tests
    QTreeWidget *tree() const { return m_tree; }
    QLabel *summary() const { return m_summary; }
    QLabel *modelLabel() const { return m_modelLabel; }
    QComboBox *limit() const { return m_limit; }
    QPushButton *deleteSelectedButton() const { return m_deleteSelected; }
    QPushButton *deleteAllButton() const { return m_deleteAll; }
    const QStringList &leftovers() const { return m_leftovers; }

private:
    void updateButtons();
    bool confirm(const QString &text);
    void onDeleteSelected();
    void onDeleteAll();
    void onLimitChanged(int index);
    void openFolder();

    AppSettings &m_settings;
    PromptsPtr m_prompts;
    QString m_currentDir;
    bool m_separationRunning;
    qint64 m_freed = 0;
    std::vector<cache::CachedSong> m_songs;
    QStringList m_leftovers;
    QLabel *m_summary, *m_modelLabel;
    QComboBox *m_limit;
    QTreeWidget *m_tree;
    QPushButton *m_deleteSelected, *m_deleteAll;
};

} // namespace btg
