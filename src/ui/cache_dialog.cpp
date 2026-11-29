#include "cache_dialog.h"

#include "fsutil.h"
#include "model_files.h"
#include "stem_cache.h"
#include "theme.h"

#include <QComboBox>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>

namespace btg {

namespace {

constexpr int PathRole = Qt::UserRole;

QString limitText(std::optional<qint64> v)
{
    return v ? cache::formatSize(*v) : QStringLiteral("No limit");
}

QVariant limitData(std::optional<qint64> v)
{
    return v ? QVariant(*v) : QVariant(QStringLiteral("none"));
}

std::optional<qint64> limitFromData(const QVariant &d)
{
    if (d.toString() == QLatin1String("none"))
        return std::nullopt;
    return d.toLongLong();
}

QString plural(qsizetype n, const char *word)
{
    return QStringLiteral("%1 %2%3").arg(n).arg(QLatin1String(word)).arg(n == 1 ? QString() : QStringLiteral("s"));
}

} // namespace

CacheDialog::CacheDialog(QWidget *parent, AppSettings &settings, PromptsPtr prompts, const QString &currentDir,
                         bool separationRunning)
    : QDialog(parent), m_settings(settings), m_prompts(std::move(prompts)),
      m_currentDir(currentDir.isEmpty() ? QString() : QFileInfo(currentDir).absoluteFilePath()),
      m_separationRunning(separationRunning)
{
    setWindowTitle(QStringLiteral("Manage cache"));
    resize(760, 480);
    const QString dim = QStringLiteral("color: %1;").arg(theme::TextDim.name());

    auto *title = new QLabel(QStringLiteral("Separated songs"));
    title->setStyleSheet(QStringLiteral("font-size: 13pt; font-weight: 700;"));
    auto *explain = new QLabel(QStringLiteral(
        "Separating a song takes a while, so its tracks are kept here and reopening it is instant. Deleting only "
        "frees space: the song is separated again next time it is opened. Saved projects have their own copy of "
        "the tracks and are not affected."));
    explain->setWordWrap(true);
    explain->setStyleSheet(dim);
    m_summary = new QLabel;

    m_limit = new QComboBox;
    std::vector<std::optional<qint64>> choices = CacheLimitChoices;
    const std::optional<qint64> current = m_settings.cacheLimit();
    if (std::find(choices.begin(), choices.end(), current) == choices.end()) { // set by hand in settings.ini
        choices.push_back(current);
        std::sort(choices.begin(), choices.end(), [](auto a, auto b) { return a.value_or(-1) < b.value_or(-1); });
    }
    for (const auto &v : choices)
        m_limit->addItem(limitText(v), limitData(v));
    m_limit->setCurrentIndex(m_limit->findData(limitData(current)));
    connect(m_limit, &QComboBox::currentIndexChanged, this, &CacheDialog::onLimitChanged);
    auto *limitHint = new QLabel(QStringLiteral("When a new song is separated and the cache is over the limit, the "
                                                "songs not used for the longest time are removed (never the open song)."));
    limitHint->setWordWrap(true);
    limitHint->setStyleSheet(dim);
    auto *limitRow = new QHBoxLayout;
    limitRow->addWidget(new QLabel(QStringLiteral("Size limit:")));
    limitRow->addWidget(m_limit);
    limitRow->addWidget(limitHint, 1);

    m_tree = new QTreeWidget;
    m_tree->setHeaderLabels({QStringLiteral("Song"), QStringLiteral("Model"), QStringLiteral("Size"),
                             QStringLiteral("Last used")});
    m_tree->setRootIsDecorated(false);
    m_tree->setSelectionMode(QAbstractItemView::ExtendedSelection);
    m_tree->setAlternatingRowColors(true);
    m_tree->header()->setSectionResizeMode(0, QHeaderView::Stretch);
    for (int col : {1, 2, 3})
        m_tree->header()->setSectionResizeMode(col, QHeaderView::ResizeToContents);
    m_tree->setStyleSheet(QStringLiteral(
        "QTreeWidget { background: %1; alternate-background-color: %2; border: 1px solid %3; border-radius: 6px; }"
        "QTreeWidget::item { padding: 5px 2px; }"
        "QTreeWidget::item:selected { background: %4; }"
        "QHeaderView::section { background: %2; color: %5; border: none; border-bottom: 1px solid %3; "
        "padding: 4px 6px; }")
                              .arg(theme::LaneBg.name(), theme::Panel.name(), theme::Border.name(),
                                   theme::rgba(theme::Accent, 90), theme::TextDim.name()));
    connect(m_tree, &QTreeWidget::itemSelectionChanged, this, &CacheDialog::updateButtons);

    m_deleteSelected = new QPushButton(QStringLiteral("Delete selected"));
    connect(m_deleteSelected, &QPushButton::clicked, this, &CacheDialog::onDeleteSelected);
    m_deleteAll = new QPushButton(QStringLiteral("Delete all"));
    connect(m_deleteAll, &QPushButton::clicked, this, &CacheDialog::onDeleteAll);
    auto *openFolderButton = new QPushButton(QStringLiteral("Open folder"));
    connect(openFolderButton, &QPushButton::clicked, this, &CacheDialog::openFolder);
    auto *row = new QHBoxLayout;
    row->addWidget(m_deleteSelected);
    row->addWidget(m_deleteAll);
    row->addStretch();
    row->addWidget(openFolderButton);

    auto *modelTitle = new QLabel(QStringLiteral("Separation model"));
    modelTitle->setStyleSheet(QStringLiteral("font-size: 13pt; font-weight: 700; margin-top: 10px;"));
    m_modelLabel = new QLabel;
    m_modelLabel->setWordWrap(true);
    m_modelLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    QPushButton *close = buttons->button(QDialogButtonBox::Close);
    close->setIcon(QIcon());
    // Enter must never delete anything: only Close may be the default button.
    for (QPushButton *b : {m_deleteSelected, m_deleteAll, openFolderButton}) {
        b->setAutoDefault(false);
        b->setDefault(false);
    }
    close->setDefault(true);

    auto *layout = new QVBoxLayout(this);
    layout->setSpacing(8);
    layout->addWidget(title);
    layout->addWidget(explain);
    layout->addWidget(m_summary);
    layout->addLayout(limitRow);
    layout->addWidget(m_tree);
    layout->addLayout(row);
    layout->addWidget(modelTitle);
    layout->addWidget(m_modelLabel);
    layout->addWidget(buttons);
    refresh();
}

void CacheDialog::refresh()
{
    m_songs = cache::listCachedSongs();
    m_leftovers = m_separationRunning ? QStringList() : cache::leftovers();
    m_tree->clear();
    qint64 total = 0;
    for (const cache::CachedSong &song : m_songs) {
        const bool isOpen = !m_currentDir.isEmpty() && song.path == m_currentDir;
        auto *item = new QTreeWidgetItem({song.source + (isOpen ? QStringLiteral("   (open now)") : QString()),
                                          song.model, cache::formatSize(song.size),
                                          song.lastUsed.toString(QStringLiteral("yyyy-MM-dd HH:mm"))});
        item->setData(0, PathRole, song.path);
        item->setTextAlignment(2, Qt::AlignRight | Qt::AlignVCenter);
        item->setToolTip(0, QDir::toNativeSeparators(song.path));
        m_tree->addTopLevelItem(item);
        total += song.size;
    }
    QString text = QStringLiteral("%1, %2").arg(plural(qsizetype(m_songs.size()), "song"), cache::formatSize(total));
    if (!m_leftovers.isEmpty()) {
        qint64 extra = 0;
        for (const QString &p : m_leftovers)
            extra += fs::dirSize(p);
        text += QStringLiteral("  ·  plus %1 (%2) left over from interrupted separations")
                    .arg(plural(m_leftovers.size(), "folder"), cache::formatSize(extra));
    }
    m_summary->setText(text);

    // An update replaces the model's folder as a whole: there are no older versions to clean up.
    if (const auto m = installedModel()) {
        QString where = m->appOwned ? QStringLiteral("downloaded by this app")
                                    : QStringLiteral("using the files in %1").arg(QDir::toNativeSeparators(m->dir));
        m_modelLabel->setText(QStringLiteral("%1: version %2 (%3), %4. Tracks › Check for separation model updates "
                                             "downloads a newer one, on request.")
                                  .arg(DefaultModel,
                                       m->revision.isEmpty() ? QStringLiteral("unknown") : m->revision.left(8),
                                       cache::formatSize(m->size), where));
    } else {
        m_modelLabel->setText(QStringLiteral("%1: not downloaded yet (about 55 MB; downloaded the first time a "
                                             "song is separated).")
                                  .arg(DefaultModel));
    }
    updateButtons();
}

void CacheDialog::updateButtons()
{
    m_deleteSelected->setEnabled(!m_tree->selectedItems().isEmpty());
    m_deleteAll->setEnabled(!m_songs.empty() || !m_leftovers.isEmpty());
}

bool CacheDialog::confirm(const QString &text)
{
    return m_prompts->question(this, QStringLiteral("Delete from cache"), text) == QMessageBox::Yes;
}

void CacheDialog::onDeleteSelected()
{
    QStringList paths;
    qint64 size = 0;
    for (QTreeWidgetItem *i : m_tree->selectedItems())
        paths << i->data(0, PathRole).toString();
    for (const auto &s : m_songs)
        if (paths.contains(s.path))
            size += s.size;
    if (!paths.isEmpty() && confirm(QStringLiteral("Delete the cached tracks of %1 song(s) (%2)?")
                                        .arg(paths.size())
                                        .arg(cache::formatSize(size)))) {
        m_freed += cache::deletePaths(paths);
        refresh();
    }
}

void CacheDialog::onDeleteAll()
{
    QStringList paths = m_leftovers;
    qint64 size = 0;
    for (const auto &s : m_songs) {
        paths << s.path;
        size += s.size;
    }
    for (const QString &p : m_leftovers)
        size += fs::dirSize(p);
    if (!paths.isEmpty() && confirm(QStringLiteral("Delete all cached separations (%1)?").arg(cache::formatSize(size)))) {
        m_freed += cache::deletePaths(paths);
        refresh();
    }
}

void CacheDialog::onLimitChanged(int)
{
    const std::optional<qint64> next = limitFromData(m_limit->currentData());
    QSet<QString> keep;
    if (!m_currentDir.isEmpty())
        keep.insert(m_currentDir);
    const auto remove = cache::planLimit(next, keep);
    if (!remove.empty()) {
        QString names;
        qint64 size = 0;
        for (std::size_t i = 0; i < remove.size(); ++i) {
            if (i < 12)
                names += QStringLiteral("  • %1  (%2)\n").arg(remove[i].source, cache::formatSize(remove[i].size));
            size += remove[i].size;
        }
        if (remove.size() > 12)
            names += QStringLiteral("  … and %1 more\n").arg(remove.size() - 12);
        const auto ok = m_prompts->question(
            this, QStringLiteral("Cache size limit"),
            QStringLiteral("With a limit of %1, %2 song(s) not used recently (%3) will be removed now:\n\n%4\nContinue?")
                .arg(limitText(next))
                .arg(remove.size())
                .arg(cache::formatSize(size), names));
        if (ok != QMessageBox::Yes) {
            const QSignalBlocker block(m_limit);
            m_limit->setCurrentIndex(m_limit->findData(limitData(m_settings.cacheLimit())));
            return;
        }
    }
    m_settings.setCacheLimit(next);
    if (!remove.empty()) {
        QStringList paths;
        for (const auto &s : remove)
            paths << s.path;
        m_freed += cache::deletePaths(paths);
        refresh();
    }
}

void CacheDialog::openFolder()
{
    const QString root = stemCacheRoot();
    QDir().mkpath(root);
    QDesktopServices::openUrl(QUrl::fromLocalFile(root));
}

} // namespace btg
