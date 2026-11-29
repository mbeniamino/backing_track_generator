#include "settings.h"

#include "paths.h"

#include <QDir>

namespace btg {

AppSettings::AppSettings(const QString &path)
    : m_qs(std::make_unique<QSettings>(path.isEmpty() ? defaultPath() : path, QSettings::IniFormat))
{
}

QString AppSettings::defaultPath()
{
    return QDir(paths::configDir()).filePath(QStringLiteral("settings.ini"));
}

std::optional<qint64> AppSettings::cacheLimit() const
{
    const QVariant v = m_qs->value(QStringLiteral("cache/limit_bytes"), DefaultCacheLimit);
    const QString s = v.toString().trimmed().toLower();
    if (s.isEmpty() || s == QLatin1String("none") || s == QLatin1String("0"))
        return std::nullopt;
    bool ok = false;
    const qint64 n = s.toLongLong(&ok);
    return ok ? n : DefaultCacheLimit;
}

void AppSettings::setCacheLimit(std::optional<qint64> limit)
{
    m_qs->setValue(QStringLiteral("cache/limit_bytes"), limit ? QVariant(*limit) : QVariant(QStringLiteral("none")));
    m_qs->sync();
}

bool AppSettings::countIn() const
{
    const QString s = m_qs->value(QStringLiteral("transport/count_in"), QStringLiteral("false")).toString().toLower();
    return s == QLatin1String("true") || s == QLatin1String("1");
}

void AppSettings::setCountIn(bool on)
{
    m_qs->setValue(QStringLiteral("transport/count_in"), on ? QStringLiteral("true") : QStringLiteral("false"));
    m_qs->sync();
}

} // namespace btg
