#pragma once

#include <QSettings>
#include <QString>

#include <memory>
#include <optional>
#include <vector>

namespace btg {

constexpr qint64 GB = qint64(1) << 30;
constexpr qint64 DefaultCacheLimit = 5 * GB;
// Choices offered in the UI (nullopt = no limit).
inline const std::vector<std::optional<qint64>> CacheLimitChoices = {
    std::nullopt, 1 * GB, 2 * GB, 5 * GB, 10 * GB, 20 * GB, 50 * GB};

// Persistent app settings: settings.ini in paths::configDir().
class AppSettings
{
public:
    explicit AppSettings(const QString &path = {}); // default: configDir()/settings.ini
    static QString defaultPath();

    // Maximum size of the separation cache in bytes; nullopt = unlimited.
    std::optional<qint64> cacheLimit() const;
    void setCacheLimit(std::optional<qint64> limit);

    // Play one bar of clicks before playback starts.
    bool countIn() const;
    void setCountIn(bool on);

private:
    std::unique_ptr<QSettings> m_qs;
};

} // namespace btg
