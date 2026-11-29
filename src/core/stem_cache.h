#pragma once

#include "beats.h"
#include "separation.h"

#include <QString>
#include <QStringList>

#include <optional>
#include <vector>

namespace btg {

// On-disk cache of separated stems: one folder per (song content, model),
//   <cacheDir>/stems/<sha256[:32]>-<model>/manifest.json, <stem>.flac, beats.json
// The format is the Python app's.

inline const QString ManifestFile = QStringLiteral("manifest.json");
constexpr int ManifestVersion = 1;

// Display order (top to bottom); unknown stems go after these.
inline const QStringList StemOrder = {QStringLiteral("vocals"), QStringLiteral("guitar"), QStringLiteral("piano"),
                                      QStringLiteral("other"),  QStringLiteral("bass"),   QStringLiteral("drums")};

QString stemCacheRoot();
QString fileDigest(const QString &path); // SHA-256, hex; throws SeparationError
QString cacheDirFor(const QString &input, const QString &model = DefaultModel, const QString &root = {});
bool isCached(const QString &stemDir);

// Write stems as 24-bit FLAC plus the manifest (and the beat grid, if given),
// atomically: `stemDir` is replaced as a whole.
void writeStems(const QString &stemDir, const std::vector<Stem> &stems, int sampleRate, const QString &source,
                const QString &model, const std::optional<BeatGrid> &beats = std::nullopt);

struct LoadedStems
{
    std::vector<Stem> stems; // in display order
    int sampleRate = 0;
};

// Load cached stems (in parallel), sorted in display order, and mark the song
// as used (the manifest's modification time is its "last used" date).
LoadedStems loadStems(const QString &stemDir);

void sortStems(std::vector<Stem> &stems);

// The whole job of separating a song into the cache: load the audio, load the
// model from `modelDir`, separate, detect beats with `detectBeats` (from the
// original mix; a failure there doesn't lose the stems; none: no beats), write.
// Reports progress; throws Cancelled, AudioLoadError, ModelError, SeparationError.
void separateToCache(const QString &input, const QString &stemDir, const QString &modelDir,
                     const QString &model = DefaultModel, const SeparationOptions &options = {},
                     const ProgressFn &progress = {}, const CancelFlag *cancel = nullptr,
                     const BeatDetectFn &detectBeats = {});

} // namespace btg
