#pragma once

#include "audio.h"
#include "errors.h"
#include "track.h"

#include <QString>
#include <QStringList>

#include <cstddef>
#include <optional>
#include <vector>

namespace btg {

class RenderError : public Error
{
public:
    using Error::Error;
};

// Peak level the mix is scaled to when it would clip: -0.3 dBFS, headroom for
// lossy encoders' overshoot.
inline const float RenderCeiling = 0.96605088f; // 10^(-0.3/20)

struct RenderResult
{
    QString path;
    double seconds = 0;
    QStringList tracks; // the audible tracks, mixed
    double gainDb = 0; // 0, or the (negative) gain applied to avoid clipping
};

// Sum the audible tracks (mute/solo/gain) over frames [start, end) (end
// clamped to the longest track). Throws RenderError if nothing is audible.
AudioBuffer mixTracks(const std::vector<Track> &tracks, int sampleRate, std::size_t start = 0,
                      std::optional<std::size_t> end = std::nullopt);

// Mix the audible tracks (optionally only [start, end) seconds) into `path`
// (format from the extension). Unlike live playback, which hard-clips, a mix
// that would exceed full scale is scaled down as a whole. The file is written
// next to the target and renamed: never half-written.
RenderResult renderMix(const std::vector<Track> &tracks, int sampleRate, const QString &path,
                       std::optional<double> start = std::nullopt, std::optional<double> end = std::nullopt);

} // namespace btg
