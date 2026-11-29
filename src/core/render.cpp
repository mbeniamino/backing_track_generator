#include "render.h"

#include "audio_io.h"
#include "fsutil.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryFile>

#include <algorithm>
#include <cmath>

namespace btg {

AudioBuffer mixTracks(const std::vector<Track> &tracks, int sampleRate, std::size_t start,
                      std::optional<std::size_t> end)
{
    const std::vector<int> audible = audibleTracks(tracks);
    if (audible.empty())
        throw RenderError(QStringLiteral("Nothing to render: no track is audible (check Mute/Solo)."));
    std::size_t length = 0;
    for (const Track &t : tracks)
        length = std::max(length, t.audio ? t.audio->frames() : 0);
    const std::size_t e = std::min(end.value_or(length), length);
    const std::size_t s = std::min(start, e);

    AudioBuffer out(e - s, sampleRate);
    for (int i : audible) {
        const Track &t = tracks[i];
        if (!t.audio)
            continue;
        const std::size_t n = t.audio->frames() > s ? std::min(e, t.audio->frames()) - s : 0;
        const float *src = t.audio->frame(s);
        float *dst = out.samples.data();
        for (std::size_t k = 0; k < 2 * n; ++k)
            dst[k] += src[k] * t.gain;
    }
    return out;
}

RenderResult renderMix(const std::vector<Track> &tracks, int sampleRate, const QString &path,
                       std::optional<double> start, std::optional<double> end)
{
    const QFileInfo target(path);
    const std::optional<AudioFormat> format = formatForPath(path);
    if (!format)
        throw RenderError(QStringLiteral("Unsupported file type %1; use one of: .wav, .flac, .mp3, .ogg")
                              .arg(target.suffix().isEmpty() ? QStringLiteral("(none)")
                                                             : QLatin1Char('.') + target.suffix()));
    const std::size_t a = start ? std::size_t(std::max(0.0, std::round(*start * sampleRate))) : 0;
    std::optional<std::size_t> b;
    if (end)
        b = std::size_t(std::max(0.0, std::round(*end * sampleRate)));
    AudioBuffer data = mixTracks(tracks, sampleRate, a, b);
    if (data.empty())
        throw RenderError(QStringLiteral("Nothing to render: the selected range is empty."));

    float peak = 0;
    for (float v : data.samples)
        peak = std::max(peak, std::abs(v));
    double gainDb = 0;
    if (peak > RenderCeiling) {
        const float g = RenderCeiling / peak;
        for (float &v : data.samples)
            v *= g;
        gainDb = 20 * std::log10(double(RenderCeiling) / peak);
    }

    // Write next to the target, then rename: no half-written file on failure.
    // The QTemporaryFile only reserves the name: it must be gone before the
    // rename, as its close() keeps the file open (and Windows can't rename an
    // open file).
    QString tmpPath;
    {
        QTemporaryFile tmp(target.absoluteDir().filePath(QLatin1Char('.') + target.completeBaseName()
                                                         + QStringLiteral("-XXXXXX.") + target.suffix()));
        tmp.setAutoRemove(false);
        if (!tmp.open())
            throw RenderError(QStringLiteral("Could not write %1: %2").arg(target.fileName(), tmp.errorString()));
        tmpPath = tmp.fileName();
    }
    try {
        fs::setDefaultMode(tmpPath);
        writeAudio(tmpPath, data.samples.data(), data.frames(), sampleRate, *format);
        fs::replace(tmpPath, target.absoluteFilePath());
    } catch (const Error &e) {
        QFile::remove(tmpPath);
        throw RenderError(QStringLiteral("Could not write %1: %2").arg(target.fileName(), e.message()));
    }

    RenderResult result;
    result.path = target.absoluteFilePath();
    result.seconds = data.seconds();
    for (int i : audibleTracks(tracks))
        result.tracks << tracks[i].name;
    result.gainDb = gainDb;
    return result;
}

} // namespace btg
