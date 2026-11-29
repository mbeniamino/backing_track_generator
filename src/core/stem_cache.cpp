#include "stem_cache.h"

#include "audio_io.h"
#include "fsutil.h"
#include "paths.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <future>

namespace btg {

QString stemCacheRoot()
{
    return QDir(paths::cacheDir()).filePath(QStringLiteral("stems"));
}

QString fileDigest(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        throw SeparationError(QStringLiteral("Could not read %1: %2").arg(QDir::toNativeSeparators(path), f.errorString()));
    QCryptographicHash h(QCryptographicHash::Sha256);
    if (!h.addData(&f))
        throw SeparationError(QStringLiteral("Could not read %1").arg(QDir::toNativeSeparators(path)));
    return QString::fromLatin1(h.result().toHex());
}

QString cacheDirFor(const QString &input, const QString &model, const QString &root)
{
    return QDir(root.isEmpty() ? stemCacheRoot() : root).filePath(fileDigest(input).left(32) + QLatin1Char('-') + model);
}

bool isCached(const QString &stemDir)
{
    return QFileInfo(QDir(stemDir).filePath(ManifestFile)).isFile();
}

void writeStems(const QString &stemDir, const std::vector<Stem> &stems, int sampleRate, const QString &source,
                const QString &model, const std::optional<BeatGrid> &beats)
{
    fs::StagedDir tmp(stemDir);
    if (beats)
        writeBeatsFile(tmp.filePath(BeatsFileName), *beats);
    QJsonArray entries;
    for (const Stem &stem : stems) {
        const QString file = stem.name + QStringLiteral(".flac");
        const double gain = writeFlac(tmp.filePath(file), stem.audio);
        entries.append(QJsonObject{{QStringLiteral("name"), stem.name},
                                   {QStringLiteral("file"), file},
                                   {QStringLiteral("gain"), gain}});
    }
    const QJsonObject manifest{{QStringLiteral("version"), ManifestVersion},
                               {QStringLiteral("model"), model},
                               {QStringLiteral("source"), source},
                               {QStringLiteral("sample_rate"), sampleRate},
                               {QStringLiteral("stems"), entries}};
    fs::writeFileAtomic(tmp.filePath(ManifestFile), QJsonDocument(manifest).toJson());
    tmp.commit();
}

void sortStems(std::vector<Stem> &stems)
{
    auto key = [](const Stem &s) {
        const qsizetype i = StemOrder.indexOf(s.name);
        return std::make_pair(i < 0 ? StemOrder.size() : i, s.name);
    };
    std::stable_sort(stems.begin(), stems.end(), [&](const Stem &a, const Stem &b) { return key(a) < key(b); });
}

LoadedStems loadStems(const QString &stemDir)
{
    const QDir dir(stemDir);
    QFile mf(dir.filePath(ManifestFile));
    if (!mf.open(QIODevice::ReadOnly))
        throw SeparationError(QStringLiteral("No separated stems in %1").arg(QDir::toNativeSeparators(stemDir)));
    const QJsonObject manifest = QJsonDocument::fromJson(mf.readAll()).object();
    mf.close();
    // record "last used" for cache management
    std::error_code ec;
    std::filesystem::last_write_time(fs::toPath(mf.fileName()), std::filesystem::file_time_type::clock::now(), ec);

    LoadedStems out;
    out.sampleRate = manifest.value(QLatin1String("sample_rate")).toInt();
    std::vector<std::future<Stem>> jobs;
    for (const QJsonValue &v : manifest.value(QLatin1String("stems")).toArray()) {
        const QJsonObject e = v.toObject();
        const QString name = e.value(QLatin1String("name")).toString();
        const QString file = dir.filePath(e.value(QLatin1String("file")).toString());
        const double gain = e.value(QLatin1String("gain")).toDouble(1.0);
        jobs.push_back(std::async(std::launch::async, [name, file, gain] {
            return Stem{name, loadAudioScaled(file, gain)};
        }));
    }
    for (auto &job : jobs) {
        Stem stem = job.get();
        if (stem.audio.sampleRate != out.sampleRate)
            throw SeparationError(QStringLiteral("Sample rate mismatch in %1").arg(stem.name));
        out.stems.push_back(std::move(stem));
    }
    if (out.stems.empty())
        throw SeparationError(QStringLiteral("No stems in %1").arg(QDir::toNativeSeparators(stemDir)));
    sortStems(out.stems);
    return out;
}

void separateToCache(const QString &input, const QString &stemDir, const QString &modelDir, const QString &model,
                     const SeparationOptions &options, const ProgressFn &progress, const CancelFlag *cancel,
                     const BeatDetectFn &detectBeats)
{
    auto report = [&](std::optional<double> f, const QString &msg) {
        if (progress)
            progress(f, msg);
    };
    report(std::nullopt, QStringLiteral("Loading audio…"));
    const AudioBuffer mix = loadAudio(input);
    checkCancel(cancel);

    report(std::nullopt, QStringLiteral("Loading model…"));
    const SeparationModel sep(modelDir, model);
    checkCancel(cancel);

    std::vector<Stem> stems = sep.separate(mix, options, progress, cancel);

    // Beats come from the original mix; a failure here must not lose the stems.
    std::optional<BeatGrid> grid;
    if (detectBeats) {
        report(std::nullopt, QStringLiteral("Detecting beats…"));
        try {
            grid = detectBeats(mix, progress, cancel);
        } catch (const BeatError &) {
        }
    }
    checkCancel(cancel);
    report(1.0, QStringLiteral("Writing stems…"));
    writeStems(stemDir, stems, sep.sampleRate(), QFileInfo(input).fileName(), model, grid);
}

} // namespace btg
