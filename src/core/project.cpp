#include "project.h"

#include "audio_io.h"
#include "fsutil.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>

#include <future>
#include <cmath>

namespace btg {

namespace {

const QStringList KnownKeys = {
    QStringLiteral("format"), QStringLiteral("version"), QStringLiteral("source"), QStringLiteral("separated"),
    QStringLiteral("model"), QStringLiteral("sample_rate"), QStringLiteral("transpose"), QStringLiteral("speed"),
    QStringLiteral("loop"), QStringLiteral("position"), QStringLiteral("tracks"), QStringLiteral("beats"),
    QStringLiteral("metronome"),
};

QString safeFilename(const QString &name, QSet<QString> &taken)
{
    static const QRegularExpression unsafe(QStringLiteral(R"([^\w.-]+)"),
                                           QRegularExpression::UseUnicodePropertiesOption);
    QString base = QString(name).replace(unsafe, QStringLiteral("_"));
    // strip "." and "_" from both ends
    qsizetype a = 0, b = base.size();
    while (a < b && (base[a] == QLatin1Char('.') || base[a] == QLatin1Char('_')))
        ++a;
    while (b > a && (base[b - 1] == QLatin1Char('.') || base[b - 1] == QLatin1Char('_')))
        --b;
    base = base.mid(a, b - a);
    if (base.isEmpty())
        base = QStringLiteral("track");
    QString candidate = base;
    for (int i = 2; taken.contains(candidate.toLower()); ++i)
        candidate = QStringLiteral("%1_%2").arg(base).arg(i);
    taken.insert(candidate.toLower());
    return candidate + QStringLiteral(".flac");
}

QJsonValue optString(const std::optional<QString> &s)
{
    return s ? QJsonValue(*s) : QJsonValue(QJsonValue::Null);
}

QByteArray settingsJson(const ProjectSettings &s, const std::vector<std::pair<QString, double>> &files)
{
    QJsonObject doc = s.extra;
    doc.insert(QStringLiteral("format"), ProjectFormat);
    doc.insert(QStringLiteral("version"), ProjectVersion);
    doc.insert(QStringLiteral("source"),
               QJsonObject{{QStringLiteral("name"), s.sourceName}, {QStringLiteral("path"), optString(s.sourcePath)}});
    doc.insert(QStringLiteral("separated"), s.separated);
    doc.insert(QStringLiteral("model"), optString(s.model));
    doc.insert(QStringLiteral("sample_rate"), s.sampleRate);
    doc.insert(QStringLiteral("transpose"), s.transpose);
    doc.insert(QStringLiteral("speed"), s.speed);
    doc.insert(QStringLiteral("loop"), s.loop ? QJsonValue(QJsonObject{{QStringLiteral("start"), s.loop->first},
                                                                       {QStringLiteral("end"), s.loop->second},
                                                                       {QStringLiteral("enabled"), s.loopEnabled}})
                                              : QJsonValue(QJsonValue::Null));
    doc.insert(QStringLiteral("position"), s.position);
    doc.insert(QStringLiteral("beats"), s.beats ? QJsonValue(*s.beats) : QJsonValue(QJsonValue::Null));
    doc.insert(QStringLiteral("metronome"), s.metronome ? QJsonValue(*s.metronome) : QJsonValue(QJsonValue::Null));
    QJsonArray tracks;
    for (std::size_t i = 0; i < s.tracks.size(); ++i) {
        const TrackSettings &t = s.tracks[i];
        tracks.append(QJsonObject{{QStringLiteral("name"), t.name},
                                  {QStringLiteral("mute"), t.mute},
                                  {QStringLiteral("solo"), t.solo},
                                  {QStringLiteral("gain"), t.gain},
                                  {QStringLiteral("file"), TracksDir + QLatin1Char('/') + files[i].first},
                                  {QStringLiteral("file_gain"), files[i].second}});
    }
    doc.insert(QStringLiteral("tracks"), tracks);
    return QJsonDocument(doc).toJson(QJsonDocument::Indented);
}

QJsonObject readJson(const QString &path)
{
    QFile f(path);
    if (!f.exists())
        throw ProjectError(QStringLiteral("No project found at %1").arg(QDir::toNativeSeparators(path)));
    if (!f.open(QIODevice::ReadOnly))
        throw ProjectError(QStringLiteral("Cannot read %1: %2").arg(QDir::toNativeSeparators(path), f.errorString()));
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &err);
    if (err.error != QJsonParseError::NoError)
        throw ProjectError(QStringLiteral("Cannot read %1: %2").arg(QDir::toNativeSeparators(path), err.errorString()));
    const QJsonObject o = doc.object();
    if (!doc.isObject() || o.value(QLatin1String("format")).toString() != ProjectFormat)
        throw ProjectError(QStringLiteral("%1 is not a backing track project.").arg(QDir::toNativeSeparators(path)));
    const int version = o.value(QLatin1String("version")).toInt(0);
    if (version > ProjectVersion)
        throw ProjectError(QStringLiteral("%1 was saved by a newer version of the app (format %2).")
                               .arg(QDir::toNativeSeparators(path))
                               .arg(version));
    return o;
}

// Strict field access for load: a missing or mistyped required value is "malformed".
struct Malformed
{
    QString what;
};

const QJsonValue &require(const QJsonValue &v, const char *key)
{
    if (v.isUndefined())
        throw Malformed{QStringLiteral("missing \"%1\"").arg(QLatin1String(key))};
    return v;
}

} // namespace

QString projectFile(const QString &path)
{
    return QFileInfo(path).isDir() ? QDir(path).filePath(ProjectFileName) : path;
}

bool isProject(const QString &path)
{
    const QFileInfo f(projectFile(path));
    return f.fileName() == ProjectFileName && f.isFile();
}

void saveProject(const QString &directory, const ProjectSettings &settings,
                 const std::vector<std::shared_ptr<const AudioBuffer>> *datas)
{
    const QDir dir(directory);
    if (!datas) {
        const QJsonObject existing = readJson(dir.filePath(ProjectFileName));
        const QJsonArray saved = existing.value(QLatin1String("tracks")).toArray();
        std::vector<std::pair<QString, double>> files;
        bool same = qsizetype(settings.tracks.size()) == saved.size();
        for (qsizetype i = 0; i < saved.size(); ++i) {
            const QJsonObject t = saved[i].toObject();
            files.emplace_back(QFileInfo(t.value(QLatin1String("file")).toString()).fileName(),
                               t.value(QLatin1String("file_gain")).toDouble(1.0));
            same = same && t.value(QLatin1String("name")).toString() == settings.tracks[std::size_t(i)].name;
        }
        if (!same)
            throw ProjectError(QStringLiteral("Saved tracks differ from the current ones; the tracks must be re-saved."));
        fs::writeFileAtomic(dir.filePath(ProjectFileName), settingsJson(settings, files));
        return;
    }

    if (datas->size() != settings.tracks.size())
        throw ProjectError(QStringLiteral("One audio buffer per track is required."));
    if (dir.exists() && !isProject(directory) && !dir.isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden))
        throw ProjectError(QStringLiteral("%1 exists and is not a project folder; choose an empty or new folder.")
                               .arg(QDir::toNativeSeparators(directory)));
    QSet<QString> taken;
    std::vector<QString> names;
    for (const TrackSettings &t : settings.tracks)
        names.push_back(safeFilename(t.name, taken));

    fs::StagedDir tmp(directory);
    if (!QDir(tmp.path()).mkdir(TracksDir))
        throw ProjectError(QStringLiteral("Could not create the tracks folder in %1").arg(QDir::toNativeSeparators(tmp.path())));
    std::vector<std::future<double>> jobs;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const QString path = QDir(tmp.filePath(TracksDir)).filePath(names[i]);
        const std::shared_ptr<const AudioBuffer> audio = (*datas)[i];
        jobs.push_back(std::async(std::launch::async, [path, audio] { return writeFlac(path, *audio); }));
    }
    std::vector<std::pair<QString, double>> files;
    for (std::size_t i = 0; i < jobs.size(); ++i)
        files.emplace_back(names[i], jobs[i].get());
    fs::writeFileAtomic(tmp.filePath(ProjectFileName), settingsJson(settings, files));
    tmp.commit();
}

LoadedProject loadProject(const QString &path)
{
    const QString pfile = projectFile(path);
    const QJsonObject doc = readJson(pfile);
    LoadedProject out;
    out.directory = QFileInfo(pfile).absolutePath();
    ProjectSettings &s = out.settings;
    std::vector<QJsonObject> entries;
    try {
        const QJsonValue sr = require(doc.value(QLatin1String("sample_rate")), "sample_rate");
        if (!sr.isDouble() || sr.toInt() <= 0)
            throw Malformed{QStringLiteral("bad \"sample_rate\"")};
        s.sampleRate = sr.toInt();
        const QJsonValue tracks = require(doc.value(QLatin1String("tracks")), "tracks");
        if (!tracks.isArray())
            throw Malformed{QStringLiteral("bad \"tracks\"")};
        for (const QJsonValue &v : tracks.toArray()) {
            const QJsonObject t = v.toObject();
            if (!t.value(QLatin1String("name")).isString() || !t.value(QLatin1String("file")).isString())
                throw Malformed{QStringLiteral("a track without name or file")};
            s.tracks.push_back({t.value(QLatin1String("name")).toString(), t.value(QLatin1String("mute")).toBool(),
                                t.value(QLatin1String("solo")).toBool(), t.value(QLatin1String("gain")).toDouble(1.0)});
            entries.push_back(t);
        }
        const QJsonObject source = doc.value(QLatin1String("source")).toObject();
        s.sourceName = source.value(QLatin1String("name")).toString();
        if (source.value(QLatin1String("path")).isString())
            s.sourcePath = source.value(QLatin1String("path")).toString();
        s.separated = doc.value(QLatin1String("separated")).toBool();
        if (doc.value(QLatin1String("model")).isString())
            s.model = doc.value(QLatin1String("model")).toString();
        s.transpose = std::round(doc.value(QLatin1String("transpose")).toDouble(0) * 2) / 2;
        s.speed = doc.value(QLatin1String("speed")).toInt(100);
        const QJsonValue loop = doc.value(QLatin1String("loop"));
        if (loop.isObject()) {
            const QJsonObject l = loop.toObject();
            s.loop = std::make_pair(require(l.value(QLatin1String("start")), "loop.start").toDouble(),
                                    require(l.value(QLatin1String("end")), "loop.end").toDouble());
            s.loopEnabled = l.value(QLatin1String("enabled")).toBool();
        }
        s.position = doc.value(QLatin1String("position")).toDouble(0.0);
        if (doc.value(QLatin1String("beats")).isObject())
            s.beats = doc.value(QLatin1String("beats")).toObject();
        if (doc.value(QLatin1String("metronome")).isObject())
            s.metronome = doc.value(QLatin1String("metronome")).toObject();
        for (auto it = doc.begin(); it != doc.end(); ++it)
            if (!KnownKeys.contains(it.key()))
                s.extra.insert(it.key(), it.value());
    } catch (const Malformed &m) {
        throw ProjectError(QStringLiteral("%1 is malformed: %2").arg(QDir::toNativeSeparators(pfile), m.what));
    }
    if (s.tracks.empty())
        throw ProjectError(QStringLiteral("%1 has no tracks.").arg(QDir::toNativeSeparators(pfile)));

    const QDir dir(out.directory);
    std::vector<std::future<AudioBuffer>> jobs;
    for (const QJsonObject &e : entries) {
        const QString file = dir.filePath(e.value(QLatin1String("file")).toString());
        const double gain = e.value(QLatin1String("file_gain")).toDouble(1.0);
        jobs.push_back(std::async(std::launch::async, [file, gain] { return loadAudioScaled(file, gain); }));
    }
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const QString file = QDir::toNativeSeparators(dir.filePath(entries[i].value(QLatin1String("file")).toString()));
        AudioBuffer data;
        try {
            data = jobs[i].get();
        } catch (const AudioLoadError &) {
            for (std::size_t j = i + 1; j < jobs.size(); ++j)
                jobs[j].wait();
            throw ProjectError(QStringLiteral("Missing or unreadable track file: %1").arg(file));
        }
        if (data.sampleRate != s.sampleRate) {
            for (std::size_t j = i + 1; j < jobs.size(); ++j)
                jobs[j].wait();
            throw ProjectError(QStringLiteral("%1 is %2 Hz, project is %3 Hz.").arg(file).arg(data.sampleRate).arg(s.sampleRate));
        }
        out.datas.push_back(std::move(data));
    }
    return out;
}

std::vector<std::pair<QString, double>> projectTrackFiles(const QString &path)
{
    const QString pfile = projectFile(path);
    const QJsonObject doc = readJson(pfile);
    const QDir dir = QFileInfo(pfile).absoluteDir();
    std::vector<std::pair<QString, double>> out;
    for (const QJsonValue &v : doc.value(QLatin1String("tracks")).toArray()) {
        const QJsonObject t = v.toObject();
        out.emplace_back(dir.filePath(t.value(QLatin1String("file")).toString()),
                         t.value(QLatin1String("file_gain")).toDouble(1.0));
    }
    return out;
}

} // namespace btg
