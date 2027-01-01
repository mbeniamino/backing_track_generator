#pragma once

#include "audio.h"
#include "errors.h"

#include <QJsonObject>
#include <QString>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace btg {

// Projects: a folder with the tracks as FLAC files plus project.json,
//   my-song/project.json, my-song/tracks/vocals.flac, ...
// Tracks are stored at original pitch and tempo; transposition and speed are
// settings re-applied on load. The FLAC files are ordinary audio files. Same
// format as the Python app's.

inline const QString ProjectFileName = QStringLiteral("project.json");
inline const QString TracksDir = QStringLiteral("tracks");
inline const QString ProjectFormat = QStringLiteral("backing-track-generator-project");
constexpr int ProjectVersion = 1;

class ProjectError : public Error
{
public:
    using Error::Error;
};

struct TrackSettings
{
    QString name;
    bool mute = false;
    bool solo = false;
    double gain = 1.0;
    bool operator==(const TrackSettings &) const = default;
};

// Everything in project.json except the per-file details.
struct ProjectSettings
{
    int sampleRate = 44100;
    std::vector<TrackSettings> tracks;
    QString sourceName; // original audio file name, for display
    std::optional<QString> sourcePath; // where it was, if known (for re-separation)
    bool separated = false;
    std::optional<QString> model;
    double transpose = 0; // semitones, in steps of 0.5
    int speed = 100; // percent of the original tempo
    std::optional<std::pair<double, double>> loop;
    bool loopEnabled = false;
    double position = 0.0;
    // Beat grid as detected plus the user's corrections:
    // {"beats": [...], "downbeats": [...], "corrections": {...}}; nullopt = not detected yet.
    std::optional<QJsonObject> beats;
    std::optional<QJsonObject> metronome; // {"mute": bool, "solo": bool, "gain": float}
    QJsonObject extra; // unknown keys, preserved on re-save

    bool operator==(const ProjectSettings &) const = default;
};

// Accept a project folder or its project.json; return the project.json path.
QString projectFile(const QString &path);
bool isProject(const QString &path);

// Save to `directory` (created or replaced). With `datas` (one per track) the
// whole project is (re)written atomically; with nullptr only the settings are
// updated, keeping the saved track files (the track names must match).
void saveProject(const QString &directory, const ProjectSettings &settings,
                 const std::vector<std::shared_ptr<const AudioBuffer>> *datas);

struct LoadedProject
{
    ProjectSettings settings;
    std::vector<AudioBuffer> datas; // original-pitch track audio
    QString directory;
};

LoadedProject loadProject(const QString &path);

// Paths and FLAC gains of a saved project's tracks.
std::vector<std::pair<QString, double>> projectTrackFiles(const QString &path);

} // namespace btg
