#pragma once

// Pitch shifting and tempo change (independently of each other), offline: the
// built-in phase vocoder (stretch.h) on every track, in parallel threads.
// Tracks are always processed from their original audio, never from an
// already processed version, so quality doesn't degrade as the user moves
// between values. Speed is an integer percentage of the original tempo
// (100 = unchanged): at `speed` the processed audio lasts 100 / speed times as long.

#include "audio.h"
#include "errors.h"

#include <QString>

#include <list>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace btg {

constexpr int MinSemitones = -12, MaxSemitones = 12;
constexpr double SemitoneStep = 0.5; // a quarter of a tone
constexpr int MinSpeed = 50, MaxSpeed = 150, SpeedStep = 5; // percent of the original tempo

using AudioPtr = std::shared_ptr<const AudioBuffer>;

struct NamedAudio
{
    QString name; // selects the stretch profile (drums, bass, vocals, ...)
    AudioPtr audio;
};

// Frames of audio originally `frames` long once played at `speed` %.
long long processedLength(long long frames, int speed);

// Pitch-shift each track by `semitones` and play it at `speed` %: new buffers
// of exactly processedLength() frames, in the same order (the originals
// themselves at 0 semitones and 100 %). `progress` is called from the calling
// thread. Throws Cancelled, or the first track's failure.
std::vector<AudioPtr> transposeTracks(const std::vector<NamedAudio> &tracks, double semitones, int speed = 100,
                                      const std::function<void(double)> &progress = {},
                                      const CancelFlag *cancel = nullptr);

// A processed version: (semitones, speed %).
using Version = std::pair<double, int>;
inline constexpr Version OriginalVersion{0, 100};

// Original audio plus an LRU of processed versions. Each version holds all
// tracks (~130 MB per minute of 6-stem audio at 100 %), so only a few are kept.
class TranspositionCache
{
public:
    explicit TranspositionCache(std::vector<NamedAudio> originals, int maxVersions = 2);

    // The tracks of `version`, if available (marks it as recently used).
    std::optional<std::vector<AudioPtr>> get(const Version &version);
    void put(const Version &version, std::vector<AudioPtr> datas);
    // OriginalVersion first, then the cached ones from least to most recently used.
    std::vector<Version> cached() const;
    const std::vector<NamedAudio> &originals() const { return m_originals; }

private:
    std::vector<NamedAudio> m_originals;
    int m_maxVersions;
    std::list<std::pair<Version, std::vector<AudioPtr>>> m_versions; // least recently used first
};

} // namespace btg
