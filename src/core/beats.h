#pragma once

#include "audio.h"
#include "errors.h"

#include <QJsonObject>
#include <QString>

#include <functional>
#include <optional>
#include <vector>

namespace btg {

// Beat grid: detection, user corrections, and click synthesis. The detector
// gives beat and downbeat times; everything else (metronome clicks, count-in,
// local tempo) is derived here. Corrections are stored as parameters on top of
// the detected grid, so they can always be reset.

inline const QString BeatsFileName = QStringLiteral("beats.json");
constexpr int BeatsVersion = 1;
// Grids record their detector: beat_this with its final0 weights, as the
// Python app (whose grids are therefore used as they are). Grids from the
// stub detector that the app used before are recognised and redone.
inline const QString BeatDetector = QStringLiteral("beat_this/final0");
inline const QString StubBeatDetector = QStringLiteral("stub/120bpm");
constexpr int DefaultBeatsPerBar = 4;

class BeatError : public Error
{
public:
    using Error::Error;
};

// User corrections, applied in this order on top of the detected grid.
struct Corrections
{
    int tempo = 0; // +1 = double tempo, -1 = halve (each step a factor of 2; range -2..2)
    bool halfBeat = false; // move every beat by half a beat ("clicks on the off-beat")
    int barOffset = 0; // move bar starts (beat 1) by this many beats

    bool isIdentity() const { return *this == Corrections(); }
    bool operator==(const Corrections &) const = default;

    QJsonObject toJson() const;
    static Corrections fromJson(const QJsonObject &o); // clamps tempo to -2..2
};

class BeatGrid
{
public:
    BeatGrid() = default;
    BeatGrid(std::vector<double> beats, std::vector<double> downbeats);

    const std::vector<double> &beats() const { return m_beats; } // seconds, increasing
    const std::vector<double> &downbeats() const { return m_downbeats; } // a subset of beats
    std::size_t size() const { return m_beats.size(); }

    // Index in beats() of each downbeat (nearest beat), sorted, unique.
    std::vector<long> downbeatIndices() const;
    // Position of each beat in its bar (1 = downbeat). Beats before the first
    // downbeat (a pickup) count backwards from the first bar's length.
    std::vector<int> beatNumbers() const;
    // Length (in beats) of the bar containing t.
    int beatsPerBarAt(double t) const;
    // Local beat interval (seconds) around t: median of nearby intervals.
    // Throws BeatError with fewer than 2 beats.
    double intervalAt(double t, int window = 4) const;
    double tempoAt(double t) const { return 60.0 / intervalAt(t); }

    QJsonObject toJson() const; // {"beats": [...], "downbeats": [...]}, 4 decimals
    static BeatGrid fromJson(const QJsonObject &o);

    bool operator==(const BeatGrid &) const = default;

private:
    std::vector<double> m_beats;
    std::vector<double> m_downbeats;
};

BeatGrid applyCorrections(BeatGrid grid, const Corrections &c);

// Insert evenly spaced beats where the detector left a hole (a break, a stop):
// a gap longer than `factor` x the neighbouring intervals. Keeps the metronome
// going through drumless passages.
BeatGrid fillGaps(const BeatGrid &grid, double factor = 1.75);

// What the metronome and count-in use: corrected, with gaps filled.
inline BeatGrid effectiveGrid(const BeatGrid &detected, const Corrections &c)
{
    return fillGaps(applyCorrections(detected, c));
}

// Beat detection with beat_this (see beat_this.h), the checkpoint at
// `checkpoint`. Throws BeatError (also if fewer than 4 beats are found), Cancelled.
BeatGrid detectBeats(const AudioBuffer &mix, const QString &checkpoint, const ProgressFn &progress = {},
                     const CancelFlag *cancel = nullptr);

// A detector: the mix -> its grid. Throws BeatError, Cancelled.
using BeatDetectFn = std::function<BeatGrid(const AudioBuffer &mix, const ProgressFn &progress, const CancelFlag *cancel)>;

// detectBeats with the installed checkpoint, downloaded first if there is none
// (so: call it from a thread with an event loop, e.g. a QThread).
BeatDetectFn defaultBeatDetector();

// The old stub detector: 120 BPM 4/4 from 0 s to the end of `mix` (tests use it).
// Throws BeatError if the song is too short to have 4 beats.
BeatGrid stubBeats(const AudioBuffer &mix);
// A grid the stub made: recorded as such, or exactly its shape (projects don't
// record the detector).
bool isStubGrid(const BeatGrid &grid, const QString &detector = {});

void writeBeatsFile(const QString &path, const BeatGrid &grid, const QString &detector = BeatDetector);
// nullopt if missing, unreadable or from a newer version. `detector` receives
// the recorded detector (empty if none).
std::optional<BeatGrid> readBeatsFile(const QString &path, QString *detector = nullptr);

// Stereo buffer of `length` frames with a click at each time (seconds, measured
// from `offset`); accents mark bar starts (higher, louder click).
AudioBuffer renderClicks(const std::vector<double> &times, const std::vector<bool> &accents, std::size_t length,
                         int sampleRate, double offset = 0.0);

// The metronome track for a whole song: a click on every beat, accented on beat 1.
AudioBuffer metronomeAudio(const BeatGrid &grid, std::size_t length, int sampleRate);

struct CountIn
{
    AudioBuffer audio; // starting at `start`
    double start = 0; // song time of the first click (seconds; may be negative)
    int beats = 0;
    double tempo = 0; // BPM
};

// `bars` bar(s) of clicks leading into the first beat at or after `position`,
// at the local tempo there, counted so that the song's beat lands on its own
// number: entering on beat 1 -> "1 2 3 4", on beat 3 of 4 -> "3 4 1 2". If that
// beat is so far ahead (an intro before the beat comes in) that the whole
// count-in would fall inside the song, it leads into `position` itself instead
// ("1 2 3 4" at the song's first tempo), so it always plays before the song.
CountIn countIn(const BeatGrid &grid, double position, int sampleRate, int bars = 1);

} // namespace btg
