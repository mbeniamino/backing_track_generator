#pragma once

// Built-in time-stretching and pitch-shifting (a port of the Python app's
// stretch.py).
//
// Time-stretch: a phase vocoder. Each output (synthesis) frame k sits at
// k * hop in the output and reads the input at k * hop / ratio. Its phases are
// advanced by each bin's instantaneous frequency (measured from a second
// analysis frame one hop earlier, so the measurement is exact whatever the
// stretch ratio), with:
// - identity phase locking (Laroche & Dolson): only spectral peaks are advanced
//   by their own frequency; the bins around a peak keep their phase offset to it;
// - stereo coherence: phases computed once on the sum of the channels, the same
//   rotation applied to every channel, so the stereo image doesn't drift;
// - transient phase reset: on a sudden broadband rise in energy (a drum hit),
//   the phases above ResetAboveHz snap back to the input's: sharp attacks.
// Pitch-shift = time-stretch by the pitch ratio, then resample back, in one pass
// together with the tempo change. For voices the spectral envelope (formants)
// is estimated per frame by cepstral liftering and kept in place.
// The window size depends on the instrument (profileFor).

#include "audio.h"
#include "errors.h"
#include "resample.h"

#include <QString>

#include <functional>
#include <memory>
#include <vector>

namespace btg {

namespace stretch {
constexpr int Overlap = 8; // frames per window length (hop = window / Overlap)
constexpr int BlockFrames = 256; // frames per processing step (bounds memory, cancellation latency)
constexpr double TransientRiseDb = 3.0; // a bin "rises" when it gains this much in one hop...
constexpr double TransientFraction = 0.35; // ...and a frame is a transient when this share of its bins rise
constexpr double TransientMinGapS = 0.05; // at most one phase reset per this much input time
constexpr double ResetAboveHz = 150.0; // bass stays phase-continuous through a reset
constexpr double FormantQuefrencyS = 1.0 / 800; // lifter: envelope detail coarser than an 800 Hz voice
constexpr double FormantMaxGainDb = 20.0;
constexpr int MinSemitones = -12, MaxSemitones = 12;
constexpr double SemitoneStep = 0.5; // a quarter of a tone
} // namespace stretch

struct StretchProfile
{
    double windowS = 0.046; // analysis window (rounded to a power of two in samples)
    bool transients = true;
    bool formant = false;
};

StretchProfile profileFor(const QString &trackName);
int windowSize(int sampleRate, const StretchProfile &profile);

// The pitch ratio 2^(semitones/12) as a small fraction num/den (error < 0.03
// cent), semitones in -12..12, rounded to SemitoneStep.
struct PitchFraction
{
    int num = 1, den = 1;
    double value() const { return double(num) / den; }
    bool isUnity() const { return num == den; }
};
PitchFraction pitchFraction(double semitones);

using FractionFn = std::function<void(double)>;

// Stretch to round(frames * ratio) frames without changing the pitch. With
// formantPitch != 1 the spectral envelope is pre-compensated for a later
// resampling by that ratio (profiles with `formant` only).
AudioBuffer timeStretch(const AudioBuffer &x, double ratio, const StretchProfile &profile = {},
                        double formantPitch = 1.0, const CancelFlag *cancel = nullptr,
                        const FractionFn &progress = {});

// Pitch-shift by `semitones` and play at `speed` % of the tempo. About
// frames * 100 / speed frames (the caller fixes the exact length).
AudioBuffer shift(const AudioBuffer &x, double semitones, int speed, const StretchProfile &profile = {},
                  const CancelFlag *cancel = nullptr, const FractionFn &progress = {});

class Vocoder;

// Stereo audio read at random by a StreamShifter: a whole song, or the recent
// part of an endless stream.
class ShifterInput
{
public:
    virtual ~ShifterInput() = default;
    virtual int sampleRate() const = 0;
    // Samples [pos, pos + n) of channel c (0, 1); zeros where there is no audio.
    virtual void read(long long pos, int n, int c, float *out) const = 0;
};

// shift() as a stream, for real-time playback: the output from frame `start`
// on, read(n) frames at a time. Same processing as shift(); starting in the
// middle only costs one window of extra work, and the phases start fresh there
// (inaudible). Not thread-safe: one shifter is used by one thread at a time.
class StreamShifter
{
public:
    StreamShifter(std::shared_ptr<const AudioBuffer> x, double semitones, int speed,
                  const StretchProfile &profile = {}, long long start = 0);
    StreamShifter(std::shared_ptr<const ShifterInput> x, double semitones, int speed,
                  const StretchProfile &profile = {}, long long start = 0);
    ~StreamShifter();
    StreamShifter(const StreamShifter &) = delete;
    StreamShifter &operator=(const StreamShifter &) = delete;

    // The next n output frames (interleaved stereo) into out (2 * n floats).
    void read(long long n, float *out);
    std::vector<float> read(long long n);

private:
    long long firstNeeded(long long m) const;
    void fill(long long end);

    std::shared_ptr<const ShifterInput> m_x;
    std::unique_ptr<Vocoder> m_voc;
    std::shared_ptr<const ResampleKernel> m_kernel; // null when not resampling
    long long m_pos = 0; // next output frame
    long long m_bufStart = 0; // stretched samples [bufStart, bufStart + frames) are in m_buf
    std::vector<float> m_buf; // interleaved stereo
    std::vector<float> m_scratch;
};

} // namespace btg
