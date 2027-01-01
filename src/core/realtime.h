#pragma once

// Real-time transposition and tempo change for playback (a port of the Python
// app's realtime.py).
//
// A StreamSession renders every track at one (semitones, speed) setting with
// StreamShifter, in background threads, just ahead of where the audio engine
// needs it. The engine says what it needs (setWants) from its audio callback,
// and reads the rendered audio (available / read).
//
// The rendered audio lives in *segments*: contiguous runs of output frames,
// each produced by its own shifters. There are three kinds of wants:
// - the playhead: its segment is kept AheadS ahead (if the playhead isn't in a
//   segment, e.g. after a seek, a new one starts there);
// - jump targets (a pending seek, the loop start, where a new setting will take
//   over): a segment is primed PrimeS from there, so the jump is seamless;
// - positions to keep (the old position during a crossfade): no rendering, but
//   the segment holding them isn't dropped.
// Everything else is dropped. All tracks of a segment are rendered in lockstep
// (in parallel), so a segment's frames are ready for every track or for none.

#include "transpose.h"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace btg {

class ThreadPool;

namespace realtime {
constexpr double AheadS = 1.0; // keep this much ready ahead of the playhead
constexpr double LowS = 0.4; // below this the playhead's segment has priority over priming jumps
constexpr double PrimeS = 0.3; // prepare this much from a jump target
constexpr double SlackS = 0.5; // a moving jump target still belongs to a segment this far past its end
constexpr double HistoryS = 0.1; // keep this much behind the playhead
constexpr int FirstChunk = 2048; // a new segment starts with chunks this small, so it's ready soon...
constexpr int Chunk = 8192; // ...and doubles up to this (larger chunks amortise per-step overhead)
} // namespace realtime

class StreamSession
{
public:
    // Renders `tracks` pitch-shifted by `semitones` at `speed` %. Output frames
    // are frames of the audio at that speed: the session is `length` frames long.
    // Until told otherwise it prepares `start`.
    StreamSession(std::vector<NamedAudio> tracks, int sampleRate, double semitones, int speed, long long length,
                  long long start = 0, int workers = 0);
    ~StreamSession(); // stops and joins the rendering threads
    StreamSession(const StreamSession &) = delete;
    StreamSession &operator=(const StreamSession &) = delete;

    double semitones() const { return m_semitones; }
    int speed() const { return m_speed; }
    long long length() const { return m_length; }
    int trackCount() const { return int(m_tracks.size()); }

    // ----- for the engine (audio thread): cheap, never blocks for long -----
    void setWants(std::optional<long long> play, const std::vector<long long> &jumps = {},
                  const std::vector<long long> &keep = {});
    // How many frames from `pos` on are ready (0: none yet).
    long long available(long long pos) const;
    // Frames [pos, pos + n) of one track into `out` (interleaved stereo); zeros where not ready.
    void read(int track, long long pos, long long n, float *out) const;

    // Stop rendering (doesn't wait).
    void close();
    bool closed() const;
    // The rendering failure, if any (the session is then closed).
    std::optional<QString> error() const;

    // Block until audio at `pos` is ready (tests, offline use).
    bool waitReady(long long pos, double timeoutS = 5.0) const;

private:
    struct Segment;
    std::shared_ptr<Segment> newSegment(long long pos);
    std::shared_ptr<Segment> segmentAt(long long pos) const;
    struct Step
    {
        std::shared_ptr<Segment> segment;
        long long frames;
    };
    std::optional<Step> plan();
    void run();

    const std::vector<NamedAudio> m_tracks;
    const int m_sampleRate;
    const double m_semitones;
    const int m_speed;
    const long long m_length;
    const long long m_ahead, m_low, m_prime, m_slack, m_history;

    mutable std::mutex m_mutex;
    std::condition_variable m_wake;
    std::vector<std::shared_ptr<Segment>> m_segments;
    std::shared_ptr<Segment> m_play;
    std::optional<long long> m_wantPlay;
    std::vector<long long> m_wantJumps;
    std::vector<long long> m_wantKeep;
    bool m_closed = false;
    std::optional<QString> m_error;

    std::unique_ptr<ThreadPool> m_pool;
    std::thread m_thread;
};

} // namespace btg
