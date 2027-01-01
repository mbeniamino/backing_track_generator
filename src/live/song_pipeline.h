#pragma once

// The songs' path in the live app: audio goes in as it is played, and comes
// out separated, transposed and mixed, a fixed delay later.
//
// Streaming separation: the model sees 7.8 s segments. Every hop a segment
// ending at the newest audio is separated, and only the last hop of it (before
// ContextS of audio to come) is used, crossfaded with the previous ones. The
// delay is then
//   hop + crossfade + context + time to separate a segment + output buffers.
// The time depends on the computer, so the hop and the delay do too: tune().
// If a segment is late the output pauses, and the delay grows by that much.
//
// Threads: push() and pull() are for audio callbacks (no locks, no
// allocations); one thread plans segments, puts them together and transposes,
// a fraction of a second ahead of the output. Mute, solo and volume are
// applied in pull(), so they are immediate.

#include "errors.h"
#include "ring.h"

#include <QString>
#include <QStringList>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace btg {
class StreamShifter;
class ThreadPool;
} // namespace btg

namespace btg::live {

constexpr int SongRate = 44100; // the model's
constexpr double MinHopS = 0.75; // less would shorten the delay, but use more processor
constexpr double CrossfadeS = 0.05;
constexpr double ContextS = 0.1; // more audio after the hop improves the separation very little
constexpr double MinDelayS = 1.0, MaxDelayS = 20.0;

// Separates one segment: `in` holds segmentFrames interleaved stereo frames;
// returns frames [first, first + n) of every stem, one after the other. Called
// from worker `worker` (0 .. workers - 1), never concurrently for one worker.
using SegmentFn = std::function<std::vector<float>(int worker, const float *in, int first, int n, const CancelFlag *)>;

struct PipelineConfig
{
    QStringList stems; // in the order of SegmentFn's output
    int segmentFrames = 0;
    int workers = 1; // segments separated at the same time
    int hop = int(MinHopS * SongRate);
    int crossfade = int(CrossfadeS * SongRate);
    int context = int(ContextS * SongRate);
    double delayS = 2.0;
};

// Choose the hop and the shortest safe delay for a computer that separates a
// segment (one at a time) in `segmentSeconds`.
void tune(PipelineConfig &config, double segmentSeconds);

// Separation uses all cores a good part of the time: let the desktop (and the
// player being recorded) go before the calling thread. The audio callbacks are
// real-time threads, which always do.
void lowerPriority();

class SongPipeline
{
public:
    SongPipeline(PipelineConfig config, SegmentFn separate);
    ~SongPipeline();
    SongPipeline(const SongPipeline &) = delete;
    SongPipeline &operator=(const SongPipeline &) = delete;

    const QStringList &stems() const { return m_config.stems; }
    double configuredDelay() const { return m_config.delayS; }

    // ----- audio callbacks (interleaved stereo at SongRate) -----
    void push(const float *in, int frames);
    void pull(float *out, int frames); // overwrites `out`

    // ----- controls (any thread) -----
    void setGain(int stem, float gain); // linear
    void setMute(int stem, bool mute);
    void setSolo(int stem, bool solo);
    void setMasterGain(float gain);
    void setSemitones(double semitones);
    // The delay aimed for. Applied at once: skips or adds silence.
    void setDelay(double seconds);

    // ----- state -----
    bool audible(int stem) const;
    float takePeak(int stem); // the highest level played since the last call
    double delay() const; // the actual delay now, in seconds
    bool playing() const { return m_playing.load(); } // false: filling the buffers
    long long interruptions() const { return m_interruptions.load(); } // times the audio wasn't ready
    double segmentSeconds() const { return m_segmentSeconds.load(); } // time taken by the last segment
    QString error() const; // separation failure (empty: none)

private:
    class StemHistory;
    struct Stem
    {
        std::atomic<float> gain{1.0f};
        std::atomic<bool> mute{false}, solo{false};
        std::atomic<float> peak{0.0f};
        float level = 0.0f; // gain applied now (audio thread)
        std::shared_ptr<StemHistory> history;
        std::unique_ptr<StreamShifter> shifter;
        std::vector<float> tail; // the last hop's crossfade
    };
    struct Job
    {
        std::future<std::vector<float>> result; // invalid: silence
        bool silent = false;
    };

    void run();
    void takeInput();
    void planSegments();
    void assemble();
    bool render();
    void renderStem(Stem &stem, StreamShifter *shifter, float *out);
    void fail(const QString &message);

    const PipelineConfig m_config;
    const SegmentFn m_separate;
    const int m_stemCount;
    std::vector<std::unique_ptr<Stem>> m_stems;

    Ring<float> m_input, m_output; // output: all stems' channels interleaved
    std::atomic<long long> m_pushed{0}, m_lost{0}; // input frames received; dropped (m_input full)
    std::atomic<double> m_semitones{0};
    std::atomic<float> m_master{1.0f};
    float m_masterLevel = 1.0f;
    std::atomic<double> m_delayTarget;
    std::atomic<bool> m_delayChanged{false}, m_playing{false};
    std::atomic<long long> m_interruptions{0};
    std::atomic<double> m_segmentSeconds{0};
    std::vector<float> m_pullBuf;

    // the pipeline thread's
    std::vector<float> m_mix; // recent input, from frame m_mixStart on
    long long m_mixStart = 0, m_received = 0;
    long long m_hopsPlanned = 0, m_hopsDone = 0;
    std::deque<Job> m_jobs; // hops m_hopsDone .. m_hopsPlanned - 1
    long long m_renderPos = 0; // next song frame to render
    long long m_silence = 0; // frames of silence to insert first
    bool m_started = false;
    double m_renderedSemitones = 0;
    std::vector<float> m_block, m_old, m_frames;
    std::atomic<long long> m_renderedPos{0}; // for delay()
    std::vector<int> m_freeWorkers;
    std::mutex m_workerMutex;

    mutable std::mutex m_errorMutex;
    QString m_error;
    CancelFlag m_stop{false};
    std::mutex m_wakeMutex;
    std::condition_variable m_wake;
    std::unique_ptr<ThreadPool> m_pool;
    std::thread m_thread;
};

} // namespace btg::live
