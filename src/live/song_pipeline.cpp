#include "song_pipeline.h"

#include "stretch.h"
#include "threadpool.h"

#include <chrono>
#include <cmath>

#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace btg::live {

namespace {

constexpr int BlockFrames = 1024; // rendered at a time
constexpr int OutputAhead = 4 * BlockFrames; // rendered ahead of pull() (~93 ms)
// How far past the frame it renders a shifter reads: up to 1.5 windows (bass:
// 4096 samples) plus the resampling kernel, at the lowest pitch.
constexpr int ShiftAhead = 8192;
constexpr int RestartFrames = SongRate / 4; // after an interruption, wait until this much more is ready
constexpr float SilenceLevel = 1e-5f;
constexpr int GainRampFrames = SongRate / 100;
constexpr auto PollInterval = std::chrono::milliseconds(4);

} // namespace

void lowerPriority()
{
#ifdef __linux__
    setpriority(PRIO_PROCESS, id_t(gettid()), 10);
#endif
}

void tune(PipelineConfig &config, double segmentSeconds)
{
    // Segments sometimes take longer, when other programs are busy.
    const double slow = 1.6 * segmentSeconds;
    const double hop = std::max(MinHopS, slow);
    const double buffers = double(ShiftAhead + OutputAhead + 2 * BlockFrames) / SongRate;
    config.workers = 1;
    config.hop = int(hop * SongRate);
    config.delayS =
        std::clamp(hop + double(config.crossfade + config.context) / SongRate + slow + buffers, MinDelayS, MaxDelayS);
}

// The recent part of a separated stem.
class SongPipeline::StemHistory : public ShifterInput
{
public:
    explicit StemHistory(long long capacity) : m_capacity(capacity), m_data(std::size_t(capacity) * 2, 0.0f) {}

    long long end() const { return m_end; }
    void append(const float *in, long long frames)
    {
        for (long long i = 0; i < frames; ++i, ++m_end) {
            const std::size_t at = std::size_t(m_end % m_capacity) * 2;
            m_data[at] = in[2 * i];
            m_data[at + 1] = in[2 * i + 1];
        }
    }
    int sampleRate() const override { return SongRate; }
    void read(long long pos, int n, int c, float *out) const override
    {
        const long long first = std::max(0LL, m_end - m_capacity);
        for (int i = 0; i < n; ++i) {
            const long long p = pos + i;
            out[i] = p >= first && p < m_end ? m_data[std::size_t(p % m_capacity) * 2 + c] : 0.0f;
        }
    }

private:
    const long long m_capacity;
    std::vector<float> m_data;
    long long m_end = 0;
};

SongPipeline::SongPipeline(PipelineConfig config, SegmentFn separate)
    : m_config(std::move(config)), m_separate(std::move(separate)), m_stemCount(int(m_config.stems.size())),
      m_input(SongRate * 2 * 4), m_output(std::size_t(OutputAhead + BlockFrames) * 2 * m_stemCount),
      m_delayTarget(m_config.delayS), m_pullBuf(std::size_t(BlockFrames) * 2 * m_stemCount)
{
    // Rendering can be as far behind the separation as the longest delay.
    const long long history = (long long)(MaxDelayS * SongRate) + 2 * m_config.hop + m_config.segmentFrames;
    for (int i = 0; i < m_stemCount; ++i) {
        auto stem = std::make_unique<Stem>();
        stem->history = std::make_shared<StemHistory>(history);
        stem->tail.assign(std::size_t(m_config.crossfade) * 2, 0.0f);
        m_stems.push_back(std::move(stem));
    }
    // Silence before the beginning, so that the first segments are whole.
    m_mixStart = -m_config.segmentFrames;
    m_mix.assign(std::size_t(m_config.segmentFrames) * 2, 0.0f);
    m_block.resize(std::size_t(BlockFrames) * 2);
    m_old.resize(m_block.size());
    m_frames.resize(m_block.size() * m_stemCount);
    for (int i = 0; i < m_config.workers; ++i)
        m_freeWorkers.push_back(i);
    m_pool = std::make_unique<ThreadPool>(m_config.workers);
    m_thread = std::thread([this] { run(); });
}

SongPipeline::~SongPipeline()
{
    m_stop = true;
    m_wake.notify_all();
    m_thread.join();
    m_pool.reset(); // runs what is queued: each job stops at once
}

// ----- audio callbacks ------------------------------------------------------------

void SongPipeline::push(const float *in, int frames)
{
    if (m_input.write(in, std::size_t(frames) * 2))
        m_pushed.fetch_add(frames, std::memory_order_relaxed);
    else
        m_lost.fetch_add(frames, std::memory_order_relaxed);
}

void SongPipeline::pull(float *out, int frames)
{
    bool anySolo = false;
    for (const auto &s : m_stems)
        anySolo = anySolo || s->solo.load(std::memory_order_relaxed);
    const float master = m_master.load(std::memory_order_relaxed);
    const int channels = 2 * m_stemCount;

    while (frames > 0) {
        const int n = std::min(frames, BlockFrames);
        std::fill_n(out, 2 * n, 0.0f);
        const bool play = m_playing.load(std::memory_order_acquire);
        if (play && !m_output.read(m_pullBuf.data(), std::size_t(n) * channels)) {
            m_playing.store(false, std::memory_order_release); // until the buffers are filled again
            m_interruptions.fetch_add(1, std::memory_order_relaxed);
        } else if (play) {
            for (int s = 0; s < m_stemCount; ++s) {
                Stem &stem = *m_stems[s];
                const bool on = anySolo ? stem.solo.load(std::memory_order_relaxed)
                                        : !stem.mute.load(std::memory_order_relaxed);
                const float target = on ? stem.gain.load(std::memory_order_relaxed) : 0.0f;
                const float step = 1.0f / GainRampFrames;
                float peak = 0.0f;
                const float *in = m_pullBuf.data() + 2 * s;
                for (int i = 0; i < n; ++i, in += channels) {
                    stem.level += std::clamp(target - stem.level, -step, step);
                    const float l = in[0] * stem.level, r = in[1] * stem.level;
                    out[2 * i] += l;
                    out[2 * i + 1] += r;
                    peak = std::max({peak, std::abs(l), std::abs(r)});
                }
                if (peak > stem.peak.load(std::memory_order_relaxed))
                    stem.peak.store(peak, std::memory_order_relaxed);
            }
            for (int i = 0; i < n; ++i) {
                m_masterLevel += std::clamp(master - m_masterLevel, -1.0f / GainRampFrames, 1.0f / GainRampFrames);
                out[2 * i] *= m_masterLevel;
                out[2 * i + 1] *= m_masterLevel;
            }
        }
        out += 2 * n;
        frames -= n;
    }
}

// ----- controls -------------------------------------------------------------------

void SongPipeline::setGain(int stem, float gain) { m_stems.at(stem)->gain = gain; }
void SongPipeline::setMute(int stem, bool mute) { m_stems.at(stem)->mute = mute; }
void SongPipeline::setSolo(int stem, bool solo) { m_stems.at(stem)->solo = solo; }
void SongPipeline::setMasterGain(float gain) { m_master = gain; }

void SongPipeline::setSemitones(double semitones)
{
    semitones = std::clamp<double>(semitones, stretch::MinSemitones, stretch::MaxSemitones);
    // Build the resampling kernel (cached) here rather than while rendering.
    if (const PitchFraction pitch = pitchFraction(semitones); !pitch.isUnity())
        resampleKernel(pitch.den, pitch.num);
    m_semitones = semitones;
}

void SongPipeline::setDelay(double seconds)
{
    m_delayTarget = std::clamp(seconds, MinDelayS, MaxDelayS);
    m_delayChanged = true;
}

bool SongPipeline::audible(int stem) const
{
    for (const auto &s : m_stems)
        if (s->solo)
            return m_stems.at(stem)->solo;
    return !m_stems.at(stem)->mute;
}

float SongPipeline::takePeak(int stem) { return m_stems.at(stem)->peak.exchange(0.0f); }

double SongPipeline::delay() const
{
    const double buffered = double(m_output.readable()) / (2 * m_stemCount);
    return std::max(0.0, (double(m_pushed.load()) - double(m_renderedPos.load()) + buffered) / SongRate);
}

QString SongPipeline::error() const
{
    std::lock_guard lock(m_errorMutex);
    return m_error;
}

void SongPipeline::fail(const QString &message)
{
    std::lock_guard lock(m_errorMutex);
    if (m_error.isEmpty())
        m_error = message;
}

// ----- the pipeline thread ----------------------------------------------------------

void SongPipeline::run()
{
    while (!m_stop) {
        try {
            takeInput();
            planSegments();
            assemble();
            while (!m_stop && render()) { }
        } catch (const std::exception &e) {
            fail(QString::fromUtf8(e.what()));
        }
        std::unique_lock lock(m_wakeMutex);
        m_wake.wait_for(lock, PollInterval, [this] { return m_stop.load(); });
    }
}

void SongPipeline::takeInput()
{
    const std::size_t frames = m_input.readable() / 2;
    if (!frames)
        return;
    const std::size_t old = m_mix.size();
    m_mix.resize(old + 2 * frames);
    m_input.read(m_mix.data() + old, 2 * frames);
    m_received += (long long)frames;
}

void SongPipeline::planSegments()
{
    const int segment = m_config.segmentFrames, hop = m_config.hop;
    const int used = hop + m_config.crossfade; // frames taken from each segment
    for (;;) {
        const long long end = (m_hopsPlanned + 1) * hop + m_config.crossfade + m_config.context;
        if (end > m_received)
            break;
        const float *in = m_mix.data() + 2 * (end - segment - m_mixStart);
        const int first = segment - m_config.context - used;
        Job job;
        // Nothing to separate in silence; and a computer that is too slow must
        // not pile up segments forever: it gets gaps instead.
        job.silent = std::all_of(in + 2 * first, in + 2 * (first + used),
                                 [](float v) { return std::abs(v) < SilenceLevel; })
                     || int(m_jobs.size()) >= 3 * m_config.workers;
        if (!job.silent) {
            auto audio = std::make_shared<std::vector<float>>(in, in + 2 * segment);
            job.result = m_pool->submit([this, audio, first, used] {
                checkCancel(&m_stop);
                thread_local const bool lowered = (lowerPriority(), true);
                (void)lowered;
                int worker;
                {
                    std::lock_guard lock(m_workerMutex);
                    worker = m_freeWorkers.back();
                    m_freeWorkers.pop_back();
                }
                struct Release
                {
                    SongPipeline *p;
                    int worker;
                    ~Release()
                    {
                        std::lock_guard lock(p->m_workerMutex);
                        p->m_freeWorkers.push_back(worker);
                    }
                } release{this, worker};
                const auto t0 = std::chrono::steady_clock::now();
                auto out = m_separate(worker, audio->data(), first, used, &m_stop);
                m_segmentSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return out;
            });
        }
        m_jobs.push_back(std::move(job));
        ++m_hopsPlanned;
    }
    // Keep what the next segment needs; move the data only once in a while.
    const long long next = (m_hopsPlanned + 1) * hop + m_config.crossfade + m_config.context - segment;
    if (next - m_mixStart > segment) {
        m_mix.erase(m_mix.begin(), m_mix.begin() + 2 * (next - m_mixStart));
        m_mixStart = next;
    }
}

void SongPipeline::assemble()
{
    const int hop = m_config.hop, fade = m_config.crossfade;
    while (!m_jobs.empty()) {
        Job &job = m_jobs.front();
        std::vector<float> out;
        if (!job.silent) {
            if (job.result.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return;
            try {
                out = job.result.get();
            } catch (const Cancelled &) {
            } catch (const std::exception &e) {
                fail(QString::fromUtf8(e.what()));
            }
        }
        out.resize(std::size_t(hop + fade) * 2 * m_stemCount, 0.0f);
        for (int s = 0; s < m_stemCount; ++s) {
            Stem &stem = *m_stems[s];
            float *x = out.data() + std::size_t(hop + fade) * 2 * s;
            for (int i = 0; i < fade; ++i) {
                const float in = (i + 0.5f) / fade;
                for (int c = 0; c < 2; ++c) {
                    x[2 * i + c] = x[2 * i + c] * in + stem.tail[2 * i + c];
                    stem.tail[2 * i + c] = x[2 * (hop + i) + c] * (1 - in);
                }
            }
            stem.history->append(x, hop);
        }
        m_jobs.pop_front();
        ++m_hopsDone;
    }
}

void SongPipeline::renderStem(Stem &stem, StreamShifter *shifter, float *out)
{
    if (shifter) {
        shifter->read(BlockFrames, out);
        return;
    }
    float channel[BlockFrames];
    for (int c = 0; c < 2; ++c) {
        stem.history->read(m_renderPos, BlockFrames, c, channel);
        for (int i = 0; i < BlockFrames; ++i)
            out[2 * i + c] = channel[i];
    }
}

// Render a block if it is needed and possible; false: nothing to do now.
bool SongPipeline::render()
{
    const long long ready = m_hopsDone * m_config.hop;
    const long long delay = (long long)(m_delayTarget.load() * SongRate);
    const long long buffered = (long long)m_output.readable() / (2 * m_stemCount);

    if (!m_started) {
        if (m_received < delay)
            return false;
        // delay() is right from the first frame on.
        m_renderPos = m_received - delay;
        m_started = true;
        m_delayChanged = false;
        m_renderedPos = m_renderPos;
    } else if (m_delayChanged.exchange(false)) {
        const long long target = m_received - delay + buffered;
        m_silence = 0;
        if (target >= m_renderPos) {
            m_renderPos = target; // skip ahead
            for (auto &s : m_stems)
                s->shifter.reset();
            m_renderedSemitones = 0; // recreated below, from the new position
        } else {
            m_silence = m_renderPos - target;
        }
    }

    if (!m_playing.load(std::memory_order_acquire) && buffered >= OutputAhead
        && ready >= m_renderPos + ShiftAhead + RestartFrames)
        m_playing.store(true, std::memory_order_release);
    if (buffered >= OutputAhead)
        return false;
    if (m_silence > 0) {
        std::fill(m_frames.begin(), m_frames.end(), 0.0f);
        m_output.write(m_frames.data(), m_frames.size());
        m_silence -= BlockFrames;
        return true;
    }
    if (ready < m_renderPos + BlockFrames + ShiftAhead)
        return false;

    const double semitones = m_semitones;
    const bool change = semitones != m_renderedSemitones;
    for (int s = 0; s < m_stemCount; ++s) {
        Stem &stem = *m_stems[s];
        renderStem(stem, stem.shifter.get(), m_block.data());
        if (change) { // crossfade to the new pitch over this block
            m_old.swap(m_block);
            stem.shifter = semitones == 0
                               ? nullptr
                               : std::make_unique<StreamShifter>(std::shared_ptr<const ShifterInput>(stem.history),
                                                                 semitones, 100, profileFor(m_config.stems[s]),
                                                                 m_renderPos);
            renderStem(stem, stem.shifter.get(), m_block.data());
            for (int i = 0; i < BlockFrames; ++i) {
                const float in = (i + 0.5f) / BlockFrames;
                for (int c = 0; c < 2; ++c)
                    m_block[2 * i + c] = m_block[2 * i + c] * in + m_old[2 * i + c] * (1 - in);
            }
        }
        for (int i = 0; i < BlockFrames; ++i)
            for (int c = 0; c < 2; ++c)
                m_frames[std::size_t(i) * 2 * m_stemCount + 2 * s + c] = m_block[2 * i + c];
    }
    m_renderedSemitones = semitones;
    m_output.write(m_frames.data(), m_frames.size());
    m_renderPos += BlockFrames;
    m_renderedPos = m_renderPos;
    return true;
}

} // namespace btg::live
