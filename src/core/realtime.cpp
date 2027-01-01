#include "realtime.h"

#include "stretch.h"
#include "threadpool.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <future>

namespace btg {

using namespace realtime;

namespace {
constexpr auto IdleWait = std::chrono::milliseconds(50);
}

struct StreamSession::Segment
{
    struct Chunk
    {
        long long first;
        std::vector<std::vector<float>> datas; // per track, interleaved stereo
        long long frames() const { return (long long)datas[0].size() / 2; }
    };

    std::vector<std::unique_ptr<StreamShifter>> shifters;
    long long start = 0; // first frame still held
    long long end = 0; // frames [start, end) are ready
    std::deque<Chunk> chunks;

    bool holds(long long pos) const { return start <= pos && pos < end; }

    // Copy what this segment holds of [pos, pos + n) into out.
    void read(int track, long long pos, long long n, float *out) const
    {
        for (const Chunk &c : chunks) {
            const long long a = std::max(pos, c.first), b = std::min(pos + n, c.first + c.frames());
            if (a < b)
                std::copy(c.datas[track].begin() + 2 * (a - c.first), c.datas[track].begin() + 2 * (b - c.first),
                          out + 2 * (a - pos));
        }
    }

    // Drop chunks that end before `before`.
    void trim(long long before)
    {
        while (!chunks.empty() && chunks.front().first + chunks.front().frames() <= before) {
            start = chunks.front().first + chunks.front().frames();
            chunks.pop_front();
        }
    }
};

StreamSession::StreamSession(std::vector<NamedAudio> tracks, int sampleRate, double semitones, int speed,
                             long long length, long long start, int workers)
    : m_tracks(std::move(tracks)), m_sampleRate(sampleRate), m_semitones(semitones), m_speed(speed),
      m_length(length), m_ahead((long long)(AheadS * sampleRate)), m_low((long long)(LowS * sampleRate)),
      m_prime((long long)(PrimeS * sampleRate)), m_slack((long long)(SlackS * sampleRate)),
      m_history((long long)(HistoryS * sampleRate)), m_wantJumps{start}
{
    // Build the resampling kernel now, on the caller's thread: the rendering
    // thread creates shifters with the lock held, which the audio thread waits on.
    if (const PitchFraction pitch = pitchFraction(semitones); !pitch.isUnity())
        resampleKernel(pitch.den, pitch.num);
    // One core is left for the audio callback and the UI.
    if (workers <= 0)
        workers = std::max(1, std::min(int(m_tracks.size()), int(std::thread::hardware_concurrency()) - 1));
    m_pool = std::make_unique<ThreadPool>(workers);
    m_thread = std::thread([this] { run(); });
}

StreamSession::~StreamSession()
{
    close();
    if (m_thread.joinable())
        m_thread.join();
}

void StreamSession::setWants(std::optional<long long> play, const std::vector<long long> &jumps,
                             const std::vector<long long> &keep)
{
    std::lock_guard lock(m_mutex);
    const bool changed = play != m_wantPlay || jumps != m_wantJumps || keep != m_wantKeep;
    m_wantPlay = play;
    m_wantJumps = jumps;
    m_wantKeep = keep;
    if (changed)
        m_wake.notify_one();
}

std::shared_ptr<StreamSession::Segment> StreamSession::segmentAt(long long pos) const
{
    if (m_play && m_play->holds(pos))
        return m_play; // read the playhead's run consistently from one segment
    for (const auto &s : m_segments)
        if (s->holds(pos))
            return s;
    return nullptr;
}

long long StreamSession::available(long long pos) const
{
    if (pos >= m_length)
        return 0;
    std::lock_guard lock(m_mutex);
    const auto seg = segmentAt(pos);
    return seg ? seg->end - pos : 0;
}

void StreamSession::read(int track, long long pos, long long n, float *out) const
{
    std::fill(out, out + 2 * n, 0.0f);
    std::lock_guard lock(m_mutex);
    if (const auto seg = segmentAt(pos))
        seg->read(track, pos, n, out);
}

void StreamSession::close()
{
    std::lock_guard lock(m_mutex);
    m_closed = true;
    m_segments.clear();
    m_play.reset();
    m_wake.notify_one();
}

bool StreamSession::closed() const
{
    std::lock_guard lock(m_mutex);
    return m_closed;
}

std::optional<QString> StreamSession::error() const
{
    std::lock_guard lock(m_mutex);
    return m_error;
}

bool StreamSession::waitReady(long long pos, double timeoutS) const
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutS);
    while (std::chrono::steady_clock::now() < deadline) {
        if (available(pos) > 0)
            return true;
        if (error())
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

// ----- rendering thread ---------------------------------------------------------

std::shared_ptr<StreamSession::Segment> StreamSession::newSegment(long long pos)
{
    pos = std::clamp(pos, 0LL, m_length);
    auto seg = std::make_shared<Segment>();
    for (const NamedAudio &t : m_tracks)
        seg->shifters.push_back(
            std::make_unique<StreamShifter>(t.audio, m_semitones, m_speed, profileFor(t.name), pos));
    seg->start = seg->end = pos;
    m_segments.push_back(seg);
    return seg;
}

// Match segments to the wants, drop the rest, and pick the next rendering
// step. Called with the lock held.
std::optional<StreamSession::Step> StreamSession::plan()
{
    const std::optional<long long> play = m_wantPlay;
    if (play && !(m_play && m_play->start <= *play && *play <= m_play->end)) {
        // The playhead left its segment: continue in one that holds it, or start one.
        m_play.reset();
        for (const auto &s : m_segments)
            if (s->start <= *play && *play <= s->end) {
                m_play = s;
                break;
            }
        if (!m_play && *play < m_length)
            m_play = newSegment(*play);
    }
    if (!play)
        m_play.reset();

    std::vector<std::pair<long long, std::shared_ptr<Segment>>> jumps;
    for (long long j : m_wantJumps) {
        if (std::any_of(jumps.begin(), jumps.end(), [&](const auto &p) { return p.first == j; }))
            continue;
        std::shared_ptr<Segment> seg;
        for (const auto &s : m_segments)
            if (s != m_play && s->start <= j && j <= s->end + m_slack) {
                seg = s;
                break;
            }
        if (!seg && m_play && m_play->holds(j))
            continue; // already ready in the playhead's segment
        if (!seg && j >= 0 && j < m_length)
            seg = newSegment(j);
        if (seg)
            jumps.emplace_back(j, seg);
    }

    std::vector<std::shared_ptr<Segment>> kept;
    for (const auto &s : m_segments) {
        bool used = s == m_play;
        for (const auto &[j, js] : jumps)
            used = used || s == js;
        for (long long k : m_wantKeep)
            used = used || (s->start <= k && k <= s->end);
        if (used)
            kept.push_back(s);
    }
    m_segments = std::move(kept);

    if (m_play && play) {
        long long before = *play - m_history;
        for (long long k : m_wantKeep)
            if (m_play->holds(k))
                before = std::min(before, k);
        m_play->trim(before);
    }

    auto step = [&](const std::shared_ptr<Segment> &seg) {
        // Small chunks first (a new segment is ready soon), then larger ones.
        const long long size = std::min<long long>(Chunk, std::max<long long>(FirstChunk, seg->end - seg->start));
        return Step{seg, std::min(size, m_length - seg->end)};
    };
    if (m_play && m_play->end < m_length && m_play->end - *play < m_low)
        return step(m_play);
    for (const auto &[j, seg] : jumps)
        if (seg->end < m_length && seg->end - std::max(j, seg->start) < m_prime)
            return step(seg);
    if (m_play && m_play->end < m_length && m_play->end - *play < m_ahead)
        return step(m_play);
    return std::nullopt;
}

void StreamSession::run()
{
    for (;;) {
        std::optional<Step> task;
        {
            std::unique_lock lock(m_mutex);
            if (m_closed)
                return;
            task = plan();
            if (!task) {
                m_wake.wait_for(lock, IdleWait);
                continue;
            }
        }
        const std::shared_ptr<Segment> seg = task->segment;
        const long long n = task->frames;
        Segment::Chunk chunk{seg->end, {}};
        try {
            std::vector<std::future<std::vector<float>>> futures;
            for (const auto &sh : seg->shifters) {
                StreamShifter *s = sh.get();
                futures.push_back(m_pool->submit([s, n] { return s->read(n); }));
            }
            std::exception_ptr error;
            for (auto &f : futures) { // wait for all: the shifters belong to the segment
                try {
                    chunk.datas.push_back(f.get());
                } catch (...) {
                    if (!error)
                        error = std::current_exception();
                }
            }
            if (error)
                std::rethrow_exception(error);
        } catch (const std::exception &e) {
            std::lock_guard lock(m_mutex);
            m_error = QStringLiteral("Real-time processing failed: %1").arg(QString::fromUtf8(e.what()));
            m_closed = true;
            m_segments.clear();
            m_play.reset();
            return;
        }
        std::lock_guard lock(m_mutex);
        if (m_closed)
            return;
        if (std::find(m_segments.begin(), m_segments.end(), seg) != m_segments.end()) { // not dropped meanwhile
            seg->chunks.push_back(std::move(chunk));
            seg->end += n;
        }
    }
}

} // namespace btg
