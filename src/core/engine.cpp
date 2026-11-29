#include "engine.h"

#include <portaudio.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace btg {

using namespace engine;

namespace {

long long roundEven(double x)
{
    return (long long)std::nearbyint(x);
}

int paCallback(const void *, void *output, unsigned long frames, const PaStreamCallbackTimeInfo *,
               PaStreamCallbackFlags flags, void *user)
{
    auto *engine = static_cast<AudioEngine *>(user);
    if (flags & paOutputUnderflow)
        engine->countUnderrun();
    engine->renderBlock(static_cast<float *>(output), int(frames));
    return paContinue;
}

} // namespace

AudioEngine::AudioEngine(bool useDevice) : m_useDevice(useDevice)
{
    m_deadSessions.reserve(64);
    m_deadAudio.reserve(256);
    if (m_useDevice) {
        const PaError err = Pa_Initialize();
        m_paInitialized = err == paNoError;
        if (!m_paInitialized)
            m_deviceError = QStringLiteral("Could not start the audio system: %1").arg(QString::fromUtf8(Pa_GetErrorText(err)));
    }
}

AudioEngine::~AudioEngine()
{
    close();
    if (m_paInitialized)
        Pa_Terminate();
}

QString AudioEngine::deviceError() const
{
    std::lock_guard lock(m_mutex);
    return m_deviceError;
}

// ----- garbage (things the audio thread lets go of) ----------------------------------

void AudioEngine::discard(std::shared_ptr<StreamSession> s)
{
    if (!s)
        return;
    s->close(); // doesn't wait
    m_deadSessions.push_back(std::move(s));
}

void AudioEngine::discard(AudioPtr a)
{
    if (a)
        m_deadAudio.push_back(std::move(a));
}

void AudioEngine::releaseGarbage()
{
    std::vector<std::shared_ptr<StreamSession>> sessions;
    std::vector<AudioPtr> audio;
    {
        std::lock_guard lock(m_mutex);
        if (m_deadSessions.empty() && m_deadAudio.empty())
            return;
        sessions.assign(std::make_move_iterator(m_deadSessions.begin()), std::make_move_iterator(m_deadSessions.end()));
        audio.assign(std::make_move_iterator(m_deadAudio.begin()), std::make_move_iterator(m_deadAudio.end()));
        m_deadSessions.clear(); // keeps the capacity: no allocation in the audio thread
        m_deadAudio.clear();
    }
    // destroyed here, outside the lock (sessions join their threads)
}

AudioPtr AudioEngine::fit(const AudioPtr &d, long long length) const
{
    if (!d || (long long)d->frames() == length)
        return d;
    auto out = std::make_shared<AudioBuffer>(std::size_t(length), d->sampleRate);
    const std::size_t n = std::min<std::size_t>(d->samples.size(), out->samples.size());
    std::copy_n(d->samples.begin(), n, out->samples.begin());
    return out;
}

// ----- loading ------------------------------------------------------------------------

void AudioEngine::load(std::vector<Track> tracks, int sampleRate)
{
    long long length = 0;
    for (const Track &t : tracks)
        length = std::max(length, t.audio ? (long long)t.audio->frames() : 0LL);
    std::vector<EngineTrack> ets;
    std::vector<int> audible = audibleTracks(tracks);
    int streamIndex = 0;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        EngineTrack et;
        static_cast<Track &>(et) = std::move(tracks[i]);
        et.audio = fit(et.audio ? et.audio : std::make_shared<AudioBuffer>(0, sampleRate), length);
        et.level = std::find(audible.begin(), audible.end(), int(i)) != audible.end() ? et.gain : 0.0f;
        if (et.kind == Track::Kind::Audio)
            et.streamIndex = streamIndex++;
        ets.push_back(std::move(et));
    }
    bool reopen;
    {
        std::lock_guard lock(m_mutex);
        closeSessions();
        m_playing = false;
        for (EngineTrack &t : m_tracks) {
            discard(t.audio);
            discard(t.tailData);
        }
        m_tracks = std::move(ets);
        m_length = m_songLength = length;
        m_speed = 1.0;
        m_pos = 0;
        m_xfadeLeft = 0;
        m_loopEnabled = false;
        m_loopSecs = {0.0, 0.0};
        m_loopStart = m_loopEnd = 0;
        cancelCountIn();
        reopen = sampleRate != m_sampleRate || !m_stream;
        m_sampleRate = sampleRate;
    }
    releaseGarbage();
    if (reopen)
        openStream();
}

std::vector<Track> AudioEngine::tracks() const
{
    std::lock_guard lock(m_mutex);
    return std::vector<Track>(m_tracks.begin(), m_tracks.end());
}

int AudioEngine::trackCount() const
{
    std::lock_guard lock(m_mutex);
    return int(m_tracks.size());
}

int AudioEngine::sampleRate() const
{
    std::lock_guard lock(m_mutex);
    return m_sampleRate;
}

double AudioEngine::duration() const
{
    std::lock_guard lock(m_mutex);
    return double(m_songLength) / m_sampleRate;
}

long long AudioEngine::frames() const
{
    std::lock_guard lock(m_mutex);
    return m_length;
}

long long AudioEngine::framesAt(double speed) const
{
    std::lock_guard lock(m_mutex);
    return speed == 1.0 ? m_songLength : roundEven(double(m_songLength) / speed);
}

double AudioEngine::speed() const
{
    std::lock_guard lock(m_mutex);
    return m_speed;
}

bool AudioEngine::isLoaded() const
{
    std::lock_guard lock(m_mutex);
    return m_length > 0;
}

long long AudioEngine::toFrame(double seconds) const
{
    return std::clamp(roundEven(seconds * m_sampleRate / m_speed), 0LL, m_length);
}

double AudioEngine::toSeconds(long long frame) const
{
    return double(frame) * m_speed / m_sampleRate;
}

// ----- mute / solo / volume ---------------------------------------------------------------

void AudioEngine::setMute(int index, bool mute)
{
    std::lock_guard lock(m_mutex);
    m_tracks.at(std::size_t(index)).mute = mute;
}

void AudioEngine::setSolo(int index, bool solo, bool exclusive)
{
    std::lock_guard lock(m_mutex);
    if (exclusive)
        for (EngineTrack &t : m_tracks)
            t.solo = false;
    m_tracks.at(std::size_t(index)).solo = solo;
}

void AudioEngine::setGain(int index, float gain)
{
    std::lock_guard lock(m_mutex);
    m_tracks.at(std::size_t(index)).gain = std::max(gain, 0.0f);
}

void AudioEngine::resetMuteSolo()
{
    std::lock_guard lock(m_mutex);
    for (EngineTrack &t : m_tracks)
        t.mute = t.solo = false;
}

std::set<int> AudioEngine::audibleIndices() const
{
    std::lock_guard lock(m_mutex);
    const std::vector<int> a = audibleTracks(std::vector<Track>(m_tracks.begin(), m_tracks.end()));
    return std::set<int>(a.begin(), a.end());
}

int AudioEngine::addTrack(Track track)
{
    EngineTrack et;
    static_cast<Track &>(et) = std::move(track);
    et.audio = fit(et.audio ? et.audio : std::make_shared<AudioBuffer>(0, sampleRate()), frames());
    et.level = 0.0f; // fades in
    std::lock_guard lock(m_mutex);
    m_tracks.push_back(std::move(et));
    return int(m_tracks.size()) - 1;
}

void AudioEngine::removeTrack(int index)
{
    {
        std::lock_guard lock(m_mutex);
        EngineTrack &t = m_tracks.at(std::size_t(index));
        discard(t.audio);
        discard(t.tailData);
        m_tracks.erase(m_tracks.begin() + index);
    }
    releaseGarbage();
}

void AudioEngine::setTrackData(int index, AudioPtr data)
{
    data = fit(data, frames());
    {
        std::lock_guard lock(m_mutex);
        EngineTrack &t = m_tracks.at(std::size_t(index));
        discard(t.audio);
        discard(t.tailData);
        t.audio = std::move(data);
        t.tailData.reset();
    }
    releaseGarbage();
}

// ----- transport ----------------------------------------------------------------------------

bool AudioEngine::isPlaying() const
{
    std::lock_guard lock(m_mutex);
    return m_playing;
}

double AudioEngine::position() const
{
    std::lock_guard lock(m_mutex);
    return toSeconds(m_pendingJump.value_or(m_pos));
}

long long AudioEngine::startFrame() const
{
    if (loopActiveLocked() && !inLoop(m_pos))
        return m_loopStart;
    if (m_pos >= m_length)
        return 0;
    return m_pos;
}

double AudioEngine::startPosition() const
{
    std::lock_guard lock(m_mutex);
    return toSeconds(startFrame());
}

void AudioEngine::play()
{
    {
        std::lock_guard lock(m_mutex);
        if (m_length == 0)
            return;
        m_pos = startFrame();
        m_playing = true;
        m_stalled = true;
    }
    releaseGarbage();
}

void AudioEngine::playWithCountIn(AudioPtr clicks, double clicksStart)
{
    {
        std::lock_guard lock(m_mutex);
        if (m_length == 0)
            return;
        m_pos = startFrame();
        // overlay frame at the start position
        const long long offset = m_pos - roundEven(clicksStart * m_sampleRate / m_speed);
        discard(m_overlay);
        m_overlay = std::move(clicks);
        m_preroll = std::max(offset, 0LL);
        m_overlayPos = offset >= 0 ? 0 : offset;
        m_playing = true;
        m_stalled = true;
    }
    releaseGarbage();
}

bool AudioEngine::countingIn() const
{
    std::lock_guard lock(m_mutex);
    return m_playing && m_preroll > 0;
}

double AudioEngine::countInRemaining() const
{
    std::lock_guard lock(m_mutex);
    return m_playing ? double(m_preroll) / m_sampleRate : 0.0;
}

void AudioEngine::cancelCountIn()
{
    discard(std::move(m_overlay));
    m_overlay.reset();
    m_preroll = 0;
}

void AudioEngine::pause()
{
    {
        std::lock_guard lock(m_mutex);
        m_playing = false;
        cancelCountIn();
    }
    releaseGarbage();
}

void AudioEngine::toggle()
{
    if (isPlaying())
        pause();
    else
        play();
}

void AudioEngine::stop()
{
    {
        std::lock_guard lock(m_mutex);
        m_playing = false;
        endCrossfade();
        cancelCountIn();
        m_pendingJump.reset();
        m_pos = loopActiveLocked() ? m_loopStart : 0;
        updateWants();
    }
    releaseGarbage();
}

void AudioEngine::seek(double seconds)
{
    {
        std::lock_guard lock(m_mutex);
        cancelCountIn();
        jump(toFrame(seconds));
    }
    releaseGarbage();
}

// Move the playhead, crossfaded while playing. With a session, a jump while
// playing waits until the audio there is ready (the old position keeps playing).
void AudioEngine::jump(long long frame)
{
    m_pendingJump.reset();
    if (frame == m_pos) {
    } else if (!m_playing) {
        m_pos = frame;
    } else if (m_session && !ready(*m_session, frame)) {
        m_pendingJump = frame;
    } else {
        beginCrossfade(m_pos);
        m_pos = frame;
    }
    updateWants();
}

// ----- loop --------------------------------------------------------------------------------

void AudioEngine::setLoop(double start, double end, bool enabled)
{
    std::lock_guard lock(m_mutex);
    m_loopSecs = {std::min(start, end), std::max(start, end)};
    m_loopStart = toFrame(m_loopSecs.first);
    m_loopEnd = toFrame(m_loopSecs.second);
    m_loopEnabled = enabled;
    updateWants();
}

void AudioEngine::setLoopEnabled(bool enabled)
{
    std::lock_guard lock(m_mutex);
    m_loopEnabled = enabled;
    updateWants();
}

bool AudioEngine::loopActive() const
{
    std::lock_guard lock(m_mutex);
    return loopActiveLocked();
}

void AudioEngine::jumpIntoLoop()
{
    {
        std::lock_guard lock(m_mutex);
        if (loopActiveLocked() && !inLoop(m_pos))
            jump(m_loopStart);
    }
    releaseGarbage();
}

bool AudioEngine::inLoop(long long frame) const
{
    return m_loopStart <= frame && frame < m_loopEnd;
}

bool AudioEngine::loopActiveLocked() const
{
    return m_loopEnabled && double(m_loopEnd - m_loopStart) >= MinLoopSeconds * m_sampleRate;
}

// ----- crossfades -----------------------------------------------------------------------------

// Start fading from position `tail` (same audio) to the playhead. If one is
// already running, restarting from the old tail is good enough.
void AudioEngine::beginCrossfade(long long tail)
{
    for (EngineTrack &t : m_tracks) {
        discard(std::move(t.tailData));
        t.tailData.reset();
    }
    discard(std::move(m_tailSession));
    m_tailSession.reset();
    m_xfadeTail = tail;
    m_xfadeLeft = std::max<long long>((long long)(CrossfadeSeconds * m_sampleRate), 1);
}

void AudioEngine::endCrossfade()
{
    m_xfadeLeft = 0;
    for (EngineTrack &t : m_tracks) { // don't keep a whole old version alive
        discard(std::move(t.tailData));
        t.tailData.reset();
    }
    discard(std::move(m_tailSession));
    m_tailSession.reset();
}

bool AudioEngine::hasTailData(int index) const
{
    std::lock_guard lock(m_mutex);
    return bool(m_tracks.at(std::size_t(index)).tailData);
}

bool AudioEngine::hasTailSession() const
{
    std::lock_guard lock(m_mutex);
    return bool(m_tailSession);
}

// ----- real-time sessions -----------------------------------------------------------------------

std::shared_ptr<StreamSession> AudioEngine::streamSession() const
{
    std::lock_guard lock(m_mutex);
    return m_session;
}

std::optional<QString> AudioEngine::streamError() const
{
    std::lock_guard lock(m_mutex);
    if (m_session)
        if (auto e = m_session->error())
            return e;
    if (m_pending)
        if (auto e = m_pending->session->error())
            return e;
    return std::nullopt;
}

bool AudioEngine::switchPending() const
{
    std::lock_guard lock(m_mutex);
    return m_pending.has_value();
}

void AudioEngine::closeSessions()
{
    discard(std::move(m_session));
    discard(std::move(m_tailSession));
    if (m_pending)
        discard(std::move(m_pending->session));
    m_session.reset();
    m_tailSession.reset();
    m_pending.reset();
    m_pendingJump.reset();
}

void AudioEngine::setStream(std::shared_ptr<StreamSession> session, double speed, std::vector<AudioPtr> datas)
{
    const long long length = framesAt(speed);
    const int count = trackCount();
    if (datas.empty())
        datas.resize(std::size_t(count));
    if (int(datas.size()) != count)
        throw Error(QStringLiteral("setStream: track count mismatch"));
    for (AudioPtr &d : datas)
        d = fit(d, length);
    {
        std::lock_guard lock(m_mutex);
        if (m_pending && m_pending->session != session)
            discard(std::move(m_pending->session));
        m_pending = Pending{std::move(session), speed, length, std::move(datas)};
        if (!m_playing || m_preroll > 0)
            applyPending();
        updateWants();
    }
    releaseGarbage();
}

// Enough audio rendered at `frame` to jump there.
bool AudioEngine::ready(const StreamSession &session, long long frame) const
{
    const long long need = std::min((long long)(ReadySeconds * m_sampleRate), session.length() - frame);
    return need <= 0 || session.available(frame) >= need;
}

// Frame of the pending session matching the playhead.
long long AudioEngine::pendingTarget() const
{
    const long long frame = m_pendingJump.value_or(m_pos);
    return std::clamp(roundEven(double(frame) * m_speed / m_pending->speed), 0LL, m_pending->length);
}

void AudioEngine::applyPending()
{
    Pending p = std::move(*m_pending);
    m_pending.reset();
    switchTo(std::move(p.session), p.speed, p.length, std::move(p.fitted));
}

// Swap in new audio sources: crossfaded while playing.
void AudioEngine::switchTo(std::shared_ptr<StreamSession> session, double speed, long long length,
                           std::vector<AudioPtr> fitted)
{
    if (m_playing) {
        beginCrossfade(m_pos);
        // The tail reads the old session for its tracks, the old buffers otherwise.
        for (EngineTrack &t : m_tracks)
            t.tailData = m_session && t.streamIndex >= 0 ? nullptr : t.audio;
        m_tailSession = std::move(m_session);
    } else if (m_session && m_session != session) {
        discard(std::move(m_session));
    }
    m_session = std::move(session);
    for (std::size_t i = 0; i < m_tracks.size() && i < fitted.size(); ++i) {
        if (fitted[i]) {
            discard(std::move(m_tracks[i].audio));
            m_tracks[i].audio = std::move(fitted[i]);
        }
    }
    if (speed != m_speed) {
        const double songPos = toSeconds(m_pos);
        const std::optional<double> jumpTo =
            m_pendingJump ? std::optional<double>(toSeconds(*m_pendingJump)) : std::nullopt;
        m_speed = speed;
        m_length = length;
        m_pos = toFrame(songPos);
        m_pendingJump = jumpTo ? std::optional<long long>(toFrame(*jumpTo)) : std::nullopt;
        m_loopStart = toFrame(m_loopSecs.first);
        m_loopEnd = toFrame(m_loopSecs.second);
        if (m_preroll == 0) { // count-in clicks overlapping the song: at the old tempo
            discard(std::move(m_overlay));
            m_overlay.reset();
        }
    }
}

void AudioEngine::swapAudio(std::vector<AudioPtr> datas, std::optional<double> speed)
{
    if (int(datas.size()) != trackCount())
        throw Error(QStringLiteral("swapAudio: track count mismatch"));
    const double sp = speed.value_or(this->speed());
    const long long length = framesAt(sp);
    for (AudioPtr &d : datas)
        d = fit(d, length);
    {
        std::lock_guard lock(m_mutex);
        if (m_pending) { // a real-time switch that hasn't happened yet
            discard(std::move(m_pending->session));
            m_pending.reset();
        }
        switchTo(nullptr, sp, length, std::move(datas));
        updateWants();
    }
    releaseGarbage();
}

// Tell the sessions what audio is needed soon (no allocation in the steady state).
void AudioEngine::updateWants()
{
    thread_local std::vector<long long> jumps, keep, none, pendingJumps;
    jumps.clear();
    keep.clear();
    pendingJumps.clear();
    if (m_xfadeLeft)
        keep.push_back(m_xfadeTail);
    if (m_session) {
        if (m_pendingJump)
            jumps.push_back(*m_pendingJump);
        if (loopActiveLocked())
            jumps.push_back(m_loopStart);
        m_session->setWants(m_pos, jumps, keep);
    }
    if (m_tailSession)
        m_tailSession->setWants(std::nullopt, none, keep);
    if (m_pending) {
        const long long lead = (long long)(SwitchLeadSeconds * m_sampleRate);
        pendingJumps.push_back(pendingTarget() + (m_playing ? lead : 0));
        m_pending->session->setWants(std::nullopt, pendingJumps, none);
    }
}

// ----- audio ----------------------------------------------------------------------------------

void AudioEngine::readTrack(const EngineTrack &t, long long pos, long long n, float *out)
{
    if (m_session && t.streamIndex >= 0) {
        m_session->read(t.streamIndex, pos, n, out);
        return;
    }
    const long long have = t.audio ? std::clamp((long long)t.audio->frames() - pos, 0LL, n) : 0;
    if (have > 0)
        std::copy_n(t.audio->frame(std::size_t(pos)), 2 * have, out);
    std::fill(out + 2 * have, out + 2 * n, 0.0f);
}

void AudioEngine::readTail(const EngineTrack &t, long long pos, long long n, float *out)
{
    if (m_tailSession && t.streamIndex >= 0) {
        m_tailSession->read(t.streamIndex, pos, n, out);
    } else if (t.tailData) {
        const long long have = std::clamp((long long)t.tailData->frames() - pos, 0LL, n);
        if (have > 0)
            std::copy_n(t.tailData->frame(std::size_t(pos)), 2 * have, out);
        std::fill(out + 2 * have, out + 2 * n, 0.0f);
    } else {
        readTrack(t, pos, n, out);
    }
}

void AudioEngine::renderBlock(float *out, int frames)
{
    std::fill(out, out + 2 * frames, 0.0f);
    std::lock_guard lock(m_mutex);
    if (m_seg.size() < std::size_t(2 * frames)) { // only when the block size grows
        m_seg.resize(2 * std::size_t(frames));
        m_old.resize(2 * std::size_t(frames));
        m_rampBuf.resize(std::size_t(frames));
        m_wIn.resize(std::size_t(frames));
        m_wOut.resize(std::size_t(frames));
    }
    long long filled = 0;
    if (m_playing && m_preroll == 0) {
        if (m_pending && ready(*m_pending->session, pendingTarget()))
            applyPending(); // the new setting's audio is ready: switch now
        if (m_pendingJump && m_session && ready(*m_session, *m_pendingJump))
            jump(*m_pendingJump);
    }
    updateWants();
    while (m_playing && filled < frames) {
        if (m_preroll > 0) { // count-in before the song
            const long long n = std::min(frames - filled, m_preroll);
            mixOverlay(out + 2 * filled, n);
            m_preroll -= n;
            filled += n;
            continue;
        }
        const bool looping = loopActiveLocked() && m_pos < m_loopEnd;
        const long long limit = looping ? m_loopEnd : m_length;
        long long n = std::min(frames - filled, limit - m_pos);
        if (m_xfadeLeft)
            n = std::min(n, m_xfadeLeft);
        if (n > 0 && m_session && m_pos < m_session->length()) {
            const long long avail = m_session->available(m_pos);
            if (avail <= 0 || (m_stalled && !ready(*m_session, m_pos))) {
                m_stalled = true;
                break; // audio not rendered yet: silence, the playhead waits
            }
            m_stalled = false;
            n = std::min(n, avail);
        }
        if (n > 0) {
            mixSegment(out + 2 * filled, m_pos, n);
            if (m_overlay)
                mixOverlay(out + 2 * filled, n);
            m_pos += n;
            filled += n;
        }
        if (m_pos >= limit) {
            if (looping) {
                beginCrossfade(m_pos);
                m_pos = m_loopStart;
                cancelCountIn(); // its clicks belong before the wrap
            } else {
                m_playing = false;
                endCrossfade();
            }
        }
    }
    for (int i = 0; i < 2 * frames; ++i)
        out[i] = std::clamp(out[i], -1.0f, 1.0f);
}

// Add the count-in clicks for the next n frames.
void AudioEngine::mixOverlay(float *out, long long n)
{
    const long long pos = m_overlayPos;
    m_overlayPos += n;
    if (!m_overlay)
        return;
    const long long a = std::max(pos, 0LL), b = std::min(pos + n, (long long)m_overlay->frames());
    for (long long i = a; i < b; ++i) {
        out[2 * (i - pos)] += m_overlay->samples[2 * i];
        out[2 * (i - pos) + 1] += m_overlay->samples[2 * i + 1];
    }
    if (m_overlayPos >= (long long)m_overlay->frames()) {
        discard(std::move(m_overlay));
        m_overlay.reset();
    }
}

// Mix n frames from pos into out, applying gain ramps and, right after a jump,
// an equal-power crossfade from the old position.
void AudioEngine::mixSegment(float *out, long long pos, long long n)
{
    const bool xfade = m_xfadeLeft > 0;
    long long tail = 0;
    bool endOfXfade = false;
    if (xfade) {
        const long long total = std::max<long long>((long long)(CrossfadeSeconds * m_sampleRate), 1);
        const long long done = total - m_xfadeLeft;
        for (long long i = 0; i < n; ++i) {
            const float x = (float(done + i) + 0.5f) / float(total);
            m_wIn[i] = std::sin(x * float(std::numbers::pi / 2));
            m_wOut[i] = std::cos(x * float(std::numbers::pi / 2));
        }
        tail = m_xfadeTail;
        m_xfadeTail += n;
        m_xfadeLeft -= n;
        endOfXfade = m_xfadeLeft == 0;
    }

    bool anySolo = false;
    for (const EngineTrack &t : m_tracks)
        anySolo = anySolo || t.solo;
    const float step = float(1.0 / std::max(GainRampSeconds * m_sampleRate, 1.0));
    for (EngineTrack &t : m_tracks) {
        const bool audible = anySolo ? t.solo : !t.mute;
        const float target = audible ? t.gain : 0.0f;
        const float level = t.level;
        const bool ramping = level != target;
        if (!ramping && target == 0.0f)
            continue;
        if (ramping) { // linear fade from the current level towards the target
            for (long long k = 0; k < n; ++k) {
                const float v = level + float(k + 1) * step * (target > level ? 1.0f : -1.0f);
                m_rampBuf[k] = target > level ? std::min(v, target) : std::max(v, target);
            }
            t.level = m_rampBuf[n - 1];
        }
        readTrack(t, pos, n, m_seg.data());
        if (xfade) {
            readTail(t, tail, n, m_old.data());
            for (long long i = 0; i < n; ++i) {
                m_seg[2 * i] = m_seg[2 * i] * m_wIn[i] + m_old[2 * i] * m_wOut[i];
                m_seg[2 * i + 1] = m_seg[2 * i + 1] * m_wIn[i] + m_old[2 * i + 1] * m_wOut[i];
            }
        }
        for (long long i = 0; i < n; ++i) {
            const float g = ramping ? m_rampBuf[i] : target;
            out[2 * i] += m_seg[2 * i] * g;
            out[2 * i + 1] += m_seg[2 * i + 1] * g;
        }
    }
    if (endOfXfade)
        endCrossfade();
}

// ----- output stream ---------------------------------------------------------------------------

void AudioEngine::openStream()
{
    closeStream();
    if (!m_paInitialized)
        return;
    std::lock_guard lock(m_mutex);
    const PaDeviceIndex dev = Pa_GetDefaultOutputDevice();
    if (dev == paNoDevice) {
        m_deviceError = QStringLiteral("No audio output device found.");
        return;
    }
    PaStreamParameters params{};
    params.device = dev;
    params.channelCount = Channels;
    params.sampleFormat = paFloat32;
    params.suggestedLatency = std::max(StreamLatencySeconds, Pa_GetDeviceInfo(dev)->defaultLowOutputLatency);
    PaStream *stream = nullptr;
    PaError err = Pa_OpenStream(&stream, nullptr, &params, m_sampleRate, StreamBlockSize, paNoFlag, paCallback, this);
    if (err == paNoError)
        err = Pa_StartStream(stream);
    if (err != paNoError) {
        if (stream)
            Pa_CloseStream(stream);
        m_deviceError = QStringLiteral("Could not open the audio output: %1").arg(QString::fromUtf8(Pa_GetErrorText(err)));
        return;
    }
    m_stream = stream;
    m_deviceError.clear();
}

void AudioEngine::closeStream()
{
    PaStream *stream;
    {
        std::lock_guard lock(m_mutex);
        stream = static_cast<PaStream *>(m_stream);
        m_stream = nullptr;
    }
    if (stream) { // outside the lock: stopping waits for the callback to return
        Pa_StopStream(stream);
        Pa_CloseStream(stream);
    }
}

void AudioEngine::close()
{
    {
        std::lock_guard lock(m_mutex);
        m_playing = false;
        cancelCountIn();
        closeSessions();
    }
    closeStream();
    releaseGarbage();
}

} // namespace btg
