#pragma once

// Real-time playback engine: mixes tracks into a PortAudio output stream (a
// port of the Python app's engine.py).
//
// Times in seconds (position, seek, loop, duration) are always song time, as
// if at the original tempo; frames are frames of the audio being played, which
// may be at another tempo (setStream / swapAudio): it then lasts 1 / speed
// times as long as the song.
//
// The song's tracks play either from their buffers or, for real-time
// transposition, from a StreamSession that renders them just ahead of the
// playhead. With a session the playhead waits (silence) if its audio isn't
// ready yet, and seeks happen once the audio at the target is ready.
//
// Threading: all state shared with the audio callback is guarded by one mutex,
// held briefly. The callback never allocates in the steady state and never
// destroys sessions or large buffers: what it drops goes to a graveyard that
// the control methods empty (outside the lock).

#include "realtime.h"
#include "track.h"

#include <QString>

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <vector>

namespace btg {

namespace engine {
constexpr int Channels = 2;
constexpr double GainRampSeconds = 0.01; // gain changes (mute/solo/volume) fade over this long
constexpr double CrossfadeSeconds = 0.01; // jumps in the playhead (loop wrap, seek) crossfade over this long
constexpr double MinLoopSeconds = 0.1; // shorter loops are ignored
constexpr int StreamBlockSize = 1024; // output stream buffer (~23 ms)
constexpr double StreamLatencySeconds = 0.05;
constexpr double SwitchLeadSeconds = 0.15; // a new setting is prepared this far ahead, then takes over
constexpr double ReadySeconds = 0.1; // a switch or deferred seek waits until this much is ready
} // namespace engine

class AudioEngine
{
public:
    // useDevice = false: no audio output (tests drive renderBlock themselves).
    explicit AudioEngine(bool useDevice = true);
    ~AudioEngine();
    AudioEngine(const AudioEngine &) = delete;
    AudioEngine &operator=(const AudioEngine &) = delete;

    // Why the output device couldn't be opened (empty: fine).
    QString deviceError() const;
    // Output underruns reported by the device since the stream opened (the
    // callback was late): should stay 0.
    long long underruns() const { return m_underruns.load(); }
    void countUnderrun() { ++m_underruns; }

    // ----- loading ---------------------------------------------------------------
    // Replace all tracks. Shorter tracks are zero-padded to the longest.
    void load(std::vector<Track> tracks, int sampleRate);
    std::vector<Track> tracks() const; // a snapshot
    int trackCount() const;
    int sampleRate() const;
    double duration() const; // song seconds (at the original tempo)
    long long frames() const; // length of the audio being played
    long long framesAt(double speed) const; // length of the song's audio at `speed`
    double speed() const; // tempo of the audio being played, relative to the original
    bool isLoaded() const;

    // ----- mute / solo / volume ------------------------------------------------------
    void setMute(int index, bool mute);
    void setSolo(int index, bool solo, bool exclusive = false); // exclusive: clears other solos
    void setGain(int index, float gain); // linear; ramped like mute/solo
    void resetMuteSolo();
    std::set<int> audibleIndices() const;
    // Append a track (fitted to the song length) without disturbing playback; returns its index.
    int addTrack(Track track);
    void removeTrack(int index);
    // Replace one track's audio (e.g. a regenerated metronome).
    void setTrackData(int index, AudioPtr data);

    // ----- transport --------------------------------------------------------------------
    bool isPlaying() const;
    double position() const; // song seconds (a pending seek counts as done)
    // With an active loop, playback starts inside it (at the loop start if outside).
    void play();
    double startPosition() const; // where play() would start
    // Like play(), but first play `clicks` (audio whose first frame is at song time
    // `clicksStart`, made for the current tempo): the part before the start
    // position plays before the song, the rest on top of it.
    void playWithCountIn(AudioPtr clicks, double clicksStart);
    bool countingIn() const;
    double countInRemaining() const;
    void pause();
    void toggle();
    void stop(); // stop and rewind: to the loop start if looping, else to the beginning
    void seek(double seconds);

    // ----- loop ---------------------------------------------------------------------------
    // Playback reaching `end` from before it jumps back to `start`; past `end`
    // the song plays out normally.
    void setLoop(double start, double end, bool enabled = true);
    void setLoopEnabled(bool enabled);
    bool loopActive() const;
    void jumpIntoLoop(); // if looping and outside the loop, move to the loop start

    // ----- real-time sessions and audio swaps -------------------------------------------------
    // Play the song's tracks from `session` (rendered at `speed`), keeping
    // position, loop, mute/solo and play state. `datas`: new audio for the
    // other tracks (e.g. the metronome at the new tempo); null entries keep a
    // track's audio. While playing, the switch happens (crossfaded) once the
    // session has audio at the playhead; otherwise it is immediate.
    void setStream(std::shared_ptr<StreamSession> session, double speed, std::vector<AudioPtr> datas = {});
    std::shared_ptr<StreamSession> streamSession() const;
    std::optional<QString> streamError() const;
    bool switchPending() const;
    // Replace every track's audio (e.g. an offline-transposed version) keeping
    // position, loop, mute/solo and play state; crossfaded while playing.
    // `speed`: the tempo of the new audio (default: unchanged).
    void swapAudio(std::vector<AudioPtr> datas, std::optional<double> speed = std::nullopt);
    // For tests: whether a track still holds the audio it crossfades from.
    bool hasTailData(int index) const;
    bool hasTailSession() const;

    // ----- audio --------------------------------------------------------------------------
    // Fill `out` (interleaved stereo, `frames` frames) with the next block and
    // advance the playhead. Called by the audio callback (or tests).
    void renderBlock(float *out, int frames);

    void close();

private:
    struct EngineTrack : Track
    {
        float level = 0.0f; // gain currently applied (ramps towards the target; audio thread)
        AudioPtr tailData; // during a crossfade after a swap: the previous audio
        int streamIndex = -1; // index in a StreamSession (audio tracks only)
    };
    struct Pending
    {
        std::shared_ptr<StreamSession> session;
        double speed;
        long long length;
        std::vector<AudioPtr> fitted;
    };

    // ----- all with m_mutex held -----
    long long toFrame(double seconds) const;
    double toSeconds(long long frame) const;
    long long startFrame() const;
    bool inLoop(long long frame) const;
    bool loopActiveLocked() const;
    void cancelCountIn();
    void jump(long long frame);
    void beginCrossfade(long long tail);
    void endCrossfade();
    void closeSessions();
    bool ready(const StreamSession &session, long long frame) const;
    long long pendingTarget() const;
    void applyPending();
    void switchTo(std::shared_ptr<StreamSession> session, double speed, long long length,
                  std::vector<AudioPtr> fitted);
    void updateWants();
    void readTrack(const EngineTrack &t, long long pos, long long n, float *out);
    void readTail(const EngineTrack &t, long long pos, long long n, float *out);
    void mixOverlay(float *out, long long n);
    void mixSegment(float *out, long long pos, long long n);
    void discard(std::shared_ptr<StreamSession> s);
    void discard(AudioPtr a);

    AudioPtr fit(const AudioPtr &d, long long length) const; // copy to exactly `length` frames
    void releaseGarbage(); // without the lock
    void openStream();
    void closeStream();

    const bool m_useDevice;
    mutable std::mutex m_mutex;
    std::vector<EngineTrack> m_tracks;
    int m_sampleRate = 44100;
    long long m_length = 0; // frames
    long long m_songLength = 0; // frames at the original tempo
    double m_speed = 1.0;
    long long m_pos = 0;
    bool m_playing = false;
    // Loop region in frames, active when enabled and valid; also in song seconds,
    // to recompute the frames exactly when the tempo changes.
    std::pair<double, double> m_loopSecs{0.0, 0.0};
    bool m_loopEnabled = false;
    long long m_loopStart = 0, m_loopEnd = 0;
    // Crossfade after a jump: the old ("tail") position, fading out, and the frames left.
    long long m_xfadeTail = 0, m_xfadeLeft = 0;
    // Count-in: click audio laid out in song time; m_overlayPos is the overlay
    // frame matching the next output frame (negative: not yet); m_preroll
    // output frames are played before the song starts.
    AudioPtr m_overlay;
    long long m_overlayPos = 0, m_preroll = 0;
    // Real-time rendering: the session the song's tracks play from (null: their
    // buffers), the previous one while crossfading away from it, a session
    // waiting to take over, and a seek waiting for its audio.
    std::shared_ptr<StreamSession> m_session, m_tailSession;
    std::optional<Pending> m_pending;
    std::optional<long long> m_pendingJump;
    // The playhead is waiting for audio (or just started): it moves again once
    // ReadySeconds are rendered, so it doesn't stall again right away.
    bool m_stalled = true;

    // dropped by the audio thread, released by control calls
    std::vector<std::shared_ptr<StreamSession>> m_deadSessions;
    std::vector<AudioPtr> m_deadAudio;
    // scratch buffers of the audio callback
    std::vector<float> m_seg, m_old, m_rampBuf, m_wIn, m_wOut;

    bool m_paInitialized = false;
    std::atomic<long long> m_underruns{0};
    void *m_stream = nullptr; // PaStream
    QString m_deviceError;
};

} // namespace btg
