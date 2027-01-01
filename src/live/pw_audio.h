#pragma once

// The live app's place in the PipeWire graph:
//
//   players -> [sink "Live Backing Track"] -> SongPipeline -> [stream] --+
//                                                                        +-> output device
//   input device -> [filter: gain, effects, level] ----------------------+
//
// The captured input has a node of its own, linked directly to the devices'
// ports: it is processed within a graph cycle and adds no latency to the
// device's own (the songs' way is separate, and slower). The songs' sink and
// stream are at the model's sample rate; PipeWire converts.
//
// The sink passes the songs on at full level whatever its volume, which is tied
// to the output device's: setting either (the desktop's volume keys set the
// default sink's) sets the device's, and both show it.
//
// While running, the sink is the default one, so players move to it; stopping
// gives the previous default back. If the program dies, its nodes disappear
// with it and WirePlumber returns to the previous default by itself.

#include "effect.h"
#include "song_pipeline.h"

#include <QObject>
#include <QString>

#include <memory>
#include <vector>

namespace btg::live {

struct AudioDevice
{
    QString name; // PipeWire's node.name
    QString description;
    QStringList channels; // of a source, e.g. FL, FR or MONO
    bool operator==(const AudioDevice &) const = default;
};

class PwAudio : public QObject
{
    Q_OBJECT

public:
    static inline const QString SinkName = QStringLiteral("btg-live-sink");

    PwAudio();
    ~PwAudio() override;

    // Why there is no connection to PipeWire (empty: there is).
    QString connectionError() const;
    std::vector<AudioDevice> outputs() const;
    std::vector<AudioDevice> inputs() const;
    QString defaultOutput() const; // the current one, other than ours
    int graphRate() const;

    // Start the songs' path (none without `songs`) and the input's. `output`: a name
    // from outputs(). Throws Error.
    void start(const QString &output, std::shared_ptr<SongPipeline> songs, std::shared_ptr<EffectChain> effects);
    void stop();
    bool running() const;

    // The output device whose volume is followed and set, also while not running.
    void setOutput(const QString &name);
    // Its volume, as desktops show it (cubic; 1: 100 %); negative: unknown.
    float outputVolume() const;
    bool outputMuted() const;
    void setOutputVolume(float volume);
    void setOutputMuted(bool mute);

    // The captured device (empty: none) and channel: -1 for the first two as
    // stereo, or one channel's index, as mono.
    void setInput(const QString &name, int channel);
    void setInputGain(float gain); // before the effects
    void setInputLevel(float gain); // after them; 0: muted
    // Ask for this block size (frames at the graph's rate) while running; 0: no request.
    void setBlockFrames(int frames);

    float takeInputPeak(); // before the effects
    float takeOutputPeak(); // after them
    int blockFrames() const; // the graph's block size now
    int inputRate() const; // and rate
    // The part of a block's duration spent in the effects, highest since the last call.
    float takeLoad();

Q_SIGNALS:
    void devicesChanged();
    void outputVolumeChanged();
    void failed(const QString &message); // the connection or a stream broke

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace btg::live
