#pragma once

#include "audio.h"

#include <QString>

#include <memory>
#include <vector>

namespace btg {

// A track as the mixer sees it. The audio is shared (immutable) so that the
// UI, the engine and background jobs can hold it without copying.
struct Track
{
    enum class Kind {
        Audio, // from the song (separated stem or the whole mix)
        Metronome, // generated: never transposed or saved as audio
    };

    QString name;
    std::shared_ptr<const AudioBuffer> audio;
    bool mute = false;
    bool solo = false;
    float gain = 1.0f;
    Kind kind = Kind::Audio;
};

// Mixer semantics: if any track is soloed, only soloed tracks play; otherwise
// all non-muted tracks play. Returns their indices.
inline std::vector<int> audibleTracks(const std::vector<Track> &tracks)
{
    bool anySolo = false;
    for (const Track &t : tracks)
        anySolo = anySolo || t.solo;
    std::vector<int> out;
    for (int i = 0; i < int(tracks.size()); ++i)
        if (anySolo ? tracks[i].solo : !tracks[i].mute)
            out.push_back(i);
    return out;
}

} // namespace btg
