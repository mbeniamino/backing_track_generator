#pragma once

#include <cstddef>
#include <vector>

namespace btg {

// Stereo audio, interleaved (L, R, L, R, ...), float32. Everything in the app
// is stereo: mono files are duplicated, extra channels dropped on load.
struct AudioBuffer
{
    static constexpr int channels = 2;

    int sampleRate = 0;
    std::vector<float> samples;

    AudioBuffer() = default;
    AudioBuffer(std::size_t frames, int sampleRate)
        : sampleRate(sampleRate), samples(frames * channels, 0.0f)
    {
    }

    std::size_t frames() const { return samples.size() / channels; }
    bool empty() const { return samples.empty(); }
    float *frame(std::size_t i) { return samples.data() + i * channels; }
    const float *frame(std::size_t i) const { return samples.data() + i * channels; }
    double seconds() const { return sampleRate ? double(frames()) / sampleRate : 0.0; }
};

} // namespace btg
