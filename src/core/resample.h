#pragma once

#include "audio.h"
#include "errors.h"

#include <functional>
#include <memory>
#include <vector>

namespace btg {

// Resampling by up/down with a Kaiser-windowed sinc (24 zero crossings per
// side, cutoff 0.97 of the lower Nyquist). A port of the resampler in the
// Python app's stretch.py.

// The filter: a Kaiser-windowed sinc. The default is the app's (as above).
struct ResampleSpec
{
    double cutoff = 0.97; // of the lower Nyquist
    int zeroCrossings = 24; // per side
    double beta = 9.0; // Kaiser window
    auto operator<=>(const ResampleSpec &) const = default;
};

struct ResampleKernel
{
    int up = 1, down = 1; // in lowest terms
    int width = 0; // taps per side, in input samples
    std::vector<float> taps; // `up` rows of 2 * width taps

    const float *row(int phase) const { return taps.data() + std::size_t(phase) * 2 * width; }
};

// The kernel for up/down (reduced to lowest terms), cached.
std::shared_ptr<const ResampleKernel> resampleKernel(int up, int down, const ResampleSpec &spec = {});

// Outputs [m0, m1) of resampling by kernel->up / kernel->down, from `buf`
// (interleaved stereo, `bufFrames` frames) holding input samples from frame
// `bufStart` on. Input outside the buffer counts as silence. Output m sits at
// input time m * down / up. `out` receives (m1 - m0) stereo frames.
void resampleRange(const ResampleKernel &kernel, const float *buf, long long bufStart, long long bufFrames,
                   long long m0, long long m1, float *out);

// The whole signal: ceil(frames * up / down) frames, sample rate sampleRate * up / down.
AudioBuffer resample(const AudioBuffer &in, int up, int down, const CancelFlag *cancel = nullptr,
                     const std::function<void(double)> &progress = {}, const ResampleSpec &spec = {});

// Resample to `sampleRate` (no-op if already there).
AudioBuffer resampleTo(const AudioBuffer &in, int sampleRate, const CancelFlag *cancel = nullptr,
                       const ResampleSpec &spec = {});

} // namespace btg
