#pragma once

#include "audio.h"

#include <vector>

namespace btg {

constexpr int PeakBlock = 256; // frames summarised by one precomputed peak

struct Peak
{
    float min = 0;
    float max = 0;
    bool operator==(const Peak &) const = default;
};

// Per-block (min, max) of the mono mix (mean of the channels).
std::vector<Peak> computePeaks(const AudioBuffer &audio, int block = PeakBlock);

// Reduce the part of `peaks` between the fractions `start` and `end` of its
// length to exactly `width` columns of (min, max). When zoomed in past one
// peak per column, neighbouring columns repeat the same peak.
std::vector<Peak> resamplePeaks(const std::vector<Peak> &peaks, int width, double start = 0.0, double end = 1.0);

} // namespace btg
