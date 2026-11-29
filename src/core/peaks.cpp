#include "peaks.h"

#include <algorithm>
#include <cmath>

namespace btg {

std::vector<Peak> computePeaks(const AudioBuffer &audio, int block)
{
    const std::size_t n = audio.frames();
    const std::size_t blocks = (n + block - 1) / block;
    std::vector<Peak> out(blocks);
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::size_t first = b * block, last = std::min(n, first + block);
        float lo = 0, hi = 0; // the last block is zero-padded, as in the Python app
        bool any = last - first == std::size_t(block);
        if (any) {
            lo = hi = 0.5f * (audio.samples[2 * first] + audio.samples[2 * first + 1]);
        }
        for (std::size_t i = first; i < last; ++i) {
            const float v = 0.5f * (audio.samples[2 * i] + audio.samples[2 * i + 1]);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        out[b] = {lo, hi};
    }
    return out;
}

std::vector<Peak> resamplePeaks(const std::vector<Peak> &peaks, int width, double start, double end)
{
    const long n = long(peaks.size());
    if (width <= 0)
        return {};
    if (n == 0 || end <= start)
        return std::vector<Peak>(std::size_t(width));

    // Column c covers peaks [idx[c], idx[c + 1]) (at least one peak); the last
    // column runs to `stop`. Same as numpy's reduceat in the Python app.
    std::vector<long> idx(static_cast<std::size_t>(width));
    const double step = (end - start) * double(n) / width;
    for (int c = 0; c < width; ++c)
        idx[c] = std::clamp(long(std::floor(start * n + c * step)), 0L, n - 1);
    const double lastBound = start * n + width * step;
    const long stop = std::min(std::max(long(std::ceil(lastBound)), idx.back() + 1), n);

    std::vector<Peak> out(static_cast<std::size_t>(width));
    for (int c = 0; c < width; ++c) {
        const long a = idx[c];
        long b = c + 1 < width ? idx[c + 1] : stop;
        if (b <= a)
            b = a + 1;
        Peak p = peaks[a];
        for (long i = a + 1; i < b; ++i) {
            p.min = std::min(p.min, peaks[i].min);
            p.max = std::max(p.max, peaks[i].max);
        }
        out[c] = p;
    }
    return out;
}

} // namespace btg
