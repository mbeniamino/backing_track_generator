#include "resample.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <tuple>

namespace btg {

namespace {

double sinc(double x)
{
    if (x == 0.0)
        return 1.0;
    const double px = std::numbers::pi * x;
    return std::sin(px) / px;
}

// One row of taps per fractional phase: output m sits at input time
// m * down / up = base + phase / up; its taps cover base - width + 1 .. base + width.
std::shared_ptr<ResampleKernel> makeKernel(int up, int down, const ResampleSpec &spec)
{
    const double cutoff = std::min(1.0, double(up) / down) * spec.cutoff; // of the input Nyquist
    auto k = std::make_shared<ResampleKernel>();
    k->up = up;
    k->down = down;
    k->width = int(std::ceil(spec.zeroCrossings / cutoff));
    k->taps.resize(std::size_t(up) * 2 * k->width);
    const double norm = std::cyl_bessel_i(0.0, spec.beta);
    for (int p = 0; p < up; ++p) {
        for (int i = 0; i < 2 * k->width; ++i) {
            const double t = double(i - k->width + 1) - double(p) / up;
            const double r = t / (k->width + 1);
            const double w = std::cyl_bessel_i(0.0, spec.beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / norm;
            k->taps[std::size_t(p) * 2 * k->width + i] = float(cutoff * sinc(cutoff * t) * w);
        }
    }
    return k;
}

} // namespace

std::shared_ptr<const ResampleKernel> resampleKernel(int up, int down, const ResampleSpec &spec)
{
    const int g = std::gcd(up, down);
    up /= g;
    down /= g;
    static std::mutex mutex;
    static std::map<std::tuple<int, int, ResampleSpec>, std::shared_ptr<const ResampleKernel>> cache;
    std::lock_guard lock(mutex);
    auto &k = cache[{up, down, spec}];
    if (!k)
        k = makeKernel(up, down, spec);
    return k;
}

void resampleRange(const ResampleKernel &k, const float *buf, long long bufStart, long long bufFrames, long long m0,
                   long long m1, float *out)
{
    const int up = k.up, down = k.down, width = k.width;
    for (long long m = m0; m < m1; ++m) {
        const long long pos = m * down;
        const long long base = pos / up; // m >= 0
        const int phase = int(pos % up);
        const float *taps = k.row(phase);
        const long long first = base - width + 1 - bufStart; // in the buffer
        const int i0 = int(std::clamp<long long>(-first, 0, 2 * width));
        const int i1 = int(std::clamp<long long>(bufFrames - first, 0, 2 * width));
        float l = 0.0f, r = 0.0f;
        const float *s = buf + 2 * (first + i0);
        for (int i = i0; i < i1; ++i, s += 2) {
            l += taps[i] * s[0];
            r += taps[i] * s[1];
        }
        out[2 * (m - m0)] = l;
        out[2 * (m - m0) + 1] = r;
    }
}

AudioBuffer resample(const AudioBuffer &in, int up, int down, const CancelFlag *cancel,
                     const std::function<void(double)> &progress, const ResampleSpec &spec)
{
    const std::shared_ptr<const ResampleKernel> k = resampleKernel(up, down, spec);
    if (k->up == k->down)
        return in;
    const long long length = (long long)in.frames();
    const long long outLen = (length * k->up + k->down - 1) / k->down;
    AudioBuffer out(std::size_t(outLen), int((long long)in.sampleRate * k->up / k->down));
    constexpr long long Step = 1 << 16;
    for (long long m0 = 0; m0 < outLen; m0 += Step) {
        checkCancel(cancel);
        const long long m1 = std::min(outLen, m0 + Step);
        resampleRange(*k, in.samples.data(), 0, length, m0, m1, out.samples.data() + 2 * m0);
        if (progress)
            progress(double(m1) / double(outLen));
    }
    return out;
}

AudioBuffer resampleTo(const AudioBuffer &in, int sampleRate, const CancelFlag *cancel, const ResampleSpec &spec)
{
    if (in.sampleRate == sampleRate)
        return in;
    return resample(in, sampleRate, in.sampleRate, cancel, {}, spec);
}

} // namespace btg
